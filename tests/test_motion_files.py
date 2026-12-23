"""Clips made from motion files (``motion_files``): a glTF animation turned into joint tracks in the VRM animation form."""

from __future__ import annotations

import base64
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nonoha_game_engine import requests
from nonoha_game_engine.anim import ClipError
from nonoha_game_engine.articulation import quat_mul
from nonoha_game_engine.motion_files import clip_of_gltf, motion_clip
from nonoha_game_engine.systems import Context

BEND = [math.sin(math.radians(45)), 0.0, 0.0, math.cos(math.radians(45))]  # 90° about X


def about_y(degrees: float) -> list[float]:
    h = math.radians(degrees) / 2.0
    return [0.0, math.sin(h), 0.0, math.cos(h)]


def rig(arm_out: float = 1.0, facing_back: bool = False, chest_rest: list[float] | None = None,
        names: tuple[str, ...] = ("pelvis", "chest", "upperarm_l", "lowerarm_l", "upperarm_r", "lowerarm_r",
                                  "thigh_l", "thigh_r")) -> list[dict]:
    """A small skeleton in a T-pose: hips, a chest, two arms of two bones, two legs. ``facing_back``: left at -X."""
    side = -1.0 if facing_back else 1.0
    nodes = [
        {"name": names[0], "translation": [0, 1, 0], "children": [1, 6, 7]},
        {"name": names[1], "translation": [0, 0.3, 0], "rotation": chest_rest or [0, 0, 0, 1], "children": [2, 4]},
        {"name": names[2], "translation": [0.1 * side, 0.2, 0], "children": [3]},
        {"name": names[3], "translation": [0.3 * side * arm_out, 0.3 * (1 - arm_out) * -1, 0]},
        {"name": names[4], "translation": [-0.1 * side, 0.2, 0], "children": [5]},
        {"name": names[5], "translation": [-0.3 * side, 0, 0]},
        {"name": names[6], "translation": [0.1 * side, 0, 0]},
        {"name": names[7], "translation": [-0.1 * side, 0, 0]},
    ]
    return nodes


JOINTS = {"hips": "pelvis", "chest": "chest", "leftUpperArm": "upperarm_l", "leftLowerArm": "lowerarm_l",
          "rightUpperArm": "upperarm_r", "rightLowerArm": "lowerarm_r", "leftUpperLeg": "thigh_l",
          "rightUpperLeg": "thigh_r"}


def gltf(nodes: list[dict], turns: dict[int, list[list[float]]], times=(0.0, 1.0), extensions=None,
         animations: int = 1) -> dict:
    """A .gltf doc with a buffer in a data URI: one animation (or ``animations`` alike) turning ``turns`` nodes."""
    blob = bytearray()
    accessors, views, channels, samplers = [], [], [], []

    def put(values, kind: str) -> int:
        data = np.asarray(values, dtype="<f4").tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        count = len(values)
        accessors.append({"bufferView": len(views) - 1, "componentType": 5126, "count": count, "type": kind,
                          **({"min": [float(min(values))], "max": [float(max(values))]} if kind == "SCALAR" else {})})
        return len(accessors) - 1

    t = put(list(times), "SCALAR")
    for node, rows in turns.items():
        samplers.append({"input": t, "output": put(rows, "VEC4"), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": "rotation"}})
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "scenes": [{"nodes": [0]}], "accessors": accessors,
           "bufferViews": views, "animations": [{"name": f"move{i}", "channels": channels, "samplers": samplers}
                                                for i in range(animations)],
           "buffers": [{"byteLength": len(blob),
                        "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(blob)).decode()}]}
    if extensions:
        doc["extensions"] = extensions
    return doc


def buffers(doc: dict) -> list[bytes]:
    return [base64.b64decode(doc["buffers"][0]["uri"].split(",", 1)[1])]


def track(clip, joint: str) -> np.ndarray:
    return next(t.values for t in clip.tracks if t.joint == joint)


def close(a, b) -> bool:
    return bool(abs(float(np.dot(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))) > 1 - 1e-6)


class ClipOfGltfTest(unittest.TestCase):
    def test_a_turn_of_a_bone_from_its_rest_is_its_track(self) -> None:
        doc = gltf(rig(), {3: [[0, 0, 0, 1], BEND]})
        clip = clip_of_gltf(doc, buffers(doc), None, JOINTS)
        self.assertEqual(clip.duration, 1.0)
        self.assertEqual({t.joint for t in clip.tracks}, set(JOINTS))
        self.assertTrue(close(track(clip, "leftLowerArm")[1], BEND))
        self.assertTrue(close(track(clip, "leftUpperArm")[1], [0, 0, 0, 1]))

    def test_a_turn_is_taken_in_the_model_frame_whatever_the_rest_of_the_bones_above(self) -> None:
        rest = about_y(90)
        nodes = rig(chest_rest=rest)
        nodes[2]["rotation"] = about_y(-90)  # so the arm's rest in the file's frame is the identity again
        nodes[2]["translation"] = [0, 0.2, 0.1]  # the chest's -90° about Y takes it to +X
        nodes[4]["rotation"] = about_y(-90)
        nodes[4]["translation"] = [0, 0.2, -0.1]
        turned = quat_mul(np.array(rest), np.array(BEND))  # the chest turned by BEND in its own frame
        doc = gltf(nodes, {1: [rest, list(turned)]})
        clip = clip_of_gltf(doc, buffers(doc), None, JOINTS)
        # in the model's frame the chest turned by its rest × BEND × rest⁻¹: 90° about Z
        z = [0.0, 0.0, -math.sin(math.radians(45)), math.cos(math.radians(45))]
        self.assertTrue(close(track(clip, "chest")[1], z))
        self.assertTrue(close(track(clip, "leftUpperArm")[1], [0, 0, 0, 1]))  # it turns with the chest only

    def test_a_bone_under_a_turned_one_is_relative_to_it(self) -> None:
        doc = gltf(rig(), {2: [[0, 0, 0, 1], BEND], 3: [[0, 0, 0, 1], BEND]})
        clip = clip_of_gltf(doc, buffers(doc), None, JOINTS)
        self.assertTrue(close(track(clip, "leftLowerArm")[1], BEND))

    def test_a_file_that_faces_back_is_turned_half_round(self) -> None:
        doc = gltf(rig(facing_back=True), {3: [[0, 0, 0, 1], BEND]})
        clip = clip_of_gltf(doc, buffers(doc), None, JOINTS)
        self.assertTrue(close(track(clip, "leftLowerArm")[1], [-BEND[0], 0, 0, BEND[3]]))

    def test_the_rest_is_a_t_pose(self) -> None:
        doc = gltf(rig(arm_out=0.0), {3: [[0, 0, 0, 1], BEND]})  # the left forearm hangs down
        with self.assertRaisesRegex(ClipError, "T-pose"):
            clip_of_gltf(doc, buffers(doc), None, JOINTS)

    def test_a_vrm_animation_carries_its_humanoid(self) -> None:
        bones = {bone: {"node": i} for i, bone in enumerate(
            ("hips", "chest", "leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm", "leftUpperLeg",
             "rightUpperLeg"))}
        doc = gltf(rig(names=tuple(f"n{i}" for i in range(8))), {3: [[0, 0, 0, 1], BEND]},
                   extensions={"VRMC_vrm_animation": {"specVersion": "1.0", "humanoid": {"humanBones": bones}}})
        clip = clip_of_gltf(doc, buffers(doc), "any name", JOINTS)  # its humanoid before the map; its one animation
        self.assertTrue(close(track(clip, "leftLowerArm")[1], BEND))

    def test_a_file_of_several_animations_is_named_one(self) -> None:
        doc = gltf(rig(), {3: [[0, 0, 0, 1], BEND]}, animations=2)
        with self.assertRaisesRegex(ClipError, "name one"):
            clip_of_gltf(doc, buffers(doc), None, JOINTS)
        with self.assertRaisesRegex(ClipError, "no animation 'walk'"):
            clip_of_gltf(doc, buffers(doc), "walk", JOINTS)
        self.assertEqual(clip_of_gltf(doc, buffers(doc), "move1", JOINTS).duration, 1.0)

    def test_a_map_that_names_a_node_the_file_does_not_have(self) -> None:
        doc = gltf(rig(), {3: [[0, 0, 0, 1], BEND]})
        with self.assertRaisesRegex(ClipError, "does not have"):
            clip_of_gltf(doc, buffers(doc), None, {**JOINTS, "head": "Head"})

    def test_keys_stay_on_one_side_for_nlerp(self) -> None:
        doc = gltf(rig(), {3: [[0, 0, 0, 1], BEND, [-x for x in BEND]]}, times=(0.0, 1.0, 2.0))
        values = track(clip_of_gltf(doc, buffers(doc), None, JOINTS), "leftLowerArm")
        self.assertTrue(np.all(np.einsum("ij,ij->i", values[1:], values[:-1]) > 0))


class ClipTableTest(unittest.TestCase):
    def test_a_clip_doc_that_names_a_motion_file_and_a_users_file_put_first(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "anims").mkdir()
            (data / "motions").mkdir()
            doc = gltf(rig(), {3: [[0, 0, 0, 1], BEND]}, animations=2)
            (data / "motions" / "pack.gltf").write_text(json.dumps(doc), encoding="utf-8")
            (data / "motions" / "pack.joints.json").write_text(json.dumps(JOINTS), encoding="utf-8")
            motion = {"file": ["motions/mine.gltf", "motions/pack.gltf"], "animation": "move0",
                      "joints": "motions/pack.joints.json"}
            (data / "anims" / "idle.anim.json").write_text(json.dumps({"format": 1, "motion": motion}),
                                                          encoding="utf-8")
            (data / "anims" / "bad.anim.json").write_text(
                json.dumps({"format": 1, "motion": motion, "duration": 1}), encoding="utf-8")
            ctx = Context(data_dir=data)
            table = requests.anim_table(ctx)
            self.assertTrue(close(track(table.get("idle"), "leftLowerArm")[1], BEND))
            self.assertIsNone(table.get("bad"))
            self.assertIn("'motion': ...} only", table.problem("bad") or "")

            mine = gltf(rig(), {3: [[0, 0, 0, 1], [0, 0, 0, 1]]}, times=(0.0, 3.0))  # one animation, any name
            (data / "motions" / "mine.gltf").write_text(json.dumps(mine), encoding="utf-8")
            self.assertEqual(motion_clip(data, motion).duration, 3.0)

    def test_a_motion_file_outside_the_data_folder_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ClipError, "'..'"):
            motion_clip(Path(folder), {"file": "../x.glb"})


class GlbTest(unittest.TestCase):
    def test_a_glb_is_read_from_its_binary_chunk(self) -> None:
        doc = gltf(rig(), {3: [[0, 0, 0, 1], BEND]})
        blob = buffers(doc)[0]
        doc["buffers"] = [{"byteLength": len(blob)}]
        text = json.dumps(doc).encode()
        text += b" " * (-len(text) % 4)
        blob += b"\0" * (-len(blob) % 4)
        glb = (struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(blob))
               + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "walk.glb").write_bytes(glb)
            clip = motion_clip(Path(folder), {"file": "walk.glb", "joints": JOINTS})
            self.assertTrue(close(track(clip, "leftLowerArm")[1], BEND))


if __name__ == "__main__":
    unittest.main()
