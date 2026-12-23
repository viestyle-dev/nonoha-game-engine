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
from nonoha_game_engine.anim import ClipError, Track
from nonoha_game_engine.articulation import quat_mul, quat_rotate, unit_rotations
from nonoha_game_engine.motion_files import (
    HINGE_FROM_DEG,
    HINGE_FULL_DEG,
    HINGES,
    clip_of_gltf,
    motion_clip,
    on_hinges,
)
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
            motion = [{"file": "motions/mine.gltf", "joints": "motions/pack.joints.json"},
                      {"file": "motions/pack.gltf", "animation": "move0", "joints": "motions/pack.joints.json",
                       "to": 1.0}]
            (data / "anims" / "idle.anim.json").write_text(json.dumps({"format": 1, "motion": motion}),
                                                          encoding="utf-8")
            (data / "anims" / "bad.anim.json").write_text(
                json.dumps({"format": 1, "motion": motion, "duration": 1}), encoding="utf-8")
            ctx = Context(data_dir=data)
            table = requests.anim_table(ctx)
            self.assertTrue(close(track(table.get("idle"), "leftLowerArm")[1], BEND))
            self.assertIsNone(table.get("bad"))
            self.assertIn("'tracks': ...} only", table.problem("bad") or "")

            mine = gltf(rig(), {3: [[0, 0, 0, 1], [0, 0, 0, 1]]}, times=(0.0, 3.0))  # one animation, any name
            (data / "motions" / "mine.gltf").write_text(json.dumps(mine), encoding="utf-8")
            self.assertEqual(motion_clip(data, motion).duration, 3.0)

    def test_a_wrong_list_of_motions_says_what_is_wrong(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for motion, words in (([], "or a list of them"), ([{"file": "a.glb"}, "b.glb"], "or a list of them"),
                                  ([{"file": ["a.glb"]}], "'file' is the path"),
                                  ([{"file": "a.glb"}, {"file": "b.glb", "speed": 2}], "no \\['speed'\\]")):
                with self.subTest(motion=motion), self.assertRaisesRegex(ClipError, words):
                    motion_clip(Path(folder), motion)

    def test_a_motion_file_outside_the_data_folder_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ClipError, "'..'"):
            motion_clip(Path(folder), {"file": "../x.glb"})


HALF_BEND = [math.sin(math.radians(22.5)), 0.0, 0.0, math.cos(math.radians(22.5))]  # 45° about X


class MotionShapeTest(unittest.TestCase):
    """``from``, ``to``, ``front`` and ``loop`` of a motion, and the ``tracks`` beside it."""

    def clip(self, motion: dict, turns: dict, times=(0.0, 1.0, 2.0), tracks=None):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "take.gltf").write_text(json.dumps(gltf(rig(), turns, times)), encoding="utf-8")
            return motion_clip(data, {"file": "take.gltf", "joints": JOINTS, **motion}, tracks)

    def test_from_and_to_take_a_part_of_the_animation_from_0(self) -> None:
        clip = self.clip({"from": 0.5, "to": 1.5}, {3: [[0, 0, 0, 1], BEND, [0, 0, 0, 1]]})
        self.assertEqual(clip.duration, 1.0)
        elbow = next(t for t in clip.tracks if t.joint == "leftLowerArm")
        self.assertEqual(elbow.times.tolist(), [0.0, 0.5, 1.0])
        self.assertTrue(close(elbow.values[0], HALF_BEND))
        self.assertTrue(close(elbow.values[1], BEND))
        self.assertTrue(close(elbow.values[2], HALF_BEND))

    def test_a_part_past_the_animation_or_a_wrong_value_is_refused(self) -> None:
        turns = {3: [[0, 0, 0, 1], BEND, [0, 0, 0, 1]]}
        for motion, words in (({"from": 1.5, "to": 3.0}, "a part of"), ({"from": 1.0, "to": 1.0}, "a part of"),
                              ({"loop": -1}, "seconds of 0 or more"), ({"loop": 3.0}, "within the clip"),
                              ({"front": "yes"}, "true or false"), ({"to": True}, "seconds of 0 or more")):
            with self.subTest(motion=motion), self.assertRaisesRegex(ClipError, words):
                self.clip(motion, turns)

    def test_front_turns_the_hips_about_the_vertical_to_face_plus_z(self) -> None:
        clip = self.clip({"front": True}, {0: [about_y(60), about_y(70), about_y(50)],
                                            3: [[0, 0, 0, 1], BEND, [0, 0, 0, 1]]})
        hips = track(clip, "hips")
        self.assertTrue(close(hips[0], about_y(0)))
        self.assertTrue(close(hips[1], about_y(10)))
        self.assertTrue(close(hips[2], about_y(-10)))
        self.assertTrue(close(track(clip, "leftLowerArm")[1], BEND))  # the bones below keep their turns

    def test_loop_bends_the_end_onto_the_first_turn(self) -> None:
        clip = self.clip({"loop": 1.0}, {3: [[0, 0, 0, 1], HALF_BEND, BEND]})
        elbow = track(clip, "leftLowerArm")
        self.assertTrue(close(elbow[0], [0, 0, 0, 1]))
        self.assertTrue(close(elbow[1], HALF_BEND))  # where the bend begins, the take's own turn
        self.assertTrue(close(elbow[2], [0, 0, 0, 1]))  # the end is the start

    def test_tracks_fill_the_joints_the_file_does_not_turn_and_may_run_past_its_end(self) -> None:
        curl = {"joint": "leftIndexProximal", "interp": "nlerp", "times": [0.0, 5.0],
                "values": [HALF_BEND, BEND]}
        straight = {"joint": "leftLowerArm", "interp": "nlerp", "times": [0.0], "values": [[0, 0, 0, 1]]}
        clip = self.clip({}, {3: [[0, 0, 0, 1], BEND, [0, 0, 0, 1]]}, tracks=[curl, straight])
        self.assertEqual(clip.duration, 2.0)
        self.assertTrue(close(track(clip, "leftIndexProximal")[1], BEND))
        self.assertTrue(close(track(clip, "leftLowerArm")[1], BEND))  # the file's own, not the doc's
        with self.assertRaisesRegex(ClipError, "joint tracks"):
            self.clip({}, {3: [[0, 0, 0, 1], BEND, [0, 0, 0, 1]]},
                      tracks=[{"path": "", "type": "T", "field": "x", "interp": "linear", "times": [0.0],
                               "values": [[1.0]]}])

    def test_a_clip_doc_with_tracks_beside_its_motion_is_read_by_the_clip_table(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "anims").mkdir()
            (data / "take.gltf").write_text(json.dumps(gltf(rig(), {3: [[0, 0, 0, 1], BEND]})), encoding="utf-8")
            hand = {"joint": "leftIndexProximal", "interp": "nlerp", "times": [0.0], "values": [HALF_BEND]}
            doc = {"format": 1, "motion": {"file": "take.gltf", "joints": JOINTS, "loop": 0.5}, "tracks": [hand]}
            (data / "anims" / "idle.anim.json").write_text(json.dumps(doc), encoding="utf-8")
            clip = requests.anim_table(Context(data_dir=data)).get("idle")
            self.assertIsNotNone(clip)
            self.assertTrue(close(track(clip, "leftIndexProximal")[0], HALF_BEND))
            self.assertTrue(close(track(clip, "leftLowerArm")[-1], [0, 0, 0, 1]))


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


class HingeTest(unittest.TestCase):
    """An elbow or a knee bent off its hinge's plane has the turn that takes it there moved to the bone above."""

    @staticmethod
    def turn(axis: int, degrees: float) -> np.ndarray:
        q = np.zeros(4)
        q[axis], q[3] = math.sin(math.radians(degrees) / 2), math.cos(math.radians(degrees) / 2)
        return q

    def hinge(self, upper: str, lower: str, uppers: np.ndarray, lowers: np.ndarray):
        times = np.arange(len(lowers), dtype=np.float64)
        got = on_hinges((Track("", "", "", "nlerp", times, uppers, upper),
                         Track("", "", "", "nlerp", times, lowers, lower)))
        return got[0].values, got[1].values

    def test_the_limb_ends_as_in_the_file_and_bends_on_its_hinge(self):
        rng = np.random.default_rng(5)
        uppers = unit_rotations(rng.normal(size=(200, 4)))
        lowers = unit_rotations(rng.normal(size=(200, 4)))
        for upper, lower, along, toward in HINGES:
            with self.subTest(lower):
                up, low = self.hinge(upper, lower, uppers, lowers)
                ends = np.einsum("ij,ij->i", quat_mul(up, low), quat_mul(uppers, lowers))
                self.assertTrue(np.all(np.abs(ends) > 1 - 1e-9))  # the same turn of every bone below
                d = quat_rotate(low, np.array(along))
                bent = np.degrees(np.arccos(np.clip(d @ np.array(along), -1, 1))) >= HINGE_FULL_DEG
                across = d - np.outer(d @ np.array(along), np.array(along))
                off = np.abs(np.cross(np.array(toward), across) @ np.array(along))
                self.assertLess(off[bent].max(), 1e-9)  # in the hinge's plane
                self.assertTrue(np.all(across[bent] @ np.array(toward) > 0))  # to the side it bends to

    def test_an_elbow_bent_sideways_twists_the_upper_arm(self):
        up, low = self.hinge("rightUpperArm", "rightLowerArm", np.array([self.turn(3, 0)]),
                             np.array([self.turn(2, 60)]))  # the right forearm bent 60° up about Z
        self.assertTrue(close(up[0], self.turn(0, 90)) or close(up[0], self.turn(0, -90)))
        self.assertTrue(close(quat_rotate(low, np.array([-1.0, 0.0, 0.0]))[0],
                              [-0.5, 0.0, math.sqrt(3) / 2]))  # bent 60° to the front

    def test_a_knee_bent_sideways_twists_the_upper_leg(self):
        up, low = self.hinge("leftUpperLeg", "leftLowerLeg", np.array([self.turn(3, 0)]),
                             np.array([self.turn(2, 30)]))  # the shin bent 30° about Z
        self.assertAlmostEqual(abs(up[0][1]), math.sin(math.radians(45)), places=9)  # a quarter turn about Y
        self.assertTrue(close(quat_rotate(low, np.array([0.0, -1.0, 0.0]))[0],
                              [0.0, -math.cos(math.radians(30)), -0.5]))  # bent 30° to the back

    def test_a_nearly_straight_elbow_is_left_as_it_is(self):
        lowers = np.array([self.turn(2, HINGE_FROM_DEG - 0.5), self.turn(1, 3.0)])
        up, low = self.hinge("leftUpperArm", "leftLowerArm", np.array([self.turn(3, 0)] * 2), lowers)
        self.assertTrue(np.allclose(low, lowers) and np.allclose(up, [self.turn(3, 0)] * 2))

    def test_a_limb_without_the_bone_above_is_left_as_it_is(self):
        track = Track("", "", "", "nlerp", np.array([0.0]), np.array([self.turn(2, 60)]), "leftLowerArm")
        self.assertIs(on_hinges((track,))[0], track)
