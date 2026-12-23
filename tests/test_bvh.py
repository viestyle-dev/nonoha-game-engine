"""A BVH motion capture file read as a glTF document, and played as a clip of joint tracks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nonoha_game_engine.anim import ClipError
from nonoha_game_engine.articulation import quat_mul, quat_rotate
from nonoha_game_engine.bvh import gltf_of_bvh
from nonoha_game_engine.motion_files import clip_of_gltf, motion_clip
from nonoha_game_engine.skeleton import accessor

JOINTS = {"hips": "Hips", "spine": "Chest", "leftUpperArm": "LUpArm", "leftLowerArm": "LLowArm",
          "rightUpperArm": "RUpArm", "leftUpperLeg": "LUpLeg", "rightUpperLeg": "RUpLeg"}


def bvh(frames: list[str], order: str = "Zrotation Xrotation Yrotation", left_arm_x: float = 10.0) -> str:
    """A T-pose skeleton facing +Z (left at +X) with the given frames (each 3 + 3 x 6 values)."""
    return f"""HIERARCHY
ROOT Hips
{{
 OFFSET 0 90 0
 CHANNELS 6 Xposition Yposition Zposition {order}
 JOINT Chest
 {{
  OFFSET 0 10 0
  CHANNELS 3 {order}
  JOINT LUpArm
  {{
   OFFSET {left_arm_x} 20 0
   CHANNELS 3 {order}
   JOINT LLowArm
   {{
    OFFSET 25 0 0
    CHANNELS 3 {order}
    End Site
    {{
     OFFSET 25 0 0
    }}
   }}
  }}
  JOINT RUpArm
  {{
   OFFSET -10 20 0
   CHANNELS 3 {order}
  }}
 }}
 JOINT LUpLeg
 {{
  OFFSET 8 0 0
  CHANNELS 3 {order}
 }}
 JOINT RUpLeg
 {{
  OFFSET -8 0 0
  CHANNELS 3 {order}
 }}
}}
MOTION
Frames: {len(frames)}
Frame Time: 0.5
""" + "\n".join(frames) + "\n"


REST = "0 90 0 " + " ".join(["0 0 0"] * 7)


def frame(**angles: tuple[float, float, float]) -> str:
    """A frame with the root at rest and the named joints' three channel values (in the file's channel order)."""
    names = ["Hips", "Chest", "LUpArm", "LLowArm", "RUpArm", "LUpLeg", "RUpLeg"]
    return "0 90 0 " + " ".join(" ".join(str(v) for v in angles.get(n, (0, 0, 0))) for n in names)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(2.0 * math.atan2(np.linalg.norm(np.cross(a[:3], b[:3]) + a[3] * b[:3] - b[3] * a[:3]),
                                         abs(float(np.dot(a, b)))))


def quat(axis: int, degrees: float) -> np.ndarray:
    q = np.zeros(4)
    q[axis] = math.sin(math.radians(degrees) / 2.0)
    q[3] = math.cos(math.radians(degrees) / 2.0)
    return q


def test_the_joints_are_nodes_with_their_offsets_and_the_end_sites_are_not():
    doc, _ = gltf_of_bvh(bvh([REST, REST]))
    names = [n["name"] for n in doc["nodes"]]
    assert names == ["Hips", "Chest", "LUpArm", "LLowArm", "RUpArm", "LUpLeg", "RUpLeg"]
    assert doc["nodes"][2]["translation"] == [10.0, 20.0, 0.0]
    assert doc["nodes"][1]["children"] == [2, 4]
    assert all("rotation" not in n for n in doc["nodes"])


def test_a_frame_is_a_key_at_its_time_and_the_channels_turn_in_the_order_written():
    doc, buffers = gltf_of_bvh(bvh([REST, frame(Chest=(30, 40, 50))]), "take")
    animation = doc["animations"][0]
    assert animation["name"] == "take"
    channel = next(c for c in animation["channels"] if c["target"]["node"] == 1)
    sampler = animation["samplers"][channel["sampler"]]
    assert accessor(doc, buffers, sampler["input"]).reshape(-1).tolist() == [0.0, 0.5]
    got = accessor(doc, buffers, sampler["output"])[1].astype(np.float64)
    want = quat(2, 30)  # Z, then X, then Y: Rz Rx Ry
    for axis, degrees in ((0, 40), (1, 50)):
        q = quat(axis, degrees)
        want = np.array([want[3] * q[0] + want[0] * q[3] + want[1] * q[2] - want[2] * q[1],
                         want[3] * q[1] - want[0] * q[2] + want[1] * q[3] + want[2] * q[0],
                         want[3] * q[2] + want[0] * q[1] - want[1] * q[0] + want[2] * q[3],
                         want[3] * q[3] - want[0] * q[0] - want[1] * q[1] - want[2] * q[2]])
    assert angle_between(got, want) < 1e-3


def test_an_elbow_bent_on_its_hinge_is_the_lower_arms_turn_in_the_clip():
    doc, buffers = gltf_of_bvh(bvh([REST, frame(LLowArm=(0, 0, -90))]))  # about Y: the elbow's hinge
    clip = clip_of_gltf(doc, buffers, None, JOINTS)
    track = next(t for t in clip.tracks if t.joint == "leftLowerArm")
    assert clip.duration == pytest.approx(0.5)
    assert angle_between(track.values[-1], quat(1, -90)) < 1e-3
    upper = next(t for t in clip.tracks if t.joint == "leftUpperArm")
    assert angle_between(upper.values[-1], np.array([0.0, 0.0, 0.0, 1.0])) < 1e-3


def test_an_elbow_bent_off_its_hinge_turns_the_upper_arm_and_the_arm_ends_as_in_the_file():
    doc, buffers = gltf_of_bvh(bvh([REST, frame(LLowArm=(-90, 0, 0))]))  # about Z: down, off the hinge
    clip = clip_of_gltf(doc, buffers, None, JOINTS)
    lower = next(t for t in clip.tracks if t.joint == "leftLowerArm").values[-1]
    upper = next(t for t in clip.tracks if t.joint == "leftUpperArm").values[-1]
    assert angle_between(quat_mul(upper, lower), quat(2, -90)) < 1e-3  # the forearm and the hand turn as in the file
    assert angle_between(upper, quat(0, 90)) < 1e-3  # the upper arm twists about its own axis
    forearm = quat_rotate(lower, np.array([1.0, 0.0, 0.0]))
    assert forearm == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)  # bent about Y only, to the front


def test_a_skeleton_whose_rest_is_not_a_t_pose_is_not_read():
    doc, buffers = gltf_of_bvh(bvh([REST, REST], left_arm_x=0.0).replace("OFFSET 25 0 0\n    CHANNELS",
                                                                           "OFFSET 0 -25 0\n    CHANNELS"))
    with pytest.raises(ClipError, match="T-pose"):
        clip_of_gltf(doc, buffers, None, JOINTS)


@pytest.mark.parametrize("text, words", [
    (("HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 3 Zrotation Xrotation Yrotation\n}\nMOTION\nFrames: 2\n"
      "Frame Time: 0.1\n0 0 0\n"), "not 2 frames"),
    (("HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 3 Zrotation Xrotation Wrotation\n}\nMOTION\nFrames: 1\n"
      "Frame Time: 0.1\n0 0 0\n"), "channels the reader does not know"),
    ("HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\nMOTION\nFrames: 2\nFrame Time: 0.1\n", "not closed"),
    ("ROOT Hips\n", "'HIERARCHY' goes"),
    (("HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 3 Zrotation Xrotation Yrotation\n}\nMOTION\nFrames: 2\n"
      "Frame Time: 0.1\n0 0 0\n0 x 0\n"), "not a number"),
])
def test_a_wrong_file_says_what_is_wrong(text, words):
    with pytest.raises(ClipError, match=words):
        gltf_of_bvh(text)


def test_a_clip_doc_names_a_bvh_in_the_data_folder(tmp_path):
    (tmp_path / "motions").mkdir()
    (tmp_path / "motions" / "take.bvh").write_text(bvh([REST, frame(LLowArm=(-90, 0, 0))]), encoding="utf-8")
    clip = motion_clip(tmp_path, {"file": "motions/take.bvh", "joints": JOINTS})
    assert {t.joint for t in clip.tracks} == set(JOINTS)
    (tmp_path / "motions" / "bad.bvh").write_text("HIERARCHY\n", encoding="utf-8")
    with pytest.raises(ClipError, match="'motions/bad.bvh'"):
        motion_clip(tmp_path, {"file": "motions/bad.bvh", "joints": JOINTS})
