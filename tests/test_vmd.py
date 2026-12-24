"""An MMD motion file (VMD) read as a glTF document on MMD's standard bones, and played as a clip of joint tracks."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from nonoha_game_engine.anim import ClipError
from nonoha_game_engine.articulation import quat_mul, quat_rotate
from nonoha_game_engine.motion_files import clip_of_gltf, motion_clip
from nonoha_game_engine.vmd import ARMS_DEG, HUMANOID, gltf_of_vmd

LINEAR = (20, 20, 107, 107)  # x1, y1, x2, y2: the curve MMD writes for an even key
MIRROR = np.array([1.0, 1.0, -1.0])  # MMD's left-handed frame to the right-handed one


def key(bone: str, frame: int, rotation=(0.0, 0.0, 0.0, 1.0), curve=LINEAR) -> bytes:
    interpolation = bytearray(64)
    for at, value in zip((3, 7, 11, 15), curve, strict=True):
        interpolation[at] = value
    name = bone.encode("cp932")[:15].ljust(15, b"\0")
    return name + struct.pack("<I3f4f", frame, 0.0, 0.0, 0.0, *rotation) + bytes(interpolation)


def vmd(*keys: bytes, header: bytes = b"Vocaloid Motion Data 0002", model: int = 20) -> bytes:
    return (header.ljust(30, b"\0") + "モデル".encode("cp932").ljust(model, b"\0")
            + struct.pack("<I", len(keys)) + b"".join(keys) + struct.pack("<I", 0))


def turn(axis, degrees: float) -> tuple[float, float, float, float]:
    """A rotation as MMD writes it (x, y, z, w), about ``axis`` of its frame."""
    a = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    s = math.sin(math.radians(degrees) / 2.0)
    return (a[0] * s, a[1] * s, a[2] * s, math.cos(math.radians(degrees) / 2.0))


def mmd_rotate(q, v):
    """``v`` turned by the MMD rotation ``q``, both in MMD's frame."""
    return quat_rotate(np.array(q, dtype=np.float64), np.asarray(v, dtype=np.float64))


def clip_of(data: bytes, arms: float = ARMS_DEG):
    doc, buffers = gltf_of_vmd(data, "take", arms)
    return clip_of_gltf(doc, buffers)


def at(clip, joint: str, i: int = -1) -> np.ndarray:
    return next(t.values[i] for t in clip.tracks if t.joint == joint)


def test_the_keys_are_read_every_frame_at_30_a_second():
    clip = clip_of(vmd(key("上半身", 0), key("上半身", 15, turn((1, 0, 0), 30.0))))
    spine = next(t for t in clip.tracks if t.joint == "spine")
    assert clip.duration == pytest.approx(0.5)
    assert len(spine.times) == 16
    assert np.diff(spine.times) == pytest.approx(np.full(15, 1.0 / 30.0), abs=1e-6)
    assert set(HUMANOID) <= {t.joint for t in clip.tracks}


def test_a_rotation_is_mirrored_into_the_right_handed_frame():
    q = turn((1.0, 2.0, 3.0), 40.0)
    spine = at(clip_of(vmd(key("上半身", 0), key("上半身", 10, q))), "spine")
    expected = np.array([-q[0], -q[1], q[2], q[3]])
    assert abs(float(spine @ expected)) == pytest.approx(1.0, abs=1e-6)
    v = np.array([0.3, -0.5, 0.8])
    assert quat_rotate(spine, v) == pytest.approx(MIRROR * mmd_rotate(q, MIRROR * v), abs=1e-6)


def test_with_no_arm_keys_the_arms_hang_in_the_a_pose():
    clip = clip_of(vmd(key("上半身", 0), key("上半身", 5)), arms=35.0)
    a = math.radians(35.0)
    assert quat_rotate(at(clip, "leftUpperArm"), np.array([1.0, 0.0, 0.0])) == pytest.approx(
        [math.cos(a), -math.sin(a), 0.0], abs=1e-6)
    assert quat_rotate(at(clip, "rightUpperArm"), np.array([-1.0, 0.0, 0.0])) == pytest.approx(
        [-math.cos(a), -math.sin(a), 0.0], abs=1e-6)
    assert abs(float(at(clip, "leftLowerArm")[3])) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_the_arm_and_the_forearm_point_as_on_the_a_pose_model(seed):
    rng = np.random.default_rng(seed)
    arms = 30.0 + 10.0 * seed / 5.0
    arm, twist, elbow = (turn(rng.normal(size=3), rng.uniform(10.0, 120.0)) for _ in range(3))
    clip = clip_of(vmd(key("左腕", 0), key("左腕捩", 0), key("左ひじ", 0),
                       key("左腕", 1, arm), key("左腕捩", 1, twist), key("左ひじ", 1, elbow)), arms=arms)
    a = math.radians(arms)
    rest = np.array([math.cos(a), -math.sin(a), 0.0])  # the A-pose's arm, the same in both frames
    upper, lower = at(clip, "leftUpperArm"), at(clip, "leftLowerArm")
    x = np.array([1.0, 0.0, 0.0])
    assert quat_rotate(upper, x) == pytest.approx(MIRROR * mmd_rotate(arm, rest), abs=1e-5)
    forearm = mmd_rotate(arm, mmd_rotate(twist, mmd_rotate(elbow, rest)))
    assert quat_rotate(quat_mul(upper, lower), x) == pytest.approx(MIRROR * forearm, abs=1e-5)


def test_the_lower_body_turns_the_legs_and_not_the_spine():
    q = turn((0.0, 1.0, 0.0), 30.0)
    clip = clip_of(vmd(key("下半身", 0), key("下半身", 4, q)))
    assert abs(float(at(clip, "spine")[3])) == pytest.approx(1.0, abs=1e-6)
    assert abs(float(at(clip, "hips")[3])) == pytest.approx(1.0, abs=1e-6)
    expected = np.array([-q[0], -q[1], q[2], q[3]])
    assert abs(float(at(clip, "leftUpperLeg") @ expected)) == pytest.approx(1.0, abs=1e-6)


def test_between_keys_the_turn_follows_the_later_keys_curve():
    def angle_at_half(curve) -> float:
        clip = clip_of(vmd(key("首", 0), key("首", 10, turn((0, 1, 0), 90.0), curve)))
        return math.degrees(2.0 * math.acos(min(1.0, abs(float(at(clip, "neck", 5)[3])))))

    assert angle_at_half(LINEAR) == pytest.approx(45.0, abs=0.2)
    assert angle_at_half((127, 0, 127, 0)) < 10.0  # slow out of the first key
    assert angle_at_half((0, 127, 0, 127)) > 80.0  # fast out of it


def test_names_are_matched_by_their_nfkc_form_up_to_the_first_nul():
    q = turn((1, 0, 0), 20.0)
    full_width = key("上半身２", 0) + key("上半身２", 3, q)
    tail = bytearray(key("首", 0))
    tail[3:15] = b"\0" + b"\xfd" * 11  # bytes after the name's NUL
    clip = clip_of(vmd(full_width, bytes(tail), key("首", 3)))
    assert abs(float(at(clip, "chest") @ np.array([-q[0], -q[1], q[2], q[3]]))) == pytest.approx(1.0, abs=1e-6)
    assert "neck" in {t.joint for t in clip.tracks}


def test_the_center_and_the_groove_turn_the_hips():
    q, r = turn((0, 1, 0), 25.0), turn((1, 0, 0), 10.0)
    clip = clip_of(vmd(key("センター", 0), key("センター", 3, q), key("グルーブ", 0), key("グルーブ", 3, r)))
    expected = quat_mul(np.array([-q[0], -q[1], q[2], q[3]]), np.array([-r[0], -r[1], r[2], r[3]]))
    assert abs(float(at(clip, "hips") @ expected)) == pytest.approx(1.0, abs=1e-6)
    assert abs(float(at(clip, "spine")[3])) == pytest.approx(1.0, abs=1e-6)


def test_the_first_version_of_the_file_is_read():
    clip = clip_of(vmd(key("頭", 0), key("頭", 6), header=b"Vocaloid Motion Data file", model=10))
    assert clip.duration == pytest.approx(0.2)


@pytest.mark.parametrize("data, words", [
    (b"Vocaloid Motion Data 0003".ljust(60, b"\0"), "not a VMD"),
    (b"Vocaloid Motion Data 0002".ljust(52, b"\0"), "before its count"),
    (vmd(key("頭", 0), key("頭", 5))[:-60], "ends inside its 2 bone keys"),
    (vmd(key("カメラ", 0), key("カメラ", 5)), "none of MMD's standard bones"),
    (vmd(key("頭", 0, (0.0, 0.0, 0.0, 0.0)), key("頭", 5)), "not a turn"),
])
def test_a_wrong_file_says_what_is_wrong(data, words):
    with pytest.raises(ClipError, match=words):
        gltf_of_vmd(data)


def test_a_file_of_one_frame_is_no_clip():
    with pytest.raises(ClipError, match="one time only"):
        clip_of(vmd(key("頭", 4), key("首", 4)))


def test_arms_out_of_range_is_refused():
    with pytest.raises(ClipError, match="'arms'"):
        gltf_of_vmd(vmd(key("頭", 0), key("頭", 5)), arms=95.0)


def test_the_fingers_a_vmd_does_not_key_are_filled_by_the_tracks_beside_it(tmp_path):
    (tmp_path / "motions").mkdir()
    bent = turn((0, 0, 1), -30.0)  # a finger's bend, in the clip's frame
    keyed = turn((0, 0, 1), 20.0)
    (tmp_path / "motions" / "dance.vmd").write_bytes(
        vmd(key("頭", 0), key("頭", 6), key("右人指1", 0, keyed), key("右人指1", 6, keyed)))
    fill = [{"joint": joint, "interp": "nlerp", "times": [0.0, 1.0], "values": [list(bent), list(bent)]}
            for joint in ("leftIndexProximal", "rightIndexProximal")]
    clip = motion_clip(tmp_path, {"file": "motions/dance.vmd"}, fill)
    tracks = [t for t in clip.tracks if t.joint == "leftIndexProximal"]
    assert len(tracks) == 1 and abs(float(tracks[0].values[0] @ np.array(bent))) == pytest.approx(1.0, abs=1e-6)
    mirrored = np.array([-keyed[0], -keyed[1], keyed[2], keyed[3]])
    tracks = [t for t in clip.tracks if t.joint == "rightIndexProximal"]  # keyed in the file: the file's
    assert len(tracks) == 1 and abs(float(tracks[0].values[0] @ mirrored)) == pytest.approx(1.0, abs=1e-5)


def test_a_clip_doc_names_a_vmd_in_the_data_folder(tmp_path):
    (tmp_path / "motions").mkdir()
    q = turn((0, 0, 1), 35.0)  # lifts the left arm of a model whose arms are 35° down
    (tmp_path / "motions" / "dance.vmd").write_bytes(vmd(key("左腕", 0, q), key("左腕", 30, q)))
    clip = motion_clip(tmp_path, [{"file": "motions/own.vmd"}, {"file": "motions/dance.vmd", "arms": 35}])
    assert clip.duration == pytest.approx(1.0)
    assert quat_rotate(at(clip, "leftUpperArm"), np.array([1.0, 0.0, 0.0])) == pytest.approx(
        [1.0, 0.0, 0.0], abs=1e-6)
    with pytest.raises(ClipError, match="'arms' is degrees"):
        motion_clip(tmp_path, {"file": "motions/dance.vmd", "arms": "35"})
    (tmp_path / "motions" / "bad.vmd").write_bytes(b"nothing")
    with pytest.raises(ClipError, match="'motions/bad.vmd'"):
        motion_clip(tmp_path, {"file": "motions/bad.vmd"})
