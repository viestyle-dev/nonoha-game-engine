"""Joint limits: a person's range of each humanoid joint, held by the Articulation's solver.

What is checked is what they are for: an elbow, a knee or a finger does not bend backward, whether its target asks it
to or a force pushes it there, and a turn within a person's range is left as it is.
"""

import math

import numpy as np
import pytest

from nonoha_game_engine.articulation import (
    Body,
    BodyValues,
    Solver,
    model_to_rest,
    quat_mul,
)
from nonoha_game_engine.joint_limits import (
    EDGE,
    HUMAN,
    JointLimits,
    mirrored,
    read_limits,
    readings,
    rotation_vectors,
    rotations_of,
    turns_of,
    twist_axis,
)
from nonoha_game_engine.skeleton import joint_table

HZ = 60.0
WITHIN = math.degrees(EDGE) + 1e-9  # degrees a joint may be outside: what the solver leaves as it is


def about(axis: str, degrees: float) -> np.ndarray:
    """A turn (1 × 4, x y z w) of ``degrees`` about the model's ``axis``."""
    half = math.radians(degrees) / 2
    q = np.zeros((1, 4))
    q[0, "xyz".index(axis)] = math.sin(half)
    q[0, 3] = math.cos(half)
    return q


def arm_doc(vrm0: bool = False) -> dict:
    """A glTF in a T pose: hips > spine > (left arm > forearm > hand > index finger 2 bones, right arm > forearm > hand
    > thumb 2 bones). The left forearm's rest rotation is a quarter turn about its own X (it is drawn so), so a limit read in
    the joint's own frame would be wrong."""
    quarter = [math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)]
    nodes = [
        {"name": "Armature", "children": [1]},
        {"name": "Hips", "translation": [0, 1, 0], "children": [2]},
        {"name": "Spine", "translation": [0, 0.2, 0], "children": [3, 7]},
        {"name": "LeftUpperArm", "translation": [0.15, 0.2, 0], "children": [4]},
        {"name": "LeftLowerArm", "translation": [0.28, 0, 0], "rotation": quarter, "children": [5]},
        {"name": "LeftHand", "translation": [0.25, 0, 0], "children": [6]},
        {"name": "LeftIndexProximal", "translation": [0.08, 0, 0], "children": [10]},
        {"name": "RightUpperArm", "translation": [-0.15, 0.2, 0], "children": [8]},
        {"name": "RightLowerArm", "translation": [-0.28, 0, 0], "children": [9]},
        {"name": "RightHand", "translation": [-0.25, 0, 0], "children": [11]},
        {"name": "LeftIndexIntermediate", "translation": [0.03, 0, 0]},
        {"name": "RightThumb", "translation": [-0.03, 0, 0.03], "children": [12]},
        {"name": "RightThumb2", "translation": [-0.02, 0, 0.02]},
    ]
    names = {"hips": 1, "spine": 2, "leftUpperArm": 3, "leftLowerArm": 4, "leftHand": 5, "leftIndexProximal": 6,
             "rightUpperArm": 7, "rightLowerArm": 8, "rightHand": 9, "leftIndexIntermediate": 10,
             # VRM 0.x names the thumb's bones one joint further out than VRM 1.0
             "rightThumbProximal" if vrm0 else "rightThumbMetacarpal": 11,
             "rightThumbIntermediate" if vrm0 else "rightThumbProximal": 12}
    doc: dict = {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": list(range(1, 13))}]}
    if vrm0:
        doc["extensions"] = {"VRM": {"humanoid": {"humanBones": [{"bone": b, "node": n} for b, n in names.items()]}}}
    else:
        doc["extensions"] = {"VRMC_vrm": {"humanoid": {"humanBones": {b: {"node": n} for b, n in names.items()}}}}
    return doc


def body(limits: bool | None = True) -> Body:
    return Body(joint_table(arm_doc()), BodyValues.read({} if limits is None else {"limits": limits}))


def turn_of(b: Body, bone: str, model_turn: np.ndarray) -> np.ndarray:
    """The joint's turn relative to its rest rotation (1 × 4) that turns it by ``model_turn`` in the model's frame."""
    joint = b.joint_of[bone]
    return model_to_rest(b.rest_world[joint:joint + 1], model_turn)


def beyond(b: Body, pose: np.ndarray) -> float:
    """The most degrees a joint of ``pose`` (size × 4) is outside a person's range."""
    limits = b.limits_of(dict(HUMAN))
    return float(limits.beyond(pose[limits.joints]).max())


# -- the boxes --

@pytest.mark.parametrize("bone,axis,back", [
    ("leftLowerArm", 1, 1), ("rightLowerArm", 1, 0), ("leftLowerLeg", 0, 0), ("rightLowerLeg", 0, 0),
    ("leftIndexProximal", 2, 1), ("rightMiddleIntermediate", 2, 0), ("leftLittleDistal", 2, 1),
])
def test_elbows_knees_and_fingers_do_not_bend_backward(bone, axis, back):
    # back: the end of the range (0 low, 1 high) that bends the joint backward; it stops at the rest pose
    assert HUMAN[bone][axis][back] == 0
    assert abs(HUMAN[bone][axis][1 - back]) >= 80


def test_a_thumb_leans_back_at_most_10_degrees():
    for bone in ("leftThumbProximal", "leftThumbDistal"):
        assert HUMAN[bone][0][0] == -10 and HUMAN[bone][2][1] == 10  # back: -X and +Z on the left


def test_the_right_side_is_the_left_mirrored_and_the_hips_are_free():
    for bone, box in HUMAN.items():
        if bone.startswith("left"):
            assert HUMAN["right" + bone[4:]] == mirrored(box)
    assert "hips" not in HUMAN
    assert HUMAN["rightLowerArm"][1] == (0, 150)


def test_rotation_vectors_go_both_ways():
    r = np.array([[0.3, -0.2, 0.1], [0.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    assert np.allclose(rotation_vectors(rotations_of(r)), r, atol=1e-12)
    assert np.allclose(rotation_vectors(-rotations_of(r)), r, atol=1e-12)  # q and -q are the same turn


# -- reading a model's entry --

def test_limits_read_none_human_or_human_with_bones_changed():
    assert read_limits(None) is None and read_limits(False) is None
    assert read_limits(True) == HUMAN
    changed = read_limits({"leftLowerArm": [[-90, 90], [-150, 5], [-15, 15]], "neck": None})
    assert changed is not None
    assert changed["leftLowerArm"] == ((-90.0, 90.0), (-150.0, 5.0), (-15.0, 15.0))
    assert "neck" not in changed and changed["head"] == HUMAN["head"]


@pytest.mark.parametrize("value", ["human", 1, {"neck": [[0, 1], [0, 1]]}, {"neck": [[1, 0], [0, 1], [0, 1]]},
                                   {"neck": [[0, 200], [0, 1], [0, 1]]}, {"neck": [[0, True], [0, 1], [0, 1]]}])
def test_limits_refuse(value):
    with pytest.raises(ValueError, match="limits"):
        BodyValues.read({"limits": value})


# -- putting turns into their boxes --

def test_an_elbow_turned_back_is_put_on_its_edge_and_one_turned_forward_is_left_as_it_is():
    b = body()
    assert b.limits is not None
    limits = b.limits
    k = int(np.flatnonzero(limits.joints == b.joint_of["leftLowerArm"])[0])
    back = turn_of(b, "leftLowerArm", about("y", 30))  # the forearm (+X) toward -Z: backward
    forward = turn_of(b, "leftLowerArm", about("y", -60))
    q = np.repeat([[0.0, 0.0, 0.0, 1.0]], len(limits), axis=0)
    for given, outside, degrees in ((back, True, 30.0), (forward, False, 0.0)):
        q[k] = given[0]
        held, out, _ = limits.clamp(q)
        assert bool(out[k]) is outside and not out[np.arange(len(limits)) != k].any()
        assert limits.beyond(q)[k] == pytest.approx(degrees, abs=1e-6)
        assert limits.beyond(held)[k] == pytest.approx(0.0, abs=1e-6)
        if not outside:
            assert np.array_equal(held[k], q[k])
    q[k] = back[0]
    edge = limits.clamp(q)[0][k]
    assert abs(np.dot(edge, [0.0, 0.0, 0.0, 1.0])) == pytest.approx(1.0, abs=1e-9)  # straight: the rest of the forearm


def test_a_clamp_of_some_rows_puts_them_into_their_boxes_as_a_clamp_of_all_does():
    b = body()
    assert b.limits is not None
    limits = b.limits
    q = np.random.default_rng(3).normal(size=(len(limits), 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rows = np.array([len(limits) - 1, 0, len(limits) // 2])
    whole, out, side = limits.clamp(q)
    some, some_out, some_side = limits.clamp_rows(q[rows], rows)
    assert out[rows].any()  # some of them were outside
    assert np.allclose(some, whole[rows])
    assert np.array_equal(some_out, out[rows]) and np.array_equal(some_side, side[rows])


def test_a_clamp_of_one_turn_in_floats_is_the_clamp_of_its_row():
    b = body()
    assert b.limits is not None
    limits = b.limits
    rng = np.random.default_rng(5)
    q = rng.normal(size=(len(limits), 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    small = rng.normal(scale=0.05, size=(len(limits), 3))  # most turns a grab makes are within the boxes
    q = np.concatenate([q, np.concatenate([small, np.sqrt(1.0 - np.sum(small**2, axis=1, keepdims=True))], axis=1)])
    rows = np.concatenate([np.arange(len(limits))] * 2)
    whole, out, _ = limits.clamp_rows(q, rows)
    assert out.any() and not out.all()
    for k, row in enumerate(rows.tolist()):
        x, y, z, w = q[k].tolist()
        one = limits.clamp_turn((x, y, z, w), row)
        assert np.allclose(one, whole[k], atol=1e-12)
        if not out[k]:
            assert one == (x, y, z, w)  # within: as it is


def test_the_right_elbow_bends_the_other_way_round():
    b = body()
    assert b.limits is not None
    k = int(np.flatnonzero(b.limits.joints == b.joint_of["rightLowerArm"])[0])
    q = np.repeat([[0.0, 0.0, 0.0, 1.0]], len(b.limits), axis=0)
    q[k] = turn_of(b, "rightLowerArm", about("y", 60))[0]  # the forearm (-X) toward +Z: forward
    assert b.limits.beyond(q)[k] == pytest.approx(0.0, abs=1e-6)
    q[k] = turn_of(b, "rightLowerArm", about("y", -20))[0]
    assert b.limits.beyond(q)[k] == pytest.approx(20.0, abs=1e-6)


def test_a_vrm_0_thumb_is_read_by_its_vrm_1_name_and_the_hips_and_roots_have_no_limit():
    vrm0 = Body(joint_table(arm_doc(vrm0=True)), BodyValues.read({"limits": True}))
    vrm1 = body()
    assert vrm0.limits is not None and vrm1.limits is not None
    assert list(vrm0.limits.joints) == list(vrm1.limits.joints)
    assert np.array_equal(vrm0.limits.low, vrm1.limits.low)
    assert vrm1.joint_of["hips"] not in vrm1.limits.joints


def test_a_model_without_limits_has_none():
    assert body(limits=None).limits is None
    assert body(limits=False).limits is None


# -- the solver --

def solve(b: Body, seconds: float, targets: np.ndarray, forces: np.ndarray) -> tuple[Solver, list[np.ndarray]]:
    solver = Solver(b, HZ)
    poses = []
    for _ in range(round(seconds * HZ)):
        solver.advance(1.0 / HZ, targets, forces, 4)
        poses.append(solver.pose())
    return solver, poses


def test_a_target_beyond_the_range_drives_the_joint_to_its_edge_only():
    b = body()
    targets = np.zeros((b.size, 4))
    joint = b.joint_of["leftLowerArm"]
    targets[joint] = turn_of(b, "leftLowerArm", about("y", 40))[0]  # 40 degrees backward
    _, poses = solve(b, 1.5, targets, np.zeros((b.size, 3)))
    assert max(beyond(b, p) for p in poses) < WITHIN
    free = body(limits=None)
    _, loose = solve(free, 1.5, targets, np.zeros((free.size, 3)))
    assert beyond(free, loose[-1]) > 30.0  # without limits it bends back as asked


def test_a_force_does_not_bend_an_elbow_or_a_finger_backward():
    b = body()
    forces = np.zeros((b.size, 3))
    forces[b.joint_of["leftLowerArm"]] = [0.0, 0.0, -40.0]  # pushes the forearm toward -Z: backward
    forces[b.joint_of["leftIndexProximal"]] = [0.0, 2.0, 0.0]  # pushes the finger up: backward
    solver, poses = solve(b, 1.5, np.zeros((b.size, 4)), forces)
    assert max(beyond(b, p) for p in poses) < WITHIN
    assert solver.held > 0
    free = body(limits=None)
    _, loose = solve(free, 1.5, np.zeros((free.size, 4)), forces)
    assert max(beyond(free, p) for p in loose) > 5.0  # without limits the same push bends them back
    assert solver.resets == 0


def test_a_target_within_the_range_is_reached_as_without_limits_and_a_lagging_finger_is_not_bent_back():
    targets = np.zeros((body().size, 4))
    b, free = body(), body(limits=None)
    targets[b.joint_of["leftLowerArm"]] = turn_of(b, "leftLowerArm", about("y", -70))[0]
    targets[b.joint_of["leftUpperArm"]] = turn_of(b, "leftUpperArm", about("z", -60))[0]  # the arm swings down
    _, poses = solve(b, 1.5, targets, np.zeros((b.size, 3)))
    _, loose = solve(free, 1.5, targets, np.zeros((free.size, 3)))
    for bone in ("leftUpperArm", "leftLowerArm"):
        joint = b.joint_of[bone]
        assert abs(np.dot(poses[-1][joint], loose[-1][joint])) == pytest.approx(1.0, abs=1e-6)
    assert max(beyond(b, p) for p in poses) < WITHIN
    assert max(beyond(free, p) for p in loose) > WITHIN  # the finger lags as the hand swings down: it bends back


def test_joint_limits_of_no_bones_is_empty():
    limits = JointLimits.of({}, np.zeros((0, 4)), HUMAN, np.zeros(0, dtype=bool))
    assert len(limits) == 0


def test_a_turn_reads_as_a_twist_and_a_swing_and_back():
    rng = np.random.default_rng(3)
    r = rng.uniform(-1.4, 1.4, (500, 3))
    axis = rng.integers(0, 3, 500)
    assert np.allclose(readings(turns_of(r, axis), axis), r, atol=1e-9)
    small = rng.uniform(-0.01, 0.01, (50, 3))  # a small turn reads as its rotation vector
    assert np.allclose(readings(rotations_of(small), axis[:50]), small, atol=1e-4)


def test_a_bent_elbow_that_turns_its_forearm_is_not_bent_sideways():
    q = quat_mul(about("y", -120.0), about("x", 60.0))  # bent 120° about Y, the forearm turned 60° about its own X
    assert abs(np.degrees(rotation_vectors(q))[0, 2]) > 60.0  # read as a rotation vector, it is bent sideways
    assert np.degrees(readings(q, np.array([0])))[0] == pytest.approx([60.0, -120.0, 0.0], abs=1e-9)
    limits = JointLimits(np.array([0]), np.radians([[-90.0, -150.0, -15.0]]), np.radians([[90.0, 0.0, 15.0]]),
                         np.eye(3)[None], np.array([twist_axis("leftLowerArm")]))
    assert limits.beyond(q)[0] == 0.0
    held, outside, _ = limits.clamp(q)
    assert not outside[0] and np.allclose(held, q)


def test_each_bone_twists_about_the_axis_it_lies_along():
    assert [twist_axis(b) for b in ("leftUpperArm", "rightLowerArm", "leftHand", "rightIndexProximal",
                                    "leftThumbMetacarpal", "leftShoulder")] == [0] * 6
    assert [twist_axis(b) for b in ("spine", "neck", "head", "leftUpperLeg", "rightLowerLeg")] == [1] * 5
    assert [twist_axis(b) for b in ("leftFoot", "rightToes", "leftEye", "jaw")] == [2] * 4
