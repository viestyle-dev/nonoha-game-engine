"""Joint constraints (VRM's VRMC_node_constraint): read from a model into its joint table, solved after the joints, and
written in the pose Articulation gives.

The model is an arm: Root > Shoulder > (UpperArm > (LowerArm, Twist), Aim > Sleeve, Copy). Aim turns its +X to the
lower arm, Twist takes half of the upper arm's turn about X, Copy half of its whole turn.
"""

import math

import numpy as np
import pytest

from nonoha_game_engine.articulation import (
    WXYZ_TO_XYZW,
    Body,
    BodyValues,
    Grabs,
    Solver,
    quat_mul,
    quat_rotate,
    unit_rotations,
)
from nonoha_game_engine.joint_constraints import (
    JointConstraints,
    from_to,
    rotate,
    toward,
    twist,
)
from nonoha_game_engine.skeleton import joint_table

ROOT, SHOULDER, UPPER, AIM, COPY, LOWER, TWIST, SLEEVE = range(8)  # joints of the table, in its order
HZ = 60.0


def about(axis: str, degrees: float) -> list[float]:
    half = math.radians(degrees) / 2
    q = [0.0, 0.0, 0.0, math.cos(half)]
    q["xyz".index(axis)] = math.sin(half)
    return q


def arm_doc(constraints: dict[int, dict] | None = None) -> dict:
    """The arm as a glTF; ``constraints`` (node -> its ``constraint``) replaces the three of the docstring."""
    nodes = [
        {"name": "Root", "children": [1]},
        {"name": "Shoulder", "translation": [0.1, 1.0, 0.0], "children": [2, 4, 5]},
        {"name": "UpperArm", "translation": [0.1, 0.0, 0.0], "rotation": about("y", 10), "children": [3, 6]},
        {"name": "LowerArm", "translation": [0.3, 0.0, 0.0]},
        {"name": "Aim", "translation": [0.05, 0.0, 0.0], "children": [7]},
        {"name": "Copy", "translation": [0.0, 0.1, 0.0]},
        {"name": "Twist", "translation": [0.15, 0.0, 0.0]},
        {"name": "Sleeve", "translation": [0.1, -0.05, 0.0]},
        {"name": "Loose", "translation": [0.0, 0.0, 0.1]},
    ]
    nodes[0]["children"].append(8)
    if constraints is None:
        constraints = {4: {"aim": {"source": 3, "aimAxis": "PositiveX"}},
                       6: {"roll": {"source": 2, "rollAxis": "X", "weight": 0.5}},
                       5: {"rotation": {"source": 2, "weight": 0.5}},
                       8: {"rotation": {"source": 2}}}  # Loose is not a joint: not read
    for node, constraint in constraints.items():
        nodes[node]["extensions"] = {"VRMC_node_constraint": {"specVersion": "1.0", "constraint": constraint}}
    return {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": [0, 1, 2, 3, 4, 5, 6, 7]}]}


def frames(table, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions and rotations of the joints in the model's frame for ``pose`` (relative to the rest rotations)."""
    n = len(table)
    positions, rotations = np.zeros((n, 3)), np.zeros((n, 4))
    for i in range(n):
        local = quat_mul(np.array(table.rotations[i]), pose[i])
        up = table.parents[i]
        if up < 0:
            positions[i], rotations[i] = table.offsets[i], local
        else:
            positions[i] = positions[up] + quat_rotate(rotations[up], np.array(table.offsets[i]))
            rotations[i] = quat_mul(rotations[up], local)
    return positions, rotations


def solve(table, turns: dict[int, list[float]]) -> np.ndarray:
    """The pose with ``turns`` (joint -> rotation) and the constraints applied."""
    rows = [(0.0, 0.0, 0.0, 1.0)] * len(table)
    for joint, q in turns.items():
        rows[joint] = (q[0], q[1], q[2], q[3])
    given = JointConstraints(table.constraints, table.parents, table.offsets, table.rotations).apply(rows)
    assert list(given) == [c.joint for c in table.constraints]
    rows = [given.get(joint, q) for joint, q in enumerate(rows)]
    return np.array(rows)


def degrees_between(a, b) -> float:
    """The angle of the turn from ``a`` to ``b``, in degrees, read from the axis part of that turn with atan2. The acos
    of the two rotations' dot loses half the digits near 0: one rounding of the dot reads as about 1e-6 degrees."""
    turn = quat_mul(unit_rotations(np.array(a, dtype=float)) * np.array([-1.0, -1.0, -1.0, 1.0]),
                    unit_rotations(np.array(b, dtype=float)))
    return math.degrees(2.0 * math.atan2(float(np.linalg.norm(turn[:3])), abs(float(turn[3]))))


# -- reading --

def test_table_reads_the_constraints_of_joints_and_leaves_out_a_node_no_skin_moves():
    table = joint_table(arm_doc())
    assert table.names[AIM] == "Aim" and table.names[TWIST] == "Twist"
    read = {c.joint: c for c in table.constraints}
    assert set(read) == {AIM, COPY, TWIST}
    assert (read[AIM].kind, read[AIM].source, read[AIM].axis, read[AIM].weight) == ("aim", LOWER, (1.0, 0.0, 0.0), 1.0)
    assert (read[TWIST].kind, read[TWIST].source, read[TWIST].axis, read[TWIST].weight) == ("roll", UPPER, (1.0, 0.0, 0.0), 0.5)
    assert read[TWIST].source_rest == pytest.approx(about("y", 10))
    assert (read[COPY].kind, read[COPY].source, read[COPY].weight) == ("rotation", UPPER, 0.5)


def test_a_constraint_comes_after_the_one_that_turns_its_source_or_what_is_above_it():
    # Copy takes Aim's turn and Twist rolls with Copy: Aim, then Copy, then Twist, whatever the order of the nodes
    table = joint_table(arm_doc({5: {"rotation": {"source": 4}}, 4: {"aim": {"source": 3, "aimAxis": "PositiveX"}},
                                 6: {"roll": {"source": 5, "rollAxis": "X"}}}))
    assert [c.joint for c in table.constraints] == [AIM, COPY, TWIST]


@pytest.mark.parametrize(("constraints", "message"), [
    ({4: {"aim": {"source": 3, "aimAxis": "PositiveX"}, "roll": {"source": 3, "rollAxis": "X"}}}, "one of roll"),
    ({4: {"aim": {"source": 3, "aimAxis": "X"}}}, "aim axis is one of PositiveX"),
    ({6: {"roll": {"source": 2, "rollAxis": "PositiveX"}}}, "roll axis is one of X, Y, Z"),
    ({5: {"rotation": {"source": 2, "weight": 1.5}}}, "weight is from 0 to 1"),
    ({5: {"rotation": {"source": 5}}}, "not its own node"),
    ({5: {"rotation": {"source": 6}}, 6: {"rotation": {"source": 5}}}, "wait on each other"),
])
def test_table_refuses_a_constraint_out_of_the_extension(constraints, message):
    with pytest.raises(ValueError, match=message):
        joint_table(arm_doc(constraints))


# -- solving --

def test_the_rest_pose_gives_the_rest_rotations_of_a_roll_and_a_rotation():
    pose = solve(joint_table(arm_doc()), {})
    for joint in (COPY, TWIST):
        assert degrees_between(pose[joint], [0, 0, 0, 1]) < 1e-6


def test_rotation_takes_the_weight_of_the_source_turn():
    pose = solve(joint_table(arm_doc()), {UPPER: about("z", 80)})
    assert degrees_between(pose[COPY], about("z", 40)) < 1e-6


def test_roll_takes_the_turn_about_its_axis_and_leaves_the_swing():
    doc = arm_doc()
    doc["nodes"][6]["rotation"] = about("y", 10)  # the source's rest rotation: its X is the destination's X
    table = joint_table(doc)
    rolled = solve(table, {UPPER: about("x", 60)})
    assert degrees_between(rolled[TWIST], about("x", 30)) < 1e-6
    swung = solve(table, {UPPER: about("z", 70)})
    assert degrees_between(swung[TWIST], [0, 0, 0, 1]) < 1e-6
    both = solve(table, {UPPER: quat_mul(np.array(about("z", 70)), np.array(about("x", 60))).tolist()})
    assert degrees_between(both[TWIST], about("x", 30)) < 1e-6


def test_roll_reads_the_source_turn_in_the_destination_rest_frame():
    # the source rests turned 90° about Y, the destination not: the source's Z is the destination's X
    doc = arm_doc({6: {"roll": {"source": 2, "rollAxis": "X"}}})
    doc["nodes"][2]["rotation"] = about("y", 90)
    table = joint_table(doc)
    pose = solve(table, {UPPER: about("z", 40)})
    assert degrees_between(pose[TWIST], about("x", 40)) < 1e-6


def test_aim_turns_its_axis_to_the_source_in_the_model_frame():
    table = joint_table(arm_doc())
    for turn in (about("z", 90), about("y", -45), quat_mul(np.array(about("z", 30)), np.array(about("y", 60))).tolist()):
        pose = solve(table, {UPPER: turn})
        positions, rotations = frames(table, pose)
        wanted = positions[LOWER] - positions[AIM]
        wanted /= np.linalg.norm(wanted)
        assert np.allclose(quat_rotate(rotations[AIM], np.array([1.0, 0.0, 0.0])), wanted, atol=1e-9)


def test_aim_follows_its_parent_turned_too():
    table = joint_table(arm_doc())
    pose = solve(table, {SHOULDER: about("y", 30), UPPER: about("z", 50)})
    positions, rotations = frames(table, pose)
    wanted = (positions[LOWER] - positions[AIM]) / np.linalg.norm(positions[LOWER] - positions[AIM])
    assert np.allclose(quat_rotate(rotations[AIM], np.array([1.0, 0.0, 0.0])), wanted, atol=1e-9)


def test_a_constraint_reads_the_rotation_another_gave_its_source():
    table = joint_table(arm_doc({5: {"rotation": {"source": 4}}, 4: {"aim": {"source": 3, "aimAxis": "PositiveX"}}}))
    pose = solve(table, {UPPER: about("z", 60)})
    assert degrees_between(pose[AIM], [0, 0, 0, 1]) > 30
    assert degrees_between(pose[COPY], pose[AIM]) < 1e-6


def test_twist_is_the_turn_left_when_the_shortest_swing_of_the_axis_is_taken_off():
    rng = np.random.default_rng(7)
    for q in unit_rotations(rng.normal(size=(20, 4))):
        q = q if q[3] >= 0 else -q
        x, y, z, w = (float(v) for v in q)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            swing = from_to(axis, rotate((x, y, z, w), axis))
            wanted = quat_mul(np.array(swing) * np.array([-1, -1, -1, 1]), q)
            assert degrees_between(twist((x, y, z, w), axis), wanted) < 1e-6


def test_from_to_and_toward():
    q = from_to((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert degrees_between(q, about("z", 90)) < 1e-6
    q = from_to((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))  # opposite: half a turn
    assert np.allclose(quat_rotate(np.array(q), np.array([1.0, 0.0, 0.0])), [-1.0, 0.0, 0.0])
    x, y, z, w = about("x", 100)
    assert degrees_between(toward((x, y, z, w), 0.25), about("x", 25)) < 1e-6
    assert toward((x, y, z, w), 0.0) == (0.0, 0.0, 0.0, 1.0)


# -- in the solver --

def test_the_solver_writes_the_constraints_from_the_solved_pose_and_drives_their_bodies():
    table = joint_table(arm_doc())
    solver = Solver(Body(table, BodyValues.read({})), HZ)
    targets = np.zeros((solver.body.size, 4))
    targets[UPPER] = about("z", 80)
    targets[COPY] = about("x", 90)  # a constrained joint's target is not read
    for _ in range(round(2 * HZ)):
        solver.advance(1.0 / HZ, targets, np.zeros((solver.body.size, 3)), 4)
    pose = solver.pose()
    assert degrees_between(pose[UPPER], about("z", 80)) < 2.0
    assert degrees_between(pose[COPY], toward(tuple(pose[UPPER].tolist()), 0.5)) < 1e-6
    positions, rotations = frames(table, pose)
    wanted = (positions[LOWER] - positions[AIM]) / np.linalg.norm(positions[LOWER] - positions[AIM])
    assert np.allclose(quat_rotate(rotations[AIM], np.array([1.0, 0.0, 0.0])), wanted, atol=1e-6)
    # the bodies of the constrained joints follow their rotations, so the sleeve hung on Aim turns with it
    for joint in (AIM, COPY):
        address = solver.qpos[int(np.flatnonzero(solver.body.moving == joint)[0])]
        assert degrees_between(solver.data.qpos[address][WXYZ_TO_XYZW], pose[joint]) < 2.0


def test_the_frames_of_the_pose_are_those_a_page_draws_and_leave_the_solved_state_as_it_was():
    # the arm swings up while the constrained joints follow it: MuJoCo's frames after a step are a step behind and its
    # constrained bodies only driven toward their rotations, the pose's frames are those of the pose as it is drawn
    table = joint_table(arm_doc())
    solver = Solver(Body(table, BodyValues.read({})), HZ)
    targets = np.zeros((solver.body.size, 4))
    behind = 0.0
    for k in range(round(HZ / 2)):
        targets[UPPER] = about("z", 160.0 * k / HZ)
        solver.advance(1.0 / HZ, targets, np.zeros((solver.body.size, 3)), 4)
        solved = solver.frames()
        positions, rotations = solver.pose_frames()
        drawn_at, drawn_turn = frames(table, solver.pose())
        assert np.abs(positions - drawn_at).max() < 1e-9
        assert max(degrees_between(a, b) for a, b in zip(rotations, drawn_turn, strict=True)) < 1e-6
        assert all(np.array_equal(a, b) for a, b in zip(solver.frames(), solved, strict=True))
        behind = max(behind, float(np.abs(solved[0] - drawn_at).max()))
    assert behind > 1e-3  # what RayHit tested before: the solved bodies a step behind, the sleeve off its constraint


# -- grabs of constrained joints --

def test_a_joint_a_constraint_swings_follows_the_joint_that_swings_it():
    # Aim points at the lower arm: it swings with the upper arm; Sleeve hangs on Aim and only rolls; Twist rolls with
    # the upper arm it hangs on (the joints above it swing it); Copy takes the upper arm's turn
    constraints = {4: {"aim": {"source": 3, "aimAxis": "PositiveX"}},
                   5: {"rotation": {"source": 2, "weight": 0.5}},
                   6: {"roll": {"source": 2, "rollAxis": "X", "weight": 0.5}},
                   7: {"roll": {"source": 2, "rollAxis": "X", "weight": 0.5}}}
    doc = arm_doc(constraints)
    doc["nodes"][4]["translation"] = doc["nodes"][5]["translation"] = [0.1, 0.0, 0.0]  # Aim and Copy on the upper arm
    assert Body(joint_table(doc), BodyValues.read({})).follows.tolist() == \
        [ROOT, SHOULDER, UPPER, UPPER, UPPER, LOWER, TWIST, UPPER]
    # an aim and a rotation away from the joint they follow (5 and 14 cm) swing about their own place: their own, and
    # so the sleeve under the aim
    assert Body(joint_table(arm_doc(constraints)), BodyValues.read({})).follows.tolist() == list(range(8))


def held_at(solver: Solver, joint: int, point: np.ndarray) -> np.ndarray:
    positions, rotations = solver.frames()
    return positions[joint] + quat_rotate(rotations[joint], point)


def sleeve_doc() -> dict:
    """The arm with its aim at the upper arm's place (as a VRM's sleeve and shoulder aims are): Aim, under the
    shoulder, points at the lower arm; Sleeve hangs on Aim and rolls with the upper arm."""
    doc = arm_doc({4: {"aim": {"source": 3, "aimAxis": "PositiveX"}},
                   7: {"roll": {"source": 2, "rollAxis": "X", "weight": 0.5}}})
    doc["nodes"][4]["translation"] = [0.1, 0.0, 0.0]
    return doc


def grab_of(joint: int, point: np.ndarray, way: np.ndarray, on: int | None = None) -> tuple[float, float, float, int]:
    """A grab of ``point`` of ``joint`` (its frame) by a finger ``way`` off where it rests, 1.5 s, then 3 s let go
    (``on``: the same point held on that joint instead, taken where it rests): how far the point is from the finger,
    the upper arm's turn (degrees) at the grab's end, how far the point is from its rest 3 s after, and the solver's
    resets."""
    solver = Solver(Body(joint_table(sleeve_doc()), BodyValues.read({})), HZ)
    n = solver.body.size
    targets = np.zeros((n, 4))
    targets[:, 3] = 1.0
    for _ in range(round(0.5 * HZ)):
        solver.advance(1.0 / HZ, targets, np.zeros((n, 3)), 4)
    rest = held_at(solver, joint, point)
    if on is not None:
        positions, rotations = solver.frames()
        joint, point = on, quat_rotate(rotations[on] * np.array([-1.0, -1.0, -1.0, 1.0]), rest - positions[on])
    finger = rest + way
    grabs = Grabs(np.array([joint, -1]), np.array([point, point]), np.array([finger, finger]))
    for _ in range(round(1.5 * HZ)):
        solver.advance(1.0 / HZ, targets, np.zeros((n, 3)), 4, grabs=grabs)
    off = float(np.linalg.norm(held_at(solver, joint, point) - finger))
    turn = degrees_between(solver.pose()[UPPER], (0.0, 0.0, 0.0, 1.0))
    for _ in range(round(3.0 * HZ)):
        solver.advance(1.0 / HZ, targets, np.zeros((n, 3)), 4)
    return off, turn, float(np.linalg.norm(held_at(solver, joint, point) - rest)), solver.resets


@pytest.mark.parametrize(("joint", "point"), [(AIM, (0.15, 0.0, 0.0)), (SLEEVE, (0.04, 0.0, 0.0))])
def test_a_grab_of_a_joint_a_constraint_swings_turns_the_arm_it_follows(joint, point):
    # a point of the aim or of the sleeve hung on it (under the shoulder in the joints' tree, swung by the upper arm)
    # drawn down and forward: the upper arm turns as when the upper arm is grabbed at the same place, not only the
    # shoulder above the aim (before: the upper arm 0°, the shoulder alone 20°)
    way = np.array([0.0, -0.08, 0.04])
    off, turn, back, resets = grab_of(joint, np.array(point), way)
    arm_off, arm_turn, _, _ = grab_of(joint, np.array(point), way, on=UPPER)
    assert turn > 5.0 and abs(turn - arm_turn) < 0.5
    assert off < 0.03 and abs(off - arm_off) < 0.01
    assert back < 0.005 and resets == 0


@pytest.mark.parametrize(("touch", "touched"), [
    (["UpperArm", "LowerArm"], {UPPER, LOWER, TWIST}),  # the twist hangs on the upper arm and follows it: the arm's
    (["Shoulder", "UpperArm", "LowerArm"], {SHOULDER, UPPER, LOWER, TWIST, AIM, COPY}),  # the aim and copy too
    (["LowerArm"], {LOWER}),  # the twist hangs on an upper arm no one may touch: not the twist either
])
def test_a_joint_a_constraint_turns_may_be_touched_where_the_joint_it_hangs_on_and_its_source_may(touch, touched):
    # a VRM's twist bone at the back of an elbow is named for neither arm (J_Roll_L_Elbow): its skin is the arm's
    # where the arm may be touched; a joint under it that no constraint turns (Sleeve) goes by its name
    body = Body(joint_table(arm_doc()), BodyValues.read({"touch": touch}))
    assert set(np.flatnonzero(body.touch).tolist()) == touched
