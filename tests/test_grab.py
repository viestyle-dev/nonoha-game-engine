"""Grabs (``JointGrabs``): a point of a joint's body drawn toward a finger, in the same solver as the joints."""

import numpy as np
from test_articulation import (  # noqa: F401  # world_of: a fixture
    FOREARM_IN,
    HEAD,
    HZ,
    SPINE,
    about_y,
    about_z,
    angle,
    arm_doc,
    model_doc,
    tick,
    world_of,
)

from nonoha_game_engine.articulation import (
    GRAB_LIGHT,
    GRAB_REACH,
    GRAB_TURNERS,
    ArticulationSystem,
    Body,
    BodyValues,
    Grabs,
    Solver,
    quat_rotate,
)
from nonoha_game_engine.joint_limits import HUMAN
from nonoha_game_engine.skeleton import joint_table

POINT = np.array([0.0, 0.1, 0.0])  # 10 cm up the head's body (the head's frame)


def held_point(solver: Solver, joint: int) -> np.ndarray:
    """Where ``POINT`` of ``joint`` is in the model's frame after the last step."""
    positions, rotations = solver.frames()
    x, y, z, w = rotations[joint]
    q = np.array([x, y, z])
    return positions[joint] + POINT + 2.0 * np.cross(q, np.cross(q, POINT) + w * POINT)


def grab_run(seconds: float, finger: np.ndarray | None, solver: Solver | None = None, joint: int = HEAD,
             point: np.ndarray = POINT) -> Solver:
    """``seconds`` of ticks of a solver whose ``joint`` is held at ``point`` by a finger at ``finger`` (None: let go)."""
    solver = solver or Solver(Body(joint_table(model_doc()), BodyValues.read({})), HZ)
    n = solver.body.size
    grabs = None if finger is None else Grabs(np.array([joint, -1]), np.array([point, point]),
                                              np.array([finger, finger]))
    for _ in range(round(seconds * HZ)):
        solver.advance(1.0 / HZ, np.zeros((n, 4)), np.zeros((n, 3)), 4, grabs=grabs)
    return solver


def test_a_grab_draws_its_point_to_the_finger_and_the_body_goes_back_when_let_go():
    rest = held_point(grab_run(0.5, None), HEAD)
    finger = rest + np.array([0.08, -0.03, 0.0])  # in the reach of the spine and the head (straight, they are 2 cm short)
    solver = grab_run(1.5, finger)
    assert np.linalg.norm(held_point(solver, HEAD) - finger) < 0.005
    assert angle(solver.pose()[SPINE]) > 1.0  # the spine bends to bring the head there: one body
    grab_run(3.0, None, solver=solver)
    assert np.linalg.norm(held_point(solver, HEAD) - rest) < 0.005
    assert solver.resets == 0


def test_a_finger_far_off_draws_as_from_the_reach_and_the_solver_stays_stable():
    rest = held_point(grab_run(0.5, None), HEAD)
    way = np.array([1.0, 0.0, 0.0])
    far, near = grab_run(0.5, None), grab_run(0.5, None)
    grab_run(2.0 / HZ, rest + 5.0 * way, solver=far)  # the targets of a tick drive the body in the next
    grab_run(2.0 / HZ, rest + GRAB_REACH * way, solver=near)
    assert np.allclose(far.pose(), near.pose(), atol=1e-9)  # as a finger at the reach
    assert np.linalg.norm(held_point(far, HEAD) - rest) > 0.005  # and it draws
    grab_run(1.0, rest + 5.0 * way, solver=far)
    assert far.resets == 0
    assert np.all(np.isfinite(far.pose()))
    assert float((held_point(far, HEAD) - rest) @ way) > 0.05  # the spine and the head lean toward it


HAND_POINT = np.array([0.03, 0.0, 0.0])  # 3 cm out along the left hand (the arm of arm_doc lies along +X)


def hand_at(solver: Solver, hand: int) -> np.ndarray:
    positions, rotations = solver.frames()
    return positions[hand] + quat_rotate(rotations[hand], HAND_POINT)


def test_a_grab_turns_the_arm_toward_the_finger_with_the_limits_and_the_body_stays_stable():
    body = Body(joint_table(arm_doc()), BodyValues.read({"limits": True}))
    hand = body.joint_of["leftHand"]
    limits = body.limits_of(dict(HUMAN))
    solver = Solver(body, HZ)
    rest = hand_at(grab_run(0.5, None, solver, hand, HAND_POINT), hand)
    forward = rest + np.array([-0.1, 0.0, 0.15])  # in reach: the elbow bends and the shoulder turns
    grab_run(1.5, forward, solver, hand, HAND_POINT)
    assert np.linalg.norm(hand_at(solver, hand) - forward) < 0.02
    for finger in (rest + np.array([-0.2, 0.0, -0.25]),  # behind the shoulder: the elbow would bend backward
                   rest + np.array([-0.5, 0.0, 0.0]),  # into the chest
                   rest + np.array([0.0, 0.3, 0.0])):  # up
        grab_run(1.0, finger, solver, hand, HAND_POINT)
        assert float(limits.beyond(solver.pose()[limits.joints]).max()) < 1.0  # degrees
    grab_run(3.0, None, solver, hand, HAND_POINT)
    assert np.linalg.norm(hand_at(solver, hand) - rest) < 0.01
    assert solver.resets == 0


def test_a_grab_turns_only_the_joints_above_it_within_their_limits_and_its_turns_go_when_let_go():
    body = Body(joint_table(arm_doc()), BodyValues.read({"limits": True}))
    hand = body.joint_of["leftHand"]
    limits = body.limits_of(dict(HUMAN))
    solver = Solver(body, HZ)
    targets = np.zeros((body.size, 4))
    targets[:, 3] = 1.0
    root = solver.root()
    rest = solver.reach.reached(targets, root, hand, HAND_POINT)
    path, j = set(), hand  # the hand and the joints above it
    while j >= 0:
        path.add(j)
        j = int(body.parents[j])
    for finger in (rest + np.array([-0.1, 0.0, 0.15]), rest + np.array([-0.2, 0.0, -0.25])):  # before, behind
        out = solver.reach.aim(targets, solver.pose(), root, [(0, hand, HAND_POINT, finger)])
        changed = set(np.flatnonzero(np.any(np.abs(out - targets) > 1e-9, axis=1)).tolist())
        turned = changed & path
        assert 0 < len(turned) <= GRAB_TURNERS
        assert not changed & set(body.roots.tolist())
        assert not changed & set(body.constrained.tolist())
        # off the path, only humanoid limbs hung on a turned joint above the hand change (they keep hanging)
        assert {int(body.parents[j]) for j in changed - path} <= turned - {hand}
        reached = solver.reach.reached(out, root, hand, HAND_POINT)
        assert np.linalg.norm(reached - finger) < np.linalg.norm(rest - finger)  # one pass: on its way
        assert float(limits.beyond(out[limits.joints]).max()) < 1e-3  # degrees
        assert solver.reach.turning
        solver.reach.aim(targets, solver.pose(), root, [])
        assert not solver.reach.turning


def two_finger_doc() -> dict:
    """``arm_doc`` with a second finger on the left hand (``leftMiddleProximal``, 2 cm before the index finger)."""
    doc = arm_doc()
    nodes = doc["nodes"]
    nodes[6]["children"].append(len(nodes))
    nodes.append({"name": "Middle.L", "translation": [0.06, 0.0, 0.02]})
    doc["skins"][0]["joints"] = list(range(len(nodes)))
    doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["leftMiddleProximal"] = {"node": len(nodes) - 1}
    return doc


FINGER_POINT = np.array([0.02, 0.0, 0.0])  # 2 cm out along the left index finger


def changed_by(solver: Solver, targets: np.ndarray, joint: int, point: np.ndarray, move: np.ndarray) -> set[int]:
    """The joints whose targets one pass of a grab of ``point`` of ``joint`` by a finger ``move`` off it changes."""
    root = solver.root()
    finger = solver.reach.reached(targets, root, joint, point) + move
    out = solver.reach.aim(targets, solver.pose(), root, [(0, joint, point, finger)])
    return set(np.flatnonzero(np.any(np.abs(out - targets) > 1e-9, axis=1)).tolist())


def test_a_grab_of_a_finger_turns_what_a_grab_of_its_hand_turns_and_the_fingers_keep_their_targets():
    """A finger's joint carries too little to move the arm (``GRAB_LIGHT``): a grab of the index finger turns the hand
    and the joints above it as high as a grab of the hand does (up to the chest), and the finger and the hand's other
    finger keep their targets (turned, the finger only bent into its limits; kept in the model's frame, the other
    finger swung against the hand)."""
    body = Body(joint_table(two_finger_doc()), BodyValues.read({"limits": True}))
    hand, index, middle, chest = (body.joint_of[b] for b in ("leftHand", "leftIndexProximal", "leftMiddleProximal",
                                                             "chest"))
    assert body.carried[index] < GRAB_LIGHT * body.carried.max() <= body.carried[hand]
    targets = np.zeros((body.size, 4))
    targets[:, 3] = 1.0
    for move in (np.array([-0.1, 0.0, 0.15]), np.array([0.0, 0.2, 0.05])):  # before, up
        by_hand = changed_by(Solver(body, HZ), targets, hand, HAND_POINT, move)
        by_finger = changed_by(Solver(body, HZ), targets, index, FINGER_POINT, move)
        assert chest in by_finger
        assert not {index, middle} & by_finger
        assert by_finger == by_hand


def test_a_light_joint_with_no_limits_is_turned_by_its_grab():
    """A light joint with no limits (a lock of hair on springs) bends toward the finger as before: only a light joint
    with limits keeps its target; the other finger, hung on the grab's way below the deepest joint turned, goes with
    the hand."""
    body = Body(joint_table(two_finger_doc()), BodyValues.read({}))
    index, middle = body.joint_of["leftIndexProximal"], body.joint_of["leftMiddleProximal"]
    targets = np.zeros((body.size, 4))
    targets[:, 3] = 1.0
    by_finger = changed_by(Solver(body, HZ), targets, index, FINGER_POINT, np.array([-0.1, 0.0, 0.15]))
    assert index in by_finger
    assert middle not in by_finger


def finger_at(solver: Solver, joint: int, point: np.ndarray) -> np.ndarray:
    positions, rotations = solver.frames()
    return positions[joint] + quat_rotate(rotations[joint], point)


def test_a_pulled_finger_brings_the_hand_the_arm_and_the_chest_as_a_pulled_hand_does():
    """Over ticks, a finger pulled 15 cm forward and 10 cm out comes within 2 cm of where it is drawn, the chest turns
    toward it as for a grab of the hand, the finger keeps the bend its target gives it, and all go back when let go."""
    body = Body(joint_table(two_finger_doc()), BodyValues.read({"limits": True}))
    hand, index, chest = body.joint_of["leftHand"], body.joint_of["leftIndexProximal"], body.joint_of["chest"]
    move = np.array([-0.1, 0.0, 0.15])
    turned = {}
    for joint, point in ((hand, HAND_POINT), (index, FINGER_POINT)):
        solver = Solver(body, HZ)
        rest = finger_at(grab_run(0.5, None, solver, joint, point), joint, point)
        grab_run(1.5, rest + move, solver, joint, point)
        assert np.linalg.norm(finger_at(solver, joint, point) - (rest + move)) < 0.02
        turned[joint] = angle(solver.pose()[chest])
        if joint == index:
            assert angle(solver.pose()[index]) < 2.0  # degrees: as its target (straight) has it
        grab_run(3.0, None, solver, joint, point)
        assert np.linalg.norm(finger_at(solver, joint, point) - rest) < 0.01
        assert solver.resets == 0
    assert turned[index] > 0.5 * turned[hand] > 0.0


def test_the_node_takes_the_grabs_of_the_entity(world_of):  # noqa: F811  # the fixture of test_articulation
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    tick(node, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    tick(node, world_id, entry, 30)
    row = int(world.indices(e)[0])
    world.add(e, "JointGrabs", joint=[HEAD, -1], point=[POINT.tolist()] * 2, to=[[0.3, 1.6, 0.0]] * 2)
    tick(node, world_id, entry, 30)
    assert angle(world.col("JointPose", "rot")[row, SPINE]) > 3.0


def test_a_limb_hung_on_a_joint_a_grab_turns_keeps_its_turn_in_the_model_frame_against_the_body_as_solved():
    """The body's weight leans the chest beyond its target (here 20° about Z, where the grab turns its target by
    nothing): the other shoulder and the neck keep the turn in the model's frame their written targets give them,
    against the chest as it is solved, not as its target has it."""
    body = Body(joint_table(arm_doc()), BodyValues.read({"limits": True}))
    hand, chest = body.joint_of["leftHand"], body.joint_of["chest"]
    other, neck = body.joint_of["rightShoulder"], body.joint_of["neck"]
    targets = np.zeros((body.size, 4))
    targets[:, 3] = 1.0
    _, was = body.frames(targets)
    for fingers in (1, 2):  # one finger, and two on the same hand (both turn the chest; the limbs are kept once)
        solver = Solver(body, HZ)
        root = solver.root()
        pose = solver.pose().copy()
        pose[chest] = about_z(20.0)
        finger = solver.reach.reached(targets, root, hand, HAND_POINT)  # where the point is: the grab turns nothing
        out = solver.reach.aim(targets, pose, root, [(slot, hand, HAND_POINT, finger) for slot in range(fingers)])
        hung = pose.copy()
        hung[[other, neck]] = out[[other, neck]]
        _, now = body.frames(hung)
        assert 1.0 - abs(float(now[chest] @ was[chest])) > 1e-3  # the chest leans
        for limb in (other, neck):  # the other shoulder and the neck hang as their targets give them
            assert abs(float(now[limb] @ was[limb])) > 1.0 - 1e-9


def test_a_hung_limb_kept_as_far_as_its_limits_let_it():
    """A chest leant further (60°) than the other shoulder can turn back: the shoulder's target is put into its box
    where the grab keeps it, so the bodies held apart (``Clearance``, after) are held from where the limb will be."""
    body = Body(joint_table(arm_doc()), BodyValues.read({"limits": True}))
    hand, chest, other = body.joint_of["leftHand"], body.joint_of["chest"], body.joint_of["rightShoulder"]
    limits = body.limits_of(dict(HUMAN))
    assert other in limits.joints.tolist()
    targets = np.zeros((body.size, 4))
    targets[:, 3] = 1.0
    solver = Solver(body, HZ)
    root = solver.root()
    pose = solver.pose().copy()
    pose[chest] = about_z(60.0)
    finger = solver.reach.reached(targets, root, hand, HAND_POINT)
    out = solver.reach.aim(targets, pose, root, [(0, hand, HAND_POINT, finger)])
    assert angle(out[other]) > 5.0  # kept as far as it goes
    assert float(limits.beyond(out[limits.joints]).max()) < 1e-3  # degrees


def two_arms_doc() -> dict:
    """``arm_doc`` with a right upper arm under the right shoulder: a limb of two joints off a left hand's grab."""
    doc = arm_doc()
    doc["nodes"][9]["children"] = [11]
    doc["nodes"].append({"name": "UpperArm.R", "translation": [-0.1, 0, 0]})
    doc["skins"][0]["joints"] = list(range(12))
    doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["rightUpperArm"] = {"node": 11}
    return doc


def test_what_a_hung_joints_box_stops_the_joints_hung_on_it_take():
    """A chest leant further (40°) than the other shoulder (a collarbone's narrow box) can turn back: what its box
    stops, the upper arm hung on it takes, so the upper arm hangs in the model's frame as its written target gives it,
    within its own box."""
    body = Body(joint_table(two_arms_doc()), BodyValues.read({"limits": True}))
    hand, chest = body.joint_of["leftHand"], body.joint_of["chest"]
    other, upper = body.joint_of["rightShoulder"], body.joint_of["rightUpperArm"]
    limits = body.limits_of(dict(HUMAN))
    assert {other, upper} <= set(limits.joints.tolist())
    targets = np.zeros((body.size, 4))
    targets[:, 3] = 1.0
    _, was = body.frames(targets)
    solver = Solver(body, HZ)
    root = solver.root()
    pose = solver.pose().copy()
    pose[chest] = about_z(40.0)
    finger = solver.reach.reached(targets, root, hand, HAND_POINT)
    out = solver.reach.aim(targets, pose, root, [(0, hand, HAND_POINT, finger)])
    hung = pose.copy()
    hung[[other, upper]] = out[[other, upper]]
    _, now = body.frames(hung)
    assert 1.0 - abs(float(now[other] @ was[other])) > 1e-3  # the shoulder, stopped by its box, does not hang as it did
    assert abs(float(now[upper] @ was[upper])) > 1.0 - 1e-9  # the upper arm does
    assert float(limits.beyond(out[limits.joints]).max()) < 1e-3  # degrees


def let_go_run(grab: bool) -> tuple[Solver, list[np.ndarray], list[np.ndarray]]:
    """3 s of the left arm's targets bent into the chest (``FOREARM_IN``, the clearance holding the hand out of it), the
    hand grabbed from 0.5 s to 1.5 s by a finger 25 cm above and 20 cm behind it (``grab``): the solver, and each
    tick's turns of the clearance and the hand's place."""
    table = joint_table(arm_doc())
    joint = table.humanoid
    hand = joint["leftHand"]
    solver = Solver(Body(table, BodyValues.read({"contacts": True})), HZ)
    n = solver.body.size
    targets = np.zeros((n, 4))
    targets[:, 3] = 1.0
    targets[joint["leftUpperArm"]] = about_y(FOREARM_IN[0])
    targets[joint["leftLowerArm"]] = about_y(FOREARM_IN[1])
    finger: np.ndarray | None = None
    turns, hands = [], []
    for k in range(round(3.0 * HZ)):
        grabs = None
        if grab and round(0.5 * HZ) <= k < round(1.5 * HZ):
            if finger is None:
                finger = hand_at(solver, hand) + np.array([0.0, 0.25, -0.2])
            grabs = Grabs(np.array([hand, -1]), np.array([HAND_POINT, HAND_POINT]), np.array([finger, finger]))
        solver.advance(1.0 / HZ, targets, np.zeros((n, 3)), 4, grabs=grabs)
        assert solver.clear is not None
        turns.append(solver.clear.offset.copy())
        hands.append(hand_at(solver, hand))
    return solver, turns, hands


def test_a_limb_let_go_is_held_out_of_the_body_as_if_it_had_not_been_grabbed():
    # the clearance holds a target in a body out on the side its limb comes from, so where a grab let a limb go would
    # decide where it rests (a waving hand let go behind the hips stayed there): the clearance of the targets as
    # written goes on while the grab holds, and the grab let go, its turns are taken
    none, none_turns, none_hands = let_go_run(False)
    held, held_turns, held_hands = let_go_run(True)
    let_go = round(1.5 * HZ)
    assert not np.array_equal(held_turns[let_go - 1], none_turns[let_go - 1])  # the grabbed arm held out its own way
    assert all(np.array_equal(a, b) for a, b in zip(held_turns[let_go:], none_turns[let_go:]))
    assert np.linalg.norm(held_hands[let_go - 1] - none_hands[let_go - 1]) > 0.1  # the grab took the hand away
    assert np.linalg.norm(held_hands[-1] - none_hands[-1]) < 0.005  # and it came back
    assert held.resets == 0 and none.resets == 0
