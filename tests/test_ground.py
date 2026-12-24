"""Ground and balance (articulation.Ground): a model with ``ground`` stands on its floor, a foot that bears does not
slide, and with ``balance`` its center of mass stands over its feet, the soles kept to the floor."""

import json
import math

import numpy as np
import pytest

from nonoha_game_engine.articulation import (
    CONJUGATE,
    Body,
    BodyValues,
    Solver,
    blend_rotations,
    model_to_rest,
    quat_mul,
)
from nonoha_game_engine.skeleton import joint_table

HZ = 60.0


def legs_doc() -> dict:
    """A glTF standing at rest: hips > spine > head, and two legs > lower legs > feet > toes, the soles near y 0."""
    nodes = [
        {"name": "Armature", "children": [1]},
        {"name": "Hips", "translation": [0, 0.9, 0], "children": [2, 4, 8]},
        {"name": "Spine", "translation": [0, 0.25, 0], "children": [3]},
        {"name": "Head", "translation": [0, 0.4, 0]},
        {"name": "LeftUpperLeg", "translation": [0.1, -0.05, 0], "children": [5]},
        {"name": "LeftLowerLeg", "translation": [0, -0.4, 0], "children": [6]},
        {"name": "LeftFoot", "translation": [0, -0.38, 0], "children": [7]},
        {"name": "LeftToes", "translation": [0, -0.05, 0.12]},
        {"name": "RightUpperLeg", "translation": [-0.1, -0.05, 0], "children": [9]},
        {"name": "RightLowerLeg", "translation": [0, -0.4, 0], "children": [10]},
        {"name": "RightFoot", "translation": [0, -0.38, 0], "children": [11]},
        {"name": "RightToes", "translation": [0, -0.05, 0.12]},
    ]
    bones = {"hips": 1, "spine": 2, "head": 3, "leftUpperLeg": 4, "leftLowerLeg": 5, "leftFoot": 6, "leftToes": 7,
             "rightUpperLeg": 8, "rightLowerLeg": 9, "rightFoot": 10, "rightToes": 11}
    return {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": list(range(1, 12))}],
            "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": {b: {"node": n} for b, n in bones.items()}}}}}


def body(entry: dict) -> Body:
    return Body(joint_table(legs_doc()), BodyValues.read(entry))


def about(axis: str, degrees: float) -> np.ndarray:
    half = math.radians(degrees) / 2
    q = np.zeros(4)
    q["xyz".index(axis)] = math.sin(half)
    q[3] = math.cos(half)
    return q


def targets(b: Body, turns: dict[str, np.ndarray]) -> np.ndarray:
    """Targets (size × 4) turning the bones by ``turns`` in the model's frame (the VRM animation form)."""
    out = np.zeros((b.size, 4))
    out[:, 3] = 1.0
    for bone, turn in turns.items():
        j = b.joint_of[bone]
        out[j] = model_to_rest(b.rest_world[j:j + 1], turn[None])[0]
    return out


def run(solver: Solver, seconds: float, goal: np.ndarray) -> None:
    forces = np.zeros((solver.body.size, 3))
    for _ in range(round(seconds * HZ)):
        solver.advance(1.0 / HZ, goal, forces, 4)


def lifts(solver: Solver) -> np.ndarray:
    """The ground points' heights above theirs at rest (Ground.points), after the last step."""
    assert solver.ground is not None
    return solver.ground.points(*solver.frames())[:, 1] - solver.ground.rest[:, 1]


GROUND = {"ground": ["Foot", "Toes"]}
CROUCH = {"leftUpperLeg": about("x", -35), "rightUpperLeg": about("x", -35), "leftLowerLeg": about("x", 70),
          "rightLowerLeg": about("x", 70), "leftFoot": about("x", -35), "rightFoot": about("x", -35)}


@pytest.mark.parametrize("entry, message", [
    ({"ground": "Foot"}, "'ground' must be a list"),
    ({"ground": ["Foot"], "balance": True}, "'balance' is a part of a joint's name"),
    ({"balance": "head"}, "needs 'ground'"),
])
def test_body_values_refuse(entry, message):
    with pytest.raises(ValueError, match=message):
        BodyValues.read(entry)


def test_the_ground_joints_are_the_feet_and_toes_and_the_tops_the_feet():
    b = body(GROUND)
    assert sorted(b.ground.tolist()) == sorted(b.joint_of[n] for n in ("leftFoot", "rightFoot", "leftToes", "rightToes"))
    assert sorted(b.ground_tops.tolist()) == sorted(b.joint_of[n] for n in ("leftFoot", "rightFoot"))
    assert not len(body({}).ground) and Solver(body({}), HZ).ground is None


def test_at_rest_the_root_stays_in_place():
    s = Solver(body({**GROUND, "balance": "head"}), HZ)
    run(s, 1.0, targets(s.body, {}))
    assert np.abs(s.root()).max() < 2e-3
    assert s.ground is not None and s.ground.drop == 0.0  # legs straight as their targets: not bent to reach the feet


def test_a_crouch_lowers_the_root_so_the_feet_stay_on_the_floor():
    held, grounded = Solver(body({}), HZ), Solver(body(GROUND), HZ)
    for s in (held, grounded):
        run(s, 2.0, targets(s.body, CROUCH))
    feet = [held.body.joint_of[n] for n in ("leftFoot", "rightFoot")]
    assert (held.frames()[0][feet, 1] - held.body.frames()[0][feet, 1]).min() > 0.04  # held at the hips: they float
    assert abs(lifts(grounded).min()) < 0.003
    assert grounded.root()[1] < -0.04


def test_a_foot_that_bears_does_not_slide_when_the_legs_sway():
    sway = {"leftUpperLeg": about("z", 8), "rightUpperLeg": about("z", 8), "leftFoot": about("z", -8),
            "rightFoot": about("z", -8)}
    moved = {}
    for name, entry in (("held", {}), ("grounded", GROUND)):
        s = Solver(body(entry), HZ)
        j = s.body.joint_of["leftFoot"]
        run(s, 0.5, targets(s.body, {}))
        before = s.frames()[0][j].copy()
        run(s, 0.6, targets(s.body, sway))
        moved[name] = float(np.linalg.norm((s.frames()[0][j] - before)[[0, 2]]))
        if name == "grounded":
            assert s.root()[0] < -0.05  # the hips went over to the side the legs lean from
    assert moved["held"] > 0.08
    assert moved["grounded"] < 0.012


def test_balance_tilts_a_forward_lean_back_over_the_feet_and_keeps_the_soles_flat():
    lean = {"spine": about("x", 25)}
    leans = {}
    for name, entry in (("ground", GROUND), ("balance", {**GROUND, "balance": "head"})):
        s = Solver(body(entry), HZ)
        run(s, 5.0, targets(s.body, lean))
        positions, rotations = s.frames()
        head, feet = positions[s.body.joint_of["head"]], positions[s.body.ground_tops].mean(axis=0)
        leans[name] = math.degrees(math.atan2(head[2] - feet[2], head[1] - feet[1]))
        if name == "balance":
            assert s.ground is not None and s.ground.tilt < -math.radians(5)
            for foot in ("leftFoot", "rightFoot"):
                j = s.body.joint_of[foot]
                turn = quat_mul(rotations[j], s.body.rest_world[j] * CONJUGATE)
                assert math.degrees(2 * math.acos(min(1.0, abs(turn[3])))) < 1.5  # the sole kept to the floor
    assert leans["ground"] > 5.0  # the trunk turned 25° forward leans the head over the feet
    assert abs(leans["balance"]) < 0.5  # over them as at rest (upright)


def test_balance_refuses_a_joint_the_model_does_not_have():
    with pytest.raises(ValueError, match="names no joint"):
        body({**GROUND, "balance": "tail"})


def test_the_node_writes_the_root_offset_to_the_pose(tmp_path):
    from test_articulation import glb, tick  # the node's world helpers

    from nonoha_game_engine import requests, systems, worlds
    from nonoha_game_engine.articulation import ArticulationSystem
    from nonoha_game_engine.ecs import World
    from nonoha_game_engine.schema import SCHEMA
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.vrm").write_bytes(glb(legs_doc()))
    (tmp_path / "resources.json").write_text(json.dumps(
        {"format": 1, "kinds": ["none"], "models": [{"name": "m", "file": "models/m.vrm", **GROUND}]}))
    ctx = systems.Context(data_dir=tmp_path)
    requests.load_resources(ctx)
    entry = worlds.WorldEntry(World(8, SCHEMA), ctx, 7)
    world_id = worlds.put(entry)
    ctx.world_id = world_id
    try:
        node = ArticulationSystem("articulation")
        tick(node, world_id, entry)
        world = entry.world
        e = world.create()
        world.add(e, "Articulated", model=0)
        b = body(GROUND)
        world.col("JointTargets", "rot")[world.indices(e), :b.size] = targets(b, CROUCH)
        tick(node, world_id, entry, 120)
        assert world.col("JointPose", "root")[int(world.indices(e)[0]), 1] < -0.04
        assert node.errors == 0
    finally:
        worlds.drop(world_id, entry)


def plants(solver: Solver) -> dict[str, bool]:
    """Whether each foot is held where it was set down (its weld is on), by the foot's name."""
    assert solver.ground is not None
    names = {j: n for n, j in solver.body.joint_of.items()}
    return {names[leg[0]]: bool(solver.data.eq_active[plant]) for leg, plant in zip(solver.ground.legs, solver._plants)}


def test_a_foot_that_bears_is_held_where_it_was_set_down_while_the_legs_lag_their_targets():
    sway = {"leftUpperLeg": about("z", 10), "rightUpperLeg": about("z", 10), "leftFoot": about("z", -10),
            "rightFoot": about("z", -10)}
    s = Solver(body(GROUND), HZ)
    j = s.body.joint_of["leftFoot"]
    run(s, 0.5, targets(s.body, {}))
    assert plants(s) == {"leftFoot": True, "rightFoot": True}
    rest, goal, forces = targets(s.body, {}), targets(s.body, sway), np.zeros((s.body.size, 3))
    most = fastest = 0.0
    at, root = s.frames()[0][j].copy(), s.root()
    start = at
    ticks = round(0.4 * HZ)
    for k in range(ticks + round(0.4 * HZ)):  # the legs turn over 0.4 s, faster than their springs follow
        w = min((k + 1) / ticks, 1.0)
        s.advance(1.0 / HZ, blend_rotations(rest, goal, w * w * (3.0 - 2.0 * w)), forces, 4)  # a smoothstep
        now, hips = s.frames()[0][j].copy(), s.root()
        most = max(most, float(np.linalg.norm((now - at)[[0, 2]])))
        fastest = max(fastest, float(np.linalg.norm((hips - root)[[0, 2]])))
        at, root = now, hips
    assert most < 0.05 * fastest, (most, fastest)  # the legs are turned with the hips in the tick they move
    assert np.linalg.norm((at - start)[[0, 2]]) < 0.008, at - start
    assert s.root()[0] < -0.05  # the hips still went over to the side the legs lean from


def test_a_foot_the_targets_lift_is_let_go():
    lift = {"leftUpperLeg": about("x", -40), "leftLowerLeg": about("x", 60)}
    s = Solver(body(GROUND), HZ)
    j = s.body.joint_of["leftFoot"]
    run(s, 0.5, targets(s.body, {}))
    run(s, 1.0, targets(s.body, lift))
    assert plants(s) == {"leftFoot": False, "rightFoot": True}
    assert s.frames()[0][j, 1] - s.body.frames()[0][j, 1] > 0.05


def test_a_held_foot_takes_the_turn_and_height_its_targets_give_it_and_the_roots_do_not_climb():
    toes_down = {"leftFoot": about("x", 6)}  # the left foot onto its toes, the right as at rest
    s = Solver(body(GROUND), HZ)
    left = s.body.joint_of["leftFoot"]
    run(s, 0.5, targets(s.body, {}))
    run(s, 1.5, targets(s.body, toes_down))
    assert plants(s) == {"leftFoot": True, "rightFoot": True}
    roots = s.root()[1]
    run(s, 1.5, targets(s.body, toes_down))
    assert abs(s.root()[1] - roots) < 0.002, (roots, s.root()[1])  # standing: the roots' height does not creep
    turn = quat_mul(s.frames()[1][left], s.body.rest_world[left] * CONJUGATE)  # the foot's turn in the model's frame
    assert math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(turn, toes_down["leftFoot"])))))) < 2.0
    points = lifts(s)
    assert abs(points.min()) < 0.003  # the lowest point (the left toes) on the floor
    assert s.ground is not None
    names = {j: n for n, j in s.body.joint_of.items()}
    right = next(leg[4] for leg in s.ground.legs if names[leg[0]] == "rightFoot")  # the right foot's points
    rise = float(points[right].min())  # the right foot goes up as far as the left toes went down below its sole
    assert 0.003 < rise < 0.02, rise


def test_a_held_foot_keeps_its_heading_as_the_roots_twist_and_the_hips_take_what_the_ankles_cannot():
    from nonoha_game_engine.articulation import ANKLE_YAW_ROOM
    s = Solver(body({**GROUND, "limits": True}), HZ)
    run(s, 0.5, targets(s.body, {}))
    twist = targets(s.body, {"hips": about("y", 35)})  # beyond the ankles' range about the vertical (20 degrees)
    run(s, 1.0, twist)
    assert plants(s) == {"leftFoot": True, "rightFoot": True}
    assert s.ground is not None and s.limits is not None
    fastest, before = 0.0, s.ground.points(*s.frames())[:, [0, 2]]
    for _ in range(round(HZ)):  # where a foot is held follows the targets' place in GROUND_SETTLE, a few mm/s here
        run(s, 1.0 / HZ, twist)
        now = s.ground.points(*s.frames())[:, [0, 2]]
        fastest, before = max(fastest, float(np.linalg.norm(now - before, axis=1).max()) * HZ), now
    assert fastest < 0.01, fastest  # m/s: the feet are not dragged round
    rows = {int(j): k for k, j in enumerate(s.limits.joints.tolist())}
    readings = np.degrees(s.limits._readings(s.driven[s.limits.joints]))
    for bone in ("leftFoot", "rightFoot"):
        yaw = float(readings[rows[s.body.joint_of[bone]], 1])
        assert abs(yaw) <= 20.0 - math.degrees(ANKLE_YAW_ROOM) + 0.1, (bone, yaw)  # the ankle inside its range
        upper = float(readings[rows[s.body.joint_of[bone.replace("Foot", "UpperLeg")]], 1])
        assert abs(upper) > 10.0, (bone, upper)  # the hip took the rest of the twist


def test_a_held_leg_too_short_for_its_foot_brings_the_roots_down_so_the_weld_does_not_drag_it():
    # the right leg swings out with its foot flat, so the roots go over toward it and the left foot, held, is farther
    # from its hip than the left leg (straight in its targets) is long: 1.5 mm off where it is held, roots not brought
    # down
    spread = {"rightUpperLeg": about("z", -10), "rightFoot": about("z", 10)}
    s = Solver(body(GROUND), HZ)
    run(s, 0.5, targets(s.body, {}))
    assert s.ground is not None
    rest, goal, forces = targets(s.body, {}), targets(s.body, spread), np.zeros((s.body.size, 3))
    left = s.body.joint_of["leftFoot"]
    n = next(k for k, leg in enumerate(s.ground.legs) if leg[0] == left)
    ticks, off, drops = round(0.4 * HZ), 0.0, []
    for k in range(ticks + round(0.5 * HZ)):
        w = min((k + 1) / ticks, 1.0)
        s.advance(1.0 / HZ, blend_rotations(rest, goal, w * w * (3.0 - 2.0 * w)), forces, 4)
        held = s.ground.goals[n]
        assert held is not None and plants(s)["leftFoot"]
        off = max(off, float(np.linalg.norm(s.frames()[0][left] - np.array(held))))
        drops.append(s.ground.drop)
    assert 0.001 < max(drops) < 0.003, max(drops)  # the roots came down a little
    assert off < 0.0005, off  # the left foot is where it is held
    assert abs(lifts(s).min()) < 0.003  # the soles on the floor: where a foot is held is its height without the drop
