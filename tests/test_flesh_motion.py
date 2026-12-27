"""Flesh: where a joint bends, the flesh pressed together on its inner side is pushed out by how far it is bent and
how deep the flesh is there (flesh_motion.py)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pytest
from test_articulation import glb, model_doc, with_skin
from test_flesh import NAMES, PARENTS, PLACES, SPRING, arm

from nonoha_game_engine import requests, systems, worlds
from nonoha_game_engine.articulation import quat_rotate
from nonoha_game_engine.ecs import World
from nonoha_game_engine.flesh_motion import (
    FleshSystem,
    bend_forms,
    bends,
    model_folds,
    model_sways,
    rest_frames,
    spring_step,
)
from nonoha_game_engine.pose_bundle import (
    FOLD_STEP,
    JIGGLE_ROW,
    JIGGLE_STEP,
    PALE_ROW,
    SURFACE,
    PoseBundleNode,
)
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.skeleton import JointTable
from nonoha_game_engine.step import PHASE_LATE, PHASE_PUBLISH, make_step

DT = 1 / 60
SHOULDER, UPPER, LOWER, HAND, FINGER, TIP = range(6)


def about(axis, degrees: float) -> np.ndarray:
    half = math.radians(degrees) / 2
    return np.array([*(np.asarray(axis, dtype=np.float64) * math.sin(half)), math.cos(half)])


def arm_table() -> JointTable:
    """test_flesh's arm (along +X in a T pose, every rest rotation the identity) as a joint table."""
    placed = arm()
    offsets = [tuple(PLACES[i] - (PLACES[p] if p >= 0 else 0.0)) for i, p in enumerate(PARENTS)]
    return JointTable(names=(*NAMES, "hair"), parents=PARENTS, offsets=tuple(offsets),
                      rotations=tuple((0.0, 0.0, 0.0, 1.0) for _ in PARENTS),
                      humanoid={name: i for i, name in enumerate(NAMES)}, springs=(SPRING,),
                      skin=tuple(placed[i] - PLACES[i] for i in range(len(PARENTS))))


def test_the_joints_with_a_humanoid_bone_above_fold_and_an_elbow_has_more_flesh_than_a_finger():
    folds = model_folds(arm_table())
    assert folds.joints.tolist() == [UPPER, LOWER, HAND, FINGER, TIP]  # the shoulder has no bone above; the hair none
    flesh = dict(zip(folds.joints.tolist(), folds.flesh.tolist()))
    assert flesh[LOWER] > 3 * flesh[TIP] > 0.0  # the elbow's soft flesh against a finger's thin one
    assert folds.rest_cos == pytest.approx(1.0)  # a straight arm at rest
    assert folds.below[folds.joints.tolist().index(LOWER)] == pytest.approx([1.0, 0.0, 0.0])


def test_a_bend_is_0_at_rest_and_opened_and_sin_squared_of_half_the_angle_past_it():
    below, above, rest = np.array([[1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), np.array([1.0])
    for degrees in (0.0, 45.0, 90.0, 135.0, 180.0):
        bent = bends(about([0, 1, 0], degrees)[None], bend_forms(below, above), rest)
        assert bent[0] == pytest.approx(math.sin(math.radians(degrees) / 2) ** 2)
    assert bends(about([1, 0, 0], 80.0)[None], bend_forms(below, above), rest)[0] == pytest.approx(0.0)  # a twist folds nothing
    # bent 30° at rest: opening it folds nothing, closing it 60° past folds from there
    bent_below = np.array([[math.cos(math.radians(30.0)), 0.0, -math.sin(math.radians(30.0))]])
    rest_bent = np.array([math.cos(math.radians(30.0))])
    assert bends(about([0, 1, 0], -30.0)[None], bend_forms(bent_below, above), rest_bent)[0] == pytest.approx(0.0)
    past = bends(about([0, 1, 0], 60.0)[None], bend_forms(bent_below, above), rest_bent)[0]
    assert past == pytest.approx((math.cos(math.radians(30.0)) - math.cos(math.radians(90.0))) / 2)



def test_a_bend_form_gives_the_cosine_of_the_bones_as_turning_the_bone_below_does():
    """qᵀ M q is above · R(q) below for any unit rotation and any two bones, as turning the bone below gives it."""
    rng = np.random.default_rng(7)
    turns = rng.normal(size=(200, 4))
    turns /= np.linalg.norm(turns, axis=1, keepdims=True)
    below, above = rng.normal(size=(200, 3)), rng.normal(size=(200, 3))
    below /= np.linalg.norm(below, axis=1, keepdims=True)
    above /= np.linalg.norm(above, axis=1, keepdims=True)
    turned = np.einsum("ij,ij->i", quat_rotate(turns, below), above)
    rest = np.ones(200)  # a cosine past every one: the bend is (1 - c) / 2 for each
    assert bends(turns, bend_forms(below, above), rest) == pytest.approx((1.0 - turned) / 2, abs=1e-12)
    folds = model_folds(arm_table())
    assert folds.forms == pytest.approx(bend_forms(folds.below, folds.above))

@pytest.fixture
def world_of(tmp_path):
    """make() -> (world_id, entry): a world whose data folder holds model_doc with a skinned trunk."""
    put = []
    (tmp_path / "models").mkdir()
    turn = 2.0 * np.pi * np.arange(16) / 16

    def ring(y: float, radius: float) -> np.ndarray:
        return np.stack([radius * np.cos(turn), np.full(16, y), radius * np.sin(turn)], axis=1)

    skin = {5: np.concatenate([ring(y, 0.12) for y in np.linspace(1.0, 1.18, 6)]),  # the skin's joint 5: Hips
            4: np.concatenate([ring(y, 0.1) for y in np.linspace(1.2, 1.48, 8)])}  # 4: Spine
    doc, binary = with_skin(model_doc(), skin, at={5: (0.0, 1.0, 0.0), 4: (0.0, 1.2, 0.0)})
    (tmp_path / "models" / "m.vrm").write_bytes(glb(doc, binary))

    def make(**extra):
        (tmp_path / "resources.json").write_text(json.dumps({"format": 1, "kinds": ["none"],
                                                             "models": [{"name": "m", "file": "models/m.vrm", **extra}]}))
        ctx = systems.Context(data_dir=tmp_path)
        requests.load_resources(ctx)
        entry = worlds.WorldEntry(World(8, SCHEMA), ctx, 7)
        world_id = worlds.put(entry)
        ctx.world_id = world_id
        put.append((world_id, entry))
        return world_id, entry

    yield make
    for world_id, entry in put:
        worlds.drop(world_id, entry)


def late(node, world_id: int, entry) -> None:
    ctx = entry.ctx
    ctx.tick += 1
    ctx.dt = DT
    ctx.now += DT
    node.inputs["step"].dispatch(make_step(world_id, entry.epoch, ctx.tick, PHASE_LATE, ctx.now, DT))
    entry.world.clear_commands()


def test_flesh_folds_a_bent_joint_by_its_flesh_and_pose_bundle_sends_it(world_of):
    world_id, entry = world_of()
    node = FleshSystem("flesh")
    late(node, world_id, entry)  # registers the types
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    row = int(world.indices(e)[0])
    world.col("JointPose", "count")[row] = 6
    world.col("JointPose", "rot")[row, :6] = [0.0, 0.0, 0.0, 1.0]
    late(node, world_id, entry)
    fold = world.col("JointFlesh", "fold")[row]
    assert not fold.any()  # at rest
    spine = 1  # the joint table's order: hips, spine, head, ...
    world.col("JointPose", "rot")[row, spine] = about([1, 0, 0], 90.0)
    late(node, world_id, entry)
    folded = float(fold[spine])
    flesh = float(model_folds_of(entry).flesh[0])
    assert folded == pytest.approx(0.5 * flesh)  # gain 1, bent 90°: half the flesh
    assert np.count_nonzero(fold) == 1
    node.set_properties({"gain": 0.5})
    late(node, world_id, entry)
    assert float(fold[spine]) == pytest.approx(0.5 * folded)

    bundler = PoseBundleNode("pose")
    sent = []
    bundler.outputs["bundle"].subscribe(id(sent), lambda values: sent.append(values))
    ctx = entry.ctx
    bundler.inputs["step"].dispatch(make_step(world_id, entry.epoch, ctx.tick, PHASE_PUBLISH, ctx.now, DT))
    bundle = np.asarray(sent[0][0]).tobytes()
    at = 16 + 24 + 6 * 8
    assert SURFACE.unpack_from(bundle, at)[6] == 6  # a fold for each joint
    assert bundle[at + SURFACE.size + spine] == round(float(fold[spine]) / FOLD_STEP)


def model_folds_of(entry):
    from nonoha_game_engine.articulation import model_file
    from nonoha_game_engine.skeleton import read_joint_table
    return model_folds(read_joint_table(model_file(entry.ctx, 0)))


def test_a_gain_below_0_is_refused():
    with pytest.raises(ValueError):
        FleshSystem("flesh").set_properties({"gain": -0.1})


SPINE = 1  # the joint table's order of model_doc: hips, spine, head, ...


class Swaying(NamedTuple):
    world: World
    row: int
    node: FleshSystem
    run: Callable
    entry: worlds.WorldEntry
    n: int


def swaying(world_of, **values) -> Swaying:
    """A world of model_doc (its entry names no part: every joint with flesh sways), an entity
    with its pose at rest, and run(seconds, places=None, dents=()) that writes its frames (``JointCapsules``) at those
    seconds, each joint at its rest place plus ``places`` (n × 3), and runs Flesh."""
    world_id, entry = world_of()
    node = FleshSystem("flesh")
    node.set_properties(values)
    late(node, world_id, entry)  # registers the types
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    world.add(e, "JointCapsules")
    row = int(world.indices(e)[0])
    from nonoha_game_engine.articulation import model_file
    from nonoha_game_engine.skeleton import read_joint_table
    table = read_joint_table(model_file(entry.ctx, 0))
    positions, rotations = rest_frames(table)
    n = len(table)
    world.col("JointPose", "count")[row] = n
    world.col("JointPose", "rot")[row, :n] = [0.0, 0.0, 0.0, 1.0]
    world.col("JointCapsules", "count")[row] = n

    def run(seconds: float, places=None, dents=()):
        world.col("JointCapsules", "a")[row, :n] = positions + (0.0 if places is None else places)
        world.col("JointCapsules", "rot")[row, :n] = rotations
        world.col("JointCapsules", "time")[row] = seconds
        if world.has("Dents")[row]:
            world.col("Dents", "joint")[row] = -1
        for k, (joint, point, depth) in enumerate(dents):
            if not world.has("Dents")[row]:
                world.add(e, "Dents")
                world.col("Dents", "joint")[row] = -1
            world.col("Dents", "joint")[row, k] = joint
            world.col("Dents", "point")[row, k] = point
            world.col("Dents", "depth")[row, k] = depth
        late(node, world_id, entry)
        return world.col("JointFlesh", "jiggle")[row]

    return Swaying(world, row, node, run, entry, n)


def test_every_joint_with_flesh_sways_by_one_rule_with_no_names():
    """No part is named: every humanoid joint with vertices over a bone sways (a spring sways itself, and has no flesh
    of its own), and the joints its flesh is on carry it."""
    table = arm_table()
    sways = model_sways(table)
    humanoid = set(table.humanoid.values())
    springs = set(table.springs)
    assert set(sways.joints.tolist()) <= humanoid
    assert LOWER in sways.joints.tolist() and TIP in sways.joints.tolist()
    assert not springs & set(sways.carriers.tolist())
    assert (sways.flesh > 0.0).all()
    assert set(sways.joints.tolist()) <= set(sways.carriers.tolist())


def test_deep_flesh_sways_fully_and_thin_flesh_by_its_depth(world_of):
    """The share of a joint's sway the skin moves by is its flesh against jiggle_depth, at most 1: the same rule
    everywhere. An entry that names no part sways (before, an entry with no flesh.soft swayed nowhere)."""
    flesh = None
    swung = {}
    for twice in (False, True):
        s = swaying(world_of)
        node, run, entry, n = s.node, s.run, s.entry, s.n
        flesh = float(model_sways_of(entry).flesh[model_sways_of(entry).joints.tolist().index(SPINE)])
        node.set_properties({"jiggle_depth": flesh * 2 if twice else flesh / 2})
        speed = np.array([0.6, 0.0, 0.0])  # the whole body starts to move along +X at 0.6 m/s at 0.1 s
        times = [tick * DT for tick in range(int(0.3 / DT))]
        last = [run(t, np.broadcast_to(speed * max(t - 0.1, 0.0), (n, 3))) for t in times][-1]
        swung[twice] = last[SPINE].copy()
    assert flesh is not None and np.linalg.norm(swung[False]) > 1e-4  # it sways with no part named
    assert swung[True] == pytest.approx(swung[False] * 0.5, rel=1e-5)


def test_soft_flesh_lags_its_bone_when_it_starts_swings_back_and_settles(world_of):
    s = swaying(world_of)
    world, row, node, run, entry, n = s
    speed = np.array([0.6, 0.0, 0.0])  # the whole body starts to move along +X at 0.6 m/s at 0.1 s
    shifts, t = [], 0.0
    for tick in range(int(2.5 / DT)):
        t = tick * DT
        jiggle = run(t, np.broadcast_to(speed * max(t - 0.1, 0.0), (n, 3)))
        shifts.append(jiggle[SPINE].copy())
    shifts = np.array(shifts)
    x = shifts[:, 0]
    assert np.abs(shifts[:6]).max() < 1e-9  # still, and the first ticks that only learn the place and speed
    assert x.min() < -0.001  # it lags behind the bone that starts
    start = int(0.1 / DT)
    first = start + int(np.argmin(x[start:start + 20]))
    assert x[first:first + 30].max() > 0.0  # and swings back past it
    assert abs(x[-1]) < 1e-5 and np.abs(shifts[:, 1:]).max() < 1e-6  # it settles; nothing across the move
    flesh = float(model_sways_of(entry).flesh[0])
    assert np.abs(x).max() <= node.jiggle["jiggle_share"] * flesh + 1e-9
    jiggle = world.col("JointFlesh", "jiggle")[row]
    assert not jiggle[[j for j in range(n) if j not in model_sways_of(entry).carriers.tolist()]].any()


def test_a_dent_pushes_the_flesh_away_and_letting_go_sets_it_swaying(world_of):
    s = swaying(world_of, jiggle_depth=1e-4)  # the spine's flesh sways fully
    node, run = s.node, s.run
    from nonoha_game_engine.articulation import CONJUGATE, model_file
    from nonoha_game_engine.skeleton import read_joint_table
    positions, rotations = rest_frames(read_joint_table(model_file(s.entry.ctx, 0)))
    middle = spine_carry(s.entry) @ positions  # where the bone carries the spine's flesh, at rest
    point = quat_rotate(rotations[SPINE] * CONJUGATE, middle - positions[SPINE]) + np.array([0.0, 0.0, 0.1])
    pressed, after = [], []
    for tick in range(int(1.0 / DT)):
        pressed.append(run(tick * DT, dents=[(SPINE, point, 0.004)])[SPINE, 2])
    assert pressed[-1] == pytest.approx(-node.jiggle["jiggle_press"] * 0.004, rel=1e-3)  # away from the point
    for tick in range(int(1.0 / DT), int(2.0 / DT)):
        after.append(run(tick * DT)[SPINE, 2])
    assert max(after) > 0.0 > min(after)  # it swings back past its rest
    assert abs(after[-1]) < abs(pressed[-1]) / 20  # and settles


def test_a_dent_on_a_joint_that_carries_the_flesh_pushes_it(world_of, tmp_path):
    """A twist bone under the spine (a forearm's, on a VRM) carries the upper part of the spine's skin: a dent on it
    pushes the spine's flesh as one on the spine does (it pushed nothing: only the swaying joints' dents were read)."""
    doc = model_doc()
    doc["nodes"][2]["children"] = [3, 8]  # the spine: the head and a twist bone
    doc["nodes"].append({"name": "SpineTwist", "translation": [0, 0.1, 0]})
    doc["skins"][0]["joints"].append(8)  # the skin's joint 6
    turn = 2.0 * np.pi * np.arange(16) / 16
    ring = [np.stack([0.1 * np.cos(turn), np.full(16, y), 0.1 * np.sin(turn)], axis=1) for y in np.linspace(1.2, 1.48, 8)]
    hips = [np.stack([0.12 * np.cos(turn), np.full(16, y), 0.12 * np.sin(turn)], axis=1) for y in np.linspace(1.0, 1.18, 6)]
    skin = {5: np.concatenate(hips), 4: np.concatenate(ring[:3]), 6: np.concatenate(ring[3:])}
    at = {5: (0.0, 1.0, 0.0), 4: (0.0, 1.2, 0.0), 6: (0.0, 1.3, 0.0)}
    (tmp_path / "models" / "m.vrm").write_bytes(glb(*with_skin(doc, skin, at=at)))
    s = swaying(world_of, jiggle_depth=1e-4)  # the spine's flesh sways fully
    from nonoha_game_engine.articulation import CONJUGATE, model_file
    from nonoha_game_engine.skeleton import read_joint_table
    table = read_joint_table(model_file(s.entry.ctx, 0))
    twist = table.names.index("SpineTwist")
    sways = model_sways_of(s.entry)
    assert SPINE in sways.joints.tolist() and sways.sway_of[twist] == sways.joints.tolist().index(SPINE)  # the twist bone carries the spine's sway
    positions, rotations = rest_frames(table)
    middle = spine_carry(s.entry) @ positions
    point = quat_rotate(rotations[twist] * CONJUGATE, middle - positions[twist]) + np.array([0.0, 0.0, 0.1])
    pressed = [s.run(tick * DT, dents=[(twist, point, 0.004)])[SPINE, 2] for tick in range(int(1.0 / DT))]
    assert pressed[-1] == pytest.approx(-s.node.jiggle["jiggle_press"] * 0.004, rel=1e-3)  # away from the point


def started(s: Swaying, ticks: int) -> tuple[float, np.ndarray]:
    """Run ``ticks`` ticks of the whole body starting to move along +X at 0.6 m/s at 0.05 s: (the last tick's time, its
    jiggle)."""
    t, jiggle = 0.0, np.zeros(0)
    for tick in range(ticks):
        t = tick * DT
        jiggle = s.run(t, np.broadcast_to(np.array([0.6, 0.0, 0.0]) * max(t - 0.05, 0.0), (s.n, 3)))
    return t, jiggle


def test_a_world_held_still_keeps_the_sway_and_a_gap_starts_it_from_rest(world_of):
    s = swaying(world_of)
    t, jiggle = started(s, 12)
    kept = jiggle[SPINE].copy()
    assert kept.any()
    for _ in range(3):  # the frames' time does not move on
        jiggle = s.run(t, np.broadcast_to(np.array([0.6, 0.0, 0.0]) * (t - 0.05), (s.n, 3)))
    assert jiggle[SPINE] == pytest.approx(kept)
    assert not s.run(t + 1.0)[SPINE].any()  # a second later: from rest


def test_pose_bundle_sends_the_joints_that_sway_a_step_or_more(world_of):
    s = swaying(world_of)
    entry, n = s.entry, s.n
    _, jiggle = started(s, 10)
    bundler = PoseBundleNode("pose")
    sent = []
    bundler.outputs["bundle"].subscribe(id(sent), lambda values: sent.append(values))
    ctx = entry.ctx
    bundler.inputs["step"].dispatch(make_step(entry.ctx.world_id, entry.epoch, ctx.tick, PHASE_PUBLISH, ctx.now, DT))
    bundle = np.asarray(sent[0][0]).tobytes()
    at = 16 + 24 + n * 8
    counts = SURFACE.unpack_from(bundle, at)
    moving = [j for j in range(n) if (np.abs(jiggle[j]) >= 0.5 * JIGGLE_STEP).any()]
    assert counts[7] == len(moving) > 0
    first = at + SURFACE.size + counts[5] + counts[6] + counts[4] * PALE_ROW.size
    rows = [JIGGLE_ROW.unpack_from(bundle, first + JIGGLE_ROW.size * k) for k in range(counts[7])]
    assert [r[0] for r in rows] == moving
    assert rows[[r[0] for r in rows].index(SPINE)][1] == round(float(jiggle[SPINE, 0]) / JIGGLE_STEP)


def spine_carry(entry):
    """Where the bone carries the spine's flesh, as a weighting of the joints' places."""
    sways = model_sways_of(entry)
    return sways.carry[sways.joints.tolist().index(SPINE)]


def model_sways_of(entry):
    from nonoha_game_engine.articulation import model_file
    from nonoha_game_engine.skeleton import read_joint_table
    return model_sways(read_joint_table(model_file(entry.ctx, 0)))


def test_jiggle_values_out_of_their_range_are_refused():
    for wrong in ({"jiggle_hz": 0.0}, {"jiggle_damping": -0.1}, {"jiggle_share": -1.0}, {"jiggle_press": -0.5},
                  {"jiggle_depth": 0.0}):
        with pytest.raises(ValueError):
            FleshSystem("flesh").set_properties(wrong)


@pytest.mark.parametrize("damping", [0.0, 0.35, 1.0, 1.8])
def test_a_spring_step_is_the_spring_solved_in_fine_steps(damping: float):
    """spring_step's 2 × 2 takes a spring as fine steps of it do, under, at and over critical damping and for a tick
    longer than its period."""
    for dt in (1 / 60, 0.0225, 0.4):
        x, v = 0.003, -0.02
        omega = 2.0 * math.pi * 6.0
        h = dt / 200000
        for _ in range(200000):
            v += h * (-omega * omega * x - 2.0 * damping * omega * v)
            x += h * v
        assert spring_step(6.0, damping, dt) @ np.array([0.003, -0.02]) == pytest.approx([x, v], abs=2e-5)
