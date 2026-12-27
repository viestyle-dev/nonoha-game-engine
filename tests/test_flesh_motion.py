"""Flesh: where a joint bends, the flesh pressed together on its inner side is pushed out by how far it is bent and
how deep the flesh is there (flesh_motion.py)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from test_articulation import glb, model_doc, with_skin
from test_flesh import NAMES, PARENTS, PLACES, SPRING, arm

from nonoha_game_engine import requests, systems, worlds
from nonoha_game_engine.articulation import quat_rotate
from nonoha_game_engine.ecs import World
from nonoha_game_engine.flesh_motion import FleshSystem, bend_forms, bends, model_folds
from nonoha_game_engine.pose_bundle import FOLD_STEP, SURFACE, PoseBundleNode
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

    def make():
        (tmp_path / "resources.json").write_text(json.dumps({"format": 1, "kinds": ["none"],
                                                             "models": [{"name": "m", "file": "models/m.vrm"}]}))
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
