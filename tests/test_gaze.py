"""Gaze (gaze.py), with Viewers and Articulation: the neck, head and eyes of a model turn toward a viewer, through the
turns ``Articulation`` puts on top of the targets.

The model: Hips (y 1) > Spine (1.2) > Neck (1.4) > Head (1.5) > the eyes (y 1.55, 6 cm forward, 3 cm to each side).
VRM 1.0 faces +Z, its left is +X.
"""

import json
import math
from collections.abc import Sequence

import numpy as np
import pytest
from test_articulation import glb
from test_touch import DT, viewer_row

from nonoha_game_engine import requests, systems, worlds
from nonoha_game_engine.articulation import ArticulationSystem, quat_mul, quat_rotate
from nonoha_game_engine.ecs import World
from nonoha_game_engine.gaze import GazeSystem, RangeMap, look_at, turn, yaw_pitch
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.step import PHASE_UPDATE, make_step
from nonoha_game_engine.touch import ViewersSystem

HIPS, SPINE, NECK, HEAD, LEFT_EYE, RIGHT_EYE = range(6)
EYES_AT = np.array([0.0, 1.55, 0.06])
LOOK = {"type": "bone", "rangeMapHorizontalInner": {"inputMaxValue": 90, "outputScale": 10},
        "rangeMapHorizontalOuter": {"inputMaxValue": 90, "outputScale": 20},
        "rangeMapVerticalDown": {"inputMaxValue": 90, "outputScale": 10},
        "rangeMapVerticalUp": {"inputMaxValue": 90, "outputScale": 10}}


def head_doc(look: dict | None = LOOK) -> dict:
    nodes = [
        {"name": "Hips", "translation": [0, 1, 0], "children": [1]},
        {"name": "Spine", "translation": [0, 0.2, 0], "children": [2]},
        {"name": "Neck", "translation": [0, 0.2, 0], "children": [3]},
        {"name": "Head", "translation": [0, 0.1, 0], "children": [4, 5]},
        {"name": "EyeL", "translation": [0.03, 0.05, 0.06]},
        {"name": "EyeR", "translation": [-0.03, 0.05, 0.06]},
    ]
    vrm: dict = {"humanoid": {"humanBones": {"hips": {"node": 0}, "spine": {"node": 1}, "neck": {"node": 2},
                                             "head": {"node": 3}, "leftEye": {"node": 4}, "rightEye": {"node": 5}}}}
    if look is not None:
        vrm["lookAt"] = look
    return {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": [0, 1, 2, 3, 4, 5]}],
            "extensions": {"VRMC_vrm": vrm}}


@pytest.fixture
def world_of(tmp_path):
    """make(doc) -> (world_id, entry): a world (16 rows) whose data folder holds the model."""
    put = []
    (tmp_path / "models").mkdir()

    def make(doc=None):
        (tmp_path / "models" / "m.vrm").write_bytes(glb(doc or head_doc()))
        (tmp_path / "resources.json").write_text(json.dumps({"format": 1, "kinds": ["none"],
                                                             "models": [{"name": "m", "file": "models/m.vrm"}]}))
        ctx = systems.Context(data_dir=tmp_path)
        requests.load_resources(ctx)
        entry = worlds.WorldEntry(World(16, SCHEMA), ctx, 7)
        world_id = worlds.put(entry)
        ctx.world_id = world_id
        put.append((world_id, entry))
        return world_id, entry

    yield make
    for world_id, entry in put:
        worlds.drop(world_id, entry)


class Chain:
    """Viewers -> Gaze -> Articulation, one tick at a time; the model's entity has LocalToWorld at the origin."""

    def __init__(self, world_id: int, entry, gaze: dict | None = None):
        self.world_id, self.entry = world_id, entry
        self.nodes = (ViewersSystem("viewers"), GazeSystem("gaze"), ArticulationSystem("body"))
        self.tick()  # the types are registered
        world = entry.world
        self.entity = int(world.create())
        world.add(self.entity, "LocalToWorld", scale=[1.0, 1.0, 1.0], rot=[0.0, 0.0, 0.0, 1.0])
        world.add(self.entity, "Articulated", model=0)
        world.add(self.entity, "Gaze", **(gaze or {}))
        self.row = int(world.indices(self.entity)[0])

    def tick(self, ticks: int = 1, rows: Sequence[np.ndarray] = ()):
        ctx = self.entry.ctx
        for _ in range(ticks):
            ctx.tick += 1
            ctx.dt = DT
            ctx.now += DT
            for row in rows:
                self.nodes[0].inputs["viewer"].dispatch([row])
            for node in self.nodes:
                node.inputs["step"].dispatch(make_step(self.world_id, self.entry.epoch, ctx.tick, PHASE_UPDATE,
                                                       ctx.now, DT))
            self.entry.world.clear_commands()

    def looking(self, joint: int) -> tuple[float, float]:
        """Degrees left and up the joint's forward (+Z at rest) points, in the model's frame."""
        world = self.entry.world
        r = world.col("JointCapsules", "rot")[self.row, joint].astype(np.float64)
        rig = self.nodes[1]._rigs[(self.world_id, 0)]
        assert rig is not None
        rest = rig.rest_world[joint]
        turned = quat_mul(r, rest * np.array([-1.0, -1.0, -1.0, 1.0]))
        return yaw_pitch(quat_rotate(turned, np.array([0.0, 0.0, 1.0])))


def eye_row(number: int, yaw: float, pitch: float = 0.0, distance: float = 1.0) -> np.ndarray:
    """A viewer whose eye is ``yaw`` degrees to the model's left and ``pitch`` up, seen from between its eyes."""
    y, p = math.radians(yaw), math.radians(pitch)
    at = EYES_AT + distance * np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])
    return viewer_row(number, at)


def test_a_turn_looks_the_way_its_yaw_and_pitch_say_in_the_models_frame():
    ahead = np.array([0.0, 0.0, 1.0])
    assert yaw_pitch(quat_rotate(turn(30.0, 20.0), ahead)) == pytest.approx((30.0, 20.0))
    assert yaw_pitch(np.array([1.0, 0.0, 1.0])) == pytest.approx((45.0, 0.0))  # its left is +X (a VRM 0.x too)
    assert RangeMap(90.0, 10.0)(-45.0) == pytest.approx(-5.0)
    assert RangeMap(90.0, 10.0)(120.0) == pytest.approx(10.0)  # held beyond the input


def test_look_at_reads_the_bone_maps_of_vrm_1_and_0_and_not_expressions():
    one = look_at(head_doc())
    assert one is not None and one.outer == RangeMap(90.0, 20.0) and one.up == RangeMap(90.0, 10.0)
    old = {"extensions": {"VRM": {"firstPerson": {"lookAtTypeName": "Bone",
                                                  "lookAtVerticalUp": {"xRange": 45, "yRange": 8}}}}}
    zero = look_at(old)
    assert zero is not None and zero.up == RangeMap(45.0, 8.0) and zero.inner == RangeMap(90.0, 10.0)
    assert look_at(head_doc({"type": "expression"})) is None
    assert look_at({"asset": {"version": "2.0"}}) is None


def test_the_neck_and_head_turn_to_a_viewer_to_the_side_and_the_eyes_take_what_the_head_cannot(world_of):
    chain = Chain(*world_of())
    chain.tick(120, [eye_row(3, 40.0, 10.0)])
    head_yaw, head_pitch = chain.looking(HEAD)
    assert head_yaw == pytest.approx(40.0, abs=3.0) and head_pitch == pytest.approx(10.0, abs=3.0)
    neck_yaw, _ = chain.looking(NECK)
    assert 0.4 * 40.0 - 3.0 < neck_yaw < head_yaw  # the neck takes its part, the head the rest

    chain.tick(120, [eye_row(3, 80.0)])  # beyond the head's 60 degrees
    assert chain.looking(HEAD)[0] == pytest.approx(60.0, abs=3.0)
    left_eye, right_eye = chain.looking(LEFT_EYE)[0], chain.looking(RIGHT_EYE)[0]
    # 20 degrees left over: the left eye turns outward (20/90 x 20), the right eye inward (20/90 x 10)
    assert left_eye - chain.looking(HEAD)[0] == pytest.approx(20.0 / 90.0 * 20.0, abs=1.0)
    assert right_eye - chain.looking(HEAD)[0] == pytest.approx(20.0 / 90.0 * 10.0, abs=1.0)


def test_it_looks_at_the_viewer_named_or_else_the_nearest(world_of):
    world_id, entry = world_of()
    rows = [eye_row(1, -30.0, distance=1.0), eye_row(2, 30.0, distance=2.0)]
    chain = Chain(world_id, entry, {"viewer": 2})
    chain.tick(120, rows)
    assert chain.looking(HEAD)[0] == pytest.approx(30.0, abs=3.0)
    entry.world.add(chain.entity, "Gaze", viewer=-1)
    chain.tick(120, rows)
    assert chain.looking(HEAD)[0] == pytest.approx(-30.0, abs=3.0)
    entry.world.add(chain.entity, "Gaze", viewer=9)  # no such viewer: no turn
    chain.tick(120, rows)
    assert abs(chain.looking(HEAD)[0]) < 1.0


def test_a_viewer_who_comes_nearer_turns_the_head_over_without_a_jump_or_an_unstable_step(world_of):
    chain = Chain(*world_of())
    chain.tick(120, [eye_row(1, -40.0, distance=2.0)])
    assert chain.looking(HEAD)[0] == pytest.approx(-40.0, abs=3.0)
    rows = [eye_row(1, -40.0, distance=2.0), eye_row(2, 60.0, distance=1.0)]  # a new viewer, nearer: 100 degrees over
    n = int(chain.entry.world.col("JointCapsules", "count")[chain.row])
    turned, last = [], chain.entry.world.col("JointCapsules", "rot")[chain.row, :n].astype(np.float64)
    for _ in range(120):
        chain.tick(1, rows)
        now = chain.entry.world.col("JointCapsules", "rot")[chain.row, :n].astype(np.float64)
        dots = np.abs(np.sum(now * last, axis=1)).clip(0.0, 1.0)
        turned.append(float(np.degrees(2.0 * np.arccos(dots)).max()))
        last = now
    assert chain.looking(HEAD)[0] == pytest.approx(60.0, abs=3.0)
    assert max(turned) < 15.0  # at most 4 rad/s (3.8 degrees a tick) and the swing of what follows
    solver = next(iter(chain.nodes[2]._solvers.values()))[1]
    assert solver.resets == 0


def test_no_weight_or_no_viewer_is_no_turn_and_the_turns_go_with_the_gaze(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry, {"weight": 0.0})
    chain.tick(60, [eye_row(1, 40.0)])
    assert abs(chain.looking(HEAD)[0]) < 1.0
    entry.world.add(chain.entity, "Gaze", weight=0.5)
    chain.tick(120, [eye_row(1, 40.0)])
    assert chain.looking(HEAD)[0] == pytest.approx(20.0, abs=3.0)
    chain.tick(180)  # the viewer is taken out after 2 seconds
    assert abs(chain.looking(HEAD)[0]) < 1.0
    entry.world.remove(chain.entity, "Gaze")
    chain.tick()
    assert not entry.world.has("JointTurns")[chain.row]


def test_a_model_whose_look_at_is_of_expressions_turns_its_head_and_not_its_eyes(world_of):
    chain = Chain(*world_of(head_doc({"type": "expression"})))
    chain.tick(120, [eye_row(1, 80.0)])
    assert chain.looking(HEAD)[0] == pytest.approx(60.0, abs=3.0)
    assert chain.looking(LEFT_EYE)[0] == pytest.approx(chain.looking(HEAD)[0], abs=0.5)
