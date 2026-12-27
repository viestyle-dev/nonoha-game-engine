"""Viewers and RayHit (touch.py), with Articulation: a page's viewer becomes an entity, its pressing line touches the
model's capsules, and the touch pushes the body and dents it at the point hit, in the one solver.

The model is test_articulation's: Hips (y 1) > Spine (1.2) > Head (1.5) > hair and a ribbon.
"""

import json
import logging
import math

import numpy as np
import pytest
from test_articulation import (
    HAIR,
    HEAD,
    SPINE,
    TIP,
    angle,
    glb,
    model_doc,
    skinned,
    with_skin,
)

from nonoha_game_engine import requests, systems, worlds
from nonoha_game_engine.articulation import MAX_FORCES, ArticulationSystem, quat_rotate
from nonoha_game_engine.ecs import World
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.skeleton import SkinFaces
from nonoha_game_engine.snapshot import SCENE_FORM, form_components
from nonoha_game_engine.step import PHASE_UPDATE, make_step
from nonoha_game_engine.touch import (
    GRAB,
    VIEW_TIME_TURN,
    VIEWER_VALUES,
    DrawnSkin,
    Frames,
    RayHitSystem,
    ViewersSystem,
    frames_between,
    line_capsule_spans,
    line_capsules,
    line_frame,
    placings,
    section_spans,
    view_lag,
)

DT = 1.0 / 60.0


def viewer_row(number: int, eye, touch: int = 0, origin=(0, 0, 0), direction=(0, 0, -1),
               view_time: float = 0.0) -> np.ndarray:
    """A row of the input ``viewer``; touch: 0 none, 1 (True) a press, 2 a grab; view_time: the world's seconds of
    what the viewer sees (0: not given)."""
    row = np.zeros((1, VIEWER_VALUES), dtype=np.float32)
    row[0] = [number, *eye, float(touch), *origin, *direction, view_time % VIEW_TIME_TURN]
    return row


@pytest.fixture
def world_of(tmp_path):
    """make(kinds=...) -> (world_id, entry): a world (16 rows) whose data folder holds the model."""
    put = []
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.vrm").write_bytes(glb(model_doc()))

    def make(kinds=("none", "viewer")):
        entry_def: dict = {"name": "m", "file": "models/m.vrm"}
        (tmp_path / "resources.json").write_text(json.dumps({"format": 1, "kinds": list(kinds), "models": [entry_def]}))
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
    """Viewers -> RayHit -> Articulation, one tick at a time, as a world's update runs them."""

    def __init__(self, world_id: int, entry):
        self.world_id, self.entry = world_id, entry
        self.viewers, self.hits, self.body = ViewersSystem("viewers"), RayHitSystem("hits"), ArticulationSystem("body")

    def tick(self, ticks: int = 1, row: np.ndarray | None = None):
        for _ in range(ticks):
            ctx = self.entry.ctx
            ctx.tick += 1
            ctx.dt = DT
            ctx.now += DT
            if row is not None:
                self.viewers.inputs["viewer"].dispatch([row])
            for node in (self.viewers, self.hits, self.body):
                node.inputs["step"].dispatch(make_step(self.world_id, self.entry.epoch, ctx.tick, PHASE_UPDATE,
                                                       ctx.now, DT))
            self.entry.world.clear_commands()  # the World takes commands off at the end of update


def character(entry) -> tuple[int, int]:
    """The model's entity (after a first tick has registered the types)."""
    world = entry.world
    e = world.create()
    world.add(e, "LocalTransform")
    world.add(e, "Articulated", model=0)
    return int(e), int(world.indices(e)[0])


def test_line_enters_the_capsules_it_crosses_and_misses_the_others():
    a = np.array([[0.0, 0, 0], [0, 0, -5], [0, 2, 0]])
    b = np.array([[1.0, 0, 0], [1, 0, -5], [1, 2, 0]])
    enter = line_capsules(np.array([0.5, 0, 3]), np.array([0.0, 0, -1]), a, b, np.array([0.1, 0.1, 0.1]))
    assert enter[0] == pytest.approx(2.9)
    assert enter[1] == pytest.approx(7.9)
    assert math.isinf(enter[2])  # 2 m above the line
    behind = line_capsules(np.array([0.5, 0, 3]), np.array([0.0, 0, 1]), a[:1], b[:1], np.array([0.1]))
    assert math.isinf(behind[0])


def test_a_line_enters_a_flat_strip_at_its_face_and_passes_by_it_where_a_round_body_about_its_bone_was():
    """A strip 6 cm wide and 1.2 cm thick beside its bone: a line onto its face enters it at the face, one beside the
    bone on the other side (inside a round body of its width about the bone) misses it, and one along its width enters
    at its edge; the same on a joint turned and moved; a round section from the joint is ``line_capsule_spans``."""
    base, tip = np.array([[0.035, 0.0, 0.0]]), np.array([[0.035, 0.1, 0.0]])
    across, thin, radius = np.array([[0.0, 0.0, 1.0]]), np.array([0.2]), np.array([0.03])
    still = Frames(0.0, np.zeros((1, 3)), np.array([[0.0, 0.0, 0.0, 1.0]]), np.zeros(3), np.array([0.0, 0, 0, 1]), 1.0)
    onto = section_spans(np.array([0.035, 0.05, 1.0]), np.array([0.0, 0, -1]), still, base, tip, across, thin, radius)
    assert onto[0][0] == pytest.approx(1.0 - 0.006) and onto[1][0] == pytest.approx(1.0 + 0.006)
    beside = section_spans(np.array([-0.02, 0.05, 1.0]), np.array([0.0, 0, -1]), still, base, tip, across, thin, radius)
    assert math.isinf(beside[0][0])
    assert line_capsules(np.array([-0.02, 0.05, 1.0]), np.array([0.0, 0, -1]), np.zeros((1, 3)), tip - base,
                         radius)[0] < 1.0  # a round body about the bone took it
    edge = section_spans(np.array([1.0, 0.05, 0.004]), np.array([-1.0, 0, 0]), still, base, tip, across, thin, radius)
    assert edge[0][0] == pytest.approx(1.0 - 0.035 - 0.03 * math.sqrt(1.0 - (0.004 / 0.006) ** 2))
    half = math.sqrt(0.5)  # the joint turned a quarter about y (x to -z) and 1 m up
    turned = Frames(0.0, np.array([[0.0, 1.0, 0.0]]), np.array([[0.0, half, 0.0, half]]), np.zeros(3),
                    np.array([0.0, 0, 0, 1]), 1.0)
    again = section_spans(np.array([1.0, 1.05, -0.035]), np.array([-1.0, 0, 0]), turned, base, tip, across, thin,
                          radius)  # onto its face, now facing +x
    assert again[0][0] == pytest.approx(1.0 - 0.006)
    a, b = np.zeros((2, 3)), np.array([[0.0, 0.1, 0.0], [0.1, 0.0, 0.0]])
    two = Frames(0.0, np.zeros((2, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)), np.zeros(3), np.array([0.0, 0, 0, 1]), 1.0)
    origin, way = np.array([0.02, 0.03, 1.0]), np.array([0.0, -0.6, -0.8])
    plain = line_capsule_spans(origin, way, a, b, np.array([0.04, 0.04]))
    sections = section_spans(origin, way, two, a, b, np.tile([0.0, 0.0, 1.0], (2, 1)), np.ones(2), np.array([0.04, 0.04]))
    assert np.allclose(sections[0], plain[0]) and np.allclose(sections[1], plain[1])


def test_a_viewer_is_an_entity_at_its_eye_drawn_as_the_kind_and_taken_out_after_the_timeout(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick(row=viewer_row(3, (0.1, 1.6, 0.8)))
    world = entry.world
    rows = world.view("Viewer")
    assert len(rows) == 1
    row = int(rows[0])
    assert world.col("Viewer", "number")[row] == 3
    assert world.col("LocalTransform", "pos")[row].tolist() == pytest.approx([0.1, 1.6, 0.8])
    assert world.has("Renderable")[row] and world.col("Renderable", "kind")[row] == 1
    assert all(world.has(name)[row] for name in form_components(SCENE_FORM))  # a row of the scene the pages draw
    chain.tick(row=viewer_row(3, (0.2, 1.6, 0.8)))
    assert len(world.view("Viewer")) == 1  # the same viewer: the same entity
    chain.tick(int(2.0 / DT) + 2)  # nothing comes for longer than the timeout
    assert len(world.view("Viewer")) == 0


def test_viewers_are_not_drawn_without_the_kind_and_it_is_said_once(world_of, caplog):
    world_id, entry = world_of(kinds=("none",))
    chain = Chain(world_id, entry)
    with caplog.at_level(logging.WARNING):
        chain.tick(2, row=viewer_row(1, (0, 1.5, 1)))
    row = int(entry.world.view("Viewer")[0])
    assert not entry.world.has("Renderable")[row]
    assert sum("no kind 'viewer'" in r.getMessage() for r in caplog.records) == 1


def test_a_pressing_line_on_the_head_is_a_contact_and_a_push_that_dents_and_comes_back(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)  # the capsules are written after the first tick
    # 1.56 m: above the round top of the trunk's capsule (1.535 m), so the pushed head does not leave the line to it
    world = entry.world
    head_before = angle(world.col("JointPose", "rot")[row, HEAD])
    press = viewer_row(2, (0, 1.56, 1), touch=True, origin=(0, 1.56, 1), direction=(0, 0, -1))
    chain.tick(row=press)
    assert world.col("Contacts", "joint")[row].tolist() == [HEAD, -1, -1, -1]
    assert world.col("Contacts", "viewer")[row, 0] == 2
    began = float(world.col("Contacts", "since")[row, 0])
    assert began == pytest.approx(entry.ctx.now)
    point = world.col("Contacts", "point")[row, 0]
    assert point[1] == pytest.approx(1.56, abs=0.01) and 0.0 < point[2] < 0.1  # the front of the head
    depths = []
    for _ in range(20):
        chain.tick(row=press)
        depths.append(float(world.col("Dents", "depth")[row, 0]))
    assert world.col("Contacts", "since")[row, 0] == pytest.approx(began)  # the same touch
    assert world.col("Dents", "joint")[row, 0] == HEAD
    assert max(depths) > 0.003  # 12 N × 0.6 mm/N = 7.2 mm at rest
    assert world.col("Dents", "radius")[row, 0] == pytest.approx(0.04)
    assert angle(world.col("JointPose", "rot")[row, HEAD]) > head_before + 0.5  # the push moved the head
    release = viewer_row(2, (0, 1.56, 1))
    after = []
    for _ in range(90):
        chain.tick(row=release)
        after.append(float(world.col("Dents", "depth")[row, 0]))
    assert world.col("Contacts", "joint")[row].tolist() == [-1, -1, -1, -1]
    assert min(after) < 0.0  # it comes back past the surface a little (a wobble)
    assert world.col("Dents", "joint")[row, 0] == -1 and after[-1] == 0.0  # at rest: let go


def head_skin(radius: float) -> np.ndarray:
    """Vertices (model frame) on a cylinder of ``radius`` about the head's upright line (x 0, z 0, y 1.50 to 1.58)."""
    turn = 2.0 * np.pi * np.arange(16) / 16
    return np.concatenate([np.stack([radius * np.sin(turn), np.full(16, y), radius * np.cos(turn)], axis=1)
                           for y in np.linspace(1.50, 1.58, 8)])


def test_a_press_is_taken_on_the_skin_of_a_joint_fitted_to_it(world_of, tmp_path):
    (tmp_path / "models" / "m.vrm").write_bytes(glb(*with_skin(model_doc(), {3: head_skin(0.08)}, at={3: (0.0, 1.5, 0.0)})))  # node 3: Head
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(2)
    world = entry.world
    assert world.col("JointCapsules", "radius")[row, HEAD] == pytest.approx(0.08, abs=0.01)  # not the body's 0.035
    assert world.col("JointCapsules", "radius")[row, SPINE] == pytest.approx(0.035)  # no skin: its body
    chain.tick(row=viewer_row(1, (0, 1.53, 1), touch=True, origin=(0, 1.53, 1), direction=(0, 0, -1)))
    assert world.col("Contacts", "joint")[row, 0] == HEAD
    point = world.col("Contacts", "point")[row, 0]
    assert point[2] == pytest.approx(0.08, abs=0.012)  # on the skin's front, where the page draws the dent


def test_the_end_of_a_chain_no_vertex_follows_is_neither_touched_nor_stops_the_line(world_of, tmp_path):
    """The hair's tip bone draws nothing (no vertex follows it; its body lies past the drawn hair, as a VRM's end
    bones): a line through its body alone touches nothing, one through the drawn hair touches the hair, and one through
    the tip's body on into the spine touches the spine."""
    (tmp_path / "models" / "m.vrm").write_bytes(glb(*skinned(model_doc(), [5, 4, 3, 2])))  # not the ribbon, the tip
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(2)
    world = entry.world
    assert world.col("JointCapsules", "touch")[row, TIP] == 0
    assert world.col("JointCapsules", "radius")[row, TIP] == 0.0
    chain.tick(row=viewer_row(1, (1, 1.47, -0.05), touch=True, origin=(1, 1.47, -0.05), direction=(-1, 0, 0)))
    assert world.col("Contacts", "joint")[row, 0] == -1  # through the tip's body alone: nothing
    chain.tick(row=viewer_row(1, (1, 1.55, -0.056), touch=True, origin=(1, 1.55, -0.056), direction=(-1, 0, 0)))
    assert world.col("Contacts", "joint")[row, 0] == HAIR
    chain.tick(row=viewer_row(1, (0, 1.47, -1), touch=True, origin=(0, 1.47, -1), direction=(0, 0, 1)))
    assert world.col("Contacts", "joint")[row, 0] == SPINE  # from behind, through the tip's body and into the spine's


def test_every_joint_with_a_touch_body_is_hit_with_no_list_of_parts(world_of):
    """A model is touched as one body: the trunk is hit as the head is, with no entry naming what may be touched."""
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(2)
    assert entry.world.col("JointCapsules", "touch")[row, SPINE] == 1
    chain.tick(row=viewer_row(1, (0, 1.35, 1), touch=True, origin=(0, 1.35, 1), direction=(0, 0, -1)))
    assert entry.world.col("Contacts", "joint")[row, 0] == SPINE


def test_a_force_at_a_point_off_the_center_turns_the_body_more(world_of):
    turned = []
    for at in (0, 1):
        world_id, entry = world_of()
        node = ArticulationSystem("body")
        chain = Chain(world_id, entry)
        chain.tick()
        _, row = character(entry)
        chain.tick(30)
        world = entry.world
        for _ in range(6):
            e = int(world.ids(np.array([row]))[0])
            world.add(e, "JointForces", joint=[SPINE, -1, -1, -1], force=[[10, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                      at=[at, 0, 0, 0], point=[[0, 1.7, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
            chain.tick()
        turned.append(angle(world.col("JointPose", "rot")[row, SPINE]))
        assert node.errors == 0
    assert turned[1] > turned[0] + 0.2


@pytest.mark.parametrize("max_bend", [0.5, 0.0])
def test_a_press_on_a_light_strand_of_hair_bends_it_without_an_unstable_step(world_of, tmp_path, monkeypatch, caplog,
                                                                             max_bend):
    monkeypatch.chdir(tmp_path)  # MuJoCo writes MUJOCO_LOG.TXT where it runs when it goes unstable
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.body.set_properties({"max_bend": max_bend})
    chain.hits.set_properties({"reach": 0.02})  # the press of this test as first written: 2 cm out on the strand
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    press = viewer_row(1, (1, 1.54, -0.075), touch=True, origin=(1, 1.54, -0.075), direction=(-1, 0, 0))  # from the side, behind the head (it leans back)
    n = int(world.col("JointPose", "count")[row])
    turned, last, hair = [], world.col("JointPose", "rot")[row, :n].astype(np.float64), []
    with caplog.at_level(logging.WARNING):
        for k in range(120):
            chain.tick(row=press if k < 60 else viewer_row(1, (1, 1.54, -0.075)))
            if k == 0:
                assert world.col("Contacts", "joint")[row, 0] == HAIR
            now = world.col("JointPose", "rot")[row, :n].astype(np.float64)
            dots = np.abs(np.sum(now * last, axis=1)).clip(0.0, 1.0)
            turned.append(float(np.degrees(2.0 * np.arccos(dots)).max()))
            hair.append(angle(now[HAIR]))
            last = now
    resets = next(iter(chain.body._solvers.values()))[1].resets
    said = [r for r in caplog.records if "put back at rest" in r.getMessage()]
    if max_bend == 0.0:  # 12 N as given on 22 g of hair: what the bend keeps from happening
        assert resets > 0 and said
    else:
        assert resets == 0 and not said
        assert 10.0 < max(hair) < 60.0  # it bends, within about twice max_bend
        assert max(turned) < 30.0  # no jump
        assert hair[-1] < 10.0  # and comes back when let go


def held_at(world, row: int) -> np.ndarray:
    """Where the point the first contact holds is now (the model's frame)."""
    return world.col("Contacts", "point")[row, 0].astype(np.float64)


def test_a_grab_holds_the_point_it_first_touches_and_draws_it_to_the_finger_without_a_push(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    eye = (0, 1.53, 1)
    spine_rest = angle(world.col("JointPose", "rot")[row, SPINE])
    chain.tick(row=viewer_row(2, eye, touch=GRAB, origin=eye))
    began = float(world.col("Contacts", "since")[row, 0])
    assert world.col("JointGrabs", "joint")[row].tolist() == [HEAD, -1]
    viewer = int(world.view("Viewer")[0])
    assert world.col("Viewer", "touch")[viewer] == GRAB
    assert world.col("ViewerHold", "joint")[viewer] == HEAD
    distance = float(world.col("ViewerHold", "distance")[viewer])
    start = held_at(world, row)
    assert distance == pytest.approx(1.0 - start[2], abs=0.01)  # where the line entered the head
    assert world.col("JointGrabs", "to")[row, 0].tolist() == pytest.approx(start.tolist(), abs=0.01)
    depths = []
    for _ in range(60):  # the finger goes 8 cm to the side: the line moves, the point goes with it
        chain.tick(row=viewer_row(2, eye, touch=GRAB, origin=(0.08, 1.53, 1)))
        depths.append(float(world.col("Dents", "depth")[row, 0]))
    assert world.col("JointGrabs", "to")[row, 0].tolist() == pytest.approx([0.08, 1.53, 1.0 - distance], abs=1e-5)
    moved = held_at(world, row) - start
    assert moved[0] > 0.04  # drawn toward the finger
    assert angle(world.col("JointPose", "rot")[row, SPINE]) > 1.0  # the spine bends with it: one body
    assert max(depths) == 0.0  # a grab does not push
    assert world.col("Dents", "joint")[row].tolist()[MAX_FORCES:] == [HEAD, -1]  # it dents in its own slot
    assert world.col("Dents", "point")[row, MAX_FORCES].tolist() == pytest.approx(
        world.col("JointGrabs", "point")[row, 0].tolist())  # where it holds
    assert float(world.col("Dents", "depth")[row, MAX_FORCES]) == pytest.approx(0.007, abs=0.001)  # grip, at rest
    for _ in range(30):  # the line leaves the head: the grab still holds
        chain.tick(row=viewer_row(2, eye, touch=GRAB, origin=(0.3, 1.53, 1)))
    assert world.col("JointGrabs", "joint")[row, 0] == HEAD
    assert world.col("Contacts", "since")[row, 0] == pytest.approx(began)
    chain.tick(row=viewer_row(2, eye, origin=eye))  # let go
    assert world.col("JointGrabs", "joint")[row].tolist() == [-1, -1]
    assert world.col("Contacts", "joint")[row, 0] == -1
    assert not world.has("ViewerHold")[viewer]
    chain.tick(180, row=viewer_row(2, eye, origin=eye))
    assert angle(world.col("JointPose", "rot")[row, SPINE]) == pytest.approx(spine_rest, abs=0.5)  # its own pose
    assert world.col("Dents", "joint")[row, MAX_FORCES] == -1  # the skin let go comes back and the dent is let go


def test_a_press_that_goes_on_as_a_grab_is_one_touch(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    eye = (0, 1.53, 1)
    chain.tick(18, row=viewer_row(5, eye, touch=True, origin=eye))  # a page's long press begins as a press
    began = float(world.col("Contacts", "since")[row, 0])
    pressed = held_at(world, row)
    off = (0.5, 1.53, 1)  # the push has moved the body off the line (here: the line is off it)
    chain.tick(row=viewer_row(5, eye, touch=GRAB, origin=off))
    assert world.col("JointGrabs", "joint")[row].tolist() == [HEAD, -1]  # it holds what it pressed
    assert world.col("Contacts", "since")[row, 0] == pytest.approx(began)  # the face does not startle again
    viewer = int(world.view("Viewer")[0])
    assert float(world.col("ViewerHold", "distance")[viewer]) == pytest.approx(1.0 - pressed[2], abs=0.01)
    assert world.col("JointGrabs", "to")[row, 0].tolist() == pytest.approx([0.5, 1.53, pressed[2]], abs=0.01)


def test_a_press_whose_line_left_the_body_goes_on_as_a_grab_of_the_point_it_first_touched(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    eye = (0, 1.53, 1)
    off = (0.5, 1.53, 1)
    chain.tick(6, row=viewer_row(5, eye, touch=True, origin=eye))  # a long press on the head ...
    began = float(world.col("Contacts", "since")[row, 0])
    viewer = int(world.view("Viewer")[0])
    assert world.col("ViewerPress", "joint")[viewer] == HEAD
    chain.tick(12, row=viewer_row(5, eye, touch=True, origin=off))  # ... whose line the head has left (it moved on)
    assert world.col("Contacts", "joint")[row, 0] == -1
    assert world.col("ViewerPress", "joint")[viewer] == HEAD  # the press keeps the point it first touched
    chain.tick(row=viewer_row(5, eye, touch=GRAB, origin=off))  # and goes on as a grab
    assert world.col("JointGrabs", "joint")[row].tolist() == [HEAD, -1]  # it holds what it pressed, not nothing
    assert world.col("Contacts", "since")[row, 0] == pytest.approx(began)  # one touch: the face does not startle
    assert not world.has("ViewerPress")[viewer]
    start = held_at(world, row)
    for _ in range(60):
        chain.tick(row=viewer_row(5, eye, touch=GRAB, origin=off))
    assert held_at(world, row)[0] - start[0] > 0.04  # drawn toward the finger


def test_a_press_whose_line_has_come_onto_another_part_goes_on_as_a_grab_of_the_part_it_first_touched(world_of):
    """A long press on a part that moves on, the line then on another part (a waving hand, the hair behind it): the
    grab holds the part the finger was put on, where it is now, not the part the line is on."""
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    eye = (0, 1.53, 1)
    low = (0, 1.35, 1)  # the line on the spine
    chain.tick(6, row=viewer_row(5, eye, touch=True, origin=eye))  # a long press on the head ...
    viewer = int(world.view("Viewer")[0])
    chain.tick(12, row=viewer_row(5, eye, touch=True, origin=low))  # ... whose line is on the spine now
    assert world.col("Contacts", "joint")[row, 0] == SPINE
    assert world.col("ViewerPress", "joint")[viewer] == HEAD
    chain.tick(row=viewer_row(5, eye, touch=GRAB, origin=low))  # and goes on as a grab
    assert world.col("JointGrabs", "joint")[row].tolist() == [HEAD, -1]  # the head, not the spine the line is on
    assert world.col("JointGrabs", "to")[row, 0, :2].tolist() == pytest.approx([0.0, 1.35], abs=0.01)  # on the line
    start = held_at(world, row)
    for _ in range(60):
        chain.tick(row=viewer_row(5, eye, touch=GRAB, origin=low))
    assert start[1] - held_at(world, row)[1] > 0.01  # the head drawn down toward the finger (the spine bends)


def test_a_press_slid_off_and_back_onto_a_body_is_one_touch_and_a_lifted_one_is_forgotten(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    eye = (0, 1.53, 1)
    off = (0.5, 1.53, 1)
    chain.tick(4, row=viewer_row(3, eye, touch=True, origin=eye))
    began = float(world.col("Contacts", "since")[row, 0])
    chain.tick(4, row=viewer_row(3, eye, touch=True, origin=off))
    chain.tick(2, row=viewer_row(3, eye, touch=True, origin=eye))  # back on the head, still pressed
    assert world.col("Contacts", "since")[row, 0] == pytest.approx(began)
    chain.tick(row=viewer_row(3, eye, origin=eye))  # lifted
    viewer = int(world.view("Viewer")[0])
    assert not world.has("ViewerPress")[viewer]
    chain.tick(row=viewer_row(3, eye, touch=GRAB, origin=off))  # a new grab off the bodies
    assert world.col("JointGrabs", "joint")[row].tolist() == [-1, -1]


def test_a_grab_that_begins_off_the_bodies_holds_nothing_till_the_finger_is_lifted(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    eye = (0, 1.53, 1)
    chain.tick(row=viewer_row(4, eye, touch=GRAB, origin=(0.5, 1.53, 1)))  # off the head
    chain.tick(10, row=viewer_row(4, eye, touch=GRAB, origin=eye))  # then onto it, still held down
    assert world.col("JointGrabs", "joint")[row].tolist() == [-1, -1]
    assert world.col("Contacts", "joint")[row, 0] == -1
    chain.tick(row=viewer_row(4, eye, origin=eye))  # lifted
    chain.tick(row=viewer_row(4, eye, touch=GRAB, origin=eye))  # and a new grab on the head
    assert world.col("JointGrabs", "joint")[row].tolist() == [HEAD, -1]


def test_two_viewers_grab_in_two_slots_and_a_third_holds_nothing(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    rows = np.concatenate([viewer_row(n, (0, 1.53, 1), touch=GRAB, origin=(0, y, 1)) for n, y in
                           ((1, 1.53), (2, 1.55), (3, 1.51))])
    chain.tick(row=rows)
    assert world.col("JointGrabs", "joint")[row].tolist() == [HEAD, HEAD]
    assert sorted(world.col("Contacts", "viewer")[row, :2].tolist()) == [1, 2]  # by number
    assert world.col("Contacts", "joint")[row, 2] == -1


def test_a_body_in_front_is_touched_and_hides_what_is_behind_it(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, behind = character(entry)
    front, _ = character(entry)
    world = entry.world
    front = int(world.indices(front)[0])
    chain.tick()
    world.col("LocalToWorld", "pos")[front] = [0.0, 0.0, 0.5]  # a second body in front of it (as the hierarchy puts it),
    world.col("LocalToWorld", "rot")[front] = [0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)]  # its hair aside
    chain.tick(30)
    chain.tick(row=viewer_row(1, (0, 1.55, 2), touch=True, origin=(0, 1.55, 2), direction=(0, 0, -1)))
    assert world.col("Contacts", "joint")[[front, behind], 0].tolist() == [HEAD, -1]  # the front body's head
    chain.tick(row=viewer_row(1, (0, 1.55, 2)))
    chain.tick(row=viewer_row(1, (0, 1.55, 2), touch=GRAB, origin=(0, 1.55, 2), direction=(0, 0, -1)))
    assert world.col("JointGrabs", "joint")[[front, behind], 0].tolist() == [HEAD, -1]
    chain.tick(row=viewer_row(1, (0, 1.55, 2)))
    chain.tick(row=viewer_row(1, (0, 1.55, -1), touch=True, origin=(0, 1.55, -1), direction=(0, 0, 1)))
    assert world.col("Contacts", "joint")[behind, 0] == HAIR  # from behind: the hair, which hangs behind the head


SIDE = np.array([0.5, 0.0, 0.0], dtype=np.float32)  # a move of every joint, in the model's frame


# the skin's slots of model_doc's head and hair (its skin's joints are nodes 7, 6, 4, 3, 2, 1) and their rest places
HEAD_SLOT, HAIR_SLOT = 3, 2
DRAWN_AT = {HEAD_SLOT: (0.0, 1.5, 0.0), HAIR_SLOT: (0.0, 1.6, -0.05)}


def quad(x: tuple[float, float], z: float) -> np.ndarray:
    """Two triangles (6 corners, model frame) facing +Z at ``z``, from x ``x[0]`` to ``x[1]`` and y 1.46 to 1.56."""
    (x0, x1), y0, y1 = x, 1.46, 1.56
    return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y0, z], [x1, y1, z], [x0, y1, z]])


def drawn_face(world_of, tmp_path):
    """A world whose model's head carries a drawn face 2 cm before its bone (inside its capsule, 3.5 cm wide) and its
    hair a strip 3 cm before it on the right (x 0 to 6 cm): (chain, world, row)."""
    doc, binary = with_skin(model_doc(), {HEAD_SLOT: quad((-0.06, 0.06), 0.02), HAIR_SLOT: quad((0.0, 0.06), 0.03)},
                            at=DRAWN_AT, triangles=True)
    (tmp_path / "models" / "m.vrm").write_bytes(glb(doc, binary))
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(2)
    return chain, entry.world, row


def pressed_at(chain, world, row, x: float) -> tuple[int, np.ndarray]:
    """The joint and the point (model frame) a press from the front at x, y 1.51 touches (-1: none)."""
    chain.tick(row=viewer_row(1, (x, 1.51, 1), touch=True, origin=(x, 1.51, 1), direction=(0, 0, -1)))
    joint = int(world.col("Contacts", "joint")[row, 0])
    point = world.col("Contacts", "point")[row, 0].astype(np.float64)
    chain.tick(30, row=viewer_row(1, (x, 1.51, 1)))  # lifted: the next press is a touch of its own
    return joint, point


def test_a_line_touches_the_drawn_triangle_it_crosses_first_not_the_capsule_it_enters_first(world_of, tmp_path):
    """On a model with a drawn skin, the line touches what is drawn under the finger: the face where the head's
    capsule reaches before it, the strip of hair before the face where the capsule of the head is entered first (as
    a sleeve's body reaches before the strip of hair drawn in front of it), and the strip where it is beside every
    capsule; the point is on the triangle, where the dent is drawn."""
    chain, world, row = drawn_face(world_of, tmp_path)
    joint, point = pressed_at(chain, world, row, -0.03)
    assert joint == HEAD
    assert point[2] == pytest.approx(0.02, abs=0.004)  # on the drawn face, not on the capsule (2.4 cm before it)
    joint, point = pressed_at(chain, world, row, 0.03)
    assert joint == HAIR  # the head's capsule is entered at z 1.8 cm, behind the strip drawn at 3 cm
    assert point[2] == pytest.approx(0.03, abs=0.004)
    joint, _ = pressed_at(chain, world, row, 0.05)
    assert joint == HAIR  # beside the head's capsule and the hair's: the strip is drawn there
    joint, _ = pressed_at(chain, world, row, 0.09)
    assert joint == -1  # beside every triangle: nothing is drawn there


def test_the_drawn_skin_is_drawn_by_the_joints_each_corner_follows_and_gives_the_one_followed_most_where_hit():
    """A triangle carried by joint 0 whose first corner follows joint 0 by 0.6 and joint 1 by 0.4, its second joint 0
    and its third joint 1 alone, on a pose where joint 0 is moved 1 m up and turned a quarter round about z and joint 1
    is moved 1 m along x: each corner is drawn between where its joints put it, by the weights (as a page skins it),
    and a line touches, where it crosses it, the joint the skin there follows most. Where the triangle would be if
    joint 0 carried it as one piece, nothing is drawn; a line past it, or before its origin, touches none."""
    corners = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])  # at rest, where both frames are
    follows = np.array([[[0, 1], [0, -1], [1, -1]]])
    weights = np.array([[[0.6, 0.4], [1.0, 0.0], [1.0, 0.0]]])
    places = np.stack([corners, corners], axis=2) * (weights > 0.0)[..., None]
    drawn = DrawnSkin.of((SkinFaces(corners, follows, weights, places), SkinFaces.none()))
    assert drawn is not None
    a = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    rot = np.array([[0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)], [0.0, 0.0, 0.0, 1.0]])
    drawn_at = np.array([[0.4, 0.6], [0.0, 2.0], [1.0, 1.0]])  # 0.6 (0, 1) + 0.4 (1, 0); (0, 2) by joint 0; (1, 1)
    way = np.array([0.0, 0.0, -1.0])
    for share, joint in (((0.1, 0.1, 0.8), 1), ((0.1, 0.8, 0.1), 0), ((0.8, 0.1, 0.1), 0)):
        x, y = np.array(share) @ drawn_at
        t, shares = drawn.first_hit(a, rot, np.array([x, y, 2.0]), way)
        assert t == pytest.approx(2.0) and shares is not None and int(np.argmax(shares)) == joint
        assert shares.sum() == pytest.approx(1.0)
    assert drawn.first_hit(a, rot, np.array([-0.5, 1.2, 2.0]), way) == (np.inf, None)  # in the one-piece triangle
    assert drawn.first_hit(a, rot, np.array([0.8, 1.8, 2.0]), way) == (np.inf, None)
    assert drawn.first_hit(a, rot, np.array([0.84, 1.06, -1.0]), way) == (np.inf, None)  # the triangle is behind it
    assert DrawnSkin.of((SkinFaces.none(),)) is None


def test_the_line_frame_is_turned_from_the_model_frame_with_the_way_as_its_third_axis():
    for way in ((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.3, -0.5, -0.81), (0.0, 0.6, -0.8)):
        way = np.array(way) / np.linalg.norm(way)
        frame = line_frame(way)
        assert np.allclose(frame @ frame.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(frame) == pytest.approx(1.0)
        assert frame[2].tolist() == way.tolist()


def test_placings_move_a_point_of_each_joints_frame_into_the_lines_frame_from_its_origin():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(5, 3))
    rot = rng.normal(size=(5, 4))
    rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    origin, way = np.array([0.2, 1.4, 2.0]), np.array([0.3, -0.5, -0.81]) / np.linalg.norm([0.3, -0.5, -0.81])
    point = rng.normal(size=(5, 3))
    m = placings(a, rot, origin, way)
    expected = (a + quat_rotate(rot, point) - origin) @ line_frame(way).T
    assert np.allclose(np.einsum("nij,nj->ni", m, np.c_[point, np.ones(5)]), expected, atol=1e-12)


def test_a_triangle_drawn_between_two_joints_is_touched_by_a_line_that_passes_between_their_balls():
    """A triangle whose corners follow two joints by half each, the joints moved 1 m apart either way along x: it is
    drawn where it is at rest, between the balls about its corners in each joint's frame (each 1 m off it, as wide
    as the triangle), and a line through it touches it; one beside the box about the two balls touches none."""
    corners = np.array([[[-0.2, -0.2, 0.0], [0.2, -0.2, 0.0], [0.0, 0.2, 0.0]]])
    follows = np.full((1, 3, 2), [0, 1])
    weights = np.full((1, 3, 2), 0.5)
    drawn = DrawnSkin.of((SkinFaces(corners, follows, weights, np.stack([corners, corners], axis=2)),
                          SkinFaces.none()))
    assert drawn is not None
    a = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    rot = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    way = np.array([0.0, 0.0, -1.0])
    t, shares = drawn.first_hit(a, rot, np.array([0.05, 0.0, 2.0]), way)
    assert t == pytest.approx(2.0) and shares is not None and shares.tolist() == pytest.approx([0.5, 0.5])
    assert drawn.first_hit(a, rot, np.array([0.0, 0.5, 2.0]), way) == (np.inf, None)


def test_the_first_drawn_triangle_is_touched_whatever_joint_carries_it(world_of, tmp_path):
    """The triangle the line crosses first is touched, at the joint its skin follows most, and hides what is drawn
    behind it: no joint is left out."""
    chain, world, row = drawn_face(world_of, tmp_path)
    assert pressed_at(chain, world, row, 0.03)[0] == HAIR  # the strip of hair in front of the face
    assert pressed_at(chain, world, row, -0.03)[0] == HEAD


def test_the_view_time_is_taken_back_to_the_lag_behind_now_across_the_turn_of_its_remainder():
    assert view_lag(12.2, 12.3) == pytest.approx(0.1)
    assert view_lag(999.95, 1000.05) == pytest.approx(0.1)  # the remainder turned between the two
    assert view_lag(float(np.float32(3456.75 % VIEW_TIME_TURN)), 3456.875) == pytest.approx(0.125, abs=1e-4)
    assert view_lag(0.0, 12.3) == 0.0  # not given: the newest
    assert view_lag(12.32, 12.3) == 0.0  # ahead of now (a viewer's clock a little ahead): the newest


def test_the_frames_between_two_ticks_go_the_share_of_the_way_the_time_is():
    half = np.array([[0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]])
    before = Frames(1.0, np.zeros((1, 3)), np.array([[0.0, 0.0, 0.0, 1.0]]), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)
    after = Frames(2.0, np.ones((1, 3)), -half, np.array([2.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), 1.0)
    between = frames_between(before, after, 1.25)
    assert between.a.tolist() == [[0.25, 0.25, 0.25]] and between.pos.tolist() == [0.5, 0.0, 0.0]
    assert np.linalg.norm(between.rot[0]) == pytest.approx(1.0)
    turned = 2.0 * math.degrees(math.atan2(between.rot[0, 2], between.rot[0, 3]))
    assert 0.0 < turned < 45.0  # a quarter of the way along the shorter way (-half is the same turn as half)


def test_a_line_is_tested_on_the_pose_its_viewer_sees_and_the_point_is_given_where_it_is_now(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    world = entry.world
    eye = (0, 1.53, 1)
    chain.tick(30, row=viewer_row(1, eye))  # a viewer looks on: the touch bodies of its last ticks are kept
    seen = entry.ctx.now - 0.2
    chain.tick(row=viewer_row(9, eye, touch=True, origin=eye))  # a press on the head where it stands (to compare)
    pressing = next(v for v in world.view("Viewer").tolist() if world.col("Viewer", "number")[v] == 9)
    still = world.col("ViewerPress", "point")[pressing].astype(np.float64)
    chain.tick(row=viewer_row(9, eye))
    for _ in range(3):  # the body has moved 0.5 m to the side since (as a fast hand does in a few ticks)
        world.col("JointCapsules", "a")[row] += SIDE
        chain.tick(row=viewer_row(1, eye))
    world.col("JointCapsules", "a")[row] += SIDE
    chain.tick(row=viewer_row(2, eye, touch=True, origin=eye))  # where it was: on the newest pose, nothing
    assert world.col("Contacts", "joint")[row].tolist() == [-1, -1, -1, -1]
    world.col("JointCapsules", "a")[row] += SIDE
    chain.tick(row=viewer_row(3, eye, touch=True, origin=eye, view_time=seen))  # on the pose its viewer sees: the head
    viewer = next(v for v in world.view("Viewer").tolist() if world.col("Viewer", "number")[v] == 3)
    assert world.col("Viewer", "lag")[viewer] == pytest.approx(entry.ctx.now - seen, abs=1e-4)
    assert world.col("Contacts", "joint")[row].tolist() == [HEAD, -1, -1, -1]
    assert world.col("ViewerPress", "point")[viewer] == pytest.approx(still, abs=1e-4)  # where the finger was put
    assert held_at(world, row)[0] == pytest.approx(0.5, abs=0.01)  # the point where the head is now
    assert world.col("JointForces", "point")[row, 0][0] == pytest.approx(0.5, abs=0.01)  # pushed there
    chain.tick(row=viewer_row(3, eye))
    rewinds = RayHitSystem("hits")
    rewinds.set_properties({"rewind": 0.0})
    chain.hits = rewinds
    world.col("JointCapsules", "a")[row] += SIDE
    chain.tick(row=viewer_row(4, eye, touch=True, origin=eye, view_time=seen))  # rewind 0: the newest pose only
    assert world.col("Contacts", "joint")[row].tolist() == [-1, -1, -1, -1]


def test_a_grab_begun_on_the_pose_its_viewer_sees_holds_that_point_at_the_distance_it_saw(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    world = entry.world
    eye = (0, 1.53, 1)
    chain.tick(30, row=viewer_row(1, eye))
    seen = entry.ctx.now - 0.2
    world.col("JointCapsules", "a")[row] += SIDE
    chain.tick(row=viewer_row(6, eye, touch=GRAB, origin=eye, view_time=seen))
    assert world.col("JointGrabs", "joint")[row].tolist() == [HEAD, -1]  # not a grab begun off the bodies
    viewer = next(v for v in world.view("Viewer").tolist() if world.col("Viewer", "number")[v] == 6)
    distance = float(world.col("ViewerHold", "distance")[viewer])
    assert 0.8 < distance < 1.0  # the front of the head where the viewer saw it, about 0.9 m from the eye
    assert world.col("JointGrabs", "to")[row, 0][2] == pytest.approx(1.0 - distance, abs=1e-4)  # the finger on the line


EYE = (0.0, 1.56, 1.0)  # in front of the head, at the height the press test touches it


def swept(angle: float, origin=EYE) -> np.ndarray:
    """A pressing row whose line is turned ``angle`` radians about y from straight at the head (-z)."""
    return viewer_row(2, origin, touch=True, origin=origin, direction=(math.sin(angle), 0.0, -math.cos(angle)))


def head_x(world, row: int, ticks: list[float]) -> None:
    """Keep the x of the head's frame (the model's frame) after each tick."""
    ticks.append(float(world.col("JointCapsules", "a")[row, HAIR][0]))


def test_a_finger_swept_fast_onto_the_head_strikes_it_along_the_sweep_and_bounces_off(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.hits.set_properties({"strike_mass": 0.05, "strike_most": 10.0})
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    chain.tick(row=swept(0.25))
    assert world.col("Contacts", "joint")[row, 0] == -1  # beside the head: the line touches nothing yet
    rest_x = float(world.col("JointCapsules", "a")[row, HAIR][0])
    chain.tick()  # no line comes in this tick: a sweep spans at least SWEEP_LEAST (two ticks here)
    chain.tick(row=swept(0.0))
    struck_at = entry.ctx.now
    assert world.col("Contacts", "joint")[row, 0] == HEAD
    point = world.col("Contacts", "point")[row, 0]
    # the line's direction swept 0.25 rad in two ticks, at the distance it touches the head: 6.6 m/s, 0.05 kg
    speed = float(np.linalg.norm(np.array([math.sin(0.25), 0.0, -math.cos(0.25)]) - [0.0, 0.0, -1.0])) \
        * (EYE[2] - float(point[2])) / (2 * DT)
    assert speed > 5.0
    assert world.col("Contacts", "strike")[row, 0] == pytest.approx(0.05 * speed, rel=0.02)
    assert world.col("Dents", "struck")[row, 0] == pytest.approx(0.05 * speed, rel=0.02)
    assert world.col("Contacts", "since")[row, 0] == pytest.approx(struck_at)
    xs: list[float] = []
    for _ in range(6):  # the hand bounced off: for strike_s (0.2 s) the still line presses nothing
        chain.tick(row=swept(0.0))
        assert world.col("Contacts", "joint")[row, 0] == -1
        assert world.col("Dents", "struck")[row, 0] == 0.0
        head_x(world, row, xs)
    assert min(xs) < rest_x - 0.002  # swept toward -x, the head goes with it
    chain.tick(7, row=swept(0.0))  # then the finger still on the head presses it again, as a new touch
    assert world.col("Contacts", "joint")[row, 0] == HEAD
    assert world.col("Contacts", "strike")[row, 0] == 0.0
    assert world.col("Contacts", "since")[row, 0] >= struck_at + 0.2 - 1e-6


def test_a_strike_gives_at_most_strike_most_and_none_below_strike_speed(world_of):
    for most, sweep, expected in ((0.3, 0.25, 0.3), (10.0, 0.08, 0.0)):  # capped; 2.2 m/s, under 2.5 m/s: a press
        world_id, entry = world_of()
        chain = Chain(world_id, entry)
        chain.hits.set_properties({"strike_most": most})
        chain.tick()
        _, row = character(entry)
        chain.tick(30)
        chain.tick(row=swept(sweep))
        chain.tick()  # the sweep spans two ticks (SWEEP_LEAST)
        chain.tick(row=swept(0.0))
        world = entry.world
        assert world.col("Contacts", "joint")[row, 0] == HEAD
        assert world.col("Contacts", "strike")[row, 0] == pytest.approx(expected)
        chain.tick(row=swept(0.0))
        assert world.col("Contacts", "joint")[row, 0] == (-1 if expected else HEAD)


def test_a_sweep_is_timed_by_the_view_times_its_lines_were_made_at_not_the_ticks_they_came_in(world_of):
    # A page makes its lines faster than the ticks take them: two lines two ticks apart on its clock (its view time)
    # come three ticks apart, the one between them in the same tick as the first and dropped (Viewers keeps the
    # newest). The line turned 0.12 rad: over its view times (two ticks) 3.3 m/s, a strike; over the ticks it came in
    # 2.2 m/s.
    for view, expected in ((True, 3.3), (False, 0.0)):  # no view time: timed by the ticks the lines came in
        world_id, entry = world_of()
        chain = Chain(world_id, entry)
        chain.hits.set_properties({"strike_most": 10.0})
        chain.tick()
        _, row = character(entry)
        chain.tick(30)
        made = entry.ctx.now + DT - 0.1  # the first line's view time: 0.1 s behind the tick it comes in
        first, second = swept(0.12), swept(0.0)
        if view:
            first[0, -1], second[0, -1] = made % VIEW_TIME_TURN, (made + 2 * DT) % VIEW_TIME_TURN
        chain.tick(row=first)
        chain.tick(2)  # no line comes in these ticks
        chain.tick(row=second)
        world = entry.world
        assert world.col("Contacts", "joint")[row, 0] == HEAD
        assert world.col("Contacts", "strike")[row, 0] == pytest.approx(0.4 * expected, rel=0.1)


def test_a_line_made_one_frame_after_the_kept_one_is_not_taken_so_a_late_input_does_not_strike(world_of):
    # A slow stroke whose input came late once: the finger stood still a frame, then caught up in the next (0.06 rad in
    # one frame, 3.3 m/s if timed over it). The lines are a frame (a tick here) apart on the page's clock.
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.hits.set_properties({"strike_most": 10.0})
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    made = entry.ctx.now + DT - 0.1
    world = entry.world
    for frame, turn in enumerate((0.06, 0.06, 0.0, 0.0)):  # still for a frame, the jump, then still again
        line = swept(turn)
        line[0, -1] = (made + frame * DT) % VIEW_TIME_TURN
        chain.tick(row=line)
        assert world.col("Contacts", "strike")[row, 0] == 0.0  # the jump is taken over two frames: 1.6 m/s, a press
    assert world.col("Contacts", "joint")[row, 0] == HEAD


def test_a_view_time_gone_back_gives_no_sweep(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    made = entry.ctx.now + DT - 0.1
    first, second = swept(0.25), swept(0.0)
    first[0, -1], second[0, -1] = made % VIEW_TIME_TURN, (made - DT) % VIEW_TIME_TURN  # its clock went back a tick
    chain.tick(row=first)
    chain.tick(row=second)
    world = entry.world
    assert world.col("Contacts", "joint")[row, 0] == HEAD and world.col("Contacts", "strike")[row, 0] == 0.0


def test_an_eye_moved_with_its_still_finger_does_not_strike_and_a_line_too_old_gives_no_sweep(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(30)
    world = entry.world
    chain.tick(row=swept(0.0, origin=(0.3, 1.56, 1.0)))  # the eye moved 0.3 m in a tick (18 m/s), the line kept its way
    chain.tick(row=swept(0.0))
    assert world.col("Contacts", "joint")[row, 0] == HEAD and world.col("Contacts", "strike")[row, 0] == 0.0
    chain.tick(row=viewer_row(2, EYE))  # lifted
    chain.tick(row=swept(0.25))
    chain.tick(16)  # no line comes for more than SWEEP_GAP (0.25 s): the finger was lost
    chain.tick(row=swept(0.0))
    assert world.col("Contacts", "joint")[row, 0] == HEAD and world.col("Contacts", "strike")[row, 0] == 0.0
    assert world.has("ViewerLine")[world.view("Viewer")].all()  # a pressing viewer keeps its line
    chain.tick(row=viewer_row(2, EYE))
    assert not world.has("ViewerLine")[world.view("Viewer")].any()  # lifted: no line kept
