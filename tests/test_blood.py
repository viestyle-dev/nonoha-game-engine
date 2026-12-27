"""Blood: the skin under a held dent goes pale and the blood comes back after it is let go (redder for a while after a
long hold), and the joints the model's entry names flush after the body moves (blood.py)."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest
from test_articulation import glb, model_doc, with_skin
from test_flesh import head_points

from nonoha_game_engine import requests, systems, worlds
from nonoha_game_engine.articulation import MAX_DENTS, MAX_FORCES
from nonoha_game_engine.blood import (
    BURST,
    MAX_PLACES,
    NONE,
    BloodSystem,
    blood_entry,
    mean_square_speed,
)
from nonoha_game_engine.ecs import World
from nonoha_game_engine.pose_bundle import PALE_ROW, SURFACE, PoseBundleNode
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.step import PHASE_LATE, PHASE_PUBLISH, make_step

DT = 1 / 60
HIPS, SPINE, HEAD, HAIR = 0, 1, 2, 3  # the joints of model_doc, parents first; the first three are humanoid bones


def about_y(degrees: float) -> list[float]:
    half = math.radians(degrees) / 2
    return [0.0, math.sin(half), 0.0, math.cos(half)]


@pytest.fixture
def world_of(tmp_path):
    """make(blood=None) -> (world_id, entry): a world whose data folder holds the model of model_doc."""
    put = []
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.vrm").write_bytes(glb(model_doc()))

    def make(blood=None):
        entry_def: dict = {"name": "m", "file": "models/m.vrm"}
        if blood is not None:
            entry_def["blood"] = blood
        (tmp_path / "resources.json").write_text(json.dumps({"format": 1, "kinds": ["none"], "models": [entry_def]}))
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


class Body:
    """A character whose pose and dents a test writes, and Blood run on it one late step at a time."""

    def __init__(self, world_id: int, entry, properties=None):
        self.world_id, self.entry = world_id, entry
        self.blood = BloodSystem("blood")
        if properties:
            self.blood.set_properties(properties)
        self.tick()  # registers the types
        world = entry.world
        e = world.create()
        world.add(e, "Articulated", model=0)
        self.row = int(world.indices(e)[0])
        world.col("JointPose", "count")[self.row] = 6
        world.col("JointPose", "rot")[self.row, :6] = [0.0, 0.0, 0.0, 1.0]
        world.add(e, "Dents")
        self.tick()

    def tick(self, ticks: int = 1, turn=None):
        """``turn(t)``: the head's rotation at time t (else the pose stays)."""
        for _ in range(ticks):
            ctx = self.entry.ctx
            ctx.tick += 1
            ctx.dt = DT
            ctx.now += DT
            if turn is not None and hasattr(self, "row"):
                self.entry.world.col("JointPose", "rot")[self.row, HEAD] = turn(ctx.now)
            self.blood.inputs["step"].dispatch(make_step(self.world_id, self.entry.epoch, ctx.tick, PHASE_LATE,
                                                         ctx.now, DT))
            self.entry.world.clear_commands()

    def press(self, slot: int, joint: int, point, radius: float):
        world = self.entry.world
        world.col("Dents", "joint")[self.row, slot] = joint
        world.col("Dents", "point")[self.row, slot] = point
        world.col("Dents", "radius")[self.row, slot] = radius
        world.col("Dents", "pressed")[self.row, slot] = 1

    def let_go(self, slot: int):
        world = self.entry.world
        world.col("Dents", "pressed")[self.row, slot] = 0
        world.col("Dents", "joint")[self.row, slot] = -1  # the dent came back: Articulation let it go

    def col(self, field: str) -> np.ndarray:
        return self.entry.world.col("JointBlood", field)[self.row]


def test_the_mean_square_speed_is_of_the_angles_turned_over_the_time_and_q_and_minus_q_are_the_same_turn():
    before = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    now = np.array([about_y(6.0), [0.0, 0.0, 0.0, -1.0]])
    speed = 2 * math.sin(math.radians(3.0)) / 0.1  # 2 sin(θ/2) / dt: within 0.05% of 60°/s for 6° in the tick
    assert speed == pytest.approx(math.radians(60.0), rel=5e-4)
    assert mean_square_speed(before, now, 0.1) == pytest.approx(speed**2 / 2)


def test_the_skin_under_a_held_dent_goes_pale_and_comes_back_where_it_was_after_it_is_let_go(world_of):
    body = Body(*world_of())
    slot = 1
    body.press(slot, HEAD, [0.01, 0.02, 0.03], 0.02)
    body.tick(9)  # 0.15 s: drain_s
    assert body.col("joint")[slot] == HEAD
    assert body.col("point")[slot].tolist() == pytest.approx([0.01, 0.02, 0.03])
    assert body.col("radius")[slot] == pytest.approx(0.02)
    assert body.col("drained")[slot] == pytest.approx(1 - math.exp(-1), abs=0.01)
    body.tick(51)  # held 1 s
    assert body.col("drained")[slot] > 0.99
    owed = float(body.col("owed")[slot])
    assert owed == pytest.approx(0.85 / 4.0 + 0.1, abs=0.1)  # about drained / owe_s a second
    body.let_go(slot)
    body.tick(42)  # 0.7 s: refill_s
    assert body.col("joint")[slot] == HEAD  # the spot stays where the dent was
    assert body.col("point")[slot].tolist() == pytest.approx([0.01, 0.02, 0.03])
    assert 0.25 < body.col("drained")[slot] < 0.45  # 1/e of the way back, toward a little below 0
    body.tick(60 * 15)
    assert body.col("joint")[slot] == -1  # back to its colour and let go
    assert body.col("drained")[slot] == 0.0 and body.col("owed")[slot] == 0.0
    assert (body.col("joint") == -1).all()


def test_a_long_hold_comes_back_redder_than_at_rest_for_a_while_and_a_short_one_hardly(world_of):
    lowest = {}
    for seconds in (0.3, 4.0):
        body = Body(*world_of())
        body.press(0, SPINE, [0.0, 0.05, 0.05], 0.03)
        body.tick(round(seconds * 60))
        body.let_go(0)
        drained = []
        for _ in range(60 * 6):
            body.tick()
            drained.append(float(body.col("drained")[0]))
        lowest[seconds] = min(drained)
        assert drained.index(lowest[seconds]) > 30  # it goes red after it comes back, not at once
    assert lowest[4.0] < -0.1  # a long hold: redder than at rest (rush × what it owed)
    assert lowest[0.3] > -0.05
    assert lowest[4.0] < lowest[0.3]


def test_a_strike_flushes_its_spot_red_where_it_was_struck_and_the_red_fades(world_of):
    lowest, at = {}, {}
    for newton_seconds in (0.0, 1.5):  # a tap of one tick, and a strike of 1.5 N s in it
        body = Body(*world_of())
        body.press(0, HEAD, [0.0, 0.05, 0.08], 0.03)
        body.entry.world.col("Dents", "struck")[body.row, 0] = newton_seconds
        body.tick()
        body.entry.world.col("Dents", "struck")[body.row, 0] = 0.0  # Articulation writes it for one tick
        assert body.col("owed")[0] == pytest.approx(min(0.4 * newton_seconds, 1.0), abs=0.01)
        body.let_go(0)
        drained = []
        for _ in range(60 * 8):
            body.tick()
            drained.append(float(body.col("drained")[0]))
        lowest[newton_seconds], at[newton_seconds] = min(drained), drained.index(min(drained))
        assert body.col("point")[0].tolist() == pytest.approx([0.0, 0.05, 0.08])  # where it was struck
        assert drained[-1] >= lowest[newton_seconds] / 2.0  # the red fades
    assert lowest[0.0] > -0.01  # a tap hardly flushes
    assert -0.4 * 0.6 < lowest[1.5] < -0.1  # a strike flushes red: toward rush x owed (0.6), less as it fades
    assert at[1.5] < 120  # reddest within 2 s (the blood comes back in refill_s), not after a long hold


def test_a_grab_s_dent_drains_too_and_a_dent_pressed_at_another_place_takes_its_spot_there(world_of):
    body = Body(*world_of())
    grab = MAX_FORCES
    body.press(grab, HEAD, [0.0, 0.1, 0.0], 0.02)
    body.tick(30)
    assert body.col("drained")[grab] > 0.9
    body.press(grab, SPINE, [0.0, 0.0, 0.05], 0.01)
    body.tick()
    assert body.col("joint")[grab] == SPINE
    assert body.col("point")[grab].tolist() == pytest.approx([0.0, 0.0, 0.05])


def test_a_dent_coming_back_with_nothing_holding_it_drains_nothing(world_of):
    body = Body(*world_of())
    world = body.entry.world
    world.col("Dents", "joint")[body.row, 2] = HEAD  # a dent still coming back, not pressed
    world.col("Dents", "depth")[body.row, 2] = 0.002
    body.tick(30)
    assert (body.col("joint") == -1).all() and not body.col("drained").any()


def test_moving_warms_the_body_and_the_joints_the_entry_names_flush_then_cool(world_of):
    world_id, entry = world_of(blood={"flush": {"head": 1.0, "Hair": 0.5}})
    body = Body(world_id, entry, {"effort_full": 40.0, "warm_s": 2.0, "cool_s": 3.0})
    assert not body.col("flush").any()  # still: no flush
    body.tick(60 * 2, turn=lambda t: about_y(60.0 * math.sin(2 * math.pi * t)))  # the head turns ±60° once a second
    effort = float(body.entry.world.col("JointBlood", "effort")[body.row])
    # power: the mean over hips, spine and head of the squared speeds (only the head moves): (2π·π/3)² / 2 / 3;
    # warmed by power / effort_full / warm_s a second for 2 s while it cools in cool_s
    power = (2 * math.pi * math.pi / 3) ** 2 / 2 / 3
    assert effort == pytest.approx(power / 40.0 / 2.0 * 3.0 * (1 - math.exp(-2.0 / 3.0)), rel=0.15)  # the last swing counts most
    assert effort < 0.5  # not held at 1
    flush = body.col("flush")
    assert flush[HEAD] == pytest.approx(effort)  # the humanoid bone name "head"
    assert flush[HAIR] == pytest.approx(effort * 0.5)  # a part of the joint's name
    assert flush[SPINE] == 0.0 and flush[HIPS] == 0.0
    body.tick(60 * 3)  # still for cool_s
    assert body.entry.world.col("JointBlood", "effort")[body.row] == pytest.approx(effort * math.exp(-1), rel=0.02)


def test_a_jump_of_the_pose_warms_the_body_no_more_than_a_burst_of_full_efforts(world_of):
    world_id, entry = world_of(blood={"flush": {"head": 1.0}})
    body = Body(world_id, entry, {"effort_full": 0.5, "warm_s": 10.0, "hz": 60.0})
    body.tick(turn=lambda t: about_y(170.0))  # the head turns 170° in a tick: a power of about 170 000 rad²/s²
    effort = float(entry.world.col("JointBlood", "effort")[body.row])
    assert effort == pytest.approx(BURST * DT / 10.0, rel=0.01)  # held to BURST full efforts for the tick


def test_an_entry_with_no_blood_flushes_nowhere_and_its_spots_still_come(world_of):
    body = Body(*world_of())
    body.tick(60, turn=lambda t: about_y(60.0 * math.sin(2 * math.pi * t)))
    assert body.entry.world.col("JointBlood", "effort")[body.row] > 0.0
    assert not body.col("flush").any()
    body.press(0, HEAD, [0.0, 0.0, 0.0], 0.02)
    body.tick(10)
    assert body.col("drained")[0] > 0.5


@pytest.mark.parametrize("blood, message", [([], "a dict"), ({"redden": {}}, "a dict of 'flush' and 'places'"),
                                            ({"flush": ["head"]}, "dict of names"),
                                            ({"flush": {"head": 1.5}}, "from 0 to 1"),
                                            ({"flush": {"head": True}}, "from 0 to 1"),
                                            ({"places": {"cheek": 2}}, "'blood.places' must be"),
                                            ({"places": {"chin": 1}}, "names only cheek, ear, nose")])
def test_a_model_entry_s_blood_of_another_form_is_refused(blood, message):
    with pytest.raises(ValueError, match=message):
        blood_entry(blood)


def test_properties_out_of_their_range_are_refused():
    with pytest.raises(ValueError, match="seconds above 0"):
        BloodSystem("blood").set_properties({"refill_s": 0.0})
    with pytest.raises(ValueError, match="rush and strike_owe must be 0 or more"):
        BloodSystem("blood").set_properties({"rush": -0.1})
    with pytest.raises(ValueError, match="rush and strike_owe must be 0 or more"):
        BloodSystem("blood").set_properties({"strike_owe": -0.1})
    with pytest.raises(ValueError, match="hz"):
        BloodSystem("blood").set_properties({"hz": 0.0})


def test_the_effort_is_taken_in_steps_of_hz_and_stays_between_them(world_of):
    world_id, entry = world_of(blood={"flush": {"head": 1.0}})
    body = Body(world_id, entry, {"hz": 10.0})
    efforts = []
    for _ in range(60):
        body.tick(turn=lambda t: about_y(60.0 * math.sin(2 * math.pi * t)))
        efforts.append(float(body.entry.world.col("JointBlood", "effort")[body.row]))
    changes = sum(1 for a, b in itertools.pairwise(efforts) if a != b)
    assert 8 <= changes <= 10  # 10 steps a second: every sixth tick
    assert efforts[-1] > 0.0


def test_pose_bundle_sends_the_pale_spots_and_the_flush(world_of):
    body = Body(*world_of(blood={"flush": {"head": 1.0}}))
    body.press(3, HEAD, [0.01, -0.02, 0.003], 0.017)
    body.tick(60, turn=lambda t: about_y(60.0 * math.sin(2 * math.pi * t)))
    node = PoseBundleNode("pose")
    sent = []
    node.outputs["bundle"].subscribe(id(sent), lambda values: sent.append(values))
    ctx = body.entry.ctx
    node.inputs["step"].dispatch(make_step(body.world_id, body.entry.epoch, ctx.tick, PHASE_PUBLISH, ctx.now, DT))
    bundle = np.asarray(sent[0][0]).tobytes()
    at = 16 + 24 + 6 * 8
    _, dents, wet, drops, pale, flushed, folded, swaying = SURFACE.unpack_from(bundle, at)
    assert (dents, wet, drops, pale, flushed, folded, swaying) == (1, 0, 0, 1, 6, 0, 0)
    flush = bundle[at + SURFACE.size:at + SURFACE.size + 6]
    assert flush[HEAD] == round(255 * float(body.col("flush")[HEAD])) and flush[HEAD] > 0
    assert flush[SPINE] == 0
    spot = at + SURFACE.size + 6 + 14  # after the flush and the dent
    slot, drained, joint, x, y, z, radius = PALE_ROW.unpack_from(bundle, spot)
    assert (slot, joint, x, y, z, radius) == (3, HEAD, 10, -20, 3, 17)
    assert drained == 127  # held for a second: all out
    assert MAX_DENTS > 3
    assert NONE < 0.05


def skinned_head(tmp_path) -> None:
    """The test model with its head (node 3, at (0, 1.5, 0)) a sphere of skin: points the head joint carries."""
    (tmp_path / "models" / "m.vrm").write_bytes(glb(*with_skin(model_doc(), {3: head_points()},
                                                               at={3: (0.0, 1.5, 0.0)})))


def test_the_cheeks_ears_and_nose_flush_in_the_slots_after_the_dents_and_cool_with_the_body(world_of, tmp_path):
    skinned_head(tmp_path)
    world_id, entry = world_of(blood={"flush": {"head": 0.25}, "places": {"cheek": 1.0, "ear": 0.8, "nose": 0.6}})
    body = Body(world_id, entry, {"effort_full": 40.0, "warm_s": 2.0, "cool_s": 3.0})
    assert (body.col("joint")[MAX_DENTS:] == -1).all()  # still: no place flushes
    body.tick(60 * 2, turn=lambda t: about_y(60.0 * math.sin(2 * math.pi * t)))
    effort = float(entry.world.col("JointBlood", "effort")[body.row])
    places = slice(MAX_DENTS, MAX_DENTS + MAX_PLACES)
    assert (body.col("joint")[places] == HEAD).all()
    # cheek, ear (+X), cheek, ear (-X), nose: blood above the joint's flush, as a spot past its colour
    assert body.col("drained")[places] == pytest.approx(-effort * np.array([1.0, 0.8, 1.0, 0.8, 0.6]), rel=1e-5)
    assert body.col("flush")[HEAD] == pytest.approx(0.25 * effort)  # the joint's own flush stays as the entry weighs it
    point, radius = body.col("point")[places], body.col("radius")[places]
    assert point[0, 0] > 0.02 and point[2, 0] < -0.02 and point[0, 2] > 0.05  # the cheeks in front, either side
    assert abs(point[4, 0]) < 0.01 and point[4, 2] > 0.09  # the nose: the front-most in the middle (the head's frame)
    assert radius[0] > radius[4] > 0.0 and radius[1] > 0.0  # the ear as wide as it stands out (test_flesh)
    assert (body.col("joint")[:MAX_DENTS] == -1).all()  # the dents' slots: no pale spot
    body.tick(60 * 30)  # still: the body cools and each place is let go once it flushes less than NONE
    assert (body.col("joint")[places] == -1).all() and not body.col("drained")[places].any()


def test_a_place_the_entry_does_not_weigh_and_a_model_with_no_head_vertices_flush_in_no_slot(world_of, tmp_path):
    skinned_head(tmp_path)
    world_id, entry = world_of(blood={"flush": {"head": 1.0}, "places": {"nose": 1.0}})
    body = Body(world_id, entry, {"effort_full": 40.0, "warm_s": 2.0})
    body.tick(60, turn=lambda t: about_y(60.0 * math.sin(2 * math.pi * t)))
    assert body.col("joint")[MAX_DENTS] == HEAD and body.col("drained")[MAX_DENTS] < -NONE  # the nose alone
    assert (body.col("joint")[MAX_DENTS + 1:] == -1).all()
    world_id, entry = world_of(blood={"places": {"cheek": 1.0}})
    (tmp_path / "models" / "m.vrm").write_bytes(glb(model_doc()))  # read again with no vertices
    body = Body(world_id, entry, {"effort_full": 40.0, "warm_s": 2.0})
    body.tick(60, turn=lambda t: about_y(60.0 * math.sin(2 * math.pi * t)))
    assert (body.col("joint") == -1).all()


def test_pose_bundle_sends_the_flush_places_as_pale_spots_in_their_slots(world_of, tmp_path):
    skinned_head(tmp_path)
    world_id, entry = world_of(blood={"places": {"cheek": 1.0, "ear": 1.0, "nose": 1.0}})
    body = Body(world_id, entry, {"effort_full": 40.0, "warm_s": 2.0})
    body.tick(60, turn=lambda t: about_y(60.0 * math.sin(2 * math.pi * t)))
    node = PoseBundleNode("pose")
    sent = []
    node.outputs["bundle"].subscribe(id(sent), lambda values: sent.append(values))
    ctx = body.entry.ctx
    node.inputs["step"].dispatch(make_step(body.world_id, body.entry.epoch, ctx.tick, PHASE_PUBLISH, ctx.now, DT))
    bundle = np.asarray(sent[0][0]).tobytes()
    at = 16 + 24 + 6 * 8
    dents, pale, flushed = (SURFACE.unpack_from(bundle, at)[k] for k in (1, 4, 5))
    assert (dents, pale, flushed) == (0, MAX_PLACES, 0)  # no joint flushes: the places alone
    rows = [PALE_ROW.unpack_from(bundle, at + SURFACE.size + 12 * k) for k in range(MAX_PLACES)]
    assert [r[0] for r in rows] == list(range(MAX_DENTS, MAX_DENTS + MAX_PLACES))
    effort = float(body.entry.world.col("JointBlood", "effort")[body.row])
    assert all(r[1] == round(-127 * effort) and r[2] == HEAD for r in rows)
