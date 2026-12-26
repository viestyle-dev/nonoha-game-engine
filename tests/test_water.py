"""Water: water poured along a line lies on the joints it meets first, runs down to the lower joints, drips off the
lowest, soaks into the joints the model's entry names, wicks between them, and dries (water.py)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from nonoha_core.data_type import PropertyDataType
from test_articulation import glb, model_doc

from nonoha_game_engine import requests, systems, worlds
from nonoha_game_engine.articulation import CONJUGATE, ArticulationSystem, quat_rotate
from nonoha_game_engine.ecs import World
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.step import PHASE_UPDATE, make_step
from nonoha_game_engine.water import (
    NONE,
    POUR_VALUES,
    Surfaces,
    WaterSystem,
    dried,
    neighbours,
    pour_shares,
    run_down,
    soak_in,
    up_in,
    water_entry,
    wick,
)

DT = 1 / 60
HIPS, SPINE, HEAD, HAIR, RIBBON, HAIR_TIP = 0, 1, 2, 3, 4, 5  # the joints of model_doc, parents first


def column(heights, radius: float | list[float] = 0.05, length: float = 0.1) -> Surfaces:
    """Joints one above another, each with a body (radius 0: none)."""
    h = np.asarray(heights, dtype=np.float64)
    r = np.broadcast_to(np.asarray(radius, dtype=np.float64), h.shape)
    return Surfaces(r, np.where(r > 0, 2 * np.pi * r * length + 4 * np.pi * r**2, 0.0), h)


def everyone(n: int) -> np.ndarray:
    return np.ones(n, dtype=bool)


def test_a_stream_wets_the_body_it_meets_first_and_those_within_its_width_the_nearer_the_more():
    ends = (np.array([[0.0, 0, 0], [0.0, 0, -0.03], [0.0, 0, -1.0], [1.0, 0, 0]]),
            np.array([[0.0, 0.1, 0], [0.0, 0.1, -0.03], [0.0, 0.1, -1.0], [1.0, 0.1, 0]]))
    radius = np.full(4, 0.05)
    shares = pour_shares(np.array([0.0, 0.05, 1.0]), np.array([0.0, 0.0, -1.0]), ends, radius, 0.05)
    assert shares.sum() == pytest.approx(1.0)
    assert shares[0] > shares[1] > 0.0  # the second is 3 cm behind the first: within the stream's width, less
    assert shares[2] == 0.0  # a metre behind: the first bodies keep it dry
    assert shares[3] == 0.0  # off the line
    assert not pour_shares(np.array([0.0, 2.0, 1.0]), np.array([0.0, 0.0, -1.0]), ends, radius, 0.05).any()  # misses


def test_water_above_hold_runs_down_a_column_and_drips_off_the_lowest_and_none_is_lost():
    body = column([1.0, 0.5, 0.0])  # 0 is the top, 2 the lowest
    edges = neighbours(np.array([-1, 0, 1]), everyone(3))
    film = np.array([1.0, 1.0, 1.0])
    dripped = 0.0
    for _ in range(600):
        film, off = run_down(film, body, edges, 0.35, 0.05)
        dripped += float(off.sum())
    assert film == pytest.approx([0.35, 0.35, 0.35], abs=1e-3)  # each holds what is below hold
    assert dripped == pytest.approx(3 * 0.65 * body.area[0], rel=1e-3)  # what ran off left from the lowest


def test_water_runs_to_the_lower_joints_next_to_it_by_how_much_lower_they_are():
    body = column([1.0, 0.8, 0.4])  # joint 0 has two children: 1 is 0.2 lower, 2 is 0.6 lower
    film, off = run_down(np.array([1.0, 0.0, 0.0]), body, neighbours(np.array([-1, 0, 0]), everyone(3)), 0.0, 1.0)
    assert film[1] * 3 == pytest.approx(film[2])
    assert film[0] == 0.0 and off[0] == 0.0
    assert film[1:].sum() == pytest.approx(1.0)  # the same areas


def test_film_above_one_runs_on_at_once_and_off_a_joint_with_none_below():
    body = column([0.0])
    film, off = run_down(np.array([1.5]), body, neighbours(np.array([-1]), everyone(1)), 1.0, 0.0)
    assert film[0] == 1.0 and off[0] == pytest.approx(0.5 * body.area[0])


def test_water_drips_off_a_joint_whose_only_lower_neighbour_has_no_body_and_that_one_stays_dry():
    body = column([1.0, 0.5, 0.0], radius=[0.05, 0.05, 0.0])  # the lowest is the end of a strand: no body
    film, off = run_down(np.array([1.0, 0.0, 0.0]), body, neighbours(np.array([-1, 0, 1]), body.area > 0), 0.0, 1.0)
    assert film.tolist() == [0.0, 1.0, 0.0] and not off.any()
    film, off = run_down(film, body, neighbours(np.array([-1, 0, 1]), body.area > 0), 0.0, 1.0)
    assert film.tolist() == [0.0, 0.0, 0.0] and off[1] == pytest.approx(body.area[1])


def test_up_in_a_turned_frame_is_the_world_s_up_turned_back():
    turn = np.array([0.3, -0.2, 0.5, 0.0])
    turn[3] = math.sqrt(1 - (turn[:3] ** 2).sum())
    assert up_in(turn) == pytest.approx(quat_rotate(turn * CONJUGATE, np.array([0.0, 1.0, 0.0])))


def test_film_soaks_only_into_the_joints_that_soak_and_to_one_at_most():
    film, soak = soak_in(np.array([0.8, 0.8, 0.8]), np.array([0.0, 0.0, 0.9]), np.array([False, True, True]), 0.5)
    assert film.tolist() == pytest.approx([0.8, 0.4, 0.7])
    assert soak.tolist() == pytest.approx([0.0, 0.4, 1.0])


def held_water(film, soak, area) -> float:
    """The square metres of water on and in the joints."""
    return float(((np.asarray(film) + np.asarray(soak)) * area).sum())


def test_hair_draws_the_water_of_the_wetter_skin_next_to_it_though_it_lies_above_and_none_is_lost():
    body = column([0.0, 0.08], radius=[0.1, 0.03])  # a head, and a strand's root above its middle
    film, soak = np.array([0.4, 0.0]), np.array([0.0, 0.0])
    soaks = np.array([False, True])
    edges = neighbours(np.array([-1, 0]), everyone(2))
    after_film, after_soak = wick(film, soak, soaks, body.area, edges, 0.5)
    assert after_soak[1] > 0.0  # the hair took in water from the scalp, upward
    assert after_film[0] < 0.4 and after_soak[0] == 0.0  # the skin gave of its film and soaks nothing
    assert after_film[1] == 0.0  # what the hair draws is taken in, not lying on it
    assert held_water(after_film, after_soak, body.area) == pytest.approx(held_water(film, soak, body.area))
    full_film, full_soak = wick(film, soak, soaks, body.area, edges, 1.0)
    assert full_soak[1] == pytest.approx(full_film[0])  # all of the difference: the two the same


def test_soak_spreads_along_a_strand_from_the_wetter_and_not_between_two_skins():
    body = column([0.0, -0.1, -0.2])
    edges = neighbours(np.array([-1, 0, 1]), everyone(3))
    film, soak = wick(np.zeros(3), np.array([1.0, 0.0, 0.0]), everyone(3), body.area, edges, 0.5)
    assert 0.0 < soak[1] < soak[0] < 1.0 and soak[2] == 0.0  # one joint a call
    film, soak = wick(film, soak, everyone(3), body.area, edges, 0.5)
    assert soak[2] > 0.0  # the next call, the next joint
    assert soak.sum() == pytest.approx(1.0) and not film.any()
    skins = np.array([0.6, 0.0, 0.0])
    film, soak = wick(skins, np.zeros(3), np.zeros(3, dtype=bool), body.area, edges, 1.0)
    assert film.tolist() == skins.tolist() and not soak.any()  # what does not soak draws nothing


def test_a_joint_with_many_wet_neighbours_to_give_to_gives_no_more_than_part_of_what_it_has():
    body = column([0.0, -0.1, -0.1, -0.1, -0.1], radius=[0.03, 0.1, 0.1, 0.1, 0.1])  # a thin joint between broad ones
    edges = neighbours(np.array([-1, 0, 0, 0, 0]), everyone(5))
    soak = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    _, after = wick(np.zeros(5), soak, everyone(5), body.area, edges, 0.5)
    assert after[0] == pytest.approx(0.5)  # it would give each more than it has: each takes less, the same
    assert after[1:].tolist() == pytest.approx([after[1]] * 4)
    assert held_water(np.zeros(5), after, body.area) == pytest.approx(held_water(np.zeros(5), soak, body.area))


def test_water_dries_to_one_over_e_in_its_seconds_and_a_trace_is_none():
    assert dried(np.array([1.0]), 20.0, 20.0)[0] == pytest.approx(1 / math.e)
    assert dried(np.array([NONE * 0.9]), 0.0, 20.0)[0] == 0.0


@pytest.mark.parametrize("water, message", [([], "a dict"), ({"soak": "Hair"}, "list of names"),
                                            ({"soak": [""]}, "list of names"), ({"dry": 1}, "a dict"),
                                            ({"weight": 0.5}, "dict of names"), ({"weight": {"Hair": 1.5}}, "0 to 1"),
                                            ({"weight": {"Hair": -0.1}}, "0 to 1"), ({"weight": {"": 0.5}}, "0 to 1"),
                                            ({"weight": {"Hair": "a"}}, "0 to 1"), ({"weight": {"Hair": True}}, "0 to 1")])
def test_a_model_entry_s_water_of_another_form_is_refused(water, message):
    with pytest.raises(ValueError, match=message):
        water_entry(water)


def test_a_model_entry_s_water_gives_the_parts_that_soak_and_the_weight_of_what_soaks():
    assert water_entry({}) == ((), {})
    assert water_entry({"soak": ["Hair", "Spine"], "weight": {"Hair": 0.25}}) == (("Hair", "Spine"), {"Hair": 0.25})
    assert water_entry({"weight": {"Tops": 1}}) == ((), {"Tops": 1.0})


@pytest.fixture
def world_of(tmp_path):
    """make(water=None) -> (world_id, entry): a world whose data folder holds the model of model_doc."""
    put = []
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.vrm").write_bytes(glb(model_doc()))

    def make(water=None, doc=None):
        if doc is not None:
            (tmp_path / "models" / "m.vrm").write_bytes(glb(doc))
        entry_def: dict = {"name": "m", "file": "models/m.vrm"}
        if water is not None:
            entry_def["water"] = water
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


class Chain:
    """Articulation -> Water, one tick at a time, as a world's update runs them."""

    def __init__(self, world_id: int, entry, properties=None):
        self.world_id, self.entry = world_id, entry
        self.body, self.water = ArticulationSystem("body"), WaterSystem("water")
        if properties:
            self.water.set_properties(properties)

    def tick(self, ticks: int = 1, pour: np.ndarray | None = None):
        for _ in range(ticks):
            ctx = self.entry.ctx
            ctx.tick += 1
            ctx.dt = DT
            ctx.now += DT
            if pour is not None:
                self.water.inputs["pour"].dispatch([pour])
            for node in (self.body, self.water):
                node.inputs["step"].dispatch(make_step(self.world_id, self.entry.epoch, ctx.tick, PHASE_UPDATE,
                                                       ctx.now, DT))
            self.entry.world.clear_commands()


def pour_row(origin, direction, seconds, radius=0.0) -> np.ndarray:
    return np.array([[*origin, *direction, seconds, radius]], dtype=np.float32).reshape(1, POUR_VALUES)


def character(entry) -> int:
    world = entry.world
    e = world.create()
    world.add(e, "LocalTransform")
    world.add(e, "Articulated", model=0)
    return int(world.indices(e)[0])


def test_water_poured_on_the_head_runs_down_the_body_soaks_the_hair_named_and_dries(world_of):
    world_id, entry = world_of(water={"soak": ["Hair"]})
    chain = Chain(world_id, entry)
    chain.tick()
    row = character(entry)
    chain.tick(5)  # the capsules are written after the first tick
    world = entry.world
    assert world.has("JointWater")[row]
    assert not world.col("JointWater", "film")[row].any()  # dry until water is poured
    chain.tick(pour=pour_row((0.0, 2.0, -0.04), (0.0, -1.0, 0.0), 0.5))  # on the head and its hair, from above
    chain.tick(29)
    film, soak = world.col("JointWater", "film")[row], world.col("JointWater", "soak")[row]
    assert film[HEAD] > 0.35  # the head was poured on
    assert film[SPINE] > 0.0 and film[HIPS] > 0.0  # it ran down the body
    assert soak[HAIR] > 0.0  # the hair takes it in
    assert soak[HEAD] == 0.0 and soak[SPINE] == 0.0  # the skin does not
    assert world.col("JointWater", "drip")[row].sum() > 0.0  # some drips off the lowest
    poured = film[:6].copy()
    chain.tick(600)  # 10 s with no water
    after = world.col("JointWater", "film")[row, :6]
    assert after[HEAD] < min(poured[HEAD], 0.35) * 0.7  # run down to hold, then drying
    assert after[HIPS] > poured[HIPS]  # what ran down came to the lowest joint
    assert after.sum() < poured.sum()  # dripped off and dried
    assert not world.col("JointWater", "drip")[row].any()  # nothing above hold is left to drip


def hair_back() -> dict:
    """model_doc with its hair drawn back level from the head (a hanging strand feels no turn from its weight)."""
    doc = model_doc()
    doc["nodes"][6]["translation"] = [0, 0, -0.1]
    return doc


def hair_tip_height(world, row: int) -> float:
    """The height of the far end of the hair's body, in the model's frame."""
    a, rot, tip = (world.col("JointCapsules", f)[row, HAIR].astype(np.float64) for f in ("a", "rot", "tip"))
    return float((a + quat_rotate(rot, tip))[1])


def test_hair_that_has_soaked_up_water_hangs_lower_by_the_entry_s_weight_and_rises_as_it_dries(world_of):
    world_id, entry = world_of(water={"soak": ["Hair", "spine"], "weight": {"Hair": 0.5}}, doc=hair_back())
    chain = Chain(world_id, entry)
    chain.tick()
    wet, dry = character(entry), character(entry)
    chain.tick(30)
    world = entry.world
    assert world.has("JointGravity")[wet] and world.has("JointGravity")[dry]
    at_rest = hair_tip_height(world, dry)
    assert hair_tip_height(world, wet) == at_rest  # both dry: the same
    world.col("JointWater", "soak")[wet, HAIR] = 1.0  # soaked through, as a pour and soak_s would leave it
    chain.tick()
    part = world.col("JointGravity", "part")
    assert part[wet, HAIR] == pytest.approx(0.5 * float(world.col("JointWater", "soak")[wet, HAIR]))
    assert not part[dry].any() and not part[wet, :HAIR].any()  # only what has soaked weighs
    world.col("JointWater", "soak")[wet, SPINE] = 1.0  # the spine soaks too, but no weight names it
    chain.tick(60)
    assert world.col("JointWater", "soak")[wet, SPINE] > 0.9 and part[wet, SPINE] == 0.0
    low = hair_tip_height(world, wet)
    assert low < at_rest - 0.01  # the soaked strand hangs lower
    assert hair_tip_height(world, dry) == pytest.approx(at_rest, abs=1e-6)  # the dry one holds its pose
    chain.water.set_properties({"soak_dry_s": 0.5})
    chain.tick(300)  # 5 s: soak_dry_s 0.5 dries it out
    assert not world.col("JointWater", "soak")[wet].any()
    assert not part[wet].any()
    assert hair_tip_height(world, wet) == pytest.approx(at_rest, abs=1e-3)  # it rose back


@pytest.mark.parametrize("water", [{"soak": ["Hair"]}, {"soak": ["Hair"], "weight": {"Tail": 1.0}},
                                   {"soak": ["Hair"], "weight": {"Hair": 0.0}}])
def test_a_model_entry_that_weighs_no_joint_gets_no_joint_gravity_and_soaking_does_not_move_it(world_of, water):
    world_id, entry = world_of(water=water, doc=hair_back())
    chain = Chain(world_id, entry)
    chain.tick()
    wet, dry = character(entry), character(entry)
    chain.tick(30)
    world = entry.world
    assert not world.has("JointGravity")[wet]
    world.col("JointWater", "soak")[wet, HAIR] = 1.0
    chain.tick(60)
    assert hair_tip_height(world, wet) == hair_tip_height(world, dry)


def write_water(tmp_path, water) -> None:
    """The resource table of world_of with the model entry's ``water`` written anew (read it with load_resources)."""
    entry_def = {"name": "m", "file": "models/m.vrm", "water": water}
    (tmp_path / "resources.json").write_text(json.dumps({"format": 1, "kinds": ["none"], "models": [entry_def]}))


def test_the_table_read_again_gives_the_weight_of_what_has_soaked_and_lets_it_go(world_of, tmp_path):
    world_id, entry = world_of(water={"soak": ["Hair"]}, doc=hair_back())
    chain = Chain(world_id, entry)
    chain.tick()
    wet = character(entry)
    chain.tick(30)
    world = entry.world
    at_rest = hair_tip_height(world, wet)
    assert not world.has("JointGravity")[wet]
    write_water(tmp_path, {"soak": ["Hair"], "weight": {"Hair": 0.5}})
    requests.load_resources(entry.ctx)
    world.col("JointWater", "soak")[wet, HAIR] = 1.0
    chain.tick()
    assert world.has("JointGravity")[wet]
    assert world.col("JointGravity", "part")[wet, HAIR] > 0.45
    chain.tick(60)
    assert hair_tip_height(world, wet) < at_rest - 0.01  # it weighs as the table now gives
    write_water(tmp_path, {"soak": ["Hair"]})
    requests.load_resources(entry.ctx)
    chain.tick()
    assert world.col("JointWater", "soak")[wet, HAIR] > 0.5  # still soaked
    assert not world.col("JointGravity", "part")[wet].any()  # but it weighs no more
    chain.tick(60)
    assert hair_tip_height(world, wet) == pytest.approx(at_rest, abs=1e-3)


def test_a_pour_that_misses_the_body_leaves_it_dry(world_of):
    world_id, entry = world_of()
    chain = Chain(world_id, entry)
    chain.tick()
    row = character(entry)
    chain.tick(5)
    chain.tick(30, pour=pour_row((2.0, 1.55, 1.0), (0.0, 0.0, -1.0), 0.5))
    assert not entry.world.col("JointWater", "film")[row].any()
    assert not entry.world.col("JointWater", "soak")[row].any()  # nothing soaks without water.soak


def test_water_properties_are_refused_out_of_their_ranges():
    bad_ones: list[dict[str, PropertyDataType]] = [{"hold": 1.5}, {"radius": 0.0}, {"run_s": 0.0}, {"rate": -1.0},
                                                   {"wick_s": 0.0}, {"drop_hz": 0.0}]
    for bad in bad_ones:
        with pytest.raises(ValueError):
            WaterSystem("water").set_properties(bad)
