"""Drops of water on the joints' bodies (drops.py): born where the film runs, they slide down, go on to the body next
to them, gather the water that drips off a body at its lowest point, fall when they hang and are large enough, and are
gone at the floor; water is kept between the film and the drops."""

from __future__ import annotations

import numpy as np
import pytest
from test_water import Chain, character, pour_row, world_of  # noqa: F401  # world_of is a fixture

from nonoha_game_engine.drops import (
    FALLING,
    FILM_DEPTH,
    MAX_DROPS,
    NO_DROP,
    Bodies,
    DropRules,
    Drops,
    carry,
    ends_of,
    falls,
    lowest_points,
    move,
    on_body,
    rewind,
    volume,
)

DT = 1 / 60
DOWN = np.array([0.0, -1.0, 0.0])
RULES = DropRules()


def column(n: int = 2, radius: float = 0.05, length: float = 0.3) -> Bodies:
    """Joints one under another, each body hanging from its joint down to the next one."""
    a = np.array([[0.0, 1.5 - k * length, 0.0] for k in range(n)])
    rot = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    base = np.zeros((n, 3))
    tip = np.tile([0.0, -length, 0.0], (n, 1))
    r = np.full(n, radius)
    area = 2 * np.pi * r * length + 4 * np.pi * r**2
    parents = np.arange(n) - 1
    child = np.arange(1, n)
    edges = (np.concatenate([child, parents[child]]), np.concatenate([parents[child], child]))
    return Bodies(a, rot, base, tip, np.zeros((n, 3)), np.ones(n), r, area, ends_of(a, rot, base, tip, r, edges))


def empty() -> Drops:
    return Drops(np.full(MAX_DROPS, NO_DROP, dtype=np.int16), np.full(MAX_DROPS, NO_DROP, dtype=np.int16),
                 np.zeros((MAX_DROPS, 3), dtype=np.float32), np.zeros((MAX_DROPS, 3), dtype=np.float32),
                 np.zeros(MAX_DROPS, dtype=np.float32), np.zeros(MAX_DROPS, dtype=np.float32),
                 np.zeros(MAX_DROPS, dtype=np.uint8), np.zeros((MAX_DROPS, 3), dtype=np.float32))


def put(drops: Drops, place: int, joint: int, at, size: float) -> None:
    drops.joint[place], drops.at[place], drops.size[place] = joint, at, size


def floor(points: np.ndarray) -> np.ndarray:
    return points[:, 1]


def run(drops: Drops, bodies: Bodies, film, ticks: int, dripped=None, births: int = 0, start: int = 1,
        rules: DropRules = RULES):
    film = np.asarray(film, dtype=np.float64)
    drip = np.zeros(len(film)) if dripped is None else np.asarray(dripped, dtype=np.float64)
    for tick in range(start, start + ticks):
        film, births = move(drops, bodies, film, drip, DOWN, rules, DT, tick, births, floor)
    return film, births


def held_water(drops: Drops, bodies: Bodies, film) -> float:
    on = drops.joint != NO_DROP
    return float((np.asarray(film) * bodies.area).sum() * FILM_DEPTH + volume(drops.size[on].astype(np.float64)).sum())


def test_a_point_is_put_on_the_body_s_surface_with_the_way_out_and_how_far_along():
    bodies = column(1)
    p = np.array([[0.2, -0.1, 0.0], [0.0, 0.1, 0.0]])
    there, way, t = on_body(p, bodies.base[[0, 0]], bodies.tip[[0, 0]], bodies.across[[0, 0]], bodies.thin[[0, 0]],
                            bodies.radius[[0, 0]])
    assert there[0] == pytest.approx([0.05, -0.1, 0.0])  # on the side, as far along
    assert way[0] == pytest.approx([1.0, 0.0, 0.0])
    assert t[0] == pytest.approx(1 / 3)
    assert there[1] == pytest.approx([0.0, 0.05, 0.0])  # above the base: on its cap
    assert t[1] < 0.0


def test_a_large_drop_slides_down_the_body_and_a_small_one_stays():
    bodies = column(1)
    drops = empty()
    put(drops, 0, 0, [0.05, -0.05, 0.0], 2 * RULES.pin)  # twice the pin: it slides at the speed down a wall
    put(drops, 1, 0, [-0.05, -0.05, 0.0], 0.8 * RULES.pin)
    run(drops, bodies, np.zeros(1), 30)
    assert drops.at[0, 1] == pytest.approx(-0.05 - RULES.speed * 0.5, abs=2e-3)  # 0.5 s down
    assert drops.at[0, 0] == pytest.approx(0.05)  # still on the side
    assert drops.at[1] == pytest.approx([-0.05, -0.05, 0.0])


def test_the_joints_next_to_a_body_are_at_its_ends():
    bodies = column(3)
    assert bodies.ends[0, 0].tolist() == [-1] * 4  # the top: none
    assert bodies.ends[0, 1, 0] == 1 and bodies.ends[1, 0, 0] == 0  # 0's tip is 1's base
    assert bodies.ends[1, 1, 0] == 2 and bodies.ends[2, 1].tolist() == [-1] * 4


def test_a_drop_goes_on_to_the_body_below_and_not_back():
    bodies = column(2)
    drops = empty()
    put(drops, 0, 0, [0.05, -0.28, 0.0], 2 * RULES.pin)
    run(drops, bodies, np.zeros(2), 60)
    assert drops.joint[0] == 1  # on the lower joint now
    assert drops.came[0] == 0
    assert drops.at[0, 1] < -0.02  # and on down it


def test_water_is_kept_as_a_sliding_drop_takes_up_the_film_it_passes():
    bodies = column(2)
    drops = empty()
    put(drops, 0, 0, [0.05, -0.02, 0.0], 2 * RULES.pin)
    film = np.array([0.3, 0.3])  # below hold: no drop is born
    before = held_water(drops, bodies, film)
    film, _ = run(drops, bodies, film, 60, rules=DropRules(dry_s=1e12))  # no drying
    assert drops.size[0] > 2 * RULES.pin  # it grew
    assert film[0] < 0.3
    assert held_water(drops, bodies, film) == pytest.approx(before, rel=1e-6)


def test_water_dripping_off_gathers_at_the_lowest_point_falls_and_is_gone_at_the_floor():
    bodies = column(1)
    drops = empty()
    lowest = lowest_points(bodies, np.array([0]), falls(bodies.rot, DOWN))[0]
    assert lowest == pytest.approx([0.0, -0.35, 0.0])  # under the lower end's cap
    drip = np.array([1e-5])  # m² of full film a tick
    run(drops, bodies, np.zeros(1), 1, dripped=drip)
    assert drops.joint[0] == 0 and drops.at[0] == pytest.approx(lowest, abs=1e-6)
    size = []
    for tick in range(2, 200):
        run(drops, bodies, np.zeros(1), 1, dripped=drip, start=tick)
        size.append(float(drops.size[0]))
        if drops.joint[0] == FALLING:
            break
    assert drops.joint[0] == FALLING
    assert max(size) >= RULES.fall  # it fell once it was as large as fall
    assert len(size) > 10  # it gathered for a while first
    run(drops, bodies, np.zeros(1), 50, start=300)  # 0.8 s: down 1.2 m from 1.15 m
    assert drops.joint[0] == NO_DROP  # gone at the floor


def test_drops_are_born_where_the_film_runs_the_same_each_run_and_none_where_it_does_not():
    bodies = column(2)
    drops = empty()
    _, births = run(drops, bodies, [0.9, 0.2], 60)
    born = drops.joint != NO_DROP
    assert births > 0
    assert set(drops.joint[born].tolist()) <= {0, 1}
    assert (drops.came[born] == NO_DROP).sum() + (drops.came[born] == 0).sum() == born.sum()
    again = empty()
    run(again, bodies, [0.9, 0.2], 60)
    assert np.array_equal(again.joint, drops.joint) and np.array_equal(again.at, drops.at)
    still = empty()
    _, none = run(still, bodies, [0.3, 0.3], 60)
    assert none == 0 and not (still.joint != NO_DROP).any()


def test_two_drops_that_meet_become_one_where_the_lower_one_was():
    bodies = column(1)
    drops = empty()
    put(drops, 0, 0, [0.05, -0.1, 0.0], 0.8 * RULES.pin)
    put(drops, 1, 0, [0.05, -0.101, 0.0], 0.8 * RULES.pin)
    water = volume(drops.size[:2].astype(np.float64)).sum()
    run(drops, bodies, np.zeros(1), 1)
    assert (drops.joint != NO_DROP).sum() == 1
    left = int(np.flatnonzero(drops.joint != NO_DROP)[0])
    assert left == 1  # the lower one
    assert volume(drops.size[[left]].astype(np.float64))[0] == pytest.approx(water * np.exp(-DT / RULES.dry_s),
                                                                         rel=1e-4)


def test_water_poured_on_the_head_makes_drops_that_run_down_and_fall(world_of):  # noqa: F811
    world_id, entry = world_of(water={"soak": ["Hair"]})
    chain = Chain(world_id, entry)
    chain.tick()
    row = character(entry)
    chain.tick(5)
    world = entry.world
    assert world.has("WaterDrops")[row]
    assert not (world.col("WaterDrops", "joint")[row] != NO_DROP).any()  # dry: none
    chain.tick(pour=pour_row((0.0, 2.0, -0.04), (0.0, -1.0, 0.0), 1.0))
    seen_on, seen_falling = set(), 0
    for _ in range(240):
        chain.tick()
        joint = world.col("WaterDrops", "joint")[row]
        seen_on |= set(joint[joint >= 0].tolist())
        seen_falling += int((joint == FALLING).sum())
    assert len(seen_on) >= 2  # drops on more than one joint
    assert seen_falling > 0  # and some fell
    assert int(world.col("WaterDrops", "births")[row]) > 0


def copied(drops: Drops) -> Drops:
    return Drops(*(np.copy(getattr(drops, f)) for f in ("joint", "came", "at", "vel", "size", "age", "ids", "drift")))


def test_between_steps_a_drop_goes_on_along_its_slide_and_the_next_step_starts_where_the_last_left_it():
    bodies = column(1)
    stepped = empty()
    put(stepped, 0, 0, [0.05, -0.05, 0.0], 2.0 * RULES.pin)  # large: slides down at speed
    carried = copied(stepped)
    film = np.zeros(1)
    for k in (1, 2):  # two steps of 3 ticks each
        move(stepped, bodies, film, np.zeros(1), DOWN, RULES, 3 * DT, 3 * k, 0, floor)
    move(carried, bodies, film, np.zeros(1), DOWN, RULES, 3 * DT, 3, 0, floor)
    left = carried.at[0].copy()
    assert carried.drift[0][1] < 0.0  # it slid down: carried on down
    seen = []
    for _ in range(2):  # the ticks between the steps
        carry(carried, DOWN, DT, floor)
        seen.append(carried.at[0].copy())
    assert left[1] > seen[0][1] > seen[1][1]  # on down, tick by tick
    assert seen[0][1] - seen[1][1] == pytest.approx(left[1] - seen[0][1], rel=1e-4)  # smoothly: as far each tick
    rewind(carried, 2 * DT)
    assert carried.at[0] == pytest.approx(left, abs=1e-7)  # back where the step left it
    move(carried, bodies, film, np.zeros(1), DOWN, RULES, 3 * DT, 6, 0, floor, DT)
    assert carried.at[0] == pytest.approx(stepped.at[0], abs=1e-7)  # and the step moves it as stepping it on would
    assert carried.size[0] == stepped.size[0]


def test_a_drop_that_goes_on_to_another_body_is_not_carried_along_the_way_of_the_one_before():
    bodies = column(2)
    drops = empty()
    put(drops, 0, 0, [0.05, -0.299, 0.0], 2.0 * RULES.pin)  # at the lower end of the upper body
    for tick in range(1, 30):
        move(drops, bodies, np.zeros(2), np.zeros(2), DOWN, RULES, 3 * DT, tick, 0, floor)
        if drops.joint[0] == 1:
            break
    assert drops.joint[0] == 1
    assert not drops.drift[0].any()  # its vel is of the body before's frame: it stays till the next step
    at = drops.at[0].copy()
    carry(drops, DOWN, DT, floor)
    assert np.array_equal(drops.at[0], at)


def test_a_falling_drop_falls_by_the_tick_between_steps_as_it_does_at_a_step_each_tick():
    bodies = column(1)
    ticked, carried = empty(), empty()
    for drops in (ticked, carried):
        drops.joint[0], drops.at[0], drops.size[0] = FALLING, [0.0, 1.0, 0.0], 2.0 * RULES.pin
    run(ticked, bodies, np.zeros(1), 20)
    for _ in range(20):
        carry(carried, DOWN, DT, floor)
    assert carried.at[0] == pytest.approx(ticked.at[0], abs=1e-6)
    assert carried.vel[0] == pytest.approx(ticked.vel[0], abs=1e-6)
    assert carried.age[0] == pytest.approx(ticked.age[0], abs=1e-6)


def test_a_drop_falls_from_rest_half_g_t_squared_whatever_the_ticks():
    for ticks, dt in ((20, DT), (40, DT / 2), (7, 1 / 21)):
        drops = empty()
        drops.joint[0], drops.at[0], drops.size[0] = FALLING, [0.0, 1.0, 0.0], 2.0 * RULES.pin
        for _ in range(ticks):
            carry(drops, DOWN, dt, floor)
        t = ticks * dt
        assert drops.at[0] == pytest.approx([0.0, 1.0 - 0.5 * 9.81 * t * t, 0.0], abs=1e-6)
        assert drops.vel[0] == pytest.approx([0.0, -9.81 * t, 0.0], abs=1e-5)


def test_water_steps_its_drops_at_drop_hz_keeping_what_drips_off_between_steps(world_of):  # noqa: F811
    world_id, entry = world_of(water={"soak": ["Hair"]})
    chain = Chain(world_id, entry, {"drop_hz": 20.0})  # ticks of 1/60 s: a step each 3 ticks
    chain.tick()
    row = character(entry)
    chain.tick(5)
    world = entry.world
    chain.tick(pour=pour_row((0.0, 2.0, -0.04), (0.0, -1.0, 0.0), 1.0))
    since, owed, sizes, falling_moved = [], [], [], 0
    for _ in range(240):
        on = world.col("WaterDrops", "joint")[row] >= 0
        size = world.col("WaterDrops", "size")[row].copy()
        fell = world.col("WaterDrops", "joint")[row] == FALLING
        at = world.col("WaterDrops", "at")[row].copy()
        chain.tick()
        since.append(float(world.col("WaterDrops", "since")[row]))
        owed.append(float(world.col("WaterDrops", "owed")[row].sum()))
        still = on & (world.col("WaterDrops", "joint")[row] >= 0)
        sizes.append(bool((world.col("WaterDrops", "size")[row][still] != size[still]).any()))
        falling = fell & (world.col("WaterDrops", "joint")[row] == FALLING)
        falling_moved += int((world.col("WaterDrops", "at")[row][falling] != at[falling]).any(axis=1).sum())
    stepped = [s == 0.0 for s in since]
    assert sum(stepped) == pytest.approx(240 / 3, abs=1)  # a step each 3 ticks
    assert all(0.0 < s < 3 * DT for s in since if s != 0.0)  # between steps: the time carried, under a step's
    assert all(o == 0.0 for o, s in zip(owed, stepped) if s)  # what dripped went to the drops at the step
    assert any(o > 0.0 for o, s in zip(owed, stepped) if not s)  # and was kept between steps
    assert not any(c for c, s in zip(sizes, stepped) if not s)  # the drops on the bodies change only at the steps
    assert any(sizes)
    assert falling_moved > 0  # the falling ones fall every tick
