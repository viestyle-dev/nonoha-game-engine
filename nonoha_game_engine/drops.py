"""Drops of water on the Articulated entities' joints (``WaterDrops``), moved by ``Water`` (water.py) each tick.

A drop lies on a joint's touch body (``JointCapsules``), at a point of the joint's frame. Where the film runs (above
``hold``) drops are born, taking their water from it, the more the more it runs. A drop larger than ``pin`` (its
radius in metres) slides down the body, the larger the faster up to ``speed`` metres a second down a wall, and takes up
the film it passes over. At the end of a body it goes on to the joint next to it whose body it is on (not back to the
one it came from); where it cannot go lower it stays and grows (it gathers there), and where it hangs under the body
(its surface faces down) once it is as large as ``fall`` it falls. A falling drop is gone at the floor (the world's
height 0) or after ``FALL_S`` seconds; at most ``MAX_FALLING`` fall at once (a new one takes the place of the one that
fell first). Drops dry as the film does, and two that meet on a joint become one.

Water is kept: a drop is a part of the film taken up (a full film is ``FILM_DEPTH`` metres deep), and what it takes up
leaves the film. A drop lies on the body as a half sphere.

The drops on the bodies move in steps of the world's time (``Water``'s ``drop_hz``): ``move`` is a step, over the
seconds since the step before. Between steps, ``carry`` moves each drop on a body along the way it slid in the step
before (``drift``), so its point goes on smoothly, and moves the falling drops by the tick (they fall every tick, so
they reach the floor when they would); ``rewind`` takes the drops on the bodies back to where the step left them before
the next step. What drips off the joints between steps is kept for the next step (``owed``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .articulation import CONJUGATE, MAX_JOINTS, quat_rotate

MAX_DROPS = 32
ENDS = 4  # joints next to one end of a body, at most (a chest's top: the neck and the shoulders)
MAX_FALLING = 12  # drops falling at once, at most: one more takes the place of the one that fell first
NO_DROP = -1  # the joint of an empty place
FALLING = -2  # the joint of a falling drop
FILM_DEPTH = 2e-4  # metres of water a full film (1) is on a surface
FALL_S = 2.0  # seconds a falling drop is kept, at most
GONE = 3e-4  # metres: a drop smaller than this has dried
HANGS = 0.7  # a drop hangs under a body where its surface faces down by this much (cosine)
GRAVITY = 9.81  # metres a second a second
MOVES = 0.001  # metres a second: a drop slower than this on an end's cap (at the lowest point) does not go on
WATER_DROPS = {"persist": True, "fields": {
    "joint": {"dtype": "i16", "shape": [MAX_DROPS], "default": [NO_DROP] * MAX_DROPS},
    "came": {"dtype": "i16", "shape": [MAX_DROPS], "default": [NO_DROP] * MAX_DROPS},
    "at": {"dtype": "f32", "shape": [MAX_DROPS, 3]},
    "vel": {"dtype": "f32", "shape": [MAX_DROPS, 3]},
    "size": {"dtype": "f32", "shape": [MAX_DROPS]},
    "age": {"dtype": "f32", "shape": [MAX_DROPS]},
    "id": {"dtype": "u8", "shape": [MAX_DROPS]},
    "drift": {"dtype": "f32", "shape": [MAX_DROPS, 3]},
    "births": {"dtype": "u32"},
    "since": {"dtype": "f32"},
    "owed": {"dtype": "f32", "shape": [MAX_JOINTS]},
}}


@dataclass(frozen=True)
class DropRules:
    """How drops are born and move (the properties of ``Water``): ``pin`` and ``fall`` are radii (m), ``speed`` m/s,
    ``births`` drops a second for each m² of a film running at its fullest, ``hold`` the film above which water runs,
    ``dry_s`` the seconds a drop dries to 1/e of its water in."""

    pin: float = 0.0015
    fall: float = 0.0025
    speed: float = 0.08
    births: float = 150.0
    hold: float = 0.35
    dry_s: float = 20.0


@dataclass(frozen=True)
class Bodies:
    """An entity's joints on one tick (``JointCapsules``): ``a`` and ``rot`` the frames (model's frame), ``base`` and
    ``tip`` the line, ``across`` and ``thin`` the section and ``radius`` (the joint's frame), ``area`` (m², 0: no body)
    and ``ends`` (the joints next to each joint at each end of its body: ``ends_of``)."""

    a: np.ndarray
    rot: np.ndarray
    base: np.ndarray
    tip: np.ndarray
    across: np.ndarray
    thin: np.ndarray
    radius: np.ndarray
    area: np.ndarray
    ends: np.ndarray


@dataclass
class Drops:
    """The drops of one entity (views of ``WaterDrops``, written in place): ``joint`` (NO_DROP, FALLING or the joint
    it lies on), ``came`` (the joint it came from), ``at`` (on a joint: a point of its frame; falling: of the model's
    frame), ``vel`` (m/s: sliding, in the joint's frame; falling, in the model's), ``size`` (radius, m), ``age`` (s
    since it fell), ``ids`` (its number, the births so far when it was born, modulo 256), ``drift`` (m/s, the joint's
    frame: the way a drop on a body is carried between steps, its slide of the step before; 0 where it went on to
    another body, was born or fell)."""

    joint: np.ndarray
    came: np.ndarray
    at: np.ndarray
    vel: np.ndarray
    size: np.ndarray
    age: np.ndarray
    ids: np.ndarray
    drift: np.ndarray


def volume(size: np.ndarray) -> np.ndarray:
    """The water of half spheres of radius ``size`` (m³)."""
    return (2.0 / 3.0) * np.pi * size**3


def radius_of(water: np.ndarray) -> np.ndarray:
    """The radius of half spheres of ``water`` (m³)."""
    return np.cbrt(np.maximum(water, 0.0) * 1.5 / np.pi)


def across_line(line: np.ndarray) -> np.ndarray:
    """A unit way across each line (k × 3)."""
    pick = np.where(np.abs(line[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    way = np.cross(line, pick)
    return way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)


def on_body(p: np.ndarray, base: np.ndarray, tip: np.ndarray, across: np.ndarray, thin: np.ndarray,
            radius: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points ``p`` (k × 3, each in the frame of the body given for it) put on the body's surface: the points, the
    surface's outward way there (unit), and how far along the line they are (0 at ``base``, 1 at ``tip``; below 0 or
    above 1 on an end's cap). The section is ``thin`` times as thick along ``across`` as it is wide."""
    line = tip - base
    long2 = (line * line).sum(axis=1)
    t = ((p - base) * line).sum(axis=1) / np.maximum(long2, 1e-12)
    middle = base + np.clip(t, 0.0, 1.0)[:, None] * line
    off = p - middle
    size = np.linalg.norm(off, axis=1, keepdims=True)
    way = off / np.maximum(size, 1e-12)
    on_line = ~(size > 1e-9)
    if on_line.any():  # a way across the line only for the points on it (rare)
        way = np.where(on_line, across_line(line), way)
    shaped = way - ((1.0 - thin) * (way * across).sum(axis=1))[:, None] * across
    return middle + radius[:, None] * shaped, way, t


def noise(tick: int, keys: np.ndarray, salt: int) -> np.ndarray:
    """Numbers in [0, 1) for each of ``keys`` (ints) on ``tick``, the same each run (a hash of the three)."""
    x = (np.asarray(keys, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
         ^ np.uint64((tick * 0xBF58476D1CE4E5B9 + salt * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF))
    x ^= x >> np.uint64(31)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(29)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def move(drops: Drops, bodies: Bodies, film: np.ndarray, dripped: np.ndarray, down: np.ndarray, rules: DropRules,
         dt: float, tick: int, births: int, height_of: Callable[[np.ndarray], np.ndarray],
         fall_dt: float | None = None) -> tuple[np.ndarray, int]:
    """A step of the drops over ``dt`` seconds (since the step before), in place; the film (n, 0..1 of each joint)
    after what they took up, and the drops born so far (``births`` before). ``dripped`` is the water (m² of full film)
    that dripped off each joint since the step before, ``down`` the world's down in the model's frame (unit),
    ``height_of`` the world's height of model-frame points (k × 3 -> k), ``fall_dt`` the seconds of this tick, which the
    falling drops fall by (``dt`` when None: they have fallen by the ticks before, ``carry``)."""
    if dt <= 0.0:
        return film, births
    film = film.copy()
    held = np.where(bodies.area > 0.0, bodies.area, 1.0)
    live = drops.joint != NO_DROP
    if live.any():
        water = volume(drops.size) * np.exp(-dt / rules.dry_s)
        drops.size[:] = np.where(live, radius_of(water), 0.0)
        drops.joint[live & (drops.size < GONE)] = NO_DROP
    fall = falls(bodies.rot, down)
    _slide(drops, bodies, film, held, fall, down, rules, dt)
    _fall(drops, down, dt if fall_dt is None else fall_dt, height_of)
    _merge(drops, fall)
    births = _gather(drops, bodies, dripped, fall, rules, births)
    return film, _born(drops, bodies, film, held, rules, dt, tick, births)


def carry(drops: Drops, down: np.ndarray, dt: float, height_of: Callable[[np.ndarray], np.ndarray]) -> None:
    """A tick between steps, in place: the drops on the bodies go on along their ``drift`` for ``dt`` seconds (so
    their points move on smoothly between steps; ``rewind`` takes them back before the next step), the falling ones
    fall."""
    if dt <= 0.0:
        return
    on = np.flatnonzero(drops.joint >= 0)
    if len(on):
        drops.at[on] += drops.drift[on] * np.float32(dt)
    _fall(drops, down, dt, height_of)


def rewind(drops: Drops, carried: float) -> None:
    """The drops on the bodies taken back by ``carried`` seconds of their ``drift`` (to where the step before left them),
    in place."""
    on = np.flatnonzero(drops.joint >= 0)
    if carried > 0.0 and len(on):
        drops.at[on] -= drops.drift[on] * np.float32(carried)


def falls(rot: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The world's down (``down``, the model's frame) in each joint's frame (``rot``, n × 4): n × 3, taken once a
    tick for all the joints (one turn of n is cheaper than the few of the joints with drops)."""
    return quat_rotate(rot * CONJUGATE, np.broadcast_to(down, (len(rot), 3)))


def lowest_points(bodies: Bodies, joints: np.ndarray, fall: np.ndarray) -> np.ndarray:
    """The lowest point of the bodies of ``joints`` (each in its frame): under the end that is lower. ``fall`` is the
    world's down in each joint's frame (``falls``)."""
    fall_way = fall[joints]
    base, tip = bodies.base[joints], bodies.tip[joints]
    end = np.where(((tip - base) * fall_way).sum(axis=1, keepdims=True) > 0.0, tip, base)
    there, _, _ = on_body(end + fall_way * bodies.radius[joints, None], base, tip, bodies.across[joints],
                          bodies.thin[joints], bodies.radius[joints])
    return there


def _gather(drops: Drops, bodies: Bodies, dripped: np.ndarray, fall: np.ndarray, rules: DropRules,
            births: int) -> int:
    """The water that drips off a joint (``dripped``, m² of full film) gathers in a drop at the lowest point of its
    body (the one on the joint nearest to it, if within twice its radius or ``pin``; else a new one), which falls once
    it is large enough; the births so far after them."""
    joints = np.flatnonzero(dripped > 0.0)
    if not len(joints):
        return births
    lowest = lowest_points(bodies, joints, fall)
    water = dripped[joints] * FILM_DEPTH
    size = drops.size.astype(np.float64)
    gap = np.linalg.norm(drops.at[None, :, :].astype(np.float64) - lowest[:, None, :], axis=2)  # joints × places
    gap = np.where(drops.joint[None, :] == joints[:, None], gap, np.inf)
    near = np.argmin(gap, axis=1)
    held = gap[np.arange(len(joints)), near] <= np.maximum(size[near] * 2.0, rules.pin)
    if held.any():
        into = near[held]
        grown = volume(size)
        np.add.at(grown, into, water[held])
        drops.size[into] = radius_of(grown[into])
    new = np.flatnonzero(~held & (water >= volume(np.array([GONE]))[0]))
    free = np.flatnonzero(drops.joint == NO_DROP)[:len(new)]
    new = new[:len(free)]
    if not len(new):
        return births
    k = len(new)
    drops.ids[free] = (births + np.arange(k)) % 256
    drops.joint[free], drops.came[free] = joints[new], NO_DROP
    drops.at[free], drops.vel[free], drops.drift[free] = lowest[new], 0.0, 0.0
    drops.size[free], drops.age[free] = radius_of(water[new]), 0.0
    return births + k


def _model_points(drops: Drops, bodies: Bodies, rows: np.ndarray) -> np.ndarray:
    """The model-frame points of the drops ``rows`` that lie on joints."""
    j = drops.joint[rows].astype(np.int64)
    return bodies.a[j] + quat_rotate(bodies.rot[j], drops.at[rows].astype(np.float64))


def _slide(drops: Drops, bodies: Bodies, film: np.ndarray, held: np.ndarray, fall: np.ndarray, down: np.ndarray,
           rules: DropRules, dt: float) -> None:
    rows = np.flatnonzero(drops.joint >= 0)
    if not len(rows):
        return
    j = drops.joint[rows].astype(np.int64)
    body = (bodies.base[j], bodies.tip[j], bodies.across[j], bodies.thin[j], bodies.radius[j])
    here, way, _ = on_body(drops.at[rows].astype(np.float64), *body)
    fall_way = fall[j]
    pull = fall_way - (fall_way * way).sum(axis=1, keepdims=True) * way  # down along the surface (length: the slope)
    size = drops.size[rows].astype(np.float64)
    speed = rules.speed * np.clip((size - rules.pin) / rules.pin, 0.0, 1.0)
    there, way, t = on_body(here + pull * (speed * dt)[:, None], *body)
    moved = np.linalg.norm(there - here, axis=1)
    taken = np.minimum(2.0 * size * moved * film[j], film[j] * held[j])  # m² of full film swept up
    asked = np.bincount(j, taken, len(film))
    scale = np.minimum(1.0, film * held / np.maximum(asked, 1e-30))
    taken *= scale[j]
    film -= np.bincount(j, taken, len(film)) / held
    drops.size[rows] = radius_of(volume(size) + taken * FILM_DEPTH)
    drops.at[rows] = there
    drops.vel[rows] = (there - here) / dt
    off_end = ((t < 0.0) | (t > 1.0)) & (moved > MOVES * dt)
    crossed = np.zeros(len(rows), dtype=bool)
    if off_end.any():
        crossed[off_end] = _cross(drops, bodies, rows[off_end], (t[off_end] > 1.0).astype(np.int64), down)
    hangs = ~crossed & ((way * fall_way).sum(axis=1) > HANGS) & (drops.size[rows] >= rules.fall)
    for row in rows[hangs].tolist():
        falling = np.flatnonzero(drops.joint == FALLING)
        if len(falling) >= MAX_FALLING:
            drops.joint[falling[int(np.argmax(drops.age[falling]))]] = NO_DROP
        drops.at[row] = _model_points(drops, bodies, np.array([row]))[0]
        drops.vel[row] = 0.0
        drops.joint[row], drops.came[row], drops.age[row] = FALLING, NO_DROP, 0.0
    still = crossed | (drops.joint[rows] < 0)  # went on to another body (vel is of the one before's frame), or fell
    drops.drift[rows] = np.where(still[:, None], np.float32(0.0), drops.vel[rows])


def _cross(drops: Drops, bodies: Bodies, rows: np.ndarray, end: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The drops ``rows``, each on the cap of its joint's body at ``end`` (0: base, 1: tip), go on to the body of a
    joint at that end (``Bodies.ends``; not the one each came from) they are within a quarter of the radius of, the
    nearest, if they are no higher there; whether each went."""
    j = drops.joint[rows].astype(np.int64)
    near = bodies.ends[j, end]  # m × ENDS
    near = np.where(near == drops.came[rows, None], -1, near)
    has = near >= 0
    went = np.zeros(len(rows), dtype=bool)
    if not has.any():
        return went
    point = _model_points(drops, bodies, rows)
    k = np.where(has, near, 0)
    base = bodies.base[k]
    turned = quat_rotate(bodies.rot[k][:, :, None, :], np.stack([base, bodies.tip[k] - base], axis=2))  # one turn
    a, line = bodies.a[k] + turned[:, :, 0], turned[:, :, 1]
    along = np.clip(((point[:, None, :] - a) * line).sum(axis=2) / np.maximum((line * line).sum(axis=2), 1e-12),
                    0.0, 1.0)
    gap = np.linalg.norm(point[:, None, :] - (a + along[..., None] * line), axis=2) - bodies.radius[k]
    gap = np.where(has, gap, np.inf)
    best = np.argmin(gap, axis=1)
    to = k[np.arange(len(rows)), best]
    close = gap[np.arange(len(rows)), best] <= 0.25 * bodies.radius[to]
    if not close.any():
        return went
    pick = np.flatnonzero(close)
    to, at = to[pick], point[pick]
    local = quat_rotate(bodies.rot[to] * CONJUGATE, at - bodies.a[to])
    there, _, _ = on_body(local, bodies.base[to], bodies.tip[to], bodies.across[to], bodies.thin[to],
                          bodies.radius[to])
    lift = ((bodies.a[to] + quat_rotate(bodies.rot[to], there) - at) * -down).sum(axis=1)
    low = lift <= 0.01
    pick, to, there = pick[low], to[low], there[low]
    moving = rows[pick]
    drops.came[moving] = drops.joint[moving]
    drops.joint[moving] = to
    drops.at[moving] = there
    went[pick] = True
    return went


def ends_of(bodies_a: np.ndarray, rot: np.ndarray, base: np.ndarray, tip: np.ndarray, radius: np.ndarray,
            edges: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Which joints next to each joint (``edges``, both ways) are at each end of its body (n × 2 × ``ENDS``: 0 the
    base's, 1 the tip's; -1 none): each neighbour is at the end of the joint's line nearest to its body, if it is within
    the joint's radius of it there. Taken once for a model, from a tick's frames (``a``, ``rot``)."""
    n = len(radius)
    out = np.full((n, 2, ENDS), -1, dtype=np.int64)
    if not len(edges[0]):
        return out
    start, end = edges
    ends = [bodies_a + quat_rotate(rot, base), bodies_a + quat_rotate(rot, tip)]
    line = ends[1][end] - ends[0][end]
    for e in (0, 1):
        p = ends[e][start]
        t = np.clip(((p - ends[0][end]) * line).sum(axis=1) / np.maximum((line * line).sum(axis=1), 1e-12), 0.0, 1.0)
        gap = np.linalg.norm(p - (ends[0][end] + t[:, None] * line), axis=1) - radius[end]
        other = ends[1 - e][start]
        t2 = np.clip(((other - ends[0][end]) * line).sum(axis=1) / np.maximum((line * line).sum(axis=1), 1e-12),
                     0.0, 1.0)
        gap2 = np.linalg.norm(other - (ends[0][end] + t2[:, None] * line), axis=1) - radius[end]
        here = (gap <= gap2) & (gap <= radius[start])
        for s, k in zip(start[here].tolist(), end[here].tolist()):
            free = np.flatnonzero(out[s, e] < 0)
            if len(free):
                out[s, e, free[0]] = k
    return out


def _fall(drops: Drops, down: np.ndarray, dt: float, height_of) -> None:
    rows = np.flatnonzero(drops.joint == FALLING)
    if not len(rows):
        return
    gain = down * (GRAVITY * dt)  # the fall under a gravity that does not change, taken whole for the tick: a drop
    vel = drops.vel[rows].astype(np.float64)  # from rest is ½ g t² down after t, whatever the ticks were
    at = drops.at[rows].astype(np.float64) + (vel + 0.5 * gain) * dt
    drops.vel[rows], drops.at[rows] = vel + gain, at
    drops.age[rows] += dt
    gone = (height_of(at) < 0.0) | (drops.age[rows] > FALL_S)
    drops.joint[rows[gone]] = NO_DROP


def _merge(drops: Drops, fall: np.ndarray) -> None:
    """Two drops on the same joint whose half spheres meet become one, where the lower one was (its water both)."""
    rows = np.flatnonzero(drops.joint >= 0)
    if len(rows) < 2:
        return
    points = drops.at[rows].astype(np.float64)
    size = drops.size[rows].astype(np.float64)
    gap = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2) - (size[:, None] + size[None, :])
    same = drops.joint[rows][:, None] == drops.joint[rows][None, :]
    first, second = np.nonzero(np.triu((gap < 0.0) & same, 1))
    if not len(first):
        return
    j = drops.joint[rows].astype(np.int64)
    depth = (points * fall[j]).sum(axis=1)
    for i, k in zip(first.tolist(), second.tolist()):
        a, b = int(rows[i]), int(rows[k])
        if drops.joint[a] < 0 or drops.joint[b] < 0:
            continue  # taken into another already
        keep, gone = (a, b) if depth[i] >= depth[k] else (b, a)
        drops.size[keep] = radius_of(volume(drops.size[[keep, gone]].astype(np.float64)).sum(keepdims=True))[0]
        drops.joint[gone] = NO_DROP


def _born(drops: Drops, bodies: Bodies, film: np.ndarray, held: np.ndarray, rules: DropRules, dt: float,
          tick: int, births: int) -> int:
    """Drops born on the joints whose film runs, as many a second as ``births`` for each m² running at its fullest,
    each one 1 to 1.8 times ``pin`` and taking its water from the film; the births so far after them."""
    free = np.flatnonzero(drops.joint == NO_DROP)
    if not len(free):
        return births
    running = np.clip((film - rules.hold) / max(1.0 - rules.hold, 1e-9), 0.0, 1.0) * (bodies.area > 0.0)
    if not running.any():
        return births
    joints = np.flatnonzero(running)
    chance = rules.births * bodies.area[joints] * running[joints] * dt
    born = joints[noise(tick, joints, 1) < chance][:len(free)]
    size = rules.pin * (1.0 + 0.8 * noise(tick, born, 2))
    water = volume(size) / FILM_DEPTH  # m² of full film
    ok = water <= film[born] * held[born]
    born, size, water = born[ok], size[ok], water[ok]
    k = len(born)
    if not k:
        return births
    np.subtract.at(film, born, water / held[born])
    line = bodies.tip[born] - bodies.base[born]
    first = across_line(line)
    second = np.cross(line, first)
    second /= np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-12)
    turn = 2.0 * np.pi * noise(tick, born, 3)
    along = noise(tick, born, 4)[:, None]
    p = bodies.base[born] + along * line + np.cos(turn)[:, None] * first + np.sin(turn)[:, None] * second
    there, _, _ = on_body(p, bodies.base[born], bodies.tip[born], bodies.across[born], bodies.thin[born],
                          bodies.radius[born])
    places = free[:k]
    drops.ids[places] = (births + np.arange(k)) % 256
    drops.joint[places] = born
    drops.came[places] = NO_DROP
    drops.at[places] = there
    drops.vel[places] = 0.0
    drops.drift[places] = 0.0
    drops.size[places] = size
    drops.age[places] = 0.0
    return births + k
