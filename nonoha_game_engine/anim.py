"""Animation clips as data (format 1): reading one, checking it against a world, and taking its values at a time.

A clip is the file ``anims/<name>.anim.json`` of the data folder, read through the named-file table ``ctx.anims``
(``requests.NamedFiles``, the same table as the prefabs')::

    {"format": 1, "duration": 2.0,
     "tracks": [{"path": "arm", "type": "LocalTransform", "field": "rot", "interp": "nlerp",
                 "times": [0, 1, 2], "values": [[0, 0, 0, 1], [0, 0.7071, 0, 0.7071], [0, 0, 0, 1]]}]}

- A track can name a joint of a model instead of a field: ``{"joint": "leftUpperArm", "interp": "nlerp", "times": [...],
  "values": [...]}``. ``joint`` is a VRM humanoid bone's name or a joint's node name; a row is a rotation in the model's
  frame (the joint's rest rotation turned by it, the VRM animation form), so one clip plays on any model that has the
  joints. Only ``nlerp``; no ``path``, ``type`` or ``field``. ``AnimationSystem`` passes joint tracks over;
  ``articulation.ArticulationSystem`` turns them into the entity's ``JointTargets``.
- ``duration``: seconds, above 0. ``tracks``: one or more. ``path``: the names of the children from the animated
  entity down, joined by ``/`` (``""``: the entity itself; the rule of ``overrides`` in a scene). ``type``/``field``: the
  field written. ``interp``: ``linear``, ``step`` or ``nlerp`` (a quaternion x, y, z, w; 4 values). Which one is used is
  written in the clip, not chosen by the type's name. ``times``: seconds, rising, from 0 to ``duration``. ``values``: one
  row per time, every row as long as the field holds numbers (``world.types[type].form``), finite.
- ``read_clip(doc)``: the ``Clip`` of a doc; ``ClipError`` when its form is wrong (another format too).
- ``read_tracks(tracks, duration)``: the tracks of a doc's list, checked the same way.
- ``fit(clip, world)``: ``ClipError`` when a track names a type the world does not have, a field the type does not have,
  or a field whose numbers are not as many as a row (or an integer field under ``linear``/``nlerp``).
- ``sample(track, t)``: the values of a track at the times ``t`` (seconds of the clip, an array of n): (n, k) float32.
  Before the first time it is the first row, after the last it is the last. Loops and speed are the caller's
  (``t`` is already in the clip).
- ``TrackStack(tracks)``: tracks of one width sampled together at one clip time, ``at(t)``: (tracks, k) float32, row for
  row what ``sample`` gives (a model's joint tracks, ``articulation``).

Playing a clip on an entity (``AnimationSystem``, a system of update; not in the world template). The type ``Animator``
(format 1, marked ``persist``: the scene's data, so ``save`` and the copy a run goes back to keep it) is
declared here (``COMPONENTS``), not in the core schema::

    clip  u16   the clip, a number of the list ``anims`` of the resource table (written by name in edits and docs)
    t0    f32   when it starts, in the world's seconds (``ctx.now``); a new t0 plays it again
    speed f32   1 by default; the clip time is (now - t0) * speed
    flags u16   FLAG_LOOP: again from 0 after the duration; without it, it stops at the end

At each update step while the world runs (``ctx.running``), for each entity with ``Animator`` whose ``t0`` has come:
the clip time u = (now - t0) * speed (a loop: u modulo the duration); each track's values at u (``sample``) are
written to the field of the entity its ``path`` leads to (``""``: the entity itself; the rule of ``overrides``,
``scene.at_row``). Without FLAG_LOOP, u is held at the duration, and the clip is written up to the step whose
previous step (now - dt) was before the end: that step writes the last row, the steps after write nothing (the
field is the other systems' and the edits' again). In edit nothing is written (``mode`` edit: the copy taken at run
comes back). A clip that is not in the table (no name, no file, a wrong form), or does not fit the world (``fit``),
is passed over; so is a track whose path leads to no entity, or to one without the track's type. Each gives one
warning (per clip, per clip and track) in the node's life.
"""


from __future__ import annotations

import itertools
import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import TypeGuard

import numpy as np

from .step import PHASE_UPDATE
from .system_node import SystemNode

FORMAT = 1
INTERPS = ("linear", "step", "nlerp")


class ClipError(ValueError):
    """A clip whose form is wrong, or that does not fit a world."""


@dataclass(frozen=True)
class Track:
    path: str
    type: str
    field: str
    interp: str
    times: np.ndarray  # (m,) float64, rising
    values: np.ndarray  # (m, k) float64
    joint: str = ""  # a joint track: the joint's name (path, type and field are "")


@dataclass(frozen=True)
class Clip:
    duration: float
    tracks: tuple[Track, ...]


def _number(v) -> TypeGuard[int | float]:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def read_clip(doc) -> Clip:
    """The clip of ``doc`` (format 1); ``ClipError`` with what is wrong otherwise."""
    if not isinstance(doc, dict):
        raise ClipError("a clip is a doc (a JSON object)")
    if doc.get("format") != FORMAT:
        raise ClipError(f"a clip is format {FORMAT}, got {doc.get('format')!r}")
    duration = doc.get("duration")
    if not _number(duration) or duration <= 0:
        raise ClipError(f"'duration' is seconds above 0, got {duration!r}")
    return Clip(float(duration), read_tracks(doc.get("tracks"), float(duration)))


def read_tracks(tracks, duration: float = math.inf) -> tuple[Track, ...]:
    """The tracks of a clip doc's list ``tracks``, their times from 0 up to ``duration``; ``ClipError`` otherwise."""
    if not isinstance(tracks, list) or not tracks:
        raise ClipError("'tracks' is a list of one track or more")
    return tuple(_track(t, i, duration) for i, t in enumerate(tracks))


def _track(t, i: int, duration: float) -> Track:
    where = f"track {i}"
    if not isinstance(t, dict):
        raise ClipError(f"{where}: a track is a JSON object")
    if "joint" in t:
        if not isinstance(t["joint"], str) or not t["joint"]:
            raise ClipError(f"{where}: 'joint' is a joint's name")
        if any(key in t for key in ("path", "type", "field")):
            raise ClipError(f"{where}: a joint track has no 'path', 'type' or 'field'")
        if t.get("interp") != "nlerp":
            raise ClipError(f"{where}: a joint track is 'nlerp', got {t.get('interp')!r}")
        times, values = _rows(t, where, duration)
        return Track("", "", "", "nlerp", times, values, t["joint"])
    for key in ("path", "type", "field", "interp"):
        if not isinstance(t.get(key), str):
            raise ClipError(f"{where}: {key!r} is a text")
    if not t["type"] or not t["field"]:
        raise ClipError(f"{where}: 'type' and 'field' are names")
    if t["interp"] not in INTERPS:
        raise ClipError(f"{where}: 'interp' is one of {list(INTERPS)}, got {t['interp']!r}")
    times, values = _rows(t, where, duration)
    return Track(t["path"], t["type"], t["field"], t["interp"], times, values)


def _rows(t: dict, where: str, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """The times and values of the track ``t``, checked."""
    times, values = t.get("times"), t.get("values")
    if not isinstance(times, list) or not times or not all(_number(x) for x in times):
        raise ClipError(f"{where}: 'times' is a list of seconds")
    if any(b <= a for a, b in itertools.pairwise(times)) or times[0] < 0 or times[-1] > duration:
        upto = "" if math.isinf(duration) else f" to the duration {duration}"
        raise ClipError(f"{where}: 'times' rise from 0{upto}")
    if not isinstance(values, list) or len(values) != len(times):
        raise ClipError(f"{where}: 'values' has a row for each time ({len(times)})")
    if not all(isinstance(r, list) and r and all(_number(x) for x in r) for r in values):
        raise ClipError(f"{where}: a row of 'values' is a list of numbers")
    k = len(values[0])
    if any(len(r) != k for r in values):
        raise ClipError(f"{where}: the rows of 'values' are as long as each other")
    if t["interp"] == "nlerp" and k != 4:
        raise ClipError(f"{where}: 'nlerp' takes rows of 4 (a quaternion x, y, z, w), got {k}")
    return np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)


def fit(clip: Clip, world) -> None:
    """``ClipError`` when a track of ``clip`` does not fit the fields of ``world`` (joint tracks are not fields)."""
    for i, tr in enumerate(clip.tracks):
        if tr.joint:
            continue
        ctype = world.types.get(tr.type)
        if ctype is None:
            raise ClipError(f"track {i}: the world has no type {tr.type!r}")
        f = ctype.form["fields"].get(tr.field)
        if f is None:
            raise ClipError(f"track {i}: the type {tr.type!r} has no field {tr.field!r}")
        width = int(np.prod(f["shape"], dtype=np.int64))
        if width != tr.values.shape[1]:
            raise ClipError(f"track {i}: {tr.type}.{tr.field} holds {width} numbers, a row has {tr.values.shape[1]}")
        if tr.interp != "step" and np.dtype(f["dtype"]).kind not in "f":
            raise ClipError(f"track {i}: {tr.type}.{tr.field} is {f['dtype']}; '{tr.interp}' takes a float field")


def sample(track: Track, t) -> np.ndarray:
    """The values of ``track`` at the clip times ``t`` (n,): (n, k) float32."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    times, values = track.times, track.values
    if len(times) == 1:
        return np.repeat(values[:1], len(t), axis=0).astype(np.float32)
    if track.interp == "step":
        i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 1)
        return values[i].astype(np.float32)
    j = np.clip(np.searchsorted(times, t, side="right"), 1, len(times) - 1)
    w = np.clip((t - times[j - 1]) / (times[j] - times[j - 1]), 0.0, 1.0)[:, None]
    return _between(values[j - 1], values[j], w, track.interp)


def _between(a: np.ndarray, b: np.ndarray, w: np.ndarray, interp: str) -> np.ndarray:
    """Each row of ``a`` the share ``w`` (a column) of the way to the same row of ``b`` (n × k): float32. ``nlerp``: the
    short way round, made unit length."""
    if interp == "nlerp":
        b = np.where((a * b).sum(axis=1, keepdims=True) < 0, -b, b)  # the short way round
        q = a + (b - a) * w
        n = np.linalg.norm(q, axis=1, keepdims=True)
        return (q / np.where(n > 0, n, 1.0)).astype(np.float32)
    return (a + (b - a) * w).astype(np.float32)


@dataclass(frozen=True)
class _Keyed:
    """The tracks of one interp with more than one key in a ``TrackStack``: their rows in it, their keys padded to the
    most of any (times: +inf after the last; values: 0), the index of each one's last key, and each one's times as a
    list (the tracks of the same times share one, so the key before ``t`` is found once for them)."""
    interp: str
    rows: np.ndarray
    times: np.ndarray  # tracks × keys
    values: np.ndarray  # tracks × keys × k
    last: np.ndarray
    lists: tuple[list[float], ...]
    list_of: np.ndarray  # per track, its list in ``lists``
    every: np.ndarray  # 0 .. tracks - 1


class TrackStack:
    """Tracks of one width sampled together at one clip time, in a few numpy steps whatever their count (a model's joint
    tracks sampled one at a time took half of the Articulation's tick). Row for row, ``at(t)`` is ``sample(track, t)``
    of each track, to the bit."""

    def __init__(self, tracks: tuple[Track, ...] | list[Track]):
        widths = {int(tr.values.shape[1]) for tr in tracks}
        if len(widths) > 1:
            raise ValueError(f"the tracks of a stack hold as many numbers each, got {sorted(widths)}")
        self.size = len(tracks)
        self.width = width = widths.pop() if widths else 0
        held = [i for i, tr in enumerate(tracks) if len(tr.times) == 1]  # one key: the same at every time
        self._held_rows = np.array(held, dtype=np.intp)
        self._held = np.array([tracks[i].values[0] for i in held], dtype=np.float64).reshape(len(held), width) \
            .astype(np.float32)
        self._keyed: list[_Keyed] = []
        for interp in INTERPS:
            rows = [i for i, tr in enumerate(tracks) if tr.interp == interp and len(tr.times) > 1]
            if not rows:
                continue
            most = max(len(tracks[i].times) for i in rows)
            times = np.full((len(rows), most), np.inf)
            values = np.zeros((len(rows), most, width))
            lists: dict[bytes, int] = {}
            for r, i in enumerate(rows):
                n = len(tracks[i].times)
                times[r, :n], values[r, :n] = tracks[i].times, tracks[i].values
                lists.setdefault(tracks[i].times.tobytes(), r)
            firsts = list(lists.values())
            list_of = [firsts.index(lists[tracks[i].times.tobytes()]) for i in rows]
            self._keyed.append(_Keyed(interp, np.array(rows, dtype=np.intp), times, values,
                                      np.array([len(tracks[i].times) - 1 for i in rows], dtype=np.intp),
                                      tuple(tracks[rows[r]].times.tolist() for r in firsts),
                                      np.array(list_of, dtype=np.intp), np.arange(len(rows))))

    def at(self, t: float) -> np.ndarray:
        """The values of the tracks at the clip time ``t``: (tracks, k) float32."""
        out = np.empty((self.size, self.width), dtype=np.float32)
        out[self._held_rows] = self._held
        for keyed in self._keyed:
            # the keys at or before t, as np.searchsorted(times, t, side="right") counts them
            found = np.array([bisect_right(keys, t) for keys in keyed.lists], dtype=np.intp)[keyed.list_of]
            if keyed.interp == "step":
                out[keyed.rows] = keyed.values[keyed.every, np.minimum(np.maximum(found - 1, 0), keyed.last)]
                continue
            j = np.minimum(np.maximum(found, 1), keyed.last)
            before, after = keyed.times[keyed.every, j - 1], keyed.times[keyed.every, j]
            w = np.minimum(np.maximum((t - before) / (after - before), 0.0), 1.0)[:, None]
            out[keyed.rows] = _between(keyed.values[keyed.every, j - 1], keyed.values[keyed.every, j], w, keyed.interp)
        return out


FLAG_LOOP = 1

ANIMATOR = {
    "persist": True,  # the scene's data (what the maker writes): saved, and kept by the copy a run goes back to
    "fields": {
        "clip": {"dtype": "u16", "names": "anims"},
        "t0": {"dtype": "f32"},
        "speed": {"dtype": "f32", "default": 1.0},
        "flags": {"dtype": "u16"},
    },
}


def clip_times(now: float, dt: float, t0, speed, flags, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """``(u, written)`` of the rows of one clip: its clip time at ``now``, and whether it is written at this step."""
    t0 = np.asarray(t0, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    loop = (np.asarray(flags) & FLAG_LOOP) != 0
    begun = now >= t0
    u = (now - t0) * speed
    before = np.maximum(now - dt - t0, 0.0) * speed  # the clip time at the step before (0 when t0 came between)
    u = np.where(loop, np.mod(u, duration), np.clip(u, 0.0, duration))
    return u, begun & (loop | (before < duration))


def animate(world, ctx, warn) -> None:
    """Write the clips of the world's ``Animator`` entities at ``ctx.now`` (see the head of this module).
    ``warn(key, message, *args)`` warns once per key."""
    from . import requests, scene  # here: requests -> anim
    if not ctx.running or "Animator" not in world.types:
        return
    rows = world.view("Animator")
    if len(rows) == 0:
        return
    names = ctx.resources.get("anims") or []
    table = requests.anim_table(ctx)
    numbers = world.col("Animator", "clip")[rows]
    under = None
    for c in np.unique(numbers).tolist():
        name = names[c] if 0 <= c < len(names) and isinstance(names[c], str) else None
        clip = None if name is None else table.get(name)
        if clip is None:
            why = f"no name number {c} in the resource table's 'anims'" if name is None else table.problem(name)
            warn(f"clip {c} {name}", "the clip %s is passed over: %s", name or c, why)
            continue
        try:
            fit(clip, world)
        except ClipError as e:
            warn(f"clip {c} {name}", "the clip %r is passed over: %s", name, e)
            continue
        mine = rows[numbers == c]
        u, written = clip_times(ctx.now, ctx.dt, world.col("Animator", "t0")[mine], world.col("Animator", "speed")[mine],
                                world.col("Animator", "flags")[mine], clip.duration)
        mine, u = mine[written], u[written]
        if len(mine) == 0:
            continue
        for i, tr in enumerate(clip.tracks):
            if tr.joint:
                continue  # the Articulation's
            values = sample(tr, u)
            if tr.path == "":
                targets = mine
            else:
                under = scene.children_of(world) if under is None else under
                targets = np.full(len(mine), -1, dtype=np.intp)
                for k, r in enumerate(mine.tolist()):
                    try:
                        targets[k] = scene.at_row(world, r, tr.path, under, f"the clip {name!r}, track {i}")
                    except scene.SceneError as e:
                        warn(f"clip {c} {name} track {i}", "%s; the track is passed over there", e)
            hit = targets >= 0
            hit[hit] = world.has(tr.type)[targets[hit]]
            if (hit != (targets >= 0)).any():
                warn(f"clip {c} {name} track {i} type", "the clip %r, track %d: an entity without %s is passed over",
                     name, i, tr.type)
            if not hit.any():
                continue
            column = world.col(tr.type, tr.field)
            column[targets[hit]] = values[hit].reshape((int(hit.sum()), *column.shape[1:])).astype(column.dtype)


class AnimationSystem(SystemNode):
    """Write the clips of the Animator entities to the fields their tracks name"""

    NODE_TYPE = "AnimationSystem"
    PHASES = (PHASE_UPDATE,)
    COMPONENTS = {"Animator": ANIMATOR}

    def run(self, world, ctx):
        animate(world, ctx, self._warn_once)
