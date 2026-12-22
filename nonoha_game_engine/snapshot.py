"""Pack the public state into port values, and decide when to send them.

The forms are fixed by docs/delivery.md (scene: 7 values, signals: 3, catalog: 1; sounds: 6, made by ``Sounds``).
Every array has the batch as its first axis. A table (the rows of ``scene`` and of ``sounds``) is made in one place,
``table_body``, from a form: (port type, the (component type, field) pairs a value is made of).
"""

from __future__ import annotations

import json

import numpy as np

from . import schema as _schema
from .ecs import World

SCENE_FORMAT = 2
# The values of a row after its id (format 2): (port type, the (component type, field) pairs it is made of, in
# order). The only place the scene names component types; every type here has to be public in the world.
# i16 is the transform in steps (pos, rot, scale: STEPS).
SCENE_FORM = (
    ("u16[2]", (("Renderable", "kind"), ("Renderable", "flags"))),
    ("f32[2]", (("Timed", "t0"), ("Timed", "duration"))),
    ("i16[10]", (("LocalToWorld", "pos"), ("LocalToWorld", "rot"), ("LocalToWorld", "scale"))),
    ("f32[4]", (("Params", "values"),)),
)
# The table of the sounds (format 2, the output ``sounds`` of ``Sounds``): the same rules as SCENE_FORM (ids first,
# i16 in the steps of the scene), always the whole table, so there are no removed ids. t0 is a value of its own in
# f64 (format 1 had it in f32 beside gain and rate: after 83 h of a run its step was 1/32 s).
SOUND_FORMAT = 2
SOUND_FORM = (
    ("u16[2]", (("Sound", "clip"), ("Sound", "flags"))),
    ("f64", (("Sound", "t0"),)),
    ("f32[2]", (("Sound", "gain"), ("Sound", "rate"))),
    ("i16[3]", (("LocalToWorld", "pos"),)),
)


def form_components(form) -> tuple[str, ...]:
    """The component types of a form, in order, once each: an entity is a row when it has all of them."""
    return tuple(dict.fromkeys(c for _, pairs in form for c, _ in pairs))


SCENE_COMPONENTS = form_components(SCENE_FORM)
# head (format, epoch, rev, base), removed ids, then the rows: ids, then the values of SCENE_FORM
SCENE_TYPES = ("u32[4]", "u32", "u32", *(t for t, _ in SCENE_FORM))
# head (format, epoch, rev, base 0), then the rows: ids, then the values of SOUND_FORM
SOUND_TYPES = ("u32[4]", "u32", *(t for t, _ in SOUND_FORM))
SIGNALS_TYPES = ("u32[2]", "f64", "f32")
CATALOG_TYPES = ("str",)
STATS_TYPES = ("f32[8]",)
GLOBALS = 16
# The transform goes as i16: pos and scale in steps of 1 mm (to +-32.767), rot in steps of 1/32767.
POS_STEP = 0.001
SCALE_STEP = 0.001
ROT_STEP = 1.0 / 32767.0
# The step of each field a form may send as i16 (a value of a table in i16 is made only of these fields).
STEPS = {("LocalToWorld", "pos"): POS_STEP, ("LocalToWorld", "rot"): ROT_STEP, ("LocalToWorld", "scale"): SCALE_STEP}
_TRS_SCALE = np.array([1 / POS_STEP] * 3 + [1 / ROT_STEP] * 4 + [1 / SCALE_STEP] * 3, dtype=np.float64)
NO_IDS = np.zeros(0, dtype=np.uint32)


def quantize(values: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, int]:
    """``values`` (n, k) times ``scale`` (k: 1 / the step of each column) as i16 steps, and how many values did not
    fit (they are held at the edge)."""
    steps = np.rint(np.asarray(values, dtype=np.float64).reshape(-1, len(scale)) * scale)
    out_of_range = int(np.count_nonzero(np.abs(steps) > 32767))
    return np.clip(steps, -32767, 32767).astype(np.int16), out_of_range


def quantize_trs(trs: np.ndarray) -> tuple[np.ndarray, int]:
    """(n, 10) pos, rot, scale as i16 steps, and how many values did not fit (they are held at the edge)."""
    return quantize(trs, _TRS_SCALE)


def dequantize_trs(steps: np.ndarray) -> np.ndarray:
    """What a receiver reads back (pos, rot, scale as f64; the rot is not made unit again here)."""
    return np.asarray(steps, dtype=np.float64).reshape(-1, 10) / _TRS_SCALE


def not_public(world: World) -> list[str]:
    """The types of SCENE_FORM the world does not have as public (missing, or without the mark); [] when the scene
    can be made."""
    return [c for c in SCENE_COMPONENTS if c not in world.types or not world.types[c].public]


def _width(port_type: str) -> tuple[np.dtype, int]:
    name, _, n = port_type.partition("[")
    return np.dtype(_schema.PORT_NAMES[name]), int(n.rstrip("]") or 1)


def table_body(world: World, form, max_n: int) -> tuple[list[np.ndarray], int, int]:
    """The rows of a table (the entities that have every type of ``form``, in the order of the world's rows, the first
    ``max_n``) as they are sent: ids, then a value per entry of ``form``; how many rows were left out, and how many
    i16 values did not fit their steps (``STEPS``)."""
    rows = world.view(*form_components(form))
    left_out = max(0, len(rows) - max_n)
    rows = rows[:max_n]
    n = len(rows)
    body, out_of_range = [world.ids(rows).astype(np.uint32).reshape(n)], 0
    for port_type, pairs in form:
        dtype, width = _width(port_type)
        cols = [world.col(c, f)[rows] for c, f in pairs]
        cols = [col.reshape(n, int(np.prod(col.shape[1:]))) for col in cols]
        value = np.concatenate(cols, axis=1)
        if dtype == np.int16:
            scale = np.concatenate([np.full(col.shape[1], 1 / STEPS[pair]) for pair, col in zip(pairs, cols)])
            value, out = quantize(value, scale)
            out_of_range += out
        # a type with no [k] is a batch of numbers (n,), as the ids are
        body.append(value.astype(dtype).reshape((n, width) if "[" in port_type else n))
    return body, left_out, out_of_range


def scene_delta(sent: list[np.ndarray] | None, body: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """From the rows that were sent to the rows now: the ids that are gone, and the rows that are new or differ
    (whole rows)."""
    if sent is None:
        return NO_IDS, body
    old_ids, new_ids = sent[0], body[0]
    removed = old_ids[~np.isin(old_ids, new_ids)]
    _, at_old, at_new = np.intersect1d(old_ids, new_ids, assume_unique=True, return_indices=True)
    keep = np.ones(len(new_ids), dtype=bool)  # new, or differs
    same = np.ones(len(at_new), dtype=bool)
    for old, new in zip(sent[1:], body[1:]):
        equal = old[at_old] == new[at_new]
        same &= equal if equal.ndim == 1 else equal.all(axis=1)
    keep[at_new[same]] = False
    return removed, [column[keep] for column in body]


def scene_values(rows: list[np.ndarray], removed: np.ndarray, epoch: int, rev: int, base: int) -> list[np.ndarray]:
    """One scene message. ``base`` 0: ``rows`` is the whole scene (a keyframe). Otherwise the change from rev ``base``."""
    head = np.array([[SCENE_FORMAT, epoch & 0xFFFFFFFF, rev & 0xFFFFFFFF, base & 0xFFFFFFFF]], dtype=np.uint32)
    return [head, np.asarray(removed, dtype=np.uint32).reshape(-1), *rows]


def sound_values(rows: list[np.ndarray], epoch: int, rev: int) -> list[np.ndarray]:
    """One sounds message: always the whole table (base 0)."""
    head = np.array([[SOUND_FORMAT, epoch & 0xFFFFFFFF, rev & 0xFFFFFFFF, 0]], dtype=np.uint32)
    return [head, *rows]


def signals_values(rev: int, tick: int, now: float, values: np.ndarray, n: int = GLOBALS) -> list[np.ndarray]:
    """``values``: the globals; only the first ``n`` are sent (a batch of n numbers)."""
    return [
        np.array([[rev & 0xFFFFFFFF, tick & 0xFFFFFFFF]], dtype=np.uint32),
        np.array([now], dtype=np.float64),
        np.asarray(values, dtype=np.float32).reshape(-1)[: max(0, n)].copy(),
    ]


def json_values(doc: dict) -> list[np.ndarray]:
    """One str value of ``doc`` as JSON (compact, keys sorted): the catalog, and what ``Inspect`` sends. Strict JSON:
    a NaN or an infinity in ``doc`` is a ValueError (the values of entities come as words, ``schema._plain``)."""
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return [np.array([text], dtype=np.dtypes.StringDType())]


def same_body(a: list[np.ndarray] | None, b: list[np.ndarray]) -> bool:
    return a is not None and all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))


def message_size(port_name: str, values: list[np.ndarray]) -> int:
    """Bytes of one endpoint output message (event, name, count, then per value: type, ndim, shape, length, data)."""
    size = 1 + 1 + len(port_name.encode()) + 1
    for v in values:
        if v.dtype.kind in "TUO":
            data = sum(len(s.encode("utf-8")) + 1 for s in v.ravel().tolist())
        else:
            data = v.nbytes
        size += 2 + 2 * (v.ndim - 1) + 4 + data
    return size


class Pacer:
    """When to send: signals at ``signals_hz``; a scene when it changed or a keyframe is due, at least
    ``1/scene_max_hz`` after the last scene. A keyframe is due ``keyframe_s`` after the last keyframe. ``Sounds``
    paces its table with one too (its signals are not used)."""

    def __init__(self, scene_max_hz: float = 2.0, keyframe_s: float = 10.0, signals_hz: float = 5.0):
        self.scene_min_interval = 1.0 / scene_max_hz
        self.keyframe_s = keyframe_s
        self.signals_interval = 1.0 / signals_hz
        self.last_scene: float | None = None
        self.last_keyframe: float | None = None
        self._signals_due: float | None = None  # a schedule, so the mean rate is signals_hz whatever the tick rate
        self._last_now: float | None = None

    def _slack(self, now: float) -> float:
        # half a tick: a tick that comes a little early still counts as "on time"
        dt = 0.0 if self._last_now is None else max(0.0, now - self._last_now)
        return min(dt, self.signals_interval) / 2

    def step(self, now: float, changed: bool) -> tuple[bool, bool, bool]:
        """(send signals, send scene, the scene is a keyframe: the whole scene, changed or not)"""
        slack = self._slack(now)
        self._last_now = now
        send_signals = self._signals_due is None or now >= self._signals_due - slack
        if send_signals:
            due = now if self._signals_due is None else self._signals_due
            # after a stall the schedule starts again from now (no burst to catch up)
            self._signals_due = due + self.signals_interval if now - due < self.signals_interval else now + self.signals_interval
        first = self.last_scene is None or self.last_keyframe is None
        keyframe = first or now - self.last_keyframe >= self.keyframe_s - slack
        send_scene = first or ((changed or keyframe) and now - self.last_scene >= self.scene_min_interval)
        if send_scene:
            self.last_scene = now
            if keyframe:
                self.last_keyframe = now
        return send_signals, send_scene, send_scene and keyframe
