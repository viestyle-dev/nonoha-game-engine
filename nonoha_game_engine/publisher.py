"""Publisher: what goes out of one world at the end of a tick (the form of docs/delivery.md).

It holds the state of the delivery (the rev, the scene last sent, the pace, the window of stats) and sends
``catalog``, ``scene``, ``scene_full``, ``signals`` and ``stats`` through ``emit(port_name, values)``. It holds no
world: ``publish`` is given the world, its ``ctx`` and the step (epoch, tick, now). This is the only copy of the
delivery; the node that sends (``Delivery``) wraps it.

- A new epoch (another run of the world) starts the delivery again: a keyframe at rev 1, and the catalog.
- The catalog goes out again when ``(ctx.resources_rev, world.schema_rev, ctx.prefabs.rev)`` changes and when ``configure`` is called;
  then the pace starts again too (the signals go out at once). Its ``schema`` is the world's (``schema.dump``).
- The tick ms of ``stats`` is from ``ctx.tick_started`` to the end of ``publish`` (``perf``).
- A world whose types of ``snapshot.SCENE_FORM`` are not all public sends no ``scene`` and no ``scene_full`` (a
  warning, once per run); ``signals``, ``catalog`` and ``stats`` go out as before.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np

from . import schema, snapshot
from .ecs import World
from .systems import Context

logger = logging.getLogger(__name__)

LIMITS = {  # name: (cast, default); the defaults of docs/delivery.md
    "max_public_entities": (int, 64),
    "scene_max_hz": (float, 2.0),
    "keyframe_s": (float, 10.0),
    "signals_hz": (float, 5.0),
    "globals_n": (int, 4),
}
LIMIT_PROPERTIES = {
    "max_public_entities": {"description": "Most entities in one scene", "data_type": "i32", "default_value": 64},
    "scene_max_hz": {"description": "Most scenes per second", "data_type": "f64", "default_value": 2.0},
    "keyframe_s": {"description": "The whole scene is sent this often (seconds); between, only what changed", "data_type": "f64", "default_value": 10.0},
    "signals_hz": {"description": "Signals per second", "data_type": "f64", "default_value": 5.0},
    "globals_n": {"description": "How many of the 16 globals go out in signals (0..16)", "data_type": "i32", "default_value": 4},
}
OUTPUTS = {  # port name: types (the order the ports are made in)
    "scene": snapshot.SCENE_TYPES,
    "scene_full": snapshot.SCENE_TYPES,
    "signals": snapshot.SIGNALS_TYPES,
    "catalog": snapshot.CATALOG_TYPES,
    "stats": snapshot.STATS_TYPES,
}
OUTPUT_DOCS = {
    "scene": "The public entities, whole (a keyframe) or only what changed: head u32[4] (format, epoch, rev, base), "
             "removed ids, then rows: ids, kind/flags, t0/duration, world transform (i16 steps), params",
    "scene_full": "The same form, always whole (base 0), at the rev of the last scene; set again only when the "
                  "rows changed. Meant to be read as a current value (an end that has just come), not listened to",
    "signals": "rev/tick (u32[2]), time in seconds (f64), the first globals_n globals (f32, a batch)",
    "catalog": "The resource table (kind names and other values), prefab names and the schema as JSON (str)",
    "stats": "f32[8]: tick ms (last, mean, max), bytes/s per client, alive, public, scene Hz, signals Hz",
}


def check_limits(values: dict) -> dict:
    """The limits cast and checked (a ValueError names what is wrong); keys other than the limits are left out."""
    limits = {k: cast(values.get(k, default)) for k, (cast, default) in LIMITS.items()}
    if limits["max_public_entities"] < 0:
        raise ValueError("max_public_entities must be 0 or more")
    if not 0 <= limits["globals_n"] <= snapshot.GLOBALS:
        raise ValueError("globals_n must be 0..16")
    if min(limits["scene_max_hz"], limits["keyframe_s"], limits["signals_hz"]) <= 0:
        raise ValueError("scene_max_hz, keyframe_s and signals_hz must be greater than 0")
    return limits


def catalog_doc(world: World, ctx: Context, limits: dict) -> dict:
    """The catalog that goes out, made in this one place: the resource table (``ctx.resources``), the names of the
    prefabs (``ctx.prefabs.names``), the schema (a ``default`` that is not finite as a word, ``_strict_defaults``), the
    scene's form and steps, the limits."""
    doc = dict(ctx.resources)
    doc["prefabs"] = list(ctx.prefabs.names) if ctx.prefabs is not None else []
    doc["format"] = snapshot.SCENE_FORMAT
    doc["schema"] = _strict_defaults(world, schema.dump(world))
    doc["scene"] = list(snapshot.SCENE_TYPES)
    doc["steps"] = {"pos": snapshot.POS_STEP, "rot": snapshot.ROT_STEP, "scale": snapshot.SCALE_STEP}
    doc["limits"] = {k: limits[k] for k in LIMITS}
    return doc


def _strict_defaults(world: World, specs: dict) -> dict:
    """``specs`` (``schema.dump``) with each ``default`` that holds a number that is not finite written as the
    world's default through ``schema._plain`` (the words ``"NaN"``, ``"Infinity"``, ``"-Infinity"``), so the catalog
    is strict JSON. A finite default is left as it was given (the catalog's bytes stay the same); the specs the world
    keeps are not changed (a changed spec is a copy)."""
    out = dict(specs)
    for name, spec in specs.items():
        fields = world.types[name].form["fields"]
        bad = [f for f in spec.get("fields", {}) if not np.isfinite(fields[f]["default"]).all()]
        if bad:
            given = dict(spec["fields"])
            for f in bad:
                given[f] = {**given[f], "default": schema._plain(fields[f]["default"])}
            out[name] = {**spec, "fields": given}
    return out


def _new_window() -> dict:
    return {"bytes": 0, "scene": 0, "signals": 0, "ticks": 0, "ms_sum": 0.0, "ms_max": 0.0}


class Publisher:
    def __init__(self, emit: Callable[[str, list], None], limits: dict | None = None):
        self._emit = emit
        self.limits = check_limits(limits or {})
        self.epoch: int | None = None  # the run being delivered; None before the first publish
        self._start(None)

    def _start(self, epoch: int | None):
        """From the beginning, for the run ``epoch``."""
        self.epoch = epoch
        lim = self.limits
        self._pacer = snapshot.Pacer(lim["scene_max_hz"], lim["keyframe_s"], lim["signals_hz"])
        self.rev = 0
        self.out_of_range = 0  # transform values that did not fit the i16 steps (held at the edge)
        self.left_out = 0  # public rows the last scene had no room for
        self._sent_body: list[np.ndarray] | None = None
        self._full_rev: int | None = None  # the rev scene_full holds
        self._catalog_key: tuple | None = None  # (ctx.resources_rev, world.schema_rev, ctx.prefabs.rev) of the catalog last sent; None: send it
        self._warned_not_public = False
        self._win_start: float | None = None
        self.window = _new_window()

    def configure(self, limits: dict):
        """New limits: the catalog goes out again (and the pace starts again, ``_restart_pace``)."""
        self.limits = check_limits(limits)
        self._restart_pace()
        self._catalog_key = None

    def _restart_pace(self):
        """A pace from the limits that keeps the last scene and keyframe; the signals go out at once and their
        schedule starts again. (The golden record in tests/golden holds this.)"""
        lim = self.limits
        pacer = snapshot.Pacer(lim["scene_max_hz"], lim["keyframe_s"], lim["signals_hz"])
        pacer.last_scene = self._pacer.last_scene
        pacer.last_keyframe = self._pacer.last_keyframe
        self._pacer = pacer

    def catalog_doc(self, world: World, ctx: Context) -> dict:
        return catalog_doc(world, ctx, self.limits)

    def publish(self, world: World, ctx: Context, epoch: int, tick: int, now: float,
                perf: Callable[[], float] = time.perf_counter):
        if epoch != self.epoch:
            self._start(epoch)
        lim = self.limits
        catalog_key = (ctx.resources_rev, world.schema_rev, ctx.prefabs.rev if ctx.prefabs is not None else 0)
        catalog_due = self._catalog_key != catalog_key
        if catalog_due:
            self._restart_pace()
        missing = snapshot.not_public(world)
        if missing:
            if not self._warned_not_public:
                self._warned_not_public = True
                logger.warning("scene: not sent; the world does not have these types of the scene as public: %s",
                               ", ".join(missing))
            body, self.left_out, out_of_range, changed = [snapshot.NO_IDS], 0, 0, False
        else:
            body, self.left_out, out_of_range = snapshot.table_body(world, snapshot.SCENE_FORM, lim["max_public_entities"])
            changed = not snapshot.same_body(self._sent_body, body)
        send_signals, send_scene, keyframe = self._pacer.step(now, changed)
        send_scene = send_scene and not missing

        if catalog_due:
            self._catalog_key = catalog_key
            self._send("catalog", snapshot.json_values(self.catalog_doc(world, ctx)))
        if send_scene:
            base = self.rev
            if changed:
                self.rev += 1
                if out_of_range and not self.out_of_range:
                    logger.warning("scene: %d transform values are outside +-32.767 (m, or scale); held at the edge", out_of_range)
                self.out_of_range += out_of_range
            if keyframe:
                values = snapshot.scene_values(body, snapshot.NO_IDS, epoch, self.rev, 0)
            else:
                removed, rows = snapshot.scene_delta(self._sent_body, body)
                values = snapshot.scene_values(rows, removed, epoch, self.rev, base)
            self._sent_body = body
            self.window["scene"] += 1
            self._send("scene", values)
            if self._full_rev != self.rev:
                # the whole scene at this rev, as a current value: not counted in the bytes a client receives (the
                # public graph that holds it has no listeners; an end asks for it once, when it comes)
                self._full_rev = self.rev
                self._emit("scene_full",
                           values if keyframe else snapshot.scene_values(body, snapshot.NO_IDS, epoch, self.rev, 0))
        if send_signals:
            self.window["signals"] += 1
            self._send("signals", snapshot.signals_values(self.rev, tick, now, ctx.globals, lim["globals_n"]))

        ms = (perf() - ctx.tick_started) * 1000.0
        w = self.window
        w["ticks"] += 1
        w["ms_sum"] += ms
        w["ms_max"] = max(w["ms_max"], ms)
        if self._win_start is None:
            # the window opens after this tick (a window counts the ticks after its start, up to its end)
            self._win_start = now
            self.window = _new_window()
        elif now - self._win_start >= 1.0:
            span = now - self._win_start
            stats = [ms, w["ms_sum"] / w["ticks"], w["ms_max"], w["bytes"] / span, world.count,
                     len(body[0]), w["scene"] / span, w["signals"] / span]
            self._win_start = now
            self.window = _new_window()
            self._emit("stats", [np.array([stats], dtype=np.float32)])

    def _send(self, port_name: str, values: list[np.ndarray]):
        # what one client receives for this value (the message of the endpoint; the frame and TLS come on top)
        self.window["bytes"] += snapshot.message_size(port_name, values)
        self._emit(port_name, values)
