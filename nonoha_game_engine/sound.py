"""SoundsNode ("Sounds"): the voices of the world's ``Sound`` entities, read at publish, for what plays them.

The type ``Sound`` is declared here (``COMPONENTS``), not in the core schema: only a world with this node and the type
has it in its catalog. The node runs only in publish, so it does not register the type (``SystemNode``); the world
gets it from a scene or prefab that declares it, or from the op ``register`` (a world given the type later in the same
run is checked again: ``SystemNode`` checks once more when ``World.schema_rev`` has moved). ``Sound`` (format 1,
marked ``persist``: the scene's data, so ``save`` and the copy a run goes back to keep it)::

    clip  u16   the sound, a number of the list ``sounds`` of the resource table (written by name in edits and docs)
    t0    f64   when the voice starts, in the world's seconds (``ctx.now``); a new t0 starts the voice again
                (f64: the step stays far below 1 ms however long the run; in f32 it was 7.8 ms after a day)
    gain  f32   1 by default
    rate  f32   1 by default (the speed of playing)
    flags u16   FLAG_LOOP, FLAG_POSITIONAL, FLAG_MUTE

Output ``sounds``: the table of the sounds for the ends (format 2, ``snapshot.SOUND_FORM`` and ``SOUND_TYPES``, made by
``snapshot.table_body`` as the scene is): head u32[4] (format 2, epoch, rev, base 0), then a row for each entity that
has ``Sound`` (and ``LocalToWorld``), in the order of the world's rows, the first ``max_sources``: ids u32, clip and
flags u16[2], t0 f64, gain and rate f32[2], the World pos i16[3] in the steps of the scene. It is always the whole
table, in edit too (it is a state); a voice whose t0 is still ahead is in it (the end puts it on its own clock). It goes out as the scene does (``snapshot.Pacer``): at the first step of a run, when it
changed (then rev + 1), at least ``1/max_hz`` s after the last one, and again every ``keyframe_s`` s when nothing
changed (same rev). A world without the type ``Sound`` sends nothing (``SystemNode`` does not run the node).

A voice is (ID, t0). Output ``started`` (then ``step``) holds, in a row each, the voices that began at this publish
step while the world runs (``ctx.running``): the voices whose t0 the world's time has reached (t0 <= now) and that
did not go out before, in the order of the rows of the world: ``ids u32``, ``clip u16``, ``gain f32``, ``rate f32``,
``pos f32[3]`` (``LocalToWorld.pos``), ``delay f64`` (t0 - now: never above 0; how long ago it began, less than a
step for a voice that waited, more for one met late). A voice whose t0 is ahead waits: it is not sent and not kept,
and each publish step looks at the world again, so the wait is the world's own ``Sound.t0`` (no list of what is
due is held here). A voice that is muted, given another t0 or destroyed before its t0 never goes out with the old
t0, which is what the table's ends do with the same row. A voice goes out once; a voice whose ``t0`` changes goes out
again (at the new t0). A muted voice (FLAG_MUTE) does not go out and is not kept, so it goes out when it is unmuted
(late by then, if its t0 has passed). In edit (``ctx.running`` false) nothing goes out and nothing is kept: a voice
met in edit goes out when the world runs again and its t0 is reached. Nothing goes out when nothing started (no
empty value). What a voice went out as is kept per run of the world (world number, epoch: a world built again
starts again) and only for live entities that have ``Sound``. Nothing is written to the world.

FLAG_LOOP and FLAG_POSITIONAL are not in ``started``: they are in the table ``sounds``.

What a clip sounds like is written in one place, the resource table's list ``sounds``: an entry is a name, or
``{"name": ..., "hz": ...}`` (a tone of that pitch) or ``{"name": ..., "file": ...}`` (a sound file, a path in the data
folder). ``sound_table`` makes of it the names (the catalog's ``sounds``, as before) and ``sound_defs``, one
``{"hz": ...}`` or ``{"hz": ..., "file": ...}`` for each clip number: an entry that gives no pitch gets the default
tone's (``default_hz``, written here and nowhere else), so every end can sound every clip of the list, and an end that
cannot play files has a tone to stand in. ``requests.load_resources`` puts both in ``ctx.resources`` and they go out
in the catalog; what plays the voices (a chain of audio nodes fed by ``started``, the page's player fed by ``sounds``)
reads ``sound_defs`` and holds no pitch of its own. A clip number outside the list has no sound.

SoundLookupNode ("SoundLookup") is that reading for a chain of nodes: it stands where the chain is (a graph that takes
the world graph's outputs ``started`` and ``catalog``, through a graph reference when the world's graph is hidden), holds
the newest catalog's ``sound_defs`` and sends each batch of ``started`` on as ``voices``: the same six values and, for
each row, the table's ``hz`` (f32) and ``file`` (str, '' when the clip's sound is no file). Rows whose clip is outside
the list, and rows that come before any catalog, are left out (counted in ``unknown`` and ``no_table``). ``file`` goes
on as it is written: the world never opens it, and what plays it reads it in the data folder of its own graph.
"""

from __future__ import annotations

import json

import numpy as np
from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import BaseNode, NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort, StaticTypeOutputPort

from . import snapshot
from .ecs import World
from .step import PHASE_PUBLISH
from .system_node import SystemNode
from .systems import Context

FLAG_LOOP = 1
FLAG_POSITIONAL = 2
FLAG_MUTE = 4

SOUND = {
    "persist": True,  # the scene's data (what the maker writes): saved, and kept by the copy a run goes back to
    "requires": ["LocalToWorld"],
    "fields": {
        "clip": {"dtype": "u16", "names": "sounds"},
        "t0": {"dtype": "f64"},
        "gain": {"dtype": "f32", "default": 1.0},
        "rate": {"dtype": "f32", "default": 1.0},
        "flags": {"dtype": "u16"},
    },
}

STARTED = (("ids", "u32"), ("clip", "u16"), ("gain", "f32"), ("rate", "f32"), ("pos", "f32[3]"), ("delay", "f64"))
STARTED_TYPES = tuple(t for _, t in STARTED)
VOICES = (*STARTED, ("hz", "f32"), ("file", "str"))  # a row of started and what its clip sounds like (SoundLookup)
VOICES_TYPES = tuple(t for _, t in VOICES)


def default_hz(clip: int) -> float:
    """The pitch of the default tone of clip number ``clip``: 220 Hz for clip 0, the others spread over the two octaves
    above it by the number (the step 0.37 of an octave pair, around). Written only here; the ends read ``sound_defs``."""
    return 220.0 * 2.0 ** (2.0 * ((clip * 0.37) % 1.0))


def sound_table(entries) -> tuple[list, list]:
    """``(names, defs)`` of the resource table's list ``sounds``: ``names[i]`` is the name of clip ``i`` and ``defs[i]``
    what it sounds like, ``{"hz": pitch}`` and, for an entry that names a file, ``"file"`` too (other keys of the entry
    are passed on). ``hz`` is the entry's own (a finite number above 0) or ``default_hz(i)``. An entry that is neither a
    name nor a dict with a name, a name written twice, a wrong ``hz`` or ``file``: ValueError."""
    if not isinstance(entries, list):
        raise ValueError("'sounds' must be a list")
    names, defs = [], []
    for i, entry in enumerate(entries):
        given = {"name": entry} if isinstance(entry, str) else entry
        if not (isinstance(given, dict) and isinstance(given.get("name"), str) and given["name"]):
            raise ValueError(f"'sounds'[{i}] must be a name or a dict with a name")
        if given["name"] in names:
            raise ValueError(f"'sounds'[{i}]: the name {given['name']!r} is written twice")
        d = {k: v for k, v in given.items() if k != "name"}
        hz = d.get("hz", default_hz(i))
        if isinstance(hz, bool) or not isinstance(hz, (int, float)) or not (np.isfinite(hz) and hz > 0):
            raise ValueError(f"'sounds'[{i}]: 'hz' must be a finite number above 0")
        if "file" in d and not (isinstance(d["file"], str) and d["file"]):
            raise ValueError(f"'sounds'[{i}]: 'file' must be a path in the data folder")
        d["hz"] = float(hz)
        names.append(given["name"])
        defs.append(d)
    return names, defs


class SoundsNode(SystemNode):
    """Send the table of the world's sounds (sounds), and the voices of Sound whose t0 the world's time reached since
    the last publish step (started: ids, clip, gain, rate, pos, delay)"""

    NODE_TYPE = "Sounds"
    PHASES = (PHASE_PUBLISH,)
    COMPONENTS = {"Sound": SOUND}
    PROPERTIES = {
        "max_sources": {"description": "Rows of the table sounds at most", "data_type": "i32", "default_value": 32},
        "max_hz": {"description": "Times a second the table sounds goes out at most", "data_type": "f64",
                   "default_value": 2.0},
        "keyframe_s": {"description": "Seconds after which the table sounds goes out again unchanged",
                       "data_type": "f64", "default_value": 10.0},
    }

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        return NodeDoc(
            description=doc.description, category=doc.category, inputs=doc.inputs,
            outputs={"sounds": "The table of the sounds (format 2): head u32[4] (format, epoch, rev, base 0), then "
                               "a row per entity: ids u32, clip and flags u16[2], t0 f64, gain and rate f32[2], "
                               "pos i16[3] (the steps of the scene)",
                     "started": "The voices whose t0 the world's time reached at this publish step while the world "
                                "runs, a row each: ids u32, clip u16, gain f32, rate f32, pos f32[3], delay f64 "
                                "(t0 - now, never above 0)",
                     **doc.outputs},
        )

    def __init__(self, name: str):
        super().__init__(name)
        self.properties.update({k: v["default_value"] for k, v in self.PROPERTIES.items()})
        self._sounds = StaticTypeOutputPort("sounds", [name_to_port_value_type(t) for t in snapshot.SOUND_TYPES])
        self._started = StaticTypeOutputPort("started", [name_to_port_value_type(t) for t in STARTED_TYPES])
        self.outputs = {"sounds": self._sounds, "started": self._started, "step": self._out}
        self._run: tuple[int, int] | None = None  # (world number, epoch) what is below was seen and sent in
        self._seen: dict[int, float] = {}  # ID -> the t0 its voice went out with
        self._start_table()

    def _start_table(self):
        """The table from the beginning (a new run, or new properties): rev 0, nothing sent, a new pace."""
        self._pacer = snapshot.Pacer(self.properties["max_hz"], self.properties["keyframe_s"], self.properties["max_hz"])
        self.rev = 0
        self.left_out = 0  # rows the last table had no room for
        self._sent_body: list[np.ndarray] | None = None

    def set_properties(self, properties: dict[str, PropertyDataType]):
        new = {**self.properties, **{k: v for k, v in properties.items() if k in self.PROPERTIES}}
        max_sources, max_hz, keyframe_s = int(new["max_sources"]), float(new["max_hz"]), float(new["keyframe_s"])
        if max_sources < 0 or not max_hz > 0 or not keyframe_s > 0:
            raise ValueError("max_sources is 0 or more, and max_hz and keyframe_s more than 0")
        self.properties.update(max_sources=max_sources, max_hz=max_hz, keyframe_s=keyframe_s)
        self._start_table()
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    def run(self, world: World, ctx: Context) -> None:
        step = self.step
        if self._run != (step.world_id, step.epoch):
            self._run, self._seen = (step.world_id, step.epoch), {}
            self._start_table()
        self._send_table(world, step)
        if not ctx.running:
            return
        rows = world.view("Sound")
        ids = world.ids(rows)
        t0 = world.col("Sound", "t0")[rows]
        live = set(ids.tolist())
        self._seen = {i: t for i, t in self._seen.items() if i in live}
        muted = (world.col("Sound", "flags")[rows] & FLAG_MUTE) != 0
        # a voice still ahead (t0 > now) is neither sent nor kept: the next step looks at the world's t0 again
        new = np.array([not m and t <= step.now and self._seen.get(i) != t
                        for i, t, m in zip(ids.tolist(), t0.tolist(), muted)], dtype=bool)
        if not new.any():
            return
        rows, ids, t0 = rows[new], ids[new], t0[new]
        self._seen.update(zip(ids.tolist(), t0.tolist()))
        self._started.dispatch([
            ids.astype(np.uint32),
            world.col("Sound", "clip")[rows].astype(np.uint16),
            world.col("Sound", "gain")[rows].astype(np.float32),
            world.col("Sound", "rate")[rows].astype(np.float32),
            world.col("LocalToWorld", "pos")[rows].astype(np.float32),
            t0.astype(np.float64) - step.now,
        ])

    def _send_table(self, world: World, step) -> None:
        body, self.left_out, out_of_range = snapshot.table_body(world, snapshot.SOUND_FORM,
                                                               int(self.properties["max_sources"]))
        changed = not snapshot.same_body(self._sent_body, body)
        _, send, _ = self._pacer.step(step.now, changed)
        if not send:
            return
        if self.left_out:
            self._warn_once("left_out", "sounds: more entities have Sound than max_sources (%d); the rest are left out",
                            int(self.properties["max_sources"]))
        if out_of_range:
            self._warn_once("out_of_range", "sounds: positions outside +-32.767 m; held at the edge")
        if changed:
            self.rev += 1
        self._sent_body = body
        self._sounds.dispatch(snapshot.sound_values(body, step.epoch, self.rev))


def catalog_defs(text: str) -> list[dict] | None:
    """``sound_defs`` of a catalog's text: the list (``[]`` for a catalog that has none: no clip has a sound), or None
    when the text is no catalog (empty, not JSON, not an object, or its ``sound_defs`` is not a list of objects)."""
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    defs = doc.get("sound_defs", []) if isinstance(doc, dict) else None
    return defs if isinstance(defs, list) and all(isinstance(d, dict) for d in defs) else None


class SoundLookupNode(BaseNode):
    NODE_TYPE = "SoundLookup"

    @classmethod
    def describe(cls, properties=None):
        return NodeDoc(
            description="Send the voices of started on with what each clip sounds like in the catalog's sound_defs "
                        "(hz, file), for a chain of nodes that plays them",
            category="Game Engine",
            inputs={"started": "Sounds.started: ids u32, clip u16, gain f32, rate f32, pos f32[3], delay f64",
                    "catalog": "The world's catalog (str, JSON); its sound_defs is held until the next one"},
            outputs={"voices": "The rows of started whose clip is in the list, and two more values for each: hz f32 "
                               "(the table's pitch) and file str (the table's sound file, '' when it names none)"},
        )

    def __init__(self, name: str):
        super().__init__(name, self.NODE_TYPE)
        for port, types, on in (("started", STARTED_TYPES, self._on_started), ("catalog", ("str",), self._on_catalog)):
            self.inputs[port] = StaticTypeInputPort(port, [name_to_port_value_type(t) for t in types])
            self.inputs[port].subscribe(id(self), on)
        self._voices = self.outputs["voices"] = StaticTypeOutputPort("voices", [name_to_port_value_type(t) for t in VOICES_TYPES])
        self.defs: list[dict] | None = None  # the newest catalog's sound_defs; None until a catalog came
        self.unknown = 0  # rows left out: their clip is outside the list
        self.no_table = 0  # rows left out: they came before any catalog

    def _on_catalog(self, values: list[PortValue]):
        for text in np.asarray(values[0]).ravel():
            defs = catalog_defs(str(text))
            if defs is not None:  # a text that is no catalog changes nothing
                self.defs = defs

    def _on_started(self, values: list[PortValue]):
        ids, clip, gain, rate, pos, delay = (np.asarray(v) for v in values)
        clip = clip.reshape(-1).astype(np.int64)
        if self.defs is None:
            self.no_table += len(clip)
            return
        known = clip < len(self.defs)
        self.unknown += int((~known).sum())
        if not known.any():
            return
        defs = [self.defs[c] for c in clip[known].tolist()]
        self._voices.dispatch([
            ids.reshape(-1)[known], clip[known].astype(np.uint16), gain.reshape(-1)[known], rate.reshape(-1)[known],
            pos.reshape(-1, 3)[known], delay.reshape(-1)[known],
            np.array([d.get("hz", 0.0) for d in defs], dtype=np.float32),
            np.array([str(d.get("file", "")) for d in defs], dtype=np.dtypes.StringDType()),
        ])
