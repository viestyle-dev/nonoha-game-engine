"""PoseBundleNode ("PoseBundle"): the poses of the Articulated entities as one small binary value, for the pages.

In the publish phase it reads ``JointPose`` (``articulation.py``) of every entity with ``Articulated`` and sends one
bundle on the output ``bundle`` (u8, its length the bundle's), then the step. A page reads it with
``static/nge-pose.js`` and draws the pose on the bones of the same model (the catalog's ``model_defs``).

The bundle (little endian; ``FORMAT`` 11):

- the head, 16 bytes: tick u32, format u16, rows u16, time f64 (seconds since the world's first tick, the time of the
  signals, so a page places it on the clock it learns from them);
- then each row: entity id u32, model u16 (a number of ``models``), joints u16, then where its root joints stand off
  their rest places (``JointPose.root``): f32 x, y, z (metres in the model's frame) and u32 0, then for each joint
  its rotation relative to the rest rotation as i16 x, y, z, w (steps of 1/32767; w is 0 or more);
- then the row's surface: expressions u8, dents u8, wet joints u16 (W: the row's joints where any joint has water,
  else 0), drops u8, pale spots u8, flushed joints u16 (F: the row's joints where any joint flushes, else 0), folded
  joints u16 (K: the row's joints where any joint folds, else 0), swaying joints u16 (J), each expression's weight u8 (steps of
  1/255), each joint's film then each joint's soak u8 (W of each, steps of 1/255), each joint's flush u8 (F, steps of
  1/255), each joint's fold u8 (K, steps of 0.2 mm, at most 51 mm), each dent (14 bytes): joint u16, point i16 x, y, z (millimetres in the joint's
  frame), radius u16 (millimetres), depth i16 (tenths of a millimetre; below 0 it bulges), pressed u8 (1: a press or a
  grab holds it in this tick, however shallow; 0: it is coming back) and slot u8 (its slot of ``Dents``: the same dent
  has the same slot from bundle to bundle, though the joint it is on may change), and each drop (18 bytes):
  id u8 (the same drop has the same id from bundle to bundle), falling u8 (1: it fell off, 0: it lies on a joint),
  joint u16, point i16 x, y, z (tenths of a millimetre: in the joint's frame, or the model's while falling), radius u16
  (hundredths of a millimetre), velocity i16 x, y, z (millimetres a second, in the same frame), and each pale spot
  (12 bytes): slot u8 (the same spot has the same slot from bundle to bundle), drained i8 (steps of 1/127: 1 the blood
  is all out, below 0 more blood than at rest), joint u16, point i16 x, y, z (millimetres in the joint's frame),
  radius u16 (millimetres), and each swaying joint (5 bytes): joint u16, how far its flesh stands off where its bone
  holds it i8 x, y, z (steps of 0.2 mm in the model's frame, at most 25.4 mm); then zeros to a multiple of 8 bytes.

So every row starts on a multiple of 8. A world with no Articulated entity sends nothing.

The surface comes from the entity's types, when the world has them: ``Expressions`` (``weight`` f32[MAX_EXPRESSIONS],
0..1, in the order of the model entry's ``expressions``), ``JointWater`` and ``WaterDrops`` (``water.py``,
``drops.py``), ``Dents`` (``articulation.py``; only the dents that hold a joint), ``JointBlood`` (``blood.py``; the
spots that hold a joint, and the flush while any joint flushes) and ``JointFlesh`` (``flesh_motion.py``; the fold
while any joint folds, and the joints whose flesh sways a step or more). The form of ``Expressions`` is below; a world declares it (a
scene's type), and one in another form is not read (a warning, once).
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from typing import ClassVar, NamedTuple

import numpy as np
from nonoha_core.data_type import name_to_port_value_type
from nonoha_core.node import NodeDoc, add_node_output_port
from nonoha_core.port import StaticTypeOutputPort

from . import schema as _schema
from .articulation import ARTICULATED, DENTS, JOINT_POSE
from .blood import JOINT_BLOOD
from .drops import FALLING, WATER_DROPS
from .ecs import World
from .flesh_motion import JOINT_FLESH
from .step import PHASE_PUBLISH
from .system_node import SystemNode
from .systems import Context
from .water import JOINT_WATER

FORMAT = 11
HEAD = struct.Struct("<IHHd")
ROW = struct.Struct("<IHH")
ROOT = struct.Struct("<fffI")  # the root joints' offset x y z (m), 0: in steps of 1 mm, a root that moves slowly
# jumped a millimetre at a time on a page, and so did the feet its legs hold on the floor
SURFACE = struct.Struct("<BBHBBHHH")  # expressions, dents, wet joints, drops, pale spots, flushed, folded, swaying
FOLD_STEP = 0.0002  # metres: a joint's fold is sent in these steps (u8: at most 51 mm)
DENT_ROW = struct.Struct("<HhhhHhBB")  # joint, point x y z (mm), radius (mm), depth (0.1 mm), pressed, slot
DROP_ROW = struct.Struct("<BBHhhhHhhh")  # id, falling, joint, point x y z (0.1 mm), radius (0.01 mm), velocity (mm/s)
PALE_ROW = struct.Struct("<BbHhhhH")  # slot, drained (1/127), joint, point x y z (mm), radius (mm)
JIGGLE_ROW = struct.Struct("<Hbbb")  # joint, how far its flesh stands off its bone x y z (0.2 mm)
JIGGLE_STEP = 0.0002  # metres: a joint's sway is sent in these steps (i8: at most 25.4 mm)
JIGGLE_DTYPE = np.dtype([("joint", "<u2"), ("shift", "i1", (3,))])  # JIGGLE_ROW as a numpy record (5 bytes)
ROT_STEPS = 32767
MAX_EXPRESSIONS = 16
EXPRESSIONS = {"persist": True, "fields": {"weight": {"dtype": "f32", "shape": [MAX_EXPRESSIONS]}}}


def quantize(rotations: np.ndarray) -> np.ndarray:
    """Unit rotations (n × 4, x y z w) as i16 in steps of 1/32767, with w 0 or more (q and -q are the same turn)."""
    q = np.asarray(rotations, dtype=np.float64)
    size = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(size > 1e-9, q / np.maximum(size, 1e-9), np.array([0.0, 0.0, 0.0, 1.0]))  # zeros: the identity
    q = np.where(q[:, 3:4] < 0.0, -q, q)
    return np.round(np.clip(q, -1.0, 1.0) * ROT_STEPS).astype("<i2")


class Drop(NamedTuple):
    """A drop of water as a row carries it: its id, whether it falls, the joint it lies on (0 while falling), its point
    and velocity (m, m/s: the joint's frame, or the model's while falling) and radius (m)."""

    id: int
    falling: bool
    joint: int
    point: Sequence[float]
    radius: float
    velocity: Sequence[float]


class Dent(NamedTuple):
    """A dent as a row carries it: the joint it is on, its point (m, the joint's frame), radius and depth (m; below 0
    it bulges), whether a press or a grab holds it in this tick (else it is coming back), and its slot of ``Dents``
    (what tells one dent from another: a press keeps its slot while the joint it is on may change)."""

    joint: int
    point: Sequence[float]
    radius: float
    depth: float
    pressed: bool
    slot: int


class Pale(NamedTuple):
    """A pale spot as a row carries it (``JointBlood``): its slot, how much of its blood is out (1: all; below 0, more
    than at rest), the joint it is on, its point (m, the joint's frame) and radius (m)."""

    slot: int
    drained: float
    joint: int
    point: Sequence[float]
    radius: float


class Jiggle(NamedTuple):
    """The joints whose flesh sways (``JointFlesh.jiggle``) as a row carries them: the joints (g) and how far the flesh
    of each stands off where its bone holds it (g × 3; m, the model's frame)."""

    joints: Sequence[int] | np.ndarray = ()
    shift: Sequence[Sequence[float]] | np.ndarray = ()


JointValues =Sequence[float] | np.ndarray  # a value for each joint: the node passes its copy of the world's column,
# so a row's values are not turned into Python's floats and back to an array


class Surface(NamedTuple):
    """What a row carries beside its pose: expression weights (0..1), each joint's water (film and soak, 0..1; none:
    dry), dents, drops, pale spots, each joint's flush (0..1; none: no joint flushes) and fold (metres; none: no joint
    folds)."""

    expressions: Sequence[float] = ()
    film: JointValues = ()
    soak: JointValues = ()
    dents: Sequence[Dent] = ()
    drops: Sequence[Drop] = ()
    pale: Sequence[Pale] = ()
    flush: JointValues = ()
    fold: JointValues = ()
    jiggle: Jiggle = Jiggle()


def _steps(value: float, per: float, low: int, high: int) -> int:
    return int(min(max(round(float(value) * per), low), high))


def _units(values: JointValues) -> bytes:
    """Values of 0..1 as u8 in steps of 1/255, all at once: the bytes ``_steps(w, 255, 0, 255)`` gives each (rounded
    half to even, out of range to the nearer end). A row sends one for each joint (water, flush), so not one call a
    value."""
    if len(values) == 0:
        return b""
    return np.clip(np.rint(np.asarray(values, dtype=np.float64) * 255), 0, 255).astype(np.uint8).tobytes()


def surface_bytes(surface: Surface) -> bytes:
    """A row's surface (after its joints), padded to a multiple of 8 bytes."""
    if len(surface.film) != len(surface.soak):
        raise ValueError("a surface has as many joints' soak as film")
    parts = [SURFACE.pack(len(surface.expressions), len(surface.dents), len(surface.film), len(surface.drops),
                          len(surface.pale), len(surface.flush), len(surface.fold), len(surface.jiggle.joints)),
             _units(surface.expressions), _units(surface.film), _units(surface.soak), _units(surface.flush),
             _units(np.asarray(surface.fold, dtype=np.float64) / (255 * FOLD_STEP))]
    for dent in surface.dents:
        x, y, z = (_steps(v, 1000, -32768, 32767) for v in dent.point)
        parts.append(DENT_ROW.pack(dent.joint, x, y, z, _steps(dent.radius, 1000, 0, 65535),
                                   _steps(dent.depth, 10000, -32768, 32767), int(dent.pressed), dent.slot))
    for drop in surface.drops:
        x, y, z = (_steps(v, 10000, -32768, 32767) for v in drop.point)
        vx, vy, vz = (_steps(v, 1000, -32768, 32767) for v in drop.velocity)
        parts.append(DROP_ROW.pack(drop.id & 0xFF, int(drop.falling), drop.joint, x, y, z,
                                   _steps(drop.radius, 100000, 0, 65535), vx, vy, vz))
    for spot in surface.pale:
        x, y, z = (_steps(v, 1000, -32768, 32767) for v in spot.point)
        parts.append(PALE_ROW.pack(spot.slot & 0xFF, _steps(spot.drained, 127, -127, 127), spot.joint, x, y, z,
                                   _steps(spot.radius, 1000, 0, 65535)))
    if len(surface.jiggle.joints):  # all at once: the bytes JIGGLE_ROW.pack of each, its steps as _steps rounds them
        rows = np.zeros(len(surface.jiggle.joints), dtype=JIGGLE_DTYPE)
        rows["joint"] = surface.jiggle.joints
        rows["shift"] = np.clip(np.rint(np.asarray(surface.jiggle.shift, dtype=np.float64) * (1 / JIGGLE_STEP)),
                                -127, 127)
        parts.append(rows.tobytes())
    out = b"".join(parts)
    return out + bytes(-len(out) % 8)


def pose_bundle(tick: int, now: float, ids, models, poses, surfaces: Sequence[Surface] | None = None,
                roots: Sequence[Sequence[float]] | None = None) -> bytes:
    """The bundle of one tick: ``poses`` holds, for each id, its joints' rotations (count × 4); ``surfaces`` its
    surface (none: no expressions, dry, no dents); ``roots`` its root joints' offset (metres; none: 0)."""
    parts = [HEAD.pack(tick & 0xFFFFFFFF, FORMAT, len(ids), now)]
    for i, (entity, model, pose) in enumerate(zip(ids, models, poses)):
        parts.append(ROW.pack(int(entity) & 0xFFFFFFFF, int(model), len(pose)))
        x, y, z = (float(v) for v in (roots[i] if roots is not None else (0.0, 0.0, 0.0)))
        parts.append(ROOT.pack(x, y, z, 0))
        parts.append(quantize(pose).tobytes())
        parts.append(surface_bytes(surfaces[i] if surfaces is not None else Surface()))
    return b"".join(parts)


class PoseBundleNode(SystemNode):
    """Send the poses of the Articulated entities (JointPose) as one bundle, every publish step"""

    NODE_TYPE = "PoseBundle"
    PHASES = (PHASE_PUBLISH,)
    COMPONENTS: ClassVar[dict] = {"Articulated": ARTICULATED, "JointPose": JOINT_POSE}

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        outputs = {"bundle": "u8: the poses of this tick (static/nge-pose.js reads it)",
                   "step": doc.outputs["step"] + " (after the bundle)"}
        return NodeDoc(description=doc.description, category=doc.category, inputs=doc.inputs, outputs=outputs)

    def __init__(self, name: str):
        super().__init__(name)
        self._forms: dict[str, tuple[object, bool]] = {}  # type -> (the world's form it was read for, in the form)
        self._bundle = StaticTypeOutputPort("bundle", [name_to_port_value_type("u8")])
        add_node_output_port(self, self._bundle)
        self.outputs["step"] = self.outputs.pop("step")  # the bundle first, then the step

    def run(self, world: World, ctx: Context) -> None:
        rows = world.view("Articulated", "JointPose")
        if len(rows) == 0:
            return
        counts = world.col("JointPose", "count")[rows].astype(np.int64)
        rot = world.col("JointPose", "rot")
        poses = [rot[row, :count] for row, count in zip(rows.tolist(), counts.tolist())]
        bundle = pose_bundle(self.step.tick, self.step.now, world.ids(rows).tolist(),
                             world.col("Articulated", "model")[rows].tolist(), poses,
                             [self._surface(world, row) for row in rows.tolist()],
                             world.col("JointPose", "root")[rows].tolist())
        self._bundle.dispatch([np.frombuffer(bundle, dtype=np.uint8)])

    def _readable(self, world: World, name: str, spec: dict) -> bool:
        """Whether the world has the type ``name`` in the form ``spec`` (another form: a warning, once)."""
        t = world.types.get(name)
        if t is None:
            return False
        seen = self._forms.get(name)
        if seen is not None and seen[0] is t.form:
            return seen[1]
        same = _schema.same(t.form, _schema.normalize(spec))
        self._forms[name] = (t.form, same)
        if not same:
            self._warn_once(f"form {name}", "the world's %s is in another form: it is not sent", name)
            return False
        return True

    def _surface(self, world: World, row: int) -> Surface:
        expressions: Sequence[float] = ()
        if self._readable(world, "Expressions", EXPRESSIONS) and world.has("Expressions")[row]:
            expressions = world.col("Expressions", "weight")[row].tolist()
        film: JointValues = ()
        soak: JointValues = ()
        if self._readable(world, "JointWater", JOINT_WATER) and world.has("JointWater")[row]:
            n = int(world.col("JointPose", "count")[row])
            film_of, soak_of = world.col("JointWater", "film")[row, :n], world.col("JointWater", "soak")[row, :n]
            if (film_of > 0.0).any() or (soak_of > 0.0).any():  # dry: none sent
                film, soak = film_of.astype(np.float64), soak_of.astype(np.float64)
        dents: list[Dent] = []
        if self._readable(world, "Dents", DENTS) and world.has("Dents")[row]:
            joint, point = world.col("Dents", "joint")[row], world.col("Dents", "point")[row]
            radius, depth = world.col("Dents", "radius")[row], world.col("Dents", "depth")[row]
            pressed = world.col("Dents", "pressed")[row]
            dents = [Dent(int(joint[k]), point[k].tolist(), float(radius[k]), float(depth[k]), bool(pressed[k]), k)
                     for k in range(len(joint)) if joint[k] >= 0]
        drops: list[Drop] = []
        if self._readable(world, "WaterDrops", WATER_DROPS) and world.has("WaterDrops")[row]:
            joint = world.col("WaterDrops", "joint")[row]
            live = np.flatnonzero(joint != -1)
            if len(live):
                at, vel = world.col("WaterDrops", "at")[row], world.col("WaterDrops", "vel")[row]
                size, ids = world.col("WaterDrops", "size")[row], world.col("WaterDrops", "id")[row]
                drops = [Drop(int(ids[k]), bool(joint[k] == FALLING), max(int(joint[k]), 0), at[k].tolist(),
                              float(size[k]), vel[k].tolist()) for k in live.tolist()]
        pale: list[Pale] = []
        flush: JointValues = ()
        if self._readable(world, "JointBlood", JOINT_BLOOD) and world.has("JointBlood")[row]:
            joint, point = world.col("JointBlood", "joint")[row], world.col("JointBlood", "point")[row]
            drained, radius = world.col("JointBlood", "drained")[row], world.col("JointBlood", "radius")[row]
            pale = [Pale(k, float(drained[k]), int(joint[k]), point[k].tolist(), float(radius[k]))
                    for k in range(len(joint)) if joint[k] >= 0]
            n = int(world.col("JointPose", "count")[row])
            flush_of = world.col("JointBlood", "flush")[row, :n]
            if (flush_of > 0.0).any():  # none flushes: none sent
                flush = flush_of.astype(np.float64)
        fold: JointValues = ()
        jiggle = Jiggle()
        if self._readable(world, "JointFlesh", JOINT_FLESH) and world.has("JointFlesh")[row]:
            n = int(world.col("JointPose", "count")[row])
            fold_of = world.col("JointFlesh", "fold")[row, :n]
            if (fold_of >= 0.5 * FOLD_STEP).any():  # none folds a step: none sent
                fold = fold_of.astype(np.float64)
            jiggle_of = world.col("JointFlesh", "jiggle")[row, :n]
            swaying = np.flatnonzero((np.abs(jiggle_of) >= 0.5 * JIGGLE_STEP).any(axis=1))  # a step or more
            if len(swaying):
                jiggle = Jiggle(swaying, jiggle_of[swaying].astype(np.float64))
        return Surface(expressions, film, soak, dents, drops, pale, flush, fold, jiggle)
