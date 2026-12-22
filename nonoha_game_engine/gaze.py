"""Where an Articulated entity looks: ``Gaze`` (update, before ``Articulation``).

An entity with ``Gaze`` turns its neck, head and eyes toward a viewer (an entity of ``touch.ViewersSystem``): the one
whose number is ``viewer``, or the nearest viewer when it is -1. ``weight`` (0..1) is how far it turns. The turns are
written to ``JointTurns``: a turn of each joint relative to its rest rotation, which ``Articulation`` puts on top of the
joint's target (after a clip's), so a clip and a gaze move the same head in the one solver.

Neck and head: the line from between the eyes (the joints of the VRM humanoid bones ``leftEye`` and ``rightEye``, else
the ``head``) to the viewer's eye is read in the frame of the joint above the neck, its turn of the tick before taken
off, as a yaw and a pitch. The head turns that much, at most ``yaw`` and ``pitch`` degrees; the neck takes the part
``neck`` of it and the head the rest. A model without a neck turns its head alone.

Eyes: the line is read again in the head's frame of the tick before, and each eye turns by the model's look-at range
maps (VRM 1.0 ``lookAt`` of type ``bone``; VRM 0.x ``firstPerson`` with ``lookAtTypeName`` ``Bone``): an angle up to
``inputMaxValue`` (``xRange``) degrees turns the eye up to ``outputScale`` (``yRange``) degrees, by the map of its side
(inner, outer, up, down). A model whose look-at is not of bones does not turn its eyes here.

The joints' places are those ``Articulation`` wrote in ``JointCapsules`` after the tick before. A model faces +Z (VRM 1.0
and glTF) or -Z (VRM 0.x); its left is +X when it faces +Z.

Types:

| Type | Declared by | Fields |
| --- | --- | --- |
| ``Gaze`` | Gaze (persist) | ``viewer`` i32 (a viewer's number; -1: the nearest viewer), ``weight`` f32 (0..1, default 1) |
| ``JointTurns`` | Gaze (given to every entity with ``Gaze``) | ``rot`` f32[MAX_JOINTS, 4]: a turn of each joint relative to its rest rotation (zeros: none) |
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from nonoha_core.data_type import PropertyDataType

from . import datafiles
from .articulation import (
    ARTICULATED,
    JOINT_CAPSULES,
    MAX_JOINTS,
    model_to_rest,
    quat_mul,
    quat_rotate,
)
from .ecs import World
from .skeleton import MODEL_SUFFIXES, JointTable, joint_table, read_gltf
from .step import PHASE_UPDATE
from .system_node import SystemNode
from .systems import Context
from .touch import VIEWER_TYPE

GAZE = {"persist": True, "fields": {"viewer": {"dtype": "i32", "default": -1},
                                    "weight": {"dtype": "f32", "default": 1.0}}}
JOINT_TURNS = {"fields": {"rot": {"dtype": "f32", "shape": [MAX_JOINTS, 4]}}}
CONJUGATE = np.array([-1.0, -1.0, -1.0, 1.0])


@dataclass(frozen=True)
class RangeMap:
    """Degrees of an eye's turn for an angle to what it looks at: linear up to ``input_max``, then held."""

    input_max: float
    output_scale: float

    def __call__(self, degrees: float) -> float:
        return math.copysign(min(abs(degrees), self.input_max) / self.input_max * self.output_scale, degrees)


@dataclass(frozen=True)
class LookAt:
    inner: RangeMap
    outer: RangeMap
    down: RangeMap
    up: RangeMap


def look_at(doc: dict) -> LookAt | None:
    """The eye range maps of a VRM (1.0 or 0.x) whose look-at turns bones; None for another look-at or a plain glTF."""
    extensions = doc.get("extensions") or {}
    if "VRMC_vrm" in extensions:
        found = extensions["VRMC_vrm"].get("lookAt") or {}
        if found.get("type", "bone") != "bone":
            return None
        keys, size, scale = ("rangeMapHorizontalInner", "rangeMapHorizontalOuter", "rangeMapVerticalDown",
                             "rangeMapVerticalUp"), "inputMaxValue", "outputScale"
    elif "VRM" in extensions:
        found = extensions["VRM"].get("firstPerson") or {}
        if found.get("lookAtTypeName", "Bone") != "Bone":
            return None
        keys, size, scale = ("lookAtHorizontalInner", "lookAtHorizontalOuter", "lookAtVerticalDown",
                             "lookAtVerticalUp"), "xRange", "yRange"
    else:
        return None
    maps = []
    for key in keys:
        entry = found.get(key) or {}
        input_max, output_scale = float(entry.get(size, 90.0)), float(entry.get(scale, 10.0))
        if not (input_max > 0 and output_scale >= 0):
            raise ValueError(f"the look-at map {key} must have an input above 0 and an output of 0 or more")
        maps.append(RangeMap(input_max, output_scale))
    return LookAt(*maps)


@dataclass(frozen=True)
class GazeRig:
    """The joints of a model that turn to look, and its rest rotations in the model's frame."""

    head: int
    neck: int  # -1: none
    base: int  # the joint the neck (or the head) hangs on; -1: none
    eyes: tuple[int, int]  # left, right; -1: none
    rest_world: np.ndarray  # joints × 4
    forward: float  # +1: the model faces +Z; -1: -Z
    look: LookAt | None

    @classmethod
    def of(cls, table: JointTable, doc: dict) -> GazeRig | None:
        """The rig of a model with a VRM humanoid ``head``; None without one."""
        bones = table.humanoid
        if "head" not in bones:
            return None
        rest = np.zeros((len(table), 4))
        for i, up in enumerate(table.parents):  # parents come first
            own = np.array(table.rotations[i], dtype=np.float64)
            rest[i] = own if up < 0 else quat_mul(rest[up], own)
        head, neck = bones["head"], bones.get("neck", -1)
        base = table.parents[neck if neck >= 0 else head]
        eyes = (bones.get("leftEye", -1), bones.get("rightEye", -1))
        forward = -1.0 if "VRM" in (doc.get("extensions") or {}) else 1.0
        return cls(head, neck, base, eyes, rest, forward, look_at(doc))


def turn(yaw: float, pitch: float, forward: float) -> np.ndarray:
    """The turn (x, y, z, w) in the model's frame that makes its forward look ``yaw`` degrees to its left and ``pitch``
    degrees up."""
    half_yaw, half_pitch = math.radians(yaw) / 2, -forward * math.radians(pitch) / 2
    return quat_mul(np.array([0.0, math.sin(half_yaw), 0.0, math.cos(half_yaw)]),
                    np.array([math.sin(half_pitch), 0.0, 0.0, math.cos(half_pitch)]))


def yaw_pitch(direction: np.ndarray, forward: float) -> tuple[float, float]:
    """Degrees to the left and up of ``direction`` from the forward of a model at rest."""
    x, y, z = (float(v) for v in direction)
    x, z = forward * x, forward * z
    return math.degrees(math.atan2(x, z)), math.degrees(math.atan2(y, math.hypot(x, z)))


class GazeSystem(SystemNode):
    """Turn the neck, head and eyes of the Articulated entities with Gaze toward a viewer"""

    NODE_TYPE = "Gaze"
    PHASES = (PHASE_UPDATE,)
    COMPONENTS: ClassVar[dict] = {"Gaze": GAZE, "JointTurns": JOINT_TURNS, "Articulated": ARTICULATED,
                                  "JointCapsules": JOINT_CAPSULES, "Viewer": VIEWER_TYPE, "LocalTransform": {},
                                  "LocalToWorld": {}}
    PROPERTIES: ClassVar[dict] = {
        "yaw": {"description": "Most degrees the head turns to the side", "data_type": "f64", "default_value": 60.0},
        "pitch": {"description": "Most degrees the head turns up or down", "data_type": "f64", "default_value": 30.0},
        "neck": {"description": "The part (0..1) of the head's turn the neck takes", "data_type": "f64",
                 "default_value": 0.4},
    }

    def __init__(self, name: str):
        super().__init__(name)
        self.yaw, self.pitch, self.neck = 60.0, 30.0, 0.4
        self._rigs: dict[tuple[int, int], GazeRig | None] = {}  # (world, model) -> its rig; None: it does not look
        self._read_at: tuple[int, int, int] = (0, 0, -1)  # the world, epoch and resources_rev the rigs were read at

    def set_properties(self, properties: dict[str, PropertyDataType]):
        yaw = float(properties.get("yaw", self.yaw))  # type: ignore[arg-type]  # a property of data_type f64
        pitch = float(properties.get("pitch", self.pitch))  # type: ignore[arg-type]  # data_type f64
        neck = float(properties.get("neck", self.neck))  # type: ignore[arg-type]  # data_type f64
        if not (0 <= yaw <= 180 and 0 <= pitch <= 90 and 0 <= neck <= 1):
            raise ValueError("yaw must be 0..180 degrees, pitch 0..90 and neck 0..1")
        self.yaw, self.pitch, self.neck = yaw, pitch, neck
        self.properties.update(properties)

    def _rig(self, ctx: Context, model: int) -> GazeRig | None:
        key = (ctx.world_id, model)
        if key in self._rigs:
            return self._rigs[key]
        rig = None
        defs = ctx.resources.get("model_defs", [])
        if 0 <= model < len(defs) and ctx.data_dir is not None:
            try:
                doc = read_gltf(Path(datafiles.resolve(ctx.data_dir, defs[model]["file"], MODEL_SUFFIXES)))
                rig = GazeRig.of(joint_table(doc), doc)
                if rig is None:
                    self._warn_once(f"model {model}", "model %d has no VRM humanoid head: it does not look", model)
            except (OSError, ValueError, KeyError) as e:
                self._warn_once(f"model {model}", "model %d does not look: %s", model, e)
        self._rigs[key] = rig
        return rig

    def run(self, world: World, ctx: Context) -> None:
        at = (ctx.world_id, ctx.epoch, ctx.resources_rev)
        if at != self._read_at:
            self._read_at = at
            self._rigs.clear()
        stale = world.ids(world.view("JointTurns", exclude=("Gaze",)))
        if len(stale):
            world.remove(stale, "JointTurns")
        rows = world.view("Gaze", "Articulated", "JointCapsules", "LocalToWorld")
        lacking = world.ids(rows)[~world.has("JointTurns")[rows]]
        if len(lacking):
            world.add(lacking, "JointTurns")
        turns = world.col("JointTurns", "rot")
        seen = world.view("Viewer", "LocalTransform")
        numbers = world.col("Viewer", "number")[seen].tolist()
        eyes_of = world.col("LocalTransform", "pos")[seen].astype(np.float64)
        for row in rows.tolist():
            turns[row] = 0.0
            weight = min(max(float(world.col("Gaze", "weight")[row]), 0.0), 1.0)
            n = int(world.col("JointCapsules", "count")[row])
            rig = self._rig(ctx, int(world.col("Articulated", "model")[row])) if n else None
            if rig is None or weight <= 0.0 or not numbers or max(rig.head, *rig.eyes) >= n:
                continue
            self._look(world, row, rig, weight, numbers, eyes_of, turns)

    def _look(self, world: World, row: int, rig: GazeRig, weight: float, numbers: list[int], eyes_of: np.ndarray,
              turns: np.ndarray) -> None:
        """Write the turns of one entity toward its viewer (when it has one)."""
        pos = world.col("LocalToWorld", "pos")[row].astype(np.float64)
        rot = world.col("LocalToWorld", "rot")[row].astype(np.float64)
        scale = max(float(world.col("LocalToWorld", "scale")[row, 0]), 1e-9)  # a uniform scale
        a = world.col("JointCapsules", "a")[row].astype(np.float64)
        r = world.col("JointCapsules", "rot")[row].astype(np.float64)
        eyes = [j for j in rig.eyes if j >= 0]
        start = a[eyes].mean(axis=0) if eyes else a[rig.head]
        wanted = int(world.col("Gaze", "viewer")[row])
        if wanted >= 0:
            if wanted not in numbers:
                return
            target = eyes_of[numbers.index(wanted)]
        else:
            from_eyes = pos + quat_rotate(rot, start * scale)
            target = eyes_of[int(np.argmin(np.linalg.norm(eyes_of - from_eyes, axis=1)))]
        line = quat_rotate(rot * CONJUGATE, target - pos) / scale - start
        if np.linalg.norm(line) < 1e-6:
            return
        base = quat_mul(r[rig.base], rig.rest_world[rig.base] * CONJUGATE) if rig.base >= 0 else np.array([0, 0, 0, 1.0])
        yaw, pitch = yaw_pitch(quat_rotate(base * CONJUGATE, line), rig.forward)
        yaw = min(max(weight * yaw, -self.yaw), self.yaw)
        pitch = min(max(weight * pitch, -self.pitch), self.pitch)
        shares = [(rig.neck, self.neck), (rig.head, 1.0 - self.neck)] if rig.neck >= 0 else [(rig.head, 1.0)]
        for joint, part in shares:
            turns[row, joint] = model_to_rest(rig.rest_world[joint], turn(part * yaw, part * pitch, rig.forward))
        if rig.look is None:
            return
        head = quat_mul(r[rig.head], rig.rest_world[rig.head] * CONJUGATE)
        side, up = yaw_pitch(quat_rotate(head * CONJUGATE, line), rig.forward)
        side, up = weight * side, weight * up
        pitch_eye = (rig.look.up if up > 0 else rig.look.down)(up)
        for joint, left in zip(rig.eyes, (True, False), strict=True):
            if joint < 0:
                continue
            outward = side > 0 if left else side < 0
            yaw_eye = (rig.look.outer if outward else rig.look.inner)(side)
            turns[row, joint] = model_to_rest(rig.rest_world[joint], turn(yaw_eye, pitch_eye, rig.forward))
