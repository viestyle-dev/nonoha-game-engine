"""The people who look at a world, and what they touch: ``Viewers`` and ``RayHit`` (update).

``Viewers`` takes, on its input ``viewer`` (f32[12], one row per viewer), what a page sends of the person in front of
it: the viewer's number, the eye's position, whether a finger presses, and the line under the finger (``VIEWER``,
in the world's frame: the root the page draws the world under). Each viewer is an entity with ``Viewer`` and
``LocalTransform`` at the eye, and ``Renderable`` of the kind named by the property ``kind`` (with ``Params``, so it is
a row of the scene) when the resource table has it (so a page can show where the viewers are). A viewer that sends nothing for ``timeout`` seconds is taken out.

``RayHit`` tests the line of each pressing viewer against the capsules of the ``Articulated`` entities
(``JointCapsules``, written by ``Articulation`` after its tick, so the test is on the pose of the tick before: each
joint's touch body, fitted to the model's skin where the joint has skin), as wide as their radius and ``reach`` (0: the
skin), and only the joints the model's entry lets be touched. The nearest capsule along
the line is the viewer's contact: it is written to the entity's ``Contacts`` and pushes the joint's body with ``push``
newtons along the line, at the point hit (``JointForces`` with ``at``), so ``Articulation`` moves the body and dents
the surface there in the same solver.

Types:

| Type | Declared by | Fields |
| --- | --- | --- |
| ``Viewer`` | Viewers | ``number`` u16, ``touch`` u8 (1: a finger presses), ``origin``, ``dir`` f32[3] (the line, world frame), ``seen`` f64 (world seconds) |
| ``Contacts`` | RayHit (given to every Articulated entity) | ``joint`` i16[MAX_FORCES] (-1: none), ``point`` f32[MAX_FORCES, 3] (model frame), ``viewer`` u16[MAX_FORCES], ``since`` f32[MAX_FORCES] (world seconds the touch began) |
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort

from .articulation import (
    ARTICULATED,
    DENTS,
    JOINT_CAPSULES,
    JOINT_FORCES,
    MAX_FORCES,
    quat_rotate,
)
from .ecs import World
from .step import PHASE_UPDATE
from .system_node import SystemNode
from .systems import Context

# a row of the input ``viewer``: where each value is
VIEWER = {"number": 0, "eye": slice(1, 4), "touch": 4, "origin": slice(5, 8), "dir": slice(8, 11)}
VIEWER_VALUES = 12  # the last value is kept for later use
VIEWER_TYPE = {"fields": {"number": {"dtype": "u16"}, "touch": {"dtype": "u8"},
                          "origin": {"dtype": "f32", "shape": [3]}, "dir": {"dtype": "f32", "shape": [3]},
                          "seen": {"dtype": "f64"}}}
CONTACTS = {"fields": {"joint": {"dtype": "i16", "shape": [MAX_FORCES], "default": [-1] * MAX_FORCES},
                       "point": {"dtype": "f32", "shape": [MAX_FORCES, 3]},
                       "viewer": {"dtype": "u16", "shape": [MAX_FORCES]},
                       "since": {"dtype": "f32", "shape": [MAX_FORCES]}}}
FAR = 100.0  # metres: how far a line reaches


class ViewersSystem(SystemNode):
    """Keep one entity per viewer of the pages: the eye's place and the line under a pressing finger"""

    NODE_TYPE = "Viewers"
    PHASES = (PHASE_UPDATE,)
    COMPONENTS: ClassVar[dict] = {"Viewer": VIEWER_TYPE, "LocalTransform": {}, "Renderable": {}, "Params": {}}
    PROPERTIES: ClassVar[dict] = {
        "kind": {"description": "The kind (of the resource table's kinds) viewers are drawn as; empty: not drawn",
                 "data_type": "str", "default_value": "viewer"},
        "timeout": {"description": "Seconds without a value before a viewer is taken out", "data_type": "f64",
                    "default_value": 2.0},
    }

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        inputs = {**doc.inputs, "viewer": "f32[12]: number, eye x y z, touch (1: pressed), line origin x y z, "
                                          "line direction x y z, 0 (the world's frame)"}
        return NodeDoc(description=doc.description, category=doc.category, inputs=inputs, outputs=doc.outputs)

    def __init__(self, name: str):
        super().__init__(name)
        self.kind = "viewer"
        self.timeout = 2.0
        self._fresh: dict[int, np.ndarray] = {}  # number -> its newest row, not yet written to the world
        port = StaticTypeInputPort("viewer", [name_to_port_value_type(f"f32[{VIEWER_VALUES}]")])
        port.subscribe(id(self), self._on_viewer)
        self.inputs["viewer"] = port

    def set_properties(self, properties: dict[str, PropertyDataType]):
        timeout = float(properties.get("timeout", self.timeout))  # type: ignore[arg-type]  # data_type f64
        if not timeout > 0:
            raise ValueError("timeout must be above 0 seconds")
        self.kind, self.timeout = str(properties.get("kind", self.kind)), timeout
        self.properties.update(properties)

    def _on_viewer(self, values: list[PortValue]):
        if values:
            for row in np.asarray(values[0], dtype=np.float32).reshape(-1, VIEWER_VALUES):
                self._fresh[int(row[VIEWER["number"]])] = row.copy()

    def run(self, world: World, ctx: Context) -> None:
        rows = world.view("Viewer")
        ids, numbers = world.ids(rows), world.col("Viewer", "number")[rows]
        by_number = dict(zip(numbers.tolist(), ids.tolist()))
        kinds = ctx.resources.get("kinds", [])
        kind = kinds.index(self.kind) if self.kind in kinds else None
        if self.kind and kind is None:
            self._warn_once("kind", "the resource table has no kind %r: the viewers are not drawn", self.kind)
        fresh, self._fresh = self._fresh, {}
        for number, value in fresh.items():
            entity = by_number.get(number)
            if entity is None:
                entity = by_number[number] = int(world.create())
                world.add(entity, "LocalTransform")
                if kind is not None:
                    world.add(entity, "Renderable", kind=kind)
                    world.add(entity, "Params")
            world.add(entity, "Viewer", number=number, touch=int(value[VIEWER["touch"]] > 0.5),
                      origin=value[VIEWER["origin"]], dir=value[VIEWER["dir"]], seen=ctx.now)
            world.col("LocalTransform", "pos")[world.indices(entity)] = value[VIEWER["eye"]]
        rows = world.view("Viewer")
        gone = world.ids(rows)[ctx.now - world.col("Viewer", "seen")[rows] > self.timeout]
        if len(gone):
            world.destroy(gone)


def line_capsules(origin: np.ndarray, direction: np.ndarray, a: np.ndarray, b: np.ndarray,
                  radius: np.ndarray) -> np.ndarray:
    """How far along the line (``origin``, unit ``direction``) it enters each capsule (a, b: n × 3, radius: n); inf
    where it misses, or the capsule is behind it."""
    v, w = b - a, origin - a
    c, bb = np.einsum("ij,ij->i", v, v), v @ direction
    d, e = w @ direction, np.einsum("ij,ij->i", v, w)
    den = np.maximum(c - bb * bb, 1e-12)  # |direction| = 1
    s = np.where(c - bb * bb > 1e-12, (bb * e - c * d) / den, 0.0)
    s = np.clip(s, 0.0, FAR)
    t = np.clip(np.where(c > 1e-12, (s * bb + e) / np.maximum(c, 1e-12), 0.0), 0.0, 1.0)
    s = np.clip(t * bb - d, 0.0, FAR)  # the nearest point of the line to the point of the segment
    gap = np.linalg.norm(origin + s[:, None] * direction - (a + t[:, None] * v), axis=1)
    inside = gap <= radius
    enter = s - np.sqrt(np.maximum(radius**2 - gap**2, 0.0))
    return np.where(inside & (s > 0.0), np.maximum(enter, 0.0), np.inf)


class RayHitSystem(SystemNode):
    """Touch the Articulated entities with the lines of the pressing viewers: contacts and a push at the point hit"""

    NODE_TYPE = "RayHit"
    PHASES = (PHASE_UPDATE,)
    COMPONENTS: ClassVar[dict] = {"Viewer": VIEWER_TYPE, "Articulated": ARTICULATED, "JointCapsules": JOINT_CAPSULES,
                                  "JointForces": JOINT_FORCES, "Dents": DENTS, "Contacts": CONTACTS,
                                  "LocalToWorld": {}}
    PROPERTIES: ClassVar[dict] = {
        "push": {"description": "Newtons a touch pushes along its line", "data_type": "f64", "default_value": 12.0},
        "reach": {"description": "Metres added to each capsule's radius for touching (0: the skin)",
                  "data_type": "f64", "default_value": 0.0},
    }

    def __init__(self, name: str):
        super().__init__(name)
        self.push = 12.0
        self.reach = 0.0

    def set_properties(self, properties: dict[str, PropertyDataType]):
        push = float(properties.get("push", self.push))  # type: ignore[arg-type]  # data_type f64
        reach = float(properties.get("reach", self.reach))  # type: ignore[arg-type]  # data_type f64
        if not (push >= 0 and reach >= 0):
            raise ValueError("push and reach must be 0 or more")
        self.push, self.reach = push, reach
        self.properties.update(properties)

    def run(self, world: World, ctx: Context) -> None:
        bodies = world.view("Articulated", "JointCapsules", "LocalToWorld")
        ids = world.ids(bodies)
        lacking = ids[~world.has("Contacts")[bodies]]
        if len(lacking):
            world.add(lacking, "Contacts")
        joint, point = world.col("Contacts", "joint"), world.col("Contacts", "point")
        viewer, since = world.col("Contacts", "viewer"), world.col("Contacts", "since")
        before = {(int(row), int(viewer[row, k])): float(since[row, k])
                  for row in bodies.tolist() for k in range(MAX_FORCES) if joint[row, k] >= 0}
        joint[bodies] = -1
        touching = world.view("Viewer")
        touching = touching[world.col("Viewer", "touch")[touching] > 0]
        touching = touching[np.argsort(world.col("Viewer", "number")[touching], kind="stable")]
        filled = dict.fromkeys(bodies.tolist(), 0)
        for v in touching.tolist():
            hit = self._nearest(world, bodies, world.col("Viewer", "origin")[v].astype(np.float64),
                                world.col("Viewer", "dir")[v].astype(np.float64))
            if hit is None:
                continue
            row, j, at, along = hit
            k = filled[row]
            if k >= MAX_FORCES:
                continue
            filled[row] = k + 1
            number = int(world.col("Viewer", "number")[v])
            joint[row, k], point[row, k], viewer[row, k] = j, at, number
            since[row, k] = before.get((row, number), ctx.now)
            self._push(world, int(world.ids(np.array([row]))[0]), j, at, along * self.push)

    def _nearest(self, world: World, bodies: np.ndarray, origin: np.ndarray, direction: np.ndarray):
        """(row, joint, point and direction in the model's frame) of the capsule the line enters first, or None."""
        size = float(np.linalg.norm(direction))
        if size < 1e-9:
            return None
        best, found = np.inf, None
        pos, rot = world.col("LocalToWorld", "pos"), world.col("LocalToWorld", "rot")
        scale = world.col("LocalToWorld", "scale")
        a, turn, tip = world.col("JointCapsules", "a"), world.col("JointCapsules", "rot"), world.col("JointCapsules", "tip")
        radius, touch = world.col("JointCapsules", "radius"), world.col("JointCapsules", "touch")
        count = world.col("JointCapsules", "count")
        for row in bodies.tolist():
            n = int(count[row])
            if n == 0:
                continue
            inverse = rot[row].astype(np.float64) * np.array([-1.0, -1.0, -1.0, 1.0])
            s = max(float(scale[row, 0]), 1e-9)  # a uniform scale
            o = quat_rotate(inverse, origin - pos[row]) / s
            d = quat_rotate(inverse, direction / size)
            reach = np.where(touch[row, :n] > 0, radius[row, :n] + self.reach / s, -1.0)
            start = a[row, :n].astype(np.float64)
            end = start + quat_rotate(turn[row, :n].astype(np.float64), tip[row, :n].astype(np.float64))
            enter = line_capsules(o, d, start, end, reach)
            j = int(np.argmin(enter))
            if enter[j] * s < best:
                best, found = enter[j] * s, (row, j, o + enter[j] * d, d)
        return found

    @staticmethod
    def _push(world: World, entity: int, joint: int, at: np.ndarray, force: np.ndarray) -> None:
        """Add a force at a point to the entity's ``JointForces`` of this tick, in a slot no other force holds."""
        row = int(world.indices(entity)[0])
        if world.has("JointForces")[row]:
            joints = world.col("JointForces", "joint")[row].copy()
            forces = world.col("JointForces", "force")[row].copy()
            ats, points = world.col("JointForces", "at")[row].copy(), world.col("JointForces", "point")[row].copy()
        else:
            joints, forces = np.full(MAX_FORCES, -1), np.zeros((MAX_FORCES, 3))
            ats, points = np.zeros(MAX_FORCES), np.zeros((MAX_FORCES, 3))
        free = np.flatnonzero(joints < 0)
        if not len(free):
            return
        k = int(free[0])
        joints[k], forces[k], ats[k], points[k] = joint, force, 1, at
        world.add(entity, "JointForces", joint=joints, force=forces, at=ats, point=points)
