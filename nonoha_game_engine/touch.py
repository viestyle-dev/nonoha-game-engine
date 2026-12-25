"""The people who look at a world, and what they touch: ``Viewers`` and ``RayHit`` (update).

``Viewers`` takes, on its input ``viewer`` (f32[12], one row per viewer), what a page sends of the person in front of
it: the viewer's number, the eye's position, whether a finger presses or grabs, and the line under the finger
(``VIEWER``, in the world's frame: the root the page draws the world under). Each viewer is an entity with ``Viewer`` and
``LocalTransform`` at the eye, and ``Renderable`` of the kind named by the property ``kind`` (with ``Params``, so it is
a row of the scene) when the resource table has it (so a page can show where the viewers are). A viewer that sends nothing for ``timeout`` seconds is taken out.

``RayHit`` tests the line of each pressing viewer against the capsules of the ``Articulated`` entities
(``JointCapsules``, written by ``Articulation`` after its tick, so the test is on the pose of the tick before: each
joint's touch body, fitted to the model's skin where the joint has skin), as wide as their radius and ``reach`` (0: the
skin), and only the joints the model's entry lets be touched (a line that passes through one of the others before
does not touch what is behind it). The nearest capsule along
the line is the viewer's contact: it is written to the entity's ``Contacts`` and pushes the joint's body with ``push``
newtons along the line, at the point hit (``JointForces`` with ``at``), so ``Articulation`` moves the body and dents
the surface there in the same solver.

A pressing viewer keeps the point its press last touched (``ViewerPress``, the joint's frame) while it presses, also
when the line has left the body since (the press pushed it, or it moved on): a press is one touch until the finger is
lifted, its ``since`` kept where the line enters the same entity again. A grabbing viewer (``touch`` 2) holds, where
the grab begins, the point its press last touched (a press that goes on as a grab: on a moving hand, the line may have
left it in the long press) or else the point its line first enters
(``ViewerHold``: the joint, the point in the joint's frame and how far along the line it was); at each tick after, the finger is that far
along the line, wherever the line has gone, and ``RayHit`` writes it to the entity's ``JointGrabs`` (``Articulation``
turns the targets above the joint to bring the point there) and to its ``Contacts`` (the point where it is now), with
no push. A grab that begins off the bodies holds nothing until the finger is lifted; letting go (``touch`` 0 or 1)
ends it.

Types:

| Type | Declared by | Fields |
| --- | --- | --- |
| ``Viewer`` | Viewers | ``number`` u16, ``touch`` u8 (0: none, 1: a finger presses, 2: it grabs), ``origin``, ``dir`` f32[3] (the line, world frame), ``seen`` f64 (world seconds) |
| ``ViewerPress`` | RayHit (on a pressing viewer, from the tick its line first touches a body till it lets go or grabs) | ``entity`` u32 (the entity touched), ``joint`` i16 (-1: none), ``point`` f32[3] (the point the press last touched, metres in the joint's frame), ``since`` f32 (world seconds the press first touched it) |
| ``ViewerHold`` | RayHit (on a grabbing viewer, from the tick the grab begins) | ``entity`` u32 (the entity held), ``joint`` i16 (-1: the grab began off the bodies), ``point`` f32[3] (the point held, metres in the joint's frame), ``distance`` f32 (metres along the line, world frame) |
| ``Contacts`` | RayHit (given to every Articulated entity, with ``JointGrabs``) | ``joint`` i16[MAX_FORCES] (-1: none), ``point`` f32[MAX_FORCES, 3] (model frame), ``viewer`` u16[MAX_FORCES], ``since`` f32[MAX_FORCES] (world seconds the touch began) |
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort

from .articulation import (
    ARTICULATED,
    CONJUGATE,
    DENTS,
    JOINT_CAPSULES,
    JOINT_FORCES,
    JOINT_GRABS,
    MAX_FORCES,
    MAX_GRABS,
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
VIEWER_HOLD = {"fields": {"entity": {"dtype": "u32"}, "joint": {"dtype": "i16", "default": -1},
                          "point": {"dtype": "f32", "shape": [3]}, "distance": {"dtype": "f32"}}}
VIEWER_PRESS = {"fields": {"entity": {"dtype": "u32"}, "joint": {"dtype": "i16", "default": -1},
                           "point": {"dtype": "f32", "shape": [3]}, "since": {"dtype": "f32"}}}
FAR = 100.0  # metres: how far a line reaches
PRESS, GRAB = 1, 2  # a viewer's touch


class ViewersSystem(SystemNode):
    """Keep one entity per viewer of the pages: the eye's place and the line under a pressing or grabbing finger"""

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
        inputs = {**doc.inputs, "viewer": "f32[12]: number, eye x y z, touch (0: none, 1: pressed, 2: grabbing), "
                                          "line origin x y z, line direction x y z, 0 (the world's frame)"}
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
            touch = min(max(round(float(value[VIEWER["touch"]])), 0), GRAB)
            world.add(entity, "Viewer", number=number, touch=touch,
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
    return line_capsule_spans(origin, direction, a, b, radius)[0]


def line_capsule_spans(origin: np.ndarray, direction: np.ndarray, a: np.ndarray, b: np.ndarray,
                       radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far along the line (``origin``, unit ``direction``) it enters and leaves each capsule (a, b: n × 3,
    radius: n), about the line's nearest point to the capsule's segment; inf where it misses, or the capsule is
    behind it."""
    v, w = b - a, origin - a
    c, bb = np.einsum("ij,ij->i", v, v), v @ direction
    d, e = w @ direction, np.einsum("ij,ij->i", v, w)
    den = np.maximum(c - bb * bb, 1e-12)  # |direction| = 1
    s = np.where(c - bb * bb > 1e-12, (bb * e - c * d) / den, 0.0)
    s = np.clip(s, 0.0, FAR)
    t = np.clip(np.where(c > 1e-12, (s * bb + e) / np.maximum(c, 1e-12), 0.0), 0.0, 1.0)
    s = np.clip(t * bb - d, 0.0, FAR)  # the nearest point of the line to the point of the segment
    gap = np.linalg.norm(origin + s[:, None] * direction - (a + t[:, None] * v), axis=1)
    inside = (gap <= radius) & (s > 0.0)
    half = np.sqrt(np.maximum(radius**2 - gap**2, 0.0))
    return np.where(inside, np.maximum(s - half, 0.0), np.inf), np.where(inside, s + half, np.inf)


class RayHitSystem(SystemNode):
    """Touch the Articulated entities with the lines of the viewers: a pressing line is a contact and a push at the
    point hit, a grabbing one holds the point it first touches and draws it toward the finger"""

    NODE_TYPE = "RayHit"
    PHASES = (PHASE_UPDATE,)
    COMPONENTS: ClassVar[dict] = {"Viewer": VIEWER_TYPE, "ViewerPress": VIEWER_PRESS, "ViewerHold": VIEWER_HOLD,
                                  "Articulated": ARTICULATED,
                                  "JointCapsules": JOINT_CAPSULES, "JointForces": JOINT_FORCES, "Dents": DENTS,
                                  "JointGrabs": JOINT_GRABS, "Contacts": CONTACTS, "LocalToWorld": {}}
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
        for name in ("Contacts", "JointGrabs"):
            lacking = ids[~world.has(name)[bodies]]
            if len(lacking):
                world.add(lacking, name)
        joint, point = world.col("Contacts", "joint"), world.col("Contacts", "point")
        viewer, since = world.col("Contacts", "viewer"), world.col("Contacts", "since")
        before: dict[tuple[int, int], float] = {}  # (row, viewer) -> when its touch began
        touched: dict[int, tuple[int, int, np.ndarray]] = {}  # viewer -> the row, joint and point it touched
        for i, k in zip(*(n.tolist() for n in np.nonzero(joint[bodies] >= 0)), strict=True):
            row = int(bodies[i])
            number = int(viewer[row, k])
            before[(row, number)] = float(since[row, k])
            touched[number] = (row, int(joint[row, k]), point[row, k].astype(np.float64))
        joint[bodies] = -1
        world.col("JointGrabs", "joint")[bodies] = -1
        viewers = world.view("Viewer")
        touch = world.col("Viewer", "touch")[viewers]
        let_go = viewers[(touch != GRAB) & world.has("ViewerHold")[viewers]]
        if len(let_go):
            world.remove(world.ids(let_go), "ViewerHold")
        lifted = viewers[(touch == 0) & world.has("ViewerPress")[viewers]]
        if len(lifted):
            world.remove(world.ids(lifted), "ViewerPress")
        touching = viewers[touch > 0]
        if not len(touching):
            return
        touching = touching[np.argsort(world.col("Viewer", "number")[touching], kind="stable")]
        row_of = dict(zip(ids.tolist(), bodies.tolist()))
        filled = dict.fromkeys(bodies.tolist(), 0)
        grabs = dict.fromkeys(bodies.tolist(), 0)
        for v in touching.tolist():
            origin = world.col("Viewer", "origin")[v].astype(np.float64)
            direction = world.col("Viewer", "dir")[v].astype(np.float64)
            number = int(world.col("Viewer", "number")[v])
            press = self._press(world, v, row_of)
            if world.col("Viewer", "touch")[v] == GRAB:
                held = self._held(world, v, bodies, origin, direction, row_of, touched.get(number), press)
                if world.has("ViewerPress")[v]:
                    world.remove(world.ids(np.array([v])), "ViewerPress")  # a grab is the press's end
                if held is None or grabs[held[0]] >= MAX_GRABS or filled[held[0]] >= MAX_FORCES:
                    continue
                row, j, at, in_joint, finger = held
                slot = grabs[row]
                grabs[row] = slot + 1
                world.col("JointGrabs", "joint")[row, slot] = j
                world.col("JointGrabs", "point")[row, slot] = in_joint
                world.col("JointGrabs", "to")[row, slot] = finger
            else:
                hit = self._nearest(world, bodies, origin, direction)
                if hit is None or filled[hit[0]] >= MAX_FORCES:
                    continue
                row, j, at, along, _ = hit
                self._push(world, int(world.ids(np.array([row]))[0]), j, at, along * self.push)
            began = before.get((row, number))
            if began is None:  # the line enters the entity: the press's touch goes on if it touched it before
                began = press[3] if press is not None and press[0] == row else ctx.now
            if world.col("Viewer", "touch")[v] != GRAB:
                self._keep_press(world, v, row, j, at, began)
            k = filled[row]
            filled[row] = k + 1
            joint[row, k], point[row, k], viewer[row, k] = j, at, number
            since[row, k] = began

    @staticmethod
    def _press(world: World, v: int, row_of: dict[int, int]) -> tuple[int, int, np.ndarray, float] | None:
        """The point viewer ``v``'s press last touched: the entity's row, the joint, the point in the joint's frame and
        when the press first touched the entity (world seconds); None if it touched none, or the entity is gone."""
        if not world.has("ViewerPress")[v]:
            return None
        j = int(world.col("ViewerPress", "joint")[v])
        row = row_of.get(int(world.col("ViewerPress", "entity")[v]))
        if j < 0 or row is None:
            return None
        return (row, j, world.col("ViewerPress", "point")[v].astype(np.float64),
                float(world.col("ViewerPress", "since")[v]))

    @staticmethod
    def _keep_press(world: World, v: int, row: int, j: int, at: np.ndarray, began: float) -> None:
        """Keep on pressing viewer ``v`` the point it touches now: ``at`` (the model's frame) of joint ``j`` of the
        entity of ``row``, in the joint's frame."""
        a = world.col("JointCapsules", "a")[row, j].astype(np.float64)
        turn = world.col("JointCapsules", "rot")[row, j].astype(np.float64)
        values = {"entity": int(world.ids(np.array([row]))[0]), "joint": j,
                  "point": quat_rotate(turn * CONJUGATE, at - a), "since": began}
        viewer_id = int(world.ids(np.array([v]))[0])
        if world.has("ViewerPress")[v]:
            for name, value in values.items():
                world.col("ViewerPress", name)[v] = value
        else:
            world.add(viewer_id, "ViewerPress", **values)

    def _held(self, world: World, v: int, bodies: np.ndarray, origin: np.ndarray, direction: np.ndarray,
              row_of: dict[int, int], pressed: tuple[int, int, np.ndarray] | None,
              press: tuple[int, int, np.ndarray, float] | None
              ) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray] | None:
        """What grabbing viewer ``v`` holds: the entity's row, the joint, the point (where it is now, the model's
        frame; and in the joint's frame) and the finger (the model's frame); or None (it holds nothing). The hold is
        taken where the grab begins: the point the viewer pressed in the tick before (``pressed``: row, joint, point in
        the model's frame; a press pushes the body off its line), else the point its press last touched (``press``:
        row, joint, point in the joint's frame, since; the line left the body while it pressed), else the point its
        line enters first."""
        viewer_id = int(world.ids(np.array([v]))[0])
        if not world.has("ViewerHold")[v]:
            if pressed is None and press is not None:  # where the point it last pressed is now
                row, j, in_joint, _ = press
                a = world.col("JointCapsules", "a")[row, j].astype(np.float64)
                turn = world.col("JointCapsules", "rot")[row, j].astype(np.float64)
                pressed = row, j, a + quat_rotate(turn, in_joint)
            if pressed is not None:
                row, j, at = pressed
                size = max(float(np.linalg.norm(direction)), 1e-9)
                distance = max(float((self._to_world(world, row, at) - origin) @ direction) / size, 0.0)
            else:
                hit = self._nearest(world, bodies, origin, direction)
                if hit is None:
                    world.add(viewer_id, "ViewerHold")  # began off the bodies: holds nothing till the finger is lifted
                    return None
                row, j, at, _, distance = hit
            a = world.col("JointCapsules", "a")[row, j].astype(np.float64)
            turn = world.col("JointCapsules", "rot")[row, j].astype(np.float64)
            world.add(viewer_id, "ViewerHold", entity=int(world.ids(np.array([row]))[0]), joint=j,
                      point=quat_rotate(turn * CONJUGATE, at - a), distance=distance)
        j = int(world.col("ViewerHold", "joint")[v])
        entity = int(world.col("ViewerHold", "entity")[v])
        row = row_of.get(entity)
        if j < 0 or row is None:
            return None
        held = world.col("ViewerHold", "point")[v].astype(np.float64)
        size = max(float(np.linalg.norm(direction)), 1e-9)
        finger = origin + direction / size * float(world.col("ViewerHold", "distance")[v])
        a = world.col("JointCapsules", "a")[row, j].astype(np.float64)
        turn = world.col("JointCapsules", "rot")[row, j].astype(np.float64)
        return row, j, a + quat_rotate(turn, held), held, self._to_model(world, row, finger)

    @staticmethod
    def _to_world(world: World, row: int, at: np.ndarray) -> np.ndarray:
        """``at`` (the frame of the model of ``row``) in the world's frame."""
        rot = world.col("LocalToWorld", "rot")[row].astype(np.float64)
        s = float(world.col("LocalToWorld", "scale")[row, 0])
        return world.col("LocalToWorld", "pos")[row] + quat_rotate(rot, at * s)

    @staticmethod
    def _to_model(world: World, row: int, at: np.ndarray) -> np.ndarray:
        """``at`` (the world's frame) in the frame of the model of ``row`` (its ``LocalToWorld``, a uniform scale)."""
        rot = world.col("LocalToWorld", "rot")[row].astype(np.float64)
        s = max(float(world.col("LocalToWorld", "scale")[row, 0]), 1e-9)
        return quat_rotate(rot * CONJUGATE, at - world.col("LocalToWorld", "pos")[row]) / s

    def _nearest(self, world: World, bodies: np.ndarray, origin: np.ndarray, direction: np.ndarray):
        """(row, joint, point and direction in the model's frame, metres along the line in the world's frame) of the
        capsule the line enters first of the joints that may be touched, or None. A joint the model does not let be
        touched that the line passes through before it stops the line (what is behind a body is not touched through
        it); one the line is still in where it enters (two bodies that meet at a joint) does not."""
        size = float(np.linalg.norm(direction))
        if size < 1e-9:
            return None
        best, found, shield = np.inf, None, np.inf  # shield: where the line has left a joint not to be touched
        pos, rot = world.col("LocalToWorld", "pos"), world.col("LocalToWorld", "rot")
        scale = world.col("LocalToWorld", "scale")
        a, turn, tip = world.col("JointCapsules", "a"), world.col("JointCapsules", "rot"), world.col("JointCapsules", "tip")
        radius, touch = world.col("JointCapsules", "radius"), world.col("JointCapsules", "touch")
        count = world.col("JointCapsules", "count")
        for row in bodies.tolist():
            n = int(count[row])
            if n == 0:
                continue
            inverse = rot[row].astype(np.float64) * CONJUGATE
            s = max(float(scale[row, 0]), 1e-9)  # a uniform scale
            o = quat_rotate(inverse, origin - pos[row]) / s
            d = quat_rotate(inverse, direction / size)
            touchable = touch[row, :n] > 0
            reach = radius[row, :n] + np.where(touchable, self.reach / s, 0.0)
            start = a[row, :n].astype(np.float64)
            end = start + quat_rotate(turn[row, :n].astype(np.float64), tip[row, :n].astype(np.float64))
            enter, leave = line_capsule_spans(o, d, start, end, reach)
            shield = min(shield, float(np.where(touchable, np.inf, leave).min()) * s)
            enter = np.where(touchable, enter, np.inf)
            j = int(np.argmin(enter))
            if enter[j] * s < best:
                best, found = enter[j] * s, (row, j, o + enter[j] * d, d, enter[j] * s)
        return found if found is not None and shield > best else None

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
