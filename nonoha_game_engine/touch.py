"""The people who look at a world, and what they touch: ``Viewers`` and ``RayHit`` (update).

``Viewers`` takes, on its input ``viewer`` (f32[12], one row per viewer), what a page sends of the person in front of
it: the viewer's number, the eye's position, whether a finger presses or grabs, the line under the finger (``VIEWER``,
in the world's frame: the root the page draws the world under), and the world's time of what the viewer sees (the
poses its page draws, modulo ``VIEW_TIME_TURN``; its ``Viewer.lag`` is how far behind the world's time that is).
Each viewer is an entity with ``Viewer`` and ``LocalTransform`` at the eye, and ``Renderable`` of the kind named by the property ``kind`` (with ``Params``, so it is
a row of the scene) when the resource table has it (so a page can show where the viewers are). A viewer that sends nothing for ``timeout`` seconds is taken out.

``RayHit`` tests the line of each pressing viewer against the drawn skin of the ``Articulated`` entities
(``DrawnSkin``: the triangles of the model file's skinned meshes, each vertex drawn by the joints it follows as a
page skins it, on the joints' frames ``Articulation`` writes in ``JointCapsules`` after its tick): it touches the
first triangle it crosses, at the point it crosses it, and the joint the skin there follows most: a model is touched as
one body, wherever its skin is drawn, with no list of the parts that may be touched (what is behind is not touched
through it). A model without a drawn skin is touched on its capsules (``JointCapsules``: each joint's touch body,
fitted to the model's skin where the joint has skin), each as wide as its radius and ``reach`` (0: the skin), those of
the joints that have one (``JointCapsules.touch``). The test is on the pose the viewer sees: RayHit keeps the
joints' frames of the last ``rewind`` seconds and tests the line on those of the world's time ``Viewer.lag`` back (a
page draws behind the engine, and a fast hand is elsewhere on the newest pose); the point hit is given where the same
point of the joint's frame is now. What the line touches first is the viewer's contact: it is written to the entity's
``Contacts`` and pushes the joint's body with ``push`` newtons along the line, at the point hit (``JointForces`` with
``at``), so ``Articulation`` moves the body and dents the surface there in the same solver.

A pressing viewer keeps the point its press first touched (``ViewerPress``, the joint's frame: where the finger was put
on the body) while it presses, also when the line has left it since (the press pushed it, or it moved on, and the line
may be on another part behind it): a press is one touch until the finger is lifted, its ``since`` kept where the line
enters the same entity again. A grabbing viewer (``touch`` 2) holds, where the grab begins, the point its press first
touched, where that point is now (a press that goes on as a grab: on a moving hand, the line may have left it in the
long press, for the hair behind it) or else the point its line first enters
(``ViewerHold``: the joint, the point in the joint's frame and how far along the line it was); at each tick after, the finger is that far
along the line, wherever the line has gone, and ``RayHit`` writes it to the entity's ``JointGrabs`` (``Articulation``
turns the targets above the joint to bring the point there) and to its ``Contacts`` (the point where it is now), with
no push. A grab that begins off the bodies holds nothing until the finger is lifted; letting go (``touch`` 0 or 1)
ends it.

A pressing finger swept fast onto the body strikes it. RayHit keeps a line of each pressing viewer to take the next
sweep from (``ViewerLine``); where the newest line touches, the finger's speed across the body is how fast the line's
direction sweeps from the kept one at the distance it touches (the eye's own move is left out: a phone moved under a
still finger does not strike), in the model's frame, over the seconds between the view times the two lines were made
at (the page's clock; the ticks they came in are a tick off either way, and on a stroke of a few lines that halves the
speed). A line made less than ``SWEEP_LEAST`` after the kept one is not taken: the kept one stays, so a sweep spans at
least two frames of a 60 Hz page (a speed from two lines is off by how late each line's finger was over the seconds
between them; over one frame, an input a few milliseconds late made a slow stroke a strike). At ``strike_speed`` or
more, the press is a strike: ``strike_mass`` times that speed (at most
``strike_most``) newton-seconds along the sweep, given over the tick with the press's push at the point hit
(``JointForces.impulse`` holds them), and written to the contact (``Contacts.strike``). The hand bounces off: for
``strike_s`` seconds after it, the viewer's line presses nothing, and the press after that is a new touch. Nothing
here looks at which part was struck: the body's weight and joints, and the flesh under the point, give the answer.

Types:

| Type | Declared by | Fields |
| --- | --- | --- |
| ``Viewer`` | Viewers | ``number`` u16, ``touch`` u8 (0: none, 1: a finger presses, 2: it grabs), ``origin``, ``dir`` f32[3] (the line, world frame), ``seen`` f64 (world seconds), ``lag`` f32 (seconds the world it sees is behind the world's time; 0: the newest) |
| ``ViewerPress`` | RayHit (on a pressing viewer, from the tick its line first touches a body till it lets go or grabs) | ``entity`` u32 (the entity touched), ``joint`` i16 (-1: none), ``point`` f32[3] (the point the press first touched, metres in the joint's frame), ``since`` f32 (world seconds the press first touched it) |
| ``ViewerHold`` | RayHit (on a grabbing viewer, from the tick the grab begins) | ``entity`` u32 (the entity held), ``joint`` i16 (-1: the grab began off the bodies), ``point`` f32[3] (the point held, metres in the joint's frame), ``distance`` f32 (metres along the line, world frame) |
| ``ViewerLine`` | RayHit (on a pressing viewer) | ``origin``, ``dir`` f32[3] (the line the next sweep is taken from, world frame: the newest that was not made less than ``SWEEP_LEAST`` after the one before it), ``seen`` f64 (world seconds it came), ``made`` f64 (its view time: the world's seconds the viewer saw as it sent it; ``seen`` when not given), ``apart`` f64 (world seconds till which a strike keeps its finger off the bodies; 0: none) |
| ``Contacts`` | RayHit (given to every Articulated entity, with ``JointGrabs``) | ``joint`` i16[MAX_FORCES] (-1: none), ``point`` f32[MAX_FORCES, 3] (model frame), ``viewer`` u16[MAX_FORCES], ``since`` f32[MAX_FORCES] (world seconds the touch began), ``strike`` f32[MAX_FORCES] (newton-seconds of a strike at that tick; 0: a press or a grab). A slot whose ``joint`` is -1 holds nothing: its other fields mean nothing |
"""

from __future__ import annotations

from dataclasses import dataclass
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
    model_file,
    quat_rotate,
    section_round,
)
from .ecs import World
from .skeleton import SkinFaces, read_joint_table
from .step import PHASE_UPDATE
from .system_node import SystemNode
from .systems import Context

# a row of the input ``viewer``: where each value is
VIEWER = {"number": 0, "eye": slice(1, 4), "touch": 4, "origin": slice(5, 8), "dir": slice(8, 11), "view_time": 11}
VIEWER_VALUES = 12
# the row's view_time is the world's time of what the viewer sees modulo this many seconds (an f32 keeps its tenth of a
# millisecond below it however long the world runs), taken back to the world's time about its own now
VIEW_TIME_TURN = 1000.0
VIEWER_TYPE = {"fields": {"number": {"dtype": "u16"}, "touch": {"dtype": "u8"},
                          "origin": {"dtype": "f32", "shape": [3]}, "dir": {"dtype": "f32", "shape": [3]},
                          "seen": {"dtype": "f64"}, "lag": {"dtype": "f32"}}}
CONTACTS = {"fields": {"joint": {"dtype": "i16", "shape": [MAX_FORCES], "default": [-1] * MAX_FORCES},
                       "point": {"dtype": "f32", "shape": [MAX_FORCES, 3]},
                       "viewer": {"dtype": "u16", "shape": [MAX_FORCES]},
                       "since": {"dtype": "f32", "shape": [MAX_FORCES]},
                       "strike": {"dtype": "f32", "shape": [MAX_FORCES]}}}
VIEWER_HOLD = {"fields": {"entity": {"dtype": "u32"}, "joint": {"dtype": "i16", "default": -1},
                          "point": {"dtype": "f32", "shape": [3]}, "distance": {"dtype": "f32"}}}
VIEWER_PRESS = {"fields": {"entity": {"dtype": "u32"}, "joint": {"dtype": "i16", "default": -1},
                           "point": {"dtype": "f32", "shape": [3]}, "since": {"dtype": "f32"}}}
VIEWER_LINE = {"fields": {"origin": {"dtype": "f32", "shape": [3]}, "dir": {"dtype": "f32", "shape": [3]},
                          "seen": {"dtype": "f64"}, "made": {"dtype": "f64"}, "apart": {"dtype": "f64"}}}
SWEEP_GAP = 0.25  # seconds: a line that came longer than this before the newest gives no sweep (the finger was lost)
SWEEP_LEAST = 0.03  # seconds: a sweep spans at least this on the page's clock (two frames of a 60 Hz page)
FAR = 100.0  # metres: how far a line reaches
PRESS, GRAB = 1, 2  # a viewer's touch
LEAF = 16  # the most triangles of a leaf of a model's drawn skin (``DrawnSkin``)
BLOCK = 16  # the most leaves of a block of it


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
                                          "line origin x y z, line direction x y z (the world's frame), the world's "
                                          f"time of what the viewer sees modulo {VIEW_TIME_TURN:g} s (0: the newest)"}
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
            world.add(entity, "Viewer", number=number, touch=touch, origin=value[VIEWER["origin"]],
                      dir=value[VIEWER["dir"]], seen=ctx.now, lag=view_lag(float(value[VIEWER["view_time"]]), ctx.now))
            world.col("LocalTransform", "pos")[world.indices(entity)] = value[VIEWER["eye"]]
        rows = world.view("Viewer")
        gone = world.ids(rows)[ctx.now - world.col("Viewer", "seen")[rows] > self.timeout]
        if len(gone):
            world.destroy(gone)


def view_lag(view_time: float, now: float) -> float:
    """How many seconds the world a viewer sees is behind ``now``: from its row's view_time (the world's time of what
    it sees, modulo ``VIEW_TIME_TURN``), the nearest time to ``now`` with that remainder; 0 for a view_time of 0 (not
    given) or one ahead of ``now``."""
    if view_time == 0.0:
        return 0.0
    half = VIEW_TIME_TURN / 2.0
    return max((now - view_time + half) % VIEW_TIME_TURN - half, 0.0)


def line_capsules(origin: np.ndarray, direction: np.ndarray, a: np.ndarray, b: np.ndarray,
                  radius: np.ndarray) -> np.ndarray:
    """How far along the line (``origin``, unit ``direction``) it enters each capsule (a, b: n × 3, radius: n); inf
    where it misses, or the capsule is behind it."""
    return line_capsule_spans(origin, direction, a, b, radius)[0]


def line_capsule_spans(origin: np.ndarray, direction: np.ndarray, a: np.ndarray, b: np.ndarray,
                       radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far along the line (``origin``, unit ``direction``: 3, or one for each capsule, n × 3) it enters and leaves
    each capsule (a, b: n × 3, radius: n), about the line's nearest point to the capsule's segment; inf where it
    misses, or the capsule is behind it."""
    v, w = b - a, origin - a
    along = np.broadcast_to(direction, v.shape)
    c, bb = np.einsum("ij,ij->i", v, v), np.einsum("ij,ij->i", v, along)
    d, e = np.einsum("ij,ij->i", w, along), np.einsum("ij,ij->i", v, w)
    den = np.maximum(c - bb * bb, 1e-12)  # |direction| = 1
    s = np.where(c - bb * bb > 1e-12, (bb * e - c * d) / den, 0.0)
    s = np.clip(s, 0.0, FAR)
    t = np.clip(np.where(c > 1e-12, (s * bb + e) / np.maximum(c, 1e-12), 0.0), 0.0, 1.0)
    s = np.clip(t * bb - d, 0.0, FAR)  # the nearest point of the line to the point of the segment
    gap = np.linalg.norm(origin + s[:, None] * direction - (a + t[:, None] * v), axis=1)
    inside = (gap <= radius) & (s > 0.0)
    half = np.sqrt(np.maximum(radius**2 - gap**2, 0.0))
    return np.where(inside, np.maximum(s - half, 0.0), np.inf), np.where(inside, s + half, np.inf)


def _dotted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a · b for each row (n × 3)."""
    return np.einsum("ij,ij->i", a, b)


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The numbers ``starts[i]`` to ``starts[i] + counts[i]`` (not included), for each i in turn."""
    return (starts - counts.cumsum() + counts).repeat(counts) + np.arange(int(counts.sum()))


def line_frame(way: np.ndarray) -> np.ndarray:
    """The frame of a line along the unit ``way``: its rows are two units across the line and ``way`` (3 × 3,
    orthonormal; Duff et al., Building an Orthonormal Basis, Revisited, 2017). A point's third part in it is how far
    along the line it is."""
    x, y, z = way.tolist()
    sign = 1.0 if z >= 0.0 else -1.0
    a = -1.0 / (sign + z)
    b = x * y * a
    return np.array([[1.0 + sign * x * x * a, sign * b, -sign * x], [b, sign + y * y * a, -y], [x, y, z]])


def _turn_of_squares() -> np.ndarray:
    """The 16 × 3 × 3 numbers that give a unit rotation's matrix from the products of its parts two by two
    (x, y, z, w; ``q[a] q[b]`` at ``4 a + b``): each part of the matrix is a sum of four of them."""
    x, y, z, w = range(4)
    rows = (((w, w, 1), (x, x, 1), (y, y, -1), (z, z, -1)), ((x, y, 2), (w, z, -2)), ((x, z, 2), (w, y, 2)),
            ((x, y, 2), (w, z, 2)), ((w, w, 1), (x, x, -1), (y, y, 1), (z, z, -1)), ((y, z, 2), (w, x, -2)),
            ((x, z, 2), (w, y, -2)), ((y, z, 2), (w, x, 2)), ((w, w, 1), (x, x, -1), (y, y, -1), (z, z, 1)))
    out = np.zeros((16, 9))
    for i, terms in enumerate(rows):
        for p, q, times in terms:
            out[4 * p + q, i] += times / 2.0 if p != q else times
            out[4 * q + p, i] += times / 2.0 if p != q else 0.0
    return out.reshape(16, 3, 3)


TURN_OF_SQUARES = _turn_of_squares()


def placings(a: np.ndarray, rot: np.ndarray, origin: np.ndarray, way: np.ndarray) -> np.ndarray:
    """Each joint's frame (``a`` n × 3, the unit rotations ``rot`` n × 4, in the model's frame) as a 3 × 4 matrix
    (n × 3 × 4) that moves a point of the joint's frame given as (x, y, z, 1) to the frame of the line from ``origin``
    along the unit ``way`` (``line_frame``, counted from ``origin``); (x, y, z, 1) times w is moved to w times where
    the point goes (``np.einsum("nij,nj->ni", m, p)``: 2 to 4 times as fast as ``quat_rotate`` on many)."""
    frame = line_frame(way)
    turn = (rot[:, :, None] * rot[:, None, :]).reshape(-1, 16) @ (frame @ TURN_OF_SQUARES).reshape(16, 9)
    return np.concatenate([turn.reshape(-1, 3, 3), ((a - origin) @ frame.T)[:, :, None]], axis=2)


def _moved(m: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Points (n × 4: x, y, z, 1, each times a weight) moved by the matrices ``m`` (n × 3 × 4)."""
    return np.einsum("nij,nj->ni", m, at)


def _boxes_crossed(placed: np.ndarray, radius: np.ndarray, firsts: np.ndarray) -> np.ndarray:
    """Whether the line passes the box about each part's balls (centres ``placed`` n × 3 in the line's frame, radii
    ``radius`` n × 1; a part's balls are ``firsts[p]`` to the next part's), not behind its origin."""
    low = np.minimum.reduceat(placed - radius, firsts)
    high = np.maximum.reduceat(placed + radius, firsts)
    return (low[:, 0] <= 0.0) & (high[:, 0] >= 0.0) & (low[:, 1] <= 0.0) & (high[:, 1] >= 0.0) & (high[:, 2] >= 0.0)


@dataclass(frozen=True)
class SkinBalls:
    """Balls about the parts of a drawn skin (its leaves, or its blocks of leaves) wherever a pose draws them: a part
    has a ball in the frame of each joint its vertices follow, about their places in that frame (balls ``of[p]`` to
    ``of[p + 1]``). On a pose, a vertex is between the places its joints move it to (its weights sum to 1), each in
    its joint's ball, so the part is in the box about those balls where their joints are."""

    joint: np.ndarray  # G: each ball's joint
    centre: np.ndarray  # G × 4: its centre in the joint's frame, and 1
    radius: np.ndarray  # G × 1
    of: np.ndarray  # P + 1
    opens: np.ndarray  # G: whether it is its part's first

    @classmethod
    def about(cls, part: np.ndarray, joint: np.ndarray, place: np.ndarray, parts: int) -> SkinBalls:
        """The balls of ``parts`` parts, each about the places (E × 3) of the vertices of a part that follow a joint
        (the vertex's part ``part`` and the joint ``joint``, E each): the middle of their box and the distance to the
        farthest. Every part has a vertex."""
        order = np.lexsort((joint, part))
        part, joint, place = part[order], joint[order], place[order]
        first = np.flatnonzero(np.r_[True, (np.diff(part) != 0) | (np.diff(joint) != 0)])
        centre = 0.5 * (np.minimum.reduceat(place, first) + np.maximum.reduceat(place, first))
        off = place - np.repeat(centre, np.diff(np.r_[first, len(part)]), axis=0)
        return cls(joint[first], np.concatenate([centre, np.ones((len(first), 1))], axis=1),
                   np.sqrt(np.maximum.reduceat(_dotted(off, off), first))[:, None],
                   np.searchsorted(part[first], np.arange(parts + 1)), np.r_[True, np.diff(part[first]) != 0])

    def all_passed(self, m: np.ndarray) -> np.ndarray:
        """Which parts the line passes the box of, on the joints' frames ``m`` (``placings``, in the line's frame):
        their numbers."""
        placed = _moved(m.take(self.joint, axis=0), self.centre)
        return _boxes_crossed(placed, self.radius, self.of[:-1]).nonzero()[0]

    def passed(self, starts: np.ndarray, counts: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Which parts the line passes the box of (as ``all_passed``) of those whose balls are ``starts`` to
        ``+ counts`` (the parts of each, in a row): their numbers."""
        balls = _ranges(starts, counts)
        firsts = self.opens.take(balls).nonzero()[0]
        placed = _moved(m.take(self.joint.take(balls), axis=0), self.centre.take(balls, axis=0))
        crossed = _boxes_crossed(placed, self.radius.take(balls, axis=0), firsts)
        return np.searchsorted(self.of, balls.take(firsts[crossed]), side="right") - 1


@dataclass(frozen=True)
class DrawnSkin:
    """The triangles of a model's skinned meshes as a page draws them (``JointTable.faces``): on a pose, each vertex is
    at the sum of the places the joints it follows move it to, by its weights. The near triangles a joint carries are
    in leaves of at most ``LEAF``, the leaves of a joint in blocks of at most ``BLOCK`` leaves, each leaf and block in
    its balls (``SkinBalls``): a line is tested on the triangles of the leaves the box of whose balls it passes, of
    the blocks the box of whose balls it passes (in the line's frame), and only their vertices are moved. A leaf's vertices are its triangles' corners, each once
    (corners alike in place, joints and weights are one). T triangles, V vertices, E entries (a vertex and a joint it
    follows, vertex by vertex), L leaves, B blocks: the triangles of a leaf are ``start`` to ``+ count``, its vertices
    ``vertices_from[l]`` to ``vertices_from[l + 1]``, the leaves of a block ``leaves_from`` to ``+ leaves``, the
    entries of vertex v ``entries_from[v]`` to ``entries_from[v + 1]``."""

    corners: np.ndarray  # T × 3: each triangle's vertices
    local: np.ndarray  # T × 3: the same, counted from its leaf's first
    joint: np.ndarray  # E: the joint an entry's vertex follows
    weight: np.ndarray  # E: how much (a vertex's sum to 1)
    weighted: np.ndarray  # E × 4: where the vertex is in the joint's frame at rest, and 1, times the weight
    opens: np.ndarray  # E: whether it is its vertex's first
    entries_from: np.ndarray  # V + 1
    vertices_from: np.ndarray  # L + 1
    leaf_entries_from: np.ndarray  # L + 1: the entries of a leaf's vertices
    start: np.ndarray  # L
    count: np.ndarray  # L
    vertex_count: np.ndarray  # L
    leaf_balls: SkinBalls
    leaves_from: np.ndarray  # B
    leaves: np.ndarray  # B
    block_balls: SkinBalls

    @classmethod
    def of(cls, faces: tuple[SkinFaces, ...]) -> DrawnSkin | None:
        """The drawn skin of the triangles each joint carries (but those of no area); None if none carries any. A
        corner that follows no joint is taken to follow the joint that carries its triangle, where it is."""
        parts: list[tuple[int, np.ndarray]] = []  # (joint, its triangles of one leaf), leaf by leaf
        blocks: list[tuple[int, int]] = []  # (first leaf, leaves)
        for j, carried in enumerate(faces):
            corners = carried.corners
            area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
            kept = np.flatnonzero(area > 1e-12)
            middles = corners.mean(axis=1)
            first = len(parts)
            waiting = [kept] if len(kept) else []
            while waiting:  # split by the middle of the way the triangles' middles spread most till a leaf is small;
                part = waiting.pop()  # the leaves come one after another through the space they split (near ones
                if len(part) > LEAF:  # in a row), so a block of leaves in a row is of one place
                    order = np.argsort(middles[part, int(np.argmax(np.ptp(middles[part], axis=0)))], kind="stable")
                    half = len(part) // 2
                    waiting += [part[order[half:]], part[order[:half]]]
                    continue
                parts.append((j, part))
            blocks += [(b, min(BLOCK, len(parts) - b)) for b in range(first, len(parts), BLOCK)]
        if not parts:
            return None
        k = max(f.joints.shape[2] for f in faces if len(f))

        def padded(a: np.ndarray, value: float) -> np.ndarray:
            return np.pad(a, ((0, 0), (0, 0), (0, k - a.shape[2]), *([(0, 0)] * (a.ndim - 3))),
                          constant_values=value)

        joints = np.concatenate([padded(faces[j].joints[part], -1) for j, part in parts]).reshape(-1, k)
        weights = np.concatenate([padded(faces[j].weights[part], 0.0) for j, part in parts]).reshape(-1, k)
        places = np.concatenate([padded(faces[j].places[part], 0.0) for j, part in parts]).reshape(-1, k, 3)
        counts = np.array([len(part) for _, part in parts])
        weights = np.where(joints >= 0, weights, 0.0)
        none = weights.sum(axis=1) <= 0.0  # a corner that follows none: its triangle's joint, where it is
        joints[none, 0], weights[none, 0] = np.repeat(np.array([j for j, _ in parts]), counts * 3)[none], 1.0
        places[none, 0] = np.concatenate([faces[j].corners[part] for j, part in parts]).reshape(-1, 3)[none]
        weights = weights / weights.sum(axis=1, keepdims=True)
        joints, places = np.where(weights > 0.0, joints, -1), np.where((weights > 0.0)[..., None], places, 0.0)
        leaf = np.repeat(np.arange(len(parts)), counts * 3)  # each corner's leaf
        rows = np.concatenate([leaf[:, None], joints, weights, places.reshape(-1, 3 * k)], axis=1)
        rows, corner_vertex = np.unique(rows, axis=0, return_inverse=True)  # by leaf, so a leaf's in a row
        vertex_leaf = rows[:, 0].astype(np.int64)
        vertex, slot = np.nonzero(rows[:, 1: 1 + k] >= 0)  # the entries, vertex by vertex
        joint = rows[vertex, 1 + slot].astype(np.int64)
        weight = rows[vertex, 1 + k + slot]
        place = rows.reshape(len(rows), -1)[:, 1 + 2 * k:].reshape(-1, k, 3)[vertex, slot]
        first = np.array([b for b, _ in blocks])
        many = np.array([n for _, n in blocks])
        block = np.repeat(np.arange(len(blocks)), many)[vertex_leaf[vertex]]
        entries_from = np.searchsorted(vertex, np.arange(len(rows) + 1))
        vertices_from = np.searchsorted(vertex_leaf, np.arange(len(parts) + 1))
        corners = corner_vertex.reshape(-1, 3)
        return cls(corners, corners - np.repeat(vertices_from[:-1], counts)[:, None], joint, weight,
                   np.concatenate([place, np.ones((len(place), 1))], axis=1) * weight[:, None],
                   np.r_[True, np.diff(vertex) != 0], entries_from, vertices_from, entries_from[vertices_from],
                   counts.cumsum() - counts, counts, np.diff(vertices_from),
                   SkinBalls.about(vertex_leaf[vertex], joint, place, len(parts)), first, many,
                   SkinBalls.about(block, joint, place, len(blocks)))

    def drawn(self, m: np.ndarray, leaves: np.ndarray) -> np.ndarray:
        """Where the frames ``m`` (``placings``) draw the vertices of ``leaves``, leaf by leaf (V' × 3, in the frame of
        ``m``)."""
        first = self.leaf_entries_from.take(leaves)
        entries = _ranges(first, self.leaf_entries_from.take(leaves + 1) - first)
        drawn = _moved(m.take(self.joint.take(entries), axis=0), self.weighted.take(entries, axis=0))
        return np.add.reduceat(drawn, self.opens.take(entries).nonzero()[0])

    def first_hit(self, a: np.ndarray, rot: np.ndarray, origin: np.ndarray,
                  way: np.ndarray) -> tuple[float, np.ndarray | None]:
        """How far along the line (``origin``, the unit ``way``; the model's frame) it first crosses a triangle (either
        face) as the joints' frames ``a`` and ``rot`` (n × 3, n × 4, in the model's frame) draw it, and how much the
        skin there follows each joint (n: its corners' weights by the share of the way the point is between them, a
        sum of 1); or (inf, None). It is tested in the line's frame (``line_frame``, from ``origin``), where the line is the third
        axis: a part is passed if its box holds the axis, a triangle crossed if it holds it seen along it."""
        m = placings(a, rot, origin, way)
        blocks = self.block_balls.all_passed(m)
        if not len(blocks):
            return np.inf, None
        first_leaf = self.leaves_from.take(blocks)
        starts = self.leaf_balls.of.take(first_leaf)
        leaves = self.leaf_balls.passed(starts, self.leaf_balls.of.take(first_leaf + self.leaves.take(blocks))
                                        - starts, m)
        if not len(leaves):
            return np.inf, None
        many, count = self.vertex_count.take(leaves), self.count.take(leaves)
        tested = _ranges(self.start.take(leaves), count)
        corners = self.drawn(m, leaves).take(self.local.take(tested, axis=0)
                          + (many.cumsum() - many).repeat(count)[:, None], axis=0)
        x, y, z = corners[:, 0, 0], corners[:, 0, 1], corners[:, 0, 2]  # the first corner, and the two sides from it
        side, other = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        facing = side[:, 0] * other[:, 1] - side[:, 1] * other[:, 0]
        flat = np.abs(facing) < 1e-12  # the line runs in the triangle's plane
        inverse = 1.0 / np.where(flat, 1.0, facing)
        u = (y * other[:, 0] - x * other[:, 1]) * inverse  # the share of the second corner where the axis is
        v = (x * side[:, 1] - y * side[:, 0]) * inverse  # of the third
        t = z + u * side[:, 2] + v * other[:, 2]  # how far along the axis
        t = np.where(~flat & (t > 0.0) & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0), t, np.inf)
        k = int(np.argmin(t))
        if not np.isfinite(t[k]):
            return np.inf, None
        vertices = self.corners[tested[k]]
        counts = self.entries_from[vertices + 1] - self.entries_from[vertices]
        mine = _ranges(self.entries_from[vertices], counts)
        share = np.repeat([1.0 - u[k] - v[k], u[k], v[k]], counts) * self.weight[mine]
        return float(t[k]), np.bincount(self.joint[mine], weights=share, minlength=len(a))


@dataclass(frozen=True)
class Frames:
    """Where an entity's touch bodies are at one time of the world: each joint's position and rotation in the model's
    frame (``a`` n × 3, ``rot`` n × 4, as ``JointCapsules`` has them) and the model's frame in the world's (``pos``,
    ``turn``, a uniform ``scale``)."""

    time: float
    a: np.ndarray
    rot: np.ndarray
    pos: np.ndarray
    turn: np.ndarray
    scale: float

    def to_world(self, at: np.ndarray) -> np.ndarray:
        """``at`` (the model's frame) in the world's frame."""
        return self.pos + quat_rotate(self.turn, at * self.scale)

    def to_model(self, at: np.ndarray) -> np.ndarray:
        """``at`` (the world's frame) in the model's frame."""
        return quat_rotate(self.turn * CONJUGATE, at - self.pos) / max(self.scale, 1e-9)

    def in_joint(self, j: int, at: np.ndarray) -> np.ndarray:
        """``at`` (the model's frame) in joint ``j``'s frame."""
        return quat_rotate(self.rot[j] * CONJUGATE, at - self.a[j])

    def of_joint(self, j: int, point: np.ndarray) -> np.ndarray:
        """``point`` (joint ``j``'s frame) in the model's frame."""
        return self.a[j] + quat_rotate(self.rot[j], point)


def section_spans(origin: np.ndarray, direction: np.ndarray, frames: Frames, base: np.ndarray, tip: np.ndarray,
                  across: np.ndarray, thin: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far along the line (``origin``, unit ``direction``, the model's frame) it enters and leaves each joint's
    touch body on ``frames``: a capsule's line from ``base`` to ``tip`` (n × 3, the joint's frame), its section
    ``radius`` wide (n) and ``thin`` times as thick along ``across`` (n × 3, unit; 1: round). In each joint's frame,
    the line is stretched ``1 / thin`` times along ``across`` (``articulation.section_round``), where the body is a
    capsule; the spans are given back in metres along the line as it is."""
    n = len(base)
    back = frames.rot[:n] * CONJUGATE
    at = section_round(quat_rotate(back, origin - frames.a[:n]), base, across, thin)
    way = section_round(quat_rotate(back, np.broadcast_to(direction, (n, 3))), np.zeros(3), across, thin)
    size = np.maximum(np.linalg.norm(way, axis=1), 1e-12)
    enter, leave = line_capsule_spans(at, way / size[:, None], np.zeros((n, 3)), tip - base, radius)
    return enter / size, leave / size


def frames_between(before: Frames, after: Frames, time: float) -> Frames:
    """The frames at ``time`` between two kept ones: positions along a straight line, rotations along the shorter way
    (normalized), the share of the way the time is."""
    span = after.time - before.time
    u = min(max((time - before.time) / span, 0.0), 1.0) if span > 0 else 1.0

    def turned(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        q = np.where((np.einsum("...i,...i->...", p, q) < 0.0)[..., None], -q, q)
        out = p + (q - p) * u
        return out / np.maximum(np.sqrt(np.einsum("...i,...i->...", out, out)), 1e-12)[..., None]

    return Frames(time, before.a + (after.a - before.a) * u, turned(before.rot, after.rot),
                  before.pos + (after.pos - before.pos) * u, turned(before.turn, after.turn),
                  before.scale + (after.scale - before.scale) * u)


class RayHitSystem(SystemNode):
    """Touch the Articulated entities with the lines of the viewers: a pressing line is a contact and a push at the
    point hit, a grabbing one holds the point it first touches and draws it toward the finger"""

    NODE_TYPE = "RayHit"
    PHASES = (PHASE_UPDATE,)
    COMPONENTS: ClassVar[dict] = {"Viewer": VIEWER_TYPE, "ViewerPress": VIEWER_PRESS, "ViewerHold": VIEWER_HOLD,
                                  "ViewerLine": VIEWER_LINE, "Articulated": ARTICULATED,
                                  "JointCapsules": JOINT_CAPSULES, "JointForces": JOINT_FORCES, "Dents": DENTS,
                                  "JointGrabs": JOINT_GRABS, "Contacts": CONTACTS, "LocalToWorld": {}}
    PROPERTIES: ClassVar[dict] = {
        "push": {"description": "Newtons a touch pushes along its line", "data_type": "f64", "default_value": 12.0},
        "reach": {"description": "Metres added to each capsule's radius for touching, on a model without a drawn skin "
                           "(0: the skin)",
                  "data_type": "f64", "default_value": 0.0},
        "rewind": {"description": "Seconds back a line is tested on the pose its viewer sees (the viewer's lag); "
                   "0: on the newest pose", "data_type": "f64", "default_value": 0.5},
        "strike_speed": {"description": "Metres a second (the model's frame) a pressing finger sweeps across the body "
                                        "at, or more, to strike it (0: no strikes)", "data_type": "f64",
                         "default_value": 2.5},
        "strike_mass": {"description": "Kilograms of the hand that strikes: a strike gives its mass times the finger's "
                                       "speed in newton-seconds", "data_type": "f64", "default_value": 0.4},
        "strike_most": {"description": "Most newton-seconds a strike gives", "data_type": "f64",
                        "default_value": 1.5},
        "strike_s": {"description": "Seconds a strike keeps the finger off the bodies (the hand bounces off)",
                     "data_type": "f64", "default_value": 0.2},
    }

    def __init__(self, name: str):
        super().__init__(name)
        self.push = 12.0
        self.reach = 0.0
        self.rewind = 0.5
        self.strike_speed, self.strike_mass, self.strike_most, self.strike_s = 2.5, 0.4, 1.5, 0.2
        self._past: dict[int, list[Frames]] = {}  # entity -> its touch bodies' frames of the last ticks, oldest first
        self._now: dict[int, Frames] = {}  # row -> its touch bodies' frames as this tick has them (read once a run)
        self._drawn: dict[int, DrawnSkin | None] = {}  # model -> its drawn skin; None: it has none, or is not read
        self._read_at: tuple = ()  # (world, epoch, resources_rev) the drawn skins were read for

    def set_properties(self, properties: dict[str, PropertyDataType]):
        push = float(properties.get("push", self.push))  # type: ignore[arg-type]  # data_type f64
        reach = float(properties.get("reach", self.reach))  # type: ignore[arg-type]  # data_type f64
        rewind = float(properties.get("rewind", self.rewind))  # type: ignore[arg-type]  # data_type f64
        names = ("strike_speed", "strike_mass", "strike_most", "strike_s")
        strike = {k: float(properties.get(k, getattr(self, k))) for k in names}  # type: ignore[arg-type]  # data_type f64
        if not (push >= 0 and reach >= 0 and rewind >= 0 and min(strike.values()) >= 0):
            raise ValueError("push, reach, rewind and the strike's values must be 0 or more")
        self.push, self.reach, self.rewind = push, reach, rewind
        self.strike_speed, self.strike_mass = strike["strike_speed"], strike["strike_mass"]
        self.strike_most, self.strike_s = strike["strike_most"], strike["strike_s"]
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
        strike = world.col("Contacts", "strike")
        before: dict[tuple[int, int], float] = {}  # (row, viewer) -> when its touch began
        for i, k in zip(*(n.tolist() for n in np.nonzero(joint[bodies] >= 0)), strict=True):
            row = int(bodies[i])
            number = int(viewer[row, k])
            before[(row, number)] = float(since[row, k])
        joint[bodies] = -1
        world.col("JointGrabs", "joint")[bodies] = -1
        self._now.clear()
        viewers = world.view("Viewer")
        self._keep_past(world, bodies, ids, len(viewers) > 0)
        if len(viewers):
            self._read_drawn(world, ctx, bodies)
        touch = world.col("Viewer", "touch")[viewers]
        let_go = viewers[(touch != GRAB) & world.has("ViewerHold")[viewers]]
        if len(let_go):
            world.remove(world.ids(let_go), "ViewerHold")
        lifted = viewers[(touch == 0) & world.has("ViewerPress")[viewers]]
        if len(lifted):
            world.remove(world.ids(lifted), "ViewerPress")
        unlined = viewers[(touch != PRESS) & world.has("ViewerLine")[viewers]]
        if len(unlined):
            world.remove(world.ids(unlined), "ViewerLine")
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
            lag = float(world.col("Viewer", "lag")[v])
            when = ctx.now - lag if lag > 0.0 and self.rewind > 0.0 else None  # the world as the viewer sees it
            press = self._press(world, v, row_of)
            impulse = 0.0
            if world.col("Viewer", "touch")[v] == GRAB:
                held = self._held(world, v, bodies, origin, direction, row_of, press, when)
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
                swept = self._swept(world, v, origin, direction, ctx.now)
                if swept is None:  # a strike keeps the finger off the bodies
                    continue
                hit = self._nearest(world, bodies, origin, direction, when)
                if hit is None or filled[hit[0]] >= MAX_FORCES:
                    continue
                row, j, at, along, distance = hit
                force = along * self.push
                sweep = self._sweep(world, row, direction, swept, distance)
                speed = float(np.linalg.norm(sweep))
                if self.strike_speed > 0.0 and speed >= self.strike_speed:
                    impulse = min(self.strike_mass * speed, self.strike_most)
                    force = force + sweep / speed * (impulse / max(float(ctx.dt), 1e-6))
                    world.col("ViewerLine", "apart")[v] = ctx.now + self.strike_s
                    if world.has("ViewerPress")[v]:
                        world.remove(world.ids(np.array([v])), "ViewerPress")  # the next press is a new touch
                self._push(world, int(world.ids(np.array([row]))[0]), j, at, force, impulse)
            began = before.get((row, number))
            if began is None:  # the line enters the entity: the press's touch goes on if it touched it before
                began = press[3] if press is not None and press[0] == row else ctx.now
            if world.col("Viewer", "touch")[v] != GRAB and not impulse and not world.has("ViewerPress")[v]:
                self._keep_press(world, v, row, j, at, began)
            k = filled[row]
            filled[row] = k + 1
            joint[row, k], point[row, k], viewer[row, k] = j, at, number
            since[row, k], strike[row, k] = began, impulse

    @staticmethod
    def _swept(world: World, v: int, origin: np.ndarray, direction: np.ndarray, now: float
               ) -> tuple[np.ndarray, float] | None:
        """The line kept of pressing viewer ``v``, as the sweep to its newest is taken (its unit direction and the seconds
        between the view times the two were made at; seconds 0: none to take, the first line of a press, a line made
        less than ``SWEEP_LEAST`` after the kept one, one too old, or a view time gone back), with the newest kept in its
        place unless it was made less than ``SWEEP_LEAST`` after it; None while a strike keeps its finger off the bodies
        (till ``ViewerLine.apart``, the world's time ``now`` before it)."""
        seen = float(world.col("Viewer", "seen")[v])
        made = seen - float(world.col("Viewer", "lag")[v])  # its view time (the tick it came in, when not given)
        if not world.has("ViewerLine")[v]:
            world.add(int(world.ids(np.array([v]))[0]), "ViewerLine", origin=origin, dir=direction, seen=seen,
                      made=made)
            return np.zeros(3), 0.0
        was, made_was = float(world.col("ViewerLine", "seen")[v]), float(world.col("ViewerLine", "made")[v])
        before = world.col("ViewerLine", "dir")[v].astype(np.float64)
        seconds = made - made_was  # on the page's clock: the ticks they came in are a tick off either way
        if seen > was and (seen - was > SWEEP_GAP or not 0.0 < seconds < SWEEP_LEAST):  # a new line, kept for the next
            world.col("ViewerLine", "origin")[v], world.col("ViewerLine", "dir")[v] = origin, direction
            world.col("ViewerLine", "seen")[v], world.col("ViewerLine", "made")[v] = seen, made
        if now < float(world.col("ViewerLine", "apart")[v]):
            return None
        size = float(np.linalg.norm(before))
        # no new line, one made too soon after the kept one, the kept one too old, or the page's clock gone back
        if seen <= was or seen - was > SWEEP_GAP or not SWEEP_LEAST <= seconds <= SWEEP_GAP or size < 1e-9:
            return np.zeros(3), 0.0
        return before / size, seconds

    def _sweep(self, world: World, row: int, direction: np.ndarray, swept: tuple[np.ndarray, float],
               distance: float) -> np.ndarray:
        """The finger's velocity across the entity of ``row`` (metres a second, the model's frame): how fast its line's
        direction sweeps (from ``swept``: the one before and the seconds since) at ``distance`` along it (world
        metres), the eye's own move left out; 0 where there is no line before."""
        before, seconds = swept
        size = float(np.linalg.norm(direction))
        if seconds <= 0.0 or size < 1e-9:
            return np.zeros(3)
        now = self._newest(world, row)
        moved = (direction / size - before) * (distance / seconds)
        return quat_rotate(now.turn * CONJUGATE, moved) / max(now.scale, 1e-9)

    @staticmethod
    def _press(world: World, v: int, row_of: dict[int, int]) -> tuple[int, int, np.ndarray, float] | None:
        """The point viewer ``v``'s press first touched: the entity's row, the joint, the point in the joint's frame and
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
        """Keep on pressing viewer ``v`` the point it first touches: ``at`` (the model's frame) of joint ``j`` of the
        entity of ``row``, in the joint's frame."""
        a = world.col("JointCapsules", "a")[row, j].astype(np.float64)
        turn = world.col("JointCapsules", "rot")[row, j].astype(np.float64)
        values = {"entity": int(world.ids(np.array([row]))[0]), "joint": j,
                  "point": quat_rotate(turn * CONJUGATE, at - a), "since": began}
        world.add(int(world.ids(np.array([v]))[0]), "ViewerPress", **values)

    def _held(self, world: World, v: int, bodies: np.ndarray, origin: np.ndarray, direction: np.ndarray,
              row_of: dict[int, int], press: tuple[int, int, np.ndarray, float] | None, when: float | None
              ) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray] | None:
        """What grabbing viewer ``v`` holds: the entity's row, the joint, the point (where it is now, the model's
        frame; and in the joint's frame) and the finger (the model's frame); or None (it holds nothing). The hold is
        taken where the grab begins: where the point its press first touched is now (``press``: row, joint, point in the
        joint's frame, since; the press pushed the body, or the body moved, off its line), at that point's distance
        along the line as the viewer sees it (``when``: the world's time it sees, None: the newest), else the point its
        line enters first there."""
        viewer_id = int(world.ids(np.array([v]))[0])
        size = max(float(np.linalg.norm(direction)), 1e-9)
        if not world.has("ViewerHold")[v]:
            if press is not None:  # where the point it first pressed is now
                row, j, in_joint, _ = press
                seen = self._frames(world, row, when)
                distance = max(float((seen.to_world(seen.of_joint(j, in_joint)) - origin) @ direction) / size, 0.0)
            else:
                hit = self._nearest(world, bodies, origin, direction, when)
                if hit is None:
                    world.add(viewer_id, "ViewerHold")  # began off the bodies: holds nothing till the finger is lifted
                    return None
                row, j, at, _, distance = hit
                in_joint = self._newest(world, row).in_joint(j, at)
            world.add(viewer_id, "ViewerHold", entity=int(world.ids(np.array([row]))[0]), joint=j,
                      point=in_joint, distance=distance)
        j = int(world.col("ViewerHold", "joint")[v])
        entity = int(world.col("ViewerHold", "entity")[v])
        row = row_of.get(entity)
        if j < 0 or row is None:
            return None
        held = world.col("ViewerHold", "point")[v].astype(np.float64)
        finger = origin + direction / size * float(world.col("ViewerHold", "distance")[v])
        now = self._newest(world, row)
        return row, j, now.of_joint(j, held), held, now.to_model(finger)

    def _read_drawn(self, world: World, ctx: Context, bodies: np.ndarray) -> None:
        """Read the drawn skin of each model of ``bodies`` not read yet (once per reading of the resource table): the
        triangles of its file's skinned meshes with the joints their corners follow (``skeleton.skin_faces``), in the
        joints' order of the ``JointCapsules`` that ``Articulation`` writes (``read_joint_table``)."""
        at = (ctx.world_id, ctx.epoch, ctx.resources_rev)
        if at != self._read_at:
            self._read_at = at
            self._drawn.clear()
        solved = bodies[world.col("JointCapsules", "count")[bodies] > 0]  # Articulation has read their models
        for model in set(world.col("Articulated", "model")[solved].tolist()) - self._drawn.keys():
            drawn = None
            try:
                table = read_joint_table(model_file(ctx, int(model)))
                drawn = DrawnSkin.of(table.faces)
            except (OSError, ValueError, KeyError) as e:
                self._warn_once(f"model {model}", "model %d's drawn skin is not read (its capsules are touched): %s",
                                model, e)
            self._drawn[int(model)] = drawn

    def _newest(self, world: World, row: int) -> Frames:
        """The frames of the entity of ``row`` as ``JointCapsules`` and ``LocalToWorld`` have them now (read once a
        run: the same arrays for every line of the tick, and the newest kept)."""
        frames = self._now.get(row)
        if frames is None:
            frames = self._now[row] = self._read(world, row)
        return frames

    @staticmethod
    def _read(world: World, row: int) -> Frames:
        """The frames of the entity of ``row``, read from its ``JointCapsules`` and ``LocalToWorld``."""
        n = int(world.col("JointCapsules", "count")[row])
        return Frames(float(world.col("JointCapsules", "time")[row]),
                      world.col("JointCapsules", "a")[row, :n].astype(np.float64),
                      world.col("JointCapsules", "rot")[row, :n].astype(np.float64),
                      world.col("LocalToWorld", "pos")[row].astype(np.float64),
                      world.col("LocalToWorld", "rot")[row].astype(np.float64),
                      float(world.col("LocalToWorld", "scale")[row, 0]))

    def _keep_past(self, world: World, bodies: np.ndarray, ids: np.ndarray, watched: bool) -> None:
        """Keep the frames of each entity's touch bodies of the last ``rewind`` seconds, while a viewer is there (a
        line is tested on the pose its viewer sees), and one before them (the frames between it and the next)."""
        if not watched or self.rewind <= 0.0:
            self._past.clear()
            return
        for entity, row in zip(ids.tolist(), bodies.tolist(), strict=True):
            past = self._past.setdefault(entity, [])
            newest = self._newest(world, row)
            if past and (newest.time < past[-1].time or newest.a.shape != past[-1].a.shape):
                past.clear()  # the world ran again from its start, or the entity has another model
            if past and newest.time == past[-1].time:
                past[-1] = newest  # no new tick of the body (the model's place may have moved): the newest as it is
            else:
                past.append(newest)
            while len(past) > 2 and past[1].time <= newest.time - self.rewind:
                past.pop(0)
        here = set(ids.tolist())
        for entity in [e for e in self._past if e not in here]:
            del self._past[entity]

    def _frames(self, world: World, row: int, when: float | None) -> Frames:
        """The frames of the entity of ``row`` at the world's time ``when`` (None: the newest), between the two kept
        ticks around it; the oldest kept for a time before them, the newest for one after."""
        past = self._past.get(int(world.ids(np.array([row]))[0]))
        if when is None or not past or when >= past[-1].time:
            return self._newest(world, row)
        if when <= past[0].time:
            return past[0]
        after = next(k for k, f in enumerate(past) if f.time > when)
        return frames_between(past[after - 1], past[after], when)

    def _nearest(self, world: World, bodies: np.ndarray, origin: np.ndarray, direction: np.ndarray,
                 when: float | None = None):
        """(row, joint, point and direction in the model's frame, metres along the line in the world's frame) of what
        the line first touches, or None, on the pose at the world's time ``when`` (None: the newest): what the viewer
        sees under its finger. The point is given where it is now (the same point of the joint's frame on the newest
        pose) and the distance where the viewer sees it. On a model with a drawn skin, the line touches the first
        triangle it crosses, at the joint the skin there follows most (what is behind it is not touched through it). On
        one without, it touches the capsule it enters first of the joints that have one."""
        size = float(np.linalg.norm(direction))
        if size < 1e-9:
            return None
        best, found = np.inf, None
        touch, count = world.col("JointCapsules", "touch"), world.col("JointCapsules", "count")
        models = world.col("Articulated", "model")
        for row in bodies.tolist():
            n = int(count[row])
            if n == 0:
                continue
            seen = self._frames(world, row, when)
            s = max(seen.scale, 1e-9)
            o = seen.to_model(origin)
            d = quat_rotate(seen.turn * CONJUGATE, direction / size)
            drawn = self._drawn.get(int(models[row]))
            if drawn is not None:
                t, shares = drawn.first_hit(seen.a, seen.rot, o, d)
                if shares is not None and t * s < best:
                    best, found = t * s, (row, int(np.argmax(shares)), seen, o + t * d)
                continue
            touchable = touch[row, :n] > 0
            tip, radius = world.col("JointCapsules", "tip"), world.col("JointCapsules", "radius")
            base, across = world.col("JointCapsules", "base"), world.col("JointCapsules", "across")
            thin = world.col("JointCapsules", "thin")
            reach = radius[row, :n] + np.where(touchable, self.reach / s, 0.0)
            enter, _ = section_spans(o, d, seen, base[row, :n].astype(np.float64),
                                         tip[row, :n].astype(np.float64), across[row, :n].astype(np.float64),
                                         thin[row, :n].astype(np.float64), reach)
            enter = np.where(touchable, enter, np.inf)
            j = int(np.argmin(enter))
            if enter[j] * s < best:
                best, found = enter[j] * s, (row, j, seen, o + enter[j] * d)
        if found is None:
            return None
        row, j, seen, at = found
        now = seen if when is None else self._newest(world, row)
        return (row, j, now.of_joint(j, seen.in_joint(j, at)), quat_rotate(now.turn * CONJUGATE, direction / size),
                best)

    @staticmethod
    def _push(world: World, entity: int, joint: int, at: np.ndarray, force: np.ndarray, impulse: float = 0.0) -> None:
        """Add a force at a point to the entity's ``JointForces`` of this tick, in a slot no other force holds, with the
        newton-seconds of the strike it is (0: a press)."""
        row = int(world.indices(entity)[0])
        if not world.has("JointForces")[row]:
            joints, forces = np.full(MAX_FORCES, -1), np.zeros((MAX_FORCES, 3))
            ats, points, impulses = np.zeros(MAX_FORCES), np.zeros((MAX_FORCES, 3)), np.zeros(MAX_FORCES)
            joints[0], forces[0], ats[0], points[0], impulses[0] = joint, force, 1, at, impulse
            world.add(entity, "JointForces", joint=joints, force=forces, at=ats, point=points, impulse=impulses)
            return
        joints = world.col("JointForces", "joint")[row]  # its slots, written where they are
        free = np.flatnonzero(joints < 0)
        if not len(free):
            return
        k = int(free[0])
        joints[k] = joint
        world.col("JointForces", "force")[row, k] = force
        world.col("JointForces", "at")[row, k] = 1
        world.col("JointForces", "point")[row, k] = at
        world.col("JointForces", "impulse")[row, k] = impulse
