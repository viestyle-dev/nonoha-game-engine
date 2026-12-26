"""Water on the Articulated entities, joint by joint: ``Water`` (update).

Water is poured along lines: each row of the input ``pour`` (f32[8]) is a line's origin x y z and direction x y z (the
world's frame, as a viewer's line), the seconds it pours, and the stream's radius in metres (0: the property
``radius``). While a line pours, each tick it puts ``rate`` square metres a second of water on the joints its stream
meets first: each joint's touch body (``JointCapsules``, the capsule from ``base`` to ``tip`` as wide as ``radius``)
that the stream enters within its own width of the first one it enters, the nearer the more. Water does not go through
a body: what is behind the first bodies stays dry.

Each joint holds two amounts of water (``JointWater``, 0..1 of what the joint's surface holds, the surface being the
capsule's area):

- ``film``: water lying on the surface. Above ``hold`` it runs: in ``run_s`` seconds the water above ``hold`` goes to
  the joints next to it (its parent and its children) that are lower in the world, shared by how much lower they are;
  where none is lower (a hand hanging down, the tip of a strand, a hem), it drips off: ``drip`` is the square metres a
  second that leave the joint so. Amounts move as areas: a thin joint below a broad one fills fast. Film above 1 runs
  on (or drips off) at once (a joint may be above 1 for the tick water comes to it). It dries to 1/e of itself in
  ``film_dry_s``.
- ``soak``: water taken in by what covers the joint (cloth, hair): only on the joints the model's entry names in
  ``water.soak`` (parts of joint names or humanoid bone names), the film soaks in at 1/``soak_s`` of itself a second,
  up to 1. What soaks also wicks: a joint that soaks draws water from each joint next to it that is wetter (that
  one's soak where it soaks too, its film where it does not: the scalp under the hair, the skin at a hem), whatever
  their heights, 1/e of the difference left in ``wick_s``. So water spreads along a strand and through cloth, and the
  hair over a wet head takes it in though it lies above the head's middle. It dries to 1/e of itself in
  ``soak_dry_s``.

What has soaked in weighs: ``water.weight`` of the model's entry gives parts of joint names (or humanoid bone names)
a weight each (0..1). An entity whose entry gives one gets ``JointGravity`` (articulation.py), and the ``part`` of each
joint whose name holds a part written (the first one) is its soak times that weight, so a joint soaked through feels
that part of its weight more: a strand of hair or a hem hangs lower while it is wet and rises as it dries. A joint no
part names feels none more (the trunk under wet cloth keeps its pose). An entry that names no joint, or gives each 0,
weighs nothing, and its entities get no ``JointGravity``. When the resource table is read again, the parts go back to
0 and are written as the table now gives, so an entry that weighs no more lets go of what it weighed.

"Lower" is along the world's -Y, taken into each model's frame (``LocalToWorld``), of the capsules' middles. Water below 1e-4 is taken as none,
so a dry joint is 0. The entity gets ``JointWater`` the first tick it has ``JointCapsules``.

Drops (``WaterDrops``, drops.py) are born where the film runs and from what drips off, slide down the capsules, go on
to the joints next to them and fall: the properties ``drop_pin``, ``drop_fall``, ``drop_speed`` and ``drop_births``.
The drops on the bodies move in steps, at most ``drop_hz`` a second of the world's time (a tick that reaches
``1 / drop_hz`` since the step before steps them over that time); between steps they go on along their slides and the
falling ones fall every tick (drops.py ``carry``). The film runs, soaks, wicks and dries every tick.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import numpy as np
from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort

from .articulation import (
    ARTICULATED,
    CONJUGATE,
    JOINT_CAPSULES,
    JOINT_GRAVITY,
    MAX_JOINTS,
    model_file,
    quat_rotate,
)
from .drops import WATER_DROPS, Bodies, DropRules, Drops, carry, ends_of, move, rewind
from .ecs import World
from .skeleton import read_joint_table
from .step import PHASE_UPDATE
from .system_node import SystemNode
from .systems import Context
from .touch import line_capsules

POUR = {"origin": slice(0, 3), "dir": slice(3, 6), "seconds": 6, "radius": 7}  # where each value of a pour row is
POUR_VALUES = 8
MAX_POURS = 8  # lines pouring at once, at most (a new one takes the place of the one with the least left)
NONE = 1e-4  # less water than this is none
JOINT_WATER = {"persist": True, "fields": {"film": {"dtype": "f32", "shape": [MAX_JOINTS]},
                                           "soak": {"dtype": "f32", "shape": [MAX_JOINTS]},
                                           "drip": {"dtype": "f32", "shape": [MAX_JOINTS]}}}


class ModelWater(NamedTuple):
    """What Water reads of a model: its joints' parents, the joints that soak, and the weight of what soaks."""

    parents: np.ndarray  # i64, one per joint (-1: a root)
    soaks: np.ndarray  # bools, one per joint
    weight: np.ndarray | None  # f32, one per joint: the part of its weight it feels more soaked through
    # (JointGravity), 0..1; None: the entry weighs no joint


@dataclass
class Pour:
    """A line pouring water (the model's frames are taken each tick: the line is in the world's)."""

    origin: np.ndarray
    way: np.ndarray  # unit
    left: float  # seconds
    radius: float  # metres


@dataclass(frozen=True)
class Surfaces:
    """An entity's joints as water sees them on one tick: each one's radius (n), area (n, m²; 0: it has no body, and
    holds no water) and height (n, m along the world's up, of its capsule's middle; the model's frame)."""

    radius: np.ndarray
    area: np.ndarray
    height: np.ndarray


def surfaces(a: np.ndarray, rot: np.ndarray, base: np.ndarray, tip: np.ndarray, radius: np.ndarray,
             up: np.ndarray) -> Surfaces:
    """The joints' capsules of ``JointCapsules`` (a, rot: the joints' frames; base, tip: the line in each joint's frame;
    radius), and ``up`` (the world's up in the model's frame). A joint is as high as its capsule's middle: water on a
    head runs to the strands that hang from it, though they start above the head's joint."""
    length = np.linalg.norm(tip - base, axis=1)
    area = np.where(radius > 0.0, 2.0 * np.pi * radius * length + 4.0 * np.pi * radius**2, 0.0)
    return Surfaces(radius, area, (a + quat_rotate(rot, (base + tip) * 0.5)) @ up)


def up_in(turn: np.ndarray) -> np.ndarray:
    """The world's up (+Y) in the frame turned by the unit rotation ``turn`` (x, y, z, w): the second row of its
    matrix."""
    x, y, z, w = (float(v) for v in turn)
    return np.array([2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)])


def capsule_ends(a: np.ndarray, rot: np.ndarray, base: np.ndarray, tip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each capsule's line in the model's frame: from ``base`` to ``tip`` (the joint's frame) of each joint at ``a``,
    turned by ``rot``."""
    n = len(a)
    ends = np.concatenate([a, a]) + quat_rotate(np.concatenate([rot, rot]), np.concatenate([base, tip]))
    return ends[:n], ends[n:]


def pour_shares(origin: np.ndarray, way: np.ndarray, ends: tuple[np.ndarray, np.ndarray], radius: np.ndarray,
                width: float) -> np.ndarray:
    """How the water of a stream (the line ``origin``, unit ``way``, ``width`` metres in radius; the model's frame)
    is shared between the joints' capsules (``ends``: each one's line, n × 3 twice; ``radius``: n), summing to 1 (all
    0 where it meets none): those it enters within ``width`` past the first it enters, the nearer the more."""
    shares = np.zeros(len(radius))
    has_body = radius > 0.0
    if not has_body.any() or width <= 0.0:
        return shares
    enter = np.full(len(radius), np.inf)
    enter[has_body] = line_capsules(origin, way, ends[0][has_body], ends[1][has_body], radius[has_body] + width)
    first = float(enter.min())
    if not np.isfinite(first):
        return shares
    near = np.clip(1.0 - (enter - first) / width, 0.0, 1.0)
    near[~np.isfinite(enter)] = 0.0
    return near / near.sum()


def neighbours(parents: np.ndarray, has_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each pair of joints next to each other (a joint and its parent) that both have a body, both ways: (from, to).
    Water does not run to a joint with no body (the end of a strand): it drips off the one above it."""
    child = np.flatnonzero((parents >= 0) & has_body)
    parent = parents[child]
    child, parent = child[has_body[parent]], parent[has_body[parent]]
    return np.concatenate([child, parent]), np.concatenate([parent, child])


def run_down(film: np.ndarray, body: Surfaces, edges: tuple[np.ndarray, np.ndarray], hold: float,
             part: float) -> tuple[np.ndarray, np.ndarray]:
    """The film after ``part`` (0..1) of the water above ``hold``, and all above 1, has run to the lower joints next to
    each joint, and the area of water (m²) each joint dripped off (where none next to it is lower)."""
    n = len(film)
    over = np.maximum(film - 1.0, 0.0)  # more than the surface holds: on at once
    out = (over + np.maximum(np.minimum(film, 1.0) - hold, 0.0) * part) * body.area  # m²
    start, end = edges
    drop = body.height[start] - body.height[end]
    lower = drop > 0.0
    start, end, drop = start[lower], end[lower], drop[lower]
    total = np.bincount(start, drop, n)
    moved = np.bincount(end, out[start] * drop / np.maximum(total[start], 1e-12), n)
    dripped = np.where(total > 0.0, 0.0, out)
    held = body.area > 0.0
    return np.where(held, film - (out - moved) / np.where(held, body.area, 1.0), 0.0), dripped


def soak_in(film: np.ndarray, soak: np.ndarray, soaks: np.ndarray, part: float) -> tuple[np.ndarray, np.ndarray]:
    """``part`` (0..1) of the film goes into the joints that soak (``soaks``, bools), as far as they take it (to 1)."""
    taken = np.where(soaks, np.minimum(film * part, 1.0 - soak), 0.0)
    return film - taken, soak + taken


def wick(film: np.ndarray, soak: np.ndarray, soaks: np.ndarray, area: np.ndarray,
         edges: tuple[np.ndarray, np.ndarray], part: float) -> tuple[np.ndarray, np.ndarray]:
    """The film and soak after each joint that soaks (``soaks``, bools) has drawn ``part`` (0..1) of the difference
    from each joint next to it (``edges``) that is wetter: that one's soak where it soaks too, its film where it does
    not. Amounts move as areas (``area``, m²; each pair toward the same amount); where a giver's pairs together would
    take more than ``part`` of what it has, each takes less by the same factor, so none gives more than it has. None
    soaks above 1."""
    n = len(film)
    start, end = edges
    into = soaks[end]
    start, end = start[into], end[into]
    if not len(start):
        return film, soak
    giver = np.where(soaks[start], soak[start], film[start])
    a, b = area[start], area[end]
    moved = part * np.maximum(giver - soak[end], 0.0) * a * b / (a + b)  # m², toward the same amount
    asked = np.bincount(start, moved, n)
    has = part * np.where(soaks, soak, film) * area
    moved *= np.minimum(1.0, has / np.maximum(asked, 1e-30))[start]
    held = np.where(area > 0.0, area, 1.0)
    out = np.bincount(start, moved, n) / held
    got = np.bincount(end, moved, n) / held
    return film - np.where(soaks, 0.0, out), np.minimum(soak - np.where(soaks, out, 0.0) + got, 1.0)


def dried(amount: np.ndarray, dt: float, dry_s: float) -> np.ndarray:
    """``amount`` after ``dt`` seconds of drying to 1/e of itself in ``dry_s``, less than ``NONE`` taken as 0."""
    amount = amount * np.exp(-dt / dry_s)
    return np.where(amount < NONE, 0.0, amount)


class WaterSystem(SystemNode):
    """Pour water on the Articulated entities along lines; on each joint it lies, runs down, drips off, soaks into
    what covers the joint and dries (JointWater)"""

    NODE_TYPE = "Water"
    PHASES = (PHASE_UPDATE,)
    COMPONENTS: ClassVar[dict] = {"Articulated": ARTICULATED, "JointCapsules": JOINT_CAPSULES,
                                  "JointWater": JOINT_WATER, "WaterDrops": WATER_DROPS, "LocalToWorld": {},
                                  "JointGravity": JOINT_GRAVITY}
    PROPERTIES: ClassVar[dict] = {
        "rate": {"description": "Square metres a second of surface a pouring stream wets through",
                 "data_type": "f64", "default_value": 0.3},
        "radius": {"description": "Metres a stream is in radius, where its row gives 0", "data_type": "f64",
                   "default_value": 0.05},
        "hold": {"description": "The film (0..1 of what a surface holds) above which water runs down",
                 "data_type": "f64", "default_value": 0.35},
        "run_s": {"description": "Seconds the water above hold takes to run to the joints below (1/e of it left)",
                  "data_type": "f64", "default_value": 0.4},
        "soak_s": {"description": "Seconds the film takes to soak into what covers a joint that soaks (1/e left)",
                   "data_type": "f64", "default_value": 3.0},
        "film_dry_s": {"description": "Seconds the film takes to dry to 1/e of itself", "data_type": "f64",
                       "default_value": 20.0},
        "soak_dry_s": {"description": "Seconds the water soaked in takes to dry to 1/e of itself", "data_type": "f64",
                       "default_value": 90.0},
        "wick_s": {"description": "Seconds a joint that soaks takes to draw the water of a wetter joint next to it "
                             "(1/e of the difference left)", "data_type": "f64", "default_value": 2.0},
        "drop_pin": {"description": "Metres a drop is in radius at least to slide down", "data_type": "f64",
                     "default_value": 0.0015},
        "drop_fall": {"description": "Metres a drop hanging under a body is in radius when it falls", "data_type": "f64",
                      "default_value": 0.0025},
        "drop_speed": {"description": "Metres a second a large drop slides down a wall", "data_type": "f64",
                       "default_value": 0.08},
        "drop_births": {"description": "Drops born a second on each square metre of a film running at its fullest",
                        "data_type": "f64", "default_value": 150.0},
        "drop_hz": {"description": "Steps a second of the world's time, at most, the drops on the bodies move in (each "
                               "over the time since the one before; between steps they go on along their slides)",
                    "data_type": "f64", "default_value": 20.0},
    }

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        inputs = {**doc.inputs, "pour": f"f32[{POUR_VALUES}]: line origin x y z, line direction x y z (the world's "
                                        "frame), seconds it pours, the stream's radius in metres (0: the property)"}
        return NodeDoc(description=doc.description, category=doc.category, inputs=inputs, outputs=doc.outputs)

    def __init__(self, name: str):
        super().__init__(name)
        self.rate, self.radius, self.hold, self.run_s = 0.3, 0.05, 0.35, 0.4
        self.soak_s, self.film_dry_s, self.soak_dry_s, self.wick_s = 3.0, 20.0, 90.0, 2.0
        self.drop_pin, self.drop_fall, self.drop_speed, self.drop_births = 0.0015, 0.0025, 0.08, 150.0
        self.drop_hz = 20.0
        self._fresh: list[Pour] = []  # arrived since the last tick
        self._pours: list[Pour] = []
        self._joints: dict[int, ModelWater | None] = {}  # model -> what is read of it; None: not read
        self._weighing = False  # a model read weighs a joint (JointGravity is given to its entities)
        self._edges: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # model -> its joints next to each other (neighbours)
        self._ends: dict[int, np.ndarray] = {}  # model -> the joints at each end of each joint's body (drops.ends_of)
        self._read_at: tuple = ()  # (world, epoch, resources_rev) the models were read for
        port = StaticTypeInputPort("pour", [name_to_port_value_type(f"f32[{POUR_VALUES}]")])
        port.subscribe(id(self), self._on_pour)
        self.inputs["pour"] = port

    def set_properties(self, properties: dict[str, PropertyDataType]):
        now = {"rate": self.rate, "radius": self.radius, "hold": self.hold, "run_s": self.run_s, "soak_s": self.soak_s,
               "film_dry_s": self.film_dry_s, "soak_dry_s": self.soak_dry_s, "wick_s": self.wick_s,
               "drop_pin": self.drop_pin, "drop_fall": self.drop_fall, "drop_speed": self.drop_speed,
               "drop_births": self.drop_births, "drop_hz": self.drop_hz}
        values = {k: float(properties.get(k, v)) for k, v in now.items()}  # type: ignore[arg-type]  # data_type f64
        if not (values["rate"] >= 0 and values["radius"] > 0 and 0 <= values["hold"] <= 1
                and min(values[k] for k in ("run_s", "soak_s", "film_dry_s", "soak_dry_s", "wick_s")) > 0
                and values["drop_fall"] >= values["drop_pin"] > 0 and values["drop_speed"] >= 0
                and values["drop_births"] >= 0 and values["drop_hz"] > 0):
            raise ValueError("rate, drop_speed and drop_births must be 0 or more, hold 0 to 1, radius, drop_hz and the "
                             "seconds above 0, and drop_fall drop_pin or more, above 0")
        self.rate, self.radius, self.hold, self.run_s = values["rate"], values["radius"], values["hold"], values["run_s"]
        self.soak_s, self.film_dry_s, self.soak_dry_s = values["soak_s"], values["film_dry_s"], values["soak_dry_s"]
        self.wick_s = values["wick_s"]
        self.drop_pin, self.drop_fall = values["drop_pin"], values["drop_fall"]
        self.drop_speed, self.drop_births = values["drop_speed"], values["drop_births"]
        self.drop_hz = values["drop_hz"]
        self.properties.update(properties)

    def _on_pour(self, values: list[PortValue]):
        if not values:
            return
        for row in np.asarray(values[0], dtype=np.float64).reshape(-1, POUR_VALUES):
            way = row[POUR["dir"]]
            size = float(np.linalg.norm(way))
            seconds, radius = float(row[POUR["seconds"]]), float(row[POUR["radius"]])
            if size > 1e-9 and seconds > 0.0 and np.isfinite(row).all():
                self._fresh.append(Pour(row[POUR["origin"]].copy(), way / size, seconds,
                                        radius if radius > 0.0 else self.radius))

    def run(self, world: World, ctx: Context) -> None:
        pours = sorted(self._pours + self._fresh, key=lambda p: p.left, reverse=True)[:MAX_POURS]
        self._fresh = []
        bodies = world.view("Articulated", "JointCapsules", "LocalToWorld")
        bodies = bodies[world.col("JointCapsules", "count")[bodies] > 0]
        self._read_models(world, ctx, bodies)
        for name in ("JointWater", "WaterDrops"):
            lacking = world.ids(bodies)[~world.has(name)[bodies]]
            if len(lacking):
                world.add(lacking, name)
        if self._weighing:  # read once with the models: a world whose models weigh nothing does none of this
            weighs = np.array([(m := self._joints.get(model)) is not None and m.weight is not None
                               for model in world.col("Articulated", "model")[bodies].tolist()], dtype=bool)
            given = bodies[weighs]
            lacking = world.ids(given)[~world.has("JointGravity")[given]]
            if len(lacking):
                world.add(lacking, "JointGravity")
        dt = max(float(ctx.dt), 0.0)
        for row in bodies.tolist():
            self._step(world, row, pours, dt, int(ctx.tick))
        for p in pours:
            p.left -= dt
        self._pours = [p for p in pours if p.left > 1e-9]

    def _step(self, world: World, row: int, pours: list[Pour], dt: float, tick: int) -> None:
        model = int(world.col("Articulated", "model")[row])
        joints = self._joints.get(model)
        n = int(world.col("JointCapsules", "count")[row])
        if joints is None or len(joints.parents) != n:
            return
        film_of, soak_of, drip_of = (world.col("JointWater", field)[row, :n] for field in ("film", "soak", "drip"))
        owed = world.col("WaterDrops", "owed")[row, :n]
        if (not pours and not film_of.any() and not soak_of.any() and (world.col("WaterDrops", "joint")[row] == -1).all()
                and not owed.any()):
            if drip_of.any():
                drip_of[:] = 0.0
            return
        parents, soaks = joints.parents, joints.soaks
        turn = world.col("LocalToWorld", "rot")[row].astype(np.float64)
        pos = world.col("LocalToWorld", "pos")[row].astype(np.float64)
        scale = max(float(world.col("LocalToWorld", "scale")[row, 0]), 1e-9)
        back = turn * CONJUGATE
        a, rot, base, tip, radius = (world.col("JointCapsules", field)[row, :n].astype(np.float64)
                                     for field in ("a", "rot", "base", "tip", "radius"))
        body = surfaces(a, rot, base, tip, radius, up_in(turn))
        edges = self._edges.get(model)
        if edges is None:
            edges = self._edges[model] = neighbours(parents, body.area > 0.0)
        film, soak = film_of.astype(np.float64), soak_of.astype(np.float64)
        if pours:
            ends = capsule_ends(a, rot, base, tip)
            held = np.where(body.area > 0.0, body.area, 1.0)
            for p in pours:
                shares = pour_shares(quat_rotate(back, p.origin - pos) / scale, quat_rotate(back, p.way), ends, radius,
                                     p.radius / scale)
                film += shares * self.rate * min(p.left, dt) / scale**2 / held
        film, dripped = run_down(film, body, edges, self.hold, 1.0 - float(np.exp(-dt / self.run_s)))
        if soaks.any():
            film, soak = soak_in(film, soak, soaks, 1.0 - float(np.exp(-dt / self.soak_s)))
            film, soak = wick(film, soak, soaks, body.area, edges, 1.0 - float(np.exp(-dt / self.wick_s)))
        ends = self._ends.get(model)
        if ends is None:
            ends = self._ends[model] = ends_of(a, rot, base, tip, radius, edges)
        across, thin = (world.col("JointCapsules", field)[row, :n].astype(np.float64) for field in ("across", "thin"))
        down = -up_in(turn)

        def height_of(points: np.ndarray) -> np.ndarray:
            return pos[1] + quat_rotate(np.broadcast_to(turn, (len(points), 4)), points * scale)[:, 1]

        drops = Drops(*(world.col("WaterDrops", field)[row]
                        for field in ("joint", "came", "at", "vel", "size", "age", "id", "drift")))
        since = world.col("WaterDrops", "since")
        carried = float(since[row])  # seconds since the drops' last step (they were carried along their drift)
        if dt > 0.0 and carried + dt >= (1.0 - 1e-6) / self.drop_hz:
            rules = DropRules(self.drop_pin, self.drop_fall, self.drop_speed, self.drop_births, self.hold,
                              self.film_dry_s)
            births = world.col("WaterDrops", "births")
            rewind(drops, carried)
            gathered = dripped + owed if carried > 0.0 else dripped
            film, births[row] = move(drops, Bodies(a, rot, base, tip, across, thin, radius, body.area, ends), film,
                                     gathered, down, rules, carried + dt, tick, int(births[row]), height_of, dt)
            since[row], owed[:] = 0.0, 0.0
        elif dt > 0.0:
            carry(drops, down, dt, height_of)
            since[row] = carried + dt
            owed += dripped
        film_of[:] = dried(film, dt, self.film_dry_s)
        soak_of[:] = dried(soak, dt, self.soak_dry_s)
        drip_of[:] = dripped * scale**2 / dt if dt > 0.0 else 0.0
        if joints.weight is not None:
            world.col("JointGravity", "part")[row, :n] = soak_of * joints.weight

    def _read_models(self, world: World, ctx: Context, bodies: np.ndarray) -> None:
        """Read the joints of each model of ``bodies`` not read yet (once per reading of the resource table): the
        parents, in the joints' order of ``JointCapsules`` (``read_joint_table``), the joints its entry's
        ``water.soak`` names and its ``water.weight``."""
        at = (ctx.world_id, ctx.epoch, ctx.resources_rev)
        if at != self._read_at:
            self._read_at = at
            self._joints.clear()
            self._weighing = False
            weighed = bodies[world.has("JointGravity")[bodies]]  # weighed again as the table now gives: a model that
            world.col("JointGravity", "part")[weighed] = 0.0  # weighs no more lets go of what it weighed
            self._edges.clear()
            self._ends.clear()
        for model in set(world.col("Articulated", "model")[bodies].tolist()) - self._joints.keys():
            joints = None
            try:
                entry = ctx.resources["model_defs"][int(model)]
                parts, weights = water_entry(entry.get("water", {}))
                table = read_joint_table(model_file(ctx, int(model)))
                bone_of = {j: bone for bone, j in table.humanoid.items()}
                names = [(name, bone_of.get(i, "")) for i, name in enumerate(table.names)]  # each joint's two names
                soaks = np.array([any(part in name or part in bone for part in parts) for name, bone in names],
                                 dtype=bool)
                weight = np.array([next((w for part, w in weights.items() if part in name or part in bone), 0.0)
                                   for name, bone in names], dtype=np.float32)
                joints = ModelWater(np.array(table.parents, dtype=np.int64), soaks, weight if weight.any() else None)
                self._weighing = self._weighing or joints.weight is not None
            except (OSError, ValueError, KeyError) as e:
                self._warn_once(f"model {model}", "model %d's joints are not read (it stays dry): %s", model, e)
            self._joints[int(model)] = joints


def water_entry(water) -> tuple[tuple[str, ...], dict[str, float]]:
    """What a model entry's ``water`` gives (a dict with ``soak``, a list of names, and ``weight``, a dict of names to
    0..1): the parts of joint names whose joints soak, and the parts whose soak weighs with their weight (none when not
    written); ValueError for another form."""
    if not isinstance(water, dict) or set(water) - {"soak", "weight"}:
        raise ValueError("'water' is a dict of 'soak' and 'weight'")
    parts, weights = water.get("soak", []), water.get("weight", {})
    if not (isinstance(parts, list) and all(isinstance(s, str) and s for s in parts)):
        raise ValueError("'water.soak' must be a list of names")
    if not (isinstance(weights, dict) and all(isinstance(k, str) and k and not isinstance(w, bool)
                                              and isinstance(w, int | float) and 0.0 <= w <= 1.0
                                              for k, w in weights.items())):
        raise ValueError("'water.weight' must be a dict of names to numbers from 0 to 1")
    return tuple(parts), {k: float(w) for k, w in weights.items()}
