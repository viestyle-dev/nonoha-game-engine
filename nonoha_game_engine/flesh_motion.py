"""How the flesh of the Articulated entities moves with their bones: ``Flesh`` (late).

A bone is hard and turns at its joint; the flesh on it is soft and keeps its volume. Where a joint bends, the flesh on
the inner side of the bend is pressed together between the bone above and the bone below, and it gathers there and
bulges out: it does not sink into the bone as a skin that only follows the bones does. ``Flesh`` gives each joint how
far the flesh at its bend is pushed out (``JointFlesh.fold``, metres), and a page moves the skin by it where the bend's
inner side is (it finds the side from the pose it draws: it computes no amount).

- The joints that fold are those with a VRM humanoid bone name, a humanoid bone above them and the flesh read from the
  model under them (``flesh.flesh_depths``). The bone above a joint runs from the humanoid joint above it to the
  joint; the bone below, from the joint to the mean of the humanoid joints next below it (an end bone, such as a
  finger's last: on along the bone above).
- How far a joint is bent is the cosine of the angle between its two bones: at rest ``c0``, now ``c`` (the bone below
  turned by the joint's ``JointPose`` rotation, in the joint's frame at rest). ``bend = max(c0 - c, 0) / 2``: 0 at the
  rest's angle (and opened past it), ``sin²(θ/2)`` for a joint straight at rest bent θ (0.5 at 90°, 0.85 at 135°, 1
  folded back). ``c = a · R(q) b`` for the bone above ``a`` and below ``b`` is a quadratic form of the rotation ``q``,
  so the form of each joint is made once, when the model is read (``bend_forms``), and a tick takes ``qᵀ M q``: not a
  turn of each bone (on the 53 joints of a model, about a quarter of the time).
- The flesh of a joint is the depth of its flesh where it is deep around the joint: the ``SOFT``
  quantile of the flesh depths of the vertices of its own bone and the bone above within ``REACH`` times the joint's
  radius of it (the radius: the ``RING`` quantile of their distances from the joint, the skin around the joint being
  the nearest). An elbow's or a knee's inner side is the soft one, so this is the flesh a bend presses together; a
  finger's is thin, and its fold small.
- ``fold = gain × bend × flesh``.

Soft flesh also sways on its bone: when the bone starts or stops, the flesh on it goes on a little and swings back, and
where a finger presses it and lets go, it gives and springs back. ``Flesh`` gives each joint how far its flesh stands
off where its bone holds it (``JointFlesh.jiggle``, metres in the model's frame), and a page moves the skin by it, more
where the flesh is deep (it finds where from the model's vertices: it computes no amount).

- The joints that sway are the humanoid joints with vertices of their own that the model entry's ``flesh.soft``
  (``{part of a joint name or a humanoid bone name: 0..1}``) weighs; an entry with no ``flesh`` sways nowhere. Every
  joint whose vertices are a swaying joint's flesh (a twist joint under it, as ``rest_skin`` gives) carries its sway.
- The flesh of a joint is a mass on a spring to the bone of ``jiggle_hz`` and ``jiggle_damping`` ratio, at its middle:
  on the bone, between the joint and the mean of the humanoid joints next below it, where the middle of its vertices
  is at rest (the joint itself where none is below). Its shift ``x`` (model's frame) from where the bone holds it goes
  ``x'' = -ω² (x - x_press) - 2 ζ ω x' - a``, ``a`` the acceleration of the middle as the bone carries it
  (``JointCapsules``: the joints' places after the tick, and the world's time of them; the second difference of its
  places, so gravity, which the flesh at rest already hangs under, is not in it). Over a tick ``a`` and ``x_press`` are
  held, so the spring is solved exactly (a 2 × 2 of ``dt``: ``spring_step``), and it never stands off further than
  ``jiggle_share`` of the flesh (the ``SOFT`` quantile of the depths of its vertices).
- A dent on a swaying joint (``Dents``), or on a joint whose vertices are its flesh (a twist bone), pushes the flesh's
  middle away from it by ``jiggle_press`` of its depth (``x_press``), so the flesh gives while a finger presses and
  swings back when it lets go.
- ``jiggle`` of a joint is ``weight × x``: the skin moves by it where the bones have put it. A tick whose time does
  not move on (a world held still) keeps the sway; a gap of more than ``MAX_GAP`` seconds starts it again from
  rest.

The entity gets ``JointFlesh`` the first tick it has ``JointPose``. Run it after ``Articulation`` (late), so it reads
the pose of the tick.
"""

from __future__ import annotations

import math
from typing import ClassVar, NamedTuple

import numpy as np
from nonoha_core.data_type import PropertyDataType

from .articulation import (
    ARTICULATED,
    DENTS,
    JOINT_CAPSULES,
    JOINT_POSE,
    MAX_DENTS,
    MAX_JOINTS,
    model_file,
    quat_mul,
    quat_rotate,
)
from .ecs import World
from .flesh import flesh_depths
from .skeleton import JointTable, read_joint_table
from .step import PHASE_LATE
from .system_node import SystemNode
from .systems import Context

RING = 0.1  # the quantile of the distances from a joint of the vertices around it that is its radius
REACH = 1.5  # the vertices within this many radii of a joint are the flesh around it
SOFT = 0.75  # the quantile of their flesh depths that is the flesh a bend presses together
MAX_GAP = 0.25  # seconds: a tick further from the one before starts the sway again from rest
JOINT_FLESH = {"persist": True, "fields": {
    "fold": {"dtype": "f32", "shape": [MAX_JOINTS]},
    "jiggle": {"dtype": "f32", "shape": [MAX_JOINTS, 3]},  # what a page draws: metres in the model's frame
    # the sway's state, for each humanoid joint that sways (model's frame): the flesh's shift off its bone and its
    # speed, where the bone held the flesh's middle and how fast that moved, how many ticks of it are known (0, 1, 2)
    # and the world's time of the last
    "shift": {"dtype": "f32", "shape": [MAX_JOINTS, 3]},
    "shift_speed": {"dtype": "f32", "shape": [MAX_JOINTS, 3]},
    "centre": {"dtype": "f32", "shape": [MAX_JOINTS, 3]},
    "centre_speed": {"dtype": "f32", "shape": [MAX_JOINTS, 3]},
    "known": {"dtype": "u8"},
    "time": {"dtype": "f64"},
}}


class ModelFolds(NamedTuple):
    """What is read of a model: the joints that fold, the bone below each in its frame at rest (unit), the cosine of
    the angle between its two bones at rest, the bone above each in the joint's frame at rest (unit), its flesh
    (metres), and the form of the cosine between its two bones (``bend_forms`` of below and above)."""

    joints: np.ndarray
    below: np.ndarray
    rest_cos: np.ndarray
    above: np.ndarray
    flesh: np.ndarray
    forms: np.ndarray


def rest_frames(table: JointTable) -> tuple[np.ndarray, np.ndarray]:
    """Each joint's position and rotation (x y z w) in the model's frame at rest."""
    n = len(table)
    positions, rotations = np.zeros((n, 3)), np.zeros((n, 4))
    offsets, rests = np.asarray(table.offsets, dtype=np.float64), np.asarray(table.rotations, dtype=np.float64)
    for i, up in enumerate(table.parents):  # parents come first
        if up < 0:
            positions[i], rotations[i] = offsets[i], rests[i]
        else:
            positions[i] = positions[up] + quat_rotate(rotations[up], offsets[i])
            rotations[i] = quat_mul(rotations[up], rests[i])
    return positions, rotations


def bend_forms(below: np.ndarray, above: np.ndarray) -> np.ndarray:
    """For each joint (k × 4 × 4), the symmetric ``M`` with ``qᵀ M q = above · R(q) below`` for a unit rotation ``q``
    (x y z w), ``below`` and ``above`` its bones in its frame at rest (k × 3). ``R(q) b = (w² − u·u) b + 2 (u·b) u +
    2 w (u × b)``, so ``M`` is ``a bᵀ + b aᵀ − (a·b) I`` for ``u uᵀ``, ``a·b`` for ``w²`` and ``b × a`` for ``u w``."""
    ab = np.einsum("ij,ij->i", above, below)
    forms = np.zeros((len(below), 4, 4))
    forms[:, :3, :3] = (above[:, :, None] * below[:, None, :] + below[:, :, None] * above[:, None, :]
                        - ab[:, None, None] * np.eye(3))
    forms[:, 3, 3] = ab
    forms[:, :3, 3] = forms[:, 3, :3] = np.cross(below, above)
    return forms


def bends(rotations: np.ndarray, forms: np.ndarray, rest_cos: np.ndarray) -> np.ndarray:
    """How far each joint is bent past its rest (0..1, see the module): ``rotations`` (k × 4) its pose relative to
    rest, ``forms`` its ``bend_forms`` (k × 4 × 4), ``rest_cos`` the cosine between its bones at rest."""
    now = np.einsum("kj,kj->k", np.einsum("ki,kij->kj", rotations, forms), rotations)
    return np.maximum(rest_cos - now, 0.0) * 0.5


class RestSkin(NamedTuple):
    """A model at rest, in its frame: each joint's position and rotation (x y z w), the humanoid joint its vertices are
    the flesh of (a twist joint: the one above it; -1 under a spring or above every humanoid bone) and the vertices it
    carries most (count × 3)."""

    positions: np.ndarray
    rotations: np.ndarray
    owner: list[int]
    placed: list[np.ndarray]


def rest_skin(table: JointTable) -> RestSkin:
    """``table``'s joints and vertices at rest (RestSkin)."""
    n = len(table)
    positions, rotations = rest_frames(table)
    bones = set(table.humanoid.values())
    springs = set(table.springs)
    owner = [-1] * n
    for i, up in enumerate(table.parents):  # parents come first
        owner[i] = -1 if i in springs else i if i in bones else owner[up] if up >= 0 else -1
    skin = [table.skin[i] if i < len(table.skin) else np.zeros((0, 3)) for i in range(n)]
    placed = [positions[i] + quat_rotate(np.broadcast_to(rotations[i], (len(skin[i]), 4)), skin[i]) if len(skin[i])
              else np.zeros((0, 3)) for i in range(n)]
    return RestSkin(positions, rotations, owner, placed)


def model_folds(table: JointTable) -> ModelFolds:
    """The joints of a model that fold, with their bones and flesh (see the module)."""
    n = len(table)
    positions, rotations, owner, placed = rest_skin(table)
    bone_of = {j: bone for bone, j in table.humanoid.items()}
    above_of = {j: owner[table.parents[j]] if table.parents[j] >= 0 else -1 for j in bone_of}
    below_of: dict[int, list[int]] = {j: [] for j in bone_of}
    for j, up in above_of.items():
        if up >= 0:
            below_of[up].append(j)
    depths = flesh_depths(placed, positions, table.parents, table.humanoid, table.springs)
    joints, below, above, rest_cos, flesh = [], [], [], [], []
    for j in sorted(bone_of):
        up = above_of[j]
        if up < 0:
            continue
        way_in = positions[j] - positions[up]
        if float(np.linalg.norm(way_in)) < 1e-6:
            continue
        ends = below_of[j]
        way_out = np.mean([positions[k] for k in ends], axis=0) - positions[j] if ends else way_in
        if float(np.linalg.norm(way_out)) < 1e-6:
            way_out = way_in
        mine = [i for i in range(n) if owner[i] in (j, up) and len(placed[i])]
        if not mine:
            continue
        points = np.concatenate([placed[i] for i in mine])
        depth = np.concatenate([depths[i] for i in mine])
        apart = np.linalg.norm(points - positions[j], axis=1)
        near = (apart <= REACH * float(np.quantile(apart, RING))) & np.isfinite(depth)
        if not near.any():
            continue
        back = rotations[j] * np.array([-1.0, -1.0, -1.0, 1.0])  # the model's frame to the joint's at rest
        a = quat_rotate(back, way_in / np.linalg.norm(way_in))
        b = quat_rotate(back, way_out / np.linalg.norm(way_out))
        joints.append(j)
        below.append(b)
        above.append(a)
        rest_cos.append(float(a @ b))
        flesh.append(float(np.quantile(depth[near], SOFT)))
    below_of_joints, above_of_joints = np.array(below).reshape(-1, 3), np.array(above).reshape(-1, 3)
    return ModelFolds(np.array(joints, dtype=np.int64), below_of_joints, np.array(rest_cos, dtype=np.float64),
                      above_of_joints, np.array(flesh, dtype=np.float64), bend_forms(below_of_joints, above_of_joints))


class ModelSways(NamedTuple):
    """What is read of a model for the sway: the humanoid joints that sway (k); where the middle of each one's flesh is
    carried, as a weighting of the joints' places (k × n: on its bone, between the joint and the mean of the humanoid
    joints next below it, where the middle of its vertices is at rest); its flesh (metres, k) and weight (0..1, k); the
    joints that carry a sway (m: the swaying joint itself and the joints whose vertices are its flesh) and the sway each
    carries (m, a number of the k), and the sway each of those joints carries, by joint."""

    joints: np.ndarray
    carry: np.ndarray
    flesh: np.ndarray
    weight: np.ndarray
    carriers: np.ndarray
    carried: np.ndarray
    sway_of: dict[int, int]  # a joint that carries a sway (a carrier) -> its number of the k


NO_SWAYS = ModelSways(np.zeros(0, dtype=np.int64), np.zeros((0, 0)), np.zeros(0), np.zeros(0),
                      np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), {})


def flesh_entry(flesh) -> dict[str, float]:
    """What a model entry's ``flesh`` gives (``{"soft": {part: 0..1}}``, optional): the weight of each part of a
    joint name or humanoid bone name; ValueError for another form."""
    if not isinstance(flesh, dict) or set(flesh) - {"soft"}:
        raise ValueError("'flesh' is a dict of 'soft'")
    soft = flesh.get("soft", {})
    if not (isinstance(soft, dict) and all(isinstance(k, str) and k and not isinstance(w, bool)
                                           and isinstance(w, int | float) and 0.0 <= w <= 1.0 for k, w in soft.items())):
        raise ValueError("'flesh.soft' must be a dict of names to numbers from 0 to 1")
    return {k: float(w) for k, w in soft.items()}


def model_sways(table: JointTable, soft: dict[str, float]) -> ModelSways:
    """The joints of a model that sway, by the weights of ``soft`` (see the module): none with no weight."""
    if not any(soft.values()):
        return NO_SWAYS
    n = len(table)
    positions, _, owner, placed = rest_skin(table)
    bone_of = {j: bone for bone, j in table.humanoid.items()}
    below_of: dict[int, list[int]] = {j: [] for j in bone_of}
    for j in bone_of:
        up = owner[table.parents[j]] if table.parents[j] >= 0 else -1
        if up in below_of:
            below_of[up].append(j)
    depths = flesh_depths(placed, positions, table.parents, table.humanoid, table.springs)
    joints, carry, flesh, weight = [], [], [], []
    for j in sorted(bone_of):
        w = next((w for part, w in soft.items() if part in table.names[j] or part in bone_of[j]), 0.0)
        mine = [i for i in range(n) if owner[i] == j and len(placed[i])]
        if w <= 0.0 or not mine:
            continue
        depth = np.concatenate([depths[i] for i in mine])
        depth = depth[np.isfinite(depth)]
        if not len(depth):
            continue
        row = np.zeros(n)
        ends = below_of[j]
        bone = np.mean([positions[k] for k in ends], axis=0) - positions[j] if ends else np.zeros(3)
        along = float(bone @ bone)
        middle = np.concatenate([placed[i] for i in mine]).mean(axis=0) - positions[j]
        share = min(max(float(middle @ bone) / along, 0.0), 1.0) if along > 1e-12 else 0.0
        row[j] = 1.0 - share
        for k in ends:
            row[k] += share / len(ends)
        joints.append(j)
        carry.append(row)
        flesh.append(float(np.quantile(depth, SOFT)))
        weight.append(w)
    if not joints:
        return NO_SWAYS
    number = {j: k for k, j in enumerate(joints)}
    carriers = [i for i in range(n) if owner[i] in number]
    sway_of = {i: number[owner[i]] for i in carriers}
    return ModelSways(np.array(joints, dtype=np.int64), np.array(carry), np.array(flesh, dtype=np.float64),
                      np.array(weight, dtype=np.float64), np.array(carriers, dtype=np.int64),
                      np.array(list(sway_of.values()), dtype=np.int64), sway_of)


def spring_step(hz: float, damping: float, dt: float) -> np.ndarray:
    """The 2 × 2 that takes (offset, speed) of a spring of ``hz`` and ``damping`` ratio ``dt`` seconds on, from its
    rest (the exact solution: any ``dt``, no steps)."""
    omega = 2.0 * math.pi * hz
    z = damping
    decay = math.exp(-z * omega * dt)
    if z < 1.0 - 1e-6:
        wd = omega * math.sqrt(1.0 - z * z)
        c, s = math.cos(wd * dt), math.sin(wd * dt)
        return decay * np.array([[c + z * omega * s / wd, s / wd],
                                 [-omega * omega * s / wd, c - z * omega * s / wd]])
    if z <= 1.0 + 1e-6:  # critically damped
        return decay * np.array([[1.0 + omega * dt, dt], [-omega * omega * dt, 1.0 - omega * dt]])
    r = omega * math.sqrt(z * z - 1.0)
    ch, sh = math.cosh(r * dt), math.sinh(r * dt)
    return decay * np.array([[ch + z * omega * sh / r, sh / r], [-omega * omega * sh / r, ch - z * omega * sh / r]])


class ModelFlesh(NamedTuple):
    """What is read of a model: its joints that fold and its joints that sway."""

    folds: ModelFolds
    sways: ModelSways


JIGGLE = {"jiggle_hz": 6.0, "jiggle_damping": 0.35, "jiggle_share": 0.3, "jiggle_press": 0.3}


class FleshSystem(SystemNode):
    """How the flesh moves with the bones of the Articulated entities: where a joint bends, how far the flesh pressed
    together on its inner side is pushed out (JointFlesh.fold), and how far soft flesh sways off its bone
    (JointFlesh.jiggle)"""

    NODE_TYPE = "Flesh"
    PHASES = (PHASE_LATE,)
    COMPONENTS: ClassVar[dict] = {"Articulated": ARTICULATED, "JointPose": JOINT_POSE, "JointFlesh": JOINT_FLESH,
                                  "JointCapsules": JOINT_CAPSULES, "Dents": DENTS}
    PROPERTIES: ClassVar[dict] = {
        "gain": {"description": "How far the flesh at a joint folded back is pushed out, as a share of its flesh",
                 "data_type": "f64", "default_value": 1.0},
        "jiggle_hz": {"description": "The frequency of soft flesh swaying on its bone", "data_type": "f64",
                      "default_value": JIGGLE["jiggle_hz"]},
        "jiggle_damping": {"description": "The damping ratio of soft flesh swaying on its bone", "data_type": "f64",
                           "default_value": JIGGLE["jiggle_damping"]},
        "jiggle_share": {"description": "How far soft flesh sways off its bone at most, as a share of its flesh",
                         "data_type": "f64", "default_value": JIGGLE["jiggle_share"]},
        "jiggle_press": {"description": "How far a dent pushes the flesh of its joint, as a share of its depth",
                         "data_type": "f64", "default_value": JIGGLE["jiggle_press"]},
    }

    def __init__(self, name: str):
        super().__init__(name)
        self.gain = 1.0
        self.jiggle = dict(JIGGLE)
        self._step_dt = -1.0  # the dt of _step
        self._step = (1.0, 0.0, 0.0, 1.0)  # spring_step of the jiggle values and _step_dt, its terms in rows
        self._models: dict[int, ModelFlesh | None] = {}  # model -> what is read of it; None: not read
        self._read_at: tuple = ()  # (world, epoch, resources_rev) the models were read for

    def set_properties(self, properties: dict[str, PropertyDataType]):
        gain = float(properties.get("gain", self.gain))  # type: ignore[arg-type]  # data_type f64
        if not gain >= 0.0:
            raise ValueError("gain must be 0 or more")
        jiggle = {k: float(properties.get(k, v)) for k, v in self.jiggle.items()}  # type: ignore[arg-type]  # f64
        if not jiggle["jiggle_hz"] > 0.0:
            raise ValueError("jiggle_hz must be more than 0")
        if not all(jiggle[k] >= 0.0 for k in ("jiggle_damping", "jiggle_share", "jiggle_press")):
            raise ValueError("jiggle_damping, jiggle_share and jiggle_press must be 0 or more")
        self.gain = gain
        self.jiggle = jiggle
        self._step_dt = -1.0
        self.properties.update(properties)

    def run(self, world: World, ctx: Context) -> None:
        rows = world.view("Articulated", "JointPose")
        rows = rows[world.col("JointPose", "count")[rows] > 0]
        lacking = rows[~world.has("JointFlesh")[rows]]
        if len(lacking):  # only the first tick of an entity: its ids are not looked up on the others
            world.add(world.ids(lacking), "JointFlesh")
        self._read_models(world, ctx, rows)
        fold = world.col("JointFlesh", "fold")
        counts = world.col("JointPose", "count")
        capsules, dented = world.has("JointCapsules"), world.has("Dents")
        for row in rows.tolist():
            model = self._models.get(int(world.col("Articulated", "model")[row]))
            fold[row] = 0.0
            if model is None:
                continue  # not read: no fold, no sway
            folds, sways = model
            if len(folds.joints) and int(counts[row]) > int(folds.joints[-1]):  # else another model's joints
                rot = world.col("JointPose", "rot")[row, folds.joints].astype(np.float64)
                fold[row, folds.joints] = self.gain * folds.flesh * bends(rot, folds.forms, folds.rest_cos)
            if len(sways.joints) and capsules[row] and int(counts[row]) > int(sways.carriers[-1]):
                self._sway(world, row, sways, bool(dented[row]))

    def _sway(self, world: World, row: int, sways: ModelSways, dented: bool) -> None:
        """Move the flesh of the swaying joints of ``row`` on to the time of its frames, and write ``jiggle``."""
        k = len(sways.joints)
        flesh = world.col("JointFlesh", "jiggle")
        frames_at = float(world.col("JointCapsules", "time")[row])
        centre = sways.carry @ world.col("JointCapsules", "a")[row, :sways.carry.shape[1]]
        shift_of, speed_of = world.col("JointFlesh", "shift"), world.col("JointFlesh", "shift_speed")
        centre_of, centre_speed_of = world.col("JointFlesh", "centre"), world.col("JointFlesh", "centre_speed")
        known, time = world.col("JointFlesh", "known"), world.col("JointFlesh", "time")
        dt = frames_at - float(time[row])
        if dt == 0.0 and int(known[row]):
            return  # the frames have not moved on (a world held still): the sway is kept
        if int(known[row]) == 0 or not 0.0 < dt <= MAX_GAP:  # the first tick, or after a gap: from rest
            shift_of[row, :k] = speed_of[row, :k] = centre_speed_of[row, :k] = 0.0
            known[row] = 1
        else:
            speed = (centre - centre_of[row, :k]) / dt
            if int(known[row]) == 1:
                known[row] = 2
            else:
                carried = (speed - centre_speed_of[row, :k]) / dt  # the acceleration the bone gives the middle
                omega = 2.0 * math.pi * self.jiggle["jiggle_hz"]
                rest = carried * (-1.0 / (omega * omega))  # where it would settle
                if dented:
                    rest += self._pressed(world, row, sways, centre)
                if dt != self._step_dt:
                    self._step_dt = dt
                    (a, b), (c, d) = spring_step(self.jiggle["jiggle_hz"], self.jiggle["jiggle_damping"], dt).tolist()
                    self._step = (a, b, c, d)
                a, b, c, d = self._step
                off, shift_speed = shift_of[row, :k] - rest, speed_of[row, :k].astype(np.float64)
                shift = rest + a * off + b * shift_speed
                shift_speed = c * off + d * shift_speed
                most = self.jiggle["jiggle_share"] * sways.flesh
                far = np.sqrt(np.einsum("ij,ij->i", shift, shift))
                over = far > most
                if over.any():  # the flesh stops it: no further, and not moving on outward
                    out = shift[over] / far[over, None]
                    shift[over] = out * most[over, None]
                    shift_speed[over] -= np.maximum(np.einsum("ij,ij->i", shift_speed[over], out), 0.0)[:, None] * out
                shift_of[row, :k], speed_of[row, :k] = shift, shift_speed
            centre_speed_of[row, :k] = speed
        centre_of[row, :k] = centre
        time[row] = frames_at
        flesh[row] = 0.0
        flesh[row, sways.carriers] = shift_of[row, sways.carried] * sways.weight[sways.carried, None]

    def _pressed(self, world: World, row: int, sways: ModelSways, centre: np.ndarray) -> np.ndarray | float:
        """Where the dents on the joints that carry a sway of ``row`` push the flesh's middle (k × 3, model's frame;
        0: none): each, away from its point by ``jiggle_press`` of its depth. A dent on a joint whose vertices are a
        swaying joint's flesh (a forearm's twist bone) pushes that joint's flesh."""
        joint = world.col("Dents", "joint")[row, :MAX_DENTS].tolist()
        sway_of = sways.sway_of
        held = [d for d, j in enumerate(joint) if j in sway_of]
        if not held or self.jiggle["jiggle_press"] <= 0.0:
            return 0.0
        rest = np.zeros((len(sways.joints), 3))
        for d in held:
            j, depth = joint[d], float(world.col("Dents", "depth")[row, d])
            if depth <= 0.0:
                continue
            turn = world.col("JointCapsules", "rot")[row, j].astype(np.float64)
            point = world.col("JointCapsules", "a")[row, j] + quat_rotate(turn, world.col("Dents", "point")[row, d]
                                                                          .astype(np.float64))
            away = point - centre[sway_of[j]]
            far = float(np.linalg.norm(away))
            if far > 1e-6:
                rest[sway_of[j]] -= self.jiggle["jiggle_press"] * depth * away / far
        return rest

    def _read_models(self, world: World, ctx: Context, rows: np.ndarray) -> None:
        """Read each model of ``rows`` not read yet (once per reading of the resource table)."""
        at = (ctx.world_id, ctx.epoch, ctx.resources_rev)
        if at != self._read_at:
            self._read_at = at
            self._models.clear()
        for model in set(world.col("Articulated", "model")[rows].tolist()) - self._models.keys():
            read = None
            try:
                entry = ctx.resources["model_defs"][int(model)]
                soft = flesh_entry(entry.get("flesh", {}))
                table = read_joint_table(model_file(ctx, int(model)))
                read = ModelFlesh(model_folds(table), model_sways(table, soft))
            except (OSError, ValueError, KeyError) as e:
                self._warn_once(f"model {model}", "model %d's joints are not read (its flesh does not fold or sway): %s",
                                model, e)
            self._models[int(model)] = read
