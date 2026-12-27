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

The entity gets ``JointFlesh`` the first tick it has ``JointPose``. Run it after ``Articulation`` (late), so it reads
the pose of the tick.
"""

from __future__ import annotations

from typing import ClassVar, NamedTuple

import numpy as np
from nonoha_core.data_type import PropertyDataType

from .articulation import (
    ARTICULATED,
    JOINT_POSE,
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
JOINT_FLESH = {"persist": True, "fields": {"fold": {"dtype": "f32", "shape": [MAX_JOINTS]}}}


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


class FleshSystem(SystemNode):
    """How the flesh moves with the bones of the Articulated entities: where a joint bends, how far the flesh pressed
    together on its inner side is pushed out (JointFlesh.fold)"""

    NODE_TYPE = "Flesh"
    PHASES = (PHASE_LATE,)
    COMPONENTS: ClassVar[dict] = {"Articulated": ARTICULATED, "JointPose": JOINT_POSE, "JointFlesh": JOINT_FLESH}
    PROPERTIES: ClassVar[dict] = {
        "gain": {"description": "How far the flesh at a joint folded back is pushed out, as a share of its flesh",
                 "data_type": "f64", "default_value": 1.0},
    }

    def __init__(self, name: str):
        super().__init__(name)
        self.gain = 1.0
        self._models: dict[int, ModelFolds | None] = {}  # model -> what is read of it; None: not read
        self._read_at: tuple = ()  # (world, epoch, resources_rev) the models were read for

    def set_properties(self, properties: dict[str, PropertyDataType]):
        gain = float(properties.get("gain", self.gain))  # type: ignore[arg-type]  # data_type f64
        if not gain >= 0.0:
            raise ValueError("gain must be 0 or more")
        self.gain = gain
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
        for row in rows.tolist():
            model = self._models.get(int(world.col("Articulated", "model")[row]))
            fold[row] = 0.0
            if model is None or len(model.joints) == 0 or int(counts[row]) <= int(model.joints[-1]):
                continue  # not read, or another model's joints: no fold
            rot = world.col("JointPose", "rot")[row, model.joints].astype(np.float64)
            fold[row, model.joints] = self.gain * model.flesh * bends(rot, model.forms, model.rest_cos)

    def _read_models(self, world: World, ctx: Context, rows: np.ndarray) -> None:
        """Read each model of ``rows`` not read yet (once per reading of the resource table)."""
        at = (ctx.world_id, ctx.epoch, ctx.resources_rev)
        if at != self._read_at:
            self._read_at = at
            self._models.clear()
        for model in set(world.col("Articulated", "model")[rows].tolist()) - self._models.keys():
            read = None
            try:
                read = model_folds(read_joint_table(model_file(ctx, int(model))))
            except (OSError, ValueError, KeyError) as e:
                self._warn_once(f"model {model}", "model %d's joints are not read (its flesh does not fold): %s",
                                model, e)
            self._models[int(model)] = read
