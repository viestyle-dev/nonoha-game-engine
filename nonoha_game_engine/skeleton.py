"""The joint table of a skinned model (glTF, glb, VRM 0.x and 1.0), and the resource table's list ``models``.

- ``read_gltf(path)``: the JSON of a ``.gltf`` file, or the JSON chunk of a ``.glb`` (``.vrm`` is a glb).
- ``joint_table(doc, spring_names)``: every joint of every skin, parents before children (``JointTable``). A joint's
  rest transform is taken in its parent joint's frame, through the nodes between them that are not joints. A node with
  a ``matrix`` or a scale other than 1 is not read (ValueError). Springs are the joints a VRM lists for its secondary
  motion (VRM 1.0: the joints of ``VRMC_springBone``; VRM 0.x: the bones of ``secondaryAnimation`` and the joints under
  them) and the joints whose name holds one of ``spring_names``. Constraints are the joints' ``VRMC_node_constraint``
  (roll, aim, rotation; ``joint_constraints``) whose source is a joint too, in the order they are solved; a constraint
  that is not one of the three, has an axis or weight out of the extension's range, or constraints that wait on each
  other: ValueError. ``undrawn`` are the joints that no vertex of the file's skinned meshes follows (``JOINTS_n`` with a
  weight above 0); a file with no skinned mesh has none. ``skin`` are, for each joint, the vertices whose largest weight
  is on it, in the joint's frame at rest (through the skin's ``inverseBindMatrices``): what the joint's body is fitted to.
  ``faces`` are, for each joint, the triangles it carries (``skin_faces``: those most of whose corners follow it most),
  each corner in the frame at rest of each joint it follows: the drawn skin a line under a finger is tested against.
- The model's frame faces +Z, its left is +X (VRM 1.0 and glTF). A VRM 0.x model faces -Z: the transforms of its root
  joints are turned half round about Y (``faces_back``), so a clip, a force and a gaze are written in one frame for
  every model, and a page that draws it turns its scene the same way.
- ``model_table(entries, present)``: ``(names, defs)`` of the resource table's list ``models``
  (``requests.load_resources``): each entry is ``{"name", "file", ...}``; ``file`` is a path in the data folder, or a
  list of paths of which the first that is ``present`` is taken (else the last: a file a user may put, then the one
  shipped); the other keys (``springs``, ``gains``, ``radii``: what ``articulation`` reads) are passed on.

The table is plain data, read once per model file; NumPy reads the vertices, their joints and weights.
"""

from __future__ import annotations

import base64
import json
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from .joint_constraints import (
    KINDS,
    JointConstraint,
    Kind,
    Quat,
    Vec3,
    quat_product,
    rotate,
)

Transform = tuple[Vec3, Quat]

GLB_MAGIC = b"glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
COMPONENTS = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}  # glTF componentType -> NumPy dtype
TYPE_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
MODEL_SUFFIXES = (".glb", ".gltf", ".vrm")
IDENTITY: Transform = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
HALF_TURN: Transform = ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0))  # half round about Y
ROLL_AXES: dict[str, Vec3] = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
AIM_AXES: dict[str, Vec3] = {"PositiveX": (1.0, 0.0, 0.0), "NegativeX": (-1.0, 0.0, 0.0),
                             "PositiveY": (0.0, 1.0, 0.0), "NegativeY": (0.0, -1.0, 0.0),
                             "PositiveZ": (0.0, 0.0, 1.0), "NegativeZ": (0.0, 0.0, -1.0)}


@dataclass(frozen=True)
class JointTable:
    names: tuple[str, ...]
    parents: tuple[int, ...]  # the index of the parent joint; -1 for a joint with no joint above it (a root)
    offsets: tuple[Vec3, ...]  # rest translation in the parent joint's frame (in the model's frame for a root)
    rotations: tuple[Quat, ...]  # rest rotation in the parent joint's frame (in the model's frame for a root)
    humanoid: dict[str, int]  # a VRM humanoid bone's name -> its joint
    springs: tuple[int, ...]  # the joints that swing toward their rest rotation
    constraints: tuple[JointConstraint, ...] = ()  # in the order they are solved
    undrawn: tuple[int, ...] = ()  # the joints no vertex follows (none when the file has no skinned mesh)
    # each joint's vertices (count × 3, the joint's frame at rest): those whose largest weight is on it
    skin: tuple[np.ndarray, ...] = field(default=(), compare=False)
    # each joint's triangles (its frame at rest) and the joints their corners follow, with their places in those
    # joints' frames: those it carries (``skin_faces``)
    faces: tuple[SkinFaces, ...] = field(default=(), compare=False)

    def __len__(self) -> int:
        return len(self.names)


def read_gltf(path: Path) -> dict:
    """The JSON of a glTF file: the whole ``.gltf``, or the JSON chunk of a glb (``.glb``, ``.vrm``)."""
    return read_chunks(Path(path))[0]


def read_chunks(path: Path) -> tuple[dict, bytes | None]:
    """The JSON of a glTF file and a glb's binary chunk (None for a ``.gltf``)."""
    data = path.read_bytes()
    if data[:4] != GLB_MAGIC:
        return json.loads(data), None
    doc, binary = None, None
    offset = 12
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        if kind == CHUNK_JSON and doc is None:
            doc = json.loads(data[offset + 8: offset + 8 + length])
        elif kind == CHUNK_BIN and binary is None:
            binary = data[offset + 8: offset + 8 + length]
        offset += 8 + length
    if doc is None:
        raise ValueError(f"{path}: a glb without a JSON chunk")
    return doc, binary


def read_buffers(path: Path, doc: dict, binary: bytes | None) -> list[bytes]:
    """The bytes of each of ``doc``'s buffers: a glb's binary chunk (the buffer with no ``uri``), a base64 data URI, or
    a file beside ``path``."""
    out = []
    for buffer in doc.get("buffers", []):
        uri = buffer.get("uri")
        if uri is None:
            if binary is None:
                raise ValueError(f"{path}: a buffer with no uri outside a glb")
            out.append(binary)
        elif uri.startswith("data:"):
            out.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            out.append((Path(path).parent / unquote(uri)).read_bytes())
    return out


def accessor(doc: dict, buffers: list[bytes], index: int) -> np.ndarray:
    """The values of accessor ``index`` (count × components); zeros for one with no buffer view (sparse is not read)."""
    spec = doc["accessors"][index]
    dtype = np.dtype(COMPONENTS[spec["componentType"]])
    size = TYPE_SIZES[spec["type"]]
    if "bufferView" not in spec:
        return np.zeros((spec["count"], size), dtype=dtype)
    view = doc["bufferViews"][spec["bufferView"]]
    stride = view.get("byteStride") or dtype.itemsize * size
    return np.ndarray((spec["count"], size), dtype=dtype, buffer=buffers[view["buffer"]],
                      offset=view.get("byteOffset", 0) + spec.get("byteOffset", 0),
                      strides=(stride, dtype.itemsize))


def weighted_nodes(doc: dict, buffers: list[bytes]) -> set[int] | None:
    """The joint nodes a vertex of a skinned mesh follows (a weight above 0); None when ``doc`` has no skinned mesh."""
    out: set[int] | None = None
    for node in doc.get("nodes", []):
        if "mesh" not in node or "skin" not in node:
            continue
        joints = doc["skins"][node["skin"]]["joints"]
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            attributes = primitive.get("attributes", {})
            n = 0
            while f"JOINTS_{n}" in attributes and f"WEIGHTS_{n}" in attributes:
                out = set() if out is None else out
                used = np.unique(accessor(doc, buffers, attributes[f"JOINTS_{n}"])[
                    accessor(doc, buffers, attributes[f"WEIGHTS_{n}"]) > 0])
                out.update(int(joints[i]) for i in used.tolist() if i < len(joints))
                n += 1
    return out


def _weights(doc: dict, buffers: list[bytes], index: int) -> np.ndarray:
    """The weights of accessor ``index`` as floats (a normalized integer accessor is scaled to 0..1)."""
    values = accessor(doc, buffers, index)
    if values.dtype.kind == "u":
        return values / float(np.iinfo(values.dtype).max)
    return values.astype(np.float64)


TRIANGLES = 4  # a glTF primitive's mode that draws triangles (its default)


@dataclass(frozen=True)
class SkinnedPrimitive:
    """A primitive of a skinned mesh that has positions, joints and weights."""

    joints: list[int]  # the skin's joint nodes, by slot
    bind: np.ndarray  # their inverse bind matrices (slots × 4 × 4, row-major)
    positions: np.ndarray  # the vertices' (count × 3, the mesh's frame)
    slots: np.ndarray  # the slots each vertex follows (count × k: JOINTS_0, JOINTS_1, …)
    weights: np.ndarray  # how much it follows each (count × k)
    most: np.ndarray  # the slot its largest weight is on (count)
    primitive: dict

    def at_rest(self, slot: int, at: np.ndarray) -> np.ndarray:
        """``at`` (… × 3, the mesh's frame) in the frame at rest of the joint of ``slot``."""
        return at @ self.bind[slot][:3, :3].T + self.bind[slot][:3, 3]


def _skinned_primitives(doc: dict, buffers: list[bytes]) -> Iterator[SkinnedPrimitive]:
    """Each primitive of a skinned mesh that has positions, joints and weights."""
    for node in doc.get("nodes", []):
        if "mesh" not in node or "skin" not in node:
            continue
        skin = doc["skins"][node["skin"]]
        joints = [int(j) for j in skin["joints"]]
        if "inverseBindMatrices" in skin:  # column-major 4 × 4, one per joint
            bind = accessor(doc, buffers, skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4)
            bind = bind.transpose(0, 2, 1)
        else:
            bind = np.broadcast_to(np.eye(4), (len(joints), 4, 4))
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            attributes = primitive.get("attributes", {})
            if "POSITION" not in attributes or "JOINTS_0" not in attributes or "WEIGHTS_0" not in attributes:
                continue
            sets, n = [], 0
            while f"JOINTS_{n}" in attributes and f"WEIGHTS_{n}" in attributes:
                sets.append((accessor(doc, buffers, attributes[f"JOINTS_{n}"]).astype(np.int64),
                             _weights(doc, buffers, attributes[f"WEIGHTS_{n}"])))
                n += 1
            slots = np.concatenate([j for j, _ in sets], axis=1)
            weights = np.concatenate([w for _, w in sets], axis=1)
            yield SkinnedPrimitive(joints, bind, accessor(doc, buffers, attributes["POSITION"]).astype(np.float64),
                                   slots, weights, slots[np.arange(len(slots)), np.argmax(weights, axis=1)], primitive)


def skin_points(doc: dict, buffers: list[bytes]) -> dict[int, np.ndarray]:
    """For each joint node, the vertices of the skinned meshes whose largest weight is on it, in the joint's frame at
    rest (the skin's inverse bind matrix of the joint times the vertex); a node no vertex follows most is absent."""
    found: dict[int, list[np.ndarray]] = {}
    for part in _skinned_primitives(doc, buffers):
        for slot in np.unique(part.most).tolist():
            if slot < len(part.joints):
                found.setdefault(part.joints[slot], []).append(part.at_rest(slot, part.positions[part.most == slot]))
    return {node: np.concatenate(parts) for node, parts in found.items()}


@dataclass(frozen=True)
class SkinFaces:
    """The triangles one joint carries: their corners (count × 3 × 3, the joint's frame at rest), the joints each corner
    follows (count × 3 × k; node numbers from ``skin_faces``, the table's joints in ``JointTable.faces``; -1: none),
    its weights on them (count × 3 × k, summing to 1) and where it is in the frame at rest of each (count × 3 × k × 3;
    0 where it follows none): on a pose, a corner is drawn at the sum of the places its joints move these to, by the
    weights."""

    corners: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    places: np.ndarray

    @classmethod
    def none(cls) -> SkinFaces:
        return cls(np.zeros((0, 3, 3)), np.zeros((0, 3, 1), dtype=np.int64), np.zeros((0, 3, 1)),
                   np.zeros((0, 3, 1, 3)))

    def __len__(self) -> int:
        return len(self.corners)


def _joined(parts: list[SkinFaces]) -> SkinFaces:
    """``parts`` as one, their corners' joints, weights and places padded to the most any has (-1, 0, 0)."""
    k = max(p.joints.shape[2] for p in parts)

    def pad(a: np.ndarray, value: float) -> np.ndarray:
        return np.pad(a, ((0, 0), (0, 0), (0, k - a.shape[2]), *([(0, 0)] * (a.ndim - 3))), constant_values=value)

    return SkinFaces(np.concatenate([p.corners for p in parts]), np.concatenate([pad(p.joints, -1) for p in parts]),
                     np.concatenate([pad(p.weights, 0.0) for p in parts]),
                     np.concatenate([pad(p.places, 0.0) for p in parts]))


def skin_faces(doc: dict, buffers: list[bytes]) -> dict[int, SkinFaces]:
    """For each joint node, the triangles of the skinned meshes (primitives of mode 4, by their ``indices`` or their
    vertices three by three) that it carries, with the joints their corners follow, how much (the weights over their
    sum) and where each corner is in the frame at rest of each of them (through the skin's ``inverseBindMatrices``): a
    triangle is carried by the joint two or three of its corners follow most (by their largest weight), else by its
    first corner's, and its corners are also given in that joint's frame (``corners``: near triangles of a joint are
    tested together). A corner that follows none is taken to follow its triangle's joint. A node that carries none is
    absent."""
    found: dict[int, list[SkinFaces]] = {}
    for part in _skinned_primitives(doc, buffers):
        if part.primitive.get("mode", TRIANGLES) != TRIANGLES:
            continue
        if "indices" in part.primitive:
            corners = accessor(doc, buffers, part.primitive["indices"]).astype(np.int64).reshape(-1)
        else:
            corners = np.arange(len(part.positions))
        corners = corners[: len(corners) // 3 * 3].reshape(-1, 3)
        if not len(corners):
            continue
        slot = part.most[corners]  # count × 3
        carrier = np.where((slot[:, 1] == slot[:, 2]) & (slot[:, 0] != slot[:, 1]), slot[:, 1], slot[:, 0])
        nodes = np.array([*part.joints, -1])  # a slot past the skin's joints follows none
        for s in np.unique(carrier).tolist():
            if s >= len(part.joints):
                continue
            mine = corners[carrier == s]
            slots = part.slots[mine]
            weights = np.where(slots < len(part.joints), part.weights[mine], 0.0)
            none = weights.sum(axis=2) <= 0.0
            slots[none, 0], weights[none, 0] = s, 1.0
            weights = weights / weights.sum(axis=2, keepdims=True)
            followed = np.where(weights > 0.0, nodes[np.minimum(slots, len(part.joints))], -1)
            bind = part.bind[np.minimum(slots, len(part.joints) - 1)]  # count × 3 × k × 4 × 4
            at = part.positions[mine]
            places = np.einsum("tckij,tcj->tcki", bind[..., :3, :3], at) + bind[..., :3, 3]
            found.setdefault(part.joints[s], []).append(
                SkinFaces(part.at_rest(s, at), followed, weights, np.where((weights > 0.0)[..., None], places, 0.0)))
    return {node: _joined(parts) for node, parts in found.items()}


def _compose(outer: Transform, inner: Transform) -> Transform:
    (to, qo), (ti, qi) = outer, inner
    moved = rotate(qo, ti)
    return (to[0] + moved[0], to[1] + moved[1], to[2] + moved[2]), quat_product(qo, qi)


def _node_transform(node: dict, index: int) -> Transform:
    if "matrix" in node:
        raise ValueError(f"node {index}: a matrix is not read (only translation and rotation)")
    if any(abs(float(s) - 1.0) > 1e-6 for s in node.get("scale", (1.0, 1.0, 1.0))):
        raise ValueError(f"node {index}: a scaled node is not read")
    t = node.get("translation", (0.0, 0.0, 0.0))
    r = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    return (float(t[0]), float(t[1]), float(t[2])), (float(r[0]), float(r[1]), float(r[2]), float(r[3]))


def faces_back(doc: dict) -> bool:
    """Whether the model of ``doc`` faces -Z (VRM 0.x) and is turned half round to the model's frame."""
    extensions = doc.get("extensions", {})
    return "VRM" in extensions and "VRMC_vrm" not in extensions


def humanoid_nodes(doc: dict) -> dict[str, int]:
    extensions = doc.get("extensions", {})
    if "VRMC_vrm" in extensions:
        return {name: int(bone["node"]) for name, bone in extensions["VRMC_vrm"]["humanoid"]["humanBones"].items()}
    if "VRM" in extensions:
        return {str(bone["bone"]): int(bone["node"]) for bone in extensions["VRM"]["humanoid"]["humanBones"]}
    return {}


def _spring_nodes(doc: dict, nodes: list) -> set[int]:
    extensions = doc.get("extensions", {})
    found: set[int] = set()
    for spring in extensions.get("VRMC_springBone", {}).get("springs", []):
        found.update(int(joint["node"]) for joint in spring["joints"])
    # VRM 0.x lists the first bone of each chain; the nodes under it swing too
    stack = [int(b) for group in extensions.get("VRM", {}).get("secondaryAnimation", {}).get("boneGroups", [])
             for b in group.get("bones", [])]
    while stack:
        node = stack.pop()
        if node not in found:
            found.add(node)
            stack.extend(int(c) for c in nodes[node].get("children", []))
    return found


def _constraints(nodes: list, index_of: dict[int, int], parents: list[int]) -> tuple[JointConstraint, ...]:
    """The ``VRMC_node_constraint`` of the joints whose source is a joint too, sorted so that a constraint comes after
    those whose destination is its source or above it (and, for an aim, above its destination)."""
    found: list[JointConstraint] = []
    for node, entry in enumerate(nodes):
        written = entry.get("extensions", {}).get("VRMC_node_constraint", {}).get("constraint")
        if written is None:
            continue
        kinds: list[Kind] = [k for k in KINDS if k in written]
        if len(kinds) != 1:
            raise ValueError(f"node {node}: a constraint is one of {', '.join(KINDS)}")
        kind = kinds[0]
        values = written[kind]
        source = int(values["source"])
        if source == node:
            raise ValueError(f"node {node}: a constraint's source is not its own node")
        weight = float(values.get("weight", 1.0))
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"node {node}: a constraint's weight is from 0 to 1")
        axes = ROLL_AXES if kind == "roll" else AIM_AXES if kind == "aim" else {"": (0.0, 0.0, 0.0)}
        axis = axes.get(values.get("rollAxis" if kind == "roll" else "aimAxis", ""))
        if axis is None:
            raise ValueError(f"node {node}: the {kind} axis is one of {', '.join(axes)}")
        if node not in index_of or source not in index_of:  # a node no skin moves turns nothing that is drawn
            continue
        found.append(JointConstraint(kind, index_of[node], index_of[source], axis, weight,
                                     _node_transform(entry, node)[1],
                                     _node_transform(nodes[source], source)[1]))

    def above(joint: int) -> set[int]:
        up, out = parents[joint], set()
        while up >= 0:
            out.add(up)
            up = parents[up]
        return out

    after = {c.joint: {c.source} | above(c.source) | (above(c.joint) if c.kind == "aim" else set()) for c in found}
    ordered: list[JointConstraint] = []
    done: set[int] = set()
    waiting = sorted(found, key=lambda c: c.joint)
    while waiting:
        ready = [c for c in waiting if not (after[c.joint] & ({w.joint for w in waiting} - done - {c.joint}))]
        if not ready:
            raise ValueError("the constraints of joints " + ", ".join(str(c.joint) for c in waiting)
                             + " wait on each other")
        ordered.extend(ready)
        done.update(c.joint for c in ready)
        waiting = [c for c in waiting if c.joint not in done]
    return tuple(ordered)


def joint_table(doc: dict, spring_names: tuple[str, ...] = (), weighted: set[int] | None = None,
                skin: dict[int, np.ndarray] | None = None, faces: dict[int, SkinFaces] | None = None) -> JointTable:
    """The joints of every skin of ``doc`` (a glTF JSON), parents before children (then by node number); ``weighted``:
    the joint nodes a vertex follows (``weighted_nodes``; None: every joint is drawn); ``skin``: the vertices each
    joint node follows most (``skin_points``; None: none); ``faces``: the triangles each joint node carries
    (``skin_faces``; None: none)."""
    nodes = doc["nodes"]
    joint_nodes = sorted({int(j) for skin in doc.get("skins", []) for j in skin["joints"]})
    joint_set = set(joint_nodes)
    parent_node = {int(child): index for index, node in enumerate(nodes) for child in node.get("children", [])}

    def up_to_joint(node: int) -> tuple[int, Transform]:
        """The nearest joint above ``node`` (-1 for none) and ``node``'s transform in that joint's frame."""
        transform = _node_transform(nodes[node], node)
        up = parent_node.get(node, -1)
        while up != -1 and up not in joint_set:
            transform = _compose(_node_transform(nodes[up], up), transform)
            up = parent_node.get(up, -1)
        return up, transform

    found = {node: up_to_joint(node) for node in joint_nodes}
    if faces_back(doc):
        found = {node: (up, _compose(HALF_TURN, t) if up == -1 else t) for node, (up, t) in found.items()}
    depth: dict[int, int] = {}
    for node in joint_nodes:  # the chain up is walked once per joint; a cycle cannot occur in a glTF tree
        chain = []
        at = node
        while at != -1 and at not in depth:
            chain.append(at)
            at = found[at][0]
        base = -1 if at == -1 else depth[at]
        for i, n in enumerate(reversed(chain)):
            depth[n] = base + 1 + i
    ordered = sorted(joint_nodes, key=lambda n: (depth[n], n))
    index_of = {node: i for i, node in enumerate(ordered)}
    names = tuple(str(nodes[node].get("name", f"node{node}")) for node in ordered)
    by_node = _spring_nodes(doc, nodes)
    springs = tuple(i for i, node in enumerate(ordered)
                    if node in by_node or any(part and part in names[i] for part in spring_names))
    parents = [-1 if found[n][0] == -1 else index_of[found[n][0]] for n in ordered]
    return JointTable(
        names=names,
        parents=tuple(parents),
        offsets=tuple(found[n][1][0] for n in ordered),
        rotations=tuple(found[n][1][1] for n in ordered),
        humanoid={name: index_of[node] for name, node in humanoid_nodes(doc).items() if node in index_of},
        springs=springs,
        constraints=_constraints(nodes, index_of, parents),
        undrawn=() if weighted is None else tuple(i for i, node in enumerate(ordered) if node not in weighted),
        skin=() if skin is None else tuple(skin.get(node, np.zeros((0, 3))) for node in ordered),
        faces=() if faces is None else _faces_of(faces, ordered),
    )


def _faces_of(faces: dict[int, SkinFaces], ordered: list[int]) -> tuple[SkinFaces, ...]:
    """``faces`` (by joint node) for each joint of the table, in its order, their corners' joint nodes as the
    table's joints (-1: none)."""
    index = np.full(max([*ordered, *(int(f.joints.max(initial=-1)) for f in faces.values())]) + 2, -1)
    index[ordered] = np.arange(len(ordered))
    return tuple(SkinFaces(f.corners, index[f.joints], f.weights, f.places) if (f := faces.get(node)) is not None
                 else SkinFaces.none() for node in ordered)


def read_joint_table(path: Path, spring_names: tuple[str, ...] = ()) -> JointTable:
    doc, binary = read_chunks(Path(path))
    buffers = read_buffers(Path(path), doc, binary)
    return joint_table(doc, spring_names, weighted_nodes(doc, buffers), skin_points(doc, buffers),
                       skin_faces(doc, buffers))


def model_table(entries, present: Callable[[str], bool] = lambda _path: True) -> tuple[list[str], list[dict]]:
    """``(names, defs)`` of the resource table's list ``models``: ``names[i]`` is the name of model ``i`` and
    ``defs[i]`` the entry without its name (``file``, the one path taken, and the keys passed on). ``file`` is a path
    ending with one of ``MODEL_SUFFIXES`` or a list of them: the first ``present`` one is taken, else the last. An entry
    that is not a dict with a name and such a ``file``, or a name written twice: ValueError."""
    if not isinstance(entries, list):
        # TRY004 is put aside: the form of a resource file; load_resources refuses it as a ValueError, as sound_table does
        raise ValueError("'models' must be a list")  # noqa: TRY004
    names: list[str] = []
    defs: list[dict] = []
    for i, entry in enumerate(entries):
        if not (isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]):
            raise ValueError(f"'models'[{i}] must be a dict with a name")
        if entry["name"] in names:
            raise ValueError(f"'models'[{i}]: the name {entry['name']!r} is written twice")
        given = entry.get("file")
        listed = given if isinstance(given, list) else [given]
        files = [f for f in listed if isinstance(f, str) and f.endswith(MODEL_SUFFIXES)]
        if not files or len(files) != len(listed):
            raise ValueError(f"'models'[{i}]: 'file' must be a path in the data folder ending with "
                             f"{', '.join(MODEL_SUFFIXES)}, or a list of them")
        names.append(entry["name"])
        taken = next((f for f in files if present(f)), files[-1])
        defs.append({**{k: v for k, v in entry.items() if k != "name"}, "file": taken})
    return names, defs
