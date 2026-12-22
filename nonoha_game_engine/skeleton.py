"""The joint table of a skinned model (glTF, glb, VRM 0.x and 1.0), and the resource table's list ``models``.

- ``read_gltf(path)``: the JSON of a ``.gltf`` file, or the JSON chunk of a ``.glb`` (``.vrm`` is a glb).
- ``joint_table(doc, spring_names)``: every joint of every skin, parents before children (``JointTable``). A joint's
  rest transform is taken in its parent joint's frame, through the nodes between them that are not joints. A node with
  a ``matrix`` or a scale other than 1 is not read (ValueError). Springs are the joints a VRM lists for its secondary
  motion (VRM 1.0: the joints of ``VRMC_springBone``; VRM 0.x: the bones of ``secondaryAnimation`` and the joints under
  them) and the joints whose name holds one of ``spring_names``. Constraints are the joints' ``VRMC_node_constraint``
  (roll, aim, rotation; ``joint_constraints``) whose source is a joint too, in the order they are solved; a constraint
  that is not one of the three, has an axis or weight out of the extension's range, or constraints that wait on each
  other: ValueError.
- The model's frame faces +Z, its left is +X (VRM 1.0 and glTF). A VRM 0.x model faces -Z: the transforms of its root
  joints are turned half round about Y (``faces_back``), so a clip, a force and a gaze are written in one frame for
  every model, and a page that draws it turns its scene the same way.
- ``model_table(entries, present)``: ``(names, defs)`` of the resource table's list ``models``
  (``requests.load_resources``): each entry is ``{"name", "file", ...}``; ``file`` is a path in the data folder, or a
  list of paths of which the first that is ``present`` is taken (else the last: a file a user may put, then the one
  shipped); the other keys (``springs``, ``gains``, ``radii``: what ``articulation`` reads) are passed on.

Standard library only: the table is plain data, read once per model file.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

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

    def __len__(self) -> int:
        return len(self.names)


def read_gltf(path: Path) -> dict:
    """The JSON of a glTF file: the whole ``.gltf``, or the JSON chunk of a glb (``.glb``, ``.vrm``)."""
    data = Path(path).read_bytes()
    if data[:4] != GLB_MAGIC:
        return json.loads(data)
    offset = 12
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        if kind == CHUNK_JSON:
            return json.loads(data[offset + 8: offset + 8 + length])
        offset += 8 + length
    raise ValueError(f"{path}: a glb without a JSON chunk")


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


def _humanoid_nodes(doc: dict) -> dict[str, int]:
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


def joint_table(doc: dict, spring_names: tuple[str, ...] = ()) -> JointTable:
    """The joints of every skin of ``doc`` (a glTF JSON), parents before children (then by node number)."""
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
        humanoid={name: index_of[node] for name, node in _humanoid_nodes(doc).items() if node in index_of},
        springs=springs,
        constraints=_constraints(nodes, index_of, parents),
    )


def read_joint_table(path: Path, spring_names: tuple[str, ...] = ()) -> JointTable:
    return joint_table(read_gltf(path), spring_names)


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
