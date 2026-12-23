"""An MMD motion file (``.vmd``) read as a glTF document, so that ``motion_files.clip_of_gltf`` makes its clip.

- The bone keys are read: the header ``Vocaloid Motion Data 0002`` (30 bytes) and the model's name (20 bytes), then
  the count of keys and the keys of 111 bytes (the bone's name in Shift-JIS (15 bytes), the frame (30 a second), the
  position, the rotation (x, y, z, w) and 64 bytes of interpolation). The morphs, the camera and the lights after them
  are not read. A ``Vocaloid Motion Data file`` (the first version, a model's name of 10 bytes) is read the same way.
- A VMD has no skeleton: its keys are put on MMD's standard bones (``BONES``), matched by the NFKC form of their names
  (``上半身２`` and ``上半身2`` are one bone). A key of another bone is not read.
- MMD is left-handed and its model faces -Z: a rotation (x, y, z, w) is read as (-x, -y, z, w), so the model faces +Z
  with its left at +X (the form of a VRM).
- A model made for MMD rests with its arms lowered (an A-pose); the skeleton is laid as a T-pose, and each bone from an
  upper arm down is turned through the A-pose's angle ``arms`` (degrees below the horizontal): the upper arm's
  rotation is V·A and a bone below it A⁻¹·V·A (V: the key's rotation, A: the turn from the T-pose to the A-pose). A
  motion with no keys plays the A-pose, and a motion keyed for an A-pose model plays its arms as on that model. A bone
  below an upper arm that the file does not key has no channel (its turn is none), so it stays at its rest.
- Between two keys, the rotation is slerp-ed by the Bezier curve of the later key (bytes 3, 7, 11 and 15 of its
  interpolation: x1, y1, x2, y2 out of 127). The clip has a key every frame from the first keyed frame to the last.
- The humanoid (VRM humanoid bone -> standard bone, ``HUMANOID``) is written as the document's
  ``VRMC_vrm_animation``.
- Only rotations are read: the moves of センター and the IK bones (足ＩＫ) are not, so a motion that moves its legs by
  IK keeps them straight.
"""

from __future__ import annotations

import math
import unicodedata

import numpy as np

from .anim import ClipError
from .articulation import CONJUGATE, quat_mul

FPS = 30.0
ARMS_DEG = 35.0  # the A-pose of a model made for MMD, when the motion doc does not give 'arms' (an assumption)
FLOAT = 5126  # glTF componentType of float32
HEADERS = {b"Vocaloid Motion Data 0002": 20, b"Vocaloid Motion Data file": 10}
KEY = np.dtype([("name", "S15"), ("frame", "<u4"), ("position", "<f4", 3), ("rotation", "<f4", 4),
                ("interpolation", "u1", 64)])
ROTATION_CURVE = (3, 7, 11, 15)  # x1, y1, x2, y2 of the rotation's Bezier curve in a key's interpolation
FINGERS = (("Index", "人指"), ("Middle", "中指"), ("Ring", "薬指"), ("Little", "小指"))
PHALANGES = ("Proximal", "Intermediate", "Distal")


def _standard_bones() -> list[tuple[str, str | None, tuple[float, float, float]]]:
    """MMD's standard bones in a T-pose facing +Z: (name, parent, offset from the parent in metres)."""
    bones: list[tuple[str, str | None, tuple[float, float, float]]] = [
        ("全ての親", None, (0.0, 0.0, 0.0)), ("センター", "全ての親", (0.0, 0.8, 0.0)), ("グルーブ", "センター", (0.0, 0.0, 0.0)),
        ("腰", "グルーブ", (0.0, 0.15, 0.0)), ("上半身", "腰", (0.0, 0.05, 0.0)), ("上半身2", "上半身", (0.0, 0.1, 0.0)),
        ("首", "上半身2", (0.0, 0.2, 0.0)), ("頭", "首", (0.0, 0.08, 0.0)), ("両目", "頭", (0.0, 0.05, 0.0)),
        ("下半身", "腰", (0.0, 0.0, 0.0)),
    ]
    for side, s in (("左", 1.0), ("右", -1.0)):
        hand = f"{side}手首"
        bones += [
            (f"{side}目", "両目", (0.03 * s, 0.0, 0.05)),
            (f"{side}肩", "上半身2", (0.03 * s, 0.15, 0.0)), (f"{side}腕", f"{side}肩", (0.1 * s, 0.0, 0.0)),
            (f"{side}腕捩", f"{side}腕", (0.12 * s, 0.0, 0.0)), (f"{side}ひじ", f"{side}腕捩", (0.12 * s, 0.0, 0.0)),
            (f"{side}手捩", f"{side}ひじ", (0.11 * s, 0.0, 0.0)), (hand, f"{side}手捩", (0.11 * s, 0.0, 0.0)),
            (f"{side}親指0", hand, (0.02 * s, 0.0, 0.02)), (f"{side}親指1", f"{side}親指0", (0.03 * s, 0.0, 0.02)),
            (f"{side}親指2", f"{side}親指1", (0.03 * s, 0.0, 0.0)),
            (f"{side}足", "下半身", (0.09 * s, -0.05, 0.0)), (f"{side}ひざ", f"{side}足", (0.0, -0.4, 0.0)),
            (f"{side}足首", f"{side}ひざ", (0.0, -0.4, 0.0)), (f"{side}つま先", f"{side}足首", (0.0, -0.07, 0.12)),
        ]
        for i, (_, finger) in enumerate(FINGERS):
            bones += [(f"{side}{finger}1", hand, (0.08 * s, 0.0, 0.03 - 0.02 * i)),
                      (f"{side}{finger}2", f"{side}{finger}1", (0.03 * s, 0.0, 0.0)),
                      (f"{side}{finger}3", f"{side}{finger}2", (0.03 * s, 0.0, 0.0))]
    return bones


def _standard_humanoid() -> dict[str, str]:
    humanoid = {"hips": "腰", "spine": "上半身", "chest": "上半身2", "neck": "首", "head": "頭"}
    for side, ja in (("left", "左"), ("right", "右")):
        humanoid |= {f"{side}Eye": f"{ja}目", f"{side}Shoulder": f"{ja}肩", f"{side}UpperArm": f"{ja}腕",
                     f"{side}LowerArm": f"{ja}ひじ", f"{side}Hand": f"{ja}手首", f"{side}UpperLeg": f"{ja}足",
                     f"{side}LowerLeg": f"{ja}ひざ", f"{side}Foot": f"{ja}足首", f"{side}Toes": f"{ja}つま先",
                     f"{side}ThumbMetacarpal": f"{ja}親指0", f"{side}ThumbProximal": f"{ja}親指1",
                     f"{side}ThumbDistal": f"{ja}親指2"}
        for finger, name in FINGERS:
            humanoid |= {f"{side}{finger}{part}": f"{ja}{name}{i + 1}" for i, part in enumerate(PHALANGES)}
    return humanoid


BONES = _standard_bones()
HUMANOID = _standard_humanoid()


def gltf_of_vmd(data: bytes, name: str = "motion", arms: float = ARMS_DEG) -> tuple[dict, list[bytes]]:
    """The glTF document and buffers of the VMD ``data`` (see above); ``ClipError`` with what is wrong otherwise."""
    if not math.isfinite(arms) or not 0.0 <= arms < 90.0:
        raise ClipError(f"'arms' is degrees from 0 to below 90, got {arms!r}")
    keys = _read_keys(data)
    index = {bone: i for i, (bone, _, _) in enumerate(BONES)}

    by_bone: dict[int, list[int]] = {}
    for k, raw in enumerate(keys["name"]):
        bone = unicodedata.normalize("NFKC", raw.split(b"\0")[0].decode("cp932", errors="ignore"))
        if bone in index:
            by_bone.setdefault(index[bone], []).append(k)
    if not by_bone:
        raise ClipError("the VMD keys none of MMD's standard bones (a camera's or a morph's motion?)")
    first = min(int(keys["frame"][ks].min()) for ks in by_bone.values())
    last = max(int(keys["frame"][ks].max()) for ks in by_bone.values())
    frames = np.arange(first, last + 1, dtype=np.float64)

    arm_chain: dict[int, tuple[np.ndarray, bool]] = {}  # bone -> its arm's turn to the A-pose, whether the top
    for side, s in (("左", -1.0), ("右", 1.0)):
        half = math.radians(s * arms) / 2.0
        turn = np.array([0.0, 0.0, math.sin(half), math.cos(half)])
        top = index[f"{side}腕"]
        for i in range(len(BONES)):
            if i == top or _below(i, top):
                arm_chain[i] = (turn, i == top)

    blobs = [((frames - first) / FPS).astype(np.float32).tobytes()]
    accessors = [{"bufferView": 0, "componentType": FLOAT, "count": len(frames), "type": "SCALAR"}]
    samplers, targets = [], []
    # a bone below an upper arm with no keys turns A⁻¹·A, none: it is left to the motion doc's tracks (the fingers)
    for i in sorted(set(by_bone) | {i for i, (_, is_top) in arm_chain.items() if is_top}):
        ks = by_bone.get(i)
        rotation = (np.tile([0.0, 0.0, 0.0, 1.0], (len(frames), 1)) if ks is None
                    else _eased(keys[ks], frames) * np.array([-1.0, -1.0, 1.0, 1.0]))
        if i in arm_chain:
            a, is_top = arm_chain[i]
            rotation = quat_mul(rotation, a) if is_top else quat_mul(quat_mul(a * CONJUGATE, rotation), a)
        blobs.append(rotation.astype(np.float32).tobytes())
        accessors.append({"bufferView": len(blobs) - 1, "componentType": FLOAT, "count": len(frames), "type": "VEC4"})
        samplers.append({"input": 0, "output": len(accessors) - 1, "interpolation": "LINEAR"})
        targets.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": "rotation"}})

    nodes: list[dict] = [{"name": bone, "translation": list(offset)} for bone, _, offset in BONES]
    for i, (_, parent, _) in enumerate(BONES):
        if parent is not None:
            nodes[index[parent]].setdefault("children", []).append(i)
    buffer = b"".join(blobs)
    views, offset = [], 0
    for blob in blobs:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob)})
        offset += len(blob)
    humanoid_nodes = {bone: {"node": index[standard]} for bone, standard in HUMANOID.items()}
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "buffers": [{"byteLength": len(buffer)}],
           "bufferViews": views, "accessors": accessors,
           "animations": [{"name": name, "samplers": samplers, "channels": targets}],
           "extensions": {"VRMC_vrm_animation": {"humanoid": {"humanBones": humanoid_nodes}}}}
    return doc, [buffer]


def _below(i: int, top: int) -> bool:
    """Whether the standard bone ``i`` is below the bone ``top``."""
    parent = BONES[i][1]
    while parent is not None:
        p = next(j for j, (bone, _, _) in enumerate(BONES) if bone == parent)
        if p == top:
            return True
        parent = BONES[p][1]
    return False


def _read_keys(data: bytes) -> np.ndarray:
    head = data[:30].split(b"\0")[0]
    if head not in HEADERS:
        raise ClipError(f"not a VMD: it begins with {data[:25]!r}, not b'Vocaloid Motion Data 0002'")
    at = 30 + HEADERS[head]
    if len(data) < at + 4:
        raise ClipError("the VMD ends before its count of bone keys")
    count = int(np.frombuffer(data, "<u4", 1, at)[0])
    at += 4
    if len(data) < at + count * KEY.itemsize:
        raise ClipError(f"the VMD ends inside its {count} bone keys")
    return np.frombuffer(data, KEY, count, at)


def _eased(keys: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """The rotations of one bone's ``keys`` at ``frames``: slerp by the Bezier curve of the later key (see above)."""
    order = np.argsort(keys["frame"], kind="stable")
    at = keys["frame"][order].astype(np.float64)
    rotations = keys["rotation"][order].astype(np.float64)
    curves = keys["interpolation"][order][:, ROTATION_CURVE].astype(np.float64) / 127.0
    norms = np.linalg.norm(rotations, axis=1, keepdims=True)
    if np.any(norms < 1e-6) or not np.all(np.isfinite(rotations)):
        raise ClipError("a bone key has a rotation that is not a turn")
    rotations = rotations / norms
    i = np.clip(np.searchsorted(at, frames, side="right") - 1, 0, len(at) - 1)
    j = np.minimum(i + 1, len(at) - 1)
    span = np.where(j > i, at[j] - at[i], 1.0)
    t = np.where(j > i, np.clip((frames - at[i]) / span, 0.0, 1.0), 0.0)
    return _slerp(rotations[i], rotations[j], _bezier(curves[j], t))


def _bezier(curve: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y at x of the curves (0, 0), (x1, y1), (x2, y2), (1, 1) (``curve``: n rows of x1, y1, x2, y2)."""
    x1, y1, x2, y2 = curve.T
    low, high = np.zeros_like(x), np.ones_like(x)
    for _ in range(30):  # x(s) rises with s, as x1 and x2 are in [0, 1]
        s = 0.5 * (low + high)
        u = 1.0 - s
        above = 3.0 * u * u * s * x1 + 3.0 * u * s * s * x2 + s ** 3 > x
        high = np.where(above, s, high)
        low = np.where(above, low, s)
    s = 0.5 * (low + high)
    u = 1.0 - s
    return 3.0 * u * u * s * y1 + 3.0 * u * s * s * y2 + s ** 3


def _slerp(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    dot = np.einsum("ij,ij->i", a, b)
    b = np.where(dot[:, None] < 0.0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    angle = np.arccos(dot)
    small = angle < 1e-4
    sin = np.where(small, 1.0, np.sin(angle))
    wa = np.where(small, 1.0 - w, np.sin((1.0 - w) * angle) / sin)
    wb = np.where(small, w, np.sin(w * angle) / sin)
    q = wa[:, None] * a + wb[:, None] * b
    return q / np.linalg.norm(q, axis=1, keepdims=True)
