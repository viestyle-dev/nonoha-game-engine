"""A BVH motion capture file (``.bvh``) read as a glTF document, so that ``motion_files.clip_of_gltf`` makes its clip.

- Each ``ROOT`` and ``JOINT`` is a node named as in the file, its ``OFFSET`` the node's translation and no rotation at
  rest (the BVH rest is the skeleton of the offsets, for a capture skeleton a T-pose). ``End Site`` is not a node.
- The ``MOTION`` makes one animation (named ``name``) with a rotation channel for each joint that has rotation channels:
  a key per frame at ``i * Frame Time``, the joint's rotation the product of its rotation channels in the order they
  are written (``Yrotation Xrotation Zrotation`` is Ry Rx Rz), angles in degrees. Position channels are read past.
- A BVH has no humanoid: the motion doc gives ``joints`` (VRM humanoid bone -> joint name).
"""

from __future__ import annotations

import numpy as np

from .anim import ClipError
from .articulation import quat_mul

AXES = {"Xrotation": 0, "Yrotation": 1, "Zrotation": 2}
POSITIONS = {"Xposition", "Yposition", "Zposition"}
FLOAT = 5126  # glTF componentType of float32


def gltf_of_bvh(text: str, name: str = "motion") -> tuple[dict, list[bytes]]:
    """The glTF document and buffers of the BVH ``text`` (see above); ``ClipError`` with what is wrong otherwise."""
    words = text.split()
    nodes: list[dict] = []
    channels: list[tuple[int, list[str]]] = []  # node, its channel names, in the order of a frame's values
    at = _expect(words, 0, "HIERARCHY")
    stack: list[int] = []
    while at < len(words) and words[at] != "MOTION":
        word = words[at]
        if word in ("ROOT", "JOINT"):
            if at + 2 >= len(words) or words[at + 2] != "{":
                raise ClipError(f"a {word} has no name and '{{'")
            node = len(nodes)
            nodes.append({"name": words[at + 1]})
            if stack:
                nodes[stack[-1]].setdefault("children", []).append(node)
            elif word == "JOINT":
                raise ClipError(f"the JOINT {words[at + 1]!r} is outside a ROOT")
            stack.append(node)
            at += 3
        elif word == "End":
            at = _expect(words, _expect(words, at + 1, "Site"), "{")
            stack.append(-1)
        elif word == "OFFSET":
            offset = _numbers(words, at + 1, 3)
            if stack and stack[-1] >= 0:
                nodes[stack[-1]]["translation"] = offset
            at += 4
        elif word == "CHANNELS":
            if not stack or stack[-1] < 0:
                raise ClipError("CHANNELS outside a joint")
            count = _count(words, at + 1)
            names = words[at + 2:at + 2 + count]
            wrong = [n for n in names if n not in AXES and n not in POSITIONS]
            if len(names) < count or wrong:
                raise ClipError(f"the joint {nodes[stack[-1]]['name']!r} has channels the reader does not know: {wrong}")
            channels.append((stack[-1], names))
            at += 2 + count
        elif word == "}":
            if not stack:
                raise ClipError("a '}' closes nothing")
            stack.pop()
            at += 1
        else:
            raise ClipError(f"the HIERARCHY has {word!r} where a ROOT, JOINT, End Site, OFFSET or CHANNELS goes")
    if stack or not nodes:
        raise ClipError("the HIERARCHY is not closed, or has no ROOT")
    at = _expect(words, at, "MOTION")
    at = _expect(words, at, "Frames:")
    frames = _count(words, at)
    at = _expect(words, _expect(words, at + 1, "Frame"), "Time:")
    step = _numbers(words, at, 1)[0]
    if frames < 2 or step <= 0.0:
        raise ClipError("the MOTION has fewer than 2 frames, or a Frame Time that is not above 0")
    width = sum(len(names) for _, names in channels)
    try:
        values = np.array(words[at + 1:at + 1 + frames * width], dtype=np.float64)
    except ValueError as e:
        raise ClipError("a frame has a value that is not a number") from e
    if len(values) != frames * width or at + 1 + frames * width != len(words):
        raise ClipError(f"the MOTION has not {frames} frames of {width} values")
    values = values.reshape(frames, width)

    times = (np.arange(frames) * step).astype(np.float32)
    blobs = [times.tobytes()]
    accessors = [{"bufferView": 0, "componentType": FLOAT, "count": frames, "type": "SCALAR"}]
    samplers, targets = [], []
    column = 0
    for node, names in channels:
        rotation = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (frames, 1))
        for i, channel in enumerate(names):
            if channel in AXES:
                half = np.radians(values[:, column + i]) / 2.0
                turn = np.zeros((frames, 4))
                turn[:, AXES[channel]] = np.sin(half)
                turn[:, 3] = np.cos(half)
                rotation = quat_mul(rotation, turn)
        column += len(names)
        if not any(channel in AXES for channel in names):
            continue
        blobs.append(rotation.astype(np.float32).tobytes())
        accessors.append({"bufferView": len(blobs) - 1, "componentType": FLOAT, "count": frames, "type": "VEC4"})
        samplers.append({"input": 0, "output": len(accessors) - 1, "interpolation": "LINEAR"})
        targets.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": "rotation"}})
    buffer = b"".join(blobs)
    views, offset = [], 0
    for blob in blobs:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob)})
        offset += len(blob)
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "buffers": [{"byteLength": len(buffer)}],
           "bufferViews": views, "accessors": accessors,
           "animations": [{"name": name, "samplers": samplers, "channels": targets}]}
    return doc, [buffer]


def _expect(words: list[str], at: int, word: str) -> int:
    if at >= len(words) or words[at] != word:
        found = words[at] if at < len(words) else "the end"
        raise ClipError(f"the BVH has {found!r} where {word!r} goes")
    return at + 1


def _count(words: list[str], at: int) -> int:
    try:
        return int(words[at])
    except (IndexError, ValueError) as e:
        raise ClipError("the BVH has no count where one goes") from e


def _numbers(words: list[str], at: int, count: int) -> list[float]:
    try:
        out = [float(w) for w in words[at:at + count]]
    except ValueError as e:
        raise ClipError("the BVH has a value that is not a number") from e
    if len(out) != count:
        raise ClipError("the BVH ends inside a value")
    return out
