"""Flesh depth: how deep a person's flesh is over the bone under each vertex of a skinned humanoid model.

A model's mesh is a skin with nothing under it; a person has bones under flesh, and the flesh is thin where a bone is
near the skin (the skull, the knuckles, an elbow, a collar bone) and deep where it is not (a cheek, an upper arm, a
palm). ``flesh_depths`` gives each vertex the depth of the flesh under it, from the model's own vertices and a
person's bones by VRM humanoid bone name (``PERSON``), so it holds for any humanoid model, not one drawn by hand.

- A limb or trunk bone runs from its joint to the mean of the humanoid joints next below it (an end bone, such as a
  finger's last: on along its parent's way, as far as its vertices reach). Its body's radius is the median distance
  of its vertices from that line. The bone in it is a core along the line, ``mid`` of that radius in the middle and
  ``ends`` of it within a radius of either joint (a bone's ends are wide: an elbow, a knee, a knuckle), moved
  ``shift`` of the radius along a model axis at rest (the back of a hand is ``+Y``, palms down; the shin is ``+Z``).
  A vertex's depth is its distance from the nearest core of its bone, the one above and those below, past the core.
- The head's bone is the skull: the flesh is ``SCALP`` of the head's height everywhere, and ``CHEEK`` of it in the
  face below the eyes and in front (soft over the jaw), as far as ``FACE_DOWN`` of the height below them. The eyes are
  the humanoid ``leftEye`` and ``rightEye`` (else a place ``EYE_UP`` up the head, at the head's front).
- A joint that is not a humanoid bone is flesh of the humanoid bone above it (a twist joint); a spring joint (hair,
  a hem) and a joint with no humanoid bone above has no bone under it: its depth is ``inf``.

``flush_places`` finds, from the same head's vertices and eyes, where a person's face flushes first: each cheek (below
and out from its eye, on the face's front), each ear (the vertices that stand out at the side of the head about the
eyes' height, behind them: a point in their middle and a radius by how far they spread, so the whole ear flushes) and
the nose (the front-most point below the eyes in the middle); the cheeks' and the nose's radii are by the head's
height.

The model's frame at rest is glTF's and VRM 1.0's (Y up, facing +Z, the left hand on +X, a T pose, palms down), as in
``joint_limits``. The right side is the left one mirrored in X = 0; the shifts are along Y and Z, so they hold for both.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

SKIN = 0.001  # metres: the thinnest flesh (skin over a bone)
SCALP = 0.025  # the flesh over the skull, as a share of the head's height
CHEEK = 0.09  # the flesh of a cheek over the jaw, as a share of the head's height
FACE_DOWN = 0.45  # how far below the eyes the soft face reaches, as a share of the head's height
EYE_UP = 0.45  # where the eyes are when the model names none, as a share of the head's height above its joint
# where a face flushes (flush_places), as shares of the head's height: a cheek CHEEK_DOWN below its eye and CHEEK_OUT
# of the face's half width out from the middle; an ear the vertices within EAR_BAND (below, above) of the eyes' height
# and behind them, further out than EAR_OUT of the outermost there: its point their middle, its radius EAR_SPREAD times
# the distance 95% of them are within (an ear's rim, the thin part that shines through, flushes about half its middle),
# at most EAR_RADIUS (a head with no ear standing out: its whole side is as far out); the nose the front-most vertex
# within NOSE_MIDDLE of the middle, NOSE_DOWN below the eyes
CHEEK_DOWN, CHEEK_OUT, CHEEK_RADIUS = 0.17, 0.55, 0.18
EAR_BAND, EAR_OUT, EAR_SPREAD, EAR_RADIUS = (0.30, 0.12), 0.8, 1.5, 0.3
NOSE_MIDDLE, NOSE_DOWN, NOSE_RADIUS = 0.04, (0.05, 0.30), 0.08
FLUSH_PLACES = ("cheek", "ear", "nose")  # the names of the places a face flushes, as a model entry's blood names them
SLICES = 6  # slices along a bone in which its body's radius is taken
MIN_SLICE = 8  # the fewest vertices a slice's radius is taken from (else the whole bone's)
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
PHALANGES = ("Metacarpal", "Proximal", "Intermediate", "Distal")

Core = tuple[float, float, int, float]  # mid, ends (shares of the body's radius), the shift's axis (0 X, 1 Y, 2 Z), shift

# the left side and the middle: a person's bone in each humanoid bone's body
_LEFT_AND_MIDDLE: dict[str, Core] = {
    "hips": (0.7, 0.7, 2, 0.0),  # the pelvis
    "spine": (0.55, 0.55, 2, -0.2),  # the spine is at the back
    "chest": (0.75, 0.75, 2, 0.0),  # the ribs
    "upperChest": (0.75, 0.75, 2, 0.0),
    "neck": (0.45, 0.6, 2, -0.15),
    "jaw": (0.7, 0.8, 1, 0.0),
    "leftShoulder": (0.75, 0.85, 2, 0.1),  # the collar bone, at the front and top
    "leftUpperArm": (0.3, 0.9, 1, 0.0),
    "leftLowerArm": (0.35, 0.9, 1, 0.0),
    "leftHand": (0.45, 0.8, 1, 0.35),  # the bones of the hand are at its back
    **{f"left{f}{p}": (0.55, 0.85, 1, 0.25) for f in FINGERS for p in PHALANGES},
    "leftUpperLeg": (0.3, 0.9, 2, 0.0),
    "leftLowerLeg": (0.4, 0.9, 2, 0.45),  # the shin bone is at the front
    "leftFoot": (0.55, 0.8, 1, 0.3),
    "leftToes": (0.6, 0.8, 1, 0.2),
}
PERSON: dict[str, Core] = {**_LEFT_AND_MIDDLE,
                           **{"right" + bone[4:]: core for bone, core in _LEFT_AND_MIDDLE.items()
                              if bone.startswith("left")}}


def _to_line(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each point's distance from the segment a→b and how far along it its nearest point is (0..1)."""
    ab = b - a
    t = np.clip((points - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1), t


def flesh_depths(placed: Sequence[np.ndarray], positions: np.ndarray, parents: Sequence[int],
                 humanoid: Mapping[str, int], springs: Sequence[int] = ()) -> tuple[np.ndarray, ...]:
    """The depth of the flesh (metres) under each of each joint's vertices (``placed[i]``: count × 3, the vertices
    joint ``i`` carries most, in the model's frame at rest; ``positions``: the joints' at rest in that frame); ``inf``
    where no bone is under it (see the module)."""
    n = len(parents)
    bone_of = {joint: bone for bone, joint in humanoid.items()}
    no_bone = set(springs)
    owner = [-1] * n  # the humanoid joint above each joint (itself for one), -1 under a spring or above every bone
    for i in range(n):  # parents come first
        owner[i] = -1 if i in no_bone else i if i in bone_of else owner[parents[i]] if parents[i] >= 0 else -1
    head = humanoid.get("head", -2)
    in_head = [owner[i] >= 0 and (owner[i] == head or _under(owner[i], head, parents)) for i in range(n)]
    above = {j: owner[parents[j]] if parents[j] >= 0 else -1 for j in bone_of}  # the humanoid bone above each
    below: dict[int, list[int]] = {j: [] for j in bone_of}
    for j, up in above.items():
        if up >= 0:
            below[up].append(j)

    lines: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # each bone's line, from its joint to those below it
    for j, bone in bone_of.items():
        if bone not in PERSON:
            continue
        a = positions[j]
        ends = [positions[k] for k in below[j] if bone_of[k] in PERSON or k == head]
        if ends:
            lines[j] = (a, np.mean(ends, axis=0))
        else:  # an end bone: on along its parent's way, as far as its own vertices reach
            up = above[j]
            way = a - positions[up] if up >= 0 else np.array([0.0, 1.0, 0.0])
            way = way / max(float(np.linalg.norm(way)), 1e-9)
            own = np.concatenate([placed[i] for i in range(n) if owner[i] == j] or [np.zeros((0, 3))])
            reach = float(np.quantile((own - a) @ way, 0.95)) if len(own) else 0.0
            lines[j] = (a, a + way * max(reach, 1e-3))
    body = [i for i in range(n) if owner[i] >= 0 and not in_head[i] and len(placed[i])]
    points = np.concatenate([placed[i] for i in body] or [np.zeros((0, 3))])
    bones = sorted(lines)
    depth = np.full(len(points), np.inf)
    if bones and len(points):
        apart = np.stack([_to_line(points, *lines[j])[0] for j in bones], axis=1)
        nearest = np.argmin(apart, axis=1)  # each vertex is the flesh of the bone whose line is nearest
        past = []
        for c, j in enumerate(bones):
            mine = points[nearest == c]
            past.append(_past_core(points, lines[j], mine, PERSON[bone_of[j]]))
        depth = np.maximum(np.min(past, axis=0), SKIN)

    out: list[np.ndarray] = []
    taken = 0
    head_points = np.concatenate([placed[i] for i in range(n) if in_head[i]] or [np.zeros((0, 3))])
    head_depth = _head(head_points, positions[head], {k: positions[humanoid[k]] for k in ("leftEye", "rightEye")
                                                      if k in humanoid}) if len(head_points) else head_points[:, 0]
    head_taken = 0
    for i in range(n):
        count = len(placed[i])
        if in_head[i]:
            out.append(head_depth[head_taken:head_taken + count])
            head_taken += count
        elif i in body:
            out.append(depth[taken:taken + count])
            taken += count
        else:
            out.append(np.full(count, np.inf))
    return tuple(out)


def _under(joint: int, top: int, parents: Sequence[int]) -> bool:
    """Whether ``joint`` is below ``top``."""
    at = parents[joint]
    while at >= 0:
        if at == top:
            return True
        at = parents[at]
    return False


def _past_core(points: np.ndarray, line: tuple[np.ndarray, np.ndarray], mine: np.ndarray, core: Core) -> np.ndarray:
    """How far each point is outside the bone's core: the core is ``mid`` to ``ends`` of the body's radius where it is
    (the median distance of the bone's own vertices from its line, in ``SLICES`` along it), moved by ``shift``."""
    a, b = line
    mid, ends, axis, shift = core
    t_mine = _to_line(mine, a, b)[1] if len(mine) else np.zeros(0)
    near_mine = _to_line(mine, a, b)[0] if len(mine) else np.zeros(0)
    whole = float(np.median(near_mine)) if len(mine) else 0.0
    radius = np.full(SLICES, whole)
    for s in range(SLICES):
        here = (t_mine >= s / SLICES) & (t_mine <= (s + 1) / SLICES)
        if here.sum() >= MIN_SLICE:
            radius[s] = float(np.median(near_mine[here]))
    moved = np.zeros(3)
    moved[axis] = shift * whole
    distance, t = _to_line(points, a + moved, b + moved)
    local = np.interp(t, (np.arange(SLICES) + 0.5) / SLICES, radius)
    length = float(np.linalg.norm(b - a))
    end = np.clip(1.0 - np.minimum(t, 1.0 - t) * length / max(whole, 1e-9), 0.0, 1.0)
    return distance - local * (mid + (ends - mid) * end * end * (3.0 - 2.0 * end))


class FlushPlace(NamedTuple):
    """A place a face flushes: its name (one of ``FLUSH_PLACES``), its point (the model's frame at rest) and radius
    (metres)."""

    name: str
    point: np.ndarray
    radius: float


def _head_frame(points: np.ndarray, joint: np.ndarray, eyes: Mapping[str, np.ndarray]) -> tuple[float, np.ndarray]:
    """The head's height above its joint (the 98% of its vertices') and the middle of its eyes (else a place
    ``EYE_UP`` up the head, at its front)."""
    height = max(float(np.quantile(points[:, 1] - joint[1], 0.98)), 1e-3)
    if eyes:
        return height, np.mean(list(eyes.values()), axis=0)
    return height, np.array([joint[0], joint[1] + EYE_UP * height, float(np.quantile(points[:, 2], 0.98))])


def flush_places(points: np.ndarray, joint: np.ndarray, eyes: Mapping[str, np.ndarray]) -> list[FlushPlace]:
    """Where the face of a head flushes (see the module): ``points`` its vertices and ``joint`` its joint, at rest in the
    model's frame; ``eyes`` the humanoid ``leftEye`` and ``rightEye`` there (none: a place ``EYE_UP`` up the head). The
    cheeks and the ears in the order of the sides (+X, -X), then the nose; a place with no vertex near it is left out."""
    if not len(points):
        return []
    height, eye = _head_frame(points, joint, eyes)
    front = points[:, 2] > eye[2] - 0.25 * height
    places: list[FlushPlace] = []
    for sign in (1.0, -1.0):
        side = sign * (points[:, 0] - joint[0])
        own = [e for e in eyes.values() if sign * (e[0] - joint[0]) > 0]
        # an eye's bone is inside the head, near the middle on an anime face: the cheek is placed by the face's width
        cheek_y = (own[0][1] if own else eye[1]) - CHEEK_DOWN * height
        band = np.flatnonzero(front & (np.abs(points[:, 1] - cheek_y) < 0.02 * height) & (side > 0))
        if len(band):
            target = np.array([joint[0] + sign * CHEEK_OUT * float(side[band].max()), cheek_y])
            ahead = np.flatnonzero(front)
            apart = np.hypot(points[ahead, 0] - target[0], points[ahead, 1] - target[1])
            near = ahead[apart < 0.04 * height]
            k = near[np.argmax(points[near, 2])] if len(near) else ahead[np.argmin(apart)]
            places.append(FlushPlace("cheek", points[k].copy(), CHEEK_RADIUS * height))
        ring = np.flatnonzero((points[:, 1] > eye[1] - EAR_BAND[0] * height)
                              & (points[:, 1] < eye[1] + EAR_BAND[1] * height) & (points[:, 2] < eye[2]) & (side > 0))
        if len(ring):
            ear = ring[side[ring] > EAR_OUT * float(side[ring].max())]
            ear_middle = points[ear].mean(axis=0)
            spread = float(np.quantile(np.linalg.norm(points[ear] - ear_middle, axis=1), 0.95))
            places.append(FlushPlace("ear", ear_middle, min(EAR_SPREAD * max(spread, SKIN), EAR_RADIUS * height)))
    below = eye[1] - points[:, 1]
    middle = np.flatnonzero((np.abs(points[:, 0] - joint[0]) < NOSE_MIDDLE * height)
                            & (below > NOSE_DOWN[0] * height) & (below < NOSE_DOWN[1] * height))
    if len(middle):
        places.append(FlushPlace("nose", points[middle[np.argmax(points[middle, 2])]].copy(), NOSE_RADIUS * height))
    return places


def _head(points: np.ndarray, joint: np.ndarray, eyes: Mapping[str, np.ndarray]) -> np.ndarray:
    """The depth of the flesh over the skull at each of the head's vertices (see the module)."""
    height, eye = _head_frame(points, joint, eyes)
    front = np.clip((points[:, 2] - (eye[2] - 0.25 * height)) / (0.15 * height), 0.0, 1.0)
    under = np.clip((eye[1] - points[:, 1]) / (0.08 * height), 0.0, 1.0)
    above_chin = np.clip((points[:, 1] - (eye[1] - FACE_DOWN * height)) / (0.08 * height), 0.0, 1.0)
    face = front * under * above_chin
    return np.maximum(height * (SCALP + (CHEEK - SCALP) * face), SKIN)
