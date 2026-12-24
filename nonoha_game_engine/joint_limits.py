"""Joint limits: how far each joint of a VRM humanoid may turn from its rest rotation, as a person's joints do.

A limit is a box on the joint's turn from rest, read in the model's frame at rest (glTF and VRM: Y up, the model faces
+Z, its left hand is on +X, the rest pose a T pose with the palms down) as a twist and a swing: the twist is the angle
of the turn about the bone's own axis (``twist_axis``: X for the shoulders, arms, hands and fingers, Z for the feet,
toes, eyes and jaw, Y for the rest), the swing the rotation vector of the shortest turn that takes that axis where
the turn takes it (it has nothing about the bone's axis). The reading (k × 3) holds the twist on the bone's axis and
the swing on the other two, so a box is a range of degrees about X, Y and Z, as a rotation vector is for a small turn;
for a large one, a bent elbow that turns its forearm reads as a bend about Y and a twist about X, not as a sideways
bend about Z. As the joint's own turn is read in the model's axes at rest, the turns of the joints above it do not
change what its limit means: an elbow bends about the model's Y at rest, wherever the upper arm is.

``HUMAN`` is a person's range by VRM 1.0 humanoid bone, the left side and the middle (the right side is the left one
mirrored in X = 0: about Y and Z the other way round). It is drawn so that the fingers, the elbows and the knees do not
bend backward (one side of their bend is 0), and the wrists and the neck stay within a person's reach. The hips (the
whole body's turn) have no limit. A VRM 0.x model's thumb bones (proximal, intermediate, distal) are read as VRM 1.0's
(metacarpal, proximal, distal).

``JointLimits.clamp`` puts turns (relative to rest, x y z w) into their boxes: the reading is clipped to the box and
turned back into a rotation (a turn less than ``EDGE`` outside is left as it is: a joint resting on its edge, as a
straight elbow does, wobbles by rounding). ``JointLimits.without_outward`` takes from a joint's angular velocity what
turns it further out, about the axes it was held on. ``JointLimits.beyond`` says by how many degrees a turn is outside.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

EDGE = 1e-5  # radians outside a box that are left as they are
ALL = slice(None)  # all the limited joints (``JointLimits.clamp_rows``)

Range = tuple[float, float]
Box = tuple[Range, Range, Range]  # degrees about the model's X, Y and Z at rest

FINGERS = ("Index", "Middle", "Ring", "Little")

# the left side and the middle; degrees about X, Y and Z of the model at rest (T pose, palms down, facing +Z)
_LEFT_AND_MIDDLE: dict[str, Box] = {
    "spine": ((-25, 45), (-30, 30), (-25, 25)),  # +X bends forward, Y twists, Z leans
    "chest": ((-20, 35), (-25, 25), (-20, 20)),
    "upperChest": ((-15, 25), (-20, 20), (-15, 15)),
    "neck": ((-35, 40), (-50, 50), (-30, 30)),
    "head": ((-30, 35), (-40, 40), (-25, 25)),
    "jaw": ((-5, 30), (-10, 10), (-5, 5)),  # +X opens
    "leftEye": ((-25, 25), (-30, 30), (-5, 5)),
    "leftShoulder": ((-15, 15), (-25, 15), (-10, 30)),  # -Y forward, +Z up
    "leftUpperArm": ((-90, 90), (-135, 45), (-95, 110)),  # X twists, -Y forward, +Z up (-Z down to the side)
    "leftLowerArm": ((-90, 90), (-150, 0), (-15, 15)),  # -Y bends (never back), X turns the forearm
    "leftHand": ((-15, 15), (-25, 35), (-80, 70)),  # -Z bends toward the palm, Y to the thumb's or little finger's side
    "leftUpperLeg": ((-120, 30), (-40, 40), (-25, 45)),  # -X forward, Y twists, +Z out
    "leftLowerLeg": ((0, 150), (-10, 10), (-5, 5)),  # +X bends (never back)
    "leftFoot": ((-25, 45), (-20, 20), (-25, 25)),  # -X lifts the toes
    "leftToes": ((-40, 30), (-5, 5), (-5, 5)),
    # the thumb points between +X and +Z: it bends toward the palm (-Y) about +X and -Z, never back
    "leftThumbMetacarpal": ((-25, 60), (-45, 45), (-60, 25)),
    "leftThumbProximal": ((-10, 80), (-25, 25), (-80, 10)),
    "leftThumbDistal": ((-10, 80), (-25, 25), (-80, 10)),
    **{f"left{finger}Proximal": ((-10, 10), (-20, 20), (-90, 0)) for finger in FINGERS},  # -Z bends, never back
    **{f"left{finger}Intermediate": ((-5, 5), (-5, 5), (-100, 0)) for finger in FINGERS},
    **{f"left{finger}Distal": ((-5, 5), (-5, 5), (-80, 0)) for finger in FINGERS},
}

# VRM 0.x thumb bones -> VRM 1.0's
VRM0_THUMBS = {f"{side}Thumb{old}": f"{side}Thumb{new}" for side in ("left", "right")
               for old, new in (("Proximal", "Metacarpal"), ("Intermediate", "Proximal"))}


def mirrored(box: Box) -> Box:
    """The box of the other side (mirrored in X = 0): the turns about Y and Z go the other way round."""
    (x, (y0, y1), (z0, z1)) = box
    return (x, (-y1, -y0), (-z1, -z0))


def twist_axis(bone: str) -> int:
    """The model's axis (0 X, 1 Y, 2 Z) a VRM humanoid bone lies along at rest: the axis of its twist."""
    if any(part in bone for part in ("Shoulder", "Arm", "Hand", "Thumb", *FINGERS)):
        return 0
    if any(part in bone for part in ("Foot", "Toes", "Eye", "jaw")):
        return 2
    return 1


HUMAN: dict[str, Box] = {**_LEFT_AND_MIDDLE, **{"right" + bone[4:]: mirrored(box)
                                              for bone, box in _LEFT_AND_MIDDLE.items() if bone.startswith("left")}}


def read_limits(value) -> dict[str, Box] | None:
    """The limits a model's entry asks for (``"limits"``): absent or false, none; true, ``HUMAN``; a dict of VRM 1.0
    humanoid bone names to ``[[x lo, x hi], [y lo, y hi], [z lo, z hi]]`` (degrees) or null, ``HUMAN`` with those
    bones' boxes changed (null: that bone has no limit). ValueError names what is wrong."""
    if value is None or value is False:
        return None
    if value is True:
        return dict(HUMAN)
    if not (isinstance(value, dict) and all(isinstance(bone, str) and bone for bone in value)):
        raise ValueError("'limits' must be true, false or a dict of humanoid bones to [[lo, hi], [lo, hi], [lo, hi]]")
    out = dict(HUMAN)
    for bone, box in value.items():
        if box is None:
            out.pop(bone, None)
            continue
        if not (isinstance(box, list) and len(box) == 3 and all(
                isinstance(r, list) and len(r) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                            for v in r) and -180 <= r[0] <= r[1] <= 180 for r in box)):
            raise ValueError(f"limits.{bone} must be [[lo, hi], [lo, hi], [lo, hi]], degrees from -180 to 180, lo <= hi")
        x, y, z = box
        out[bone] = ((float(x[0]), float(x[1])), (float(y[0]), float(y[1])), (float(z[0]), float(z[1])))
    return out


def _matrices(q: np.ndarray) -> np.ndarray:
    """The rotation matrices (n × 3 × 3) of unit rotations ``q`` (n × 4, x y z w)."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1)], axis=1)


def rotation_vectors(q: np.ndarray) -> np.ndarray:
    """The rotation vectors (n × 3, radians) of unit rotations ``q`` (n × 4, x y z w), the short way (angle <= pi)."""
    q = np.where(q[:, 3:4] < 0.0, -q, q)
    s = np.linalg.norm(q[:, :3], axis=1)
    angle = 2.0 * np.arctan2(s, q[:, 3])
    return q[:, :3] * np.where(s > 1e-12, angle / np.maximum(s, 1e-12), 2.0)[:, None]


def rotations_of(r: np.ndarray) -> np.ndarray:
    """The unit rotations (n × 4, x y z w) of rotation vectors ``r`` (n × 3, radians)."""
    angle = np.linalg.norm(r, axis=1)
    scale = np.where(angle > 1e-12, np.sin(0.5 * angle) / np.maximum(angle, 1e-12), 0.5)
    return np.concatenate([r * scale[:, None], np.cos(0.5 * angle)[:, None]], axis=1)


# each axis first, the other two after it in the same hand (x y z, y z x, z x y)
_CYCLIC = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])


def readings(q: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """The twist and swing (n × 3, radians) of turns ``q`` (n × 4, x y z w, in the model's axes at rest) about the
    axes ``axis`` (n, 0 X, 1 Y, 2 Z): the twist on that axis, the swing's rotation vector on the other two."""
    rows = np.arange(len(q))[:, None]
    order = _CYCLIC[axis]
    sign = np.where(q[:, 3] < 0.0, -1.0, 1.0)  # the short way
    v = q[rows, order] * sign[:, None]  # the bone's axis first
    w = q[:, 3] * sign
    p, a, b = v[:, 0], v[:, 1], v[:, 2]
    n = np.hypot(p, w)
    has = n > 1e-9  # a half turn about an axis across the bone has no twist
    inv = 1.0 / np.maximum(n, 1e-9)
    s1 = np.where(has, (w * a - p * b) * inv, a)  # the swing q twist⁻¹, its vector part (0, s1, s2)
    s2 = np.where(has, (w * b + p * a) * inv, b)
    sn = np.hypot(s1, s2)
    scale = np.where(sn > 1e-12, 2.0 * np.arctan2(sn, np.where(has, n, w)) / np.maximum(sn, 1e-12), 2.0)
    out = np.empty((len(q), 3))
    out[rows, order] = np.stack([np.where(has, 2.0 * np.arctan2(p, w), 0.0), s1 * scale, s2 * scale], axis=1)
    return out


def turns_of(r: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """The turns (n × 4, x y z w, in the model's axes at rest) of readings ``r`` (n × 3, ``readings``): the swing
    after the twist."""
    rows = np.arange(len(r))[:, None]
    order = _CYCLIC[axis]
    t, r1, r2 = np.moveaxis(r[rows, order], 1, 0)
    angle = np.hypot(r1, r2)
    k = np.where(angle > 1e-12, np.sin(0.5 * angle) / np.maximum(angle, 1e-12), 0.5)
    s1, s2, sw = r1 * k, r2 * k, np.cos(0.5 * angle)
    tau, c = np.sin(0.5 * t), np.cos(0.5 * t)
    out = np.empty((len(r), 4))
    out[rows, order] = np.stack([sw * tau, c * s1 + tau * s2, c * s2 - tau * s1], axis=1)
    out[:, 3] = sw * c
    return out


@dataclass(frozen=True)
class JointLimits:
    """The limited joints of a body and their boxes: ``joints`` (k) the joints, ``low`` and ``high`` (k × 3, radians)
    the box about the model's X, Y and Z at rest, ``frame`` (k × 3 × 3) each joint's rest rotation in the model's frame
    (a turn relative to rest has its vector part turned by it into the model's frame), ``axis`` (k) the model's axis
    each joint's bone lies along (``twist_axis``)."""

    joints: np.ndarray
    low: np.ndarray
    high: np.ndarray
    frame: np.ndarray
    axis: np.ndarray

    @classmethod
    def of(cls, humanoid: Mapping[str, int], rest_world: np.ndarray, boxes: Mapping[str, Box],
           eligible: np.ndarray) -> JointLimits:
        """The limits of the humanoid bones (name -> joint) that have a box and are ``eligible`` (a joint the solver
        turns), from the joints' rest rotations in the model's frame (``rest_world``, size × 4)."""
        vrm0 = any(bone.endswith("ThumbIntermediate") for bone in humanoid)
        chosen = sorted((joint, boxes[name], twist_axis(name)) for bone, joint in humanoid.items()
                        if (name := VRM0_THUMBS.get(bone, bone) if vrm0 else bone) in boxes and eligible[joint])
        joints = np.array([j for j, _, _ in chosen], dtype=np.int64)
        box = np.radians(np.array([b for _, b, _ in chosen], dtype=np.float64).reshape(-1, 3, 2))
        return cls(joints, box[:, :, 0], box[:, :, 1], _matrices(np.asarray(rest_world, dtype=np.float64)[joints]),
                   np.array([a for _, _, a in chosen], dtype=np.int64))

    def __len__(self) -> int:
        return len(self.joints)

    def _readings(self, q: np.ndarray, rows: np.ndarray | slice = ALL) -> np.ndarray:
        """The readings (twist and swing) of turns ``q`` (of the limited joints ``rows``, relative to rest) in the
        model's frame at rest."""
        model = np.concatenate([np.einsum("kij,kj->ki", self.frame[rows], q[:, :3]), q[:, 3:4]], axis=1)
        return readings(model, self.axis[rows])

    def clamp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``q`` (k × 4, the limited joints' turns relative to rest, x y z w) put into their boxes; which rows were
        outside (k); and on which side of each axis a row was held (k × 3: -1 low, 1 high, 0 not). A row inside (or
        less than ``EDGE`` outside) is returned as it is."""
        return self.clamp_rows(q, ALL)

    def clamp_rows(self, q: np.ndarray, rows: np.ndarray | slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``clamp`` of the limited joints ``rows`` only (``q``: their turns, in the order of ``rows``)."""
        low, high, axis, frame = self.low[rows], self.high[rows], self.axis[rows], self.frame[rows]
        r = self._readings(q, rows)
        side = (r > high + EDGE).astype(np.int8) - (r < low - EDGE).astype(np.int8)
        outside = np.any(side != 0, axis=1)
        out = np.array(q, dtype=np.float64, copy=True)
        if outside.any():
            held = turns_of(np.clip(r[outside], low[outside], high[outside]), axis[outside])
            local = np.einsum("kji,kj->ki", frame[outside], held[:, :3])  # back into the joint's frame (R^T)
            out[outside] = np.concatenate([local, held[:, 3:4]], axis=1)
        return out, outside, side

    @cached_property
    def _floats(self) -> list[tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[int, int, int]]]:
        """Per limited joint, in floats: its rest frame (row by row), its box's low and high, and its axes in
        ``readings``' order (``clamp_turn``)."""
        return [(tuple(f.ravel().tolist()), tuple(lo.tolist()), tuple(hi.tolist()), tuple(_CYCLIC[a].tolist()))
                for f, lo, hi, a in zip(self.frame, self.low, self.high, self.axis)]

    def clamp_turn(self, q: tuple[float, float, float, float], row: int) -> tuple[float, float, float, float]:
        """``clamp`` of one limited joint's turn (``row``, relative to rest, x y z w), in floats: for the few joints
        a tick turns (a grab's), less than numpy's arrays cost. Within its box (or less than ``EDGE`` out), as it is."""
        f, low, high, order = self._floats[row]
        x, y, z, w = q
        model = (f[0] * x + f[1] * y + f[2] * z, f[3] * x + f[4] * y + f[5] * z, f[6] * x + f[7] * y + f[8] * z)
        sign = -1.0 if w < 0.0 else 1.0  # the short way (``readings``)
        p, a, b, w = model[order[0]] * sign, model[order[1]] * sign, model[order[2]] * sign, w * sign
        n = math.hypot(p, w)
        has = n > 1e-9
        s1, s2 = ((w * a - p * b) / n, (w * b + p * a) / n) if has else (a, b)
        sn = math.hypot(s1, s2)
        scale = 2.0 * math.atan2(sn, n if has else w) / sn if sn > 1e-12 else 2.0
        reading = [0.0, 0.0, 0.0]
        reading[order[0]], reading[order[1]], reading[order[2]] = 2.0 * math.atan2(p, w) if has else 0.0, \
            s1 * scale, s2 * scale
        if all(lo - EDGE <= r <= hi + EDGE for r, lo, hi in zip(reading, low, high)):
            return q
        t, r1, r2 = (min(max(reading[k], low[k]), high[k]) for k in order)
        angle = math.hypot(r1, r2)
        k = math.sin(0.5 * angle) / angle if angle > 1e-12 else 0.5
        s1, s2, sw = r1 * k, r2 * k, math.cos(0.5 * angle)
        tau, c = math.sin(0.5 * t), math.cos(0.5 * t)
        held = [0.0, 0.0, 0.0]
        held[order[0]], held[order[1]], held[order[2]] = sw * tau, c * s1 + tau * s2, c * s2 - tau * s1
        hx, hy, hz = held  # back into the joint's frame (the frame's transpose)
        return (f[0] * hx + f[3] * hy + f[6] * hz, f[1] * hx + f[4] * hy + f[7] * hz,
                f[2] * hx + f[5] * hy + f[8] * hz, sw * c)

    def without_outward(self, rows: np.ndarray, q: np.ndarray, side: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """The angular velocities ``omega`` (n × 3, in each joint's turned frame, as MuJoCo's ball joints have them) of
        the limited joints ``rows`` (n), turned by ``q`` (n × 4), without what turns them further out of their boxes on
        the axes ``side`` (n × 3) says they were held on."""
        turned = np.einsum("kij,kj->ki", _matrices(q), omega)  # in the joint's frame before its turn
        model = np.einsum("kij,kj->ki", self.frame[rows], turned)  # the model's axes at rest
        model[side * model > 0.0] = 0.0
        turned = np.einsum("kji,kj->ki", self.frame[rows], model)
        return np.einsum("kji,kj->ki", _matrices(q), turned)

    def beyond(self, q: np.ndarray) -> np.ndarray:
        """By how many degrees each turn of ``q`` (k × 4, relative to rest) is outside its box (0 inside; k)."""
        r = self._readings(q)
        return np.degrees(np.max(np.maximum(self.low - r, r - self.high).clip(min=0.0), axis=1))
