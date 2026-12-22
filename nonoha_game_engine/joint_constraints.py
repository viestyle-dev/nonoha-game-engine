"""Joint constraints: joints whose rotation is given by another joint's, after the joints are solved (the three kinds of
VRM's ``VRMC_node_constraint`` 1.0: roll, aim and rotation).

A constraint turns its joint (the destination) from the source joint's pose, with a weight from 0 (the rest rotation)
to 1 (the constraint's rotation):

| Kind | The destination's rotation |
| --- | --- |
| ``roll`` | the source's turn about ``axis`` (a unit axis of the destination at rest): the turn from the source's rest, in the destination's rest frame, less its swing off ``axis`` (the extension's ``fromToQuat.inverse * deltaSrcQuatInDst``) |
| ``aim`` | its ``axis`` (a signed unit axis of the destination at rest) turned to point at the source's position, in the model's frame |
| ``rotation`` | the source's turn from its rest |

Rotations are as ``articulation`` keeps them: relative to the joint's rest rotation (x, y, z, w), the identity being the
rest pose. ``rest`` and ``source_rest`` are the two nodes' own rest rotations (in their parent nodes' frames), as the
roll is written in them. A constraint whose source is the destination of another, or under one, is solved after it
(``JointConstraints`` is given them in that order; ``skeleton`` sorts them).

Standard library only: a model has a few constraints, so the rotations are a few small products per tick.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # x, y, z, w (the glTF order)
Kind = Literal["roll", "aim", "rotation"]
KINDS: tuple[Kind, ...] = ("roll", "aim", "rotation")
IDENTITY_QUAT: Quat = (0.0, 0.0, 0.0, 1.0)


def quat_product(a: Quat, b: Quat) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def inverse(q: Quat) -> Quat:
    """The inverse of a unit rotation."""
    return (-q[0], -q[1], -q[2], q[3])


def rotate(q: Quat, v: Vec3) -> Vec3:
    x, y, z, w = q
    vx, vy, vz = v
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return (vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx)


def from_to(a: Vec3, b: Vec3) -> Quat:
    """The shortest turn from the unit vector ``a`` to the unit vector ``b``."""
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if dot < -1.0 + 1e-9:  # opposite: half a turn about any axis normal to a
        normal = (0.0, -a[2], a[1]) if abs(a[0]) < 0.9 else (-a[1], a[0], 0.0)
        size = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
        return (normal[0] / size, normal[1] / size, normal[2] / size, 0.0)
    x, y, z, w = a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0], 1.0 + dot
    size = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / size, y / size, z / size, w / size)


def twist(q: Quat, axis: Vec3) -> Quat:
    """The part of the unit rotation ``q`` about the unit ``axis``: ``q`` is the shortest turn of ``axis`` to where
    ``q`` takes it, after this (the swing-twist split). The identity when ``q`` turns ``axis`` half a turn round."""
    along = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2]
    size = math.sqrt(along * along + q[3] * q[3])
    if size < 1e-9:
        return IDENTITY_QUAT
    return (along * axis[0] / size, along * axis[1] / size, along * axis[2] / size, q[3] / size)


def toward(q: Quat, weight: float) -> Quat:
    """The slerp from the identity to the unit rotation ``q`` by ``weight`` (0 to 1)."""
    if q[3] < 0.0:
        q = (-q[0], -q[1], -q[2], -q[3])
    if weight >= 1.0:
        return q
    half = math.acos(min(1.0, q[3]))
    if weight <= 0.0 or half < 1e-9:
        return IDENTITY_QUAT
    k = math.sin(weight * half) / math.sin(half)
    return (q[0] * k, q[1] * k, q[2] * k, math.cos(weight * half))


@dataclass(frozen=True)
class JointConstraint:
    kind: Kind
    joint: int  # the destination
    source: int
    axis: Vec3  # roll: the roll axis; aim: the aim axis (signed); rotation: not read
    weight: float  # 0 to 1
    rest: Quat  # the destination node's rest rotation in its parent node's frame
    source_rest: Quat  # the source node's rest rotation in its parent node's frame


class JointConstraints:
    """The constraints of one joint table, applied to its poses."""

    def __init__(self, constraints: Sequence[JointConstraint], parents: Sequence[int], offsets: Sequence[Vec3],
                 rotations: Sequence[Quat]):
        self.constraints = tuple(constraints)
        self.joints = [c.joint for c in self.constraints]
        self._parents = list(parents)
        self._offsets = list(offsets)
        self._rest = list(rotations)  # in the parent joint's frame, as the joint table has them
        # a roll's source turn in its destination's rest frame is C⁻¹ q C, C = source_rest⁻¹ rest
        self._between = [quat_product(inverse(c.source_rest), c.rest) for c in self.constraints]
        children: dict[int, list[int]] = {}
        for joint, parent in enumerate(self._parents):
            children.setdefault(parent, []).append(joint)
        self._under: list[list[int]] = []  # the joints a constraint moves: its destination and the joints under it
        for c in self.constraints:
            moved, stack = [], [c.joint]
            while stack:
                joint = stack.pop()
                moved.append(joint)
                stack.extend(children.get(joint, ()))
            self._under.append(moved)

    def __len__(self) -> int:
        return len(self.constraints)

    def apply(self, pose: Sequence[Sequence[float]]) -> dict[int, Quat]:
        """The rotation each constraint gives its joint (relative to its rest) for ``pose``, one rotation (x, y, z, w)
        per joint relative to its rest, as it is before the constraints."""
        given: dict[int, Quat] = {}  # joint -> its constraint's rotation
        frames: dict[int, tuple[Vec3, Quat]] = {}  # joint -> its position and rotation in the model's frame
        for c, moved, between in zip(self.constraints, self._under, self._between):
            if c.kind == "rotation":
                turn = _turned(c.source, pose, given)
            elif c.kind == "roll":
                # the source's turn in its parent's frame, then in the destination's rest frame, less the swing
                turn = twist(quat_product(quat_product(inverse(between), _turned(c.source, pose, given)), between),
                             c.axis)
            else:
                parent = self._parents[c.joint]
                at, up = ((0.0, 0.0, 0.0), IDENTITY_QUAT) if parent < 0 else self._frame(parent, pose, given, frames)
                rest = quat_product(up, self._rest[c.joint])  # the destination's rotation at rest under its parent now
                moved_to = rotate(up, self._offsets[c.joint])
                source = self._frame(c.source, pose, given, frames)[0]
                aim = (source[0] - at[0] - moved_to[0], source[1] - at[1] - moved_to[1], source[2] - at[2] - moved_to[2])
                size = math.sqrt(aim[0] * aim[0] + aim[1] * aim[1] + aim[2] * aim[2])
                if size < 1e-9:  # the source is where the destination is: no direction to aim along
                    given[c.joint] = _turned(c.joint, pose, given)
                    continue
                to = (aim[0] / size, aim[1] / size, aim[2] / size)
                turn = quat_product(quat_product(inverse(rest), from_to(rotate(rest, c.axis), to)), rest)
            given[c.joint] = toward(turn, c.weight)
            for joint in moved:  # their frames changed with it
                frames.pop(joint, None)
        return given

    def _frame(self, joint: int, pose: Sequence[Sequence[float]], given: dict[int, Quat],
               frames: dict[int, tuple[Vec3, Quat]]) -> tuple[Vec3, Quat]:
        """The position and rotation of ``joint`` in the model's frame, kept in ``frames`` with those above it."""
        chain = []
        at = joint
        while at >= 0 and at not in frames:
            chain.append(at)
            at = self._parents[at]
        position, turn = ((0.0, 0.0, 0.0), IDENTITY_QUAT) if at < 0 else frames[at]
        for at in reversed(chain):
            moved = rotate(turn, self._offsets[at])
            position = (position[0] + moved[0], position[1] + moved[1], position[2] + moved[2])
            turn = quat_product(quat_product(turn, self._rest[at]), _turned(at, pose, given))
            frames[at] = (position, turn)
        return frames[joint]


def _turned(joint: int, pose: Sequence[Sequence[float]], given: dict[int, Quat]) -> Quat:
    """The rotation of ``joint``: its constraint's when it was given, else the pose's."""
    q = given.get(joint)
    if q is None:
        row = pose[joint]
        q = (row[0], row[1], row[2], row[3])
    return q
