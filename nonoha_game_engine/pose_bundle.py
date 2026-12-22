"""PoseBundleNode ("PoseBundle"): the poses of the Articulated entities as one small binary value, for the pages.

In the publish phase it reads ``JointPose`` (``articulation.py``) of every entity with ``Articulated`` and sends one
bundle on the output ``bundle`` (u8, its length the bundle's), then the step. A page reads it with
``static/nge-pose.js`` and draws the pose on the bones of the same model (the catalog's ``model_defs``).

The bundle (little endian; ``FORMAT`` 1):

- the head, 16 bytes: tick u32, format u16, rows u16, time f64 (seconds since the world's first tick, the time of the
  signals, so a page places it on the clock it learns from them);
- then each row: entity id u32, model u16 (a number of ``models``), joints u16, then for each joint its rotation
  relative to the rest rotation as i16 x, y, z, w (steps of 1/32767; w is 0 or more).

A row is 8 + 8 × joints bytes, so every row starts on a multiple of 8. A world with no Articulated entity sends
nothing.
"""

from __future__ import annotations

import struct
from typing import ClassVar

import numpy as np
from nonoha_core.data_type import name_to_port_value_type
from nonoha_core.node import NodeDoc, add_node_output_port
from nonoha_core.port import StaticTypeOutputPort

from .articulation import ARTICULATED, JOINT_POSE
from .ecs import World
from .step import PHASE_PUBLISH
from .system_node import SystemNode
from .systems import Context

FORMAT = 1
HEAD = struct.Struct("<IHHd")
ROW = struct.Struct("<IHH")
ROT_STEPS = 32767


def quantize(rotations: np.ndarray) -> np.ndarray:
    """Unit rotations (n × 4, x y z w) as i16 in steps of 1/32767, with w 0 or more (q and -q are the same turn)."""
    q = np.asarray(rotations, dtype=np.float64)
    size = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(size > 1e-9, q / np.maximum(size, 1e-9), np.array([0.0, 0.0, 0.0, 1.0]))  # zeros: the identity
    q = np.where(q[:, 3:4] < 0.0, -q, q)
    return np.round(np.clip(q, -1.0, 1.0) * ROT_STEPS).astype("<i2")


def pose_bundle(tick: int, now: float, ids, models, poses) -> bytes:
    """The bundle of one tick: ``poses`` holds, for each id, its joints' rotations (count × 4)."""
    parts = [HEAD.pack(tick & 0xFFFFFFFF, FORMAT, len(ids), now)]
    for entity, model, pose in zip(ids, models, poses):
        parts.append(ROW.pack(int(entity) & 0xFFFFFFFF, int(model), len(pose)))
        parts.append(quantize(pose).tobytes())
    return b"".join(parts)


class PoseBundleNode(SystemNode):
    """Send the poses of the Articulated entities (JointPose) as one bundle, every publish step"""

    NODE_TYPE = "PoseBundle"
    PHASES = (PHASE_PUBLISH,)
    COMPONENTS: ClassVar[dict] = {"Articulated": ARTICULATED, "JointPose": JOINT_POSE}

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        outputs = {"bundle": "u8: the poses of this tick (static/nge-pose.js reads it)",
                   "step": doc.outputs["step"] + " (after the bundle)"}
        return NodeDoc(description=doc.description, category=doc.category, inputs=doc.inputs, outputs=outputs)

    def __init__(self, name: str):
        super().__init__(name)
        self._bundle = StaticTypeOutputPort("bundle", [name_to_port_value_type("u8")])
        add_node_output_port(self, self._bundle)
        self.outputs["step"] = self.outputs.pop("step")  # the bundle first, then the step

    def run(self, world: World, ctx: Context) -> None:
        rows = world.view("Articulated", "JointPose")
        if len(rows) == 0:
            return
        counts = world.col("JointPose", "count")[rows].astype(np.int64)
        rot = world.col("JointPose", "rot")
        poses = [rot[row, :count] for row, count in zip(rows.tolist(), counts.tolist())]
        bundle = pose_bundle(self.step.tick, self.step.now, world.ids(rows).tolist(),
                             world.col("Articulated", "model")[rows].tolist(), poses)
        self._bundle.dispatch([np.frombuffer(bundle, dtype=np.uint8)])
