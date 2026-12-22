"""The step: the one value that walks a chain of nodes through a tick of a world.

A port of this form carries two arrays, each with one row (the batch is the first axis):
``u32[4]`` (world number, epoch, tick, phase) and ``f64[2]`` (now, dt; seconds). The numbers come
first: an edge that connects a single value of a port carries only the port's first value.
The world itself is not carried; who receives a step looks it up in ``worlds`` by number and epoch.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

STEP_TYPES = ("u32[4]", "f64[2]")
# 0 is "no phase": a value that was never set, or was read wrongly, is not taken for a step
PHASE_UPDATE = 1
PHASE_LATE = 2
PHASE_PUBLISH = 3
PHASES = (PHASE_UPDATE, PHASE_LATE, PHASE_PUBLISH)


class Step(NamedTuple):
    world_id: int
    epoch: int
    tick: int
    phase: int
    now: float  # seconds since the world's first tick
    dt: float  # seconds since the tick before


NO_STEP = Step(0, 0, 0, 0, 0.0, 0.0)


def make_step(world_id: int, epoch: int, tick: int, phase: int, now: float, dt: float) -> list[np.ndarray]:
    """The port values of one step. ``tick`` goes round at 2**32."""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}")
    head = np.array([[world_id, epoch, tick & 0xFFFFFFFF, phase]], dtype=np.uint32)
    return [head, np.array([[now, dt]], dtype=np.float64)]


def read_step(values) -> Step:
    """What ``make_step`` packed. ``NO_STEP`` (phase 0) when the values hold no row; the phase is given
    as it is (0 or one this module does not name is for the caller to pass over)."""
    if len(values) < 2:
        return NO_STEP
    head = np.asarray(values[0]).reshape(-1, 4)
    times = np.asarray(values[1]).reshape(-1, 2)
    if not len(head) or not len(times):
        return NO_STEP
    world_id, epoch, tick, phase = (int(v) for v in head[-1])
    return Step(world_id, epoch, tick, phase, float(times[-1, 0]), float(times[-1, 1]))
