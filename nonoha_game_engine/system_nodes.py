"""The standard systems as nodes. Each wraps the function of ``systems.py``; the work is written there only.

In a chain: update -> SpawnerSystem -> TimedSystem -> LifetimeSystem; late -> HierarchySystem.
"""

from __future__ import annotations

from . import systems
from .step import PHASE_LATE, PHASE_UPDATE
from .system_node import SystemNode


class SpawnerSystem(SystemNode):
    """Turn each SpawnRequest into its prefab's root and children"""

    NODE_TYPE = "SpawnerSystem"
    PHASES = (PHASE_UPDATE,)

    def run(self, world, ctx):
        systems.spawner(world, ctx)


class TimedSystem(SystemNode):
    """Turn Start into Timed (and Lifetime when it has a duration)"""

    NODE_TYPE = "TimedSystem"
    PHASES = (PHASE_UPDATE,)

    def run(self, world, ctx):
        systems.timed(world, ctx)


class LifetimeSystem(SystemNode):
    """Destroy what has reached its end and what has lost its parent"""

    NODE_TYPE = "LifetimeSystem"
    PHASES = (PHASE_UPDATE,)

    def run(self, world, ctx):
        systems.lifetime(world, ctx)


class HierarchySystem(SystemNode):
    """LocalToWorld from LocalTransform, parents before children"""

    NODE_TYPE = "HierarchySystem"
    PHASES = (PHASE_LATE,)

    def run(self, world, ctx):
        systems.hierarchy(world, ctx)


STANDARD_SYSTEMS = (SpawnerSystem, TimedSystem, LifetimeSystem, HierarchySystem)
