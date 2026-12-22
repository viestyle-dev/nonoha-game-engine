"""SystemNode: the base of a system that runs when a step comes, as a node in a chain.

A system node has one input ``step`` and one output ``step`` (``step.STEP_TYPES``). When a step comes:

1. look the world up in the table by number and epoch; stop when it is not there (the step goes no further);
2. a phase not in ``PHASES``: warn once, do not ``run``, pass the step on;
3. the types in ``COMPONENTS`` are checked, once per run of the world (number and epoch), at its first step (when
   they were not met, again at the first step after ``World.schema_rev`` has moved: a type added later in the run):

   - ``{}`` or None names a type: the world must have it (its form is not compared);
   - a dict with ``fields`` (format 1, ``{"fields": {}}`` for a type with no field) declares a form: a node that runs
     in update or late registers it when the world does not have it; the same form (``schema.normalize``) is taken;
     a node that runs only in publish does not register, it only checks;

   a name the world does not have, another form, or a spec that is not one (a dtype that is not a number) gives one
   warning; the system is not ``run`` in that run of the world, and the step is passed on;
4. ``run(world, ctx)`` (the step itself is ``self.step``);
5. pass the step on.

An exception from ``run`` is logged and counted in ``errors``; the step is passed on.
The node does not call ``flush_outputs``: the one who started the dispatch (the clock, a graph's border) does.
The base holds no world, so ``activate`` and ``finalize`` leave the table alone.

A system of a user's plugin inherits this and is registered as any node (no other registry)::

    class Drift(SystemNode):
        NODE_TYPE = "Drift"
        def run(self, world, ctx):
            world.col("LocalTransform", "pos")[world.view("LocalTransform")] += ctx.dt * 0.1

    def register_nodes(registry):
        registry.register_node("Drift", Drift)
"""

from __future__ import annotations

import logging
from typing import ClassVar

from nonoha_core.data_type import name_to_port_value_type
from nonoha_core.node import BaseNode, NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort, StaticTypeOutputPort

from . import schema as _schema
from . import worlds
from .ecs import World
from .step import NO_STEP, PHASE_LATE, PHASE_UPDATE, PHASES, STEP_TYPES, Step, read_step
from .systems import Context

logger = logging.getLogger(__name__)

_PHASE_NAMES = {1: "update", 2: "late", 3: "publish"}


class SystemNode(BaseNode):
    NODE_TYPE: ClassVar[str] = "System"  # the name it is registered under
    DESCRIPTION: ClassVar[str] = ""
    PHASES: ClassVar[tuple[int, ...]] = (PHASE_UPDATE,)
    COMPONENTS: ClassVar[dict] = {}  # name -> {} (names a type) or a spec with "fields" (declares it; format 1)

    @classmethod
    def describe(cls, properties=None):
        phases = ", ".join(_PHASE_NAMES.get(p, str(p)) for p in cls.PHASES)
        return NodeDoc(
            description=(cls.DESCRIPTION or cls.__doc__ or cls.NODE_TYPE).strip().splitlines()[0]
            + f" (runs in: {phases})",
            category="Game Engine",
            inputs={"step": "The step of a world: number, epoch, tick, phase (u32[4]); now, dt (f64[2])"},
            outputs={"step": "The same step, after this system has run (or passed it over)"},
        )

    def __init__(self, name: str):
        super().__init__(name, self.NODE_TYPE)
        types = [name_to_port_value_type(n) for n in STEP_TYPES]
        port = StaticTypeInputPort("step", types)
        port.subscribe(id(self), self._on_step)
        self.inputs["step"] = port
        self._out = self.outputs["step"] = StaticTypeOutputPort("step", types)
        self.errors = 0  # exceptions from run
        self.step: Step = NO_STEP  # the step being received (``run`` reads the epoch, tick and now from it)
        self._warned: set[str] = set()
        # world number -> (epoch, World.schema_rev, whether COMPONENTS were met); not met: checked again when it moves
        self._checked: dict[int, tuple[int, int, bool]] = {}

    def run(self, world: World, ctx: Context) -> None:
        """What the system does to the world in one step. The inheriting class writes it."""

    def _warn_once(self, key: str, message: str, *args):
        if key not in self._warned:
            self._warned.add(key)
            logger.warning("%s: " + message, self.name, *args)

    @property
    def _writes(self) -> bool:
        """Whether the node runs in update or late (it may add types to the world)."""
        return any(p in (PHASE_UPDATE, PHASE_LATE) for p in self.PHASES)

    def _components_met(self, world: World) -> bool:
        """Check ``COMPONENTS`` against the world; register the declared types it does not have (update, late)."""
        problems, to_add = [], {}
        for name, spec in self.COMPONENTS.items():
            if not _schema.declares(spec):
                if name not in world.types:
                    problems.append(f"{name}: the world has no such type")
                continue
            try:
                form = _schema.normalize(spec)
            except ValueError as e:
                problems.append(f"{name}: {e}")
                continue
            t = world.types.get(name)
            if t is not None:
                if not _schema.same(t.form, form):
                    problems.append(f"{name}: the world has it in another form")
            elif self._writes:
                to_add[name] = spec
            else:
                problems.append(f"{name}: the world has no such type (a node of publish only does not register)")
        if problems:
            logger.warning("%s: not run in this run of the world; %s", self.name, "; ".join(problems))
            return False
        for name, spec in to_add.items():
            world.register(name, spec)
        return True

    def _on_step(self, values: list[PortValue]):
        step = self.step = read_step(values)
        entry = worlds.get(step.world_id, step.epoch)
        if entry is None:
            return  # no world (or another run of it): the chain stops here
        if step.phase not in self.PHASES:
            self._warn_once("phase", "a step of phase %d came; this system runs in %s", step.phase, self.PHASES)
        else:
            checked = self._checked.get(step.world_id)
            schema_rev = entry.world.schema_rev
            if checked is None or checked[0] != step.epoch or (not checked[2] and checked[1] != schema_rev):
                checked = self._checked[step.world_id] = (step.epoch, schema_rev, self._components_met(entry.world))
            if checked[2]:
                try:
                    self.run(entry.world, entry.ctx)
                except Exception:
                    self.errors += 1
                    logger.exception("%s: run failed (%d)", self.name, self.errors)
        self._out.dispatch(values)
