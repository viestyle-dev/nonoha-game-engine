"""DeliveryNode ("Delivery"): sends what goes out of a world, as a system of the publish phase.

A thin wrap of ``Publisher`` (publisher.py, the only copy of the delivery), chained to the World's ``publish``. It
holds the outputs and the limits of the delivery. It reads the epoch, the tick and now from the step; the world,
``ctx.resources``, ``ctx.resources_rev``, ``ctx.prefabs``, ``ctx.globals`` and ``ctx.tick_started`` from the table of worlds.
"""

from __future__ import annotations

import time

from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import NodeDoc
from nonoha_core.port import StaticTypeOutputPort

from .publisher import LIMIT_PROPERTIES, OUTPUT_DOCS, OUTPUTS, Publisher, check_limits
from .step import PHASE_PUBLISH
from .system_node import SystemNode


class DeliveryNode(SystemNode):
    """Send the public state of the world: catalog, scene, scene_full, signals, stats"""

    NODE_TYPE = "Delivery"
    PHASES = (PHASE_PUBLISH,)
    PROPERTIES = dict(LIMIT_PROPERTIES)

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        return NodeDoc(description=doc.description, category=doc.category, inputs=doc.inputs,
                       outputs={**doc.outputs, **OUTPUT_DOCS})

    def __init__(self, name: str):
        super().__init__(name)
        self._sent = {}
        for port_name, types in OUTPUTS.items():
            self._sent[port_name] = self.outputs[port_name] = StaticTypeOutputPort(
                port_name, [name_to_port_value_type(t) for t in types])
        self._perf = time.perf_counter
        self.publisher = Publisher(lambda port_name, values: self._sent[port_name].dispatch(values), self.properties)

    def set_properties(self, properties: dict[str, PropertyDataType]):
        limits = check_limits({**self.properties, **properties})
        self.properties.update(limits)
        self.publisher.configure(limits)
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    def run(self, world, ctx):
        step = self.step
        self.publisher.publish(world, ctx, step.epoch, step.tick, step.now, self._perf)
