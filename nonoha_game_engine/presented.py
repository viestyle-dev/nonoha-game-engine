"""PresentedNode ("Presented"): what a renderer says it has shown, met with the world's own times.

A renderer (anything that draws the delivered state: a page on the same machine, a node of this engine, a display)
sends ``presented`` each time it shows another tick: ``u32[3]`` (epoch, the tick shown, how many ticks it passed over
since the one it showed before) and ``f64`` (the time on the renderer's own clock, seconds). The node is chained to the
World's ``publish`` (after the ``Delivery`` whose state the renderer draws), where it keeps when each tick began
(``ctx.tick_started``, the World's ``perf_counter`` taken as it reads ``now``). When a ``presented`` comes it sends on
``presented``:

- ``u32[4]``: epoch, the tick shown, passed over, the ticks the world is ahead by now (its tick - the tick shown);
- ``f64[4]``: the renderer's time, the ``now`` of the tick shown (the world's seconds), how long ago that tick began
  (seconds on this machine's clock: its ``now`` was read -> stepped -> sent -> drawn -> said so), and the world's
  seconds at this arrival (the ``now`` of the newest tick + the time since it began).

The third number needs no joining of two clocks: both ends of it are read here. A tick that is not kept any more
(older than ``keep`` ticks, or of another epoch) gives NaN for the times of the tick.
The counts ``received``, ``passed_over`` (the sum of what the renderer said) and ``unknown`` are the node's.
"""

from __future__ import annotations

import time
from collections import OrderedDict

import numpy as np

from nonoha_core.data_type import name_to_port_value_type
from nonoha_core.node import NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort, StaticTypeOutputPort

from .step import PHASE_PUBLISH
from .system_node import SystemNode

PRESENTED_TYPES = ("u32[3]", "f64")  # what a renderer sends: epoch, tick, passed over; its own time
ANSWER_TYPES = ("u32[4]", "f64[4]")


class PresentedNode(SystemNode):
    """Meet what a renderer says it has shown with the times of the world's ticks"""

    NODE_TYPE = "Presented"
    PHASES = (PHASE_PUBLISH,)
    PROPERTIES = {
        "keep": {"description": "How many ticks' times are kept (1..65535)", "data_type": "i32", "default_value": 600},
    }

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        return NodeDoc(
            description=doc.description, category=doc.category,
            inputs={**doc.inputs, "presented": "From a renderer: epoch, the tick shown, ticks passed over (u32[3]); "
                                               "the renderer's time in seconds (f64); a batch is read row by row"},
            outputs={**doc.outputs, "presented": "epoch, tick shown, passed over, ticks the world is ahead (u32[4]); "
                                                 "renderer's time, now of that tick, seconds since that tick began, "
                                                 "the world's seconds at arrival (f64[4])"})

    def __init__(self, name: str):
        super().__init__(name)
        port = StaticTypeInputPort("presented", [name_to_port_value_type(t) for t in PRESENTED_TYPES])
        port.subscribe(id(self), self._on_presented)
        self.inputs["presented"] = port
        self._answer = self.outputs["presented"] = StaticTypeOutputPort(
            "presented", [name_to_port_value_type(t) for t in ANSWER_TYPES])
        self._perf = time.perf_counter
        self._sent: OrderedDict[tuple[int, int], tuple[float, float]] = OrderedDict()  # (epoch, tick) -> (now, began)
        self._newest: tuple[int, int, float, float] | None = None  # epoch, tick, now, began
        self.received = 0
        self.passed_over = 0
        self.unknown = 0

    def set_properties(self, properties):
        if "keep" in properties:
            keep = int(properties["keep"])
            if not 1 <= keep <= 65535:
                raise ValueError("keep must be 1..65535")
            self.properties["keep"] = keep
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    def run(self, world, ctx):
        step, at = self.step, ctx.tick_started
        self._sent[(step.epoch, step.tick)] = (step.now, at)
        self._newest = (step.epoch, step.tick, step.now, at)
        while len(self._sent) > int(self.properties["keep"]):
            self._sent.popitem(last=False)

    def _on_presented(self, values: list[PortValue]):
        at = self._perf()
        heads = np.asarray(values[0]).reshape(-1, 3)
        times = np.asarray(values[1], dtype=np.float64).reshape(-1)
        out_head, out_times = [], []
        for (epoch, tick, passed), renderer_time in zip(heads.tolist(), times.tolist()):
            self.received += 1
            self.passed_over += passed
            sent = self._sent.get((epoch, tick))
            if sent is None:
                self.unknown += 1
            now_of_tick, age = (sent[0], at - sent[1]) if sent else (np.nan, np.nan)
            newest = self._newest
            same_run = newest is not None and newest[0] == epoch
            ahead = max(0, newest[1] - tick) if same_run else 0
            world_now = newest[2] + (at - newest[3]) if same_run else np.nan
            out_head.append([epoch, tick, passed, ahead])
            out_times.append([renderer_time, now_of_tick, age, world_now])
        if out_head:
            self._answer.dispatch([np.array(out_head, dtype=np.uint32), np.array(out_times, dtype=np.float64)])
