"""InspectNode ("Inspect"): the entities of the world and every value of the ones selected, as a str of JSON
(publish).

It reads every type, public or not, so it sends only from a graph marked hidden (a client below full does not see
inside it). The mark is read at every step (a graph can be marked or unmarked while it runs), with
``host.in_hidden_graph`` (the one place that reads the graph's ``persist``).

Properties: ``max_entities`` (i32, 256): how many entities the list holds at most; ``max_selected`` (i32, 16): how
many entities ``selected`` holds at most; ``max_hz`` (f64, 2): how often it may send at most.

Input ``select`` (str): the IDs to show whole, as a JSON list of numbers (``[1048577, 3]``); the port holds it until
another comes. An ID that is not alive is left out.

Output ``inspect`` (str), then ``step``::

    {"format": 1, "epoch": …, "tick": …, "running": ctx.running (true: run, false: edit),
     "count": live entities, "left_out": entities not in the list,
     "entities": [{"id": …, "name": its name or null, "parent": the id of Parent.parent or null,
                   "types": [type, …]}, …],
     "selected": {id: {type: {field: value}}}, "selected_left_out": selected entities not in ``selected``}

The entities are the live ones in the order of their rows, the first ``max_entities``. ``selected`` holds the first
``max_selected`` live entities of ``select`` (in its order, an ID given twice once): their ``schema.entity_doc``, a
field that declares ``names`` written as its name in that list of ``ctx.resources`` (``schema.named_fields``, as
``scene.to_doc`` writes it; a number outside the list stays a number). ``running`` lets a page opened later read whether the world is edited or run (the op
``mode``); a change of it changes the text, so it goes out again. The text goes out when it differs from the one sent last (``tick`` is not compared: it moves
at every step) and ``1/max_hz`` s have passed since then in the same run (the epoch: the first text of a world built
again goes out at once). Nothing is written to the world.

The text is made only when it can go out, so a step that sends nothing costs next to nothing:

- not while nobody receives it (``host.has_receivers``: no edge from ``inspect`` to another node, no endpoint
  connection of the graph, no probe; when it cannot be told, as if someone does). A reader by REST only is not seen:
  it reads the text held last until a connection comes. When someone comes, the next step looks at once, and sends
  what differs from the text sent last at once (the spacing counts from the first text after nobody received);
- not again within ``1/max_hz`` s of the last look in the same run. It looks at once when the epoch changes (a world
  built again), when ``running`` changes, and when ``select`` comes. So a change of the world goes out at most
  ``1/max_hz`` s after it was made.

In a graph that is not hidden (or whose mark cannot be read) nothing is sent, with one warning; when the graph stops
being hidden after a text was sent, an empty str is sent once, so the last text does not stay on the port.
"""

from __future__ import annotations

import json

import numpy as np
from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort, StaticTypeOutputPort

from . import host
from . import schema as _schema
from . import snapshot
from .ecs import World
from .step import PHASE_PUBLISH
from .system_node import SystemNode
from .systems import Context

FORMAT = 1  # goes up when a key is taken off or comes to mean another thing; a key added (a row's name, running,
# selected_left_out) keeps it, and so does a value of ``selected`` written by name (a page sends a name or a number)


def _str_port(port_type, name: str):
    return port_type(name, [name_to_port_value_type("str")])


def read_select(text) -> tuple[int, ...]:
    """The IDs of ``select``; ValueError when it is not a JSON list of whole numbers (u32)."""
    ids = json.loads(str(text)) if str(text).strip() else []
    if not isinstance(ids, list) or not all(type(i) is int and 0 <= i <= 0xFFFFFFFF for i in ids):
        raise ValueError("select is a JSON list of IDs (whole numbers of u32)")
    return tuple(ids)


def entity_list(world: World, max_entities: int) -> tuple[list[dict], int, int]:
    """The first ``max_entities`` live entities (``{"id", "name", "parent", "types"}``), how many are alive, and how many
    were left out."""
    rows = np.nonzero(world.alive)[0]
    count = len(rows)
    rows = rows[:max_entities]
    parent = world.types.get("Parent")
    has = {name: t.has[rows] for name, t in world.types.items()}
    out = []
    for i, (row, entity) in enumerate(zip(rows.tolist(), world.ids(rows).tolist())):
        out.append({
            "id": entity,
            "name": world.names.get(row),
            "parent": int(parent.columns["parent"][row]) if parent is not None and has["Parent"][i] else None,
            "types": [name for name in world.types if has[name][i]],
        })
    return out, count, count - len(rows)


def selected_doc(world: World, ctx, select, max_selected: int) -> tuple[dict, int]:
    """``{id: {type: {field: value}}}`` of the first ``max_selected`` live entities of ``select`` (in its order, an ID
    given twice once; names written by ``schema.named_fields``), and how many live ones were left out."""
    rows = list(dict.fromkeys(world.indices(np.array(select, dtype=np.uint32)).tolist()))
    doc = _schema.entity_doc(world, rows[:max_selected])
    resources = ctx.resources if ctx is not None else None
    return {i: _schema.named_fields(world, resources, values) for i, values in doc.items()}, len(rows[max_selected:])


class InspectNode(SystemNode):
    """Send the entities of the world and every value of the selected ones, as JSON (only from a hidden graph)"""

    NODE_TYPE = "Inspect"
    PHASES = (PHASE_PUBLISH,)
    PROPERTIES = {
        "max_entities": {"description": "Entities in the list at most", "data_type": "i32", "default_value": 256},
        "max_selected": {"description": "Selected entities sent whole at most", "data_type": "i32",
                         "default_value": 16},
        "max_hz": {"description": "Times a second it sends at most", "data_type": "f64", "default_value": 2.0},
    }

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        return NodeDoc(
            description=doc.description, category=doc.category,
            inputs={**doc.inputs, "select": "str: the IDs to show whole, a JSON list ([1048577, 3])"},
            outputs={"inspect": "str: the entities and the values of the selected ones, JSON (format 1)",
                     **doc.outputs},
        )

    def __init__(self, name: str):
        super().__init__(name)
        self.properties.update({k: v["default_value"] for k, v in self.PROPERTIES.items()})
        select = self.inputs["select"] = _str_port(StaticTypeInputPort, "select")
        select.subscribe(id(self), self._on_select)
        self._inspect = _str_port(StaticTypeOutputPort, "inspect")
        self.outputs = {"inspect": self._inspect, "step": self._out}
        self._select: tuple[int, ...] = ()
        self._sent: str | None = None  # the text sent last, without its tick
        self._sent_at: tuple[int, float] | None = None  # (epoch, now) of the text sent last: a new run counts now from 0
        self._looked: tuple[int, float, bool] | None = None  # (epoch, now, running) of the text made last; None: look

    def set_properties(self, properties: dict[str, PropertyDataType]):
        new = {**self.properties, **{k: v for k, v in properties.items() if k in self.PROPERTIES}}
        max_entities, max_selected, max_hz = int(new["max_entities"]), int(new["max_selected"]), float(new["max_hz"])
        if max_entities < 0 or max_selected < 0 or not max_hz > 0:
            raise ValueError("max_entities and max_selected are 0 or more and max_hz more than 0")
        self.properties.update(max_entities=max_entities, max_selected=max_selected, max_hz=max_hz)
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    def _on_select(self, values: list[PortValue]):
        try:
            self._select = read_select(np.asarray(values[0]).ravel()[-1])
        except (ValueError, IndexError):
            self._select = ()
            self._warn_once("select", "select could not be read; nothing is selected until another comes")
        self._looked = None  # a new selection is looked at, at the next step

    def run(self, world: World, ctx: Context) -> None:
        hidden = host.in_hidden_graph(self)
        if not hidden:
            if hidden is None:
                self._warn_once("unknown", "the mark hidden of the graph cannot be read; nothing is sent")
            else:
                self._warn_once("visible", "the graph is not hidden; nothing is sent (Inspect shows types that "
                                           "are not public)")
            if self._sent is not None:  # what was sent while hidden does not stay on the port for all to read
                self._sent = self._sent_at = None
                self._inspect.dispatch([np.array([""], dtype=np.dtypes.StringDType())])
            return
        if host.has_receivers(self, self._inspect) is False:
            self._looked = self._sent_at = None  # whoever comes is given the text at the next step
            return
        step = self.step
        running = bool(ctx.running)
        period = 1.0 / float(self.properties["max_hz"])
        looked = self._looked
        if looked is not None and looked[0] == step.epoch and looked[2] == running and step.now - looked[1] < period:
            return  # looked at in this run within 1/max_hz s: the text is not made again
        self._looked = (step.epoch, step.now, running)
        entities, count, left_out = entity_list(world, int(self.properties["max_entities"]))
        selected, selected_left_out = selected_doc(world, ctx, self._select, int(self.properties["max_selected"]))
        doc = {"format": FORMAT, "epoch": step.epoch, "running": running, "count": count,
               "left_out": left_out, "entities": entities, "selected": selected,
               "selected_left_out": selected_left_out}
        key = json.dumps(doc, sort_keys=True)
        if key == self._sent:
            return
        if (self._sent_at is not None and self._sent_at[0] == step.epoch
                and step.now - self._sent_at[1] < period):
            return  # too soon in the same run (a world built again has a new epoch and its now begins again)
        self._sent, self._sent_at = key, (step.epoch, step.now)
        self._inspect.dispatch(snapshot.json_values({**doc, "tick": step.tick}))
