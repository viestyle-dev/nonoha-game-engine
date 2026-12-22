"""QueryNode ("Query"): reads rows of the world as columns, as a system in a chain (update, late or publish).

``FieldsSystem`` is the base of ``Query`` and ``Write`` (``write.py``): the property ``fields``, one port per field,
``COMPONENTS`` from the types named, and the fields compared with the world. It is written here only.

Properties (all str):

- ``include``, ``exclude``: type names, comma separated. The rows are the live entities that have every type of
  ``include`` and of ``fields``, and none of ``exclude``.
- ``fields``: ``Type.field``, comma separated. A field of a core type (``schema.SCHEMA``) takes its port type from
  the core form (``float32`` and ``[3]`` -> ``f32[3]``). A field of another type needs its port type written:
  ``Type.field:f32[3]``.

Outputs, in this order: ``ids`` (u32), one port per field, named ``Type_field`` (a ``.`` would read as
``node.port`` in an edge), and ``step``. When a step comes, the data goes out first, then the step.

The types and fields are checked against the world once per run of the world (number and epoch), at its first step,
by the base's check of ``COMPONENTS`` (each type named, as a name only) and then by the fields (the world has the
field, with the dtype and shape of its port). Anything else gives one warning; then no data goes out in that run of
the world, and the step is passed on. The ports are made again by ``set_properties``; a port whose name and type
stay is kept (its edges stay), a port that goes is taken with the core's ``remove_node_output_port`` (its edges stay
in the graph as invalid edges) and a new one is given with ``add_node_output_port`` (the invalid edges of its name
deliver again), without reading the graph again.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import (NodeDoc, add_node_input_port, add_node_output_port, remove_node_input_port,
                              remove_node_output_port)
from nonoha_core.port import StaticTypeOutputPort

from . import schema as _schema
from .ecs import World
from .step import PHASE_LATE, PHASE_PUBLISH, PHASE_UPDATE
from .system_node import SystemNode
from .systems import Context

logger = logging.getLogger(__name__)


class Field(NamedTuple):
    type: str
    field: str
    port_type: str  # f32[3]

    @property
    def port(self) -> str:
        return f"{self.type}_{self.field}"


def _names(text) -> tuple[str, ...]:
    return tuple(n.strip() for n in str(text).split(",") if n.strip())


def read_port_type(written: str, item: str) -> str:
    """The port type written (``f32[3]``); ValueError when it is not a number with a fixed shape."""
    try:
        pt = name_to_port_value_type(written)
    except Exception as e:
        raise ValueError(f"{item!r}: {written!r} is not a port type") from e
    if written.split("[", 1)[0] not in _schema.PORT_NAMES or any(n < 1 for n in pt.shape):
        raise ValueError(f"{item!r}: {written!r} is not a number with a fixed shape")
    return pt.name


def parse_fields(text) -> tuple[Field, ...]:
    """The fields of ``Type.field[:port type]``, comma separated. ValueError when one cannot be read, has no port
    type (a type that is not a core one), or two give the same port name."""
    core = _schema.SCHEMA["components"]
    out, ports = [], set()
    for item in _names(text):
        path, _, written = (s.strip() for s in item.partition(":"))
        type_name, dot, field = (s.strip() for s in path.partition("."))
        if not type_name or not dot or not field:
            raise ValueError(f"{item!r}: write a field as Type.field (or Type.field:f32[3])")
        if written:
            port_type = read_port_type(written, item)
        elif type_name in core:
            f = _schema.normalize(core[type_name])["fields"].get(field)
            if f is None:
                raise ValueError(f"{item!r}: the core type {type_name} has no field {field!r}")
            port_type = _schema.port_type(f["dtype"], f["shape"])
        else:
            raise ValueError(f"{item!r}: {type_name} is not a core type; write its port type (Type.field:f32[3])")
        f = Field(type_name, field, port_type)
        if f.port in ports:
            raise ValueError(f"{item!r}: the port {f.port} is named twice")
        ports.add(f.port)
        out.append(f)
    return tuple(out)


class FieldsSystem(SystemNode):
    """The base of a system with the property ``fields`` and one port per field (``Query``, ``Write``).

    The inheriting class makes a field's port (``_new_port``), names the side of the ports (``_SIDE``, "outputs" or
    "inputs") and their order (``_order``), may give it another type than the column's (``_port_types``), names more
    types (``_types``) and reads its other properties (``_take``, before anything changes).

    When ``fields`` changes, only the ports that go are taken with the core's ``remove_node_*_port`` and only the new
    ones are given with ``add_node_*_port``: the graph keeps the edges of a port that went as invalid edges, and they
    deliver again when a port of the same name comes back (with a type that connects). A port whose name and type stay
    is the same object, and its edges are not touched."""

    def __init__(self, name: str):
        super().__init__(name)
        self._fields: tuple[Field, ...] = ()
        self._ports: dict = {}  # port name -> the port of a field

    def set_properties(self, properties: dict[str, PropertyDataType]):
        new = {**self.properties, **{k: str(v) for k, v in properties.items() if k in self.PROPERTIES}}
        fields = parse_fields(new["fields"])  # nothing changes when it cannot be read
        self._take(new, fields)
        self.properties.update(new)
        self._fields = fields
        self._make_ports()
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    def _take(self, properties: dict, fields: tuple[Field, ...]) -> None:
        """Read the other properties; raise ValueError before changing anything."""

    def _port_types(self) -> tuple[str, ...]:
        return tuple(f.port_type for f in self._fields)

    def _types(self) -> tuple[str, ...]:
        return tuple(f.type for f in self._fields)

    def _new_port(self, name: str, port_type: str):
        raise NotImplementedError

    _SIDE = "outputs"  # the side of the fields' ports: "outputs" or "inputs"

    def _order(self) -> tuple[str, ...]:
        """The names of all the ports of the side, in their order."""
        raise NotImplementedError

    def _ports_changed(self) -> None:
        """Called after the ports of the fields were made again."""

    def _make_ports(self):
        """A port per field (one whose name and type stay is kept, with its edges); the types named go to
        ``COMPONENTS`` as names only."""
        old = self._ports
        self._ports = {}
        for f, port_type in zip(self._fields, self._port_types()):
            port = old.get(f.port)
            if port is None or [t.name for t in port.value_type_list] != [port_type]:
                port = self._new_port(f.port, port_type)
            self._ports[f.port] = port
        outputs = self._SIDE == "outputs"
        remove = remove_node_output_port if outputs else remove_node_input_port
        add = add_node_output_port if outputs else add_node_input_port
        for name, port in old.items():
            if self._ports.get(name) is not port:
                remove(self, name)  # its edges stay in the graph as invalid edges
        for name, port in self._ports.items():
            if old.get(name) is not port:
                add(self, port)  # the invalid edges of its name deliver again where they can
        ports = getattr(self, self._SIDE)
        order = self._order()
        # An added port went to the end: the same port objects are put in their order, and ports the node does not
        # name (the engine's property inputs, "@fields") follow in theirs
        for name in (*order, *(n for n in list(ports) if n not in order)):
            ports[name] = ports.pop(name)
        self._ports_changed()
        self.COMPONENTS = {name: {} for name in dict.fromkeys(self._types())}
        self._checked.clear()  # compared with the world again at its next step

    def _components_met(self, world: World) -> bool:
        if not super()._components_met(world):
            return False
        problems = []
        for f in self._fields:
            form = world.types[f.type].form["fields"].get(f.field)
            if form is None:
                problems.append(f"{f.type}.{f.field}: the world's {f.type} has no such field")
            elif _schema.port_type(form["dtype"], form["shape"]) != f.port_type:
                problems.append(f"{f.type}.{f.field}: the field is {f.port_type}, the world's column is "
                                f"{_schema.port_type(form['dtype'], form['shape'])}")
        if problems:
            logger.warning("%s: not run in this run of the world; %s", self.name, "; ".join(problems))
            return False
        return True


class QueryNode(FieldsSystem):
    """Read the rows of the world that have the types of include and none of exclude, as ids and columns"""

    NODE_TYPE = "Query"
    PHASES = (PHASE_UPDATE, PHASE_LATE, PHASE_PUBLISH)
    PROPERTIES = {
        "include": {"description": "Types the rows have, comma separated", "data_type": "str", "default_value": ""},
        "exclude": {"description": "Types the rows do not have, comma separated", "data_type": "str",
                    "default_value": ""},
        "fields": {"description": "Type.field, comma separated; a type that is not a core one writes its port type "
                                  "(Type.field:f32[3])", "data_type": "str", "default_value": ""},
    }

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        try:
            fields = parse_fields((properties or {}).get("fields", ""))
        except ValueError:
            fields = ()
        outputs = {"ids": "u32: the IDs of the rows"}
        outputs.update({f.port: f"{f.port_type}: {f.type}.{f.field} of the rows" for f in fields})
        outputs["step"] = doc.outputs["step"] + " (after the data)"
        return NodeDoc(description=doc.description, category=doc.category, inputs=doc.inputs, outputs=outputs)

    def __init__(self, name: str):
        super().__init__(name)
        self._include: tuple[str, ...] = ()
        self._exclude: tuple[str, ...] = ()
        self._ids = StaticTypeOutputPort("ids", [name_to_port_value_type("u32")])
        add_node_output_port(self, self._ids)
        self._make_ports()

    def _take(self, properties, fields):
        self._include, self._exclude = _names(properties["include"]), _names(properties["exclude"])

    def _types(self):
        return (*self._include, *super()._types(), *self._exclude)

    def _new_port(self, name, port_type):
        return StaticTypeOutputPort(name, [name_to_port_value_type(port_type)])

    def _order(self):
        return ("ids", *self._ports, "step")

    def run(self, world: World, ctx: Context) -> None:
        include = dict.fromkeys((*self._include, *(f.type for f in self._fields)))
        rows = world.view(*include, exclude=self._exclude)
        self._ids.dispatch([world.ids(rows).astype(np.uint32)])
        for f in self._fields:
            self._ports[f.port].dispatch([world.col(f.type, f.field)[rows]])
