"""WriteNode ("Write"): writes columns of the world by ID, as a system in a chain (update or late).

Properties (both str):

- ``fields``: as ``Query``'s (``query.parse_fields``): ``Type.field``, comma separated; a type that is not a core one
  writes its column type (``Type.field:f32[3]``).
- ``input_types``: the port types the data comes in, comma separated: one for every field, or one per field (an
  empty one is the column's type). Empty: the columns' types. A type has the shape of its column and a dtype that
  casts to the column's as numpy's ``same_kind`` (``f64[3]`` into an ``f32[3]`` column: an edge from ``f64[3]`` to
  ``f32[3]`` does not connect, so the narrowing is done here).

Inputs, in this order: ``step``, ``ids`` (u32) and one port per field, named ``Type_field`` (as ``Query``'s outputs).

The data inputs are only held. When a step comes, the held data is written once, then dropped: to the rows of the
ids that are alive and have the field's type (others are passed over), as ``astype(column dtype, "same_kind")``. A
field whose data did not come is not written. When the number of rows of a field differs from that of ``ids``,
nothing is written: one warning, counted in ``errors``. A step of publish is passed over by the base (``Write`` does
not run there), and the data stays held until a step of update or late.

The types and fields are compared with the world as ``Query``'s are (``query.FieldsSystem``).
"""

from __future__ import annotations

import numpy as np
from nonoha_core.data_type import name_to_port_value_type
from nonoha_core.node import NodeDoc, add_node_input_port
from nonoha_core.port import PortValue, StaticTypeInputPort

from . import schema as _schema
from .ecs import World, id_index
from .query import Field, FieldsSystem, parse_fields, read_port_type
from .step import PHASE_LATE, PHASE_UPDATE
from .systems import Context


def _dtype_shape(port_type: str) -> tuple[np.dtype, tuple[int, ...]]:
    pt = name_to_port_value_type(port_type)
    return np.dtype(_schema.PORT_NAMES[port_type.split("[", 1)[0]]), tuple(pt.shape)


def parse_input_types(text, fields: tuple[Field, ...]) -> tuple[str, ...]:
    """The port type of each field's input. ValueError when the count is neither 1 nor that of the fields, a type
    cannot be read, its shape is not the column's, or its dtype does not cast to the column's as ``same_kind``."""
    names = [n.strip() for n in str(text).split(",")] if str(text).strip() else []
    if len(names) == 1:
        names = names * len(fields)
    elif names and len(names) != len(fields):
        raise ValueError(f"input_types: {len(names)} types for {len(fields)} fields (write one, or one per field)")
    out = []
    for f, written in zip(fields, names or [""] * len(fields)):
        if not written:
            out.append(f.port_type)
            continue
        item = f"{f.type}.{f.field}:{written}"
        port_type = read_port_type(written, item)
        (dtype, shape), (column, column_shape) = _dtype_shape(port_type), _dtype_shape(f.port_type)
        if shape != column_shape:
            raise ValueError(f"{item!r}: the shape is not the column's ({f.port_type})")
        if not np.can_cast(dtype, column, casting="same_kind"):
            raise ValueError(f"{item!r}: {port_type} does not cast to the column's {f.port_type} (same_kind)")
        out.append(port_type)
    return tuple(out)


class WriteNode(FieldsSystem):
    """Write the data held to the columns of the rows of its ids, once per step"""

    NODE_TYPE = "Write"
    _SIDE = "inputs"
    PHASES = (PHASE_UPDATE, PHASE_LATE)
    PROPERTIES = {
        "fields": {"description": "Type.field, comma separated; a type that is not a core one writes its column type "
                                  "(Type.field:f32[3])", "data_type": "str", "default_value": ""},
        "input_types": {"description": "The port types of the data, comma separated: one for all, or one per field "
                                       "(empty: the column's type; f64[3] into f32[3] is cast here)",
                        "data_type": "str", "default_value": ""},
    }

    @classmethod
    def describe(cls, properties=None):
        doc = super().describe(properties)
        properties = properties or {}
        try:
            fields = parse_fields(properties.get("fields", ""))
            types = parse_input_types(properties.get("input_types", ""), fields)
        except ValueError:
            fields, types = (), ()
        inputs = {"step": doc.inputs["step"] + " (writes the data held)", "ids": "u32: the IDs of the rows to write"}
        inputs.update({f.port: f"{t}: {f.type}.{f.field} of the rows" for f, t in zip(fields, types)})
        return NodeDoc(description=doc.description, category=doc.category, inputs=inputs, outputs=doc.outputs)

    def __init__(self, name: str):
        super().__init__(name)
        self._input_types: tuple[str, ...] = ()
        self._held: dict[str, np.ndarray] = {}  # port name (ids, Type_field) -> the data held until a step
        self._ids = StaticTypeInputPort("ids", [name_to_port_value_type("u32")])
        self._ids.subscribe(id(self), lambda values: self._hold("ids", values))
        add_node_input_port(self, self._ids)
        self._make_ports()

    def _take(self, properties, fields):
        self._input_types = parse_input_types(properties["input_types"], fields)

    def _port_types(self):
        return self._input_types

    def _hold(self, name: str, values: list[PortValue]):
        self._held[name] = values[0]

    def _new_port(self, name, port_type):
        port = StaticTypeInputPort(name, [name_to_port_value_type(port_type)])
        port.subscribe(id(self), lambda values, name=name: self._hold(name, values))
        return port

    def _order(self):
        return ("step", "ids", *self._ports)

    def _ports_changed(self):
        self._held.clear()

    def run(self, world: World, ctx: Context) -> None:
        held, self._held = self._held, {}  # once per step: what is held is dropped, written or not
        if "ids" not in held:
            return
        ids = np.atleast_1d(np.asarray(held["ids"], dtype=np.uint32))
        data = [(f, np.asarray(held[f.port])) for f in self._fields if f.port in held]
        wrong = [f.port for f, v in data if v.ndim == 0 or len(v) != len(ids)]
        if wrong:
            self.errors += 1
            self._warn_once("rows", "nothing written: the rows of %s are not as many as the ids (%d); %d so far",
                            ", ".join(wrong), len(ids), self.errors)
            return
        alive = world.is_alive(ids)
        index = np.where(alive, id_index(ids), 0).astype(np.intp)
        for f, v in data:
            ok = alive & world.has(f.type)[index]
            column = world.col(f.type, f.field)
            column[index[ok]] = v[ok].astype(column.dtype, casting="same_kind")
