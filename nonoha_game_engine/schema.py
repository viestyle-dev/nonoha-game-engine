"""The schema of the components.

- ``SCHEMA``: the core types (``schema.json``, format 1), read once; a world is built with them.
- ``normalize(spec)``: one type's spec (``{"fields": …, "public": …, "persist": …, "command": …, "requires": […]}``)
  in the form two specs are compared in (a field's ``dtype`` is a number; ``requires`` is a sorted tuple of type
  names; a field's ``names`` is the key of a list of names in the resource table, or None). ``same(a, b)`` compares
  two such forms.
- ``port_type(dtype, shape)``: the port type of a normalized field (``f32[3]``).
- ``declares(spec)``: whether a ``SystemNode.COMPONENTS`` value declares a form (has ``fields``) or only names a type.
- ``dump(world)``: the types of one world as they were given (the catalog's ``schema``).
- ``entity_doc(world, rows, types)``: the values of entities as plain data (``Inspect``; ``save`` uses
  it too). A number that is not finite is the word ``"NaN"``, ``"Infinity"`` or ``"-Infinity"`` (``_plain``, the one
  place), so the data is strict JSON; ``np.asarray(word, dtype)`` reads the word back as the number.
- ``named_fields(world, resources, components)``: the values of ``entity_doc`` (one entity's ``{type: {field:
  value}}``) with each field that declares ``names`` written as its name (the one place a number becomes a name;
  ``scene.to_doc`` and ``Inspect`` call it).
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np

SCHEMA = json.loads((pathlib.Path(__file__).parent / "schema.json").read_text(encoding="utf-8"))

MARKS = ("public", "persist", "command")
# the short names of the port types (nonoha_core.data_type) for numbers, read before numpy's names: numpy reads
# "u8" and "i8" as 8 bytes (uint64, int64), a port as 8 bits
PORT_NAMES = {
    "bool": "bool",
    "i8": "int8", "u8": "uint8", "i16": "int16", "u16": "uint16",
    "i32": "int32", "u32": "uint32", "i64": "int64", "u64": "uint64",
    "f32": "float32", "f64": "float64", "c64": "complex64", "c128": "complex128",
}
NUMBER_KINDS = "biufc"  # numpy's kinds of bool, int, uint, float, complex
# a number that is not finite, as a word (strict JSON has no NaN or Infinity; numpy reads these words back)
WORDS = {"nan": "NaN", "inf": "Infinity", "-inf": "-Infinity"}


def port_type(dtype: str, shape: tuple[int, ...]) -> str:
    """The port type of a normalized field (``float32``, ``(3,)`` -> ``f32[3]``; ``(4, 4)`` -> ``f32[4x4]``)."""
    short = next(k for k, v in PORT_NAMES.items() if v == dtype)
    return short + (f"[{'x'.join(str(n) for n in shape)}]" if shape else "")


def dtype_of(name) -> np.dtype:
    """The numpy dtype of a field's ``dtype``: a short port name (``f32``) or a numpy name (``float32``, ``f4``).

    Only numbers (bool, integers, floats, complex) are columns; another dtype (``str``, ``any``, ``object``) is an
    error."""
    try:
        dtype = np.dtype(PORT_NAMES.get(name, name))
    except TypeError as e:
        raise ValueError(f"unknown dtype {name!r}") from e
    if dtype.kind not in NUMBER_KINDS:
        raise ValueError(f"dtype {name!r} is not a number (a column holds bool, integers, floats or complex)")
    return dtype


def normalize(spec) -> dict:
    """``{"fields": {field: {"dtype": name, "shape": tuple, "default": ndarray, "names": key or None}},
    "public": bool, …, "requires": (name, …)}``.

    A field without ``shape`` has ``()``; without ``default``, the zeros of its shape; a mark not written is False.
    ``names`` (a field of integers only): the key of a list of names in the resource table (``ctx.resources``); the
    value is a number of that list, and a file or an ``edit`` may write the name instead (``requests._values`` reads
    it, ``scene.to_doc`` writes it); not written, it is None.
    ``requires`` (the types an entity is given with this one, ``World.add``) is a list of type names, kept sorted and
    once each; not written, it is ``()``. Other keys are left out. A spec without ``fields`` is an error (a type is declared by its fields; a type with no
    field is ``{"fields": {}}``)."""
    if not isinstance(spec, dict) or not isinstance(spec.get("fields"), dict):
        raise ValueError("a component spec needs 'fields' (a dict; {} for a type with no field)")
    fields = {}
    for field, f in spec["fields"].items():
        if not isinstance(f, dict) or "dtype" not in f:
            raise ValueError(f"field {field!r} needs a 'dtype'")
        dtype = dtype_of(f["dtype"])
        shape = tuple(int(n) for n in f.get("shape", ()))
        default = np.zeros(shape, dtype=dtype)
        if "default" in f:
            default[...] = f["default"]
        names = f.get("names")
        if names is not None and not (isinstance(names, str) and names):
            raise ValueError(f"field {field!r}: 'names' is the key of a list in the resource table")
        if names is not None and dtype.kind not in "iu":
            raise ValueError(f"field {field!r}: 'names' needs an integer dtype (the value is a number of the list)")
        fields[field] = {"dtype": dtype.name, "shape": shape, "default": default, "names": names}
    form = {"fields": fields}
    form.update({k: bool(spec.get(k, False)) for k in MARKS})
    requires = spec.get("requires", [])
    if not isinstance(requires, (list, tuple)) or not all(isinstance(n, str) and n for n in requires):
        raise ValueError("'requires' is a list of type names")
    form["requires"] = tuple(sorted(set(requires)))
    return form


def declares(spec) -> bool:
    """Whether ``spec`` declares a form (a dict with ``fields``); ``{}`` and None only name a type."""
    return isinstance(spec, dict) and "fields" in spec


def same(a: dict, b: dict) -> bool:
    """Whether two normalized forms are the same (the order of the fields is not compared)."""
    if any(a[k] != b[k] for k in MARKS + ("requires",)) or a["fields"].keys() != b["fields"].keys():
        return False
    for name, f in a["fields"].items():
        g = b["fields"][name]
        if (f["dtype"] != g["dtype"] or f["shape"] != g["shape"] or f["names"] != g["names"]
                or not np.array_equal(f["default"], g["default"])):
            return False
    return True


def dump(world) -> dict:
    """``{name: spec}`` of the world's types, each spec as it was first given (not normalized)."""
    return {name: t.spec for name, t in world.types.items()}


def _plain(value: np.ndarray):
    """A field's value as plain data: numbers and nested lists (a complex number is ``[re, im]``). A number that is not
    finite is a word of ``WORDS`` (``"NaN"``, ``"Infinity"``, ``"-Infinity"``)."""
    if value.dtype.kind == "c":
        value = np.stack([value.real, value.imag], axis=-1)
    if value.dtype.kind == "f" and not np.isfinite(value).all():
        return _words(value.tolist())
    return value.tolist()


def _words(x):
    if isinstance(x, list):
        return [_words(v) for v in x]
    return x if math.isfinite(x) else WORDS[repr(x)]


def entity_doc(world, rows, types=None) -> dict:
    """``{id: {type: {field: value}}}`` of the entities in ``rows`` (row indices of live entities; the id is a str
    of the u32, as a JSON key is). An entity holds each type of ``types`` it has (None: every type of the world, in
    its order); a type with no field is ``{}``. Every type is read, public or not; nothing is written."""
    rows = np.asarray(rows, dtype=np.intp)
    names = list(world.types) if types is None else [n for n in types if n in world.types]
    doc = {}
    for row, entity in zip(rows.tolist(), world.ids(rows).tolist()):
        doc[str(entity)] = {
            name: {field: _plain(column[row]) for field, column in world.types[name].columns.items()}
            for name in names if world.types[name].has[row]
        }
    return doc


def named_fields(world, resources, components: dict) -> dict:
    """``components`` (``{type: {field: value}}``, plain data as ``entity_doc`` gives it) with the value of each field
    that declares ``names`` as its name in that list of ``resources`` (``ctx.resources``; None: no list); a number that
    is not in the list (or no list) stays the number. ``components`` is changed in place and returned."""
    resources = resources or {}
    for t, fields in components.items():
        form = world.types[t].form["fields"]
        for field, v in fields.items():
            key = form[field]["names"]
            if key is not None:
                fields[field] = _name_of(v, resources.get(key))
    return components


def _name_of(value, table):
    if isinstance(value, list):
        return [_name_of(v, table) for v in value]
    if isinstance(table, list) and isinstance(value, int) and 0 <= value < len(table):
        return table[value]
    return value
