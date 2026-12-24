"""The requests a World takes: one table, ``OPS``. A row is a name and three things:

- ``read``: when the request comes in; checks its form and gives the payload that waits in the queue. A row taken from
  a port (``via == "port"``) reads the port's values; a row taken from a bundle of ``edit`` (``via == "edit"``) reads
  one op of the bundle (a dict).
- ``apply(world, ctx, payload, refs)``: at the head of the next tick, in the order the requests came in. ``refs`` is
  ``{ref: ID}`` of the bundle being applied (empty for a port's request). It may return replies to send on ``edited``.

The World looks the name up and does nothing else; a name not in the table is refused and counted in
``ctx.rejected_edits``. A new request is a new row, not a new branch.

``edit`` takes a batch of strings; each is one bundle ``{"seq": …, "ops": [{"op": name, …}, …]}``. The ops are applied
one by one, in order; an op the table refuses is skipped (counted, and named in the reply) and the next one goes on.
Each bundle gets one reply on ``edited``: ``{"seq", "ok", "ids": {ref: ID}, "errors": [{"op": index, "error": text}],
"undo": n, "redo": m}`` (``undo``, ``redo``: the items of the bundle's ``by`` in ``ctx.history`` after it; the ops
``undo`` and ``redo`` add ``skipped``, the ``seq`` of the items they dropped).
A ref is a string that names, inside one bundle, the entity a ``create`` made; an ID is an integer.

A row may build the world again: it does not build it, it returns a ``Rebuild``. The bundle stops there (the ops after
it in the bundle are refused: they go in another bundle), and ``apply_all`` stops applying and hands the ``Rebuild``
and the requests left to the World, which builds the new world, spreads the doc, and queues the rest in it. The
``Rebuild`` says whether the new world runs (``ctx.running``): the op ``mode`` goes back to editing that way, with the
copy taken when the run began (``ctx.snapshot``); a ``load`` that replaces keeps the state it found.
Before an op of a bundle is applied, its row's ``undo`` reads the world as it is and gives the ops that undo it (the
values are read by ``schema.entity_doc``, the reader of a body's values); a bundle's inverse is one item of its
``by`` (a key of the bundle, a string; none: one mark all share) in ``ctx.history`` (``history.History``). The op
``undo`` applies the newest item of its ``by`` as one bundle, and its inverse goes on the redo of that ``by``; ``redo``
does it the other way. The places an inverse touches are read by the rows' ``touches`` (of the ops an inverse is made
of); an item a later bundle of another ``by`` touched is dropped on the way and named in the reply's ``skipped``. A row whose ``undo`` is ``FORGET`` empties the
history (of every ``by``); one with none is not kept (``save``, ``undo``, ``redo``).
Files are read and written in ``ctx.data_dir`` (the World writes it) through ``datafiles`` only; a doc is read by
``read_doc`` only (the resource table, a scene or a prefab to load, a prefab or a clip by name: ``NamedFiles``)."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, NamedTuple

import numpy as np

from . import anim, datafiles, scene, schema
from .ecs import World, id_index
from .history import SHARED
from .skeleton import MODEL_SUFFIXES, model_table
from .sound import sound_table
from .systems import Context

logger = logging.getLogger(__name__)

DOC_SUFFIXES = (".scene.json", ".prefab.json")  # the files load and save take
PREFAB_SUFFIXES = (".prefab.json",)  # the files a doc names as prefab
RESOURCE_SUFFIXES = (".json",)  # the file of the resource table
RESOURCES_FORMAT = 1


class Rebuild(NamedTuple):
    """What a row returns to have the World build the world again and spread ``doc`` in it (the row builds nothing).
    ``_apply_edit`` fills in the rest: the bundle's ``seq``, its ``errors`` so far (with the ops after it refused), the
    ``replies`` of the bundles before it in the same batch, and the bundles after it (``rest``)."""

    doc: dict
    running: bool  # ctx.running of the new world (a run going on keeps its ctx.snapshot; editing has none)
    ref: str | None = None  # names the doc's root in the reply (a doc with one root)
    seq: Any = None
    errors: tuple = ()
    replies: tuple = ()
    rest: tuple = ()
    origin: str | None = None  # the prefab file the doc was read from (``load`` of a .prefab.json): its root's origin


FORGET = "forget"  # the undo of a row that empties the history when it is applied


class Op(NamedTuple):
    read: Callable[[Any], Any]
    apply: Callable[[World, Context, Any, dict], Any]
    via: str = "port"  # "port": a port of the World by this name; "edit": an op inside a bundle of edit
    # undo(world, ctx, payload, refs), before apply: the ops that undo it, [(name, payload), …], or a function of what
    # apply returns that gives them; FORGET: applying it empties the history; None: it is not kept
    undo: Callable[[World, Context, Any, dict], Any] | str | None = None
    # touches(payload): the places an op of an inverse (IDs, not refs) changes, [(id, type, field), …] (history: None
    # is all); None: the row is not one an inverse is made of
    touches: Callable[[Any], list] | None = None


class Refused(ValueError):
    """An op the table refuses; its text goes in the reply. ``counter``: the field of ``ctx`` it is counted in;
    ``more``: keys of the reply it still gives (``undo``'s ``skipped``)."""

    def __init__(self, text: str, counter: str = "rejected_edits", more: dict | None = None):
        super().__init__(text)
        self.counter = counter
        self.more = more or {}  # more keys of the bundle's reply, as a row's dict gives them


# -- the rows taken from ports --

def _read_spawn(values) -> tuple:
    names, pos, params = (np.array(v) for v in values[:3])  # prefab names (str), position (f32[3]), params (f32[4])
    return np.atleast_1d(names).ravel(), pos, params


def _apply_spawn(world: World, ctx: Context, payload: tuple, refs: dict):
    """A name the prefab table does not know is counted in ``ctx.dropped_spawns`` and nothing is made for it; while
    editing (``ctx.running`` false) nothing is made and every request is counted there."""
    names, pos, params = payload
    if not ctx.running:
        ctx.dropped_spawns += len(names)
        return
    table = prefab_table(ctx)
    numbers = [table.number(str(name)) for name in names]
    known = np.array([k is not None for k in numbers], dtype=bool)
    ctx.dropped_spawns += int((~known).sum())
    prefab = np.array([k for k in numbers if k is not None], dtype=np.uint16)
    ids = world.create_many(len(prefab))
    n = len(ids)
    ctx.dropped_spawns += len(prefab) - n
    if n:
        world.add(ids, "SpawnRequest", prefab=prefab[:n], pos=pos[known][:n], params=params[known][:n])


def _read_edit(values) -> list[tuple]:
    """Each string of the batch is one bundle: ``(seq, [(name, payload or None, error or None), …], error or None)``."""
    return [_read_bundle(str(text)) for text in np.atleast_1d(values[0]).ravel()]


def _read_bundle(text: str) -> tuple:
    """``(seq, by, items, error)``; each op is read with the bundle's ``by`` in it (the ops undo and redo use it)."""
    try:
        bundle = json.loads(text)
    except ValueError as e:
        return None, SHARED, [], f"not JSON: {e}"
    seq = bundle.get("seq") if isinstance(bundle, dict) else None
    if not isinstance(bundle, dict) or not isinstance(bundle.get("ops"), list):
        return seq, SHARED, [], "a bundle is {\"seq\": …, \"ops\": [...]}"
    by = bundle.get("by", SHARED)
    if not isinstance(by, str):
        return seq, SHARED, [], "'by' of a bundle must be a string"
    items = []
    for op in bundle["ops"]:
        name = op.get("op") if isinstance(op, dict) else None
        row = OPS.get(name) if isinstance(name, str) else None
        if row is None or row.via != "edit":
            items.append((name, None, f"no op {name!r}"))
            continue
        try:
            items.append((name, row.read({**op, "by": by}), None))
        except Refused as e:
            items.append((name, None, str(e)))
    return seq, by, items, None


AFTER_REBUILD = "an op after one that builds the world again goes in another bundle"


def reply_text(seq, ids: dict, errors: list, **more) -> str:
    """One reply on ``edited``: ``{"seq", "ok", "ids", "errors"}`` (and ``more``, e.g. the new ``epoch``)."""
    reply = {"seq": seq, "ok": not errors, "ids": {r: int(e) for r, e in ids.items()}, "errors": errors, **more}
    return json.dumps(reply, ensure_ascii=False, separators=(",", ":"))


def _apply_op(world: World, ctx: Context, name: str, payload, refs: dict, inverse: list | None):
    """Apply one op; the ops that undo it (its row's ``undo``) go at the head of ``inverse``. Returns what the row
    returned and whether its ``undo`` is ``FORGET`` (it has no inverse; what to do then is the caller's)."""
    row = OPS[name]
    undo = row.undo(world, ctx, payload, refs) if callable(row.undo) else None
    out = row.apply(world, ctx, payload, refs)
    if undo is not None and inverse is not None and row.undo != FORGET:
        inverse[:0] = undo(out) if callable(undo) else undo
    return out, row.undo == FORGET


def _keys(ops: list) -> tuple:
    """The places the ops of an inverse touch (the rows' ``touches``)."""
    return tuple(tuple(k) for name, p in ops for k in OPS[name].touches(p))


def _apply_edit(world: World, ctx: Context, bundles: tuple, refs: dict) -> list[str] | Rebuild:
    """Each bundle, op by op; its inverse (the rows' ``undo``, the last op's first) goes in ``ctx.history`` as one
    item of its ``by``. A row may return a dict: more keys of the bundle's reply (``undo``: ``undone``); the counts
    of the ``by`` go in every reply."""
    replies = []
    for k, (seq, by, items, bad) in enumerate(bundles):
        refs = {}  # a ref names an entity inside its bundle only
        errors = []
        rebuild = None
        inverse: list = []  # the ops that undo this bundle, in the order they are applied
        more: dict = {}
        if bad is not None:
            errors.append({"op": None, "error": bad})
            ctx.rejected_edits += 1
        for i, (name, payload, error) in enumerate(items):
            try:
                if rebuild is not None:
                    raise Refused(AFTER_REBUILD)
                if error is not None:
                    raise Refused(error)
                out, forget = _apply_op(world, ctx, name, payload, refs, inverse)
                if isinstance(out, Rebuild):
                    rebuild = out
                elif isinstance(out, dict):
                    more.update(out)
                if forget:
                    ctx.history.clear()
                    inverse.clear()
            except Refused as e:
                errors.append({"op": i, "error": str(e)})
                setattr(ctx, e.counter, getattr(ctx, e.counter) + 1)
                more.update(e.more)
        if rebuild is not None:  # the IDs of this bundle's refs are of the world left: the reply is the World's
            return rebuild._replace(seq=seq, errors=tuple(errors), replies=tuple(replies), rest=tuple(bundles[k + 1:]))
        ctx.history.keep(by, seq, inverse, _keys(inverse))
        replies.append(reply_text(seq, refs, errors, **more, **ctx.history.counts(by)))
    return replies


# -- the rows taken from a bundle of edit: what each needs of the op (read), then what it does (apply) --

def _text(op: dict, key: str) -> str:
    if not isinstance(op.get(key), str):
        raise Refused(f"{op.get('op')}: {key!r} must be a string")
    return op[key]


def _ids(value, refs: dict) -> np.ndarray:
    """IDs and refs (one, or a list) as IDs. The one place a ref is looked up."""
    out = []
    for v in value if isinstance(value, list) else [value]:
        if isinstance(v, str):
            if v not in refs:
                raise Refused(f"no ref {v!r} in this bundle")
            out.append(refs[v])
        elif isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 0xFFFFFFFF:
            out.append(v)
        else:
            raise Refused(f"not an ID or a ref: {v!r}")
    return np.array(out, dtype=np.uint32)


def _type(world: World, name: str):
    t = world.types.get(name)
    if t is None:
        raise Refused(f"no component type {name!r}")
    return t


def _values(world: World, ctx: Context | None, type_name: str, values: dict, n: int | None = None) -> dict:
    """``{field: value}`` of one type as arrays of the field's dtype and shape (one value for every ID; with ``n``, also
    one value for each of ``n``: a first axis of ``n``). The one place values given to the world are checked
    (``create``, ``add``, ``set``, the docs of ``scene.instantiate`` and its ``root_values``).

    A field that declares ``names`` takes a name of that list of the resource table (``ctx.resources``) where it takes
    a number, and the name is read as its number here (the one place); a name not in the list is refused. A number is
    taken as before."""
    form = _type(world, type_name).form["fields"]
    out = {}
    for field, v in values.items():
        f = form.get(field)
        if f is None:
            raise Refused(f"{type_name} has no field {field!r}")
        if f["names"] is not None:
            v = _numbers(v, f["names"], ctx, f"{type_name}.{field}")
        try:
            a = np.asarray(v, dtype=f["dtype"])
        except (TypeError, ValueError) as e:
            raise Refused(f"{type_name}.{field}: {e}") from e
        if a.shape != f["shape"] and (n is None or a.shape != (n,) + f["shape"]):
            more = "" if n is None else f" (or {n} of them)"
            raise Refused(f"{type_name}.{field} has the shape {list(f['shape'])}{more}, got {list(a.shape)}")
        out[field] = a
    return out


def _numbers(value, key: str, ctx: Context | None, what: str):
    """``value`` with each name (a str, also inside lists) as its number in the list ``key`` of ``ctx.resources``."""
    if isinstance(value, list):
        return [_numbers(v, key, ctx, what) for v in value]
    if not isinstance(value, str):
        return value
    table = (ctx.resources if ctx is not None else {}).get(key)
    if not isinstance(table, list) or value not in table:
        raise Refused(f"{what}: no name {value!r} in the resource table's {key!r}")
    return table.index(value)


def _set_parent(world: World, ids: np.ndarray, parent, refs: dict):
    """Give ``ids`` the parent (an ID or a ref), or take the parent off (None). One that would be its own ancestor is
    refused: a parent that is one of ``ids``, or has one of them above it."""
    if parent is None:
        world.remove(ids, "Parent")
        return
    p = _ids(parent, refs)
    if len(p) != 1 or not world.is_alive(p)[0]:
        raise Refused(f"the parent {parent!r} is not a living entity")
    mine = set(id_index(ids[world.is_alive(ids)]).tolist())
    has, up = world.has("Parent"), world.col("Parent", "parent")
    row = int(id_index(p)[0])
    for _ in range(world.capacity + 1):
        if row in mine:
            raise Refused(f"the parent {parent!r} would make a loop")
        if not has[row]:
            break
        row = int(id_index(up[row]))
    world.add(ids, "Parent", parent=p[0])


def _read_register(op: dict) -> tuple:
    spec = op.get("spec")
    if not schema.declares(spec):
        raise Refused("register: 'spec' must declare 'fields' ({} for a type with no field)")
    return _text(op, "name"), spec


def _apply_register(world: World, ctx: Context, payload: tuple, refs: dict):
    try:
        world.register(*payload)
    except ValueError as e:  # another form under the same name, or a field that is not a number
        raise Refused(f"register: {e}") from e


def _read_create(op: dict) -> tuple:
    ref = op.get("ref")
    if ref is not None and not isinstance(ref, str):
        raise Refused("create: 'ref' must be a string")
    components = op.get("components", {})
    if not isinstance(components, dict) or not all(isinstance(v, dict) for v in components.values()):
        raise Refused("create: 'components' must be {type: {field: value}}")
    return ref, components, op.get("parent")


def _apply_create(world: World, ctx: Context, payload: tuple, refs: dict):
    ref, components, parent = payload
    if ref in refs:
        raise Refused(f"create: the ref {ref!r} is used already in this bundle")
    values = {name: _values(world, ctx, name, v) for name, v in components.items()}  # all checked before one is made
    ids = world.create_many(1)
    if len(ids) == 0:
        raise Refused("create: the world is full", counter="dropped_spawns")
    for name, v in values.items():
        world.add(ids, name, **v)
    if parent is not None:
        try:
            _set_parent(world, ids, parent, refs)
        except Refused:
            world.destroy(ids)
            raise
    if ref is not None:
        refs[ref] = ids[0]
    return ids


def _read_ids(op: dict) -> list:
    if "ids" not in op:
        raise Refused(f"{op.get('op')}: 'ids' is needed")
    return op["ids"]


def _read_destroy(op: dict):
    return _read_ids(op)


def _apply_destroy(world: World, ctx: Context, payload, refs: dict):
    world.destroy(_ids(payload, refs))  # dead and stale IDs are passed over


def _read_typed(op: dict) -> tuple:
    values = op.get("values", {})
    if not isinstance(values, dict):
        raise Refused(f"{op.get('op')}: 'values' must be {{field: value}}")
    return _read_ids(op), _text(op, "type"), values


def _apply_add(world: World, ctx: Context, payload: tuple, refs: dict):
    ids, name, values = payload
    world.add(_ids(ids, refs), name, **_values(world, ctx, name, values))  # fields not named get their default


def _apply_set(world: World, ctx: Context, payload: tuple, refs: dict):
    ids, name, values = payload
    values = _values(world, ctx, name, values)
    ids = _ids(ids, refs)
    rows = world.indices(ids)
    rows = rows[world.has(name)[rows]]  # only the living entities that have the type are written
    for field, v in values.items():
        world.col(name, field)[rows] = v


def _apply_remove(world: World, ctx: Context, payload: tuple, refs: dict):
    ids, name, _ = payload
    _type(world, name)
    world.remove(_ids(ids, refs), name)


def _read_parent(op: dict) -> tuple:
    if "parent" not in op:
        raise Refused("parent: 'parent' is needed (an ID, a ref, or null)")
    return _read_ids(op), op["parent"]


def _apply_parent(world: World, ctx: Context, payload: tuple, refs: dict):
    ids, parent = payload
    _set_parent(world, _ids(ids, refs), parent, refs)


def _read_name(op: dict) -> tuple:
    """A name is a string that is not empty; null takes the name off."""
    if "name" not in op:
        raise Refused("name: 'name' is needed (a string, or null)")
    name = op["name"]
    if name is not None and (not isinstance(name, str) or not name):
        raise Refused("name: 'name' must be a string that is not empty, or null")
    return _read_ids(op), name


def _apply_name(world: World, ctx: Context, payload: tuple, refs: dict):
    ids, name = payload
    world.set_name(_ids(ids, refs), name)  # dead and stale IDs are passed over


# -- the inverse of an op (a row's undo), read before it is applied; the op undo --

def _held(world: World, ids, refs: dict, type_name: str) -> dict:
    """``{id: {field: value}}`` of the living ``ids`` that hold the type, as ``schema.entity_doc`` reads them."""
    rows = np.unique(world.indices(_ids(ids, refs)))
    doc = schema.entity_doc(world, rows[world.has(type_name)[rows]], [type_name])
    return {int(e): types[type_name] for e, types in doc.items()}


def _undo_set(world: World, ctx: Context, payload: tuple, refs: dict) -> list:
    ids, name, values = payload
    _type(world, name)
    return [("set", ([e], name, {f: v for f, v in old.items() if f in values}))
            for e, old in _held(world, ids, refs, name).items()]


def _undo_add(world: World, ctx: Context, payload: tuple, refs: dict) -> list:
    """An entity that held the type gets its values back; one that did not loses it (the types ``requires`` gave
    it stay)."""
    ids, name, _ = payload
    _type(world, name)
    held = _held(world, ids, refs, name)
    fresh = [int(e) for e in world.ids(np.unique(world.indices(_ids(ids, refs)))).tolist() if int(e) not in held]
    out = [("set", ([e], name, old)) for e, old in held.items()]
    return out + ([("remove", (fresh, name, {}))] if fresh else [])


def _undo_remove(world: World, ctx: Context, payload: tuple, refs: dict) -> list:
    ids, name, _ = payload
    _type(world, name)
    return [("add", ([e], name, old)) for e, old in _held(world, ids, refs, name).items()]


def _undo_create(world: World, ctx: Context, payload: tuple, refs: dict):
    return lambda ids: [("destroy", [int(e) for e in ids])]  # the ID is known once made (_apply_create returns it)


def _undo_parent(world: World, ctx: Context, payload: tuple, refs: dict) -> list:
    ids, _ = payload
    held = _held(world, ids, refs, "Parent")
    living = world.ids(np.unique(world.indices(_ids(ids, refs)))).tolist()
    return [("parent", ([int(e)], held[int(e)]["parent"] if int(e) in held else None)) for e in living]


def _undo_name(world: World, ctx: Context, payload: tuple, refs: dict) -> list:
    ids, _ = payload
    rows = np.unique(world.indices(_ids(ids, refs)))
    return [("name", ([int(e)], world.names.get(r))) for r, e in zip(rows.tolist(), world.ids(rows).tolist())]


def _read_by(op: dict) -> str:
    return op["by"]  # the bundle's (_read_bundle)


def _step(world: World, ctx: Context, by: str, word: str) -> dict:
    """``undo`` (or ``redo``): apply the newest item of the stack ``word`` of ``by`` that no later bundle of another
    ``by`` touched, as one bundle, and put its inverse on the other stack (it is not a new bundle: the redo stays).
    The items above it that such a bundle touched are dropped (not put on the other stack); the reply names their
    ``seq`` as ``skipped`` (newest first; ``[]`` when none). An op of the item that is refused now (e.g. its entity
    is gone) is named in the error, the rest are applied; an op with no inverse (``destroy``, the undo of a
    ``create``) empties the other stack."""
    other = "redo" if word == "undo" else "undo"
    item, skipped = ctx.history.pop(by, word)
    more = {"skipped": skipped}
    if item is None:
        raise Refused(f"{word}: there is nothing to {word}", more=more)
    inverse: list | None = []
    failed = []
    for name, p in item.ops:
        try:
            _, forget = _apply_op(world, ctx, name, p, {}, inverse)
            if forget:
                inverse = None
        except Refused as e:
            failed.append(str(e))
    ctx.history.keep(by, item.seq, inverse, _keys(inverse or []), stack=other, fresh=False)
    if failed:
        raise Refused(f"{word} of seq {item.seq!r}: " + "; ".join(failed), more=more)
    return {word + "ne": item.seq, **more}


def _apply_undo(world: World, ctx: Context, by: str, refs: dict) -> dict:
    """The reply says the ``seq`` undone as ``undone``."""
    return _step(world, ctx, by, "undo")


def _apply_redo(world: World, ctx: Context, by: str, refs: dict) -> dict:
    """The reply says the ``seq`` applied again as ``redone``."""
    return _step(world, ctx, by, "redo")


# -- the places an op of an inverse touches (a row's touches): what a later bundle of another by is checked against --

def _touch_fields(payload: tuple) -> list:
    ids, name, values = payload
    return [(int(e), name, f) for e in ids for f in values]


def _touch_type(payload: tuple) -> list:
    ids, name, _ = payload
    return [(int(e), name, None) for e in ids]


def _touch_entity(ids) -> list:
    return [(int(e), None, None) for e in ids]


def _touch_parent(payload: tuple) -> list:
    return [(int(e), "Parent", "parent") for e in payload[0]]


def _touch_name(payload: tuple) -> list:
    return [(int(e), NAME, None) for e in payload[0]]


NAME = "@name"  # the "type" of an entity's name in a key (World.names; no type is named so)




# -- files in the data folder (ctx.data_dir) --

def _file(ctx: Context, what: str, path: str, suffixes):
    if ctx.data_dir is None:
        raise Refused(f"{what}: the graph has no data folder")
    try:
        return datafiles.resolve(ctx.data_dir, path, suffixes)
    except ValueError as e:
        raise Refused(f"{what}: {e}") from e


def _reason(e: Exception) -> str:
    """What went wrong in ``e``, without a path of the machine (an OSError names the file it was given)."""
    if isinstance(e, OSError):
        return e.strerror or type(e).__name__
    return str(e)


def read_doc(ctx: Context, what: str, path: str, suffixes=DOC_SUFFIXES) -> dict:
    """The doc in the file ``path`` of the data folder; ``Refused`` when there is no folder, the path is not taken, there
    is no such file (``"<what>: no file '<path>'"``), or the file cannot be read as strict JSON
    (``"<what>: cannot read '<path>': <reason>"``). Every text names the path of the data folder only (not the machine's)."""
    target = _file(ctx, what, path, suffixes)
    try:
        doc = datafiles.read_json(target)
    except FileNotFoundError as e:
        raise Refused(f"{what}: no file {path!r}") from e
    except (OSError, ValueError) as e:
        raise Refused(f"{what}: cannot read {path!r}: {_reason(e)}") from e
    if not isinstance(doc, dict):
        raise Refused(f"{what}: {path!r} is not a doc (a JSON object)")
    return doc


def file_reader(ctx: Context, what: str, suffixes) -> Callable[[str], dict]:
    """A doc of the data folder by its path (``read_doc``), read once per path; ``scene.SceneError`` when it cannot be."""
    read: dict[str, dict] = {}

    def look(path: str) -> dict:
        if path not in read:
            try:
                read[path] = read_doc(ctx, what, path, suffixes)
            except Refused as e:
                raise scene.SceneError(str(e)) from e
        return read[path]
    return look


def prefab_reader(ctx: Context) -> Callable[[str], dict]:
    """The ``prefabs`` of ``scene.instantiate``: a prefab named by a doc is read from the data folder, once per path."""
    return file_reader(ctx, "prefab", PREFAB_SUFFIXES)


PREFAB_FOLDER = "prefabs"  # a prefab named N is the file prefabs/N.prefab.json of the data folder
ANIM_FOLDER = "anims"  # a clip named N is the file anims/N.anim.json of the data folder
ANIM_SUFFIXES = (".anim.json",)


class NamedFiles:
    """A table of named files of one world: a name -> its number in the world -> what was made of its doc. The prefabs
    (``ctx.prefabs``: the doc itself, with one root; the number is ``SpawnRequest.prefab``) and the clips (``ctx.anims``:
    an ``anim.Clip``) are two of these. A name not in the table is read from the data folder once
    (``<folder>/<name><suffix>``, by ``read``) and made by ``make(name, doc)``; a name that cannot be read or made
    (``scene.SceneError``, ``anim.ClipError``: a ValueError) is kept as missing, with the text of why (``problem``), and is
    not read again in this world (until ``forget``). ``names``: the files of the folder when the resources were read
    (the catalog lists the prefabs'); ``rev`` +1 each time they change (part of the catalog's key, ``Publisher.publish``).
    ``read`` is also what ``scene.instantiate`` is given for the prefabs a prefab names, and what ``scene.to_doc`` reads
    a prefab by; ``path``: the path a number's name is read from (that read gives the same doc)."""

    def __init__(self, ctx: Context, what: str, folder: str, suffix: str, make: Callable[[str, dict], Any]):
        self.what, self.folder, self.suffix, self.make = what, folder, suffix, make
        self.docs: list = []
        self.paths: list[str] = []
        self.names: list[str] = []
        self.rev = 0
        self.forget(ctx)
        self.list_files(ctx)

    def list_files(self, ctx: Context):
        """``names``: the files of the folder in the data folder now; ``rev`` +1 when they changed."""
        names = [] if ctx.data_dir is None else datafiles.listed(ctx.data_dir / self.folder, self.suffix)
        if names != self.names:
            self.names = names
            self.rev += 1

    def forget(self, ctx: Context):
        """Forget the names read (each is read again from its file when asked for: the op ``reload``). The numbers
        given stay valid in this world (a spawn queued before still finds its doc)."""
        self.read = file_reader(ctx, self.what, (self.suffix,))
        self._numbers: dict[str, int | None] = {}
        self._problems: dict[str, str] = {}

    def file(self, name: str) -> str:
        return f"{self.folder}/{name}{self.suffix}"

    def put(self, name: str, doc: dict) -> int:
        """Put what ``make`` makes of ``doc`` in the table as ``name`` (its error otherwise); gives its number."""
        made = self.make(name, doc)
        if len(self.docs) > np.iinfo(np.uint16).max:
            raise scene.SceneError(f"the {self.what} {name!r}: the table is full")
        self.docs.append(made)
        self.paths.append(self.file(name))
        self._numbers[name] = len(self.docs) - 1
        return self._numbers[name]

    def number(self, name: str) -> int | None:
        if name not in self._numbers:
            try:
                self.put(name, self.read(self.file(name)))  # the path put writes
            except ValueError as e:  # scene.SceneError (a file not read, a prefab's roots), anim.ClipError
                self._numbers[name] = None
                text = str(e)
                self._problems[name] = text if text.startswith(f"{self.what}:") else f"{self.what}: {self.file(name)!r}: {text}"
        return self._numbers[name]

    def get(self, name: str):
        """What was made of the file ``name`` (read now when it was not), or None (``problem`` says why)."""
        k = self.number(name)
        return None if k is None else self.docs[k]

    def problem(self, name: str) -> str | None:
        """Why ``name`` is missing (``"<what>: no file '<path>'"`` and the other texts of ``read_doc``), or None."""
        return self._problems.get(name)

    def doc(self, number: int):
        return self.docs[number] if 0 <= number < len(self.docs) else None

    def path(self, number: int) -> str:
        return self.paths[number]


def _make_prefab(name: str, doc: dict) -> dict:
    scene._one_root(doc, f"the prefab {name!r}")
    return doc


def _clip_maker(ctx: Context) -> Callable[[str, dict], Any]:
    """What ``ctx.anims`` makes of a clip doc: its tracks, or the clip of the motion file it names (``motion_files``)."""
    def make(name: str, doc: dict):
        if isinstance(doc, dict) and "motion" in doc:
            # here: motion_files -> articulation, read only when a clip names a motion file
            from . import motion_files
            if doc.get("format") != anim.FORMAT or not set(doc) <= {"format", "motion", "tracks"}:
                raise anim.ClipError(
                    f"a clip of a motion file is {{'format': {anim.FORMAT}, 'motion': ..., 'tracks': ...}} only")
            return motion_files.motion_clip(ctx.data_dir, doc["motion"], doc.get("tracks"))
        return anim.read_clip(doc)
    return make


def prefab_table(ctx: Context) -> NamedFiles:
    """``ctx.prefabs``, made (empty) the first time it is asked for in a world."""
    if ctx.prefabs is None:
        ctx.prefabs = NamedFiles(ctx, "prefab", PREFAB_FOLDER, PREFAB_SUFFIXES[0], _make_prefab)
    return ctx.prefabs


def anim_table(ctx: Context) -> NamedFiles:
    """``ctx.anims``, made (empty) the first time it is asked for in a world."""
    if ctx.anims is None:
        ctx.anims = NamedFiles(ctx, "anim", ANIM_FOLDER, ANIM_SUFFIXES[0], _clip_maker(ctx))
    return ctx.anims


def _forget_files(ctx: Context):
    """The op ``reload``: the prefabs and the clips are read again from their files when named."""
    prefab_table(ctx).forget(ctx)
    anim_table(ctx).forget(ctx)


def _present(ctx: Context, path: str) -> bool:
    """Whether ``path`` is a model file in the data folder (a path that is not one is not present)."""
    if ctx.data_dir is None:
        return False
    try:
        return datafiles.resolve(ctx.data_dir, path, MODEL_SUFFIXES).is_file()
    except ValueError:
        return False


def load_resources(ctx: Context) -> str | None:
    """Read the resource table ``ctx.resources_path`` of the data folder into ``ctx.resources`` (+1 to
    ``ctx.resources_rev``) and list the prefab and clip files again (``NamedFiles.list_files``). The table is ``{"format": 1, "kinds": [...], ...}``; its keys are
    passed on to the catalog as they are, but ``sounds`` (a name or ``{"name", "hz" or "file"}`` per clip) goes out as the
    names and, beside them, ``sound_defs`` (``sound.sound_table``), and ``models`` (``{"name", "file", ...}`` per model)
    as the names and ``model_defs`` (``skeleton.model_table``). Without a data folder the table is the empty one, quietly; a file that is
    missing or not a table gives the empty one too, and the text of what is wrong is returned (None when it was read)."""
    problem = None
    table = {"kinds": ["none"]}
    if ctx.data_dir is not None:
        try:
            doc = read_doc(ctx, "resources", ctx.resources_path, RESOURCE_SUFFIXES)
            if doc.get("format", RESOURCES_FORMAT) != RESOURCES_FORMAT:
                raise Refused(f"resources: {ctx.resources_path!r} is not format {RESOURCES_FORMAT}")
            kinds = doc.get("kinds", ["none"])
            if not (isinstance(kinds, list) and kinds and all(isinstance(k, str) for k in kinds)):
                raise Refused(f"resources: 'kinds' of {ctx.resources_path!r} must be a list of names")
            read = {k: v for k, v in doc.items() if k != "format"}
            read["kinds"] = kinds
            if "sounds" in doc:  # names by clip number, and what each sounds like (one place: sound.sound_table)
                try:
                    read["sounds"], read["sound_defs"] = sound_table(doc["sounds"])
                except ValueError as e:
                    raise Refused(f"resources: {e} ({ctx.resources_path!r})") from None
            if "models" in doc:  # names by model number, and each model's file and values (skeleton.model_table)
                try:
                    read["models"], read["model_defs"] = model_table(doc["models"], lambda path: _present(ctx, path))
                except ValueError as e:
                    raise Refused(f"resources: {e} ({ctx.resources_path!r})") from None
            table = read
        except Refused as e:
            problem = f"{e}; the empty table is used"
    ctx.resources = table
    ctx.resources_rev += 1
    prefab_table(ctx).list_files(ctx)
    anim_table(ctx).list_files(ctx)
    return problem


def spread(world: World, ctx: Context, doc: dict, ref: str | None, refs: dict, parent=None,
           origin: str | None = None) -> None:
    """Spread ``doc`` into ``world`` (``scene.instantiate``, prefabs from the data folder) and name what was made in
    ``refs``: ``ref`` for the root, ``"@<id>"`` for each id of the doc. ``origin``: the prefab file ``doc`` was read
    from (its roots are made as that prefab, so ``save`` writes them as ``prefab``). ``Refused`` when the doc cannot be
    spread."""
    try:
        if ref is not None:
            scene._one_root(doc, "load: a doc with 'ref'")
        made = scene.instantiate(world, ctx, doc, parent=parent, prefabs=prefab_reader(ctx), origin=origin)
    except scene.SceneError as e:
        raise Refused(f"load: {e}") from e
    for i, ids in made.ids.items():
        if len(ids):
            refs[f"@{i}"] = ids[0]
    if ref is not None and len(made.roots):
        refs[ref] = made.roots[0]


def _read_load(op: dict) -> tuple:
    ref = op.get("ref")
    if ref is not None and not isinstance(ref, str):
        raise Refused("load: 'ref' must be a string")
    replace = op.get("replace", False)
    if not isinstance(replace, bool):
        raise Refused("load: 'replace' must be true or false")
    if replace and op.get("parent") is not None:
        raise Refused("load: a doc that replaces the world has no parent")
    return _text(op, "path"), replace, op.get("parent"), ref


def _apply_load(world: World, ctx: Context, payload: tuple, refs: dict):
    path, replace, parent, ref = payload
    doc = read_doc(ctx, "load", path)
    origin = path if path.endswith(PREFAB_SUFFIXES) else None  # a prefab placed by load is linked to its file
    if replace:
        return Rebuild(doc, ctx.running, ref, origin=origin)  # the World builds the world again and spreads the doc there
    if ref is not None and ref in refs:
        raise Refused(f"load: the ref {ref!r} is used already in this bundle")
    if parent is not None:
        p = _ids(parent, refs)
        if len(p) != 1 or not world.is_alive(p)[0]:
            raise Refused(f"load: the parent {parent!r} is not a living entity")
        parent = int(p[0])
    spread(world, ctx, doc, ref, refs, parent, origin)


def _read_reload(op: dict) -> None:
    return None


def _apply_reload(world: World, ctx: Context, payload, refs: dict):
    problem = load_resources(ctx)  # the catalog goes out again (resources_rev)
    _forget_files(ctx)  # the prefabs and the clips are read again from their files
    if problem:
        logger.warning("reload: %s", problem)


MODES = ("edit", "run")  # the op mode and the World's property mode


def _read_mode(op: dict) -> str:
    mode = op.get("mode")
    if mode not in MODES:
        raise Refused(f"mode: 'mode' is one of {list(MODES)}, got {mode!r}")
    return mode


def _apply_mode(world: World, ctx: Context, mode: str, refs: dict):
    """``run``: the world as it is now is copied (``scene.to_doc`` spread out, ``linked=False``: no ``prefab``, so a prefab
    file taken away meanwhile does not keep it from going back; the entities come back with no origin) and the update chain
    runs from this tick. ``edit``: the copy is spread in a new world (a ``Rebuild``); with no copy (a world that began
    running) it stops where it is. The state it is in already: nothing."""
    if (mode == "run") == ctx.running:
        return None
    if mode == "run":
        ctx.snapshot = scene.to_doc(world, ctx, linked=False)  # spread out: going back needs no prefab file
        ctx.running = True
        return None
    if ctx.snapshot is None:
        ctx.running = False
        return None
    return Rebuild(ctx.snapshot, False)  # the new world has none; a doc that cannot be spread leaves this one running


def _read_save(op: dict) -> tuple:
    """``path``; ``root`` (an ID or a ref, optional): only the tree under it is written (a prefab of it)."""
    root = op.get("root")
    if isinstance(root, list):
        raise Refused("save: 'root' is one ID or ref")
    return _text(op, "path"), root


def _apply_save(world: World, ctx: Context, payload: tuple, refs: dict):
    path, root = payload
    if root is not None:
        root = _ids(root, refs)
        if not world.is_alive(root)[0]:
            raise Refused(f"save: the root {payload[1]!r} is not a living entity")
    target = _file(ctx, "save", path, DOC_SUFFIXES)
    try:
        datafiles.write_json(target, scene.to_doc(world, ctx, root=root))
    except (OSError, ValueError) as e:
        raise Refused(f"save: cannot write {path!r}: {_reason(e)}") from e
    if path.endswith(PREFAB_SUFFIXES):  # a prefab file written: the catalog lists it, and it is read again when named
        table = prefab_table(ctx)
        table.list_files(ctx)
        table.forget(ctx)


OPS: dict[str, Op] = {
    "spawn": Op(_read_spawn, _apply_spawn),
    "edit": Op(_read_edit, _apply_edit),
    "register": Op(_read_register, _apply_register, "edit", FORGET),
    "create": Op(_read_create, _apply_create, "edit", _undo_create),
    "destroy": Op(_read_destroy, _apply_destroy, "edit", FORGET, _touch_entity),
    "add": Op(_read_typed, _apply_add, "edit", _undo_add, _touch_type),
    "set": Op(_read_typed, _apply_set, "edit", _undo_set, _touch_fields),
    "remove": Op(_read_typed, _apply_remove, "edit", _undo_remove, _touch_type),
    "parent": Op(_read_parent, _apply_parent, "edit", _undo_parent, _touch_parent),
    "name": Op(_read_name, _apply_name, "edit", _undo_name, _touch_name),
    "load": Op(_read_load, _apply_load, "edit", FORGET),
    "save": Op(_read_save, _apply_save, "edit"),
    "reload": Op(_read_reload, _apply_reload, "edit", FORGET),
    "mode": Op(_read_mode, _apply_mode, "edit", FORGET),
    "undo": Op(_read_by, _apply_undo, "edit"),
    "redo": Op(_read_by, _apply_redo, "edit"),
}


def apply_all(world: World, ctx: Context) -> tuple[list[str], Rebuild | None, list[tuple[str, tuple]]]:
    """Apply the queued requests in the order they came in; refuse and count those the table does not name (or names
    as an op of ``edit`` only). Returns ``(replies, rebuild, rest)``: the replies to send on ``edited``; the
    ``Rebuild`` a request returned (None if none did), where applying stopped; and the requests left after it (the
    bundles after it in its batch first, as one ``edit``), for the World to queue in the new world."""
    replies = []
    queued = world.drain_requests()
    for k, (name, payload) in enumerate(queued):
        op = OPS.get(name)
        if op is None or op.via != "port":
            ctx.rejected_edits += 1
            continue
        out = op.apply(world, ctx, payload, {})
        if isinstance(out, Rebuild):
            replies.extend(out.replies)
            rest = ([(name, out.rest)] if out.rest else []) + list(queued[k + 1:])
            return replies, out, rest
        replies.extend(out or ())
    return replies, None, []


def edited_values(replies: list[str]) -> list[np.ndarray]:
    """The value of the output ``edited``: the replies of this tick, one string each."""
    return [np.array(replies, dtype=np.dtypes.StringDType())]
