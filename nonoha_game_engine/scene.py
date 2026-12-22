"""Scenes and prefabs as data (format 1), and spreading such a doc into a world. The one place both are done.

A doc (a scene, or a prefab: the same form)::

    {"format": 1,
     "components": {type: spec, …},             # declarations (World.register); only specs that declare fields
     "entities": [{"id": 1, "name": "root", "components": {type: {field: value}}},
                  {"id": 2, "parent": 1, "prefab": "prefabs/x.prefab.json", "components": {…},
                   "overrides": {"arm/hand": {type: {field: value}}}}]}

- ``id`` and ``parent`` are numbers inside the doc only. A parent comes before its children in ``entities``.
- ``prefab``: the entity is the root of that prefab; its ``components`` are written over the prefab root's (field by
  field). A prefab has exactly one root (an entity without ``parent``); it may hold prefabs too, down to
  ``ecs.MAX_DEPTH``, never itself (a ring is refused).
- ``overrides`` (on an entity with ``prefab``): ``{path: {type: {field: value}}}``, written over the values of the
  prefab's entity at ``path`` (field by field, as ``components`` over the root). A path is the names from the prefab's
  root down, joined by ``/``; it goes into the prefabs the prefab holds (a child of a prefab entity is a child of that
  prefab's root). A path that leads to no entity, or passes two siblings of the same name, makes the doc a
  ``SceneError``: names are one per siblings here only (the World does not ask it).

- ``to_doc(world, ctx, root=None)``: the doc of a world (or of the tree under ``root``, an ID): the types marked ``persist`` only (``Parent`` as the key ``parent``), the
  names from ``World.names``, the values from ``schema.entity_doc`` (a number that is not finite is a word). A field
  that declares ``names`` is written as the name of its number in that list of ``ctx.resources``
  (``schema.named_fields``, the one place a number becomes a name); a number outside the list stays a number. An
  entity with an origin (``World.origins``) is written as ``prefab`` with only what differs from the prefab (read by ``ctx.prefabs``, spread as ``_plan`` spreads
  it): the root's fields in ``components``, the others' in ``overrides``; the entities under it are not written. When
  that cannot be written (a difference at an entity no path leads to: no name, or a name two siblings have; a child
  more, less or named otherwise; a persist type taken off; the prefab not read), the entity is written spread out as
  any other (its values are kept, the link is not).
- ``instantiate(world, ctx, doc, n=1, parent=None, roots=None, root_values=None, prefabs=None, origin=None)``: ``n``
  copies of the doc. Every entity of the doc is made with one ``create_many`` for all copies, in the doc's order (when the world is
  full, the copies that could not be made are counted in ``ctx.dropped_spawns``). ``roots`` (living IDs) are used as the
  roots and none is made for them. Names are given by ``World.set_name``. The doc is checked whole before an entity is
  made; a bad doc is a ``SceneError``. Each entity made the root of a prefab gets that prefab's path in
  ``World.origins`` (the outermost one: ``origin``, the path ``doc`` was read from, for the roots).
- ``root_value(doc, type, field)``: the value the doc gives its root.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, NamedTuple

import numpy as np

from . import requests as _requests
from . import schema as _schema
from .ecs import MAX_DEPTH, World, id_index

FORMAT = 1


class SceneError(ValueError):
    """A doc that cannot be spread: its form, a ring of prefabs, a prefab with no root or two, a value."""


class Made(NamedTuple):
    roots: np.ndarray  # the IDs of the doc's roots, copy after copy (for each root of the doc, in its order)
    ids: dict  # {the doc's id: the IDs made for it (one per copy made)}


class _Entity(NamedTuple):
    id: Any
    parent: Any
    name: str | None
    values: dict  # {type: {field: ndarray}} (checked)
    prefab: "_Plan | None"


class _Plan(NamedTuple):
    entities: list  # of _Entity, parents first
    roots: list  # the ids of the entities without parent
    origin: str | None = None  # the path the doc was read from (a prefab's)


# -- the doc of a world --

def to_doc(world: World, ctx=None, root=None, linked: bool = True) -> dict:
    """The scene doc (format 1) of the world's living entities that hold a ``persist`` type or a name.

    Parents come before their children (each tree in the order of its root's row). The ids of the doc are 1, 2, … in
    that order. A parent that is not written (it holds nothing to write) is left out; the child is then a root.
    ``root`` (a living ID): only that entity and the ones under it; the root is written (with no parent) even if it
    holds nothing, so the doc of a tree whose entities all hold something has one root (a prefab).
    ``linked=False``: every entity is written spread out (no ``prefab``, no ``overrides``; the copy a run goes back to)."""
    persist = [name for name, t in world.types.items() if t.persist]
    values = [name for name in persist if name != "Parent"]
    alive = np.nonzero(world.alive)[0]
    has = np.zeros(world.capacity, dtype=bool)
    for name in persist:
        has |= world.types[name].has
    if root is not None:
        tree = _tree(world, root)
        under = set(tree)
        alive = [r for r in alive if int(r) in under]
        has[tree[0]] = True  # the root is written
    rows = [int(r) for r in alive if has[r] or int(r) in world.names]
    written = set(rows)
    parent_row = {}
    if "Parent" in world.types:
        p_has, p_col = world.has("Parent"), world.col("Parent", "parent")
        for r in rows:
            if p_has[r] and world.is_alive(p_col[r])[0] and int(id_index(p_col[r])) in written:
                parent_row[r] = int(id_index(p_col[r]))
    if root is not None:
        parent_row.pop(tree[0], None)  # the root has no parent in the doc (even in a ring)
    children: dict[int, list[int]] = {}
    for r in rows:
        if r in parent_row:
            children.setdefault(parent_row[r], []).append(r)
    order: list[int] = []
    stack = [r for r in reversed(rows) if r not in parent_row]
    while stack:
        r = stack.pop()
        order.append(r)
        stack.extend(reversed(children.get(r, [])))
    seen = set(order)
    order += [r for r in rows if r not in seen]  # a ring of parents (not made by the table of requests): no parent
    docs = _schema.entity_doc(world, order, values)
    resources = ctx.resources if ctx is not None else None
    docs = {r: _schema.named_fields(world, resources, docs[str(entity)])
            for r, entity in zip(order, world.ids(np.array(order, dtype=np.intp)).tolist())}
    links, inside = _links(world, ctx, [r for r in order if r in seen], children, docs) if linked else ({}, set())
    order = [r for r in order if r not in inside]
    number = {r: i + 1 for i, r in enumerate(order)}
    entities = []
    for r in order:
        e: dict = {"id": number[r]}
        if r in world.names:
            e["name"] = world.names[r]
        if r in parent_row and parent_row[r] in number and r in seen:
            e["parent"] = number[parent_row[r]]
        if r in links:
            e["prefab"], e["components"], over = links[r]
            if over:
                e["overrides"] = over
        else:
            e["components"] = docs[r]
        entities.append(e)
    core = _schema.SCHEMA["components"]
    declared = {name: world.types[name].spec for name in persist if name not in core}
    return {"format": FORMAT, "components": declared, "entities": entities}


def _tree(world: World, root) -> list:
    """The rows of ``root`` (a living ID; the first) and of the living entities under it (a ring is passed once)."""
    root = np.atleast_1d(np.asarray(root, dtype=np.uint32))
    if len(root) != 1 or not world.is_alive(root)[0]:
        raise SceneError(f"root: {root.tolist()} is not one living entity")
    tree = [int(id_index(root)[0])]
    under = children_of(world)
    seen, k = set(tree), 0
    while k < len(tree):
        for c in under.get(tree[k], []):
            if c not in seen:
                seen.add(c)
                tree.append(c)
        k += 1
    return tree


def children_of(world: World) -> dict[int, list[int]]:
    """``{row: [rows of its living children]}`` of the living world, in the order of the rows (``_tree``, ``at_row``)."""
    under: dict[int, list[int]] = {}
    if "Parent" in world.types:
        rows = world.view("Parent")
        up = id_index(world.col("Parent", "parent")[rows])
        alive_up = world.is_alive(world.col("Parent", "parent")[rows])
        for r, u, a in zip(rows.tolist(), up.tolist(), alive_up.tolist()):
            if a:
                under.setdefault(u, []).append(r)
    return under


def _links(world: World, ctx, order: list, children: dict, docs: dict) -> tuple:
    """``({row: (path, components, overrides)}, rows under them)``: the entities of ``order`` (parents first) with an
    origin that can be written as their prefab and what differs (``_link``); the first one down a tree wins."""
    links, inside = {}, set()
    for r in order:
        if r in inside or r not in world.origins or ctx is None:
            continue
        link = _link(world, ctx, r, world.origins[r], children, docs)
        if link is None:
            continue
        links[r] = link
        stack = list(children.get(r, []))
        while stack:
            c = stack.pop()
            if c not in inside:
                inside.add(c)
                stack.extend(children.get(c, []))
    return links, inside


def _link(world: World, ctx, row: int, path: str, children: dict, docs: dict):
    """``(path, components, overrides)`` that give the tree of ``row`` again from the prefab ``path``, or None when
    that cannot be written. The prefab is spread as a doc that names it is (``_plan``: its prefabs and their overrides);
    each entity of the tree is put beside the prefab's entity by the names (``_children``: the paths ``_at`` follows)."""
    try:
        table = _requests.prefab_table(ctx)
        plan = _plan(world, ctx, table.read(path), table.read, (path,), one_root=True)
    except SceneError:
        return None
    top = _root(plan)
    if world.names.get(row) is None and _name(top) is not None:
        return None  # read again, the root would get the prefab root's name
    components = _differ(world, row, _effective(top), docs[row])
    overrides: dict = {}

    def walk(plan: _Plan, entity: _Entity, row: int, at: str | None) -> bool:
        want: dict = {}
        for p, c in _children(plan, entity):
            want.setdefault(_name(c), []).append((p, c))
        have: dict = {}
        for r in children.get(row, []):
            have.setdefault(world.names.get(r), []).append(r)
        if {k: len(v) for k, v in want.items()} != {k: len(v) for k, v in have.items()}:
            return False  # a child more, less, or named otherwise
        for name, pairs in want.items():
            alone = name is not None and len(pairs) == 1 and at is not None
            here = (name if at == "" else f"{at}/{name}") if alone else None
            for (p, c), r in zip(pairs, have[name]):
                diff = _differ(world, r, _effective(c), docs[r])
                if diff is None or (diff and here is None):
                    return False  # a type taken off, or a difference no path leads to
                if diff:
                    overrides[here] = diff
                if not walk(p, c, r, here):
                    return False
        return True

    if components is None or not walk(plan, top, row, ""):
        return None
    return path, components, overrides


def _differ(world: World, row: int, want: dict, doc: dict) -> dict | None:
    """The fields of ``doc`` (the row's persist values, ``schema.entity_doc`` written by name as ``to_doc`` gives them)
    that ``want`` (``{type: {field: ndarray}}``, a field not named: its default) does not give; a type ``want`` lacks is
    written whole. None when ``want`` gives a persist type the row does not have (taking a type off is not written)."""
    if any(t not in doc and world.types[t].persist and t != "Parent" for t in want):
        return None
    out = {}
    for t, fields in doc.items():
        if t not in want:
            out[t] = dict(fields)
            continue
        kind = world.types[t]
        diff = {f: v for f, v in fields.items() if not _same(kind.columns[f][row], want[t].get(f, kind.defaults[f]))}
        if diff:
            out[t] = diff
    return out


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" and b.dtype.kind == "f":
        return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    return bool(np.all(a == b))


def root_value(doc: dict, type_name: str, field: str, default=None):
    """The value ``doc`` writes for the root's ``type_name.field`` (``default`` when it writes none). A doc with no root
    or two is a ``SceneError``."""
    root = _one_root(doc, "the doc")
    return root.get("components", {}).get(type_name, {}).get(field, default)


# -- spreading a doc --

def instantiate(world: World, ctx, doc: dict, n: int = 1, parent=None, roots=None, root_values=None,
                prefabs: Mapping[str, dict] | Callable[[str], dict] | None = None, origin: str | None = None) -> Made:
    """Make ``n`` copies of ``doc`` (``len(roots)`` copies when ``roots`` is given) and return what was made.

    - ``parent``: an ID; the roots of every copy are its children.
    - ``roots``: living IDs used as the doc's root (the doc needs exactly one root then); no row is made for them.
    - ``root_values``: ``{type: {field: value}}`` written over the doc's values for its roots; a value is one for all,
      or one per copy (a first axis of ``n``).
    - ``prefabs``: the docs of the prefabs the entities name (``{path: doc}``, or a function of the path).
    - ``origin``: the path ``doc`` was read from (a prefab's); the roots get it in ``World.origins``.

    The types the docs declare are registered first; then the docs are checked whole; then the entities are made."""
    if roots is not None:
        roots = np.atleast_1d(np.asarray(roots, dtype=np.uint32))
        if not world.is_alive(roots).all():
            raise SceneError("roots: every ID must be a living entity")
        n = len(roots)
    plan = _plan(world, ctx, doc, _looker(prefabs), (), one_root=roots is not None)
    over = _root_values(world, ctx, root_values or {}, n)
    if parent is not None and not isinstance(parent, (int, np.integer)):
        raise SceneError(f"parent must be an ID, got {parent!r}")
    if parent is not None and not world.is_alive(np.uint32(parent))[0]:
        raise SceneError(f"the parent {parent!r} is not a living entity")
    made = _make(world, ctx, plan, int(n), None, roots, over)
    root_ids = np.concatenate([made[r] for r in plan.roots]) if plan.roots else np.zeros(0, dtype=np.uint32)
    if origin is not None:
        world.set_origin(root_ids, origin)
    if parent is not None and len(root_ids):
        try:
            _requests._set_parent(world, root_ids, int(parent), {})
        except _requests.Refused as e:
            raise SceneError(str(e)) from e
    return Made(root_ids, made)


def _looker(prefabs) -> Callable[[str], dict]:
    def look(path: str) -> dict:
        if prefabs is None:
            raise SceneError(f"the prefab {path!r} is named, but no prefab is given")
        try:
            doc = prefabs(path) if callable(prefabs) else prefabs[path]
        except KeyError:
            doc = None
        if doc is None:
            raise SceneError(f"no prefab {path!r}")
        return doc
    return look


def _one_root(doc, what: str) -> dict:
    entities = doc.get("entities") if isinstance(doc, dict) else None
    if not isinstance(entities, list):
        raise SceneError(f"{what}: 'entities' must be a list")
    roots = [e for e in entities if isinstance(e, dict) and e.get("parent") is None]
    if len(roots) != 1:
        raise SceneError(f"{what} needs exactly one root (an entity without parent), has {len(roots)}")
    return roots[0]


def _plan(world: World, ctx, doc, look, chain: tuple, one_root: bool) -> _Plan:
    """The doc checked whole (its prefabs too), with its declarations registered. ``chain``: the prefabs above it.
    A value written as a name (a field that declares ``names``) is read as its number by ``requests._values``; a name
    not in ``ctx.resources`` makes the doc a ``SceneError``."""
    what = f"the prefab {chain[-1]!r}" if chain else "the doc"
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise SceneError(f"{what}: 'format' must be {FORMAT}")
    if one_root:
        _one_root(doc, what)
    for name, spec in (doc.get("components") or {}).items():
        if _schema.declares(spec):
            try:
                world.register(name, spec)
            except ValueError as e:
                raise SceneError(f"{what}: {e}") from e
    entities = doc.get("entities")
    if not isinstance(entities, list):
        raise SceneError(f"{what}: 'entities' must be a list")
    out, roots, seen = [], [], set()
    for e in entities:
        if not isinstance(e, dict) or "id" not in e:
            raise SceneError(f"{what}: an entity is {{'id': …, 'components': {{…}}}}")
        i, p = e["id"], e.get("parent")
        if i in seen:
            raise SceneError(f"{what}: the id {i!r} is used twice")
        if p is not None and p not in seen:
            raise SceneError(f"{what}: the parent {p!r} of {i!r} does not come before it")
        name = e.get("name")
        if name is not None and (not isinstance(name, str) or not name):
            raise SceneError(f"{what}: a name is a string that is not empty")
        comps = e.get("components", {})
        if not isinstance(comps, dict) or not all(isinstance(v, dict) for v in comps.values()):
            raise SceneError(f"{what}: 'components' of {i!r} must be {{type: {{field: value}}}}")
        try:
            values = {t: _requests._values(world, ctx, t, v) for t, v in comps.items()}
        except _requests.Refused as err:
            raise SceneError(f"{what}: {err}") from err
        sub = None
        if e.get("prefab") is not None:
            path = e["prefab"]
            if not isinstance(path, str):
                raise SceneError(f"{what}: 'prefab' must be a path")
            if path in chain:
                raise SceneError(f"the prefabs make a ring: {' -> '.join(chain + (path,))}")
            if len(chain) >= MAX_DEPTH:
                raise SceneError(f"the prefabs go deeper than {MAX_DEPTH}: {' -> '.join(chain + (path,))}")
            sub = _plan(world, ctx, look(path), look, chain + (path,), one_root=True)._replace(origin=path)
            _override(world, ctx, sub, e.get("overrides"), f"{what}: the overrides of {i!r}")
        elif e.get("overrides") is not None:
            raise SceneError(f"{what}: 'overrides' of {i!r} needs 'prefab'")
        seen.add(i)
        out.append(_Entity(i, p, name, values, sub))
        if p is None:
            roots.append(i)
    return _Plan(out, roots)


def _override(world: World, ctx, plan: _Plan, overrides, what: str):
    """Write ``overrides`` (``{path: {type: {field: value}}}``) over the values of the entities of ``plan`` (a prefab's,
    made for this entity only) the paths lead to; the values are checked by ``requests._values``."""
    if overrides is None:
        return
    if not isinstance(overrides, dict):
        raise SceneError(f"{what}: must be {{path: {{type: {{field: value}}}}}}")
    for path, comps in overrides.items():
        if not isinstance(comps, dict) or not all(isinstance(v, dict) for v in comps.values()):
            raise SceneError(f"{what}: {path!r} must be {{type: {{field: value}}}}")
        target = _at(plan, path, what)
        try:
            over = {t: _requests._values(world, ctx, t, v) for t, v in comps.items()}
        except _requests.Refused as err:
            raise SceneError(f"{what}: {path!r}: {err}") from err
        merged = _merge(target.values, over)
        target.values.clear()
        target.values.update(merged)


def _at(plan: _Plan, path, what: str) -> _Entity:
    """The entity of ``plan`` (a prefab's: one root) that ``path`` (names from the root, joined by ``/``) leads to."""
    return _follow((plan, _root(plan)), path, what, lambda here: _children(*here), lambda c: c[1].name)[1]


def at_row(world: World, row: int, path, under: dict, what: str = "path") -> int:
    """The row of the living world that ``path`` leads to from ``row`` by the names of the children (``World.names``),
    by the rule of ``_at`` (the paths of ``overrides``); ``under`` is ``children_of(world)``. ``SceneError`` otherwise."""
    return _follow(row, path, what, lambda r: under.get(r, []), world.names.get)


def _follow(here, path, what: str, children, name):
    """Follow ``path`` (names joined by ``/``) down from ``here``: at each name the one child (``children(here)``)
    whose ``name(child)`` it is. ``SceneError`` when it is not a path, leads to none, or passes siblings of one name."""
    parts = path.split("/") if isinstance(path, str) else []
    if not parts or not all(parts):
        raise SceneError(f"{what}: {path!r} is not a path (names joined by '/')")
    for k, n in enumerate(parts):
        found = [c for c in children(here) if name(c) == n]
        if not found:
            raise SceneError(f"{what}: {path!r} leads to no entity ({'/'.join(parts[:k + 1])!r})")
        if len(found) > 1:
            raise SceneError(f"{what}: {path!r} passes {len(found)} siblings named {n!r}")
        here = found[0]
    return here


def _children(plan: _Plan, entity: _Entity) -> list:
    """``(plan, entity)`` of the children of ``entity`` of ``plan``: its own, then (a prefab entity) its prefab root's."""
    out = [(plan, e) for e in plan.entities if e.parent == entity.id]
    if entity.prefab is not None:
        out += _children(entity.prefab, _root(entity.prefab))
    return out


def _root(plan: _Plan) -> _Entity:
    """The root of ``plan`` (a prefab's: one root)."""
    return next(e for e in plan.entities if e.parent is None)


def _effective(entity: _Entity) -> dict:
    """The values ``_make`` gives ``entity``: a prefab entity's over its prefab root's."""
    return _merge(_effective(_root(entity.prefab)), entity.values) if entity.prefab is not None else entity.values


def _name(entity: _Entity) -> str | None:
    """The name ``_make`` gives ``entity``: its own, or (a prefab entity without one) its prefab root's."""
    if entity.name is None and entity.prefab is not None:
        return _name(_root(entity.prefab))
    return entity.name


def _root_values(world: World, ctx, root_values: dict, n: int) -> dict:
    """``{type: {field: ndarray}}``: each value of the field's shape (one for all) or with a first axis of ``n``,
    checked by ``requests._values`` (the one place)."""
    try:
        return {t: _requests._values(world, ctx, t, fields, n=n) for t, fields in root_values.items()}
    except _requests.Refused as e:
        raise SceneError(f"root_values: {e}") from e


def _merge(values: dict, over: dict) -> dict:
    out = {t: dict(v) for t, v in values.items()}
    for t, v in over.items():
        out.setdefault(t, {}).update(v)
    return out


def _cut(world: World, values: dict, k: int, n: int) -> dict:
    """The values for the first ``k`` of ``n`` copies (a value per copy is cut; one for all stays)."""
    out = {}
    for t, fields in values.items():
        shapes = world.types[t].form["fields"]
        out[t] = {f: (v[:k] if v.shape == (n,) + shapes[f]["shape"] else v) for f, v in fields.items()}
    return out


def _put(world: World, ids: np.ndarray, values: dict):
    """Give ``ids`` the types with the values: a type an ID has already keeps the fields not named (a prefab's root
    written over); one it has not gets them by ``World.add`` (the fields not named get their default)."""
    for t, fields in values.items():
        rows = world.indices(ids)
        had = world.has(t)[rows]
        if had.any():
            for field, v in fields.items():
                column = world.col(t, field)
                column[rows[had]] = v[had] if v.ndim == column.ndim else v
        if not had.all():
            new = ~had
            world.add(ids[new], t, **{f: (v[new] if v.ndim == world.col(t, f).ndim else v) for f, v in fields.items()})


def _make(world: World, ctx, plan: _Plan, n: int, parent_ids, roots, over: dict) -> dict:
    """Make the entities of ``plan``: ``roots`` (or ``n`` new rows) for its roots, ``over`` written over their values.
    ``parent_ids``: the parent of each copy of a root (None: no parent). Returns ``{id: IDs}``."""
    made: dict = {}
    for e in plan.entities:
        if e.parent is None:
            if roots is not None:
                ids = roots
            else:
                ids = world.create_many(n)
                ctx.dropped_spawns += n - len(ids)
            parents = None if parent_ids is None else parent_ids[: len(ids)]
            values = _merge(e.values, _cut(world, over, len(ids), n))
        else:
            parents = made[e.parent]
            ids = world.create_many(len(parents))
            ctx.dropped_spawns += len(parents) - len(ids)
            parents = parents[: len(ids)]
            values = e.values
        made[e.id] = ids
        if len(ids) == 0:
            continue
        if e.prefab is not None:
            _make(world, ctx, e.prefab, len(ids), parents, ids, values)  # the prefab's root is this entity
            world.set_origin(ids, e.prefab.origin)  # after the prefab's: the outermost prefab is the origin
        else:
            _put(world, ids, values)
            if parents is not None:
                world.add(ids, "Parent", parent=parents)
        if e.name is not None:
            world.set_name(ids, e.name)
    return made
