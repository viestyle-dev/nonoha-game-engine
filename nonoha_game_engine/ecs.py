"""A small ECS on NumPy columns.

An entity is a u32 id: the low 20 bits are its index, the high 12 bits its
version. A destroyed index is used again with the next version, so an old id
never names the new entity.

A component type has one column (ndarray of ``capacity`` rows) per field and a
bool mark per row ("has"). A view is the index array of the rows that are
alive, have every included type and none of the excluded ones.

A name is a string kept beside the columns (``names``: row index -> name), as columns hold numbers only; ``destroy``
takes it off with the row, so a row used again starts without one. ``origins`` (row index -> the path of a prefab) is
kept the same way: the prefab an entity was made the root of (``scene.instantiate`` gives it; ``scene.to_doc`` reads it).

Requests from outside are only queued; the owner drains the queue at the head
of a tick.
"""

from __future__ import annotations

import copy

import numpy as np

from . import schema as _schema

INDEX_BITS = 20
VERSION_BITS = 12
INDEX_MASK = (1 << INDEX_BITS) - 1
VERSION_MASK = (1 << VERSION_BITS) - 1
MAX_CAPACITY = 65535
MAX_DEPTH = 16  # how deep a chain is followed: parents (systems.py), and the requires of types (World.add)
NULL_ID = np.uint32(0xFFFFFFFF)


def make_id(index, version):
    """The id of ``index`` at ``version`` (scalars or arrays)."""
    index = np.asarray(index, dtype=np.uint32)
    version = np.asarray(version, dtype=np.uint32)
    return (index & INDEX_MASK) | ((version & VERSION_MASK) << INDEX_BITS)


def id_index(ids):
    return np.asarray(ids, dtype=np.uint32) & INDEX_MASK


def id_version(ids):
    return (np.asarray(ids, dtype=np.uint32) >> INDEX_BITS) & VERSION_MASK


class ComponentType:
    """One component type: its spec as given, its normalized form, its marks and its columns."""

    def __init__(self, name: str, spec: dict, capacity: int):
        self.name = name
        self.spec = copy.deepcopy(spec)
        self.form = _schema.normalize(spec)
        self.public = self.form["public"]
        self.persist = self.form["persist"]
        self.command = self.form["command"]
        self.requires = self.form["requires"]
        self.has = np.zeros(capacity, dtype=bool)
        self.columns: dict[str, np.ndarray] = {}
        self.defaults: dict[str, np.ndarray] = {}
        for field, f in self.form["fields"].items():
            default = f["default"]
            self.columns[field] = np.tile(default, (capacity,) + (1,) * default.ndim)
            self.defaults[field] = default


class World:
    def __init__(self, capacity: int = 4096, schema: dict | None = None):
        if not 1 <= capacity <= MAX_CAPACITY:
            raise ValueError(f"capacity must be 1..{MAX_CAPACITY}, got {capacity}")
        self.capacity = capacity
        self.alive = np.zeros(capacity, dtype=bool)
        self.versions = np.zeros(capacity, dtype=np.uint32)
        self._free = list(range(capacity - 1, -1, -1))  # pop() gives the lowest index first
        self.types: dict[str, ComponentType] = {}
        self.names: dict[int, str] = {}  # row index -> the entity's name (set_name); destroy takes it off
        self.origins: dict[int, str] = {}  # row index -> the path of the prefab it is the root of (set_origin); destroy too
        self._requests: list[tuple[str, tuple]] = []
        self.schema_rev = 0  # +1 for each type added (the catalog goes out again when it changes)
        for name, spec in (schema or {}).get("components", {}).items():
            self.register(name, spec)

    # -- types --
    def register(self, name: str, spec: dict) -> ComponentType:
        """The type ``name`` declared by ``spec`` (format 1: ``{"fields": …, "public": …, …}``).

        A new name is added (``schema_rev`` + 1). A name the world has already is compared in the normalized form
        (``schema.normalize``): the same form is taken as it is; another form is an error (ValueError)."""
        t = self.types.get(name)
        if t is not None:
            if not _schema.same(t.form, _schema.normalize(spec)):
                raise ValueError(f"component type {name!r} is registered already with another form")
            return t
        t = ComponentType(name, spec, self.capacity)
        self.types[name] = t
        self.schema_rev += 1
        return t

    # -- entities --
    @property
    def count(self) -> int:
        return self.capacity - len(self._free)

    def create_many(self, n: int) -> np.ndarray:
        """Up to ``n`` new ids (fewer when the world is full)."""
        n = min(int(n), len(self._free))
        idx = np.array([self._free.pop() for _ in range(n)], dtype=np.uint32)
        self.alive[idx] = True
        return make_id(idx, self.versions[idx])

    def create(self) -> np.uint32:
        ids = self.create_many(1)
        if len(ids) == 0:
            raise RuntimeError("the world is full")
        return ids[0]

    def is_alive(self, ids) -> np.ndarray:
        ids = np.atleast_1d(np.asarray(ids, dtype=np.uint32))
        idx = id_index(ids)
        ok = idx < self.capacity
        safe = np.where(ok, idx, 0)
        return ok & self.alive[safe] & (self.versions[safe] == id_version(ids))

    def indices(self, ids) -> np.ndarray:
        """The row indices of the ids that are alive (dead and stale ids are left out)."""
        ids = np.atleast_1d(np.asarray(ids, dtype=np.uint32))
        return id_index(ids[self.is_alive(ids)]).astype(np.intp)

    def ids(self, indices) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.intp)
        return make_id(indices, self.versions[indices])

    def destroy(self, ids) -> int:
        idx = np.unique(self.indices(ids))
        if len(idx) == 0:
            return 0
        self.alive[idx] = False
        self.versions[idx] = (self.versions[idx] + 1) & VERSION_MASK
        for t in self.types.values():
            t.has[idx] = False
        for i in idx.tolist():
            self.names.pop(i, None)
            self.origins.pop(i, None)
        self._free.extend(int(i) for i in idx[::-1])
        return len(idx)

    def set_name(self, ids, name: str | None) -> np.ndarray:
        """Give the ids (alive ones) the name, or take their name off (None). Returns the rows."""
        idx = self.indices(ids)
        for i in idx.tolist():
            if name is None:
                self.names.pop(i, None)
            else:
                self.names[i] = name
        return idx

    def set_origin(self, ids, path: str):
        """Mark the ids (alive ones) as made the root of the prefab ``path`` (``scene.instantiate``)."""
        for i in self.indices(ids).tolist():
            self.origins[i] = path

    # -- components --
    def add(self, ids, type_name: str, **values) -> np.ndarray:
        """Give the type to the ids (alive ones); fields not named get their default. Returns the rows.

        The types the type ``requires`` (and the ones those require, down to ``MAX_DEPTH``) are given too, with their
        defaults, to the ids that do not have them; a type an id has keeps its values. A type in a ring is given once;
        a required type the world does not have is passed over."""
        t = self.types[type_name]
        ids = np.atleast_1d(np.asarray(ids, dtype=np.uint32))
        ok = self.is_alive(ids)
        idx = id_index(ids[ok]).astype(np.intp)
        t.has[idx] = True
        for field, column in t.columns.items():
            if field in values:
                v = np.asarray(values[field])
                if v.ndim == column.ndim and len(v) == len(ids):
                    v = v[ok]
                column[idx] = v
            else:
                column[idx] = t.defaults[field]
        self._add_required(idx, t)
        return idx

    def _add_required(self, idx: np.ndarray, t: ComponentType):
        """Give the rows ``idx`` the types ``t`` requires that they do not have, with their defaults (``add``)."""
        seen = {t.name}
        level = [t]
        for _ in range(MAX_DEPTH):
            following = []
            for owner in level:
                for name in owner.requires:
                    r = self.types.get(name)
                    if name in seen or r is None:
                        continue
                    seen.add(name)
                    rows = idx[~r.has[idx]]
                    r.has[rows] = True
                    for field, column in r.columns.items():
                        column[rows] = r.defaults[field]
                    following.append(r)
            if not following:
                return
            level = following

    def remove(self, ids, type_name: str):
        self.types[type_name].has[self.indices(ids)] = False

    def has(self, type_name: str) -> np.ndarray:
        return self.types[type_name].has

    def col(self, type_name: str, field: str) -> np.ndarray:
        return self.types[type_name].columns[field]

    def view(self, *include: str, exclude: tuple[str, ...] = ()) -> np.ndarray:
        mask = self.alive.copy()
        for name in include:
            mask &= self.types[name].has
        for name in exclude:
            mask &= ~self.types[name].has
        return np.nonzero(mask)[0]

    def clear_commands(self):
        """Take every command type off every entity (the end of a tick)."""
        for t in self.types.values():
            if t.command:
                t.has[:] = False

    # -- requests --
    def request(self, kind: str, *payload):
        self._requests.append((kind, payload))

    def drain_requests(self) -> list[tuple[str, tuple]]:
        requests, self._requests = self._requests, []
        return requests
