"""The history of one world's edits (``ctx.history``): for each ``by`` (the key of a bundle that marks who sent it; a
bundle with none has ``""``, one mark they all share), the bundles it applied (``undo``) and those it undid
(``redo``), newest last, each kept as the ops that turn it back.

An item is ``Item(seq, ops, keys, at)``: the ``seq`` of the bundle; the ops that turn it back, ``[(name, payload), …]``
in the order they are applied (the payloads are what the rows of ``requests.OPS`` read, with IDs, not refs); the
places those ops touch (``keys``, the rows' ``touches``); and ``at``, the number of the bundle that put it there (each
bundle that changes the world gets the next number, whatever its ``by``). A key is ``(id, type, field)``; ``None`` in
type or field is all of them (``(id, None, None)``: the whole entity).

``log`` holds ``(number, by, keys)`` of the bundles that changed the world, as far back as the oldest item. An item
clashes when a bundle of another ``by`` touched one of its places after its ``at``: turning it back would undo that
change too. ``pop`` takes the newest item that does not clash; those above it that clash are taken off as well and
dropped (not put on the other stack), and their ``seq`` are given back (the reply's ``skipped``).

It holds plain data only (numbers, strings, lists, tuples, dicts), so the ctx can be copied as JSON. ``DEPTH`` items
are kept for each ``by`` and stack; the oldest goes first. The rows that build the ops and the keys, the ops ``undo``
and ``redo`` and what empties the history (every ``by``) are in ``requests``.

A new world has a new ctx and so an empty history (a world built again: the epoch changes)."""

from __future__ import annotations

from typing import Any, NamedTuple

DEPTH = 100  # the items kept, for each by and stack
SHARED = ""  # the by of a bundle that names none
STACKS = ("undo", "redo")


class Item(NamedTuple):
    seq: Any
    ops: list
    keys: tuple
    at: int


def _meet(a: tuple, b: tuple) -> bool:
    """Two keys name one place (``None``: all)."""
    return a[0] == b[0] and (a[1] is None or b[1] is None or (a[1] == b[1] and (a[2] is None or b[2] is None
                                                                               or a[2] == b[2])))


class History:
    def __init__(self, depth: int = DEPTH):
        self.depth = depth
        self.stacks: dict[str, dict[str, list[Item]]] = {}  # {by: {"undo": [...], "redo": [...]}}
        self.log: list[tuple[int, str, tuple]] = []
        self.number = 0  # of the newest bundle that changed the world

    def __len__(self) -> int:
        """The items to undo, of every ``by``."""
        return sum(len(s["undo"]) for s in self.stacks.values())

    def counts(self, by: str) -> dict:
        """``{"undo": n, "redo": m}`` of ``by`` (the keys of a reply)."""
        s = self.stacks.get(by, {})
        return {k: len(s.get(k, ())) for k in STACKS}

    def keep(self, by: str, seq, ops: list | None, keys: tuple, stack: str = "undo", fresh: bool = True):
        """A bundle of ``by`` changed the world; ``ops`` turn it back and go on ``stack``. ``fresh`` (a bundle sent,
        not an undo or redo): the redo of ``by`` is emptied. ``ops`` None: it cannot be turned back, and ``stack`` of
        ``by`` is emptied (the items under it would be applied out of order). Nothing is kept when ``ops`` is []."""
        if ops == []:
            return
        self.number += 1
        if keys:
            self.log.append((self.number, by, tuple(keys)))
        s = self.stacks.setdefault(by, {k: [] for k in STACKS})
        if fresh:
            s["redo"].clear()
        if ops is None:
            s[stack].clear()
        else:
            s[stack].append(Item(seq, ops, tuple(keys), self.number))
            del s[stack][:-self.depth]
        self._trim()

    def _trim(self):
        """The log as far back as the oldest item."""
        oldest = min((i.at for t in self.stacks.values() for k in STACKS for i in t[k]), default=self.number)
        self.log = [e for e in self.log if e[0] > oldest]

    def pop(self, by: str, stack: str) -> tuple[Item | None, list]:
        """``(item, skipped)``: the newest item of ``stack`` of ``by`` that does not clash, taken off (None when
        there is none), and the ``seq`` of the items above it that clash, newest first; they are taken off too."""
        items = self.stacks.get(by, {}).get(stack, [])
        skipped = []
        item = None
        while items and item is None:
            top = items.pop()
            if self._clashes(by, top):
                skipped.append(top.seq)
            else:
                item = top
        self._trim()
        return item, skipped

    def _clashes(self, by: str, item: Item) -> bool:
        """A later bundle of another ``by`` touched a place of ``item``."""
        return any(number > item.at and other != by and any(_meet(a, b) for a in keys for b in item.keys)
                   for number, other, keys in self.log)

    def clear(self):
        """Every ``by``'s stacks."""
        self.stacks.clear()
        self.log.clear()
