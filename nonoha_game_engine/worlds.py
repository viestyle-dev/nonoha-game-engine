"""The table of the worlds of this process: number -> entry.

Ports carry numbers, not worlds. A node that owns a world puts its entry here when it is activated and
takes it out when it is finalized; a node that receives a step looks the world up by number and epoch.

- The table hands the numbers out (1, 2, ...; never 0, which means "not in the table").
- The table holds the entries weakly: the owner holds its entry, and an entry nobody holds is gone.
- No lock: every call is made on the engine's event loop.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

from .ecs import World
from .systems import Context

MAX_ID = 0xFFFFFFFF  # a number goes in a u32


@dataclass(eq=False)
class WorldEntry:
    """One run of a world: the rows, what the systems are given, and the epoch that names the run."""

    world: World
    ctx: Context
    epoch: int


_entries: weakref.WeakValueDictionary[int, WorldEntry] = weakref.WeakValueDictionary()
_last = 0


def put(entry: WorldEntry, world_id: int = 0) -> int:
    """Put ``entry`` in the table and return its number.

    With ``world_id`` (the caller's own number, from an earlier ``put``) the entry takes that number:
    for an owner that builds its world again and keeps its number.
    """
    global _last
    if not world_id:
        world_id = _last
        while True:
            world_id = world_id % MAX_ID + 1  # 1..MAX_ID, then round again
            if world_id not in _entries:
                break
        _last = world_id
    _entries[world_id] = entry
    return world_id


def get(world_id: int, epoch: int) -> WorldEntry | None:
    """The entry under ``world_id``; None when there is none or it is another run (its epoch differs)."""
    entry = _entries.get(world_id)
    return entry if entry is not None and entry.epoch == epoch else None


def drop(world_id: int, entry: WorldEntry) -> None:
    """Take ``entry`` out; nothing when the number holds another entry (or none)."""
    if _entries.get(world_id) is entry:
        del _entries[world_id]


def ids() -> list[int]:
    """The numbers in the table now (for tests and tools)."""
    return sorted(_entries.keys())
