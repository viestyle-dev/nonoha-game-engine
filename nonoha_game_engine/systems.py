"""Standard systems. Each is ``system(world, ctx)``; ``ctx`` is a ``Context``.

As nodes chained to the World's steps (``system_nodes.py``): update -> spawner -> timed -> lifetime; late -> hierarchy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .ecs import MAX_DEPTH, World  # MAX_DEPTH: how deep parents (and a type's requires) are followed
from .history import History
from .snapshot import GLOBALS  # the values for everything (the World's input ``globals``, f32[16])


@dataclass
class Context:
    """What the systems of one world are given. The World writes it at each tick; the systems read it."""

    now: float = 0.0  # seconds since the world's first tick
    dt: float = 0.0  # seconds since the tick before (0 at the first)
    tick: int = 0  # ticks so far (the first is 1)
    phase: int = 0  # the phase running now (step.PHASE_*; 0 between ticks)
    world_id: int = 0  # the number in the table of worlds; 0 while the world is not in it
    epoch: int = 0  # the run of the world
    resources: dict = field(default_factory=lambda: {"kinds": ["none"]})  # the resource table (requests.load_resources)
    resources_rev: int = 0  # +1 each time the resource table is read again
    resources_path: str = "resources.json"  # where the table is read in the data folder (the World's property resources)
    globals: np.ndarray = field(default_factory=lambda: np.zeros(GLOBALS, dtype=np.float32))
    tick_started: float = 0.0  # perf_counter at the head of this tick
    dropped_spawns: int = 0  # requests that found the world full or named no prefab
    rejected_edits: int = 0  # requests refused: a name not in requests.OPS, or an op of edit refused
    data_dir: Path | None = None  # the data folder of the World's graph (host.data_dir); the World writes it
    prefabs: Any = None  # the prefab table (requests.NamedFiles), made when the resources are read (or at the first spawn)
    anims: Any = None  # the clip table (requests.NamedFiles of anim.Clip), made when the resources are read
    running: bool = True  # run: the World sends update; edit (False): it does not (the property mode, the op mode)
    snapshot: dict | None = None  # the world copied when the run began (scene.to_doc); spread again on going back to edit
    history: History = field(default_factory=History)  # the edits applied, as their inverses (requests: the op undo)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of (x, y, z, w) rows."""
    ax, ay, az, aw = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx, by, bz, bw = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=1,
    ).astype(np.float32)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate rows ``v`` by unit quaternions ``q`` (x, y, z, w)."""
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * np.cross(u, v)
    return (v + w * t + np.cross(u, t)).astype(np.float32)


def spawner(world: World, ctx: Context):
    """Make each SpawnRequest entity the root of its prefab (``scene.instantiate`` with ``roots=``, and the prefab's path
    as ``origin``: the root is marked as made from it): the root is placed at the request's position plus the prefab
    root's, and its Params are the request's. A number not in the prefab table
    (``ctx.prefabs``), or a prefab that cannot be spread, is counted in ``ctx.dropped_spawns`` and the entity destroyed."""
    from . import scene  # here: scene -> requests -> systems
    rows = world.view("SpawnRequest")
    if len(rows) == 0:
        return
    req_prefab = world.col("SpawnRequest", "prefab")[rows].copy()
    req_pos = world.col("SpawnRequest", "pos")[rows].copy()
    req_params = world.col("SpawnRequest", "params")[rows].copy()
    roots = world.ids(rows)
    table = ctx.prefabs
    for p in np.unique(req_prefab):
        sel = req_prefab == p
        ids = roots[sel]
        doc = None if table is None else table.doc(int(p))
        if doc is not None:
            base = np.asarray(scene.root_value(doc, "LocalTransform", "pos", [0, 0, 0]), dtype=np.float32)
            values = {"LocalTransform": {"pos": req_pos[sel] + base}, "Params": {"values": req_params[sel]}}
            try:
                scene.instantiate(world, ctx, doc, roots=ids, root_values=values, prefabs=table.read,
                                  origin=table.path(int(p)))
                continue
            except scene.SceneError:
                pass  # checked whole before anything is made: nothing was
        ctx.dropped_spawns += len(ids)
        world.destroy(ids)


def timed(world: World, ctx: Context):
    """Turn the Start command into state with a time: Timed{t0, duration}, and Lifetime when it ends."""
    rows = world.view("Start")
    if len(rows) == 0:
        return
    ids = world.ids(rows)
    duration = world.col("Start", "duration")[rows].copy()
    world.add(ids, "Timed", t0=np.full(len(ids), ctx.now, dtype=np.float32), duration=duration)
    ending = duration > 0
    if ending.any():
        world.add(ids[ending], "Lifetime", until=ctx.now + duration[ending].astype(np.float64))


def lifetime(world: World, ctx: Context):
    """Destroy what has reached its end, and what has lost its parent."""
    rows = world.view("Lifetime")
    if len(rows):
        over = rows[world.col("Lifetime", "until")[rows] <= ctx.now]
        if len(over):
            world.destroy(world.ids(over))
    for _ in range(MAX_DEPTH):
        rows = world.view("Parent")
        if len(rows) == 0:
            return
        orphans = rows[~world.is_alive(world.col("Parent", "parent")[rows])]
        if len(orphans) == 0:
            return
        world.destroy(world.ids(orphans))


def hierarchy(world: World, ctx: Context):
    """LocalToWorld from LocalTransform, each parent before the entities under it.

    scale is multiplied per axis (exact while parents are scaled evenly or not rotated).
    """
    rows = world.view("LocalTransform", "LocalToWorld")
    if len(rows) == 0:
        return
    lp, lr, ls = (world.col("LocalTransform", f) for f in ("pos", "rot", "scale"))
    wp, wr, ws = (world.col("LocalToWorld", f) for f in ("pos", "rot", "scale"))
    has_parent = world.has("Parent")[rows]
    roots = rows[~has_parent]
    wp[roots], wr[roots], ws[roots] = lp[roots], lr[roots], ls[roots]
    done = np.zeros(world.capacity, dtype=bool)
    done[roots] = True
    pending = rows[has_parent]
    parent_rows = (world.col("Parent", "parent") & 0xFFFFF).astype(np.intp)
    for _ in range(MAX_DEPTH):
        if len(pending) == 0:
            return
        ready = done[parent_rows[pending]]
        c = pending[ready]
        if len(c) == 0:
            break
        p = parent_rows[c]
        wp[c] = wp[p] + quat_rotate(wr[p], ws[p] * lp[c])
        wr[c] = quat_mul(wr[p], lr[c])
        ws[c] = ws[p] * ls[c]
        done[c] = True
        pending = pending[~ready]
    # A parent without a transform (or deeper than MAX_DEPTH): the child's local stands as its world
    wp[pending], wr[pending], ws[pending] = lp[pending], lr[pending], ls[pending]

