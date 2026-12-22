import math

import numpy as np

from chain import prefab_context
from nonoha_game_engine import systems
from nonoha_game_engine.ecs import World, id_index
from nonoha_game_engine.schema import SCHEMA

CATALOG = {
    "kinds": ["none", "a", "b"],
    "prefabs": [
        {"kind": "a", "duration": 2.0, "scale": [2, 2, 2], "rot": [0, math.sin(math.pi / 4), 0, math.cos(math.pi / 4)],
         "children": [{"kind": "b", "pos": [1, 0, 0], "scale": [0.5, 0.5, 0.5]}]},
        {"kind": 2, "flags": 3},
    ],
}


def spawn(world, prefab, pos=(0, 0, 0), params=(0, 0, 0, 0)):
    i = world.create()
    world.add(i, "SpawnRequest", prefab=prefab, pos=np.array(pos, dtype=np.float32), params=np.array(params, dtype=np.float32))
    return i


def run(world, ctx, now):
    """One tick, in the order of the chain: update (spawner, timed, lifetime), the commands off, late (hierarchy)."""
    ctx.now = now
    systems.spawner(world, ctx)
    systems.timed(world, ctx)
    systems.lifetime(world, ctx)
    world.clear_commands()
    systems.hierarchy(world, ctx)


def test_spawner_expands_a_prefab_and_its_children():
    w, ctx = World(16, SCHEMA), prefab_context(CATALOG)
    root = spawn(w, 0, pos=(1, 2, 3), params=(9, 8, 7, 6))
    systems.spawner(w, ctx)
    assert w.count == 2
    child = w.ids(w.view("Parent"))[0]
    assert w.col("Parent", "parent")[id_index(child)] == root
    np.testing.assert_array_equal(w.col("Renderable", "kind")[[id_index(root), id_index(child)]], [1, 2])
    np.testing.assert_array_equal(w.col("LocalTransform", "pos")[id_index(root)], [1, 2, 3])
    np.testing.assert_array_equal(w.col("Params", "values")[id_index(root)], [9, 8, 7, 6])
    assert len(w.view("Start")) == 2


def test_an_unknown_prefab_is_dropped():
    w, ctx = World(16, SCHEMA), prefab_context(CATALOG)
    spawn(w, 5)
    systems.spawner(w, ctx)
    assert w.count == 0 and ctx.dropped_spawns == 1


def test_timed_turns_the_command_into_state_with_a_time():
    w, ctx = World(16, SCHEMA), prefab_context(CATALOG)
    a, b = spawn(w, 0), spawn(w, 1)
    run(w, ctx, 10.0)
    for name in ("SpawnRequest", "Start"):
        assert len(w.view(name)) == 0  # commands last one tick
    rows = w.view("Timed")
    assert len(rows) == 3
    np.testing.assert_array_equal(w.col("Timed", "t0")[rows], [10.0, 10.0, 10.0])
    assert w.col("Timed", "duration")[id_index(a)] == 2.0 and w.col("Timed", "duration")[id_index(b)] == 0.0
    assert w.has("Lifetime")[id_index(a)] and not w.has("Lifetime")[id_index(b)]  # 0 = no end
    run(w, ctx, 11.0)
    np.testing.assert_array_equal(w.col("Timed", "t0")[rows], [10.0, 10.0, 10.0])  # set once


def test_lifetime_destroys_at_the_end_and_orphans_follow():
    w, ctx = World(16, SCHEMA), prefab_context(CATALOG)
    a, b = spawn(w, 0), spawn(w, 1)
    run(w, ctx, 10.0)
    run(w, ctx, 11.9)
    assert w.count == 3
    run(w, ctx, 12.0)
    assert w.count == 1 and w.is_alive(b)[0] and not w.is_alive(a)[0]
    # an orphan: the parent is destroyed from outside
    c = spawn(w, 0)
    run(w, ctx, 13.0)
    w.destroy(c)
    assert w.count == 2
    run(w, ctx, 13.1)
    assert w.count == 1


def test_hierarchy_computes_the_world_transform_parents_first():
    w, ctx = World(16, SCHEMA), prefab_context(CATALOG)
    root = spawn(w, 0, pos=(10, 0, 0))
    run(w, ctx, 0.0)
    child = w.ids(w.view("Parent"))[0]
    r, c = id_index(root), id_index(child)
    np.testing.assert_allclose(w.col("LocalToWorld", "pos")[r], [10, 0, 0])
    # the parent: scale 2, turned 90 degrees about Y: the child's local (1,0,0) -> (0,0,-2)
    np.testing.assert_allclose(w.col("LocalToWorld", "pos")[c], [10, 0, -2], atol=1e-5)
    np.testing.assert_allclose(w.col("LocalToWorld", "scale")[c], [1, 1, 1])
    np.testing.assert_allclose(w.col("LocalToWorld", "rot")[c], w.col("LocalToWorld", "rot")[r], atol=1e-6)
    # a grandchild, created with a lower row than its parent would be fine too: depth, not row order
    g = w.create()
    w.add(g, "LocalTransform", pos=np.array([0, 1, 0], dtype=np.float32))
    w.add(g, "LocalToWorld")
    w.add(g, "Parent", parent=child)
    run(w, ctx, 0.1)
    np.testing.assert_allclose(w.col("LocalToWorld", "pos")[id_index(g)], [10, 1, -2], atol=1e-5)
