"""The table of requests (requests.OPS): the World looks a request's name up, applies the row at the head of the next
tick, in the order the requests came in, and refuses and counts a name the table does not name."""

import numpy as np
import pytest

from nonoha_game_engine import requests
from nonoha_game_engine.world_node import WorldNode

from chain import edit, fill_table, names

TICK = [np.array([True])]
STALE = np.uint32(0x00300007)  # an ID of row 7 at a version the row does not have


@pytest.fixture
def make():
    """``make(capacity)``: an active World (in the table of worlds) with no systems chained, and a list that gets,
    at each ``update`` step, the rows that hold a SpawnRequest with its values (the commands are not dropped yet)."""
    nodes = []

    def _make(capacity=8):
        node = WorldNode("w")
        node.set_properties({"capacity": capacity})
        node.activate()
        fill_table(node.ctx, {"prefabs": [{}] * 5})  # prefabs p0 … p4
        nodes.append(node)
        seen = []

        def on_update(values):
            w = node.world
            rows = w.view("SpawnRequest")
            seen.append({f: w.col("SpawnRequest", f)[rows].tolist() for f in ("prefab", "pos", "params")})

        node.outputs["update"].subscribe(1, on_update)
        return node, seen

    yield _make
    for node in nodes:
        node.finalize()


def _bodies(world, n, params):
    """``n`` living entities, the first of them with Params (``params``)."""
    ids = world.create_many(n)
    world.add(ids[:1], "Params", values=np.array([params], dtype=np.float32))
    return ids


def test_a_name_not_in_the_table_is_refused_and_counted():
    assert {n for n, op in requests.OPS.items() if op.via == "port"} == {"spawn", "edit"}
    node = WorldNode("w")
    node.activate()
    try:
        world = node.world
        ids = _bodies(world, 1, [0, 0, 0, 0])
        world.request("unknown", ids)
        edit(node, {"op": "set", "ids": ids, "type": "Params", "values": {"values": [1, 2, 3, 4]}})
        world.request("", ids)
        node.inputs["tick"].dispatch(TICK)
        assert node.ctx.rejected_edits == 2  # refused, and the tick went on
        assert world.col("Params", "values")[0].tolist() == [1, 2, 3, 4]  # the row between them was applied
        assert world.count == 1 and world.drain_requests() == []  # the refused ones did not stay in the queue
        node.inputs["tick"].dispatch(TICK)
        assert node.ctx.rejected_edits == 2  # counted once each
    finally:
        node.finalize()


def test_spawn_and_the_edits_destroy_and_set_apply_as_before(make):
    node, seen = make(capacity=5)
    world = node.world
    ids = _bodies(world, 2, [9, 9, 9, 9])  # ids[0] has Params, ids[1] does not
    # spawn: one SpawnRequest entity per row, until the world is full; the rest are dropped and counted
    node.inputs["spawn"].dispatch([
        names(range(5)),
        np.arange(15, dtype=np.float32).reshape(5, 3),
        np.ones((5, 4), dtype=np.float32),
    ])
    # set: only a living entity that has Params is written; a stale ID is passed over (one op for each value)
    edit(node,
         {"op": "set", "ids": [ids[0]], "type": "Params", "values": {"values": [1, 2, 3, 4]}},
         {"op": "set", "ids": [ids[1]], "type": "Params", "values": {"values": [5, 6, 7, 8]}},
         {"op": "set", "ids": [STALE], "type": "Params", "values": {"values": [0, 0, 0, 0]}})
    node.inputs["tick"].dispatch(TICK)
    assert world.count == 5 and node.ctx.dropped_spawns == 2
    assert seen[-1] == {
        "prefab": [0, 1, 2],
        "pos": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "params": [[1, 1, 1, 1]] * 3,
    }
    row0, row1 = (int(i) & 0xFFFFF for i in ids)
    assert world.col("Params", "values")[row0].tolist() == [1, 2, 3, 4]
    assert not world.has("Params")[row1]
    # destroy: the IDs go; a dead or stale ID is passed over
    edit(node, {"op": "destroy", "ids": [ids[1], STALE]})
    edit(node, {"op": "destroy", "ids": [ids[1]]})
    node.inputs["tick"].dispatch(TICK)
    assert world.is_alive(ids).tolist() == [True, False] and world.count == 4
    assert node.ctx.rejected_edits == 0


def test_requests_apply_in_the_order_they_came_in():
    node = WorldNode("w")
    node.activate()
    fill_table(node.ctx, {"prefabs": [{}]})  # p0
    try:
        world = node.world
        a, b = _bodies(world, 2, [0, 0, 0, 0])
        world.add([b], "Params")
        for first, then in (([1, 1, 1, 1], [2, 2, 2, 2]), ([2, 2, 2, 2], [1, 1, 1, 1])):
            edit(node, {"op": "set", "ids": [a], "type": "Params", "values": {"values": first}})
            edit(node, {"op": "set", "ids": [a], "type": "Params", "values": {"values": then}})
            node.inputs["tick"].dispatch(TICK)
            assert world.col("Params", "values")[int(a) & 0xFFFFF].tolist() == then  # the last one in is kept
        # across ports: the destroy came before the spawn, so the spawn takes b's row (the row given back last)
        row_b = int(b) & 0xFFFFF
        edit(node, {"op": "destroy", "ids": [b]})
        node.inputs["spawn"].dispatch([names([0]), np.zeros((1, 3), np.float32), np.zeros((1, 4), np.float32)])
        node.inputs["tick"].dispatch(TICK)
        assert not world.is_alive([b])[0] and world.alive[row_b] and world.count == 2
        # the other way round: the spawn finds no row given back yet, so it takes another
        c = world.ids([row_b])[0]
        node.inputs["spawn"].dispatch([names([0]), np.zeros((1, 3), np.float32), np.zeros((1, 4), np.float32)])
        edit(node, {"op": "destroy", "ids": [c]})
        node.inputs["tick"].dispatch(TICK)
        assert not world.alive[row_b] and world.count == 2
    finally:
        node.finalize()
