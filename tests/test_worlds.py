"""The table of worlds, and when the World node puts its world in it and takes it out.

The order of the calls is the engine's: the engine calls ``_do_activate``
and ``_do_finalize``; the tests here call them as the engine does.
The table is one per process, so each test looks at the numbers that came after its start (``added``): the worlds
other tests left may be in it, and may go at any time.
"""

import gc
import weakref

import numpy as np
import pytest

from nonoha_game_engine import worlds
from nonoha_game_engine.ecs import World
from nonoha_game_engine.systems import Context
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.world_node import WorldNode

from chain import fill_table, names

TICK = [np.array([True])]


def entry(epoch=1):
    return worlds.WorldEntry(World(4, SCHEMA), Context(), epoch)


def added(before):
    """The numbers in the table that were not in it at ``before``."""
    return sorted(set(worlds.ids()) - set(before))


# -- the table --

def test_the_table_gives_numbers_that_are_not_0_and_differ():
    a, b = entry(), entry()
    ia, ib = worlds.put(a), worlds.put(b)
    assert ia != 0 and ib != 0 and ia != ib
    assert worlds.get(ia, 1) is a and worlds.get(ib, 1) is b
    assert {ia, ib} <= set(worlds.ids())


def test_another_epoch_or_another_number_gets_none():
    a = entry(epoch=5)
    ia = worlds.put(a)
    assert worlds.get(ia, 5) is a
    assert worlds.get(ia, 6) is None and worlds.get(ia, 0) is None
    assert worlds.get(0, 5) is None  # 0 is never a number of the table
    worlds.drop(ia, a)
    assert worlds.get(ia, 5) is None and ia not in worlds.ids()


def test_drop_takes_out_only_the_entry_it_is_given():
    a, other = entry(), entry()
    ia = worlds.put(a)
    worlds.drop(ia, other)  # not the entry under this number: nothing
    assert worlds.get(ia, 1) is a
    worlds.drop(ia, a)
    worlds.drop(ia, a)  # twice: nothing
    assert worlds.get(ia, 1) is None


def test_the_table_does_not_keep_an_entry_alive():
    a = entry()
    ia, ref = worlds.put(a), weakref.ref(a)
    del a
    gc.collect()
    assert ref() is None and ia not in worlds.ids()


def test_the_numbers_go_round_past_0_and_past_the_ones_in_use(monkeypatch):
    held = entry()
    first = worlds.put(held)
    monkeypatch.setattr(worlds, "_last", worlds.MAX_ID - 1)
    a, b = entry(), entry()
    assert worlds.put(a) == worlds.MAX_ID
    ib = worlds.put(b)  # round again: not 0, and not a number that holds a world
    assert ib != 0 and ib != first and 1 <= ib < worlds.MAX_ID
    monkeypatch.setattr(worlds, "_last", first - 1)
    c = entry()
    assert worlds.put(c) not in (first, 0)  # the number in use is passed over
    assert worlds.get(first, 1) is held


def test_put_with_the_callers_number_replaces_the_entry_under_it():
    old, new = entry(epoch=1), entry(epoch=2)
    i = worlds.put(old)
    assert worlds.put(new, i) == i
    assert worlds.get(i, 2) is new and worlds.get(i, 1) is None
    del old
    gc.collect()  # the old entry going does not take the new one out
    assert worlds.get(i, 2) is new


# -- the World node --

def test_activate_puts_the_world_in_the_table_and_finalize_takes_it_out():
    before = worlds.ids()
    node = WorldNode("w")
    assert node.world_id == 0
    node._do_activate()
    i, epoch = node.world_id, node.epoch
    assert i != 0 and epoch != 0 and added(before) == [i]
    got = worlds.get(i, epoch)
    assert got.world is node.world and got.ctx is node.ctx and got.epoch == epoch
    assert worlds.get(i, epoch ^ 1) is None  # another epoch: none
    # the world in the table is the one the node steps
    fill_table(node.ctx, {"prefabs": [{}]})  # p0
    node.inputs["spawn"].dispatch([names([0]), np.zeros((1, 3), np.float32), np.zeros((1, 4), np.float32)])
    node.inputs["tick"].dispatch(TICK)
    assert got.ctx.tick == 1 and got.world.count == 1  # the tick and the request went to this ctx and this world
    node._do_finalize()
    assert node.world_id == 0 and worlds.get(i, epoch) is None and added(before) == []
    node._do_finalize()  # again: nothing
    assert added(before) == []


def test_finalize_without_activate_leaves_the_table_as_it_is():
    # what the engine does when it reads a plugin (a node per type, then finalize) and when it only checks a definition
    other = WorldNode("other")
    other._do_activate()
    before = worlds.ids()
    node = WorldNode("_meta_World")
    node.set_properties({"capacity": 8})
    node._do_finalize()
    assert node.world_id == 0 and added(before) == []
    assert worlds.get(other.world_id, other.epoch).world is other.world
    other._do_finalize()


def test_init_and_set_properties_of_a_node_that_is_not_active_leave_the_table_as_it_is():
    before = worlds.ids()
    node = WorldNode("w")
    assert added(before) == []
    node.set_properties({"resources": "other.json"})
    assert added(before) == []
    epoch = node.epoch
    node.set_properties({"capacity": 8})  # builds the world again: still not in the table
    assert node.epoch != epoch and node.world.capacity == 8
    assert added(before) == [] and node.world_id == 0


def test_replacing_a_definition_leaves_no_old_world():
    # the engine's order: the new node's __init__ and set_properties while the old one runs,
    # then the old node's finalize, then the new node's activate
    before = worlds.ids()
    old = WorldNode("World")
    old._do_activate()
    old_id, old_epoch = old.world_id, old.epoch
    gone = [weakref.ref(old.world), weakref.ref(worlds.get(old_id, old_epoch))]
    for _ in range(3):
        new = WorldNode("World")
        new.set_properties({"capacity": 16})
        assert added(before) == [old.world_id]  # only the old world so far
        assert worlds.get(old.world_id, old.epoch).world is old.world
        old._do_finalize()
        assert added(before) == []
        new._do_activate()
        assert added(before) == [new.world_id] and new.world_id != 0
        assert worlds.get(new.world_id, new.epoch).world is new.world
        gone += [weakref.ref(new.world), weakref.ref(worlds.get(new.world_id, new.epoch))]
        old = new
    assert worlds.get(old_id, old_epoch) is None
    old._do_finalize()
    del old, new
    gc.collect()
    assert [ref() for ref in gone] == [None] * len(gone)  # no world and no entry is left
    assert added(before) == []


def test_a_world_built_again_while_active_keeps_its_number_and_changes_its_epoch():
    before = worlds.ids()
    node = WorldNode("w")
    node._do_activate()
    i, epoch, world = node.world_id, node.epoch, weakref.ref(node.world)
    node.set_properties({"capacity": 8})
    assert node.world_id == i and node.epoch != epoch
    assert worlds.get(i, epoch) is None  # a step of the run before finds nothing
    assert worlds.get(i, node.epoch).world is node.world and node.world.capacity == 8
    gc.collect()
    assert world() is None and added(before) == [i]
    node.set_properties({"resources": "other.json"})  # no rebuild: the same run
    assert worlds.get(i, node.epoch).world is node.world
    node._do_finalize()
    assert added(before) == []


def test_two_active_worlds_have_two_numbers():
    a, b = WorldNode("World"), WorldNode("World")
    a._do_activate()
    b._do_activate()
    assert a.world_id != b.world_id and 0 not in (a.world_id, b.world_id)
    assert worlds.get(a.world_id, a.epoch).world is a.world and worlds.get(b.world_id, b.epoch).world is b.world
    a._do_finalize()
    assert worlds.get(b.world_id, b.epoch).world is b.world  # the other one stays
    b._do_finalize()


def test_the_node_reads_its_world_through_properties():
    node = WorldNode("w")
    assert isinstance(node.world, World) and isinstance(node.ctx, Context) and isinstance(node.epoch, int)
    assert node.ctx.epoch == node.epoch
    for name in ("world", "ctx", "epoch", "world_id"):
        with pytest.raises(AttributeError):
            setattr(node, name, None)  # read only
