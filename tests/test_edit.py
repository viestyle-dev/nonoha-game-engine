"""The input ``edit`` and the output ``edited``: the eight ops of a bundle are rows of requests.OPS, applied at the head
of the next tick in order; each bundle gets one reply ``{seq, ok, ids, errors}``. Only the core types (schema.json)
are used, and the types a test registers itself."""

import json

import numpy as np
import pytest

from nonoha_game_engine.ecs import id_index
from nonoha_game_engine.world_node import WorldNode

TICK = [np.array([True])]


@pytest.fixture
def world():
    """``(node, edit)``: an active World (in the table of worlds) with no systems chained. ``edit(*bundles)`` sends
    the bundles (dicts, or a string as it is) in one batch, ticks once and gives the replies of that tick."""
    node = WorldNode("w")
    node.set_properties({"capacity": 8})
    node.activate()
    replies = []
    node.outputs["edited"].subscribe(1, lambda values: replies.extend(json.loads(str(s)) for s in values[0]))

    def edit(*bundles):
        texts = [b if isinstance(b, str) else json.dumps(b) for b in bundles]
        node.inputs["edit"].dispatch([np.array(texts, dtype=np.dtypes.StringDType())])
        replies.clear()
        node.inputs["tick"].dispatch(TICK)
        return list(replies)

    yield node, edit
    node.finalize()


def _row(eid):
    return int(id_index(eid))


def test_create_gives_refs_their_ids_and_a_parent_by_ref(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [
        {"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [1, 2, 3]}, "Renderable": {"kind": 2}}},
        {"op": "create", "ref": "b", "components": {"LocalTransform": {}}, "parent": "a"},
        {"op": "create"},  # no ref: made, not named in the reply
    ]})
    assert r["seq"] == 1 and r["ok"] is True and r["errors"] == [] and set(r["ids"]) == {"a", "b"}
    a, b = r["ids"]["a"], r["ids"]["b"]
    assert w.is_alive([a, b]).all() and w.count == 3
    assert w.col("LocalTransform", "pos")[_row(a)].tolist() == [1, 2, 3]
    assert w.col("LocalTransform", "rot")[_row(a)].tolist() == [0, 0, 0, 1]  # a field not named has its default
    assert w.col("Renderable", "kind")[_row(a)] == 2
    assert w.has("Parent")[_row(b)] and int(w.col("Parent", "parent")[_row(b)]) == a
    assert not w.has("Parent")[_row(a)]
    # a parent by ID, in a later bundle; a ref of another bundle is not known
    [r] = edit({"seq": 2, "ops": [{"op": "create", "ref": "c", "parent": b}, {"op": "create", "parent": "a"}]})
    assert r["ok"] is False and list(r["ids"]) == ["c"] and [e["op"] for e in r["errors"]] == [1]
    assert int(w.col("Parent", "parent")[_row(r["ids"]["c"])]) == b
    assert w.count == 4 and node.ctx.rejected_edits == 1  # the refused create made nothing
    # a full world drops the create and counts it as a dropped spawn, not as a refused edit
    [r] = edit({"seq": 3, "ops": [{"op": "create"}] * 5})
    assert w.count == 8 and node.ctx.dropped_spawns == 1 and node.ctx.rejected_edits == 1
    assert [e["op"] for e in r["errors"]] == [4]


def test_add_gives_the_defaults_to_the_fields_not_named(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [{"op": "create", "ref": "a"}, {"op": "create", "ref": "b"}]})
    a, b = r["ids"]["a"], r["ids"]["b"]
    [r] = edit({"seq": 2, "ops": [
        {"op": "add", "ids": [a, b], "type": "LocalTransform", "values": {"scale": [2, 2, 2]}},
        {"op": "add", "ids": a, "type": "Params"},  # one ID, no values
    ]})
    assert r["ok"] is True
    for e in (a, b):
        assert w.col("LocalTransform", "scale")[_row(e)].tolist() == [2, 2, 2]  # one value for every ID
        assert w.col("LocalTransform", "rot")[_row(e)].tolist() == [0, 0, 0, 1]  # the default of the schema
        assert w.col("LocalTransform", "pos")[_row(e)].tolist() == [0, 0, 0]  # no default: zeros
    assert w.has("Params")[_row(a)] and not w.has("Params")[_row(b)]
    assert w.col("Params", "values")[_row(a)].tolist() == [0, 0, 0, 0]
    # a field the type does not have, a value of another shape, a type the world does not have
    [r] = edit({"seq": 3, "ops": [
        {"op": "add", "ids": [b], "type": "Params", "values": {"nope": 1}},
        {"op": "add", "ids": [b], "type": "Params", "values": {"values": [1, 2]}},
        {"op": "add", "ids": [b], "type": "Nope"},
    ]})
    assert [e["op"] for e in r["errors"]] == [0, 1, 2] and not w.has("Params")[_row(b)]
    assert node.ctx.rejected_edits == 3


def test_set_writes_only_to_living_entities_that_have_the_type(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [
        {"op": "create", "ref": "with", "components": {"Params": {"values": [1, 1, 1, 1]}}},
        {"op": "create", "ref": "without"},
        {"op": "create", "ref": "gone", "components": {"Params": {}}},
    ]})
    ids = r["ids"]
    edit({"seq": 2, "ops": [{"op": "destroy", "ids": [ids["gone"]]}]})
    [r] = edit({"seq": 3, "ops": [{"op": "create", "ref": "new", "components": {"Params": {}}}]})
    new = r["ids"]["new"]
    assert _row(new) == _row(ids["gone"])  # the row is used again, at the next version
    [r] = edit({"seq": 4, "ops": [
        {"op": "set", "ids": [ids["with"], ids["without"], ids["gone"]], "type": "Params", "values": {"values": [5, 6, 7, 8]}},
    ]})
    assert r["ok"] is True
    assert w.col("Params", "values")[_row(ids["with"])].tolist() == [5, 6, 7, 8]
    assert not w.has("Params")[_row(ids["without"])]  # set does not add the type
    assert w.col("Params", "values")[_row(new)].tolist() == [0, 0, 0, 0]  # the stale ID did not write the new one
    # a field not named is left as it is
    edit({"seq": 5, "ops": [{"op": "add", "ids": [new], "type": "LocalTransform", "values": {"pos": [1, 2, 3]}}]})
    edit({"seq": 6, "ops": [{"op": "set", "ids": [new], "type": "LocalTransform", "values": {"scale": [3, 3, 3]}}]})
    assert w.col("LocalTransform", "pos")[_row(new)].tolist() == [1, 2, 3]
    assert w.col("LocalTransform", "scale")[_row(new)].tolist() == [3, 3, 3]


def test_remove_takes_the_type_off_only(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [
        {"op": "create", "ref": "a", "components": {"Params": {"values": [1, 2, 3, 4]}, "Renderable": {}}},
        {"op": "remove", "ids": "a", "type": "Params"},  # a ref made in the same bundle
    ]})
    a = r["ids"]["a"]
    assert r["ok"] is True and w.is_alive([a])[0]
    assert not w.has("Params")[_row(a)] and w.has("Renderable")[_row(a)]
    [r] = edit({"seq": 2, "ops": [{"op": "remove", "ids": [a], "type": "Params"}, {"op": "remove", "ids": [a], "type": "Nope"}]})
    assert [e["op"] for e in r["errors"]] == [1]  # removing a type it does not have is not an error; an unknown type is


def test_destroy_passes_over_dead_and_stale_ids(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [{"op": "create", "ref": "a"}, {"op": "create", "ref": "b"}]})
    a, b = r["ids"]["a"], r["ids"]["b"]
    [r] = edit({"seq": 2, "ops": [{"op": "destroy", "ids": [a]}, {"op": "destroy", "ids": [a]}]})  # the second: dead
    assert r["ok"] is True and w.count == 1
    [r] = edit({"seq": 3, "ops": [{"op": "create", "ref": "c"}]})
    c = r["ids"]["c"]
    assert _row(c) == _row(a) and c != a
    [r] = edit({"seq": 4, "ops": [{"op": "destroy", "ids": [a, 0x00300007]}]})  # stale, and a row never used
    assert r["ok"] is True and w.is_alive([b, c]).all() and w.count == 2
    [r] = edit({"seq": 5, "ops": [{"op": "destroy", "ids": [b, "nope"]}, {"op": "destroy"}, {"op": "destroy", "ids": [-1]}]})
    assert [e["op"] for e in r["errors"]] == [0, 1, 2] and w.is_alive([b])[0]  # an unknown ref refuses the whole op


def test_register_needs_fields(world):
    node, edit = world
    w = node.world
    rev = w.schema_rev
    [r] = edit({"seq": 1, "ops": [
        {"op": "register", "name": "Health", "spec": {"public": True}},  # no fields
        {"op": "register", "name": "Health", "spec": {"fields": {"hp": {"dtype": "f32", "default": 10}}}},
        {"op": "register", "name": "Health", "spec": {"fields": {"hp": {"dtype": "float32", "default": 10}}}},  # same
        {"op": "register", "name": "Health", "spec": {"fields": {"hp": {"dtype": "u8"}}}},  # another form
        {"op": "register", "name": "Tag", "spec": {"fields": {}}},
        {"op": "register", "name": "Text", "spec": {"fields": {"s": {"dtype": "str"}}}},  # not a number
        {"op": "create", "ref": "a", "components": {"Health": {}, "Tag": {}}},
    ]})
    assert [e["op"] for e in r["errors"]] == [0, 3, 5] and node.ctx.rejected_edits == 3
    assert w.schema_rev == rev + 2 and "Text" not in w.types
    a = r["ids"]["a"]
    assert w.col("Health", "hp")[_row(a)] == 10 and w.has("Tag")[_row(a)]


def test_a_bundle_that_is_not_json_or_not_a_bundle_gets_an_error_reply(world):
    node, edit = world
    w = node.world
    replies = edit("{not json", {"seq": 2}, ["ops"], {"seq": 4, "ops": [{"op": "spawn"}, {"op": "nope"}, 7, {"op": "create"}]})
    assert [r["seq"] for r in replies] == [None, 2, None, 4]  # one reply each, in order
    for r in replies[:3]:
        assert r["ok"] is False and r["ids"] == {} and [e["op"] for e in r["errors"]] == [None]
    assert [e["op"] for e in replies[3]["errors"]] == [0, 1, 2]  # a port's row is not an op of a bundle
    assert w.count == 1 and node.ctx.rejected_edits == 6
    node.inputs["tick"].dispatch(TICK)
    assert node.ctx.rejected_edits == 6  # counted once
    assert edit() == []  # an empty batch: no reply


def test_a_parent_that_would_make_a_loop_is_refused(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [
        {"op": "create", "ref": "a"},
        {"op": "create", "ref": "b", "parent": "a"},
        {"op": "create", "ref": "c", "parent": "b"},
        {"op": "create", "ref": "d"},
        {"op": "parent", "ids": ["a"], "parent": "a"},  # itself
        {"op": "parent", "ids": ["a"], "parent": "c"},  # a -> c -> b -> a
        {"op": "parent", "ids": ["d", "a"], "parent": "c"},  # one of the IDs is above the parent
        {"op": "parent", "ids": ["d"], "parent": "c"},  # fine
        {"op": "create", "ref": "e", "parent": 0x00300007},  # a stale parent
    ]})
    assert [e["op"] for e in r["errors"]] == [4, 5, 6, 8] and node.ctx.rejected_edits == 4
    ids = r["ids"]
    assert "e" not in ids and w.count == 4
    assert not w.has("Parent")[_row(ids["a"])]  # the refused ops changed nothing
    assert int(w.col("Parent", "parent")[_row(ids["d"])]) == ids["c"]
    [r] = edit({"seq": 2, "ops": [{"op": "parent", "ids": [ids["b"]], "parent": None}, {"op": "parent", "ids": [ids["b"]]}]})
    assert [e["op"] for e in r["errors"]] == [1]  # null takes the parent off; no 'parent' is an error
    assert not w.has("Parent")[_row(ids["b"])]
    [r] = edit({"seq": 3, "ops": [{"op": "parent", "ids": [ids["a"]], "parent": ids["c"]}]})  # no loop now
    assert r["ok"] is True and int(w.col("Parent", "parent")[_row(ids["a"])]) == ids["c"]


def test_name_gives_living_entities_a_name_and_a_row_used_again_starts_without_one(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [
        {"op": "create", "ref": "a"}, {"op": "create", "ref": "b"},
        {"op": "name", "ids": ["a", "b"], "name": "x"},  # refs of the same bundle; one name for every ID
        {"op": "name", "ids": "b", "name": "y"},  # named again
    ]})
    a, b = r["ids"]["a"], r["ids"]["b"]
    assert r["ok"] is True and w.names == {_row(a): "x", _row(b): "y"}
    [r] = edit({"seq": 2, "ops": [{"op": "name", "ids": [b], "name": None}, {"op": "destroy", "ids": [a]}]})
    assert r["ok"] is True and w.names == {}  # null takes it off; destroy takes it off with the row
    [r] = edit({"seq": 3, "ops": [{"op": "create", "ref": "c"}, {"op": "name", "ids": [a], "name": "old"}]})
    c = r["ids"]["c"]
    assert _row(c) == _row(a) and r["ok"] is True  # a stale ID is passed over, as destroy does
    assert w.names == {}
    # the systems' way (World.destroy, as LifetimeSystem and the orphans use it) takes the name off too
    edit({"seq": 4, "ops": [{"op": "name", "ids": [c], "name": "c"}]})
    w.destroy([c])
    assert w.names == {} and node.ctx.rejected_edits == 0


def test_a_name_that_is_not_a_string_or_is_empty_is_refused(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [{"op": "create", "ref": "a"}, {"op": "name", "ids": "a", "name": "keep"}]})
    a = r["ids"]["a"]
    [r] = edit({"seq": 2, "ops": [
        {"op": "name", "ids": [a], "name": ""},
        {"op": "name", "ids": [a], "name": 3},
        {"op": "name", "ids": [a]},  # no name
        {"op": "name", "name": "z"},  # no ids
        {"op": "name", "ids": ["nope"], "name": "z"},  # a ref not in this bundle
    ]})
    assert r["ok"] is False and [e["op"] for e in r["errors"]] == [0, 1, 2, 3, 4]
    assert node.ctx.rejected_edits == 5 and w.names == {_row(a): "keep"}


# -- the World's history: each bundle is kept as its inverse; the op undo applies the newest (requests: the rows' undo) --

def _pos(w, e):
    return w.col("LocalTransform", "pos")[_row(e)].tolist()


def test_undo_of_set_gives_each_entity_its_value_before_and_add_and_remove_are_undone(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [
        {"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [1, 2, 3], "scale": [2, 2, 2]}}},
        {"op": "create", "ref": "b", "components": {"LocalTransform": {"pos": [4, 5, 6]}}},
    ]})
    a, b = r["ids"]["a"], r["ids"]["b"]
    [r] = edit({"seq": 2, "ops": [{"op": "set", "ids": [a, b], "type": "LocalTransform", "values": {"pos": [9, 9, 9]}}]})
    assert _pos(w, a) == _pos(w, b) == [9, 9, 9] and len(node.ctx.history) == 2
    [r] = edit({"seq": 3, "ops": [{"op": "undo"}]})
    assert r["ok"] is True and r["undone"] == 2  # one bundle of the inverse; the reply names the seq undone
    assert _pos(w, a) == [1, 2, 3] and _pos(w, b) == [4, 5, 6]  # each its own value before (one op per entity)
    assert w.col("LocalTransform", "scale")[_row(a)].tolist() == [2, 2, 2]  # a field not set is not touched
    assert len(node.ctx.history) == 1  # applying the inverse kept nothing new
    # add: one that held the type gets its values back, one that did not loses it; remove: added back with its values
    edit({"seq": 4, "ops": [{"op": "add", "ids": [a], "type": "Params", "values": {"values": [1, 2, 3, 4]}}]})
    edit({"seq": 5, "ops": [
        {"op": "add", "ids": [a, b], "type": "Params"},  # a's Params are set to the default; b gets Params
        {"op": "remove", "ids": [a], "type": "LocalTransform"},
    ]})
    assert not w.has("LocalTransform")[_row(a)] and w.has("Params")[_row(b)]
    [r] = edit({"seq": 6, "ops": [{"op": "undo"}]})
    assert r["undone"] == 5 and w.has("LocalTransform")[_row(a)] and _pos(w, a) == [1, 2, 3]
    assert w.col("Params", "values")[_row(a)].tolist() == [1, 2, 3, 4] and not w.has("Params")[_row(b)]
    # depth: the oldest goes first
    edit(*[{"seq": 10 + i, "ops": [{"op": "set", "ids": [a], "type": "LocalTransform", "values": {"pos": [i, 0, 0]}}]}
           for i in range(101)])
    assert len(node.ctx.history) == 100 == node.ctx.history.depth
    assert node.ctx.history.stacks[""]["undo"][0].seq == 11 and node.ctx.rejected_edits == 0


def test_undo_of_create_destroys_what_it_made_and_undo_with_nothing_kept_is_refused(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [
        {"op": "create", "ref": "a", "components": {"LocalTransform": {}}},
        {"op": "create", "parent": "a"},  # no ref: undone all the same
    ]})
    assert w.count == 2
    [r] = edit({"seq": 2, "ops": [{"op": "undo"}]})
    assert r["ok"] is True and r["undone"] == 1 and w.count == 0
    [r] = edit({"seq": 3, "ops": [{"op": "undo"}]})
    assert r["ok"] is False and [e["op"] for e in r["errors"]] == [0] and "undone" not in r
    assert node.ctx.rejected_edits == 1


def test_undo_of_name_and_parent_gives_back_the_name_and_the_parent_before(world):
    node, edit = world
    w = node.world
    [r] = edit({"seq": 1, "ops": [{"op": "create", "ref": k} for k in "abc"]})
    a, b, c = (r["ids"][k] for k in "abc")
    edit({"seq": 2, "ops": [{"op": "name", "ids": [a], "name": "x"}, {"op": "parent", "ids": [b], "parent": a}]})
    edit({"seq": 3, "ops": [
        {"op": "name", "ids": [a, b], "name": "y"},
        {"op": "parent", "ids": [b, c], "parent": a},
        {"op": "parent", "ids": [b], "parent": c},
    ]})
    assert w.names == {_row(a): "y", _row(b): "y"} and int(w.col("Parent", "parent")[_row(b)]) == c
    [r] = edit({"seq": 4, "ops": [{"op": "undo"}]})
    assert r["undone"] == 3 and w.names == {_row(a): "x"}  # b had no name: it is taken off
    assert int(w.col("Parent", "parent")[_row(b)]) == a and not w.has("Parent")[_row(c)]
    [r] = edit({"seq": 5, "ops": [{"op": "undo"}]})
    assert r["undone"] == 2 and w.names == {} and not w.has("Parent")[_row(b)]
    assert node.ctx.rejected_edits == 0


def test_the_ops_that_empty_the_history_and_save_that_is_not_kept(world, tmp_path):
    node, edit = world
    node.ctx.data_dir = tmp_path
    [r] = edit({"seq": 1, "ops": [{"op": "create", "ref": "a"}]})
    a = r["ids"]["a"]
    edit({"seq": 2, "ops": [{"op": "save", "path": "s.scene.json"}]})
    assert len(node.ctx.history) == 1  # save is not kept
    emptying = [
        {"op": "destroy", "ids": []},
        {"op": "load", "path": "s.scene.json"},
        {"op": "reload"},
        {"op": "register", "name": "Extra", "spec": {"fields": {}}},
        {"op": "mode", "mode": "edit"},  # a world that began running stops where it is
    ]
    for k, op in enumerate(emptying):  # one function: a count of params would change pytest's count
        edit({"seq": 10 + k, "ops": [{"op": "name", "ids": [a], "name": f"n{k}"}]})
        assert len(node.ctx.history) >= 1
        [r] = edit({"seq": 20 + k, "ops": [{"op": "name", "ids": [a], "name": "kept no more"}, op]})
        assert r["ok"] is True, (op, r)
        assert len(node.ctx.history) == 0, op  # the ops of the bundle before it go too
        [r] = edit({"seq": 30 + k, "ops": [{"op": "undo"}]})
        assert r["ok"] is False and "undone" not in r, op
    assert node.ctx.rejected_edits == len(emptying)


def test_a_world_built_again_has_an_empty_history(world):
    node, edit = world
    edit({"seq": 1, "ops": [{"op": "create"}]})
    old = node.epoch
    assert len(node.ctx.history) == 1
    node.set_properties({"capacity": 16})  # builds the world again (a new world and ctx)
    assert node.epoch != old and len(node.ctx.history) == 0
    [r] = edit({"seq": 2, "ops": [{"op": "undo"}]})
    assert r["ok"] is False and "undone" not in r


# -- the history of each by (a key of the bundle: the page that sent it), redo, and a change of another by --

def _set(e, x, by, seq):
    return {"seq": seq, "by": by, "ops": [{"op": "set", "ids": [e], "type": "LocalTransform", "values": {"pos": [x, 0, 0]}}]}


def _made(edit, *refs):
    [r] = edit({"seq": 0, "by": "setup", "ops": [{"op": "create", "ref": k, "components": {"LocalTransform": {}}}
                                                for k in refs]})
    return [r["ids"][k] for k in refs]


def test_each_by_has_its_own_history_and_a_bundle_with_no_by_has_the_shared_one(world):
    node, edit = world
    w = node.world
    a, b = _made(edit, "a", "b")
    edit(_set(a, 1, "p", 1), _set(b, 2, "q", 2), {"seq": 3, "ops": [{"op": "name", "ids": [a], "name": "n"}]})
    [r] = edit({"seq": 4, "by": "p", "ops": [{"op": "undo"}]})  # p's newest is its own (seq 1), not q's (seq 2)
    assert r["ok"] is True and r["undone"] == 1 and _pos(w, a) == [0, 0, 0] and _pos(w, b) == [2, 0, 0]
    [r] = edit({"seq": 5, "ops": [{"op": "undo"}]})  # no by: the shared mark's (seq 3)
    assert r["undone"] == 3 and w.names == {} and _pos(w, b) == [2, 0, 0]
    [r] = edit({"seq": 6, "by": "p", "ops": [{"op": "undo"}]})
    assert r["ok"] is False and "undone" not in r
    assert {k: node.ctx.history.counts(k)["undo"] for k in ("setup", "p", "q", "")} == {"setup": 1, "p": 0, "q": 1, "": 0}
    [r] = edit({"seq": 7, "by": 3, "ops": [{"op": "undo"}]})  # by is a string
    assert r["ok"] is False and r["errors"][0]["op"] is None
    assert node.ctx.rejected_edits == 2


def test_undo_drops_an_item_another_by_changed_the_same_after_and_undoes_the_one_below(world):
    node, edit = world
    w = node.world
    a, b = _made(edit, "a", "b")
    edit(_set(b, 5, "p", 1), _set(a, 1, "p", 2), _set(a, 2, "q", 3))  # q changed a's pos after p's seq 2
    [r] = edit({"seq": 4, "by": "p", "ops": [{"op": "undo"}]})  # seq 2 is dropped, seq 1 undone in the same bundle
    assert r["ok"] is True and r["skipped"] == [2] and r["undone"] == 1 and r["errors"] == []
    assert _pos(w, a) == [2, 0, 0] and _pos(w, b) == [0, 0, 0] and r["undo"] == 0 and r["redo"] == 1
    [r] = edit({"seq": 5, "by": "p", "ops": [{"op": "undo"}]})
    assert r["ok"] is False and r["skipped"] == [] and r["errors"] == [{"op": 0, "error": "undo: there is nothing to undo"}]
    # another field, the name or another entity is not the same place
    edit({"seq": 6, "by": "q", "ops": [{"op": "set", "ids": [a], "type": "LocalTransform", "values": {"scale": [3, 3, 3]}},
                                      {"op": "name", "ids": [b], "name": "x"}]})
    [r] = edit({"seq": 7, "by": "q", "ops": [{"op": "undo"}]})
    assert r["undone"] == 6 and r["skipped"] == [] and r["undo"] == 1  # q's own changes are not another's
    [r] = edit({"seq": 8, "by": "q", "ops": [{"op": "undo"}]})
    assert r["undone"] == 3 and _pos(w, a) == [1, 0, 0]  # back to what was there before q (p's dropped value)
    # the name and the parent; a create undone while another by set its entity
    edit({"seq": 9, "by": "p", "ops": [{"op": "name", "ids": [b], "name": "y"}, {"op": "parent", "ids": [b], "parent": a}]})
    edit({"seq": 10, "by": "q", "ops": [{"op": "parent", "ids": [b], "parent": None}]})
    [r] = edit({"seq": 11, "by": "p", "ops": [{"op": "undo"}]})
    assert r["ok"] is False and r["skipped"] == [9] and w.names[_row(b)] == "y" and r["undo"] == 0
    [r] = edit({"seq": 12, "by": "setup", "ops": [{"op": "undo"}]})  # the create: q and p changed a and b after it
    assert r["ok"] is False and r["skipped"] == [0] and w.count == 2 and r["undo"] == 0 and r["redo"] == 0
    assert node.ctx.rejected_edits == 3


def test_a_dropped_item_goes_on_neither_stack(world):
    node, edit = world
    w = node.world
    [a] = _made(edit, "a")
    edit(_set(a, 1, "p", 1), _set(a, 2, "q", 2))
    [r] = edit({"seq": 3, "by": "p", "ops": [{"op": "undo"}]})
    assert r["skipped"] == [1] and (r["undo"], r["redo"]) == (0, 0) and _pos(w, a) == [2, 0, 0]
    [r] = edit({"seq": 4, "by": "p", "ops": [{"op": "redo"}]})  # the dropped undo is not on redo
    assert r["ok"] is False and r["skipped"] == [] and "redone" not in r and _pos(w, a) == [2, 0, 0]
    # a redo dropped on the way does not go back on undo either
    edit(_set(a, 3, "p", 5))
    edit({"seq": 6, "by": "p", "ops": [{"op": "undo"}]})
    edit(_set(a, 4, "q", 7))
    [r] = edit({"seq": 8, "by": "p", "ops": [{"op": "redo"}]})
    assert r["ok"] is False and r["skipped"] == [5] and (r["undo"], r["redo"]) == (0, 0) and _pos(w, a) == [4, 0, 0]
    assert node.ctx.history.counts("p") == {"undo": 0, "redo": 0}


def test_redo_applies_again_what_undo_took_back(world):
    node, edit = world
    w = node.world
    [a] = _made(edit, "a")
    edit(_set(a, 1, "p", 1), {"seq": 2, "by": "p", "ops": [{"op": "name", "ids": [a], "name": "n"}]})
    edit({"seq": 3, "by": "p", "ops": [{"op": "undo"}]}, {"seq": 4, "by": "p", "ops": [{"op": "undo"}]})
    assert w.names == {} and _pos(w, a) == [0, 0, 0]
    [r] = edit({"seq": 5, "by": "p", "ops": [{"op": "redo"}]})
    assert r["ok"] is True and r["redone"] == 1 and _pos(w, a) == [1, 0, 0] and w.names == {}
    [r] = edit({"seq": 6, "by": "p", "ops": [{"op": "redo"}]})
    assert r["redone"] == 2 and w.names == {_row(a): "n"}
    [r] = edit({"seq": 7, "by": "p", "ops": [{"op": "undo"}]})  # what redo applied is undone again
    assert r["undone"] == 2 and w.names == {}
    # another by changed the same after the undo: the redo is dropped (skipped) and nothing is left to redo
    edit({"seq": 8, "by": "q", "ops": [{"op": "name", "ids": [a], "name": "z"}]})
    [r] = edit({"seq": 9, "by": "p", "ops": [{"op": "redo"}]})
    assert r["ok"] is False and r["skipped"] == [2] and w.names == {_row(a): "z"} and r["redo"] == 0
    # an undo of a create cannot be redone (the ID is gone): there is nothing to redo
    [r] = edit({"seq": 10, "by": "r", "ops": [{"op": "create", "ref": "c"}]})
    [r] = edit({"seq": 11, "by": "r", "ops": [{"op": "undo"}]})
    assert r["undone"] == 10 and r["redo"] == 0 and w.count == 1
    r12, r13 = edit({"seq": 12, "by": "p", "ops": [{"op": "redo"}]}, {"seq": 13, "by": "r", "ops": [{"op": "redo"}]})
    assert r12["ok"] is False and r13["ok"] is False and node.ctx.rejected_edits == 3


def test_a_new_bundle_of_the_same_by_empties_its_redo_and_undo_and_redo_do_not(world):
    node, edit = world
    a, b = _made(edit, "a", "b")
    edit(_set(a, 1, "p", 1), _set(a, 2, "p", 2), _set(b, 3, "q", 3))
    edit({"seq": 4, "by": "q", "ops": [{"op": "undo"}]})
    edit({"seq": 5, "by": "p", "ops": [{"op": "undo"}]}, {"seq": 6, "by": "p", "ops": [{"op": "undo"}]})
    [r] = edit({"seq": 7, "by": "p", "ops": [{"op": "redo"}]})  # redo is not a new bundle: one is left
    assert r["redone"] == 1 and r["redo"] == 1
    [r] = edit({"seq": 8, "by": "p", "ops": [{"op": "save", "path": "x.txt"}]})  # refused, changes nothing: it stays
    assert r["redo"] == 1
    [r] = edit(_set(a, 4, "p", 9))
    assert r["undo"] == 2 and r["redo"] == 0
    assert node.ctx.history.counts("q") == {"undo": 0, "redo": 1}  # another by's redo stays
    [r] = edit({"seq": 10, "by": "p", "ops": [{"op": "redo"}]})
    assert r["ok"] is False and node.ctx.rejected_edits == 2


def test_each_reply_has_the_counts_of_its_by_and_every_by_is_emptied_together(world):
    node, edit = world
    [a] = _made(edit, "a")
    replies = edit(_set(a, 1, "p", 1), _set(a, 2, "p", 2), _set(a, 3, "q", 3),
                   {"seq": 4, "by": "q", "ops": [{"op": "undo"}]}, {"seq": 5, "ops": [{"op": "redo"}]})
    assert [(r["seq"], r["undo"], r["redo"]) for r in replies] == [(1, 1, 0), (2, 2, 0), (3, 1, 0), (4, 0, 1), (5, 0, 0)]
    [r] = edit({"seq": 6, "by": "q", "ops": [{"op": "destroy", "ids": []}]})  # empties p's and q's
    assert (r["undo"], r["redo"]) == (0, 0) and len(node.ctx.history) == 0
    assert node.ctx.history.counts("p") == {"undo": 0, "redo": 0}
    assert node.ctx.rejected_edits == 1  # seq 5: nothing to redo


# -- two bys change one entity in turns (six cases): how many of the undos drop items --

def _undos(edit, by, n):
    """``((undone, dropped, empty), replies)`` of ``n`` undos of ``by``: the replies that undid an item, that dropped
    some (``skipped`` not empty), and that found nothing (left) to undo."""
    rs = [edit({"seq": f"{by}-u{k}", "by": by, "ops": [{"op": "undo"}]})[0] for k in range(n)]
    return (sum("undone" in r for r in rs), sum(bool(r["skipped"]) for r in rs),
            sum(r["errors"] == [{"op": 0, "error": "undo: there is nothing to undo"}] for r in rs)), rs


def _pos_of(a, x, field="pos"):
    return {"op": "set", "ids": [a], "type": "LocalTransform", "values": {field: [x, x, x]}}


@pytest.mark.parametrize("case, expected", [
    ("same field in turns, p undoes", (0, 1, 5)),  # every p item is under a later q one: the first undo drops all
    ("q once after p's first, p undoes", (4, 1, 1)),
    ("other fields, p undoes", (5, 0, 0)),
    ("q names the entity, p undoes", (5, 0, 0)),
    ("same field, p undoes at once", (5, 0, 0)),
    ("same field in turns, q undoes", (1, 1, 4)),  # q's newest goes back; the four under it are under p's
])
def test_two_bys_change_one_entity_in_turns(world, case, expected):
    node, edit = world
    [a] = _made(edit, "a")
    n = 5
    seqs = iter(range(1, 1000))

    def send(by, *ops):
        return edit({"seq": next(seqs), "by": by, "ops": list(ops)})[0]

    if case == "same field, p undoes at once":
        got = [0, 0, 0]
        for i in range(n):
            send("p", _pos_of(a, i))
            r = send("p", {"op": "undo"})
            got = [got[0] + ("undone" in r), got[1] + bool(r["skipped"]), got[2]]
            send("q", _pos_of(a, 100 + i))
        assert tuple(got) == expected
        return
    if case == "q once after p's first, p undoes":
        send("p", _pos_of(a, 0))
        send("q", _pos_of(a, 100))
        for i in range(1, n):
            send("p", _pos_of(a, i))
    else:
        q = {"other fields, p undoes": lambda i: _pos_of(a, 1 + i, "scale"),
             "q names the entity, p undoes": lambda i: {"op": "name", "ids": [a], "name": f"n{i}"}}.get(
            case, lambda i: _pos_of(a, 100 + i))
        for i in range(n):
            send("p", _pos_of(a, i))
            send("q", q(i))
    by = "q" if case.endswith("q undoes") else "p"
    got, rs = _undos(edit, by, n)
    assert got == expected
    assert all(r["ok"] is ("undone" in r) for r in rs)  # ok: an item was undone (a drop alone is not)
    if case == "same field in turns, p undoes":  # the one that drops names every p item, newest first
        assert rs[0]["skipped"] == [9, 7, 5, 3, 1] and (rs[0]["undo"], rs[0]["redo"]) == (0, 0)
