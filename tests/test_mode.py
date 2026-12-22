"""Editing and running: the op ``mode`` of ``edit`` and the World's property ``mode``.

While editing (``ctx.running`` false) the World does not send ``update``; ``late`` and ``publish`` go out. Going into
the run copies the world (``ctx.snapshot``, the doc ``save`` writes); going back builds the world again from the copy
(a ``requests.Rebuild``), with a new epoch, and that tick sends no step.
"""

import json

import numpy as np
import pytest

from chain import Folder, make_chain, names
from nonoha_game_engine import datafiles

TICK = [np.array([True])]
ROOT = {"LocalTransform": {"pos": [0, 1, 0]}, "Renderable": {"kind": 1}, "Params": {"values": [0, 0, 0, 0]}}
LEAF = {"format": 1, "entities": [{"id": 1, "components": ROOT}]}
DONE = {"Lifetime": {"until": 0.0}}  # what the update chain destroys at once (lifetime)


class Run:
    """A chain whose World has the data folder ``folder`` (a prefab in it), the World's ``mode`` as given, and what
    went out on each output."""

    def __init__(self, folder, mode=None):
        target = folder / "prefabs/leaf.prefab.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        datafiles.write_json(target, LEAF)
        self.chain = make_chain()
        self.node = self.chain.world
        if mode is not None:
            self.node.set_properties({"mode": mode})
        self.chain.graph.set_persist(Folder(folder))
        self.node.activate()  # the World reads the data folder again
        self.t = 0.0
        self.node._clock = lambda: self.t
        self.out = {name: [] for name in ("update", "late", "publish", "edited")}
        for name in ("update", "late", "publish"):
            self.node.outputs[name].subscribe(1, lambda v, name=name: self.out[name].append(np.ravel(v[0]).tolist()))
        self.node.outputs["edited"].subscribe(1, lambda v: self.out["edited"].extend(json.loads(str(s)) for s in v[0]))

    def tick(self):
        self.t += 0.1
        for seen in self.out.values():
            seen.clear()
        self.node.inputs["tick"].dispatch(TICK)
        return {name: list(seen) for name, seen in self.out.items()}

    def edit(self, *ops, seq=1):
        text = json.dumps({"seq": seq, "ops": list(ops)})
        self.node.inputs["edit"].dispatch([np.array([text], dtype=np.dtypes.StringDType())])
        return self.tick()

    def spawn(self, n=1):
        self.node.inputs["spawn"].dispatch([names(["leaf"] * n), np.zeros((n, 3), np.float32), np.ones((n, 4), np.float32)])


@pytest.fixture
def run(tmp_path, request):
    def make(mode=None):
        r = Run(tmp_path, mode)
        request.addfinalizer(r.chain.close)
        return r
    return make


def count(world):
    return len(world.ids(world.view("LocalTransform")))


def test_while_editing_the_update_chain_does_not_run(run):
    r = run("edit")
    out = r.edit({"op": "create", "ref": "a", "components": DONE})
    assert out["edited"][0]["ok"] and out["update"] == []
    eid = out["edited"][0]["ids"]["a"]
    for _ in range(3):
        assert r.tick()["update"] == []
    assert r.node.world.is_alive(np.uint32(eid))[0]  # lifetime (an update system) did not run
    out = r.edit({"op": "mode", "mode": "run"})
    assert len(out["update"]) == 1  # the same tick's update runs the systems
    assert not r.node.world.is_alive(np.uint32(eid))[0]


def test_while_editing_late_and_publish_go_out(run):
    r = run("edit")
    out = r.edit({"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [1, 2, 3]}}})
    assert out["update"] == [] and len(out["late"]) == 1 and len(out["publish"]) == 1
    eid = out["edited"][0]["ids"]["a"]
    row = r.node.world.indices(np.uint32(eid))
    out = r.edit({"op": "set", "ids": [eid], "type": "LocalTransform", "values": {"pos": [4, 5, 6]}}, seq=2)
    assert len(out["late"]) == 1 and len(out["publish"]) == 1
    # late's hierarchy derives LocalToWorld from LocalTransform while editing
    assert r.node.world.col("LocalToWorld", "pos")[row].ravel().tolist() == [4, 5, 6]
    assert r.chain.delivery.publisher.rev > 0


def test_entities_made_while_running_are_gone_when_it_stops(run):
    r = run("edit")
    r.edit({"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [1, 2, 3]}}},
           {"op": "name", "ids": "a", "name": "kept"})
    before = count(r.node.world)
    r.edit({"op": "mode", "mode": "run"}, seq=3)
    assert r.node.ctx.snapshot is not None and r.node.ctx.running
    r.spawn(4)
    r.tick()
    assert count(r.node.world) == before + 4
    r.edit({"op": "mode", "mode": "edit"}, seq=4)
    assert count(r.node.world) == before and not r.node.ctx.running and r.node.ctx.snapshot is None
    world = r.node.world
    rows = world.view("LocalTransform")
    assert world.col("LocalTransform", "pos")[rows].tolist() == [[1, 2, 3]]
    assert [world.names.get(int(i)) for i in rows] == ["kept"]  # the copy is the doc save writes: names too


def test_going_back_gives_a_new_epoch_in_the_reply_and_that_tick_sends_no_step(run):
    r = run()  # the property's default: running
    assert r.node.ctx.running
    r.edit({"op": "mode", "mode": "edit"})  # no copy (it began running): it stops where it is, no new world
    epoch = r.node.epoch
    assert not r.node.ctx.running
    r.edit({"op": "mode", "mode": "run"}, seq=2)
    assert r.node.epoch == epoch and r.node.ctx.snapshot is not None
    out = r.edit({"op": "mode", "mode": "edit"}, {"op": "reload"}, seq=3)
    assert r.node.epoch != epoch
    reply = out["edited"][0]
    assert reply["seq"] == 3 and reply["epoch"] == r.node.epoch
    assert reply["errors"] == [{"op": 1, "error": "an op after one that builds the world again goes in another bundle"}]
    assert out["update"] == out["late"] == out["publish"] == []
    nxt = r.tick()
    assert nxt["update"] == [] and len(nxt["late"]) == 1  # the new world edits
    assert nxt["late"][0][1:3] == [r.node.epoch, 1]  # its tick 1


def test_a_spawn_while_editing_is_dropped(run):
    r = run("edit")
    before = count(r.node.world)
    r.spawn(3)
    r.tick()
    assert r.node.ctx.dropped_spawns == 3 and count(r.node.world) == before
    r.edit({"op": "mode", "mode": "run"})
    r.spawn(2)
    r.tick()
    assert r.node.ctx.dropped_spawns == 3 and count(r.node.world) == before + 2


def test_the_property_mode_edit_starts_editing(run):
    r = run("edit")
    assert r.node.properties["mode"] == "edit" and not r.node.ctx.running and r.node.ctx.snapshot is None
    out = r.tick()
    assert out["update"] == [] and len(out["late"]) == 1 and len(out["publish"]) == 1
    with pytest.raises(ValueError):
        r.node.set_properties({"mode": "pause"})
    r.node.set_properties({"mode": "run"})  # an active world switches as the op does
    assert len(r.tick()["update"]) == 1 and r.node.ctx.running and r.node.ctx.snapshot is not None


def test_while_editing_a_query_and_write_on_late_run_and_those_on_update_do_not(run):
    """a ``Query``→computation→``Write`` placed on the late chain (after ``HierarchySystem``) writes while
    editing; the same chain placed on the update chain (after ``LifetimeSystem``) does not, until the run."""
    from nonoha_core.nodes.arithmetic_operation_nodes import AddNode
    from nonoha_core.nodes.trigonometric_nodes import SinNode
    from nonoha_game_engine.query import QueryNode
    from nonoha_game_engine.system_nodes import HierarchySystem, LifetimeSystem
    from nonoha_game_engine.write import WriteNode

    r = run("edit")
    out = r.edit({"op": "create", "ref": "a", "components": {
        "LocalTransform": {"pos": [0.1, 0.2, 0.3]}, "Params": {"values": [0.01, 0.02, 0.03, 0.04]}}})
    eid = out["edited"][0]["ids"]["a"]
    row = r.node.world.indices(np.uint32(eid))
    g = r.chain.graph

    def chained(prefix, after, field, port_type):
        """``after.step`` -> Query(field) -> Add(sin(v), v) -> Write(field): v + sin(v), once per step."""
        q, sin, add, w = QueryNode(f"{prefix}q"), SinNode(f"{prefix}sin"), AddNode(f"{prefix}add"), WriteNode(f"{prefix}w")
        q.set_properties({"fields": field})
        sin.set_properties({"in_type": port_type})
        add.set_properties({"in_types": f"{port_type},{port_type}"})
        add.inputs["values"].dispatch_flags[1] = True  # the sum goes out when its second value comes
        w.set_properties({"fields": field})
        for node in (q, sin, add, w):
            g.add_node(node)
        port = field.replace(".", "_")
        g.connect_nodes(after, "step", q.name, "step")
        g.connect_nodes(q.name, port, sin.name, "in")
        g.connect_nodes(sin.name, "out", add.name, "values.0")
        g.connect_nodes(q.name, port, add.name, "values.1")
        g.connect_nodes(add.name, "value", w.name, port)
        g.connect_nodes(q.name, "ids", w.name, "ids")
        g.connect_nodes(q.name, "step", w.name, "step")
        return q, w

    hierarchy = next(n.name for n in r.chain.systems if type(n) is HierarchySystem)
    lifetime = next(n.name for n in r.chain.systems if type(n) is LifetimeSystem)
    late_q, late_w = chained("late_", hierarchy, "Params.values", "f32[4]")
    upd_q, upd_w = chained("upd_", lifetime, "LocalTransform.pos", "f32[3]")
    world = r.node.world

    def values():
        return (world.col("Params", "values")[row].ravel(), world.col("LocalTransform", "pos")[row].ravel())

    def step(v):
        v = np.asarray(v, np.float32)
        return v + np.sin(v)

    # connecting an edge replays the out port's last values (nonoha-core ``connect_nodes``), so the late chain may
    # already have written once from the last late step: each tick is compared with the values just before it
    for _ in range(2):
        params, pos = (v.copy() for v in values())
        out = r.tick()
        assert out["update"] == [] and len(out["late"]) == 1
        got_params, got_pos = values()
        assert np.allclose(got_params, step(params)) and not np.allclose(got_params, params)  # late wrote
        assert got_pos.tolist() == pos.tolist()  # update did not run
    assert late_w.errors == late_q.errors == upd_w.errors == upd_q.errors == 0
    params, pos = (v.copy() for v in values())
    out = r.edit({"op": "mode", "mode": "run"}, seq=2)  # the same tick runs update, then late
    assert len(out["update"]) == 1 and len(out["late"]) == 1
    world = r.node.world
    got_params, got_pos = values()
    assert np.allclose(got_params, step(params)) and np.allclose(got_pos, step(pos))
    assert not np.allclose(got_pos, pos)
    assert late_w.errors == upd_w.errors == 0


def test_a_load_replace_while_running_then_edit_goes_back_to_the_copy_before_the_run(run, tmp_path):
    """``load`` with ``replace`` while running builds a new world that keeps the run's copy
    (world_node.py ``_rebuild``: ``new.ctx.snapshot = self.ctx.snapshot if rebuild.running``); ``edit`` then builds the
    world again from that copy, not from the doc loaded."""
    datafiles.write_json(tmp_path / "scenes/other.scene.json", {"format": 1, "entities": [
        {"id": 1, "name": "loaded", "components": {"LocalTransform": {"pos": [9, 9, 9]}}},
        {"id": 2, "parent": 1, "components": {"LocalTransform": {"pos": [8, 8, 8]}}}]})
    r = run("edit")
    r.edit({"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [1, 2, 3]}}},
           {"op": "name", "ids": "a", "name": "kept"})
    before = count(r.node.world)
    r.edit({"op": "mode", "mode": "run"}, seq=2)
    copy = r.node.ctx.snapshot
    assert copy is not None and r.node.ctx.running
    epoch = r.node.epoch
    out = r.edit({"op": "load", "path": "scenes/other.scene.json", "replace": True}, seq=3)
    assert out["edited"][0]["ok"] and r.node.epoch != epoch
    world = r.node.world
    assert sorted(world.names.values()) == ["loaded"] and count(world) == 2
    assert r.node.ctx.running and r.node.ctx.snapshot is copy  # the new world still runs, with the old copy
    r.tick()
    out = r.edit({"op": "mode", "mode": "edit"}, seq=4)
    assert out["edited"][0]["ok"] and not r.node.ctx.running and r.node.ctx.snapshot is None
    world = r.node.world
    rows = world.view("LocalTransform")
    assert count(world) == before
    assert world.col("LocalTransform", "pos")[rows].tolist() == [[1, 2, 3]]
    assert [world.names.get(int(i)) for i in rows] == ["kept"]


def test_a_prefab_file_taken_away_while_running_does_not_keep_edit_from_going_back(run, tmp_path):
    """the copy taken when the run begins is spread out (``scene.to_doc(..., linked=False)``: no
    ``prefab``), so going back builds the world from it even when the prefab file is gone; the entity comes back with
    its values and no origin."""
    r = run("edit")
    out = r.edit({"op": "load", "path": "prefabs/leaf.prefab.json", "ref": "a"},
                 {"op": "set", "ids": "a", "type": "LocalTransform", "values": {"pos": [4, 5, 6]}})
    assert out["edited"][0]["ok"], out
    assert list(r.node.world.origins.values()) == ["prefabs/leaf.prefab.json"]
    r.edit({"op": "mode", "mode": "run"}, seq=2)
    copy = r.node.ctx.snapshot
    assert all("prefab" not in e and "overrides" not in e for e in copy["entities"])
    (tmp_path / "prefabs/leaf.prefab.json").unlink()
    r.tick()
    out = r.edit({"op": "mode", "mode": "edit"}, seq=3)
    assert out["edited"][0]["ok"] and "epoch" in out["edited"][0], out
    world = r.node.world
    assert not r.node.ctx.running and count(world) == 1
    rows = world.view("LocalTransform")
    assert world.col("LocalTransform", "pos")[rows].tolist() == [[4, 5, 6]]
    assert world.origins == {}
    assert r.node.ctx.rejected_edits == 0
