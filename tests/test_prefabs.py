"""The prefab table (requests.NamedFiles, ctx.prefabs) and spawn by name: a name is read from the data folder
(prefabs/<name>.prefab.json) once, and the spawner makes the request's entity the prefab's root (scene.instantiate)."""

import numpy as np
import pytest

from chain import Folder, make_chain, names
from nonoha_game_engine import datafiles, scene

TICK = [np.array([True])]
ROOT = {"LocalTransform": {"pos": [0, 1, 0]}, "Renderable": {"kind": 1}, "Params": {"values": [0, 0, 0, 0]}}
LEAF = {"format": 1, "entities": [{"id": 1, "components": ROOT},
                                  {"id": 2, "parent": 1, "components": {"LocalTransform": {"pos": [1, 0, 0]}}}]}


class Run:
    """A chain whose World has the data folder ``folder``, with prefab files in it."""

    def __init__(self, folder, docs: dict):
        for path, doc in docs.items():
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            datafiles.write_json(target, doc)
        self.chain = make_chain()
        self.node = self.chain.world
        self.chain.graph.set_persist(Folder(folder))
        self.node.activate()  # the World reads the data folder again

    def spawn(self, *prefabs, pos=(0.0, 0.0, 0.0), params=(1, 2, 3, 4)):
        n = len(prefabs)
        self.node.inputs["spawn"].dispatch([names(prefabs), np.tile(np.array(pos, np.float32), (n, 1)),
                                            np.tile(np.array(params, np.float32), (n, 1))])

    def tick(self):
        self.node.inputs["tick"].dispatch(TICK)


@pytest.fixture
def run(tmp_path, request):
    def make(docs):
        r = Run(tmp_path, docs)
        request.addfinalizer(r.chain.close)
        return r
    return make


def parent_of(world, ids):
    return world.col("Parent", "parent")[world.indices(ids)]


def test_a_name_makes_its_prefab_and_the_root_is_the_requests_entity(run, monkeypatch):
    r = run({"prefabs/leaf.prefab.json": LEAF})
    seen = []
    real = scene.instantiate

    def spy(world, ctx, doc, **kw):
        asked = world.ids(world.view("SpawnRequest")).tolist()  # the entities of the requests, before they are dressed
        made = real(world, ctx, doc, **kw)
        seen.append((asked, kw["roots"].tolist(), made.roots.tolist()))
        return made
    monkeypatch.setattr(scene, "instantiate", spy)
    r.spawn("leaf", "leaf", pos=(5.0, 0.0, 0.0))
    r.tick()
    w = r.node.world
    assert len(seen) == 1 and seen[0][0] == seen[0][1] == seen[0][2]  # roots=: no row made for the roots
    roots = np.array(seen[0][2], dtype=np.uint32)
    assert w.count == 4 and r.node.ctx.dropped_spawns == 0
    assert w.col("LocalTransform", "pos")[w.indices(roots)].tolist() == [[5, 1, 0]] * 2  # the request's + the prefab's
    assert w.col("Params", "values")[w.indices(roots)].tolist() == [[1, 2, 3, 4]] * 2  # the request's
    assert w.col("Renderable", "kind")[w.indices(roots)].tolist() == [1, 1]
    kids = w.ids(w.view("Parent"))
    assert sorted(parent_of(w, kids).tolist()) == sorted(roots.tolist())


def test_a_name_not_in_the_data_folder_is_counted_in_dropped_spawns_and_makes_nothing(run):
    r = run({"prefabs/leaf.prefab.json": LEAF, "prefabs/two.prefab.json": {"format": 1, "entities": [{"id": 1},
                                                                                                    {"id": 2}]}})
    r.spawn("nope", "two", "../leaf", "leaf")  # not there, two roots, a path that goes up, and one known
    r.tick()
    assert r.node.ctx.dropped_spawns == 3 and r.node.world.count == 2  # only leaf (root and child)
    assert r.node.ctx.prefabs.number("leaf") == 0 and r.node.ctx.prefabs.number("nope") is None


def test_a_prefab_that_holds_a_prefab_is_spawned_whole(run):
    outer = {"format": 1, "entities": [
        {"id": 1, "components": ROOT},
        {"id": 2, "parent": 1, "prefab": "prefabs/leaf.prefab.json", "components": {"Renderable": {"kind": 7}}}]}
    r = run({"prefabs/leaf.prefab.json": LEAF, "prefabs/outer.prefab.json": outer})
    r.spawn("outer")
    r.tick()
    w = r.node.world
    assert w.count == 3 and r.node.ctx.dropped_spawns == 0  # outer's root, leaf's root (outer's child), leaf's child
    kids = w.ids(w.view("Parent"))
    kinds = dict(zip(kids.tolist(), w.col("Renderable", "kind")[w.indices(kids)].tolist()))
    inner = [k for k, kind in kinds.items() if kind == 7]
    assert len(inner) == 1  # the leaf's root, its kind written over by outer
    leaf_child = [k for k in kids.tolist() if k != inner[0]]
    assert parent_of(w, leaf_child).tolist() == inner


def test_a_file_is_read_once_per_name(run, monkeypatch):
    outer = {"format": 1, "entities": [{"id": 1, "components": ROOT},
                                       {"id": 2, "parent": 1, "prefab": "prefabs/leaf.prefab.json"}]}
    r = run({"prefabs/leaf.prefab.json": LEAF, "prefabs/outer.prefab.json": outer})
    reads = []
    real = datafiles.read_json
    monkeypatch.setattr(datafiles, "read_json", lambda path: (reads.append(path.name), real(path))[1])
    for _ in range(3):
        r.spawn("outer", "leaf", "nope")
        r.tick()
    assert sorted(reads) == ["leaf.prefab.json", "nope.prefab.json", "outer.prefab.json"]  # once each, a miss too
    assert r.node.ctx.dropped_spawns == 3 and r.node.world.count == 3 * (3 + 2)
