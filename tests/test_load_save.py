"""The ops ``load`` and ``save`` of ``edit``, the world built again (``requests.Rebuild``), and the property ``scene``.

The graph of ``make_chain`` has no ``persist``; the tests give it a made-up one that points at ``tmp_path``
(``Folder``, as in ``tests/test_datafiles.py``). The World reads the data folder at ``activate`` (``ctx.data_dir``), so
the tests call ``activate`` again after setting it.
"""

import json

import numpy as np
import pytest

from chain import make_chain
from nonoha_game_engine import requests
from nonoha_game_engine.ecs import id_index
from nonoha_game_engine.world_node import WorldNode
from test_datafiles import Folder

TICK = [np.array([True])]
TAG = {"persist": True, "fields": {"v": {"dtype": "float32", "shape": [2]}}}
SCENE = {"format": 1, "components": {"Tag": TAG}, "entities": [
    {"id": 1, "name": "root", "components": {"Tag": {"v": [1, 2]}}},
    {"id": 2, "name": "kid", "parent": 1, "components": {"Tag": {"v": [3, 4]}}},
]}


class Run:
    """A chain whose graph has the data folder ``folder`` (or none), a clock the test moves, and what went out."""

    def __init__(self, folder):
        self.chain = make_chain()
        self.node = self.chain.world
        if folder is not None:
            self.chain.graph.set_persist(Folder(folder))
            self.node.activate()  # the World reads the data folder again
        self.t = 0.0
        self.node._clock = lambda: self.t
        self.replies, self.steps, self.stats = [], [], []
        self.node.outputs["edited"].subscribe(1, lambda v: self.replies.extend(json.loads(str(s)) for s in v[0]))
        self.node.outputs["update"].subscribe(1, lambda v: self.steps.append(np.array(v[0]).tolist()))
        self.chain.delivery.outputs["stats"].subscribe(1, lambda v: self.stats.append(self.t))

    def send(self, *bundles):
        texts = [json.dumps(b) for b in bundles]
        self.node.inputs["edit"].dispatch([np.array(texts, dtype=np.dtypes.StringDType())])

    def tick(self, dt=0.1):
        """One tick; gives the replies of that tick."""
        self.t += dt
        self.replies.clear()
        self.node.inputs["tick"].dispatch(TICK)
        return list(self.replies)

    def edit(self, *ops, seq=1):
        self.send({"seq": seq, "ops": list(ops)})
        return self.tick()

    def name_of(self, eid):
        return self.node.world.names.get(int(id_index(eid)))


@pytest.fixture
def run(request, tmp_path):
    runs = []

    def make(folder=tmp_path):
        r = Run(folder)
        runs.append(r)
        return r
    request.addfinalizer(lambda: [r.chain.close() for r in runs])
    return make


def _write(tmp_path, path, doc):
    target = tmp_path / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc), encoding="utf-8")


def test_save_writes_the_persist_types_the_names_and_the_parents_of_the_world(run, tmp_path):
    r = run()
    [reply] = r.edit({"op": "register", "name": "Tag", "spec": TAG},
                     {"op": "create", "ref": "a", "components": {"Tag": {"v": [1, 2]}}},
                     {"op": "create", "ref": "b", "parent": "a", "components": {"Tag": {"v": [3, 4]}}},
                     {"op": "name", "ids": "a", "name": "root"},
                     {"op": "save", "path": "scenes/x.scene.json"})
    assert reply["ok"], reply
    doc = json.loads((tmp_path / "scenes/x.scene.json").read_text(encoding="utf-8"))
    assert doc["format"] == 1
    assert doc["components"] == {"Tag": r.node.world.types["Tag"].spec}  # the core types are not declared
    assert [(e["id"], e.get("name"), e.get("parent"), e["components"]["Tag"]["v"]) for e in doc["entities"]] == [
        (1, "root", None, [1.0, 2.0]), (2, None, 1, [3.0, 4.0])]
    assert not list((tmp_path / "scenes").glob(".*.tmp"))  # the temporary file was put in place


def test_a_load_that_adds_is_applied_at_the_next_tick_and_the_property_scene_is_loaded_at_activate(run, tmp_path):
    _write(tmp_path, "scenes/a.scene.json", SCENE)
    r = run()
    r.send({"seq": 7, "ops": [{"op": "load", "path": "scenes/a.scene.json", "ref": "s"}]})
    assert r.node.world.count == 0  # queued, not applied yet
    [reply] = r.tick()
    assert reply["ok"] and reply["seq"] == 7, reply
    assert set(reply["ids"]) == {"s", "@1", "@2"} and reply["ids"]["s"] == reply["ids"]["@1"]
    assert r.name_of(reply["ids"]["@1"]) == "root" and r.name_of(reply["ids"]["@2"]) == "kid"
    w = r.node.world
    assert w.col("Parent", "parent")[w.indices(np.array([reply["ids"]["@2"]], dtype=np.uint32))][0] == reply["ids"]["@1"]
    # under a parent (a ref of the same bundle)
    [reply] = r.edit({"op": "create", "ref": "p"}, {"op": "load", "path": "scenes/a.scene.json", "parent": "p"})
    assert reply["ok"], reply
    assert w.col("Parent", "parent")[w.indices(np.array([reply["ids"]["@1"]], dtype=np.uint32))][0] == reply["ids"]["p"]
    assert w.count == 5

    # the property scene: a World that becomes active queues its load (the reply has no seq)
    node = WorldNode("w2")
    r.chain.graph.add_node(node)
    node.set_properties({"scene": "scenes/a.scene.json"})
    got = []
    node.outputs["edited"].subscribe(1, lambda v: got.extend(json.loads(str(s)) for s in v[0]))
    node._do_activate()
    try:
        node.inputs["tick"].dispatch(TICK)
        assert [g["seq"] for g in got] == [None] and got[0]["ok"] and node.world.count == 2
        # capacity builds the world again, empty, and queues the scene in it
        node.set_properties({"capacity": 32})
        assert node.world.count == 0
        node.inputs["tick"].dispatch(TICK)
        assert node.world.count == 2 and node.world.capacity == 32
    finally:
        node._do_finalize()


def test_replace_builds_the_world_again_with_a_new_epoch_and_that_tick_sends_no_step(run, tmp_path):
    _write(tmp_path, "scenes/a.scene.json", SCENE)
    r = run()
    r.edit({"op": "create", "ref": "old"})
    r.tick(), r.tick()
    old_epoch, steps = r.node.epoch, len(r.steps)
    [reply] = r.edit({"op": "load", "path": "scenes/a.scene.json", "replace": True, "ref": "s"}, seq=9)
    assert reply["ok"] and reply["seq"] == 9, reply
    assert reply["epoch"] == r.node.epoch != old_epoch
    assert len(r.steps) == steps  # the tick that built the world again sent no step
    w = r.node.world
    assert w.count == 2 and w.is_alive(np.array([reply["ids"]["s"], reply["ids"]["@2"]], dtype=np.uint32)).all()
    assert r.node.ctx.tick == 0  # the next tick is the new world's first
    r.tick()
    assert r.steps[-1][0][:3] == [r.node.world_id, r.node.epoch, 1]  # number, epoch, tick 1

    # Delivery's stats: the window of the run left never goes out; the new run's first window opens at its tick 1
    r2 = run()
    for _ in range(4):  # the window opens after the first tick (t 0.3), then counts 0.6 .. 0.9
        r2.tick(0.3)
    assert r2.stats == [] and r2.chain.delivery.publisher._win_start is not None
    r2.edit({"op": "load", "path": "scenes/a.scene.json", "replace": True})  # t 1.3: no step, no stats
    assert r2.stats == []
    r2.tick(0.3)  # t 1.6, the new run's tick 1 (now 0): the delivery starts from the beginning (a new epoch)
    assert r2.chain.delivery.publisher.epoch == r2.node.epoch and r2.chain.delivery.publisher._win_start == 0.0
    for _ in range(3):
        r2.tick(0.3)
    assert r2.stats == []  # now 0.9: still in the first window
    r2.tick(0.3)
    assert r2.stats == [pytest.approx(2.8)]  # t 2.8, now 1.2 of the new run: its first stats


def test_the_ops_after_a_replace_in_the_same_bundle_are_refused(run, tmp_path):
    _write(tmp_path, "scenes/a.scene.json", SCENE)
    r = run()
    [reply] = r.edit({"op": "create", "ref": "before"},
                     {"op": "load", "path": "scenes/a.scene.json", "replace": True},
                     {"op": "create", "ref": "after"},
                     {"op": "save", "path": "scenes/b.scene.json"})
    assert not reply["ok"]
    assert reply["errors"] == [{"op": 2, "error": requests.AFTER_REBUILD}, {"op": 3, "error": requests.AFTER_REBUILD}]
    assert "before" not in reply["ids"] and "after" not in reply["ids"]  # refs of the world left are not replied
    assert r.node.world.count == 2  # the scene only
    assert not (tmp_path / "scenes/b.scene.json").exists()


def test_the_requests_left_in_that_tick_are_applied_at_the_next_tick_in_the_new_world(run, tmp_path):
    _write(tmp_path, "scenes/a.scene.json", SCENE)
    r = run()
    r.send({"seq": 1, "ops": [{"op": "load", "path": "scenes/a.scene.json", "replace": True}]},
           {"seq": 2, "ops": [{"op": "create", "ref": "b"}]})  # one batch: the bundle after it
    r.send({"seq": 3, "ops": [{"op": "create", "ref": "c"}]})  # another request of the same tick
    replies = r.tick()
    assert [x["seq"] for x in replies] == [1]
    epoch = r.node.epoch
    replies = r.tick()
    assert [x["seq"] for x in replies] == [2, 3] and all(x["ok"] for x in replies)
    assert r.node.epoch == epoch and r.node.world.count == 4
    assert r.node.world.is_alive(np.array([replies[0]["ids"]["b"], replies[1]["ids"]["c"]], dtype=np.uint32)).all()


def test_load_and_save_are_refused_without_a_data_folder_or_with_a_bad_path(run, tmp_path):
    bare = run(None)
    [reply] = bare.edit({"op": "load", "path": "scenes/a.scene.json"}, {"op": "save", "path": "scenes/a.scene.json"})
    assert [e["error"] for e in reply["errors"]] == ["load: the graph has no data folder",
                                                     "save: the graph has no data folder"]
    r = run()
    for path in ("../a.scene.json", "/a.scene.json", "~/a.scene.json", "a.json", "scenes/none.scene.json"):
        [reply] = r.edit({"op": "save", "path": path} if path != "scenes/none.scene.json" else
                         {"op": "load", "path": path})
        assert not reply["ok"] and reply["errors"][0]["op"] == 0, (path, reply)
    assert not any(tmp_path.rglob("*.json"))
    # a doc that cannot be spread: the world is left as it was, and the tick goes on
    _write(tmp_path, "scenes/bad.scene.json", {"format": 1, "entities": [{"id": 1, "prefab": "prefabs/no.prefab.json",
                                                                           "components": {}}]})
    epoch, steps = r.node.epoch, len(r.steps)
    [reply] = r.edit({"op": "load", "path": "scenes/bad.scene.json", "replace": True})
    assert not reply["ok"] and "no.prefab.json" in reply["errors"][0]["error"], reply
    assert r.node.epoch == epoch and len(r.steps) == steps + 1
    assert r.node.ctx.rejected_edits >= 6


def test_save_with_a_root_writes_that_tree_only_and_it_reads_back_as_the_same_form(run, tmp_path):
    """``save`` with ``root`` (an ID or a ref) writes the tree under it, the root first with no parent (a
    prefab of it); loading it gives the same doc again."""
    r = run()
    [reply] = r.edit({"op": "register", "name": "Tag", "spec": TAG},
                     {"op": "create", "ref": "top", "components": {"Tag": {"v": [0, 0]}}},
                     {"op": "create", "ref": "a", "parent": "top", "components": {"Tag": {"v": [1, 2]}}},
                     {"op": "create", "ref": "b", "parent": "a", "components": {"Tag": {"v": [3, 4]}}},
                     {"op": "create", "ref": "c", "parent": "b", "components": {"Tag": {"v": [5, 6]}}},
                     {"op": "create", "ref": "other", "components": {"Tag": {"v": [9, 9]}}},
                     {"op": "name", "ids": "a", "name": "arm"},
                     {"op": "name", "ids": "c", "name": "nail"},
                     {"op": "save", "path": "prefabs/arm.prefab.json", "root": "a"})
    assert reply["ok"], reply
    doc = json.loads((tmp_path / "prefabs/arm.prefab.json").read_text(encoding="utf-8"))
    assert doc["components"] == {"Tag": r.node.world.types["Tag"].spec}
    assert [(e["id"], e.get("name"), e.get("parent"), e["components"]["Tag"]["v"]) for e in doc["entities"]] == [
        (1, "arm", None, [1.0, 2.0]), (2, None, 1, [3.0, 4.0]), (3, "nail", 2, [5.0, 6.0])]

    # by ID, in another bundle; the same doc
    [reply] = r.edit({"op": "save", "path": "prefabs/arm2.prefab.json", "root": reply["ids"]["a"]}, seq=2)
    assert reply["ok"], reply
    assert json.loads((tmp_path / "prefabs/arm2.prefab.json").read_text(encoding="utf-8")) == doc

    # read back under a new parent: the loaded root is that prefab (load of a .prefab.json links it), so the tree
    # under it is written as a link with no difference; spread out again, it is the same form
    [reply] = r.edit({"op": "create", "ref": "p"},
                     {"op": "load", "path": "prefabs/arm.prefab.json", "parent": "p", "ref": "copy"},
                     {"op": "save", "path": "prefabs/copy.prefab.json", "root": "copy"}, seq=3)
    assert reply["ok"], reply
    copy = json.loads((tmp_path / "prefabs/copy.prefab.json").read_text(encoding="utf-8"))
    assert copy["entities"] == [{"id": 1, "name": "arm", "prefab": "prefabs/arm.prefab.json", "components": {}}]
    [again] = r.edit({"op": "create", "ref": "q"},
                     {"op": "load", "path": "prefabs/copy.prefab.json", "parent": "q", "ref": "c2"}, seq=5)
    assert again["ok"], again
    w = r.node.world
    v = w.col("Tag", "v")
    assert sorted(v[row].tolist() for row in range(len(v)) if w.has("Tag")[row] and w.names.get(row) == "nail") == [
        [5, 6], [5, 6], [5, 6]]  # the nail of a, of copy, and of the copy of copy

    # a root that is not one living entity is refused; nothing is written
    dead = reply["ids"]["p"]
    [reply] = r.edit({"op": "destroy", "ids": dead},
                     {"op": "save", "path": "prefabs/x.prefab.json", "root": dead},
                     {"op": "save", "path": "prefabs/x.prefab.json", "root": ["copy"]},
                     {"op": "save", "path": "prefabs/x.prefab.json", "root": "nope"}, seq=4)
    assert [e["op"] for e in reply["errors"]] == [1, 2, 3], reply
    assert not (tmp_path / "prefabs/x.prefab.json").exists()


def test_a_saved_link_to_a_prefab_reads_back_with_the_same_values_and_the_same_link(run, tmp_path):
    """``save`` writes a prefab entity as ``prefab`` and its differences (``overrides``); loading that doc
    gives the same values, the same origins, and the same doc again."""
    car = {"format": 1, "components": {"Tag": TAG}, "entities": [
        {"id": 1, "name": "car", "components": {"Tag": {"v": [1, 1]}}},
        {"id": 2, "name": "wheel", "parent": 1, "prefab": "prefabs/wheel.prefab.json"}]}
    wheel = {"format": 1, "components": {"Tag": TAG}, "entities": [
        {"id": 1, "name": "hub", "components": {"Tag": {"v": [2, 2]}}},
        {"id": 2, "name": "tyre", "parent": 1, "components": {"Tag": {"v": [3, 3]}}}]}
    _write(tmp_path, "prefabs/car.prefab.json", car)
    _write(tmp_path, "prefabs/wheel.prefab.json", wheel)
    _write(tmp_path, "scenes/in.scene.json", {"format": 1, "components": {"Tag": TAG}, "entities": [
        {"id": 1, "name": "ground", "components": {"Params": {"values": [1, 2, 3, 4]}}},
        {"id": 2, "parent": 1, "name": "red", "prefab": "prefabs/car.prefab.json", "components": {"Tag": {"v": [9, 9]}},
         "overrides": {"wheel/tyre": {"Tag": {"v": [7, 7]}}}}]})
    r = run()

    def world_now():
        w = r.node.world
        v = w.col("Tag", "v")
        return ({name: v[row].tolist() for row, name in w.names.items() if w.has("Tag")[row]},
                sorted((w.names[row], path) for row, path in w.origins.items()))

    [reply] = r.edit({"op": "load", "path": "scenes/in.scene.json"},
                     {"op": "save", "path": "scenes/out.scene.json"})
    assert reply["ok"], reply
    doc = json.loads((tmp_path / "scenes/out.scene.json").read_text(encoding="utf-8"))
    assert doc["entities"] == [
        {"id": 1, "name": "ground", "components": {"Params": {"values": [1.0, 2.0, 3.0, 4.0]}}},
        {"id": 2, "name": "red", "parent": 1, "prefab": "prefabs/car.prefab.json", "components": {"Tag": {"v": [9.0, 9.0]}},
         "overrides": {"wheel/tyre": {"Tag": {"v": [7.0, 7.0]}}}}]
    before = world_now()
    assert before == ({"red": [9, 9], "wheel": [2, 2], "tyre": [7, 7]},
                      [("red", "prefabs/car.prefab.json"), ("wheel", "prefabs/wheel.prefab.json")])

    [reply] = r.edit({"op": "load", "path": "scenes/out.scene.json", "replace": True}, seq=2)
    assert reply["ok"], reply
    assert world_now() == before  # the values and the links
    [reply] = r.edit({"op": "save", "path": "scenes/again.scene.json"}, seq=3)
    assert reply["ok"], reply
    assert json.loads((tmp_path / "scenes/again.scene.json").read_text(encoding="utf-8")) == doc


def test_a_prefab_placed_by_load_is_linked_to_its_file_and_saved_as_prefab(run, tmp_path):
    """``load`` of a ``.prefab.json`` (the page's "place a prefab", added under a parent, or replacing the
    world) makes the roots as that prefab, so ``save`` writes them as ``prefab`` and what differs, not spread out."""
    car = {"format": 1, "components": {"Tag": TAG}, "entities": [
        {"id": 1, "name": "car", "components": {"Tag": {"v": [1, 1]}}},
        {"id": 2, "name": "tyre", "parent": 1, "components": {"Tag": {"v": [3, 3]}}}]}
    _write(tmp_path, "prefabs/car.prefab.json", car)
    _write(tmp_path, "scenes/in.scene.json", {"format": 1, "components": {"Tag": TAG}, "entities": [
        {"id": 1, "name": "ground", "components": {"Tag": {"v": [0, 0]}}}]})
    r = run()
    [reply] = r.edit({"op": "load", "path": "scenes/in.scene.json", "ref": "g"})
    assert reply["ok"], reply
    [reply] = r.edit({"op": "load", "path": "prefabs/car.prefab.json", "parent": reply["ids"]["g"], "ref": "c"},
                     {"op": "save", "path": "scenes/out.scene.json"}, seq=2)
    assert reply["ok"], reply
    w = r.node.world
    assert {w.names[row]: path for row, path in w.origins.items()} == {"car": "prefabs/car.prefab.json"}
    doc = json.loads((tmp_path / "scenes/out.scene.json").read_text(encoding="utf-8"))
    assert doc["entities"] == [
        {"id": 1, "name": "ground", "components": {"Tag": {"v": [0.0, 0.0]}}},
        {"id": 2, "name": "car", "parent": 1, "prefab": "prefabs/car.prefab.json", "components": {}}]
    # a scene file stays unlinked, and a prefab that replaces the world is linked in the new world too
    assert "ground" not in {w.names[row] for row in w.origins}
    [reply] = r.edit({"op": "load", "path": "prefabs/car.prefab.json", "replace": True}, seq=3)
    assert reply["ok"] and "epoch" in reply, reply
    w = r.node.world
    assert sorted(w.origins.values()) == ["prefabs/car.prefab.json"]


def test_a_prefab_saved_is_in_catalog_prefabs_at_once(run, tmp_path):
    """a ``save`` into ``prefabs/`` lists the prefab files again (``NamedFiles.list_files``, +1 to its
    ``rev``), and the catalog (its key holds that rev) goes out at the end of the same tick; saving the same file
    again changes no name and sends no catalog."""
    _write(tmp_path, "scenes/in.scene.json", SCENE)
    r = run()
    catalogs = []
    r.chain.delivery.outputs["catalog"].subscribe(1, lambda v: catalogs.append(json.loads(str(np.asarray(v[0])[0]))))
    [reply] = r.edit({"op": "load", "path": "scenes/in.scene.json", "ref": "r"})
    assert reply["ok"], reply
    assert catalogs and catalogs[-1]["prefabs"] == []
    sent, root = len(catalogs), reply["ids"]["r"]
    [reply] = r.edit({"op": "save", "path": "prefabs/box.prefab.json", "root": root}, seq=2)
    assert reply["ok"], reply
    assert len(catalogs) == sent + 1 and catalogs[-1]["prefabs"] == ["box"]
    [reply] = r.edit({"op": "save", "path": "prefabs/box.prefab.json", "root": root}, seq=3)
    assert reply["ok"], reply
    r.tick()
    assert len(catalogs) == sent + 1
    assert r.node.ctx.rejected_edits == 0


def test_a_load_whose_prefab_file_is_missing_gives_its_path_in_errors(run, tmp_path):
    """a doc that names a prefab with no file is refused, and the error names that path of the data folder
    (``read_doc``: a missing file is ``no file``, not the text of the OS error, which holds the machine's path)."""
    _write(tmp_path, "scenes/in.scene.json", {"format": 1, "components": {"Tag": TAG}, "entities": [
        {"id": 1, "name": "car", "prefab": "prefabs/gone.prefab.json", "components": {}}]})
    r = run()
    [reply] = r.edit({"op": "load", "path": "scenes/in.scene.json"})
    assert not reply["ok"]
    assert [e["op"] for e in reply["errors"]] == [0]
    assert reply["errors"][0]["error"] == "load: prefab: no file 'prefabs/gone.prefab.json'"  # not the machine's path
    assert r.node.ctx.rejected_edits == 1


# -- the types the systems declare (COMPONENTS) are the scene's data: they go through the round trips --

def _declared():
    """``{name: spec}`` of the types the plugin's nodes declare with a form (``COMPONENTS``), read from every node
    ``register_nodes`` registers (a node added later is checked too)."""
    import nonoha_game_engine
    from nonoha_game_engine import schema

    class Registry:
        def __init__(self):
            self.nodes = []

        def register_node(self, name, cls):
            self.nodes.append(cls)
    registry = Registry()
    nonoha_game_engine.register_nodes(registry)
    return {name: spec for cls in registry.nodes for name, spec in getattr(cls, "COMPONENTS", {}).items()
            if schema.declares(spec)}


def test_every_type_a_node_declares_is_marked_persist():
    declared = _declared()
    assert sorted(declared) == ["Animator", "Articulated", "Contacts", "Dents", "Gaze", "JointBlood", "JointCapsules", "JointFlesh",
                                "JointForces",
                                "JointGrabs", "JointGravity", "JointPose", "JointTargets", "JointTurns", "JointWater", "Sound",
                                "Viewer", "ViewerHold", "ViewerLine", "ViewerPress", "WaterDrops"]  # a new one: decide its mark
    # a command type is taken off at the end of every update; a type a system writes again at every tick from what
    # came in that tick (the pages' viewers, their touches and grabs, the solver's capsules and dents) is a moment of a run:
    # neither is kept (a gaze's turns are written again at every tick too; what a viewer holds or presses goes with the
    # viewer, as the line a press swept from does). The water on the joints and its drops are kept: they dry in their own time; the weight it gives the
    # joints (JointGravity) is written again from it at every tick. The blood under the skin is kept: a pale spot
    # comes back and a flush cools in their own time
    rewritten = {"Contacts", "Dents", "JointCapsules", "JointGrabs", "JointGravity", "JointTurns", "Viewer", "ViewerHold",
                 "ViewerLine", "ViewerPress"}
    assert {name: bool(spec.get("persist")) for name, spec in declared.items()} == {
        name: not spec.get("command") and name not in rewritten for name, spec in declared.items()}
    assert [name for name, spec in declared.items() if spec.get("command")] == ["JointForces"]


ROUND = {"Sound": {"clip": 0, "t0": 5.0, "gain": 0.5, "rate": 2.0, "flags": 1},
         "Animator": {"clip": 0, "t0": 7.0, "speed": 3.0, "flags": 1}}


def _declared_now(r, eid):
    """``{type: {field: value}}`` of ``Sound`` and ``Animator`` on ``eid`` (the types the world has, persist or not)."""
    w = r.node.world
    row = int(id_index(eid))
    return {t: {f: w.col(t, f)[row].item() for f in ROUND[t]} for t in ROUND if t in w.types and w.has(t)[row]}


def test_the_declared_types_and_their_values_survive_run_edit_and_save_load(run, tmp_path):
    from nonoha_game_engine.anim import ANIMATOR
    from nonoha_game_engine.sound import SOUND
    r = run()
    r.edit({"op": "mode", "mode": "edit"})  # the chain's world begins running: edit first, so run takes the copy
    [rep] = r.edit({"op": "register", "name": "Sound", "spec": SOUND},
                   {"op": "register", "name": "Animator", "spec": ANIMATOR},
                   {"op": "create", "ref": "e", "components": {"LocalTransform": {"pos": [1, 0, 0]}, **ROUND}},
                   {"op": "name", "ids": "e", "name": "bell"}, seq=2)
    assert rep["ok"], rep
    assert _declared_now(r, rep["ids"]["e"]) == ROUND
    assert r.edit({"op": "mode", "mode": "run"}, seq=3)[0]["ok"]
    assert r.edit({"op": "mode", "mode": "edit"}, seq=4)[0]["ok"]
    r.tick()
    w = r.node.world
    (row,) = [k for k, n in w.names.items() if n == "bell"]
    eid = int(w.ids([row])[0])
    assert {t: w.types[t].persist for t in ROUND if t in w.types} == {"Sound": True, "Animator": True}
    assert _declared_now(r, eid) == ROUND  # the copy the run went back to has them
    [rep] = r.edit({"op": "save", "path": "scenes/s.scene.json"}, seq=5)
    assert rep["ok"], rep
    doc = json.loads((tmp_path / "scenes/s.scene.json").read_text())
    assert sorted(doc["components"]) == ["Animator", "Sound"]
    (saved,) = doc["entities"]
    assert {t: saved["components"][t] for t in ROUND} == ROUND

    again = run()  # another world: load replace reads the types from the file
    [rep] = again.edit({"op": "load", "path": "scenes/s.scene.json", "replace": True})
    assert rep["ok"], rep
    again.tick()
    w = again.node.world
    (row,) = [k for k, n in w.names.items() if n == "bell"]
    assert _declared_now(again, int(w.ids([row])[0])) == ROUND
