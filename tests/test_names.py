"""Values written by name: a field that declares ``names`` (``schema.normalize``) takes a name of that
list of the resource table where it takes a number. ``requests._values`` reads the name as its number (the one place);
``scene.to_doc`` writes the number as its name (a number outside the list stays a number). A name not in the list is
refused: in ``edit`` (``errors``, ``ctx.rejected_edits``) and in a doc (``scene.instantiate``'s check: nothing is
made). ``Inspect`` sends ``selected`` by name too (``schema.named_fields``, the one function both call).
The names of the kinds are neutral (``a``, ``b``)."""

import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from chain import put_resources
from nonoha_game_engine import datafiles, schema
from test_load_save import Run

TABLE = {"format": 1, "kinds": ["none", "a", "b"]}


@pytest.fixture
def run(tmp_path):
    put_resources(tmp_path, TABLE)
    r = Run(tmp_path)
    yield r
    r.chain.close()


def _kinds(r) -> list[int]:
    """The kind of each living entity that has Renderable, in row order."""
    w = r.node.world
    rows = np.nonzero(w.alive & w.has("Renderable"))[0]
    return w.col("Renderable", "kind")[rows].tolist()


def test_1_normalize_keeps_names_and_edit_reads_a_name_as_its_number(run):
    assert schema.normalize(schema.SCHEMA["components"]["Renderable"])["fields"]["kind"]["names"] == "kinds"
    with pytest.raises(ValueError, match="integer"):
        schema.normalize({"fields": {"v": {"dtype": "f32", "names": "kinds"}}})
    rejected = run.node.ctx.rejected_edits
    [reply] = run.edit({"op": "create", "ref": "x", "components": {"Renderable": {"kind": "b"}}},
                       {"op": "create", "ref": "y", "components": {"Renderable": {"kind": 1}}},  # a number, as before
                       {"op": "create", "ref": "z", "components": {"Renderable": {"kind": "c"}}})
    assert _kinds(run) == [2, 1]
    assert [e["op"] for e in reply["errors"]] == [2] and "no name 'c'" in reply["errors"][0]["error"]
    assert run.node.ctx.rejected_edits == rejected + 1
    [reply] = run.edit({"op": "set", "ids": [reply["ids"]["x"]], "type": "Renderable", "values": {"kind": "a"}})
    assert reply["ok"] and _kinds(run) == [1, 1]


def test_2_a_doc_and_its_prefab_write_names_and_a_name_not_known_makes_nothing(run, tmp_path):
    datafiles.write_json(tmp_path / "prefabs/p.prefab.json", {"format": 1, "entities": [
        {"id": 1, "components": {"Renderable": {"kind": "b"}, "Start": {"duration": 1.0}}}]})
    datafiles.write_json(tmp_path / "scenes/s.scene.json", {"format": 1, "entities": [
        {"id": 1, "components": {"Renderable": {"kind": "a"}}},
        {"id": 2, "parent": 1, "prefab": "prefabs/p.prefab.json", "components": {}}]})
    datafiles.write_json(tmp_path / "scenes/bad.scene.json", {"format": 1, "entities": [
        {"id": 1, "components": {"Renderable": {"kind": "a"}}},
        {"id": 2, "parent": 1, "components": {"Renderable": {"kind": "zz"}}}]})
    [reply] = run.edit({"op": "load", "path": "scenes/s.scene.json"})
    assert reply["ok"] and _kinds(run) == [1, 2]
    alive, rejected = int(run.node.world.alive.sum()), run.node.ctx.rejected_edits
    [reply] = run.edit({"op": "load", "path": "scenes/bad.scene.json"})
    assert not reply["ok"] and "no name 'zz'" in reply["errors"][0]["error"]
    assert int(run.node.world.alive.sum()) == alive and run.node.ctx.rejected_edits == rejected + 1


def test_3_save_writes_the_name_and_a_number_outside_the_list_stays_a_number(run, tmp_path):
    run.edit(*({"op": "create", "components": {"Renderable": {"kind": k}}} for k in ("b", 7, 0)))
    [reply] = run.edit({"op": "save", "path": "scenes/out.scene.json"})
    assert reply["ok"]
    doc = json.loads((tmp_path / "scenes/out.scene.json").read_text(encoding="utf-8"))
    assert [e["components"]["Renderable"]["kind"] for e in doc["entities"]] == ["b", 7, "none"]
    [reply] = run.edit({"op": "load", "path": "scenes/out.scene.json", "replace": True})  # read back: the numbers
    assert reply["ok"] and _kinds(run) == [2, 7, 0]


def test_4_after_the_table_is_reordered_and_reloaded_a_saved_name_reads_as_its_new_number(run, tmp_path):
    """the entities already made keep their numbers (``reload`` does not build the world again), so the
    name they point at changes; a file saved by name reads back with the numbers of the new order
    (``requests._values`` looks the name up when it reads)."""
    run.edit(*({"op": "create", "components": {"Renderable": {"kind": k}}} for k in ("b", "a", "none")))
    [reply] = run.edit({"op": "save", "path": "scenes/named.scene.json"})
    assert reply["ok"] and _kinds(run) == [2, 1, 0]
    put_resources(tmp_path, {"format": 1, "kinds": ["b", "none", "a"]})
    [reply] = run.edit({"op": "reload"})
    assert reply["ok"] and run.node.ctx.resources["kinds"] == ["b", "none", "a"]
    assert _kinds(run) == [2, 1, 0]  # the numbers stay; they now point at a, none, b
    [reply] = run.edit({"op": "load", "path": "scenes/named.scene.json", "replace": True})
    assert reply["ok"] and _kinds(run) == [0, 2, 1]  # b, a, none in the new order


class _HiddenFolder:
    """The data folder of ``Run`` and the mark hidden (``Inspect`` sends only from a hidden graph)."""

    def __init__(self, path):
        self.data_dir_path = pathlib.Path(path)
        self.model = SimpleNamespace(hidden=True)

    def __getattr__(self, name):
        return lambda *a, **k: None


def _inspected(run, tmp_path, ids) -> dict:
    """``selected`` of the text ``Inspect`` sends when ``ids`` are selected (one tick later)."""
    sent = []
    inspect = run.chain.graph.get_node("Inspect")
    run.chain.graph.set_persist(_HiddenFolder(tmp_path))
    inspect.outputs["inspect"].subscribe(2, lambda v: sent.append(json.loads(str(np.asarray(v[0]).ravel()[0]))))
    inspect.inputs["select"].dispatch([np.array([json.dumps([int(i) for i in ids])], dtype=np.dtypes.StringDType())])
    run.tick(1.0)
    return sent[-1]["selected"]


def test_5_inspect_sends_a_field_that_declares_names_as_its_name_as_save_writes_it(run, tmp_path):
    """``selected`` was ``schema.entity_doc`` as it is (the number), so the page showed ``1``."""
    [reply] = run.edit({"op": "create", "ref": "x", "components": {"Renderable": {"kind": "b"}}},
                       {"op": "create", "ref": "y", "components": {"Renderable": {"kind": 1}}})
    x, y = reply["ids"]["x"], reply["ids"]["y"]
    selected = _inspected(run, tmp_path, [x, y])
    assert [selected[str(i)]["Renderable"]["kind"] for i in (x, y)] == ["b", "a"]
    [reply] = run.edit({"op": "save", "path": "scenes/out.scene.json"})
    doc = json.loads((tmp_path / "scenes/out.scene.json").read_text(encoding="utf-8"))
    assert reply["ok"] and [e["components"]["Renderable"]["kind"] for e in doc["entities"]] == ["b", "a"]


def test_6_inspect_sends_a_number_outside_the_list_as_the_number(run, tmp_path):
    [reply] = run.edit({"op": "create", "ref": "x", "components": {"Renderable": {"kind": 7}}},
                       {"op": "create", "ref": "y", "components": {"Renderable": {"kind": 0}}})
    x, y = reply["ids"]["x"], reply["ids"]["y"]
    selected = _inspected(run, tmp_path, [x, y])
    assert [selected[str(i)]["Renderable"]["kind"] for i in (x, y)] == [7, "none"]
    assert isinstance(selected[str(x)]["Renderable"]["flags"], int)  # a field without names stays a number
