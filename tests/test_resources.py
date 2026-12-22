"""The resource table (``resources``, a file of the data folder; requests.load_resources) and the catalog made from it
(publisher.catalog_doc): the empty table when there is none, ``reload``, the prefab names, a property not known."""

import json
import logging

import numpy as np

from nonoha_game_engine import datafiles

from chain import Folder, edit, make_chain, put_resources

TICK = [np.array([True])]


def _chain(request, folder):
    """A chain whose World reads the data folder ``folder``, and the catalogs its Delivery sends."""
    chain = make_chain()
    request.addfinalizer(chain.close)
    chain.graph.set_persist(Folder(folder))
    chain.world.activate()  # the World reads the data folder again
    sent = []
    chain.delivery.outputs["catalog"].subscribe(1, lambda v: sent.append(json.loads(str(np.asarray(v[0])[0]))))
    return chain, sent


def test_1_without_a_table_the_empty_one_is_used_and_the_warning_is_once(request, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="nonoha_game_engine.world_node"):
        chain, sent = _chain(request, tmp_path)
        chain.world.set_properties({"capacity": 64})  # a new world reads the table again: no second warning
        chain.world.inputs["tick"].dispatch(TICK)
    assert chain.world.ctx.resources == {"kinds": ["none"]} and sent[-1]["kinds"] == ["none"]
    assert len([r for r in caplog.records if "resources.json" in r.getMessage()]) == 1


def test_2_reload_reads_the_table_again_and_the_catalog_goes_out_again(request, tmp_path):
    put_resources(tmp_path, {"format": 1, "kinds": ["none", "a"], "size": 1})
    chain, sent = _chain(request, tmp_path)
    chain.world.inputs["tick"].dispatch(TICK)
    chain.world.inputs["tick"].dispatch(TICK)
    assert len(sent) == 1 and (sent[0]["kinds"], sent[0]["size"]) == (["none", "a"], 1)
    put_resources(tmp_path, {"format": 1, "kinds": ["none", "a", "b"], "size": 2})
    edit(chain.world, {"op": "reload"})
    chain.world.inputs["tick"].dispatch(TICK)
    assert len(sent) == 2 and (sent[1]["kinds"], sent[1]["size"]) == (["none", "a", "b"], 2)


def test_3_the_catalog_names_the_prefabs_of_the_data_folder(request, tmp_path):
    put_resources(tmp_path, {"format": 1, "kinds": ["none"]})
    for name in ("b", "a"):
        datafiles.write_json(tmp_path / "prefabs" / f"{name}.prefab.json",
                             {"format": 1, "entities": [{"id": 1, "components": {}}]})
    chain, sent = _chain(request, tmp_path)
    chain.world.inputs["tick"].dispatch(TICK)
    assert sent[-1]["prefabs"] == ["a", "b"]  # the names, sorted; the prefabs themselves are read by name


def test_4_a_property_not_known_is_warned_once(caplog):
    chain = make_chain()
    try:
        with caplog.at_level(logging.WARNING, logger="nonoha_game_engine.world_node"):
            chain.world.set_properties({"nope": 1})
            chain.world.set_properties({"nope": 2, "capacity": 64})
        assert "nope" not in chain.world.properties and chain.world.properties["capacity"] == 64
        assert len([r for r in caplog.records if "'nope'" in r.getMessage()]) == 1
    finally:
        chain.close()
