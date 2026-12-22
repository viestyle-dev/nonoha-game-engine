"""SpawnList: a fixed list of spawn requests, sent when trigger turns true."""

import numpy as np
import pytest

from nonoha_game_engine.spawn_list import SpawnListNode, read_items


def make(items_json):
    node = SpawnListNode("list")
    node.set_properties({"items_json": items_json})
    got = []
    node.outputs["spawn"].subscribe(1, got.append)
    return node, got


def test_the_list_goes_out_as_one_batch_each_time_trigger_turns_true():
    node, got = make('[{"prefab": "b", "pos": [0.5, 0, 0], "params": [1, 0, 0, 0]}, {"prefab": "a", "pos": [0, 0.3, -1]}]')
    send = lambda *v: node.inputs["trigger"].dispatch([np.array(v, dtype=np.bool_)])
    send(False)
    assert got == []
    send(True)
    send(True)  # still true: nothing more
    assert len(got) == 1
    prefab, pos, params = got[0]
    assert prefab.dtype.kind == "T" and prefab.tolist() == ["b", "a"]  # names (str)
    assert pos.dtype == np.float32 and pos.shape == (2, 3) and pos[1].tolist() == pytest.approx([0, 0.3, -1])
    assert params.shape == (2, 4) and params[0].tolist() == [1, 0, 0, 0]
    send(False, True)  # down and up in one value
    assert len(got) == 2


def test_an_empty_list_sends_nothing_and_a_wrong_one_is_refused_without_changing_the_node():
    node, got = make("[]")
    node.inputs["trigger"].dispatch([np.array([True])])
    assert got == []
    node, got = make('[{"prefab": "c"}]')
    for bad in ('{"prefab": "c"}', "[1]", '[{"prefab": "c", "pos": [1, 2]}]', '[{"prefab": 2}]', '[{"pos": [0, 0, 0]}]', "not json"):
        with pytest.raises(ValueError):
            node.set_properties({"items_json": bad})
    assert node.properties["items_json"] == '[{"prefab": "c"}]' and read_items(node.properties["items_json"])[0].tolist() == ["c"]
