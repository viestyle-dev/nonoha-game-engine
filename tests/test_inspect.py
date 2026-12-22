"""The system node ``Inspect``: the entities and every value of the selected ones, as a str of JSON,
sent only from a graph marked hidden.

``Inspect`` is the one the world template chains after ``Delivery`` (publish; ``make_chain`` reads it from the template). The graph of ``make_chain`` has no ``persist``; the tests give it one that holds only ``model.hidden`` (``Marked``), or load a flow with ``NodeFlow``
(tests 7 and 8), where the mark is the engine's own.
"""

import asyncio
import json
import logging
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from chain import TEMPLATES, edit, make_chain
from nonoha_game_engine.inspector import InspectNode
from nonoha_game_engine.step import PHASE_PUBLISH, make_step
from test_template import load_flow

TICK = [np.array([True])]


class Marked:
    """A persist that holds only the mark (what the engine's ``persist.model`` holds); the rest does nothing."""

    def __init__(self, hidden=True):
        self.model = SimpleNamespace(hidden=hidden)

    def __getattr__(self, name):
        return lambda *a, **k: None


def _str(text):
    return [np.array([text], dtype=np.dtypes.StringDType())]


@pytest.fixture
def inspected(request):
    """``(chain, inspect, sent)``: ``Inspect`` after ``Delivery`` in a graph marked hidden; ``sent`` holds the
    documents sent, in order."""
    chain = make_chain()
    request.addfinalizer(chain.close)
    inspect = chain.graph.get_node("Inspect")
    chain.graph.set_persist(Marked(True))
    sent = []
    inspect.outputs["inspect"].subscribe(1, lambda values: sent.append(json.loads(str(np.asarray(values[0]).ravel()[0]))))
    return chain, inspect, sent


def _tick(chain, n=1):
    for _ in range(n):
        chain.world.inputs["tick"].dispatch(TICK)


def _publish(chain, inspect, now, tick=1):
    """One publish step to ``Inspect`` alone, at ``now``."""
    inspect.inputs["step"].dispatch(make_step(chain.world.world_id, chain.world.epoch, tick, PHASE_PUBLISH, now, 0.1))


def test_the_document_has_its_form(inspected):
    chain, inspect, sent = inspected
    w = chain.world.world
    a, b = w.create(), w.create()
    w.add([a, b], "LocalTransform")
    w.add(b, "Parent", parent=a)
    _tick(chain)
    [doc] = sent
    assert set(doc) == {"format", "epoch", "tick", "running", "count", "left_out", "entities", "selected",
                        "selected_left_out"}
    assert (doc["format"], doc["epoch"], doc["tick"], doc["running"]) == (1, chain.world.epoch, chain.world.ctx.tick, True)
    assert (doc["count"], doc["left_out"], doc["selected"], doc["selected_left_out"]) == (2, 0, {}, 0)
    assert doc["entities"] == [
        {"id": int(a), "name": None, "parent": None, "types": ["LocalTransform", "LocalToWorld"]},  # requires
        {"id": int(b), "name": None, "parent": int(a), "types": ["LocalTransform", "Parent", "LocalToWorld"]},
    ]
    assert list(inspect.outputs) == ["inspect", "step"] and [n for n in inspect.inputs if not n.startswith("@")] == ["step", "select"]
    assert inspect.errors == 0


def test_a_selected_entity_holds_every_type_it_has_public_or_not(inspected):
    chain, inspect, sent = inspected
    w = chain.world.world
    w.register("Secret", {"fields": {"code": {"dtype": "u16"}, "z": {"dtype": "c64"}}})  # not public
    w.register("Tag", {"fields": {}, "public": True})
    a, b = w.create(), w.create()
    w.add(a, "LocalTransform", pos=np.array([1, 2, 3], dtype=np.float32))
    w.add(a, "Secret", code=7, z=1 + 2j)
    w.add(a, "Tag")
    w.add(b, "Renderable")
    gone = w.create()
    w.destroy(gone)
    inspect.inputs["select"].dispatch(_str(json.dumps([int(a), int(gone)])))  # an ID not alive is left out
    _tick(chain)
    selected = sent[-1]["selected"]
    assert list(selected) == [str(int(a))]
    whole = selected[str(int(a))]
    assert list(whole) == ["LocalToWorld", "LocalTransform", "Secret", "Tag"]  # LocalToWorld: required by LocalTransform
    assert whole["LocalTransform"]["pos"] == [1.0, 2.0, 3.0]
    assert set(whole["LocalTransform"]) == set(w.types["LocalTransform"].columns)
    assert whole["Secret"] == {"code": 7, "z": [1.0, 2.0]} and whole["Tag"] == {}
    # a select that cannot be read: nothing is selected (one warning)
    inspect.inputs["select"].dispatch(_str("not json"))
    _publish(chain, inspect, 100.0)
    assert sent[-1]["selected"] == {} and inspect.errors == 0


def test_max_entities_cuts_the_list_and_left_out_counts_the_rest(inspected):
    chain, inspect, sent = inspected
    w = chain.world.world
    ids = w.create_many(5)
    inspect.set_properties({"max_entities": 3})
    inspect.inputs["select"].dispatch(_str(json.dumps([int(ids[4])])))  # selected, though not in the list
    _tick(chain)
    doc = sent[-1]
    assert [e["id"] for e in doc["entities"]] == ids[:3].tolist()
    assert (doc["count"], doc["left_out"]) == (5, 2)
    assert list(doc["selected"]) == [str(int(ids[4]))]
    with pytest.raises(ValueError):
        inspect.set_properties({"max_entities": -1})
    with pytest.raises(ValueError):
        inspect.set_properties({"max_hz": 0})
    assert (inspect.properties["max_entities"], inspect.properties["max_hz"]) == (3, 2.0)


def test_max_selected_cuts_selected_and_selected_left_out_counts_the_rest(inspected):
    """``selected`` holds the first ``max_selected`` live entities of ``select`` in its order."""
    chain, inspect, sent = inspected
    w = chain.world.world
    ids = w.create_many(5)
    gone = w.create()
    w.destroy(gone)
    picked = [int(ids[3]), int(gone), int(ids[0]), int(ids[3]), int(ids[4]), int(ids[1])]  # dead and twice: not counted
    inspect.set_properties({"max_selected": 2})
    inspect.inputs["select"].dispatch(_str(json.dumps(picked)))
    _tick(chain)
    doc = sent[-1]
    assert set(doc["selected"]) == {str(int(ids[3])), str(int(ids[0]))} and doc["selected_left_out"] == 2  # keys sorted
    assert doc["format"] == 1
    inspect.set_properties({"max_selected": 0})
    _publish(chain, inspect, 100.0)
    assert (sent[-1]["selected"], sent[-1]["selected_left_out"]) == ({}, 4)
    inspect.set_properties({"max_selected": 16})
    _publish(chain, inspect, 200.0)
    assert (len(sent[-1]["selected"]), sent[-1]["selected_left_out"]) == (4, 0)


def test_the_property_max_selected_is_16_and_0_or_more():
    node = InspectNode("Inspect")
    assert node.properties["max_selected"] == 16
    assert InspectNode.PROPERTIES["max_selected"]["data_type"] == "i32"
    node.set_properties({"max_selected": 0})
    assert node.properties["max_selected"] == 0
    with pytest.raises(ValueError, match="max_selected"):
        node.set_properties({"max_selected": -1})
    assert node.properties["max_selected"] == 0 and node.properties["max_entities"] == 256

def test_nothing_is_sent_while_nothing_changes(inspected):
    chain, inspect, sent = inspected
    w = chain.world.world
    a = w.create()
    w.add(a, "LocalTransform")
    for now in (0.0, 1.0, 2.0):  # the tick moves, the rest stays
        _publish(chain, inspect, now, tick=int(now) + 1)
    assert len(sent) == 1
    w.col("LocalTransform", "pos")[w.indices(a)] = 1.0  # a value of a selected entity
    inspect.inputs["select"].dispatch(_str(json.dumps([int(a)])))
    _publish(chain, inspect, 3.0)
    assert len(sent) == 2
    w.col("LocalTransform", "pos")[w.indices(a)] = 2.0
    _publish(chain, inspect, 4.0)
    _publish(chain, inspect, 5.0)
    assert len(sent) == 3 and sent[-1]["selected"][str(int(a))]["LocalTransform"]["pos"] == [2.0, 2.0, 2.0]


def test_max_hz_spaces_what_is_sent(inspected):
    chain, inspect, sent = inspected
    w = chain.world.world
    inspect.set_properties({"max_hz": 4.0})  # 0.25 s
    w.create()
    _publish(chain, inspect, 10.0)
    w.create()
    _publish(chain, inspect, 10.2)  # changed, too soon
    assert len(sent) == 1
    _publish(chain, inspect, 10.25)  # the change is still there, and the time has come
    assert len(sent) == 2 and sent[-1]["count"] == 2


def test_the_world_built_again_by_mode_edit_is_sent_at_once_though_its_now_begins_again(inspected):
    """Going back to edit builds the world again from the copy, with a new epoch whose now begins at 0. The time of
    the text sent last in the run before (a later now) does not hold back the new world's text (on the
    engine, Inspect sent nothing after the second edit until the new now passed the old one)."""
    chain, inspect, sent = inspected
    chain.graph.persist.data_dir_path = None  # the world built again reads its data folder: none here
    t = [0.0]
    chain.world._clock = lambda: t[0]
    edit(chain.world, {"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [1, 2, 3]}}})
    _tick(chain)
    a = int(np.nonzero(chain.world.world.alive)[0][0])  # row 0: its ID is the same number in the world built again
    inspect.inputs["select"].dispatch(_str(json.dumps([a])))
    edit(chain.world, {"op": "mode", "mode": "edit"})  # the world began running: it stops where it is
    _tick(chain)
    edit(chain.world, {"op": "mode", "mode": "run"})  # the copy is taken
    _tick(chain)
    t[0] = 50.0
    chain.world.world.col("LocalTransform", "pos")[:] = 9.0  # the run moves it
    _tick(chain)
    assert sent[-1]["selected"][str(a)]["LocalTransform"]["pos"] == [9.0, 9.0, 9.0]
    epoch = chain.world.epoch
    edit(chain.world, {"op": "mode", "mode": "edit"})  # back to the copy: a new epoch
    t[0] = 50.1
    _tick(chain, 2)  # the tick that builds the world again sends no step; the next one does, at now 0
    assert chain.world.epoch != epoch
    assert sent[-1]["epoch"] == chain.world.epoch
    assert sent[-1]["selected"][str(a)]["LocalTransform"]["pos"] == [1.0, 2.0, 3.0]


def test_running_tells_edit_from_run_and_a_change_of_mode_sends_again():
    """``running`` is ``ctx.running``: a page opened later reads from the last text whether the world is
    edited or run. A change of ``mode`` changes the text, so it goes out again though nothing else changed."""
    chain = make_chain()
    try:
        chain.world.set_properties({"mode": "edit"})  # before the first tick: the world is made editing
        chain.graph.set_persist(Marked(True))
        chain.graph.persist.data_dir_path = None  # going back to edit builds the world again: no data folder here
        inspect = chain.graph.get_node("Inspect")
        t = [0.0]
        chain.world._clock = lambda: t[0]  # each tick 1 s after the last: max_hz (2) holds nothing back
        sent = []
        inspect.outputs["inspect"].subscribe(1, lambda v: sent.append(json.loads(str(np.asarray(v[0]).ravel()[0]))))
        _tick(chain)
        assert [d["running"] for d in sent] == [False]
        t[0] += 1
        _tick(chain)
        assert len(sent) == 1  # nothing changed: nothing is sent
        edit(chain.world, {"op": "mode", "mode": "run"})
        t[0] += 1
        _tick(chain)
        assert [d["running"] for d in sent] == [False, True] and sent[-1]["count"] == sent[0]["count"]
        edit(chain.world, {"op": "mode", "mode": "edit"})  # back to the copy: a new world, still sent
        t[0] += 1
        _tick(chain, 2)
        assert sent[-1]["running"] is False and sent[-1]["epoch"] == chain.world.epoch
        assert inspect.errors == 0
    finally:
        chain.close()


def test_inspect_writes_nothing_to_the_world(inspected):
    chain, inspect, sent = inspected
    w = chain.world.world
    w.register("Secret", {"fields": {"code": {"dtype": "u16"}}})
    ids = w.create_many(4)
    w.add(ids, "LocalTransform")
    w.add(ids[1], "Parent", parent=ids[0])
    w.add(ids[2], "Secret", code=9)
    inspect.inputs["select"].dispatch(_str(json.dumps(ids.tolist())))
    _tick(chain)  # the world is as the chain leaves it

    def state():
        return (w.alive.copy(), w.versions.copy(), list(w._free), w.schema_rev, list(w._requests), list(w.types), dict(w.names),
                {n: (t.has.copy(), {f: c.copy() for f, c in t.columns.items()}) for n, t in w.types.items()})

    before = state()
    inspect.inputs["select"].dispatch(_str(json.dumps(ids[:2].tolist())))  # a change that is not the world's
    _publish(chain, inspect, 99.0, tick=99)
    after = state()
    assert sent and sent[-1]["tick"] == 99
    assert before[2:7] == after[2:7]
    for x, y in zip(before[:2], after[:2]):
        assert np.array_equal(x, y)
    for name, (has, cols) in before[7].items():
        assert np.array_equal(has, after[7][name][0])
        assert all(np.array_equal(c, after[7][name][1][f]) for f, c in cols.items())


def test_a_row_of_the_list_holds_the_name_given_by_edit_and_loses_it_with_the_entity(inspected):
    chain, inspect, sent = inspected
    w = chain.world.world
    a, b = w.create(), w.create()
    edit(chain.world, {"op": "name", "ids": [a], "name": "root"}, {"op": "name", "ids": b, "name": "子"})
    _tick(chain)
    assert [(e["id"], e["name"]) for e in sent[-1]["entities"]] == [(int(a), "root"), (int(b), "子")]
    assert sent[-1]["format"] == 1  # a key added to a row keeps the format
    edit(chain.world, {"op": "name", "ids": [b], "name": None}, {"op": "destroy", "ids": [a]})
    _tick(chain)
    c = w.create()  # takes the row of a, at the next version
    _publish(chain, inspect, 100.0, tick=99)
    assert [(e["id"], e["name"]) for e in sent[-1]["entities"]] == [(int(c), None), (int(b), None)]
    assert w.names == {}


def _flow_with_inspect(tmp_path, hidden: bool):
    """A flow of one graph: the world template (its ``Inspect`` after ``Delivery``), its mark ``hidden`` as given."""
    vnf = tmp_path / "inspect.vnf"
    graph_dir = vnf / "graphs" / "world.vng"
    shutil.copytree(TEMPLATES / "world.vng", graph_dir)
    graph = json.loads((graph_dir / "graph.json").read_text(encoding="utf-8"))
    graph["hidden"] = hidden
    (graph_dir / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    (vnf / "flow.json").write_text(json.dumps({"graphs": ["world"]}), encoding="utf-8")
    return vnf


def test_in_a_hidden_graph_of_a_flow_inspect_sends(tmp_path):
    vnf = _flow_with_inspect(tmp_path, hidden=True)

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(vnf)
        try:
            assert flow.is_hidden("world")
            graph = flow.get_graph("world")
            world, inspect = graph.get_node("World"), graph.get_node("Inspect")
            sent = []
            inspect.outputs["inspect"].subscribe(1, sent.append)
            a = world.world.create()
            inspect.inputs["select"].dispatch(_str(json.dumps([int(a)])))
            world.inputs["tick"].dispatch(TICK)  # by hand: no clock has run yet
            assert len(sent) == 1
            doc = json.loads(str(np.asarray(sent[0][0]).ravel()[0]))
            assert doc["count"] == 1 and list(doc["selected"]) == [str(int(a))]
            assert inspect.errors == 0
        finally:
            await flow.shut_down()

    asyncio.run(run())


def test_in_a_flow_the_name_given_by_edit_shows_in_the_list(tmp_path):
    vnf = _flow_with_inspect(tmp_path, hidden=True)

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(vnf)
        try:
            graph = flow.get_graph("world")
            world, inspect = graph.get_node("World"), graph.get_node("Inspect")
            sent = []
            inspect.outputs["inspect"].subscribe(1, lambda v: sent.append(json.loads(str(np.asarray(v[0]).ravel()[0]))))
            edit(world, {"op": "create", "ref": "p", "components": {"LocalTransform": {}}},
                 {"op": "create", "ref": "q", "parent": "p"}, {"op": "name", "ids": ["p", "q"], "name": "a"})
            world.inputs["tick"].dispatch(TICK)
            rows = sent[-1]["entities"]
            assert [e["name"] for e in rows] == ["a", "a"] and rows[1]["parent"] == rows[0]["id"]  # one name, two
            assert list(rows[0]) == ["id", "name", "parent", "types"] and "LocalTransform" in rows[0]["types"]
            assert inspect.errors == 0
        finally:
            await flow.shut_down()

    asyncio.run(run())


def test_a_graph_not_hidden_gets_nothing_and_one_warning_and_the_mark_is_read_at_every_step(tmp_path, caplog):
    vnf = _flow_with_inspect(tmp_path, hidden=False)
    caplog.set_level(logging.WARNING, logger="nonoha_game_engine.system_node")

    def warnings():
        return [r for r in caplog.records if r.name == "nonoha_game_engine.system_node" and "Inspect" in r.getMessage()]

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(vnf)
        try:
            graph = flow.get_graph("world")
            world, inspect = graph.get_node("World"), graph.get_node("Inspect")
            sent = []
            inspect.outputs["inspect"].subscribe(1, sent.append)
            for _ in range(3):
                world.inputs["tick"].dispatch(TICK)
            assert sent == [] and len(warnings()) == 1
            # marked hidden in the middle of a tick (after update): the publish step of the same tick sends
            lifetime = graph.get_node("LifetimeSystem")
            lifetime.outputs["step"].subscribe(2, lambda values: flow.set_hidden("world", True))
            world.inputs["tick"].dispatch(TICK)
            assert len(sent) == 1 and json.loads(str(np.asarray(sent[0][0]).ravel()[0]))["format"] == 1
            # unmarked again: an empty str once (the last text does not stay on the port), then nothing
            lifetime.outputs["step"].unsubscribe(2)
            flow.set_hidden("world", False)
            world.inputs["tick"].dispatch(TICK)
            world.inputs["tick"].dispatch(TICK)
            assert len(sent) == 2 and str(np.asarray(sent[1][0]).ravel()[0]) == ""
            assert str(np.asarray(inspect.outputs["inspect"].current_values[0]).ravel()[0]) == ""
        finally:
            await flow.shut_down()

    asyncio.run(run())
    # no persist (the graph of make_chain), and a persist without model: the mark is not known, nothing is sent
    for persist in (None, SimpleNamespace()):
        chain = make_chain()
        try:
            inspect = chain.graph.get_node("Inspect")
            if persist is not None:
                chain.graph.set_persist(persist)
            sent = []
            inspect.outputs["inspect"].subscribe(1, sent.append)
            caplog.clear()
            _tick(chain, 2)
            assert sent == [] and len([r for r in caplog.records if "cannot be read" in r.getMessage()]) == 1
            # a node in no graph (made by itself): there is nothing to hide it from, it sends
            alone = InspectNode("alone")
            alone.outputs["inspect"].subscribe(1, sent.append)
            _publish(chain, alone, 1.0)
            assert len(sent) == 1
        finally:
            chain.close()


def _count_made(monkeypatch):
    """How many times the text was made (``entity_list`` is called once per text)."""
    from nonoha_game_engine import inspector
    made = [0]
    real = inspector.entity_list

    def counting(*a, **k):
        made[0] += 1
        return real(*a, **k)

    monkeypatch.setattr(inspector, "entity_list", counting)
    return made


def test_within_max_hz_the_text_is_not_made_again_but_select_and_mode_look_at_once(inspected, monkeypatch):
    """the text is made at most once in ``1/max_hz`` s of a run. A new
    selection and a change of ``running`` are looked at at the next step, and a change of the world goes out at most
    ``1/max_hz`` s after it."""
    chain, inspect, sent = inspected
    made = _count_made(monkeypatch)
    w = chain.world.world
    a = w.create()
    _publish(chain, inspect, 10.0)
    assert (made[0], len(sent)) == (1, 1)
    for now in (10.1, 10.2, 10.3, 10.4):  # within 0.5 s (max_hz 2): not made
        _publish(chain, inspect, now)
    assert (made[0], len(sent)) == (1, 1)
    w.create()
    _publish(chain, inspect, 10.45)  # changed, within 0.5 s: not seen yet
    assert (made[0], len(sent)) == (1, 1)
    _publish(chain, inspect, 10.5)  # 0.5 s after the last look: made and sent
    assert (made[0], len(sent)) == (2, 2) and sent[-1]["count"] == 2
    inspect.inputs["select"].dispatch(_str(json.dumps([int(a)])))
    _publish(chain, inspect, 10.6)  # a new selection: looked at, though too soon to send
    assert (made[0], len(sent)) == (3, 2)
    _publish(chain, inspect, 10.7)  # looked at 10.6: not made
    assert made[0] == 3
    _publish(chain, inspect, 11.1)
    assert (made[0], len(sent)) == (4, 3) and list(sent[-1]["selected"]) == [str(int(a))]


def test_nobody_receives_nothing_is_made_and_who_comes_gets_the_text_at_the_next_step(tmp_path, monkeypatch):
    """in a flow, with no edge from ``inspect`` to another node, no endpoint connection of the graph and no
    probe, ``Inspect`` makes nothing (``host.has_receivers`` is False). A connection that comes gets the text at the
    next step, though within ``1/max_hz`` s of the last one."""
    from nonoha_game_engine import host
    vnf = _flow_with_inspect(tmp_path, hidden=True)

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(vnf)
        try:
            graph = flow.get_graph("world")
            world, inspect = graph.get_node("World"), graph.get_node("Inspect")
            port = inspect.outputs["inspect"]
            made = _count_made(monkeypatch)
            assert host.has_receivers(inspect, port) is False
            world.world.create()
            for _ in range(3):
                world.inputs["tick"].dispatch(TICK)
            assert made[0] == 0 and port.current_values is None
            graph._active_web_sockets = (object(),)  # an endpoint connection (what the engine holds while one is open)
            assert host.has_receivers(inspect, port) is True
            world.inputs["tick"].dispatch(TICK)
            assert made[0] == 1 and json.loads(str(np.asarray(port.current_values[0]).ravel()[0]))["count"] == 1
            graph._active_web_sockets = ()
            assert host.has_receivers(inspect, port) is False
            world.world.create()
            world.inputs["tick"].dispatch(TICK)
            assert made[0] == 1  # gone: nothing made; the port holds the text sent last
            sent = []
            port.subscribe(1, sent.append)  # an edge to another node (or a probe) counts as one who receives
            assert host.has_receivers(inspect, port) is True
            world.inputs["tick"].dispatch(TICK)  # at once, though the last text went out within 1/max_hz s
            assert made[0] == 2 and json.loads(str(np.asarray(sent[-1][0]).ravel()[0]))["count"] == 2
            assert inspect.errors == 0
        finally:
            await flow.shut_down()

    asyncio.run(run())


def test_has_receivers_counts_subscribers_skips_a_proxy_that_goes_nowhere_and_cannot_tell_a_graph_that_is_not_the_engines():
    """``None`` (the caller makes the text as if someone receives): a port whose subscribers cannot be read, and a
    graph whose output goes to the graph alone but which holds no endpoint connections to read (not the engine's)."""
    from nonoha_game_engine import host
    from nonoha_core.port import StaticTypeOutputPort
    assert host.has_receivers(SimpleNamespace(parent_graph=None), SimpleNamespace()) is None
    chain = make_chain()
    try:
        inspect = chain.graph.get_node("Inspect")
        port = inspect.outputs["inspect"]
        assert host.has_receivers(inspect, port) is False  # make_chain's Inspect: no edge from inspect
        port.subscribe(1, lambda v: None)
        assert host.has_receivers(inspect, port) is True
        alone = InspectNode("alone")
        assert host.has_receivers(alone, alone.outputs["inspect"]) is False
    finally:
        chain.close()
    inner = StaticTypeOutputPort("inspect", [])
    out = StaticTypeOutputPort("inspect", [])
    graph = SimpleNamespace(outputs={"inspect": out})
    node = SimpleNamespace(parent_graph=graph)
    inner.subscribe(id(out), lambda v: None)  # the edge to the graph's output
    out.subscribe(id(graph), lambda v: None)  # the graph's own subscription to its output
    assert host.has_receivers(node, inner) is None
    graph._active_web_sockets = ()
    assert host.has_receivers(node, inner) is False
    proxied = StaticTypeOutputPort("inspect", [])  # the port of a GraphProxy in another graph
    out.subscribe(5, proxied.dispatch)  # a proxy subscribes to every output of the graph it shows
    assert host.has_receivers(node, inner) is False  # its port goes nowhere: not counted
    proxied.subscribe(6, lambda v: None)  # an edge from the proxy's port in its graph
    assert host.has_receivers(node, inner) is True
    proxied.unsubscribe(6)
    out.subscribe(7, lambda v: None)  # a probe on the graph's output
    assert host.has_receivers(node, inner) is True
