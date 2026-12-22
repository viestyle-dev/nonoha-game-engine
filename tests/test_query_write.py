"""The system nodes that read and write the world's columns in a chain: ``Query`` and ``Write``.

``Query`` and ``Write`` are chained after the standard update systems with ``connect_nodes`` (as a user's system
is); the world is filled before the tick, what ``Query`` sends is caught on its outputs, and what ``Write`` writes is
read from the world after the tick (the late ``HierarchySystem`` copies it to ``LocalToWorld`` in the same tick).
"""

import logging

import numpy as np
import pytest

from chain import make_chain
from nonoha_core.nodes.arithmetic_operation_nodes import AddNode
from nonoha_core.nodes.trigonometric_nodes import SinNode
from nonoha_game_engine.ecs import id_index
from nonoha_game_engine.query import QueryNode
from nonoha_game_engine.system_nodes import LifetimeSystem
from nonoha_game_engine.write import WriteNode

TICK = [np.array([True])]


@pytest.fixture
def chained(request):
    """``(chain, query, sent)``: a chain with a ``Query`` after the update systems; ``sent`` lists
    ``(port, values)`` in the order they went out (the ports caught are those of the query when it is made)."""
    chain = make_chain()
    request.addfinalizer(chain.close)
    query = QueryNode("q")
    chain.graph.add_node(query)
    lifetime = next(n.name for n in chain.systems if type(n) is LifetimeSystem)
    chain.graph.connect_nodes(lifetime, "step", "q", "step")
    sent = []

    def catch():
        for name, port in query.outputs.items():
            port.subscribe(1, lambda values, name=name: sent.append((name, [np.array(v) for v in values])))

    query.catch = catch
    return chain, query, sent


def _warnings(caplog):
    """The plugin's warnings, but the template's ``Inspect`` (the chain's graph is not hidden: it warns once)."""
    return [r for r in caplog.records if r.levelno == logging.WARNING and r.name.startswith("nonoha_game")
            and not r.getMessage().startswith("Inspect:")]


def _data(sent, name):
    return [values[0] for port, values in sent if port == name]


def test_the_rows_have_the_types_of_include_and_fields_and_none_of_exclude(chained):
    chain, query, sent = chained
    w = chain.world.world
    a, b, c, d = (w.create() for _ in range(4))
    for e in (a, b, c):
        w.add(e, "LocalTransform")
    for e in (a, c, d):
        w.add(e, "Renderable")
    w.add(c, "Params")
    query.set_properties({"include": "Renderable", "exclude": "Params", "fields": "LocalTransform.pos"})
    query.catch()
    chain.world.inputs["tick"].dispatch(TICK)
    # b has no Renderable, c has Params, d has no LocalTransform (the type of a field is included)
    [ids] = _data(sent, "ids")
    assert ids.tolist() == [int(a)]
    # no include and no exclude: the rows are the live entities that have the types of the fields
    w.destroy(b)
    query.set_properties({"include": "", "exclude": "", "fields": "LocalTransform.pos"})
    sent.clear()
    chain.world.inputs["tick"].dispatch(TICK)
    assert sorted(_data(sent, "ids")[0].tolist()) == sorted([int(a), int(c)])
    assert query.errors == 0


def test_the_ports_of_core_types_take_dtype_and_shape_from_the_core_schema(chained):
    chain, query, sent = chained
    w = chain.world.world
    a, b = w.create(), w.create()
    w.add([a, b], "LocalTransform", pos=np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))
    w.add([a, b], "Renderable", kind=np.array([7, 8], dtype=np.uint16))
    w.add(b, "Parent", parent=a)
    query.set_properties({"fields": "LocalTransform.pos, Renderable.kind,Parent.parent"})
    assert list(query.outputs) == ["ids", "LocalTransform_pos", "Renderable_kind", "Parent_parent", "step"]
    types = {name: [t.name for t in port.value_type_list] for name, port in query.outputs.items()}
    assert types["ids"] == ["u32"] and types["LocalTransform_pos"] == ["f32[3]"]
    assert types["Renderable_kind"] == ["u16"] and types["Parent_parent"] == ["u32"]
    query.catch()
    chain.world.inputs["tick"].dispatch(TICK)
    [ids], [pos], [kind], [parent] = (_data(sent, p) for p in ("ids", "LocalTransform_pos", "Renderable_kind",
                                                               "Parent_parent"))
    assert ids.tolist() == [int(b)]  # only b has Parent
    assert pos.dtype == np.float32 and pos.shape == (1, 3) and pos.tolist() == [[4, 5, 6]]
    assert kind.dtype == np.uint16 and kind.shape == (1,) and kind.tolist() == [8]
    assert parent.dtype == np.uint32 and parent.tolist() == [int(a)]
    assert ids.dtype == np.uint32
    # the columns sent are copies: writing them does not write the world
    pos[...] = 0
    assert w.col("LocalTransform", "pos")[int(id_index(b))].tolist() == [4, 5, 6]


def test_a_type_that_is_not_a_core_one_needs_its_port_type_written(chained):
    chain, query, sent = chained
    w = chain.world.world
    w.register("Motion", {"fields": {"vel": {"dtype": "f32", "shape": [3]}, "spin": {"dtype": "f64"}}})
    a = w.create()
    w.add(a, "Motion", vel=np.array([1, 0, 0], dtype=np.float32), spin=0.5)
    with pytest.raises(ValueError, match="not a core type"):
        query.set_properties({"fields": "Motion.vel"})
    assert list(query.outputs) == ["ids", "step"] and query.properties["fields"] == ""  # nothing changed
    with pytest.raises(ValueError, match="no field"):
        query.set_properties({"fields": "LocalTransform.speed"})  # a core type's field that is not there
    query.set_properties({"fields": "Motion.vel:f32[3],Motion.spin:f64"})
    types = {name: [t.name for t in port.value_type_list] for name, port in query.outputs.items()}
    assert types["Motion_vel"] == ["f32[3]"] and types["Motion_spin"] == ["f64"]
    query.catch()
    chain.world.inputs["tick"].dispatch(TICK)
    assert _data(sent, "Motion_vel")[0].tolist() == [[1, 0, 0]]
    assert _data(sent, "Motion_spin")[0].tolist() == [0.5]


def test_what_differs_from_the_world_sends_no_data_and_passes_the_step_with_one_warning(chained, caplog):
    chain, query, sent = chained
    w = chain.world.world
    w.register("Motion", {"fields": {"vel": {"dtype": "f32", "shape": [3]}}})
    w.add(w.create(), "Motion")
    cases = [
        {"fields": "Motion.vel:f64[3]"},  # another dtype
        {"fields": "Motion.vel:f32[4]"},  # another shape
        {"fields": "Motion.drift:f32"},  # a field the world's type does not have
        {"fields": "Ghost.x:f32"},  # a type the world does not have
        {"include": "", "exclude": "Ghost", "fields": "Motion.vel:f32[3]"},  # an excluded type is named too
    ]
    for props in cases:
        query.set_properties({"include": "", "exclude": "", **props})
        query.catch()
        sent.clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            chain.world.inputs["tick"].dispatch(TICK)
            chain.world.inputs["tick"].dispatch(TICK)  # the second step of the same run warns no more
        assert [port for port, _ in sent] == ["step", "step"], props
        warnings = _warnings(caplog)
        assert len(warnings) == 1 and "q:" in warnings[0].getMessage(), props
    assert query.errors == 0
    # once it matches again, data goes out (the ports are compared again after set_properties)
    query.set_properties({"exclude": "", "fields": "Motion.vel:f32[3]"})
    query.catch()
    sent.clear()
    chain.world.inputs["tick"].dispatch(TICK)
    assert [port for port, _ in sent] == ["ids", "Motion_vel", "step"]


def test_the_data_goes_out_before_the_step(chained):
    chain, query, sent = chained
    w = chain.world.world
    w.add(w.create(), "LocalTransform")
    query.set_properties({"fields": "LocalTransform.pos,LocalTransform.scale"})
    query.catch()
    seen_by_next = []
    query.outputs["step"].subscribe(2, lambda values: seen_by_next.append([p for p, _ in sent]))
    chain.world.inputs["tick"].dispatch(TICK)
    chain.world.inputs["tick"].dispatch(TICK)
    order = [port for port, _ in sent]
    assert order == ["ids", "LocalTransform_pos", "LocalTransform_scale", "step"] * 2
    # what is chained after the query has all the data of its step when the step comes
    assert seen_by_next[0] == ["ids", "LocalTransform_pos", "LocalTransform_scale", "step"]
    assert query.step.phase == 1 and query.errors == 0


# -- Write --


@pytest.fixture
def written(request):
    """``(chain, write)``: a chain with a ``Write`` after the update systems (its data is sent on its inputs)."""
    chain = make_chain()
    request.addfinalizer(chain.close)
    write = WriteNode("w")
    chain.graph.add_node(write)
    lifetime = next(n.name for n in chain.systems if type(n) is LifetimeSystem)
    chain.graph.connect_nodes(lifetime, "step", "w", "step")
    return chain, write


def _send(write, ids, **data):
    write.inputs["ids"].dispatch([np.asarray(ids, dtype=np.uint32)])
    for port, values in data.items():
        write.inputs[port].dispatch([np.asarray(values)])


def _pos(w, *ids):
    return w.col("LocalTransform", "pos")[id_index(np.asarray(ids, dtype=np.uint32)).astype(np.intp)]


def test_query_a_computation_and_write_write_back_in_the_same_tick_and_late_copies_it(chained):
    chain, query, sent = chained
    w = chain.world.world
    a, b = w.create(), w.create()
    start = np.array([[0.5, 1, 2], [-1, 0, 3]], dtype=np.float32)
    w.add([a, b], "LocalTransform", pos=start)
    w.add([a, b], "LocalToWorld")
    query.set_properties({"fields": "LocalTransform.pos"})
    sin, add, write = SinNode("sin"), AddNode("add"), WriteNode("w")
    sin.set_properties({"in_type": "f32[3]"})
    add.set_properties({"in_types": "f32[3],f32[3]"})
    add.inputs["values"].dispatch_flags[1] = True  # the sum goes out when its second value comes
    write.set_properties({"fields": "LocalTransform.pos"})
    g = chain.graph
    for node in (sin, add, write):
        g.add_node(node)
    g.connect_nodes("q", "LocalTransform_pos", "sin", "in")
    g.connect_nodes("sin", "out", "add", "values.0")
    g.connect_nodes("q", "LocalTransform_pos", "add", "values.1")
    g.connect_nodes("add", "value", "w", "LocalTransform_pos")
    g.connect_nodes("q", "ids", "w", "ids")
    g.connect_nodes("q", "step", "w", "step")
    chain.world.inputs["tick"].dispatch(TICK)
    want = start + np.sin(start)  # pos + sin(pos), in f32
    assert np.allclose(_pos(w, a, b), want)
    # the late HierarchySystem of the same tick saw what was written
    ltw = w.col("LocalToWorld", "pos")[id_index(np.asarray([a, b], dtype=np.uint32)).astype(np.intp)]
    assert np.allclose(ltw, want)
    assert write.errors == 0 and query.errors == 0


def test_a_computation_in_f64_is_written_to_an_f32_column_through_input_types(chained):
    chain, query, sent = chained
    w = chain.world.world
    a = w.create()
    w.add(a, "LocalTransform", pos=np.array([0.25, 0.5, 1], dtype=np.float32))
    query.set_properties({"fields": "LocalTransform.pos"})
    sin, write = SinNode("sin"), WriteNode("w")
    sin.set_properties({"in_type": "f64[3]"})  # f32[3] -> f64[3] widens, so the edge connects
    write.set_properties({"fields": "LocalTransform.pos"})
    g = chain.graph
    g.add_node(sin)
    g.add_node(write)
    g.connect_nodes("q", "LocalTransform_pos", "sin", "in")
    with pytest.raises(ValueError, match="not connectable"):
        g.connect_nodes("sin", "out", "w", "LocalTransform_pos")  # f64[3] -> f32[3] narrows: no edge
    write.set_properties({"input_types": "f64[3]"})
    assert [t.name for t in write.inputs["LocalTransform_pos"].value_type_list] == ["f64[3]"]
    g.connect_nodes("sin", "out", "w", "LocalTransform_pos")
    g.connect_nodes("q", "ids", "w", "ids")
    g.connect_nodes("q", "step", "w", "step")
    chain.world.inputs["tick"].dispatch(TICK)
    column = w.col("LocalTransform", "pos")
    assert column.dtype == np.float32
    assert np.allclose(_pos(w, a)[0], np.sin(np.array([0.25, 0.5, 1])), atol=1e-6)
    # what cannot be cast to the column as same_kind, another shape, or another count is not taken
    for bad, match in (("c128[3]", "same_kind"), ("f64[4]", "shape"), ("f64[3],f64[3]", "types for 1 fields"),
                       ("text", "not a port type")):
        with pytest.raises(ValueError, match=match):
            write.set_properties({"input_types": bad})
        assert write.properties["input_types"] == "f64[3]"  # nothing changed
    assert write.errors == 0


def test_dead_entities_and_entities_without_the_type_are_passed_over(written):
    chain, write = written
    w = chain.world.world
    a, b, c, d = (w.create() for _ in range(4))
    w.add([a, b, d], "LocalTransform")
    w.destroy(b)
    e = w.create()  # takes b's row again, with a new version
    w.add(e, "LocalTransform")
    write.set_properties({"fields": "LocalTransform.pos"})
    values = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]], dtype=np.float32)
    _send(write, [a, b, c, d], LocalTransform_pos=values)  # b is dead (its row is e's now), c has no LocalTransform
    chain.world.inputs["tick"].dispatch(TICK)
    assert _pos(w, a).tolist() == [[1, 1, 1]] and _pos(w, d).tolist() == [[4, 4, 4]]
    assert _pos(w, e).tolist() == [[0, 0, 0]]  # the stale id of b did not write e
    assert not w.has("LocalTransform")[int(id_index(c))]
    assert w.col("LocalTransform", "pos")[int(id_index(c))].tolist() == [0, 0, 0]  # c's row of the column is untouched
    assert write.errors == 0


def test_nothing_is_written_when_the_rows_are_not_as_many_as_the_ids(written, caplog):
    chain, write = written
    w = chain.world.world
    a, b = w.create(), w.create()
    w.add([a, b], "LocalTransform")
    write.set_properties({"fields": "LocalTransform.pos,LocalTransform.scale"})
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            _send(write, [a, b], LocalTransform_pos=np.ones((3, 3), dtype=np.float32),
                  LocalTransform_scale=np.full((2, 3), 2, dtype=np.float32))
            chain.world.inputs["tick"].dispatch(TICK)
    assert _pos(w, a, b).tolist() == [[0, 0, 0]] * 2
    assert w.col("LocalTransform", "scale")[int(id_index(a))].tolist() == [1, 1, 1]  # the other field neither
    assert write.errors == 2
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and "w:" in warnings[0].getMessage()
    # the data was dropped: the next step writes nothing
    chain.world.inputs["tick"].dispatch(TICK)
    assert write.errors == 2


def test_one_step_writes_once(written):
    chain, write = written
    w = chain.world.world
    a = w.create()
    w.add(a, "LocalTransform")
    write.set_properties({"fields": "LocalTransform.pos"})
    _send(write, [a], LocalTransform_pos=[[1, 2, 3]])
    _send(write, [a], LocalTransform_pos=[[4, 5, 6]])  # what came last before the step is held
    chain.world.inputs["tick"].dispatch(TICK)
    assert _pos(w, a).tolist() == [[4, 5, 6]]
    w.col("LocalTransform", "pos")[int(id_index(a))] = [7, 7, 7]
    chain.world.inputs["tick"].dispatch(TICK)  # no data came: the data of the last step is not written again
    assert _pos(w, a).tolist() == [[7, 7, 7]]
    write.inputs["ids"].dispatch([np.array([a], dtype=np.uint32)])  # ids only: no field's data, nothing written
    chain.world.inputs["tick"].dispatch(TICK)
    assert _pos(w, a).tolist() == [[7, 7, 7]] and write.errors == 0


def test_a_step_of_publish_writes_nothing(caplog):
    chain = make_chain()
    try:
        w = chain.world.world
        a = w.create()
        w.add(a, "LocalTransform")
        write = WriteNode("w")
        write.set_properties({"fields": "LocalTransform.pos"})
        chain.graph.add_node(write)
        chain.graph.connect_nodes(chain.world.name, "publish", "w", "step")
        passed = []
        write.outputs["step"].subscribe(1, lambda values: passed.append(1))
        _send(write, [a], LocalTransform_pos=[[1, 2, 3]])
        with caplog.at_level(logging.WARNING):
            chain.world.inputs["tick"].dispatch(TICK)
            chain.world.inputs["tick"].dispatch(TICK)
        assert _pos(w, a).tolist() == [[0, 0, 0]]
        assert len(passed) == 2  # the step is passed on
        warnings = _warnings(caplog)
        assert len(warnings) == 1 and "phase 3" in warnings[0].getMessage()
        assert write.errors == 0
    finally:
        chain.close()
