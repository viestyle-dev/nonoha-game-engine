"""The chain read by ``NodeFlow`` as a definition: the three templates copied into a flow, the hidden graph given a chain
``Query`` -> core computation nodes (``Sin``, ``Add``: pos + sin(pos)) -> ``Write``. The ``Inspect`` and the graph's
ports ``edit``, ``select``, ``edited`` and ``inspect`` come from the template; here the ``Inspect`` is only
let send at any step (``max_hz`` 1000: the tests tick one after another). The templates themselves are not changed. ``chain_flow`` is also what a check against a running engine loads."""

import asyncio
import json
import shutil
import time

import numpy as np

from chain import TEMPLATES
from test_template import load_flow

TICK = [np.array([True])]
TEMPLATE_NAMES = ("world", "face", "face_full")


def chain_flow(vnf, flags=True):
    """Write a flow of the three templates into ``vnf``; the hidden one (``world``) gets the chain's nodes. ``flags``:
    whether the definition stores the dispatch flags of ``Add.values`` (the sum goes out when its second value comes)."""
    for name in TEMPLATE_NAMES:
        shutil.copytree(TEMPLATES / f"{name}.vng", vnf / "graphs" / f"{name}.vng")
    path = vnf / "graphs" / "world.vng" / "graph.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    add = {"type": "Add", "properties": {"in_types": "f32[3],f32[3]"}}
    if flags:
        add["inputs"] = {"values": {"dispatch_flags": [False, True]}}
    graph["nodes"].update({
        "Query": {"type": "Query", "properties": {"fields": "LocalTransform.pos"}},
        "Sin": {"type": "Sin", "properties": {"in_type": "f32[3]"}},
        "Add": add,
        "Write": {"type": "Write", "properties": {"fields": "LocalTransform.pos"}},
    })
    graph["nodes"]["Inspect"]["properties"]["max_hz"] = 1000.0  # the template's keeps its default (2)
    graph["edges"] += [{"source": s, "target": t} for s, t in (
        ("LifetimeSystem.step", "Query.step"),
        # one output to two values of one input is refused by the engine ("Port is already connected")
        ("Query.LocalTransform_pos", "Sin.in"), ("Sin.out", "Add.values.0"), ("Query.LocalTransform_pos", "Add.values.1"),
        ("Add.value", "Write.LocalTransform_pos"), ("Query.ids", "Write.ids"), ("Query.step", "Write.step"),
    )]
    path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    (vnf / "flow.json").write_text(json.dumps({"graphs": list(TEMPLATE_NAMES)}), encoding="utf-8")
    return vnf


def _str(text):
    return [np.array([text], dtype=np.dtypes.StringDType())]


def _texts(sent):
    return [json.loads(str(np.asarray(v[0]).ravel()[0])) for v in sent if str(np.asarray(v[0]).ravel()[0])]


def _create_one(graph):
    """Send one bundle on the graph's input ``edit`` and tick the world by hand (no clock has run yet)."""
    bundle = {"seq": 1, "ops": [{"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [1, 2, 3]}}}]}
    graph.inputs["edit"].dispatch(_str(json.dumps(bundle)))
    graph.get_node("World").inputs["tick"].dispatch(TICK)


def _pos(world, i):
    w = world.world
    return w.col("LocalTransform", "pos")[int(w.indices(np.asarray([i], dtype=np.uint32))[0])]


def test_the_hidden_graph_of_a_flow_of_the_templates_answers_edit_with_edited_and_inspect(tmp_path):
    vnf = chain_flow(tmp_path / "chain.vnf")

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(vnf)
        try:
            assert [flow.is_hidden(n) for n in TEMPLATE_NAMES] == [True, False, False]
            graph = flow.get_graph("world")
            edited, inspected = [], []
            graph.outputs["edited"].subscribe(1, edited.append)
            graph.outputs["inspect"].subscribe(1, inspected.append)
            _create_one(graph)
            [reply] = _texts(edited)
            assert reply["seq"] == 1 and reply["ok"] is True and list(reply["ids"]) == ["a"]
            a = int(reply["ids"]["a"])
            [doc] = _texts(inspected)
            assert doc["count"] == 1 and [e["id"] for e in doc["entities"]] == [a]
            graph.inputs["select"].dispatch(_str(json.dumps([a])))
            time.sleep(0.01)  # max_hz is read against the step's time, the clock's
            graph.get_node("World").inputs["tick"].dispatch(TICK)
            doc = _texts(inspected)[-1]
            assert list(doc["selected"]) == [str(a)] and "LocalTransform" in doc["selected"][str(a)]
            for name in ("Query", "Write", "Inspect"):
                assert graph.get_node(name).errors == 0
        finally:
            await flow.shut_down()

    asyncio.run(run())


def test_the_dispatch_flags_of_a_core_input_of_many_values_come_only_from_the_definition(tmp_path):
    """``Add.values.N`` read from a definition: the flags the definition stores are set by ``NodeFlow`` (no hand of the
    test), and the chain writes back in the tick; with none stored, every flag is off and nothing is written."""

    async def run(flags):
        flow = load_flow()
        await flow.load_node_flow_from_path(chain_flow(tmp_path / f"chain-{flags}.vnf", flags=flags))
        try:
            graph = flow.get_graph("world")
            edited = []
            graph.outputs["edited"].subscribe(1, edited.append)
            _create_one(graph)
            a = int(_texts(edited)[0]["ids"]["a"])
            return list(graph.get_node("Add").inputs["values"].dispatch_flags), _pos(graph.get_node("World"), a).tolist()
        finally:
            await flow.shut_down()

    start = np.array([1, 2, 3], dtype=np.float32)
    flags, pos = asyncio.run(run(True))
    assert flags == [False, True] and np.allclose(pos, start + np.sin(start))  # written in the tick it was made
    assert asyncio.run(run(False)) == ([False, False], [1.0, 2.0, 3.0])


def _fields_off_and_back(tmp_path, node_name, edges):
    """Take the field off ``node_name``'s ``fields`` and put it back, in a running flow read once (no graph read
    again). Returns, at each stage (made, off, back), the validity of ``edges`` (as ``GET …/edges`` reads it), the
    port names of the node's side, and the entity's pos after a tick."""

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(chain_flow(tmp_path / f"{node_name}.vnf"))
        try:
            graph = flow.get_graph("world")
            node, world = graph.get_node(node_name), graph.get_node("World")
            side = node.outputs if node_name == "Query" else node.inputs
            edited = []
            graph.outputs["edited"].subscribe(1, edited.append)
            _create_one(graph)
            a = int(_texts(edited)[0]["ids"]["a"])
            seen = [([graph._edges[e].valid for e in edges], list(side), _pos(world, a).tolist())]
            for fields in ("", "LocalTransform.pos"):
                node.set_properties({"fields": fields})
                valid = [graph._edges[e].valid for e in edges]
                world.inputs["tick"].dispatch(TICK)
                seen.append((valid, list(side), _pos(world, a).tolist()))
            return seen, node.errors
        finally:
            await flow.shut_down()

    return asyncio.run(run())


def _sin_steps(n):
    pos = np.array([1, 2, 3], dtype=np.float32)
    out = [pos.copy()]
    for _ in range(n):
        pos = (pos + np.sin(pos)).astype(np.float32)
        out.append(pos.copy())
    return out


def test_a_query_field_taken_off_leaves_its_edges_invalid_and_put_back_delivers_without_reading_the_graph_again(
        tmp_path):
    """Output side: the port goes with ``remove_node_output_port`` (its two edges ``valid: false``, nothing written),
    and comes back with ``add_node_output_port`` (valid, written in the next tick); the order stays ids, field, step."""
    edges = [("Query.LocalTransform_pos", "Sin.in"), ("Query.LocalTransform_pos", "Add.values.1")]
    seen, errors = _fields_off_and_back(tmp_path, "Query", edges)
    made, off, back = seen
    _, p1, p2 = _sin_steps(2)
    assert made[0] == [True, True] and made[1] == ["ids", "LocalTransform_pos", "step"] and np.allclose(made[2], p1)
    assert off[0] == [False, False] and off[1] == ["ids", "step"] and np.allclose(off[2], p1)  # not written
    assert back[0] == [True, True] and back[1] == ["ids", "LocalTransform_pos", "step"] and np.allclose(back[2], p2)
    assert errors == 0


def test_a_write_field_taken_off_leaves_its_edge_invalid_and_put_back_delivers_without_reading_the_graph_again(
        tmp_path):
    """Input side: the port goes with ``remove_node_input_port`` (its edge ``valid: false``, nothing written), and
    comes back with ``add_node_input_port`` (valid, written in the next tick); the order stays step, ids, field, and the
    engine's property inputs (``@fields``) are not lost."""
    edges = [("Add.value", "Write.LocalTransform_pos")]
    seen, errors = _fields_off_and_back(tmp_path, "Write", edges)
    made, off, back = seen
    _, p1, p2 = _sin_steps(2)
    props = [n for n in made[1] if n.startswith("@")]  # the engine's property inputs stay, after the node's ports
    assert "@fields" in props
    assert made[0] == [True] and made[1] == ["step", "ids", "LocalTransform_pos", *props] and np.allclose(made[2], p1)
    assert off[0] == [False] and off[1] == ["step", "ids", *props] and np.allclose(off[2], p1)  # not written
    assert back[0] == [True] and back[1] == ["step", "ids", "LocalTransform_pos", *props] and np.allclose(back[2], p2)
    assert errors == 0
