"""The template graphs (nonoha_game_engine/templates/): a hidden world, its public face and the face's whole-scene twin.

A user copies the three folders into the graphs of a flow and renames them (the faces name the hidden graph in
``graph_name``). Here they are copied as they are, listed in a flow.json and loaded the way the engine loads a flow.
"""

import asyncio
import json
import shutil

import numpy as np
import pytest

from chain import EDGES, NODES, TEMPLATES, make_chain, template

SCENE = ["u32[4]", "u32", "u32", "u16[2]", "f32[2]", "i16[10]", "f32[4]"]
SIGNALS = ["u32[2]", "f64", "f32"]
NAMES = ["world", "face", "face_full"]  # the order to load them in: the hidden graph before its faces


def test_the_templates_are_the_three_graphs():
    assert sorted(p.name for p in TEMPLATES.iterdir() if p.is_dir()) == sorted(f"{n}.vng" for n in NAMES)
    for name in NAMES:
        assert [p.name for p in (TEMPLATES / f"{name}.vng").iterdir()] == ["graph.json"], name


def test_the_world_template_holds_the_chain_and_every_value_is_the_engines_default():
    world = template("world")
    assert world["hidden"] is True and list(world["inputs"]) == ["edit", "select"]
    assert NODES == {"World": "World", "SpawnerSystem": "SpawnerSystem", "TimedSystem": "TimedSystem",
                     "LifetimeSystem": "LifetimeSystem", "HierarchySystem": "HierarchySystem", "Delivery": "Delivery",
                     "Inspect": "Inspect"}
    assert EDGES == [("World", "update", "SpawnerSystem", "step"), ("SpawnerSystem", "step", "TimedSystem", "step"),
                     ("TimedSystem", "step", "LifetimeSystem", "step"), ("World", "late", "HierarchySystem", "step"),
                     ("World", "publish", "Delivery", "step"), ("Delivery", "step", "Inspect", "step")]
    # the graph is loaded, clocked, and what leaves it comes from the Delivery (and the editor's ports, below)
    assert world["nodes"]["Loaded"]["type"] == "GraphLoaded" and world["nodes"]["StepClock"]["type"] == "HiResClock"
    assert {"source": "Loaded.loaded", "target": "StepClock.enabled"} in world["edges"]
    assert {"source": "StepClock.tick", "target": "World.tick"} in world["edges"]
    out = [e for e in world["edges"] if e["target"].startswith(".") and e["source"].startswith("Delivery.")]
    delivered = ["scene", "scene_full", "signals", "catalog", "stats"]
    assert [(e["source"], e["target"]) for e in out] == [(f"Delivery.{n}", f".{n}") for n in delivered]
    assert {n: o["types"] for n, o in world["outputs"].items()} == {
        "scene": SCENE, "scene_full": SCENE, "signals": SIGNALS, "catalog": ["str"], "stats": ["f32[8]"],
        "edited": ["str"], "inspect": ["str"]}
    # no value is written: each node starts with its own defaults (only the faces name the graph they show)
    for name in NAMES:
        for node_name, node in template(name)["nodes"].items():
            expected = {"graph_name": "world"} if node["type"] == "GraphProxy" else {}
            assert node["properties"] == expected, (name, node_name)


def test_the_world_template_holds_the_editors_ports_and_an_inspect_after_the_delivery():
    """The editor talks to the hidden graph only through its ports: the inputs ``edit`` (to the World) and
    ``select`` (to the Inspect), the outputs ``edited`` (the World's replies) and ``inspect``, beside ``catalog`` and
    ``scene_full`` that were there. The Inspect keeps its defaults (``max_hz`` 2)."""
    world = template("world")
    assert world["nodes"]["Inspect"] == {"type": "Inspect", "properties": {}}
    assert {n: p["types"] for n, p in world["inputs"].items()} == {"edit": ["str"], "select": ["str"]}
    assert {"edited", "inspect", "catalog", "scene_full"} <= set(world["outputs"])
    edges = [(e["source"], e["target"]) for e in world["edges"]]
    for edge in (("Delivery.step", "Inspect.step"), (".edit", "World.edit"), (".select", "Inspect.select"),
                 ("World.edited", ".edited"), ("Inspect.inspect", ".inspect")):
        assert edges.count(edge) == 1, edge
    assert [t for s, t in edges if s.startswith(".")] == ["World.edit", "Inspect.select"]


def test_the_faces_take_no_input_and_show_the_world():
    face, full = template("face"), template("face_full")
    for g in (face, full):
        assert g.get("hidden") is not True and g["inputs"] == {}
        assert not [e for e in g["edges"] if e["source"].startswith(".")]
    assert {n: o["types"] for n, o in face["outputs"].items()} == {"scene": SCENE, "signals": SIGNALS, "catalog": ["str"]}
    assert face["nodes"]["Heartbeat"]["type"] == "SignalsHeartbeat"
    assert {"source": "Proxy.signals", "target": "Heartbeat.signals"} in face["edges"]
    assert {"source": "Heartbeat.signals", "target": ".signals"} in face["edges"]
    assert full["nodes"] == {"Proxy": {"type": "GraphProxy", "properties": {"graph_name": "world"}}}
    assert full["edges"] == [{"source": "Proxy.scene_full", "target": ".scene"}]


def test_the_chain_of_the_tests_is_the_templates_and_steps():
    chain = make_chain()
    try:
        assert [type(s).NODE_TYPE for s in chain.systems] == ["SpawnerSystem", "TimedSystem", "LifetimeSystem",
                                                              "HierarchySystem", "Inspect"]
        got = []
        chain.delivery.outputs["scene"].subscribe(1, got.append)
        chain.world.inputs["tick"].dispatch([np.array([True])])
        assert got and got[0][0].tolist() == [[2, chain.world.epoch, 1, 0]]
    finally:
        chain.close()


def load_flow():
    import nonoha_core.nodes
    from nonoha_core.node_registry import NodeRegistry
    pytest.importorskip("nonoha_engine")  # a whole flow needs the engine itself: run in an environment that has nonoha-engine
    from nonoha_engine.node_flow.node_flow import NodeFlow
    from nonoha_engine.node_flow.nodes import clock_nodes

    import nonoha_game_engine

    registry = NodeRegistry()
    nonoha_core.nodes.register_nodes(registry)
    registry.register_node("HiResClock", clock_nodes.HiResClockNode)
    nonoha_game_engine.register_nodes(registry)
    return NodeFlow(registry)


def test_copied_into_a_flow_and_loaded_in_the_engine_the_face_gives_the_scene(tmp_path):
    vnf = tmp_path / "copy.vnf"
    for name in NAMES:
        shutil.copytree(TEMPLATES / f"{name}.vng", vnf / "graphs" / f"{name}.vng")
    (vnf / "flow.json").write_text(json.dumps({"graphs": NAMES}), encoding="utf-8")

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(vnf)
        try:
            assert flow.is_hidden("world") and not flow.is_hidden("face") and not flow.is_hidden("face_full")
            face = flow.get_graph("face")
            assert dict(face.inputs) == {} and list(face.outputs) == ["scene", "signals", "catalog"]
            got = {n: [] for n in face.outputs}
            for n, port in face.outputs.items():
                port.subscribe(1, lambda values, n=n: got[n].append(values))
            world = flow.get_graph("world").get_node("World")
            assert world.is_active and world.world_id != 0
            world.inputs["tick"].dispatch([np.array([True])])  # by hand: no clock has run yet
            assert len(got["scene"]) == 1 and len(got["signals"]) == 1 and len(got["catalog"]) == 1
            assert got["scene"][0][0].tolist() == [[2, world.epoch, 1, 0]]  # a keyframe (base 0), rev 1, no rows
            catalog = json.loads(got["catalog"][0][0][0])
            assert (catalog["kinds"], catalog["prefabs"]) == (["none"], [])  # the World's default catalog
            # a request reaches the world through the chain, and the twin holds the whole scene
            world.inputs["spawn"].dispatch([np.array([0], dtype=np.uint16), np.zeros((1, 3), np.float32),
                                            np.zeros((1, 4), np.float32)])
            world.inputs["tick"].dispatch([np.array([True])])
            assert world.world.count == 0  # the empty catalog has no prefab 0: the spawner drops the request
            whole = flow.get_graph("face_full").outputs["scene"].current_values
            assert np.asarray(whole[0]).tolist()[0][:2] == [2, world.epoch]
        finally:
            await flow.shut_down()

    asyncio.run(run())
