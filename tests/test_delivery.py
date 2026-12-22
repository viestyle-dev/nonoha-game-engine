"""Delivery: the node that sends what goes out of a world, as a system of the publish phase.

Most tests here give the Delivery its steps by hand, after a tick of a World that has no chain (nothing listens to its
outputs). The World is put in the table (``_do_activate``) and taken out at the end of each test (``_do_finalize``).
"""

import copy
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from nonoha_core.node_registry import NodeRegistry

from nonoha_game_engine import register_nodes, snapshot, worlds
from nonoha_game_engine.delivery import DeliveryNode
from nonoha_game_engine.publisher import OUTPUTS, Publisher
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.systems import Context
from nonoha_game_engine.step import PHASE_PUBLISH, PHASE_UPDATE, make_step
from nonoha_game_engine.world_node import WorldNode

from chain import Folder, edit, fill_table, make_chain, names, put_resources, resource_table
from test_golden import CATALOG, EPOCHS, Clock, same_as_record, story
from test_snapshot import world_with


def publish_step(node, phase=PHASE_PUBLISH):
    ctx = node.ctx
    return make_step(node.world_id, node.epoch, ctx.tick, phase, ctx.now, ctx.dt)


@pytest.fixture
def world():
    """A World in the table; taken out at the end of the test."""
    made = []

    def make(name="w"):
        node = WorldNode(name)
        node._do_activate()
        made.append(node)
        return node

    yield make
    for node in made:
        node._do_finalize()


def test_a_second_delivery_on_the_same_publish_sends_the_recorded_bytes_too(monkeypatch):
    """The story of the golden record, told to a chain with two Deliveries on the World's ``publish``. What is
    recorded is what the second one sends: each Delivery holds its own state, and none writes to the world."""
    def second(chain):
        delivery = DeliveryNode("Delivery2")
        chain.graph.add_node(delivery)
        chain.graph.connect_nodes("World", "publish", "Delivery2", "step")
        return delivery

    got = story(monkeypatch, sender=second)
    assert got["epochs"] == EPOCHS[:2]
    same_as_record(got)


def test_delivery_has_the_outputs_and_limits_of_the_delivery():
    d = DeliveryNode("d")
    assert list(d.outputs) == ["step", "scene", "scene_full", "signals", "catalog", "stats"] == ["step", *OUTPUTS]
    types = {port: [t.name for t in d.outputs[port].value_type_list] for port in d.outputs}
    assert types == {"step": ["u32[4]", "f64[2]"], "scene": list(snapshot.SCENE_TYPES),
                     "scene_full": list(snapshot.SCENE_TYPES), "signals": list(snapshot.SIGNALS_TYPES),
                     "catalog": ["str"], "stats": ["f32[8]"]}
    assert d.properties == {"max_public_entities": 64, "scene_max_hz": 2.0, "keyframe_s": 10.0, "signals_hz": 5.0,
                            "globals_n": 4}
    registry = NodeRegistry()
    register_nodes(registry)
    assert isinstance(registry.create_node("Delivery", "d2"), DeliveryNode)


def test_delivery_runs_only_in_publish_and_passes_the_step_on(world):
    node, d = world(), DeliveryNode("d")
    sent, passed = [], []
    d.outputs["catalog"].subscribe(1, lambda v: sent.append(v))
    d.outputs["step"].subscribe(1, lambda v: passed.append(v))
    node.inputs["tick"].dispatch([np.array([True])])
    d.inputs["step"].dispatch(publish_step(node, PHASE_UPDATE))
    assert not sent and len(passed) == 1  # another phase: not run, passed on
    d.inputs["step"].dispatch(publish_step(node))
    assert len(sent) == 1 and len(passed) == 2


def test_catalog_goes_out_again_on_resources_rev_and_on_its_own_properties(world, tmp_path):
    node, d = world(), DeliveryNode("d")
    node.parent_graph = SimpleNamespace(persist=Folder(tmp_path), notify_properties_changed=lambda n: None)
    node.activate()  # the data folder (no table yet: the empty one)
    docs = []
    d.outputs["catalog"].subscribe(1, lambda v: docs.append(json.loads(str(np.asarray(v[0])[0]))))

    def tick():
        node.inputs["tick"].dispatch([np.array([True])])
        d.inputs["step"].dispatch(publish_step(node))

    tick()
    tick()
    assert len(docs) == 1
    put_resources(tmp_path, {"format": 1, "kinds": ["none", "a"]})
    edit(node, {"op": "reload"})  # ctx.resources_rev + 1
    tick()
    assert len(docs) == 2 and docs[-1]["kinds"] == ["none", "a"]
    d.set_properties({"globals_n": 2})
    tick()
    assert len(docs) == 3 and docs[-1]["limits"]["globals_n"] == 2
    with pytest.raises(ValueError):
        d.set_properties({"globals_n": 17})
    assert d.properties["globals_n"] == 2


def test_a_new_epoch_starts_again_from_a_keyframe_at_rev_1(request):
    chain = make_chain()  # the systems too: the request must become a row of the scene
    request.addfinalizer(chain.close)
    node, d = chain.world, chain.delivery
    fill_table(node.ctx, CATALOG)
    clock = node._clock = Clock()
    heads = []
    d.outputs["scene"].subscribe(1, lambda v: heads.append(np.asarray(v[0]).tolist()[0]))

    def tick(dt=0.6):
        clock.t += dt
        node.inputs["tick"].dispatch([np.array([True])])

    tick()
    node.inputs["spawn"].dispatch([names([1]), np.zeros((1, 3), np.float32), np.zeros((1, 4), np.float32)])
    tick()
    first = node.epoch
    assert heads == [[2, first, 1, 0], [2, first, 2, 1]]  # a keyframe at rev 1, then the change at rev 2
    node.set_properties({"capacity": 32})  # a new world: a new epoch, the same number in the table
    assert node.epoch != first and worlds.get(node.world_id, node.epoch) is not None
    tick()
    assert heads[-1] == [2, node.epoch, 1, 0]


def test_no_world_sends_nothing(world):
    d = DeliveryNode("d")
    sent = []
    for port in OUTPUTS:
        d.outputs[port].subscribe(1, lambda v: sent.append(v))
    d.inputs["step"].dispatch(make_step(0xFFFF, 1, 1, PHASE_PUBLISH, 0.0, 0.0))
    assert not sent


def _chain_with_bodies(request):
    """A chain whose World has the catalog of the record and two bodies of prefab 0 (each with a child)."""
    chain = make_chain()
    request.addfinalizer(chain.close)
    node = chain.world
    fill_table(node.ctx, CATALOG)
    clock = node._clock = Clock()
    node.inputs["spawn"].dispatch([names([0, 1]), np.zeros((2, 3), np.float32),
                                   np.ones((2, 4), np.float32)])
    return chain, clock


def _plain_object(o):
    """An object of ctx (the prefab table) as its fields that are not functions."""
    return {k: v for k, v in vars(o).items() if not callable(v)}


def _world_state(entry):
    """The bytes of the world (alive, versions, each component's ``has`` and columns) and a copy of the ctx's fields."""
    w = entry.world
    parts = [w.alive.tobytes(), w.versions.tobytes()]
    for name in sorted(w.types):
        t = w.types[name]
        parts += [t.has.tobytes(), *(t.columns[f].tobytes() for f in sorted(t.columns))]
    fields = {k: (v.tobytes() if isinstance(v, np.ndarray) else json.dumps(v, sort_keys=True, default=_plain_object))
              for k, v in vars(entry.ctx).items()}
    return b"".join(parts), fields


def test_the_publish_phase_does_not_write_the_world_or_ctx(request):
    """The world and the ctx are looked at just before and just after the Delivery's ``run`` (the only node of
    publish), over ticks that send a keyframe, changes and the end of a body's life."""
    chain, clock = _chain_with_bodies(request)
    node, d = chain.world, chain.delivery
    inner, looked, sent = d.run, [], []

    def run(world, ctx):
        entry = worlds.get(node.world_id, node.epoch)
        assert entry.world is world and entry.ctx is ctx and ctx.phase == PHASE_PUBLISH
        before = _world_state(entry)
        inner(world, ctx)
        looked.append((before, _world_state(entry)))

    d.run = run
    d.outputs["scene"].subscribe(1, sent.append)
    for dt in (0.0, 0.6, 0.6, 2.5):  # prefab 0 lives 3 s: it ends at the last tick
        clock.t += dt
        node.inputs["tick"].dispatch([np.array([True])])
    assert len(looked) == 4 and len(sent) >= 2  # it ran at each tick and did send
    for i, (before, after) in enumerate(looked):
        assert before == after, f"tick {i + 1}: the publish phase wrote to the world or ctx"
    assert d.errors == 0


def test_two_deliveries_on_one_world_send_the_same_values(request):
    chain, clock = _chain_with_bodies(request)
    second = DeliveryNode("Delivery2")
    chain.graph.add_node(second)
    chain.graph.connect_nodes(chain.world.name, "publish", "Delivery2", "step")
    got = {chain.delivery: [], second: []}
    for d, out in got.items():
        for port in OUTPUTS:
            d.outputs[port].subscribe(1, lambda v, port=port, out=out: out.append(
                (port, [(np.asarray(x).dtype.str, np.asarray(x).shape, np.asarray(x).tobytes()) for x in v])))
    for dt in (0.0, 0.6, 0.6, 2.5):
        clock.t += dt
        chain.world.inputs["tick"].dispatch([np.array([True])])
    def same_part(sent):  # stats[0:3] are times of this process (as in the golden record, only [3:8] is compared)
        return [(p, [(t, s, b[12:]) for t, s, b in v] if p == "stats" else v) for p, v in sent]

    first = got[chain.delivery]
    assert {p for p, _ in first} == set(OUTPUTS)  # each port sent at least once
    assert same_part(got[second]) == same_part(first)
    assert chain.delivery.errors == second.errors == 0


def _publish_for(world, seconds=3.0, dt=0.1):
    """What a Publisher sends from ``world`` over ``seconds`` of ticks: [(port, [bytes of each value])]."""
    sent = []
    pub = Publisher(lambda port, values: sent.append((port, [np.asarray(v).tobytes() for v in values])))
    ctx = Context(resources=resource_table(CATALOG))
    for k in range(int(round(seconds / dt)) + 1):
        if k == 12:
            world.col("Params", "values")[:] += 1  # a change: a scene with rev 2
        pub.publish(world, ctx, 1, k + 1, k * dt, perf=lambda: 0.0)
    return sent


def test_a_world_whose_scene_type_is_not_public_sends_no_scene(caplog):
    """Each type of SCENE_FORM in turn without ``public``: no scene and no scene_full, one warning, and signals,
    catalog and stats go out."""
    for name in snapshot.SCENE_COMPONENTS:
        spec = copy.deepcopy(SCHEMA)
        spec["components"][name]["public"] = False
        w, _ = world_with(3, spec)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="nonoha_game_engine.publisher"):
            ports = [p for p, _ in _publish_for(w)]
        warnings = [r for r in caplog.records if "not sent" in r.getMessage()]
        assert len(warnings) == 1 and name in warnings[0].getMessage(), name
        assert "scene" not in ports and "scene_full" not in ports, name
        assert ports.count("catalog") == 1 and ports.count("signals") >= 10 and "stats" in ports, name


def test_a_public_type_added_does_not_change_the_scene_bytes():
    """A world with more public types (and their values on the same entities) sends the same scene bytes."""
    w, _ = world_with(4)
    spec = copy.deepcopy(SCHEMA)
    spec["components"]["Speed"] = {"fields": {"value": {"dtype": "f32", "shape": [3]}}, "public": True}
    spec["components"]["Tag"] = {"fields": {}, "public": True}
    more, ids = world_with(4, spec)
    more.add(ids, "Speed", value=np.ones((4, 3), dtype=np.float32))
    more.add(ids, "Tag")

    def scenes(sent):
        return [(p, v) for p, v in sent if p in ("scene", "scene_full")]

    plain = scenes(_publish_for(w))
    assert len(plain) >= 4  # keyframe, change (scene and scene_full each)
    assert scenes(_publish_for(more)) == plain
