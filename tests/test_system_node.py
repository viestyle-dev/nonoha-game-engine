"""SystemNode: how a step is received, the standard systems as a chain, and a system of a user's plugin.

The worlds here are put in the table by the test (``worlds.put``, or the World of ``make_chain``) and taken out at its
end; the table is one per process, so a test looks only at the numbers it put. The chains are made by ``make_chain``
(from the template); no test writes the template's edges again.
"""

import logging
import math

import numpy as np
import pytest

from nonoha_core.node import BaseNodeGraph
from nonoha_core.node_registry import NodeRegistry

from nonoha_game_engine import register_nodes, systems, worlds
from nonoha_game_engine.ecs import World
from nonoha_game_engine.step import PHASE_LATE, PHASE_PUBLISH, PHASE_UPDATE, make_step
from nonoha_game_engine.system_node import SystemNode
from nonoha_game_engine.system_nodes import (
    STANDARD_SYSTEMS,
    HierarchySystem,
    LifetimeSystem,
    SpawnerSystem,
    TimedSystem,
)
from nonoha_game_engine.schema import SCHEMA

from chain import make_chain, prefab_context
from test_golden import Clock

CATALOG = {
    "kinds": ["none", "a", "b"],
    "prefabs": [
        {"kind": "a", "duration": 2.0, "scale": [2, 2, 2], "rot": [0, math.sin(math.pi / 4), 0, math.cos(math.pi / 4)],
         "children": [{"kind": "b", "pos": [1, 0, 0], "scale": [0.5, 0.5, 0.5]}]},
        {"kind": 2, "flags": 3},
    ],
}


@pytest.fixture
def table():
    """Put entries in the table; they are taken out at the end of the test."""
    put = []

    def add(world=None, ctx=None, epoch=7):
        entry = worlds.WorldEntry(world or World(8, SCHEMA), ctx or systems.Context(), epoch)
        put.append((worlds.put(entry), entry))
        return put[-1]

    yield add
    for world_id, entry in put:
        worlds.drop(world_id, entry)


class Probe(SystemNode):
    NODE_TYPE = "Probe"
    PHASES = (PHASE_UPDATE, PHASE_LATE)

    def __init__(self, name):
        super().__init__(name)
        self.calls = []
        self.fail = False

    def run(self, world, ctx):
        self.calls.append((world, ctx))
        if self.fail:
            raise RuntimeError("on purpose")


def listen(node):
    got = []
    node.outputs["step"].subscribe(1, got.append)
    return got


# -- the order in which a step is received --

def test_a_step_runs_the_system_on_the_world_of_the_table_and_goes_on(table):
    node = Probe("p")
    got = listen(node)
    world_id, entry = table()
    step = make_step(world_id, entry.epoch, 1, PHASE_UPDATE, 0.5, 0.5)
    node.inputs["step"].dispatch(step)
    assert node.calls == [(entry.world, entry.ctx)]
    assert len(got) == 1 and [v.tolist() for v in got[0]] == [v.tolist() for v in step]
    assert node.errors == 0


def test_no_world_in_the_table_stops_the_chain(table):
    node = Probe("p")
    got = listen(node)
    world_id, entry = table(epoch=7)
    node.inputs["step"].dispatch(make_step(world_id, 8, 1, PHASE_UPDATE, 0.0, 0.0))  # another run of the world
    worlds.drop(world_id, entry)
    node.inputs["step"].dispatch(make_step(world_id, 7, 1, PHASE_UPDATE, 0.0, 0.0))  # no longer in the table
    zeros = [np.zeros((1, 4), dtype=np.uint32), np.zeros((1, 2), dtype=np.float64)]
    node.inputs["step"].dispatch(zeros)  # no step at all
    assert node.calls == [] and got == []


def test_a_phase_the_system_does_not_run_in_is_passed_on_with_one_warning(table, caplog):
    node = Probe("p")
    got = listen(node)
    world_id, entry = table()
    with caplog.at_level(logging.WARNING, logger="nonoha_game_engine.system_node"):
        for tick in (1, 2):
            node.inputs["step"].dispatch(make_step(world_id, entry.epoch, tick, PHASE_PUBLISH, 0.0, 0.0))
    assert node.calls == [] and len(got) == 2
    assert len([r for r in caplog.records if "phase 3" in r.getMessage()]) == 1


def test_an_exception_is_counted_and_the_step_goes_on(table, caplog):
    node = Probe("p")
    node.fail = True
    got = listen(node)
    world_id, entry = table()
    with caplog.at_level(logging.ERROR, logger="nonoha_game_engine.system_node"):
        for tick in (1, 2):
            node.inputs["step"].dispatch(make_step(world_id, entry.epoch, tick, PHASE_UPDATE, 0.0, 0.0))
    assert node.errors == 2 and len(node.calls) == 2 and len(got) == 2
    assert any("run failed" in r.getMessage() for r in caplog.records)


def test_a_component_named_but_not_in_the_world_is_not_run_and_the_step_goes_on(table, caplog):
    class Names(Probe):
        COMPONENTS = {"Velocity": {}}  # only a name: it is not registered

    node, known = Names("n"), Probe("k")
    known.COMPONENTS = {"LocalTransform": {}}  # a core type, by name
    got = listen(node)
    world_id, entry = table()
    rev = entry.world.schema_rev
    with caplog.at_level(logging.WARNING, logger="nonoha_game_engine.system_node"):
        for tick in (1, 2):
            for n in (node, known):
                n.inputs["step"].dispatch(make_step(world_id, entry.epoch, tick, PHASE_UPDATE, 0.0, 0.0))
    assert node.calls == [] and len(got) == 2 and node.errors == 0
    assert len(known.calls) == 2
    assert "Velocity" not in entry.world.types and entry.world.schema_rev == rev
    assert len([r for r in caplog.records if "Velocity" in r.getMessage()]) == 1


VELOCITY = {"fields": {"v": {"dtype": "f32", "shape": [3]}}}


def test_a_declared_component_is_registered_on_the_first_step(table):
    class Moves(Probe):
        COMPONENTS = {"Velocity": VELOCITY, "LocalTransform": {}}

    class Reads(Probe):
        PHASES = (PHASE_PUBLISH,)
        COMPONENTS = {"Speed": {"fields": {"s": {"dtype": "f32"}}}}  # publish only: checked, not registered

    node, reader = Moves("m"), Reads("r")
    world_id, entry = table(epoch=7)
    rev = entry.world.schema_rev
    node.inputs["step"].dispatch(make_step(world_id, 7, 1, PHASE_UPDATE, 0.0, 0.0))
    reader.inputs["step"].dispatch(make_step(world_id, 7, 1, PHASE_PUBLISH, 0.0, 0.0))
    t = entry.world.types["Velocity"]
    assert len(node.calls) == 1 and entry.world.schema_rev == rev + 1
    assert t.columns["v"].dtype == np.float32 and t.columns["v"].shape == (8, 3)
    assert reader.calls == [] and "Speed" not in entry.world.types
    # the world built again (another capacity): a new epoch, registered again in the new world
    worlds.drop(world_id, entry)
    again = worlds.WorldEntry(World(16, SCHEMA), systems.Context(), 8)
    assert worlds.put(again, world_id) == world_id
    try:
        node.inputs["step"].dispatch(make_step(world_id, 8, 1, PHASE_UPDATE, 0.0, 0.0))
        assert len(node.calls) == 2 and node.calls[1][0] is again.world
        assert again.world.types["Velocity"].columns["v"].shape == (16, 3)
    finally:
        worlds.drop(world_id, again)


def test_a_declared_component_of_another_form_is_not_run(table, caplog):
    class Other(Probe):
        COMPONENTS = {"LocalTransform": {"fields": {"pos": {"dtype": "f64", "shape": [3]}}}}

    class Bad(Probe):
        COMPONENTS = {"Tag": {"fields": {"label": {"dtype": "str"}}}}  # not a number

    node, bad = Other("o"), Bad("b")
    got = listen(node)
    world_id, entry = table()
    before = entry.world.types["LocalTransform"].spec
    rev = entry.world.schema_rev
    with caplog.at_level(logging.WARNING, logger="nonoha_game_engine.system_node"):
        for tick in (1, 2):
            for n in (node, bad):
                n.inputs["step"].dispatch(make_step(world_id, entry.epoch, tick, PHASE_UPDATE, 0.0, 0.0))
    assert node.calls == [] and bad.calls == [] and len(got) == 2 and node.errors == 0
    assert entry.world.types["LocalTransform"].spec == before and entry.world.schema_rev == rev
    assert "Tag" not in entry.world.types
    assert len([r for r in caplog.records if "another form" in r.getMessage()]) == 1
    assert len([r for r in caplog.records if "not a number" in r.getMessage()]) == 1


def test_the_base_does_not_flush_and_leaves_the_table_alone(table, monkeypatch):
    graph = BaseNodeGraph("g", {})
    flushes = []
    monkeypatch.setattr(graph, "flush_outputs", lambda *a, **k: flushes.append(1))
    node = Probe("p")
    graph.add_node(node)
    before = worlds.ids()
    node._do_activate()
    assert worlds.ids() == before
    world_id, entry = table()
    node.inputs["step"].dispatch(make_step(world_id, entry.epoch, 1, PHASE_UPDATE, 0.0, 0.0))
    node._do_finalize()
    assert len(node.calls) == 1 and flushes == []
    assert worlds.get(world_id, entry.epoch) is entry  # finalize did not take the world out


def test_the_standard_systems_are_registered_under_their_own_names():
    registry = NodeRegistry()
    register_nodes(registry)
    names = [s.NODE_TYPE for s in STANDARD_SYSTEMS]
    assert names == ["SpawnerSystem", "TimedSystem", "LifetimeSystem", "HierarchySystem"]
    assert not set(names) & set(SCHEMA["components"])  # no name of a component
    for name in names:
        meta = registry.node_definitions[name].metadata
        assert meta.category == "Game Engine"
        assert [p.name for p in meta.inputs] == ["step"] and [p.name for p in meta.outputs] == ["step"]
        assert [p.value_types for p in meta.inputs] == [["u32[4]", "f64[2]"]]
    assert (SpawnerSystem.PHASES, TimedSystem.PHASES, LifetimeSystem.PHASES, HierarchySystem.PHASES) == (
        (PHASE_UPDATE,), (PHASE_UPDATE,), (PHASE_UPDATE,), (PHASE_LATE,))


# -- the standard systems as a chain give the bytes the four functions give --

def start_world():
    w = World(16, SCHEMA)
    for prefab, pos, params in ((0, (1, 2, 3), (9, 8, 7, 6)), (1, (0, 0, 0), (1, 1, 1, 1)), (5, (0, 0, 0), (0, 0, 0, 0))):
        i = w.create()
        w.add(i, "SpawnRequest", prefab=prefab, pos=np.array(pos, dtype=np.float32), params=np.array(params, dtype=np.float32))
    return w


def world_bytes(w):
    parts = [w.alive.tobytes(), w.versions.tobytes()]
    for name in sorted(w.types):
        t = w.types[name]
        parts.append(t.has.tobytes())
        parts += [t.columns[f].tobytes() for f in sorted(t.columns)]
    return b"".join(parts)


def test_the_chain_gives_the_same_bytes_as_the_four_functions_in_a_row(table, request):
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    # the way before the chain: the four functions in a row (hierarchy too), then the commands off
    a, a_ctx = start_world(), prefab_context(CATALOG)
    expected = []
    for now in times:
        a_ctx.now = now
        for s in (systems.spawner, systems.timed, systems.lifetime, systems.hierarchy):
            s(a, a_ctx)
        a.clear_commands()
        expected.append(world_bytes(a))

    # the chain of the template: update -> Spawner -> Timed -> Lifetime; the commands off; late -> Hierarchy.
    # The steps name a world of the table (not the chain's World), so they are given by hand at the chain's heads.
    chain = make_chain()
    request.addfinalizer(chain.close)
    by_type = {type(n).NODE_TYPE: n for n in chain.systems}
    spawner, timed, lifetime, hierarchy = (by_type[cls.NODE_TYPE] for cls in STANDARD_SYSTEMS)
    b, b_ctx = start_world(), prefab_context(CATALOG)
    world_id, entry = table(b, b_ctx, epoch=3)
    ends = listen(lifetime), listen(hierarchy)
    got = []
    for tick, now in enumerate(times, 1):
        dt = now - b_ctx.now if tick > 1 else 0.0
        b_ctx.now, b_ctx.dt, b_ctx.tick = now, dt, tick
        b_ctx.phase = PHASE_UPDATE
        spawner.inputs["step"].dispatch(make_step(world_id, 3, tick, PHASE_UPDATE, now, dt))
        b.clear_commands()
        b_ctx.phase = PHASE_LATE
        hierarchy.inputs["step"].dispatch(make_step(world_id, 3, tick, PHASE_LATE, now, dt))
        got.append(world_bytes(b))

    assert [len(e) for e in ends] == [len(times), len(times)]
    assert all(n.errors == 0 for n in (spawner, timed, lifetime, hierarchy))
    assert b_ctx.dropped_spawns == a_ctx.dropped_spawns == 1  # prefab 5 is not in the catalog
    assert a.count == 1  # prefab 0 and its child ended at 2.0; prefab 1 stays
    for i, (e, g) in enumerate(zip(expected, got)):
        assert g == e, f"tick {i + 1} differs"


def record_runs(chain, nodes=None):
    """Each ``run`` of the chain's systems and Delivery appends (node type, phase, epoch) to the list returned."""
    runs = []
    for node in nodes or (*chain.systems, chain.delivery):
        def run(world, ctx, node=node, inner=node.run):
            runs.append((type(node).NODE_TYPE, node.step.phase, node.step.epoch))
            inner(world, ctx)
        node.run = run
    return runs


def test_one_tick_runs_the_chain_of_the_template_in_order(request):
    chain = make_chain()
    request.addfinalizer(chain.close)
    runs = record_runs(chain)
    chain.world.inputs["tick"].dispatch([np.array([True])])
    e = chain.world.epoch
    assert runs == [("SpawnerSystem", PHASE_UPDATE, e), ("TimedSystem", PHASE_UPDATE, e),
                    ("LifetimeSystem", PHASE_UPDATE, e), ("HierarchySystem", PHASE_LATE, e),
                    ("Delivery", PHASE_PUBLISH, e), ("Inspect", PHASE_PUBLISH, e)]
    assert chain.world.ctx.phase == 0  # between ticks


def test_a_world_built_again_in_the_middle_of_a_tick_ends_that_ticks_chains(request):
    """What the code does now (fixed here, not judged): the World sends the steps of the run the tick began with.
    When a system builds the world again (``capacity``), the steps after it name the old epoch, which is no longer in
    the table, so the rest of update, and late and publish, do not run in that tick. The next tick runs the new world."""
    chain = make_chain()
    request.addfinalizer(chain.close)
    node = chain.world
    spawner = next(n for n in chain.systems if type(n) is SpawnerSystem)
    inner = spawner.run

    def build_again(world, ctx):
        inner(world, ctx)
        if ctx.tick == 1:
            node.set_properties({"capacity": 32})

    spawner.run = build_again
    runs = record_runs(chain)
    sent = []
    chain.delivery.outputs["scene"].subscribe(1, lambda v: sent.append(np.asarray(v[0]).tolist()[0]))
    old = node.epoch
    node.inputs["tick"].dispatch([np.array([True])])
    new = node.epoch
    assert new != old and worlds.get(node.world_id, old) is None and worlds.get(node.world_id, new) is not None
    assert runs == [("SpawnerSystem", PHASE_UPDATE, old)] and sent == []
    assert node.ctx.tick == 0  # the new run has not been stepped yet
    node.inputs["tick"].dispatch([np.array([True])])
    assert [r[0] for r in runs[1:]] == ["SpawnerSystem", "TimedSystem", "LifetimeSystem", "HierarchySystem", "Delivery",
                                     "Inspect"]
    assert all(r[2] == new for r in runs[1:])
    assert sent[-1] == [2, new, 1, 0]  # the new run starts from a keyframe at rev 1
    assert all(n.errors == 0 for n in (*chain.systems, chain.delivery))


# -- a system of a user's plugin --

class Drift(SystemNode):
    NODE_TYPE = "Drift"

    def run(self, world, ctx):
        world.col("LocalTransform", "pos")[world.view("LocalTransform")] += ctx.dt * 0.1


def _user_registry():
    registry = NodeRegistry()
    registry.register_node("Drift", Drift)  # what the user's plugin writes in register_nodes
    return registry


# registered once, when this file is read (as chain.py does): the tests below do not register
USER = _user_registry()


def test_a_users_system_is_registered_chained_with_connect_nodes_and_runs_on_a_tick(request):
    assert USER.node_definitions["Drift"].metadata.category == "Game Engine"
    chain = make_chain()
    request.addfinalizer(chain.close)
    drift = USER.create_node("Drift", "drift")
    chain.graph.add_node(drift)
    lifetime = next(n.name for n in chain.systems if type(n) is LifetimeSystem)
    chain.graph.connect_nodes(lifetime, "step", "drift", "step")  # after the standard update systems
    node = chain.world
    clock = node._clock = Clock()
    w = node.world
    i = w.create()
    w.add(i, "LocalTransform", pos=np.array([1, 0, 0], dtype=np.float32))
    w.add(i, "LocalToWorld")

    node.inputs["tick"].dispatch([np.array([True])])  # dt 0
    clock.t += 0.5
    node.inputs["tick"].dispatch([np.array([True])])  # dt 0.5
    np.testing.assert_allclose(w.col("LocalTransform", "pos")[0], [1.05, 0.05, 0.05])
    np.testing.assert_allclose(w.col("LocalToWorld", "pos")[0], [1.05, 0.05, 0.05])  # late ran after it
    assert drift.step.phase == PHASE_UPDATE and drift.step.tick == 2 and drift.errors == 0


def test_the_world_writes_the_fields_of_ctx():
    from nonoha_game_engine.world_node import WorldNode

    node = WorldNode("w")
    clock = [100.0]
    node._clock = lambda: clock[0]
    node._perf = lambda: 42.0
    tick = [np.array([True])]
    assert (node.ctx.epoch, node.ctx.world_id, node.ctx.tick, node.ctx.phase) == (node.epoch, 0, 0, 0)
    assert node.ctx.globals.shape == (16,) and node.ctx.globals.dtype == np.float32
    before = worlds.ids()
    node._do_activate()
    try:
        assert node.ctx.world_id == node.world_id != 0 and node.world_id not in before
        node.inputs["tick"].dispatch(tick)
        clock[0] += 0.25
        node.inputs["tick"].dispatch(tick)
        c = node.ctx
        assert (c.tick, c.now, c.dt, c.tick_started, c.phase) == (2, 0.25, 0.25, 42.0, 0)
        node.inputs["globals"].dispatch([np.arange(16, dtype=np.float32).reshape(1, 16)])
        assert c.globals[3] == 3.0
        rev = c.resources_rev
        node.set_properties({"capacity": node.properties["capacity"], "resources": node.properties["resources"]})
        assert c.resources_rev == rev and node.ctx is c  # nothing changed: the same run, the same table
        node.set_properties({"resources": "other.json"})  # read again (no data folder: the empty table)
        assert c.resources_rev == rev + 1 and c.resources_path == "other.json" and c.resources == {"kinds": ["none"]}
    finally:
        node._do_finalize()
    assert node.ctx.world_id == 0
