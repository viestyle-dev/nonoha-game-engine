"""The World node: its ports, what a tick sends, and, with the chain (chain.py), what comes out of the Delivery."""

import json
import logging

import numpy as np
import pytest

from nonoha_game_engine import worlds
from nonoha_game_engine.ecs import id_index
from nonoha_game_engine.step import PHASE_LATE, PHASE_PUBLISH, PHASE_UPDATE, read_step
from nonoha_game_engine.world_node import SignalsHeartbeatNode, WorldNode

from chain import edit, fill_table, make_chain, names, put_prefabs, put_resources, resource_table

CATALOG = {"kinds": ["none", "a"], "prefabs": [{"kind": "a", "duration": 3.0}, {"kind": "a"}]}
TICK = [np.array([True])]


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def make(tmp_path):
    """``make(**properties)``: a World in a chain (activated: in the table of worlds), its Delivery, the World's clock
    and what the Delivery sends. ``properties`` are the World's. The worlds are taken out at the end of the test."""
    chains = []

    def _make(**properties):
        chain = make_chain()
        chains.append(chain)
        node, delivery = chain.world, chain.delivery
        folder = tmp_path / f"w{len(chains)}"
        put_resources(folder, resource_table(CATALOG))
        put_prefabs(chain, folder, {})  # the data folder, read at activate (the table; no prefab file)
        if properties:
            node.set_properties(properties)
        fill_table(node.ctx, CATALOG)  # prefabs p0, p1
        clock = node._clock = Clock()
        got = {name: [] for name in delivery.outputs if name != "step"}
        for name in got:
            delivery.outputs[name].subscribe(1, lambda values, name=name: got[name].append(values))
        return node, delivery, clock, got

    yield _make
    for chain in chains:
        chain.close()


def tick(node, clock, dt=1 / 30, n=1):
    """The first tick of a node is its time 0; each later one comes ``dt`` after the one before."""
    for _ in range(n):
        if node._t_start is not None:
            clock.t += dt
        node.inputs["tick"].dispatch(TICK)


def spawn(node, prefab=0, n=1):
    node.inputs["spawn"].dispatch(
        [names([prefab] * n), np.zeros((n, 3), dtype=np.float32), np.ones((n, 4), dtype=np.float32)]
    )


def test_ports_and_properties(make):
    node, delivery, _, _ = make()
    # what writes from outside: spawn and edit (the "@" inputs are the properties)
    assert {n for n in node.inputs if not n.startswith("@")} == {"tick", "spawn", "edit", "globals"}
    assert not {"despawn", "params"} & set(node.inputs)  # gone: edit's destroy and set do it
    assert [t.name for t in node.inputs["edit"].value_type_list] == ["str"]
    assert list(node.outputs) == ["update", "late", "publish", "edited"]  # the steps and the replies; nothing of the delivery
    for name in ("update", "late", "publish"):
        assert [t.name for t in node.outputs[name].value_type_list] == ["u32[4]", "f64[2]"]
    assert [t.name for t in node.outputs["edited"].value_type_list] == ["str"]
    assert set(WorldNode("fresh").properties) == {"capacity", "mode", "resources", "scene"}
    assert set(node.properties) == {"capacity", "mode", "resources", "scene"}
    # what goes out, and its limits, are the Delivery's
    assert list(delivery.outputs) == ["step", "scene", "scene_full", "signals", "catalog", "stats"]
    p = delivery.properties
    assert (p["max_public_entities"], p["scene_max_hz"], p["keyframe_s"], p["signals_hz"], p["globals_n"]) == (64, 2.0, 10.0, 5.0, 4)


def test_a_tick_sends_the_step_on_update_then_late_then_publish_with_the_time_of_ctx():
    node = WorldNode("w")  # no chain: only what the World itself does in a tick
    fill_table(node.ctx, CATALOG)
    clock = node._clock = Clock()
    node._do_activate()
    seen = []
    for name in node.outputs:
        node.outputs[name].subscribe(1, lambda values, name=name: seen.append(
            (name, read_step(values), node.ctx.phase, len(node.world.view("SpawnRequest")), node.ctx.now, node.ctx.dt)))
    try:
        node.inputs["tick"].dispatch(TICK)
        spawn(node)
        clock.t += 0.25
        node.inputs["tick"].dispatch(TICK)
    finally:
        i, epoch = node.world_id, node.epoch
        node._do_finalize()
    assert [s[0] for s in seen] == ["update", "late", "publish"] * 2
    assert [s[1].phase for s in seen] == [PHASE_UPDATE, PHASE_LATE, PHASE_PUBLISH] * 2
    for name, step, ctx_phase, requests, ctx_now, ctx_dt in seen:
        assert (step.world_id, step.epoch) == (i, epoch) and ctx_phase == step.phase
        assert (step.now, step.dt) == (ctx_now, ctx_dt)  # the step and ctx carry the same time
    assert [(s[1].tick, s[1].now, s[1].dt) for s in seen] == [(1, 0.0, 0.0)] * 3 + [(2, 0.25, 0.25)] * 3
    # the request is applied before update, and the commands are off before late
    assert [s[3] for s in seen[3:]] == [1, 0, 0]
    assert node.ctx.phase == 0  # between ticks


def test_a_tick_before_activate_does_not_step_the_world_and_warns_once(caplog):
    node = WorldNode("w")
    fill_table(node.ctx, CATALOG)
    seen = []
    for port in node.outputs.values():
        port.subscribe(1, seen.append)
    before = worlds.ids()
    spawn(node)
    with caplog.at_level(logging.WARNING, logger="nonoha_game_engine.world_node"):
        for _ in range(3):
            node.inputs["tick"].dispatch(TICK)
    assert not seen and node.ctx.tick == 0 and node._t_start is None and node.world.count == 0
    assert node.world_id == 0 and worlds.ids() == before  # not put in the table either
    assert len([r for r in caplog.records if "before activate" in r.getMessage()]) == 1
    node._do_activate()
    try:
        node.inputs["tick"].dispatch(TICK)  # once active, it steps (and the queued request is applied)
        assert len(seen) == 3 and node.ctx.tick == 1 and node.world.count == 1
    finally:
        node._do_finalize()


def test_a_tick_goes_queue_then_systems_then_commands_off_then_dirty(make):
    node, _, clock, got = make()
    tick(node, clock)
    assert got["scene"][-1][0].tolist() == [[2, node.epoch, 1, 0]]  # the first scene: a keyframe, empty, rev 1
    assert node.epoch != 0 and all(len(v) == 0 for v in got["scene"][-1][1:])
    assert json.loads(got["catalog"][0][0][0])["kinds"] == ["none", "a"] and len(got["catalog"]) == 1
    spawn(node)
    assert node.world.count == 0  # only queued
    tick(node, clock, dt=0.6)
    w = node.world
    assert w.count == 1
    assert len(w.view("SpawnRequest")) == 0 and len(w.view("Start")) == 0  # commands are off after the tick
    assert len(w.view("Timed", "LocalToWorld", "Renderable", "Params")) == 1  # the systems ran
    head, gone, ids, kind, timed, trs, params = got["scene"][-1]
    assert head.tolist() == [[2, node.epoch, 2, 1]] and len(gone) == 0 and len(ids) == 1  # a change from rev 1: one row
    assert kind.tolist() == [[1, 0]] and params.tolist() == [[1, 1, 1, 1]]
    np.testing.assert_allclose(timed, [[0.6, 3.0]], rtol=1e-5)  # t0 on the node's clock (seconds from its first tick)
    np.testing.assert_array_equal(trs, [[0, 0, 0, 0, 0, 0, 32767, 1000, 1000, 1000]])  # i16 steps


def test_destroy_and_set_requests_by_edit(make):
    node, _, clock, got = make()
    spawn(node, prefab=1, n=2)
    tick(node, clock, dt=0.6)
    ids = got["scene"][-1][2]
    edit(node,
         {"op": "set", "ids": ids[1:], "type": "Params", "values": {"values": [5, 6, 7, 8]}},
         {"op": "destroy", "ids": ids[:1]},
         {"op": "destroy", "ids": [0x00300007]})  # a stale id: ignored
    tick(node, clock, dt=0.6)
    head, gone, ids2, _, _, _, params = got["scene"][-1]
    # one went (a removed ID), the other differs (its whole row)
    assert gone.tolist() == ids[:1].tolist() and ids2.tolist() == ids[1:].tolist() and params.tolist() == [[5, 6, 7, 8]]
    assert head[0, 2] == got["scene"][-2][0][0, 2] + 1 and head[0, 3] == got["scene"][-2][0][0, 2]


def test_lifetime_ends_through_the_node_and_the_id_is_not_reused_as_is(make):
    node, _, clock, got = make()
    spawn(node)
    tick(node, clock, dt=0.6)
    first = got["scene"][-1][2][0]
    tick(node, clock, dt=0.1, n=40)  # 4 s: past the prefab's 3 s
    assert got["scene"][-1][1].tolist() == [first] and len(got["scene"][-1][2]) == 0  # it went: a removed ID, no row
    spawn(node)
    tick(node, clock, dt=0.6)
    second = got["scene"][-1][2][0]
    assert id_index(first) == id_index(second) and first != second  # same row, next version


def test_scene_pace_and_keyframes_and_signals(make):
    node, delivery, clock, got = make()
    # nothing changes for 21 s at 30 Hz
    tick(node, clock, n=630)
    scenes = got["scene"]
    assert len(scenes) == 3 and all(s[0][0, 2] == 1 and s[0][0, 3] == 0 for s in scenes)  # keyframes: the same rev
    assert 104 <= len(got["signals"]) <= 106
    times = [s[1][0] for s in got["signals"]]
    assert abs(np.mean(np.diff(times)) - 0.2) < 0.002
    assert got["signals"][-1][0][0, 0] == 1  # signals carry the scene's rev
    # 70 come: one change with the 64 rows that fit
    spawn(node, prefab=1, n=70)
    tick(node, clock, dt=0.6)
    assert scenes[-1][0][0].tolist() == [2, node.epoch, 2, 1] and len(scenes[-1][2]) == 64 and delivery.publisher.left_out == 6
    # now one of them changes on every tick: the scene stays at 2 a second or less, and carries that one row
    target = scenes[-1][2][:1]
    before = len(scenes)
    for i in range(300):
        edit(node, {"op": "set", "ids": target, "type": "Params", "values": {"values": [i] * 4}})
        tick(node, clock)
    new = scenes[before:]
    assert 18 <= len(new) <= 20
    revs = [s[0][0, 2] for s in new]
    assert revs == list(range(revs[0], revs[0] + len(revs)))  # +1 for each scene that differs
    changes = [s for s in new if s[0][0, 3] != 0]
    keyframes = [s for s in new if s[0][0, 3] == 0]
    assert len(keyframes) == 1 and len(keyframes[0][2]) == 64 and len(keyframes[0][1]) == 0  # the whole scene, cut at the limit
    assert all(s[0][0, 3] == s[0][0, 2] - 1 for s in changes)  # each change is from the scene before it
    assert all(s[2].tolist() == target.tolist() and len(s[1]) == 0 and len(s[6]) == 1 for s in changes)
    # one goes: its ID is in the removed IDs and one row moves into the 64
    edit(node, {"op": "destroy", "ids": target})
    tick(node, clock, dt=0.6)
    assert scenes[-1][1].tolist() == target.tolist() and len(scenes[-1][2]) == 1 and scenes[-1][0][0, 3] != 0


def test_a_new_world_has_another_epoch_and_starts_with_a_keyframe(make):
    node, _, clock, got = make()
    spawn(node, prefab=1, n=2)
    tick(node, clock, n=3)
    first = node.epoch
    node.set_properties({"capacity": 128})  # the world is made again
    tick(node, clock)
    head = got["scene"][-1][0][0]
    assert node.epoch != first and head.tolist() == [2, node.epoch, 1, 0]


def test_globals_and_stats(make):
    node, _, clock, got = make()
    g = np.zeros((2, 16), dtype=np.float32)
    g[1, 0] = 0.5
    node.inputs["globals"].dispatch([g])
    spawn(node, prefab=1, n=3)
    tick(node, clock, n=61)
    assert got["signals"][-1][2].shape == (4,) and got["signals"][-1][2][0] == 0.5
    assert got["stats"][-1][0].shape == (1, 8)
    stats = got["stats"][-1][0][0]
    assert stats.shape == (8,) and stats.dtype == np.float32
    assert stats[0] > 0 and stats[4] == 3 and stats[5] == 3  # tick ms, alive, public
    assert abs(stats[7] - 5) < 0.5  # signals Hz
    # bytes/s of one client: 5 signals of 62 B (and the scenes of the window, when there are any)
    assert 280 <= stats[3] <= 600


def test_a_full_world_drops_requests_without_failing(make):
    node, _, clock, got = make(capacity=4)
    spawn(node, prefab=1, n=10)
    tick(node, clock)
    assert node.world.count == 4 and node.ctx.dropped_spawns == 6


def test_heartbeat_passes_signals_and_repeats_them_when_they_stop():
    node = SignalsHeartbeatNode("h")
    clock = node._clock = Clock()
    out = []
    node.outputs["signals"].subscribe(1, out.append)
    values = [np.array([[4, 90]], dtype=np.uint32), np.array([3.0]), np.ones(4, dtype=np.float32)]
    node.inputs["signals"].dispatch(values)
    assert len(out) == 1
    clock.t += 0.5
    node.inputs["tick"].dispatch(TICK)
    assert len(out) == 1  # the signals are coming: nothing added
    clock.t += 1.0
    node.inputs["tick"].dispatch(TICK)
    assert len(out) == 2 and out[1][0].tolist() == [[4, 90]] and out[1][1][0] == 4.5  # the time moved on
    assert out[1][1].dtype == np.float64 and out[1][2].shape == (4,)
    # before any signals: a tick sends time 0 onwards
    fresh = SignalsHeartbeatNode("f")
    c2 = fresh._clock = Clock()
    out2 = []
    fresh.outputs["signals"].subscribe(1, out2.append)
    fresh.inputs["tick"].dispatch(TICK)
    c2.t += 1.0
    fresh.inputs["tick"].dispatch(TICK)
    assert len(out2) == 1 and out2[0][0].tolist() == [[0, 0]] and out2[0][1][0] == 1.0 and out2[0][2].shape == (0,)


def test_scene_full_is_the_whole_scene_at_the_last_rev_and_only_set_when_it_changed(make):
    node, delivery, clock, got = make()
    tick(node, clock)  # the first scene: a keyframe
    assert len(got["scene_full"]) == 1 and got["scene_full"][0][0].tolist() == [[2, node.epoch, delivery.publisher.rev, 0]]
    spawn(node, prefab=1, n=2)  # prefab 1 never ends
    tick(node, clock, dt=0.6)
    spawn(node, prefab=1, n=1)
    tick(node, clock, dt=0.6)
    head = got["scene"][-1][0].tolist()[0]
    assert head[3] != 0 and head[2] == delivery.publisher.rev  # scene carries only a change
    full = got["scene_full"][-1]
    assert full[0].tolist() == [[2, node.epoch, delivery.publisher.rev, 0]]  # scene_full: whole (base 0), the same rev
    assert len(full[2]) == len(node.world.view("LocalToWorld", "Renderable", "Timed", "Params"))  # every public row
    n_full, n_scene, bytes_before = len(got["scene_full"]), len(got["scene"]), delivery.publisher.window["bytes"]
    tick(node, clock, dt=11.0)  # a keyframe with nothing changed: scene goes out, scene_full is left as it is
    assert len(got["scene"]) == n_scene + 1 and got["scene"][-1][0].tolist()[0][3] == 0
    assert len(got["scene_full"]) == n_full
