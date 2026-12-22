"""The type ``Sound`` and the publish reader ``Sounds``: the voices that started, as the output ``started``.

``Sounds`` is not in the world template; each test chains it after ``Inspect`` (the end of the publish chain) with
``connect_nodes``. The World's clock is fixed (``Clock``), so ``now`` is known.
"""

import json

import numpy as np
import pytest

from chain import Folder, edit, make_chain, put_resources
from docs_tables import port_form
from nonoha_game_engine import schema, snapshot
from nonoha_game_engine import publisher
from nonoha_game_engine.sound import (FLAG_LOOP, FLAG_MUTE, FLAG_POSITIONAL, SOUND, STARTED, STARTED_TYPES, VOICES, VOICES_TYPES,
                                      SoundLookupNode, SoundsNode, catalog_defs, default_hz, sound_table)

TICK = [np.array([True])]


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def sounding(request):
    """``(chain, sounds, started)``: ``Sounds`` after ``Inspect``; ``started`` holds each value sent on ``started`` as
    ``{column: list}``."""
    chain = make_chain()
    request.addfinalizer(chain.close)
    sounds = SoundsNode("sounds")
    chain.graph.add_node(sounds)
    chain.graph.connect_nodes("Inspect", "step", "sounds", "step")
    chain.world._clock = Clock()
    started = []
    sounds.outputs["started"].subscribe(
        1, lambda values: started.append({name: np.asarray(v).tolist() for (name, _), v in zip(STARTED, values)}))
    return chain, sounds, started


def _tick(chain, dt=0.0):
    chain.world._clock.t += dt
    chain.world.inputs["tick"].dispatch(TICK)


REGISTER = {"op": "register", "name": "Sound", "spec": SOUND}


def _voice(ref, clip=0, t0=0.0, **more):
    return {"op": "create", "ref": ref,
            "components": {"LocalTransform": {"pos": [1, 2, 3]}, "Sound": {"clip": clip, "t0": t0, **more}}}


def test_sounds_declares_the_type_sound_and_runs_once_the_world_has_it(sounding):
    chain, sounds, started = sounding
    assert sounds.COMPONENTS == {"Sound": SOUND} and "Sound" not in schema.SCHEMA["components"]
    assert schema.normalize(SOUND)["fields"]["clip"]["names"] == "sounds"
    _tick(chain)
    assert "Sound" not in chain.world.world.types and started == []  # publish only: checked, not registered
    edit(chain.world, REGISTER, _voice("a", t0=0.25))
    _tick(chain, 0.1)  # the type came later in the same run: checked again (World.schema_rev moved)
    assert chain.world.ctx.rejected_edits == 0
    assert schema.same(chain.world.world.types["Sound"].form, schema.normalize(SOUND))
    assert started == []  # now 0.1: the voice's t0 (0.25) is ahead
    _tick(chain, 0.2)
    assert len(started) == 1
    (row,) = [dict(zip(started[0], v)) for v in zip(*started[0].values())]
    now = chain.world.ctx.now
    assert row["gain"] == 1.0 and row["rate"] == 1.0 and row["clip"] == 0
    np.testing.assert_allclose(row["pos"], [1, 2, 3])  # LocalToWorld, after late
    assert row["delay"] == pytest.approx(0.25 - now)
    assert sounds.errors == 0


def test_a_voice_goes_out_once_for_each_id_and_t0(sounding):
    chain, sounds, started = sounding
    edit(chain.world, REGISTER, _voice("a", t0=0.0), _voice("b", t0=0.0, gain=0.5))
    _tick(chain)
    _tick(chain, 0.1)
    _tick(chain, 0.1)
    assert chain.world.ctx.rejected_edits == 0
    assert len(started) == 1 and len(started[0]["ids"]) == 2
    assert started[0]["gain"] == [1.0, 0.5]
    edit(chain.world, _voice("c", t0=0.25))  # a new entity: only its voice goes out
    _tick(chain, 0.1)
    assert chain.world.ctx.rejected_edits == 0
    assert len(started) == 2 and len(started[1]["ids"]) == 1 and started[1]["ids"][0] not in started[0]["ids"]


def test_a_new_t0_starts_the_voice_again(sounding):
    chain, sounds, started = sounding
    edit(chain.world, REGISTER, _voice("a", t0=0.0))
    _tick(chain)
    (eid,) = started[0]["ids"]
    edit(chain.world, {"op": "set", "ids": [eid], "type": "Sound", "values": {"gain": 0.3}})
    _tick(chain, 0.1)
    assert len(started) == 1  # another field changed: the same voice
    edit(chain.world, {"op": "set", "ids": [eid], "type": "Sound", "values": {"t0": 0.15}})
    _tick(chain, 0.1)
    assert len(started) == 2 and started[1]["ids"] == [eid] and started[1]["gain"] == [pytest.approx(0.3)]
    edit(chain.world, {"op": "set", "ids": [eid], "type": "Sound", "values": {"flags": FLAG_MUTE, "t0": 0.25}})
    _tick(chain, 0.1)
    assert len(started) == 2  # muted: not out, not kept
    edit(chain.world, {"op": "set", "ids": [eid], "type": "Sound", "values": {"flags": 0}})
    _tick(chain, 0.1)
    assert chain.world.ctx.rejected_edits == 0
    assert len(started) == 3 and started[2]["delay"] == [pytest.approx(0.25 - chain.world.ctx.now)]


def test_a_voice_whose_t0_is_ahead_waits_and_goes_out_at_the_step_that_reaches_it(sounding):
    """The wait is the world's own Sound.t0: nothing goes out before now reaches t0, the voice goes out once at the
    first publish step at or after it (delay = t0 - now, never above 0), and the table sounds has it all the while."""
    chain, sounds, started = sounding
    tables = _tables(sounds)
    edit(chain.world, REGISTER, _voice("a", t0=1.0), _voice("far", t0=1000000.0))
    _tick(chain)
    for _ in range(9):
        _tick(chain, 0.1)  # now 0.9
        assert started == []
    np.testing.assert_array_equal(tables[0][3], [1.0, 1000000.0])  # in the table from the first step
    _tick(chain, 0.125)  # now 1.025: the first step at or after t0
    assert len(started) == 1 and len(started[0]["ids"]) == 1
    assert started[0]["delay"] == [pytest.approx(1.0 - chain.world.ctx.now)] and -0.125 < started[0]["delay"][0] <= 0
    for _ in range(5):
        _tick(chain, 0.1)
    assert len(started) == 1  # once; the far voice still waits
    edit(chain.world, {"op": "mode", "mode": "edit"})
    _tick(chain, 0.1)
    edit(chain.world, _voice("b", t0=chain.world.ctx.now + 1.0), {"op": "mode", "mode": "run"})  # met in edit, 1 s ahead
    _tick(chain, 0.1)
    _tick(chain, 0.1)
    assert chain.world.ctx.running is True and len(started) == 1  # going to run does not send what is ahead
    _tick(chain, 1.0)
    assert chain.world.ctx.rejected_edits == 0
    assert len(started) == 2 and len(started[1]["ids"]) == 1 and -0.3 < started[1]["delay"][0] <= 0  # "b", at its t0
    assert started[1]["ids"][0] not in started[0]["ids"] and sounds.errors == 0


def test_a_voice_muted_moved_or_destroyed_before_its_t0_does_not_go_out_then(sounding):
    chain, sounds, started = sounding
    edit(chain.world, REGISTER, _voice("muted", t0=0.5), _voice("moved", t0=0.5), _voice("gone", t0=0.5))
    _tick(chain)
    w = chain.world.world
    muted, moved, gone = w.ids(w.view("Sound")).tolist()
    edit(chain.world, {"op": "set", "ids": [muted], "type": "Sound", "values": {"flags": FLAG_MUTE}},
         {"op": "set", "ids": [moved], "type": "Sound", "values": {"t0": 2.0}}, {"op": "destroy", "ids": [gone]})
    _tick(chain, 0.25)
    _tick(chain, 0.5)  # now 0.75: past the first t0 of all three
    assert chain.world.ctx.rejected_edits == 0 and started == []
    _tick(chain, 1.5)  # now 2.25
    assert len(started) == 1 and started[0]["ids"] == [moved]
    assert started[0]["delay"] == [pytest.approx(2.0 - chain.world.ctx.now)]


def test_t0_is_f64_so_a_long_run_keeps_voices_a_millisecond_apart(sounding):
    """After 83 h (300000 s) the step of f32 is 1/32 s; t0 is f64 in the world and in the table (its step there is
    below a nanosecond), so two t0 one millisecond apart are two voices."""
    chain, sounds, started = sounding
    tables = _tables(sounds)
    assert SOUND["fields"]["t0"]["dtype"] == "f64" and np.spacing(np.float32(300000.0)) == 1 / 32
    edit(chain.world, REGISTER, _voice("a", t0=300000.001))
    _tick(chain)
    w = chain.world.world
    assert w.col("Sound", "t0").dtype == np.float64 and np.spacing(w.col("Sound", "t0")[w.view("Sound")])[0] < 1e-9
    (eid,) = w.ids(w.view("Sound")).tolist()
    _tick(chain, 300000.0015)  # between the two
    assert [s["ids"] for s in started] == [[eid]]
    edit(chain.world, {"op": "set", "ids": [eid], "type": "Sound", "values": {"t0": 300000.002}})
    _tick(chain, 0.0001)
    assert len(started) == 1  # the new t0 is ahead by 0.4 ms
    _tick(chain, 0.001)
    assert chain.world.ctx.rejected_edits == 0
    assert len(started) == 2 and started[1]["delay"][0] == pytest.approx(300000.002 - chain.world.ctx.now, abs=1e-9)
    _tick(chain, 1.0)  # the table goes out again (max_hz)
    assert [t[3].dtype for t in tables] == [np.float64] * len(tables) and tables[-1][3].tolist() == [300000.002]
    assert np.float32(300000.001) == np.float32(300000.002)  # what format 1 sent for the two


def test_nothing_goes_out_in_edit_and_a_voice_met_in_edit_goes_out_when_it_runs(sounding):
    chain, sounds, started = sounding
    edit(chain.world, {"op": "mode", "mode": "edit"}, REGISTER, _voice("a", t0=0.0))
    _tick(chain)
    _tick(chain, 0.1)
    assert chain.world.ctx.running is False and started == []
    edit(chain.world, {"op": "mode", "mode": "run"})
    _tick(chain, 0.1)
    assert chain.world.ctx.rejected_edits == 0
    assert chain.world.ctx.running is True and len(started) == 1 and len(started[0]["ids"]) == 1


def test_a_clip_is_named_by_the_list_sounds_of_resources_json(sounding, tmp_path):
    chain, sounds, started = sounding
    put_resources(tmp_path, {"format": 1, "kinds": ["none"], "sounds": ["none", "bell", "drum"]})
    chain.graph.set_persist(Folder(tmp_path))
    chain.world.activate()  # the World reads the data folder again
    edit(chain.world, REGISTER, _voice("a", clip="drum"), _voice("b", clip="bell"))
    edit(chain.world, _voice("c", clip="gong"))  # not in the list: refused
    replies = []
    chain.world.outputs["edited"].subscribe(9, lambda values: replies.extend(str(s) for s in values[0]))
    _tick(chain)
    assert chain.world.ctx.rejected_edits == 1
    assert [json.loads(r)["errors"] for r in replies] == [
        [], [{"op": 0, "error": "Sound.clip: no name 'gong' in the resource table's 'sounds'"}]]
    assert chain.world.ctx.resources["sounds"] == ["none", "bell", "drum"]
    assert started[-1]["clip"] == [2, 1]


def test_what_a_clip_sounds_like_is_written_once_in_the_list_sounds_and_goes_out_in_the_catalog(sounding, tmp_path):
    """An entry of ``sounds`` is a name, or a dict with the name and a pitch or a file: the names stay the list the
    clip numbers are read by, and ``sound_defs`` gives each number its pitch (its own, or the default tone's) and file."""
    chain, sounds, started = sounding
    put_resources(tmp_path, {"format": 1, "kinds": ["none"], "sounds": [
        "a", {"name": "b", "hz": 440}, {"name": "c", "file": "x/c.wav"}, {"name": "d", "file": "d.wav", "hz": 100, "more": 1}]})
    chain.graph.set_persist(Folder(tmp_path))
    chain.world.activate()
    ctx = chain.world.ctx
    assert ctx.resources["sounds"] == ["a", "b", "c", "d"]
    assert ctx.resources["sound_defs"] == [
        {"hz": default_hz(0)}, {"hz": 440.0}, {"file": "x/c.wav", "hz": default_hz(2)}, {"file": "d.wav", "hz": 100.0, "more": 1}]
    doc = publisher.catalog_doc(chain.world.world, ctx, {k: 1 for k in publisher.LIMITS})
    assert doc["sounds"] == ctx.resources["sounds"] and doc["sound_defs"] == ctx.resources["sound_defs"]
    json.dumps(doc, allow_nan=False)
    edit(chain.world, REGISTER, _voice("v", clip="c"))  # a clip is still written by its name
    _tick(chain)
    assert started[-1]["clip"] == [2]
    # the default tone: 220 Hz for clip 0, the others within the two octaves above, a different one for each of the first clips
    tones = [default_hz(i) for i in range(8)]
    assert tones[0] == 220.0 and all(220.0 <= t < 880.0 for t in tones) and len({round(t, 3) for t in tones}) == 8
    assert sound_table([]) == ([], [])
    for bad in ("a", [3], [{"hz": 3}], ["a", "a"], [{"name": "a", "hz": 0}], [{"name": "a", "hz": "3"}],
                [{"name": "a", "hz": True}], [{"name": "a", "hz": float("nan")}], [{"name": "a", "file": ""}], [{"name": ""}]):
        with pytest.raises(ValueError):
            sound_table(bad)


def test_a_wrong_list_sounds_gives_the_empty_table_and_no_sounds_gives_no_sound_defs(sounding, tmp_path):
    chain, sounds, started = sounding
    put_resources(tmp_path, {"format": 1, "kinds": ["none", "k"], "sounds": ["a", {"name": "a"}]})
    chain.graph.set_persist(Folder(tmp_path))
    chain.world.activate()
    assert chain.world.ctx.resources == {"kinds": ["none"]}  # refused as a whole: the empty table
    put_resources(tmp_path, {"format": 1, "kinds": ["none", "k"]})
    chain.world.activate()
    assert chain.world.ctx.resources == {"kinds": ["none", "k"]}  # no list of sounds: nothing is added


def _tables(sounds):
    """Each value sent on ``sounds``, as a list of arrays."""
    sent = []
    sounds.outputs["sounds"].subscribe(2, lambda values: sent.append([np.asarray(v) for v in values]))
    return sent


def test_the_table_sounds_has_the_documented_form_and_values(sounding):
    """the types are the documented ones (the table of sounds); a row per entity with
    Sound, made as the scene's rows are (the World pos in the scene's steps); always the whole table (base 0)."""
    types, batched = port_form("sounds")
    assert types == list(snapshot.SOUND_TYPES) == ["u32[4]", "u32", "u16[2]", "f64", "f32[2]", "i16[3]"]
    assert batched == {i: "N" for i in range(1, 6)}
    assert port_form("started") == (list(STARTED_TYPES), {i: "N" for i in range(6)})
    chain, sounds, started = sounding
    assert [t.name for t in sounds.outputs["sounds"].value_type_list] == types
    assert sounds.properties["max_sources"] == 32
    tables = _tables(sounds)
    edit(chain.world, REGISTER, _voice("a", clip=2, t0=0.5, gain=0.25, rate=2.0, flags=FLAG_LOOP | FLAG_POSITIONAL),
                 {"op": "create", "ref": "quiet", "components": {"LocalTransform": {"pos": [0, 0, 0]}}},
                 _voice("b", clip=1, t0=1.0, flags=FLAG_MUTE))
    _tick(chain)
    assert chain.world.ctx.rejected_edits == 0
    assert len(tables) == 1
    head, ids, clip_flags, t0, gain_rate, pos = tables[0]
    np.testing.assert_array_equal(head, [[2, sounds.step.epoch, 1, 0]])
    w = chain.world.world
    np.testing.assert_array_equal(ids, w.ids(w.view("Sound")))
    assert len(ids) == 2 and w.count == 3  # not the entity without Sound
    np.testing.assert_array_equal(clip_flags, [[2, FLAG_LOOP | FLAG_POSITIONAL], [1, FLAG_MUTE]])  # muted: in the table
    np.testing.assert_array_equal(t0, [0.5, 1.0])
    np.testing.assert_array_equal(gain_rate, np.array([[0.25, 2.0], [1.0, 1.0]], dtype=np.float32))
    np.testing.assert_array_equal(pos, [[1000, 2000, 3000], [1000, 2000, 3000]])  # 1 mm steps, as the scene
    assert [v.dtype for v in tables[0]] == [np.uint32, np.uint32, np.uint16, np.float64, np.float32, np.int16]
    assert sounds.errors == 0


def test_a_world_without_the_type_sound_sends_no_table(sounding):
    """No Sound in the world: no sounds and no started, however many steps; the scene still goes out."""
    chain, sounds, started = sounding
    tables = _tables(sounds)
    scenes = []
    chain.delivery.outputs["scene"].subscribe(3, lambda values: scenes.append(values))
    edit(chain.world, {"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [1, 2, 3]}}})
    for _ in range(5):
        _tick(chain, 1.0)
    assert chain.world.ctx.rejected_edits == 0
    assert "Sound" not in chain.world.world.types
    assert tables == [] and started == [] and len(scenes) >= 1 and sounds.errors == 0


def test_the_table_sounds_goes_out_only_when_it_changed_or_a_keyframe_is_due(sounding):
    """Unchanged: nothing goes out until keyframe_s, then the same rev again. A change goes out with rev + 1, at
    least 1/max_hz after the last table."""
    chain, sounds, started = sounding
    tables = _tables(sounds)
    edit(chain.world, REGISTER, _voice("a", t0=0.0))
    _tick(chain)
    for _ in range(9):
        _tick(chain, 1.0)  # 9 s, nothing changed
    assert [t[0][0, 2] for t in tables] == [1]
    _tick(chain, 1.0)  # 10 s: the keyframe, same rev
    assert [t[0][0, 2] for t in tables] == [1, 1]
    edit(chain.world, {"op": "set", "ids": tables[0][1], "type": "Sound", "values": {"gain": 0.5}})
    _tick(chain, 0.1)  # changed, but 0.1 s after the last table (max_hz 2)
    assert len(tables) == 2
    _tick(chain, 0.4)
    assert [t[0][0, 2] for t in tables] == [1, 1, 2] and tables[-1][4][0, 0] == 0.5
    _tick(chain, 1.0)
    assert len(tables) == 3
    assert chain.world.ctx.rejected_edits == 0 and sounds.errors == 0


def _rows(values, form):
    return [dict(zip([n for n, _ in form], row)) for row in zip(*[np.asarray(v).tolist() for v in values])]


def _started(*rows):
    """One value of ``started``: rows of (id, clip, gain, rate)."""
    ids, clip, gain, rate = (list(c) for c in zip(*rows))
    n = len(rows)
    return [np.array(ids, np.uint32), np.array(clip, np.uint16), np.array(gain, np.float32), np.array(rate, np.float32),
            np.tile(np.array([[1, 2, 3]], np.float32), (n, 1)), np.full(n, -0.01, np.float64)]


def _text(doc):
    return [np.array([doc if isinstance(doc, str) else json.dumps(doc)], dtype=np.dtypes.StringDType())]


def test_sound_lookup_sends_the_started_rows_on_with_the_tables_hz_and_file():
    """The reading of the table for a chain of nodes: the six values of ``started`` as they are, and for each row what
    the newest catalog's ``sound_defs`` says of its clip. Nothing of the table is written in the node or its graph."""
    node = SoundLookupNode("lookup")
    assert VOICES[:6] == STARTED and VOICES_TYPES == (*STARTED_TYPES, "f32", "str")
    got = []
    node.outputs["voices"].subscribe(1, got.append)
    node.inputs["started"].dispatch(_started((5, 0, 1.0, 1.0)))
    assert got == [] and node.no_table == 1  # before any catalog: a started row is an event, it is not kept
    node.inputs["catalog"].dispatch(_text({"sounds": ["a", "b"], "sound_defs": [{"hz": 220.0}, {"hz": 100.0, "file": "x/b.wav"}]}))
    node.inputs["started"].dispatch(_started((5, 0, 0.5, 2.0), (6, 2, 1.0, 1.0), (7, 1, 0.25, 1.0)))
    assert len(got) == 1 and node.unknown == 1  # clip 2 is outside the list: no sound
    rows = _rows(got[0], VOICES)
    assert [(r["ids"], r["clip"], r["gain"], r["rate"], r["hz"], r["file"]) for r in rows] == [
        (5, 0, 0.5, 2.0, 220.0, ""), (7, 1, 0.25, 1.0, 100.0, "x/b.wav")]
    assert rows[0]["pos"] == [1, 2, 3] and rows[0]["delay"] == -0.01
    assert [np.asarray(v).dtype.kind for v in got[0]] == ["u", "u", "f", "f", "f", "f", "f", "T"]
    assert np.asarray(got[0][4]).shape == (2, 3) and np.asarray(got[0][6]).dtype == np.float32
    # the next catalog is the table from then on; a text that is no catalog changes nothing
    node.inputs["catalog"].dispatch(_text({"sound_defs": [{"hz": 330.0}]}))
    for bad in ("", "not json", "[1]", json.dumps({"sound_defs": "x"}), json.dumps({"sound_defs": [1]})):
        assert catalog_defs(bad) is None
        node.inputs["catalog"].dispatch(_text(bad))
    node.inputs["started"].dispatch(_started((5, 0, 1.0, 1.0), (7, 1, 1.0, 1.0)))
    assert [(r["ids"], r["hz"]) for r in _rows(got[1], VOICES)] == [(5, 330.0)] and node.unknown == 2
    # a catalog without sound_defs (a resource table with no list sounds): no clip has a sound
    node.inputs["catalog"].dispatch(_text({"kinds": ["none"]}))
    node.inputs["started"].dispatch(_started((5, 0, 1.0, 1.0)))
    assert len(got) == 2 and node.unknown == 3 and node.no_table == 1


def test_a_graph_that_is_not_hidden_takes_started_and_the_catalog_through_a_graph_reference(tmp_path):
    """The joint of a chain that plays the voices: the hidden world graph gives ``started`` (and ``catalog``) as graph
    outputs, and another graph reads them through a GraphProxy and looks the table up there. The table is the one the
    world read from its data folder; the reading graph holds no number of it."""
    import asyncio

    from chain import template
    from test_template import load_flow

    world = template("world")
    world["nodes"]["Sounds"] = {"type": "Sounds", "properties": {}}
    world["edges"].remove({"source": "Delivery.step", "target": "Inspect.step"})
    world["edges"] += [{"source": "Delivery.step", "target": "Sounds.step"}, {"source": "Sounds.step", "target": "Inspect.step"},
                       {"source": "Sounds.started", "target": ".started"}]
    world["outputs"]["started"] = {"types": list(STARTED_TYPES)}
    reader = {"properties": {}, "inputs": {}, "outputs": {"voices": {"types": list(VOICES_TYPES)}},
              "nodes": {"Proxy": {"type": "GraphProxy", "properties": {"graph_name": "world"}},
                        "Lookup": {"type": "SoundLookup", "properties": {}}},
              "edges": [{"source": "Proxy.started", "target": "Lookup.started"}, {"source": "Proxy.catalog", "target": "Lookup.catalog"},
                        {"source": "Lookup.voices", "target": ".voices"}]}
    vnf = tmp_path / "f.vnf"
    for name, graph in (("world", world), ("reader", reader)):
        (vnf / "graphs" / f"{name}.vng").mkdir(parents=True)
        (vnf / "graphs" / f"{name}.vng" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    put_resources(vnf / "graphs/world.vng/data", {"format": 1, "kinds": ["none"], "sounds": ["a", {"name": "b", "hz": 330}, {"name": "c", "file": "x/c.wav"}]})
    (vnf / "flow.json").write_text(json.dumps({"graphs": ["world", "reader"]}), encoding="utf-8")

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(vnf)
        try:
            assert flow.is_hidden("world") and not flow.is_hidden("reader")
            got = []
            flow.get_graph("reader").outputs["voices"].subscribe(1, got.append)
            node = flow.get_graph("world").get_node("World")
            flow.get_graph("world").inputs["edit"].dispatch(_text({"seq": 1, "ops": [
                REGISTER, _voice("p", clip="b", gain=0.5), _voice("q", clip="c"), _voice("r", clip="a", t0=1e9)]}))
            node.inputs["tick"].dispatch(TICK)
            node.inputs["tick"].dispatch(TICK)
            assert node.ctx.rejected_edits == 0 and len(got) == 1  # r's t0 is ahead: it waits in the world
            rows = _rows(got[0], VOICES)
            assert [(r["clip"], r["gain"], r["hz"], r["file"]) for r in rows] == [(1, 0.5, 330.0, ""), (2, 1.0, pytest.approx(default_hz(2)), "x/c.wav")]
            lookup = flow.get_graph("reader").get_node("Lookup")
            assert (lookup.unknown, lookup.no_table) == (0, 0) and len(lookup.defs) == 3
        finally:
            await flow.shut_down()

    asyncio.run(run())


def test_a_public_graph_gives_the_table_sounds_out_through_its_graph_reference(tmp_path):
    """Whether an end sounds is its public graph's: a public graph that takes the hidden world graph's output
    ``sounds`` through its GraphProxy gives the same table out (one output, one edge); the template's public graph
    has no such output, so its ends get no table."""
    import asyncio

    from chain import template
    from test_template import load_flow

    world, face = template("world"), template("face")
    assert "sounds" not in face["outputs"]
    world["nodes"]["Sounds"] = {"type": "Sounds", "properties": {}}
    world["edges"].remove({"source": "Delivery.step", "target": "Inspect.step"})
    world["edges"] += [{"source": "Delivery.step", "target": "Sounds.step"}, {"source": "Sounds.step", "target": "Inspect.step"},
                       {"source": "Sounds.sounds", "target": ".sounds"}]
    world["outputs"]["sounds"] = {"types": list(snapshot.SOUND_TYPES)}
    face["outputs"]["sounds"] = {"types": list(snapshot.SOUND_TYPES)}
    face["edges"].append({"source": "Proxy.sounds", "target": ".sounds"})
    vnf = tmp_path / "f.vnf"
    for name, graph in (("world", world), ("face", face)):
        (vnf / "graphs" / f"{name}.vng").mkdir(parents=True)
        (vnf / "graphs" / f"{name}.vng" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    put_resources(vnf / "graphs/world.vng/data", {"format": 1, "kinds": ["none"], "sounds": ["a", {"name": "b", "file": "x/b.wav"}]})
    (vnf / "flow.json").write_text(json.dumps({"graphs": ["world", "face"]}), encoding="utf-8")

    async def run():
        flow = load_flow()
        await flow.load_node_flow_from_path(vnf)
        try:
            assert flow.is_hidden("world") and not flow.is_hidden("face")
            inner, outer = [], []
            flow.get_graph("world").outputs["sounds"].subscribe(1, inner.append)
            flow.get_graph("face").outputs["sounds"].subscribe(1, outer.append)
            node = flow.get_graph("world").get_node("World")
            flow.get_graph("world").inputs["edit"].dispatch(_text({"seq": 1, "ops": [REGISTER, _voice("p", clip="b", t0=1e9)]}))
            node.inputs["tick"].dispatch(TICK)
            node.inputs["tick"].dispatch(TICK)
            assert node.ctx.rejected_edits == 0 and len(inner) >= 1 and len(outer) == len(inner)
            assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(inner[-1], outer[-1])) and len(outer[-1]) == len(snapshot.SOUND_TYPES)
            assert np.asarray(outer[-1][1]).size == 1 and float(np.asarray(outer[-1][3]).ravel()[0]) == 1e9  # the voice ahead is in the table
        finally:
            await flow.shut_down()

    asyncio.run(run())
