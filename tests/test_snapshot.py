import json
from fractions import Fraction

import numpy as np
import pytest

from nonoha_core.data_type import name_to_port_value_type, data_type_to_numpy_dtype
from nonoha_core.port import port_values_to_bytes

from docs_tables import message_bytes, port_form, table
from nonoha_game_engine import snapshot
from nonoha_game_engine.ecs import World
from nonoha_game_engine.delivery import DeliveryNode
from nonoha_game_engine.publisher import Publisher
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.systems import Context


def documented():
    """The form of the delivery, read from the tables of docs/delivery.md."""
    (scene, batched), (signals, _), (catalog, _) = (port_form(name) for name in ("scene", "signals", "catalog"))
    return scene, signals, catalog, batched, {name: float(default) for name, default, _ in table("Limits")}


def test_the_steps_are_the_documented_ones():
    steps = {name: float(Fraction(value)) for name, value in table("How to read the tables")}
    assert steps == {"pos": snapshot.POS_STEP, "rot": snapshot.ROT_STEP, "scale": snapshot.SCALE_STEP}


def test_the_message_sizes_are_the_documented_ones():
    for n, r, g in ((0, 0, 0), (3, 2, 4)):
        for port, types, batch in (("scene", snapshot.SCENE_TYPES, {"N": n, "R": r}),
                                   ("signals", snapshot.SIGNALS_TYPES, {"G": g}), ("sounds", snapshot.SOUND_TYPES, {"N": n})):
            letters = port_form(port)[1]
            forms = [name_to_port_value_type(t) for t in types]
            values = [np.zeros((batch[letters[i]] if i in letters else 1, *t.shape), data_type_to_numpy_dtype(t.data_type))
                      for i, t in enumerate(forms)]
            assert snapshot.message_size(port, values) == message_bytes(port, **batch), port


def test_the_head_and_stats_are_the_documented_ones():
    assert f"format ({snapshot.SCENE_FORMAT})" in table("scene")[0][3]
    assert f"format ({snapshot.SOUND_FORMAT})" in table("sounds")[0][3]
    assert port_form("stats") == (list(snapshot.STATS_TYPES), {})


def test_the_declared_port_types_are_the_documented_ones():
    scene, signals, catalog, _, limits = documented()
    assert list(snapshot.SCENE_TYPES) == scene
    assert list(snapshot.SIGNALS_TYPES) == signals
    assert list(snapshot.CATALOG_TYPES) == catalog
    node = DeliveryNode("d")
    for port, types in (("scene", scene), ("scene_full", scene), ("signals", signals), ("catalog", catalog)):
        assert [t.name for t in node.outputs[port].value_type_list] == types
    assert {k: node.properties[k] for k in limits} == limits


def check_form(values, type_names, batch):
    """The number of values, and each value's dtype and shape: (batch, *shape of the type)."""
    assert len(values) == len(type_names)
    for i, (v, name) in enumerate(zip(values, type_names)):
        t = name_to_port_value_type(name)
        assert v.dtype == data_type_to_numpy_dtype(t.data_type), (i, v.dtype)
        assert v.shape == (batch[i], *t.shape), (i, v.shape)


def decode(buffer: bytes, type_names):
    """Read back what the engine's wire encoding holds (as a browser would)."""
    count, offset, out = buffer[0], 1, []
    assert count == len(type_names)
    for name in type_names:
        t = name_to_port_value_type(name)
        assert buffer[offset] == t.data_type.value and buffer[offset + 1] == t.ndim
        offset += 2
        shape = tuple(int.from_bytes(buffer[offset + 2 * k : offset + 2 * k + 2], "big") for k in range(t.ndim))
        offset += 2 * t.ndim
        size = int.from_bytes(buffer[offset : offset + 4], "big")
        offset += 4
        if name == "str":
            out.append(buffer[offset : offset + size].split(b"\x00")[:-1])
        else:
            dtype = data_type_to_numpy_dtype(t.data_type).newbyteorder(">")
            out.append(np.frombuffer(buffer, dtype=dtype, count=size // dtype.itemsize, offset=offset).reshape(-1, *shape))
            assert shape == t.shape
        offset += size
    assert offset == len(buffer)
    return out


def world_with(n, schema=SCHEMA):
    w = World(256, schema)
    ids = w.create_many(n)
    w.add(ids, "LocalToWorld", pos=(np.arange(n * 3, dtype=np.float32) / 8).reshape(n, 3))
    w.add(ids, "Renderable", kind=np.arange(n, dtype=np.uint16), flags=1)
    w.add(ids, "Timed", t0=np.arange(n, dtype=np.float32), duration=2.0)
    w.add(ids, "Params", values=np.ones((n, 4), dtype=np.float32))
    return w, ids


@pytest.mark.parametrize("n,r", [(0, 0), (1, 0), (3, 2), (64, 16)])
def test_scene_has_the_documented_form(n, r):
    scene_types, _, _, batched, _ = documented()
    w, ids = world_with(n)
    body, left_out, out_of_range = snapshot.table_body(w, snapshot.SCENE_FORM, 64)
    gone = np.arange(r, dtype=np.uint32)
    values = snapshot.scene_values(body, gone, epoch=7, rev=5, base=4 if r else 0)
    check_form(values, scene_types, [{"N": n, "R": r}.get(batched.get(i), 1) for i in range(7)])
    np.testing.assert_array_equal(values[0], [[2, 7, 5, 4 if r else 0]])
    np.testing.assert_array_equal(values[1], gone)
    np.testing.assert_array_equal(values[2], ids)
    assert out_of_range == 0
    assert left_out == 0
    # through the engine's own encoding (what REST and the WebSocket send), N = 0 included
    types = [name_to_port_value_type(t) for t in scene_types]
    wire = bytes(port_values_to_bytes(values, types, bytearray()))
    back = decode(wire, scene_types)
    for a, b in zip(values, back):
        assert b.shape == a.shape
        np.testing.assert_array_equal(a, b)
    assert snapshot.message_size("scene", values) == 76 + 4 * r + 52 * n  # 52 bytes per row, 4 per removed ID
    assert snapshot.message_size("scene", values) == len(wire) + 2 + len("scene")
    if n:
        # pos (1 mm steps), rot (x,y,z,w in 1/32767), scale (0.001 steps)
        np.testing.assert_array_equal(values[5][0], [0, 125, 250, 0, 0, 0, 32767, 1000, 1000, 1000])


def _scene_body_reference(world, max_n):
    """``snapshot.scene_body`` as it was before ``table_body``, kept here as the reference of ``table_body``."""
    rows = world.view(*snapshot.SCENE_COMPONENTS)
    left_out = max(0, len(rows) - max_n)
    rows = rows[:max_n]
    n = len(rows)
    body, out_of_range = [world.ids(rows).astype(np.uint32).reshape(n)], 0
    for port_type, pairs in snapshot.SCENE_FORM:
        name, _, k = port_type.partition("[")
        dtype, width = np.dtype(snapshot._schema.PORT_NAMES[name]), int(k.rstrip("]") or 1)
        cols = [world.col(c, f)[rows] for c, f in pairs]
        value = np.concatenate([col.reshape(n, int(np.prod(col.shape[1:]))) for col in cols], axis=1)
        if dtype == np.int16:
            value, out = snapshot.quantize_trs(value)
            out_of_range += out
        body.append(value.astype(dtype).reshape(n, width))
    return body, left_out, out_of_range


def test_table_body_of_the_scene_form_is_the_bytes_scene_body_made():
    """One function makes every table: with SCENE_FORM it gives the bytes, the rows left out and the values out of
    range that scene_body gave (random transforms, some outside +-32.767, more rows than the limit)."""
    assert not hasattr(snapshot, "scene_body")
    rng = np.random.default_rng(6)
    w, ids = world_with(70)
    w.add(ids, "LocalToWorld", pos=rng.uniform(-40, 40, (70, 3)).astype(np.float32),
          rot=rng.uniform(-1, 1, (70, 4)).astype(np.float32), scale=rng.uniform(-40, 40, (70, 3)).astype(np.float32))
    w.add(ids, "Params", values=rng.normal(size=(70, 4)).astype(np.float32))
    w.remove(ids[3], "Timed")
    for max_n in (0, 10, 64):
        body, left_out, out_of_range = snapshot.table_body(w, snapshot.SCENE_FORM, max_n)
        old_body, old_left_out, old_out_of_range = _scene_body_reference(w, max_n)
        assert (left_out, out_of_range) == (old_left_out, old_out_of_range)
        assert left_out == 69 - max_n and (out_of_range > 0) == (max_n > 0)
        types = [name_to_port_value_type(t) for t in snapshot.SCENE_TYPES]
        new = snapshot.scene_values(body, snapshot.NO_IDS, 7, 5, 0)
        old = snapshot.scene_values(old_body, snapshot.NO_IDS, 7, 5, 0)
        assert [v.dtype for v in new] == [v.dtype for v in old]
        assert bytes(port_values_to_bytes(new, types, bytearray())) == bytes(port_values_to_bytes(old, types, bytearray()))


def test_scene_is_cut_at_the_limit():
    w, ids = world_with(70)
    body, left_out, _ = snapshot.table_body(w, snapshot.SCENE_FORM, 64)
    assert len(body[0]) == 64 and left_out == 6


def test_only_entities_with_every_public_type_are_in_the_scene():
    w, ids = world_with(3)
    w.remove(ids[1], "Renderable")
    body, _, _ = snapshot.table_body(w, snapshot.SCENE_FORM, 64)
    np.testing.assert_array_equal(body[0], ids[[0, 2]])


def test_the_values_of_a_row_are_made_as_the_scene_form_says():
    """Version 2: after the id, each value of a row is its (component, field) pairs of SCENE_FORM in order, in the
    port type of the table (the transform in i16 steps)."""
    assert snapshot.SCENE_TYPES[3:] == tuple(t for t, _ in snapshot.SCENE_FORM)
    assert snapshot.SCENE_COMPONENTS == ("Renderable", "Timed", "LocalToWorld", "Params")
    w, ids = world_with(5)
    w.add(ids, "LocalToWorld", pos=(np.arange(15, dtype=np.float32) / 8).reshape(5, 3),
          rot=np.tile([0.0, 0.0, 0.6, 0.8], (5, 1)), scale=np.full((5, 3), 2.0))
    body, _, out_of_range = snapshot.table_body(w, snapshot.SCENE_FORM, 64)
    assert out_of_range == 0 and len(body) == 1 + len(snapshot.SCENE_FORM)
    np.testing.assert_array_equal(body[0], ids)
    rows = w.indices(ids)
    for value, (port_type, pairs) in zip(body[1:], snapshot.SCENE_FORM):
        t = name_to_port_value_type(port_type)
        assert value.dtype == data_type_to_numpy_dtype(t.data_type) and value.shape == (5, *t.shape)
        parts = [w.col(c, f)[rows].reshape(5, -1).astype(np.float64) for c, f in pairs]
        expected = np.concatenate(parts, axis=1)
        if port_type.startswith("i16"):
            expected = snapshot.quantize_trs(expected)[0]
        np.testing.assert_array_equal(value, expected.astype(value.dtype))
    # the same rows, written out by hand
    np.testing.assert_array_equal(body[1], [[k, 1] for k in range(5)])
    np.testing.assert_array_equal(body[2], [[k, 2.0] for k in range(5)])
    np.testing.assert_array_equal(body[3][1], [375, 500, 625, 0, 0, 19660, 26214, 2000, 2000, 2000])
    np.testing.assert_array_equal(body[4], np.ones((5, 4)))


def test_the_steps_are_far_finer_than_the_10_cm_line():
    rng = np.random.default_rng(3)
    n = 2000
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    trs = np.concatenate([rng.uniform(-30, 30, (n, 3)), q, rng.uniform(0.01, 30, (n, 3))], axis=1).astype(np.float32)
    steps, out_of_range = snapshot.quantize_trs(trs)
    assert steps.dtype == np.int16 and out_of_range == 0
    back = snapshot.dequantize_trs(steps)
    assert np.abs(back[:, :3] - trs[:, :3]).max() <= 0.00051  # 0.5 mm: 1/200 of the 10 cm line
    assert np.abs(back[:, 7:] - trs[:, 7:]).max() <= 0.00051
    qa = trs[:, 3:7].astype(np.float64)
    qa /= np.linalg.norm(qa, axis=1, keepdims=True)
    qb = back[:, 3:7] / np.linalg.norm(back[:, 3:7], axis=1, keepdims=True)  # the receiver makes it unit again
    angle = 4 * np.arcsin(np.linalg.norm(qb - qa, axis=1) / 2)  # the turn between the two rotations
    assert np.degrees(angle.max()) < 0.005 and angle.max() * 5.0 < 0.0005  # under 0.5 mm at 5 m from the pivot
    # outside the range: held at the edge and counted
    steps, out_of_range = snapshot.quantize_trs(np.array([[40, -40, 0, 0, 0, 0, 1, 1, 1, 50]], dtype=np.float32))
    assert out_of_range == 3 and steps[0].tolist() == [32767, -32767, 0, 0, 0, 0, 32767, 1000, 1000, 32767]


def apply(state, values):
    """What a receiver does with one scene message (a dict id -> row)."""
    head, gone, ids = values[0][0], values[1], values[2]
    if head[3] == 0:
        state.clear()
    for i in gone.tolist():
        del state[i]
    for k, i in enumerate(ids.tolist()):
        state[i] = tuple(v[k].tobytes() for v in values[3:])
    return state


def test_the_changes_rebuild_the_scene_and_carry_only_what_changed():
    rng = np.random.default_rng(5)
    w, ids = world_with(40)
    ids = list(ids)
    sent, state, rev = None, {}, 0
    for step in range(60):
        if step:
            for i in sorted(rng.choice(len(ids) - 2, 3, replace=False) + 2, reverse=True):  # 3 go, 3 come, 2 change
                w.destroy(np.array([ids.pop(i)], dtype=np.uint32))
            new = w.create_many(3)
            w.add(new, "LocalToWorld", pos=rng.uniform(-1, 1, (3, 3)).astype(np.float32))
            w.add(new, "Renderable", kind=1, flags=0)
            w.add(new, "Timed", t0=float(step), duration=2.0)
            w.add(new, "Params", values=np.zeros((3, 4), dtype=np.float32))
            ids += list(new)
            changed = np.array(ids[:2], dtype=np.uint32)
            w.col("Params", "values")[changed & 0xFFFFF] = step + 100
        body, _, _ = snapshot.table_body(w, snapshot.SCENE_FORM, 64)
        removed, rows = snapshot.scene_delta(sent, body)
        if step:
            assert len(removed) == 3 and len(rows[0]) == 5  # 3 new and 2 that differ: whole rows
            assert all(len(column) == 5 for column in rows)
        rev += 1
        values = snapshot.scene_values(rows, removed, 9, rev, rev - 1 if step else 0)
        apply(state, values)
        sent = body
        assert state == apply({}, snapshot.scene_values(body, snapshot.NO_IDS, 9, rev, 0))  # the same as a keyframe
    # nothing changed: nothing to send; a move below one step is no change
    w.col("LocalToWorld", "pos")[np.array(ids[:1]) & 0xFFFFF] += 0.0002
    body, _, _ = snapshot.table_body(w, snapshot.SCENE_FORM, 64)
    removed, rows = snapshot.scene_delta(sent, body)
    assert snapshot.same_body(sent, body) and len(removed) == 0 and len(rows[0]) == 0


def test_signals_and_catalog_have_the_documented_form():
    _, signals_types, catalog_types, _, _ = documented()
    g = np.arange(16, dtype=np.float32)
    values = snapshot.signals_values(3, 100, 12.5, g, 4)
    check_form(values, signals_types, [1, 1, 4])
    assert snapshot.signals_values(3, 100, 12.5, g)[2].shape == (16,) and snapshot.signals_values(3, 100, 12.5, g, 0)[2].shape == (0,)
    np.testing.assert_array_equal(values[0], [[3, 100]])
    assert values[1][0] == 12.5
    wire = bytes(port_values_to_bytes(values, [name_to_port_value_type(t) for t in signals_types], bytearray()))
    back = decode(wire, signals_types)
    np.testing.assert_array_equal(back[2], g[:4])
    assert snapshot.message_size("signals", values) == len(wire) + 2 + len("signals") == 46 + 4 * 4

    doc = Publisher(lambda port, values: None).catalog_doc(World(4, SCHEMA), Context())
    assert doc["schema"] == SCHEMA["components"] and doc["limits"] == documented()[4]
    values = snapshot.json_values(doc)
    assert len(values) == 1 and values[0].shape == (1,) and values[0].dtype == np.dtypes.StringDType()
    wire = bytes(port_values_to_bytes(values, [name_to_port_value_type(t) for t in catalog_types], bytearray()))
    read = json.loads(decode(wire, catalog_types)[0][0])
    assert read == doc and {"schema", "kinds", "prefabs", "format"} <= set(read)
    assert snapshot.message_size("catalog", values) == len(wire) + 2 + len("catalog")


def test_pacer_limits_the_scene_and_sends_keyframes():
    dt = 1 / 30
    # the scene changes on every tick: at most 2 a second; every 10 s one of them is a keyframe
    p = snapshot.Pacer(2.0, 10.0, 5.0)
    sends = [p.step(i * dt, True) for i in range(900)]  # 30 s
    scene_times = [i * dt for i, s in enumerate(sends) if s[1]]
    assert min(np.diff(scene_times)) >= 0.5 and 54 <= len(scene_times) <= 61
    key_times = [i * dt for i, s in enumerate(sends) if s[2]]
    assert len(key_times) == 3 and key_times[0] == 0 and all(10.0 - dt <= g <= 10.6 for g in np.diff(key_times))
    assert all(s[1] for s in sends if s[2])  # a keyframe is a scene
    assert 149 <= sum(s[0] for s in sends) <= 151  # signals: 5 a second
    # nothing changes: only the keyframes, 10 s apart
    p = snapshot.Pacer(2.0, 10.0, 5.0)
    sends = [p.step(i * dt, False) for i in range(901)]
    scene_times = [i * dt for i, s in enumerate(sends) if s[1]]
    assert len(scene_times) == 4 and max(np.diff(scene_times)) <= 10.0 + 1e-9
    assert [s[2] for s in sends if s[1]] == [True] * 4
    # a slower clock (25 Hz with jitter) still gives 5 signals a second on average
    p, rng, t, n = snapshot.Pacer(2.0, 10.0, 5.0), np.random.default_rng(1), 0.0, 0
    while t < 20.0:
        n += p.step(t, False)[0]
        t += 0.04 + rng.uniform(-0.004, 0.004)
    assert 98 <= n <= 101
