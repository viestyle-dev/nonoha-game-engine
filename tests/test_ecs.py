import numpy as np
import pytest

from nonoha_game_engine.ecs import World, id_index, id_version, make_id

FIELDS = {"v": {"dtype": "float32", "shape": [3]}}


def make_world(capacity=8):
    w = World(capacity)
    w.register("A", {"fields": FIELDS})
    w.register("B", {"fields": {"n": {"dtype": "uint16", "default": 7}}})
    w.register("C", {"fields": {}})
    w.register("Cmd", {"fields": {"x": {"dtype": "float32"}}, "command": True})
    return w


def test_id_is_u32_with_20_bit_index_and_12_bit_version():
    i = make_id(0xFFFFF, 0xFFF)
    assert i.dtype == np.uint32 and int(i) == 0xFFFFFFFF
    assert int(make_id(5, 3)) == (3 << 20) | 5
    assert int(id_index(make_id(5, 3))) == 5 and int(id_version(make_id(5, 3))) == 3
    assert int(id_version(make_id(1, 0x1000))) == 0  # the version wraps at 12 bits


def test_a_destroyed_index_comes_back_with_the_next_version():
    w = make_world()
    a = w.create()
    assert w.destroy(a) == 1
    assert not w.is_alive(a)[0]
    b = w.create_many(8)
    again = b[id_index(b) == id_index(a)][0]
    assert int(id_version(again)) == int(id_version(a)) + 1
    assert w.is_alive(again)[0] and not w.is_alive(a)[0]
    assert w.destroy(a) == 0  # the old id names nothing


def test_version_wraps_after_4096_uses():
    w = World(1)
    for _ in range(4096):
        w.destroy(w.create())
    assert int(id_version(w.create())) == 0


def test_columns_are_ndarrays_and_marks_are_bools():
    w = make_world()
    ids = w.create_many(3)
    w.add(ids, "A", v=np.arange(9, dtype=np.float32).reshape(3, 3))
    w.add(ids[:2], "B")
    assert isinstance(w.col("A", "v"), np.ndarray) and w.col("A", "v").shape == (8, 3)
    assert w.has("A").dtype == bool and w.has("A").sum() == 3
    np.testing.assert_array_equal(w.col("A", "v")[id_index(ids[2])], [6, 7, 8])
    np.testing.assert_array_equal(w.col("B", "n")[id_index(ids[:2])], [7, 7])  # the default


def test_view_includes_and_excludes():
    w = make_world()
    ids = w.create_many(4)
    w.add(ids, "A")
    w.add(ids[1:], "B")
    w.add(ids[3:], "C")
    np.testing.assert_array_equal(w.ids(w.view("A", "B", exclude=("C",))), ids[1:3])
    np.testing.assert_array_equal(w.ids(w.view("A", exclude=("B",))), ids[:1])
    w.destroy(ids[1])
    np.testing.assert_array_equal(w.ids(w.view("A", "B")), ids[2:])
    w.remove(ids[2], "B")
    np.testing.assert_array_equal(w.ids(w.view("A", "B")), ids[3:])


def test_destroy_takes_every_type_off():
    w = make_world()
    a = w.create()
    w.add(a, "A")
    w.destroy(a)
    b = w.create()  # the same row
    assert id_index(b) == id_index(a) and len(w.view("A")) == 0


def test_a_full_world_gives_fewer_ids():
    w = make_world(4)
    assert len(w.create_many(6)) == 4 and w.count == 4
    assert len(w.create_many(1)) == 0
    with pytest.raises(RuntimeError):
        w.create()
    with pytest.raises(ValueError):
        World(65536)


def test_requests_wait_in_the_queue_until_drained():
    w = make_world()
    w.request("spawn", 1, 2)
    w.request("edit", 3)
    assert w.count == 0
    assert w.drain_requests() == [("spawn", (1, 2)), ("edit", (3,))]
    assert w.drain_requests() == []


def test_command_types_are_cleared():
    w = make_world()
    ids = w.create_many(2)
    w.add(ids, "Cmd", x=1.0)
    w.add(ids, "A")
    w.clear_commands()
    assert len(w.view("Cmd")) == 0 and len(w.view("A")) == 2
