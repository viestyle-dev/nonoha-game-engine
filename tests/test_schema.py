"""The schema of one world: types are declared by a spec, compared in the normalized form, and go out in the catalog."""

import json
from types import SimpleNamespace
import pathlib

import numpy as np
import pytest

from nonoha_game_engine import schema, snapshot
from nonoha_game_engine.ecs import World
from nonoha_game_engine.publisher import Publisher, catalog_doc
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.systems import Context

GOLDEN = pathlib.Path(__file__).parent / "golden" / "world-v1.json"
SPEED = {"fields": {"v": {"dtype": "float32", "shape": [3], "default": [0, 0, 1]}}, "public": True}


def catalogs():
    """A publisher, and the catalogs it sends (as JSON)."""
    sent = []
    pub = Publisher(lambda port, values: sent.append(json.loads(values[0][0])) if port == "catalog" else None)
    return pub, sent


def test_1_the_same_form_is_taken_as_it_is():
    w = World(4)
    t = w.register("Speed", SPEED)
    rev = w.schema_rev
    same = {"public": True, "fields": {"v": {"dtype": "f32", "shape": [3], "default": [0.0, 0.0, 1.0]}}}
    assert w.register("Speed", same) is t
    assert w.schema_rev == rev and w.types["Speed"].spec == SPEED  # the spec first given is kept


OTHERS = [
    {"fields": {"v": {"dtype": "float64", "shape": [3], "default": [0, 0, 1]}}, "public": True},  # dtype
    {"fields": {"v": {"dtype": "float32", "shape": [4]}}, "public": True},  # shape
    {"fields": {"v": {"dtype": "float32", "shape": [3]}}, "public": True},  # default
    {"fields": {"v": {"dtype": "float32", "shape": [3], "default": [0, 0, 1]}}},  # a mark
    {"fields": {"w": {"dtype": "float32", "shape": [3], "default": [0, 0, 1]}}, "public": True},  # a field's name
    {"public": True},  # no fields
]


def test_2_another_form_is_an_error():
    w = World(4)
    w.register("Speed", SPEED)
    rev = w.schema_rev
    for other in OTHERS:
        with pytest.raises(ValueError):
            w.register("Speed", other)
    with pytest.raises(ValueError):
        w.register("Tag", {})  # a spec without fields is an error for a new name too
    assert set(w.types) == {"Speed"} and w.schema_rev == rev and w.types["Speed"].spec == SPEED


def test_3_adding_a_type_raises_the_rev():
    w = World(4, SCHEMA)
    rev = w.schema_rev
    assert rev == len(SCHEMA["components"])
    w.register("Tag", {"fields": {}})
    assert w.schema_rev == rev + 1
    w.register("Tag", {"fields": {}})
    assert w.schema_rev == rev + 1


def test_4_dump_is_schema_json():
    w = World(4, SCHEMA)
    assert schema.dump(w) == SCHEMA["components"]
    assert list(schema.dump(w)) == list(SCHEMA["components"])


def test_5_a_type_added_goes_out_in_the_catalog():
    w, ctx = World(4, SCHEMA), Context()
    pub, sent = catalogs()
    pub.publish(w, ctx, 1, 0, 0.0)
    pub.publish(w, ctx, 1, 1, 0.1)
    assert len(sent) == 1 and "Speed" not in sent[0]["schema"]
    w.register("Speed", SPEED)
    pub.publish(w, ctx, 1, 2, 0.2)
    assert len(sent) == 2 and sent[1]["schema"]["Speed"] == SPEED
    w.register("Speed", SPEED)  # the same form: no new catalog
    pub.publish(w, ctx, 1, 3, 0.3)
    assert len(sent) == 2


def test_6_without_types_added_the_catalog_has_the_same_bytes():
    """The first catalog of the golden record (sent before the schema was the world's) and the one made now."""
    record = json.loads(GOLDEN.read_text(encoding="utf-8"))
    first = next(e for e in record["events"] if e["port"] == "catalog")
    old = bytes.fromhex(first["values"][0]["utf8"][0])
    given = {k: v for k, v in json.loads(old).items() if k not in ("format", "schema", "scene", "steps", "limits", "prefabs")}
    ctx = Context(resources=given, prefabs=SimpleNamespace(names=json.loads(old)["prefabs"]))  # the prefab names only
    doc = catalog_doc(World(4, SCHEMA), ctx, json.loads(old)["limits"])
    assert str(snapshot.json_values(doc)[0][0]).encode("utf-8") == old


def test_7_f32_float32_and_f4_are_one_form():
    forms = [schema.normalize({"fields": {"x": {"dtype": d}}}) for d in ("f32", "float32", "f4")]
    assert all(schema.same(forms[0], f) for f in forms) and forms[0]["fields"]["x"]["dtype"] == "float32"
    # the short port names are read before numpy's: u8 is 8 bits (numpy reads "u8" as uint64)
    assert schema.normalize({"fields": {"x": {"dtype": "u8"}}})["fields"]["x"]["dtype"] == "uint8"
    assert schema.normalize({"fields": {"x": {"dtype": "i8"}}})["fields"]["x"]["dtype"] == "int8"
    w = World(4)
    w.register("Speed", {"fields": {"x": {"dtype": "f32"}}})
    assert w.col("Speed", "x").dtype == np.float32


def test_8_default_shape_and_marks_not_written_are_zero_empty_and_false():
    short = schema.normalize({"fields": {"x": {"dtype": "uint16"}, "v": {"dtype": "float32", "shape": [2]}}})
    full = schema.normalize({"fields": {"v": {"dtype": "float32", "shape": [2], "default": [0, 0]},
                                        "x": {"dtype": "uint16", "shape": [], "default": 0}},
                             "public": False, "persist": False, "command": False})
    assert schema.same(short, full)
    assert short["fields"]["x"]["shape"] == () and not any(short[k] for k in schema.MARKS)


def test_9_a_dtype_that_is_not_a_number_is_an_error():
    w = World(4)
    rev = w.schema_rev
    for dtype in ("str", "any", "object", "<U4"):
        with pytest.raises(ValueError):
            w.register("Tag", {"fields": {"label": {"dtype": dtype}}})
    assert w.schema_rev == rev and "Tag" not in w.types
    for number in ("bool", "u8", "int64", "f64", "c64"):  # bool, integers, floats, complex are taken
        schema.normalize({"fields": {"x": {"dtype": number}}})


# -- requires: the types an entity is given with a type (World.add), and the numbers that are not finite --
TAG = {"fields": {}}
A = {"fields": {"x": {"dtype": "f32", "default": 1.5}}}


def test_10_add_gives_the_required_types_with_their_defaults_down_the_chain_and_once_in_a_ring():
    w = World(8)
    w.register("Tag", TAG)
    w.register("a", {**A, "requires": ["b", "Tag", "Unknown"]})  # a type the world does not have is passed over
    w.register("b", {"fields": {"y": {"dtype": "i32", "default": 7}}, "requires": ["a", "c"]})  # a ring: a -> b -> a
    w.register("c", {"fields": {"z": {"dtype": "u8", "default": 3}}})
    e = w.create()
    w.add(e, "a", x=2.0)
    row = w.indices([e])[0]
    assert w.has("a")[row] and w.has("b")[row] and w.has("c")[row] and w.has("Tag")[row]
    assert w.col("a", "x")[row] == 2.0 and w.col("b", "y")[row] == 7 and w.col("c", "z")[row] == 3
    # the chain is followed down to MAX_DEPTH: t0 -> t1 -> … ; a type deeper than that is not given
    from nonoha_game_engine.ecs import MAX_DEPTH
    for i in range(MAX_DEPTH + 2):
        w.register(f"t{i}", {"fields": {}, "requires": [f"t{i + 1}"]})
    e = w.create()
    w.add(e, "t0")
    row = w.indices([e])[0]
    given = [i for i in range(MAX_DEPTH + 2) if w.has(f"t{i}")[row]]
    assert given == list(range(MAX_DEPTH + 1))


def test_11_a_required_type_the_entity_has_keeps_its_values():
    w = World(8)
    w.register("b", {"fields": {"y": {"dtype": "i32", "default": 7}}})
    w.register("a", {**A, "requires": ["b"]})
    has_b, no_b = w.create(), w.create()
    w.add(has_b, "b", y=42)
    w.add([has_b, no_b], "a")
    rows = w.indices([has_b, no_b])
    assert w.col("b", "y")[rows].tolist() == [42, 7] and w.has("b")[rows].all()


def test_12_same_compares_requires():
    with_b = schema.normalize({**A, "requires": ["b", "Tag"]})
    assert schema.same(with_b, schema.normalize({**A, "requires": ["Tag", "b", "b"]}))  # an order, not a list
    assert not schema.same(with_b, schema.normalize({**A, "requires": ["b"]}))
    assert not schema.same(with_b, schema.normalize(A))
    assert schema.normalize(A)["requires"] == ()
    w = World(4)
    w.register("a", A)
    with pytest.raises(ValueError):
        w.register("a", {**A, "requires": ["b"]})
    with pytest.raises(ValueError):
        schema.normalize({**A, "requires": "b"})


def test_13_numbers_that_are_not_finite_are_words_and_the_doc_is_strict_json():
    w = World(4)
    w.register("v", {"fields": {"p": {"dtype": "f32", "shape": [2, 2]}, "c": {"dtype": "c64"}, "s": {"dtype": "f64"}}})
    e = w.create()
    w.add(e, "v", p=[[np.nan, 1.0], [np.inf, -np.inf]], c=complex(np.nan, 2.0), s=np.inf)
    doc = schema.entity_doc(w, w.indices([e]))
    text = snapshot.json_values(doc)[0][0]
    assert json.loads(text, parse_constant=lambda name: pytest.fail(f"not strict JSON: {name}")) == {
        str(e): {"v": {"p": [["NaN", 1.0], ["Infinity", "-Infinity"]], "c": ["NaN", 2.0], "s": "Infinity"}}}
    with pytest.raises(ValueError):  # json_values does not write NaN itself
        snapshot.json_values({"x": float("nan")})


def test_14_the_words_are_numbers_again_in_requests_values():
    from nonoha_game_engine import requests
    w = World(4)
    w.register("v", {"fields": {"p": {"dtype": "f32", "shape": [2, 2]}, "s": {"dtype": "f64"}}})
    out = requests._values(w, None, "v", {"p": [["NaN", 1.0], ["Infinity", "-Infinity"]], "s": "NaN"})
    assert out["p"].dtype == np.float32 and np.isnan(out["p"][0, 0]) and out["p"][0, 1] == 1.0
    assert out["p"][1].tolist() == [np.inf, -np.inf] and np.isnan(out["s"])
    # a word read back is the number written: the value of a field goes there and back the same
    back = schema._plain(out["p"])
    assert back == [["NaN", 1.0], ["Infinity", "-Infinity"]]


def test_15_a_default_that_is_not_finite_goes_out_as_a_word_and_the_publish_goes_on():
    """A type whose ``default`` is NaN or Infinity: the catalog's ``schema`` has the words (``schema._plain``), it is
    strict JSON, and the publish goes on past it (stats go out). A finite default is written as it was given."""
    w, ctx = World(4, SCHEMA), Context()
    w.register("Probe", {"fields": {"x": {"dtype": "f32", "default": float("nan")},
                                    "v": {"dtype": "f64", "shape": [3], "default": [1, float("inf"), -float("inf")]},
                                    "k": {"dtype": "f32", "shape": [2], "default": [1, 0.5]}}, "public": True})
    sent = []
    pub = Publisher(lambda port, values: sent.append((port, values)))
    for tick in range(4):
        pub.publish(w, ctx, 1, tick, tick * 0.6)
    ports = [p for p, _ in sent]
    assert ports.count("catalog") == 1 and "stats" in ports
    text = next(v for p, v in sent if p == "catalog")[0][0]
    doc = json.loads(text, parse_constant=lambda name: pytest.fail(f"not strict JSON: {name}"))
    fields = doc["schema"]["Probe"]["fields"]
    assert fields["x"]["default"] == "NaN" and fields["v"]["default"] == [1.0, "Infinity", "-Infinity"]
    assert fields["k"]["default"] == [1, 0.5]  # finite: as given (the catalog's bytes stay the same)
    assert np.isnan(w.types["Probe"].spec["fields"]["x"]["default"])  # the spec the world keeps is not changed
