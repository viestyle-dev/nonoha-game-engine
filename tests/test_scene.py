"""scene.py: the doc of a world (to_doc), spreading a doc (instantiate), the root's value (root_value)."""

import json

import numpy as np
import pytest

from nonoha_game_engine import requests as requests_, scene, systems
from nonoha_game_engine.ecs import World, id_index
from nonoha_game_engine.schema import SCHEMA

TAG = {"persist": True, "fields": {"v": {"dtype": "float32", "shape": [2]}, "n": {"dtype": "uint16", "default": 3}}}
TEMP = {"fields": {"x": {"dtype": "float32"}}}  # not persist


def make_world(capacity=64):
    w = World(capacity, SCHEMA)
    w.register("Tag", TAG)
    w.register("Temp", TEMP)
    return w


def ctx():
    return systems.Context()


def parent_of(w, ids):
    return w.col("Parent", "parent")[w.indices(ids)]


def prefab(root_components, *children, prefab_of_root=None):
    """A prefab doc: the root (id 1) and its children (ids 2, …), each child ``(components, prefab or None)``."""
    root = {"id": 1, "components": root_components}
    if prefab_of_root:
        root["prefab"] = prefab_of_root
    entities = [root]
    for i, (components, sub) in enumerate(children, start=2):
        e = {"id": i, "parent": 1, "components": components}
        if sub:
            e["prefab"] = sub
        entities.append(e)
    return {"format": 1, "entities": entities}


def test_saved_and_read_back_the_persist_values_the_names_and_the_parents_are_the_same():
    w = make_world()
    a, b, c = w.create_many(3)
    w.add(a, "LocalTransform", pos=np.array([1, 2, 3], np.float32))
    w.add(a, "Tag", v=np.array([np.nan, np.inf], np.float32), n=7)
    w.add(b, "Params", values=np.array([1, 0, 0, 0.5], np.float32))
    w.add(b, "Parent", parent=a)
    w.add(c, "Tag", v=np.array([-np.inf, 2], np.float32))
    w.add(c, "Parent", parent=b)
    w.set_name(a, "a")
    w.set_name(c, "c")
    doc = scene.to_doc(w, ctx())
    text = json.dumps(doc, allow_nan=False)  # strict JSON: the numbers that are not finite are words
    assert doc["components"] == {"Tag": TAG}  # the core types are not declared in the file
    assert [e.get("parent") for e in doc["entities"]] == [None, 1, 2]
    assert [e.get("name") for e in doc["entities"]] == ["a", None, "c"]

    w2 = make_world()
    w2.create_many(5)  # other rows: the entities read back get other IDs
    made = scene.instantiate(w2, ctx(), json.loads(text))
    assert scene.to_doc(w2, ctx()) == doc  # the values, the names and the parents
    a2, b2, c2 = (made.ids[i][0] for i in (1, 2, 3))
    assert list(made.roots) == [a2]
    assert sorted(w2.names.values()) == ["a", "c"]
    assert w2.names[int(id_index(a2))] == "a" and w2.names[int(id_index(c2))] == "c"
    assert int(id_index(b2)) not in w2.names
    assert parent_of(w2, [b2])[0] == a2 and parent_of(w2, [c2])[0] == b2
    v = w2.col("Tag", "v")[w2.indices([a2])][0]
    assert np.isnan(v[0]) and v[1] == np.inf and w2.col("Tag", "n")[w2.indices([a2])][0] == 7


def test_a_type_that_is_not_persist_is_not_written():
    w = make_world()
    a, b = w.create_many(2)
    w.add(a, "Tag")
    w.add(a, "Temp", x=1.0)
    w.add(a, "LocalToWorld")  # a core type that is public, not persist
    w.add(a, "Timed")
    w.add(b, "Temp", x=2.0)  # holds nothing to write: left out
    doc = scene.to_doc(w, ctx())
    assert doc["format"] == 1 and "Temp" not in doc["components"]
    assert [list(e["components"]) for e in doc["entities"]] == [["Tag"]]


def test_prefabs_in_prefabs_spread_three_deep():
    files = {
        "p1.prefab.json": prefab({"Tag": {"n": 1}}, ({"Tag": {"n": 11}}, "p2.prefab.json")),
        "p2.prefab.json": prefab({"Tag": {"n": 2, "v": [5, 5]}}, ({"Tag": {"n": 22}}, "p3.prefab.json")),
        "p3.prefab.json": prefab({"Tag": {"n": 3}}, ({"Tag": {"n": 33}}, None)),
    }
    doc = {"format": 1, "entities": [{"id": 1, "name": "top", "prefab": "p1.prefab.json"}]}
    w = make_world()
    made = scene.instantiate(w, ctx(), doc, prefabs=files)
    assert w.count == 4  # p1's root (the top); p2's root (p1's child); p3's root (p2's child); p3's child
    top = made.roots[0]
    n = w.col("Tag", "n")
    rows = {int(n[r]): r for r in w.view("Tag")}
    assert sorted(rows) == [1, 11, 22, 33]  # a prefab entity's components are written over its prefab's root
    assert w.col("Tag", "v")[rows[11]].tolist() == [5, 5]  # field by field: v is p2's root's, n is p1's
    chain = [rows[33], rows[22], rows[11], rows[1]]
    for child, up in zip(chain, chain[1:]):
        assert int(id_index(w.col("Parent", "parent")[child])) == up
    assert w.names == {int(id_index(top)): "top"}


def test_a_ring_of_prefabs_is_refused():
    files = {"a.prefab.json": prefab({}, ({}, "b.prefab.json")), "b.prefab.json": prefab({}, ({}, "a.prefab.json"))}
    doc = {"format": 1, "entities": [{"id": 1, "prefab": "a.prefab.json"}]}
    w = make_world()
    with pytest.raises(scene.SceneError, match="ring"):
        scene.instantiate(w, ctx(), doc, prefabs=files)
    assert w.count == 0  # checked whole before an entity is made


def test_a_prefab_with_two_roots_is_refused():
    two = {"format": 1, "entities": [{"id": 1, "components": {}}, {"id": 2, "components": {}}]}
    w = make_world()
    with pytest.raises(scene.SceneError, match="exactly one root"):
        scene.instantiate(w, ctx(), {"format": 1, "entities": [{"id": 1, "prefab": "two"}]}, prefabs={"two": two})
    holder = w.create()
    with pytest.raises(scene.SceneError, match="exactly one root"):
        scene.instantiate(w, ctx(), two, roots=[holder])
    with pytest.raises(scene.SceneError, match="exactly one root"):
        scene.root_value(two, "Tag", "n")
    assert w.count == 1
    assert len(scene.instantiate(w, ctx(), two).roots) == 2  # a scene may have two roots


def test_n_5_makes_five_copies():
    doc = prefab({"Tag": {"n": 1}}, ({"Tag": {"n": 2}}, None), ({"Tag": {"n": 3}}, None))
    doc["entities"][1]["name"] = "kid"
    w = make_world()
    made = scene.instantiate(w, ctx(), doc, n=5, root_values={"Tag": {"v": np.arange(10).reshape(5, 2)}})
    assert w.count == 15 and len(made.roots) == 5
    assert all(len(made.ids[i]) == 5 for i in (1, 2, 3))
    for k in range(5):
        assert parent_of(w, made.ids[2][k:k + 1])[0] == made.roots[k] == parent_of(w, made.ids[3][k:k + 1])[0]
    assert w.col("Tag", "v")[w.indices(made.roots)].tolist() == np.arange(10).reshape(5, 2).tolist()
    assert w.col("Tag", "n")[w.indices(made.roots)].tolist() == [1] * 5  # root_values over the file, field by field
    assert sorted(w.names.values()) == ["kid"] * 5
    assert scene.root_value(doc, "Tag", "n") == 1 and scene.root_value(doc, "Tag", "v", [0, 0]) == [0, 0]


def test_roots_are_used_as_roots_the_children_follow_the_spawner_and_a_full_world_counts_dropped():
    # the spawner (the prefab from the table, number 0) and instantiate called here give the same rows
    doc = {"format": 1, "entities": [
        {"id": 1, "components": {"LocalTransform": {"pos": [0, 1, 0]}, "Renderable": {"kind": 1}}},
        {"id": 2, "parent": 1, "components": {"LocalTransform": {"pos": [1, 0, 0]}, "Renderable": {"kind": 2}}},
        {"id": 3, "parent": 1, "components": {"LocalTransform": {"pos": [2, 0, 0]}, "Renderable": {"kind": 2}}}]}
    where = np.array([[0, 0, 0], [5, 0, 0], [9, 0, 0]], np.float32)

    def requests(w):
        ids = w.create_many(3)
        w.add(ids, "SpawnRequest", prefab=np.zeros(3, np.uint16), pos=where, params=np.zeros((3, 4), np.float32))
        return ids

    def children(w):
        rows = w.view("Parent")
        return rows.tolist(), w.col("Parent", "parent")[rows].tolist(), w.col("LocalTransform", "pos")[rows].tolist()

    old = make_world()
    requests(old)
    c_old = systems.Context()
    requests_.prefab_table(c_old).put("p", doc)
    systems.spawner(old, c_old)

    new = make_world()
    roots = requests(new)
    base = np.asarray(scene.root_value(doc, "LocalTransform", "pos"), np.float32)
    made = scene.instantiate(new, ctx(), doc, roots=roots, root_values={"LocalTransform": {"pos": where + base}})
    assert new.count == old.count == 9  # no row made for the roots
    assert made.roots.tolist() == roots.tolist()
    assert children(new) == children(old)  # the rows, the parents and the values of the children
    assert new.col("LocalTransform", "pos")[new.indices(roots)].tolist() == (where + base).tolist()

    full = make_world(capacity=5)
    roots = requests(full)
    c = ctx()
    made = scene.instantiate(full, c, doc, roots=roots)
    assert len(made.ids[2]) == 2 and len(made.ids[3]) == 0  # 2 rows left: the first child of 2 copies
    assert c.dropped_spawns == 1 + 3
    assert parent_of(full, made.ids[2]).tolist() == roots[:2].tolist()


def test_a_ring_of_parents_does_not_stop_to_doc_and_the_ring_goes_last_with_no_parent():
    """the table of requests makes no ring, but a world may hold one (``add`` Parent by hand). ``to_doc``
    ends; the entities of the ring are written after the trees, in row order, with no ``parent``."""
    w = make_world()
    a, b, c, d = w.create_many(4)
    for e, v in ((a, 1), (b, 2), (c, 3), (d, 4)):
        w.add(e, "Tag", v=np.array([v, 0], np.float32))
    w.add(b, "Parent", parent=c)  # b -> c -> b: a ring
    w.add(c, "Parent", parent=b)
    w.add(d, "Parent", parent=a)  # a tree beside it
    doc = scene.to_doc(w, ctx())
    assert [e["components"]["Tag"]["v"][0] for e in doc["entities"]] == [1, 4, 2, 3]
    assert [e.get("parent") for e in doc["entities"]] == [None, 1, None, None]
    assert [e["id"] for e in doc["entities"]] == [1, 2, 3, 4]
    w2 = make_world()
    scene.instantiate(w2, ctx(), doc)  # the doc it writes reads back
    assert int(w2.alive.sum()) == 4


def _n_by_name(w):
    """{name: Tag.n} of the named entities."""
    n = w.col("Tag", "n")
    return {name: int(n[r]) for r, name in w.names.items()}


def named(name, components, parent=1, prefab_path=None, i=None):
    e = {"id": i, "parent": parent, "name": name, "components": components}
    if prefab_path:
        e["prefab"] = prefab_path
    return e


def test_overrides_write_over_the_childrens_values_field_by_field():
    """``overrides`` of a prefab entity: ``{path: {type: {field: value}}}`` over that child's values."""
    files = {"p.prefab.json": {"format": 1, "entities": [
        {"id": 1, "name": "body", "components": {"Tag": {"n": 1}}},
        named("arm", {"Tag": {"n": 2, "v": [7, 8]}}, i=2),
        named("leg", {"Tag": {"n": 3}}, i=3)]}}
    doc = {"format": 1, "entities": [{"id": 1, "prefab": "p.prefab.json", "overrides": {
        "arm": {"Tag": {"n": 20}}, "leg": {"Tag": {"v": [1, 1]}, "Params": {"values": [0, 0, 0, 1]}}}}]}
    w = make_world()
    scene.instantiate(w, ctx(), doc, prefabs=files)
    assert _n_by_name(w) == {"body": 1, "arm": 20, "leg": 3}
    rows = {name: r for r, name in w.names.items()}
    assert w.col("Tag", "v")[rows["arm"]].tolist() == [7, 8]  # the field not named keeps the prefab's value
    assert w.col("Tag", "v")[rows["leg"]].tolist() == [1, 1]
    assert w.has("Params")[rows["leg"]] and w.col("Params", "values")[rows["leg"]].tolist() == [0, 0, 0, 1]
    # the prefab's doc is not changed: a second copy without overrides has the prefab's values
    scene.instantiate(w, ctx(), {"format": 1, "entities": [{"id": 1, "prefab": "p.prefab.json"}]}, prefabs=files)
    assert sorted(int(x) for x in w.col("Tag", "n")[w.view("Tag")]) == [1, 1, 2, 3, 3, 20]


def test_overrides_reach_into_prefabs_in_prefabs_by_a_deep_path():
    """A path goes into the prefab a child holds; the outer doc's overrides go over the inner prefab's own."""
    files = {
        "car.prefab.json": {"format": 1, "entities": [
            {"id": 1, "name": "car", "components": {"Tag": {"n": 1}}},
            named("wheel", {"Tag": {"n": 2}}, prefab_path="wheel.prefab.json", i=2)]},
        "wheel.prefab.json": {"format": 1, "entities": [
            {"id": 1, "name": "hub", "components": {"Tag": {"n": 3}}},
            named("tyre", {"Tag": {"n": 4}}, i=2),
            named("bolt", {"Tag": {"n": 5}}, parent=2, prefab_path="bolt.prefab.json", i=3)]},
        "bolt.prefab.json": {"format": 1, "entities": [
            {"id": 1, "name": "bolt", "components": {"Tag": {"n": 6}}},
            named("nut", {"Tag": {"n": 7}}, i=2)]},
    }
    files["car.prefab.json"]["entities"][1]["overrides"] = {"tyre": {"Tag": {"n": 40}}, "tyre/bolt/nut": {"Tag": {"n": 70}}}
    doc = {"format": 1, "entities": [{"id": 1, "prefab": "car.prefab.json", "overrides": {
        "wheel/tyre": {"Tag": {"n": 41}}, "wheel/tyre/bolt": {"Tag": {"n": 50}}}}]}
    w = make_world()
    scene.instantiate(w, ctx(), doc, prefabs=files)
    # car's root; wheel (over hub); tyre: 41 over 40 over 4; bolt (over bolt's root) 50; nut 70 (car's own overrides)
    assert _n_by_name(w) == {"car": 1, "wheel": 2, "tyre": 41, "bolt": 50, "nut": 70}
    assert w.count == 5


def test_an_override_whose_path_leads_to_no_entity_is_refused():
    files = {"p.prefab.json": {"format": 1, "entities": [
        {"id": 1, "components": {}}, named("arm", {"Tag": {}}, i=2), named("hand", {"Tag": {}}, parent=2, i=3)]}}
    w = make_world()
    for overrides, match in (({"leg": {"Tag": {"n": 1}}}, "leads to no entity"),
                             ({"arm/finger": {"Tag": {"n": 1}}}, "'arm/finger'"),
                             ({"hand": {"Tag": {"n": 1}}}, "leads to no entity"),  # not a child of the root
                             ({"arm//hand": {"Tag": {"n": 1}}}, "not a path"),
                             ({"arm": {"Tag": {"no": 1}}}, "no field"),  # the value: requests._values
                             ({"arm": [1]}, "must be")):
        doc = {"format": 1, "entities": [{"id": 1, "prefab": "p.prefab.json", "overrides": overrides}]}
        with pytest.raises(scene.SceneError, match=match):
            scene.instantiate(w, ctx(), doc, prefabs=files)
    with pytest.raises(scene.SceneError, match="needs 'prefab'"):
        scene.instantiate(w, ctx(), {"format": 1, "entities": [{"id": 1, "overrides": {"arm": {}}}]})
    assert w.count == 0  # checked whole before an entity is made


def test_an_override_whose_path_passes_two_siblings_of_the_same_name_is_refused():
    """Names are one per siblings on the path of an override only: the doc is refused; the World does not ask it."""
    files = {"p.prefab.json": {"format": 1, "entities": [
        {"id": 1, "components": {}},
        named("arm", {"Tag": {"n": 1}}, i=2), named("arm", {"Tag": {"n": 2}}, i=3),
        named("hand", {"Tag": {"n": 3}}, parent=2, i=4), named("leg", {"Tag": {"n": 4}}, i=5)]}}
    w = make_world()
    for path in ("arm", "arm/hand"):
        doc = {"format": 1, "entities": [{"id": 1, "prefab": "p.prefab.json", "overrides": {path: {"Tag": {"n": 9}}}}]}
        with pytest.raises(scene.SceneError, match="2 siblings named 'arm'"):
            scene.instantiate(w, ctx(), doc, prefabs=files)
    assert w.count == 0
    # a path that does not pass them is taken; the prefab with two arms spreads as it is
    doc = {"format": 1, "entities": [{"id": 1, "prefab": "p.prefab.json", "overrides": {"leg": {"Tag": {"n": 9}}}}]}
    scene.instantiate(w, ctx(), doc, prefabs=files)
    assert sorted(int(x) for x in w.col("Tag", "n")[w.view("Tag")]) == [1, 2, 3, 9]
    assert sorted(w.names.values()) == ["arm", "arm", "hand", "leg"]


# -- the link to a prefab: World.origins, and to_doc writing prefab and overrides --

CAR = "prefabs/car.prefab.json"
WHEEL = "prefabs/wheel.prefab.json"


def car_files(**more):
    """car: the root "car" and a child "wheel" (the prefab wheel: "hub" and its child "tyre")."""
    files = {
        CAR: {"format": 1, "entities": [
            {"id": 1, "name": "car", "components": {"Tag": {"n": 1}}},
            named("wheel", {"Tag": {"n": 2}}, prefab_path=WHEEL, i=2)]},
        WHEEL: {"format": 1, "entities": [
            {"id": 1, "name": "hub", "components": {"Tag": {"n": 3}}},
            named("tyre", {"Tag": {"n": 4, "v": [1, 1]}}, i=2)]},
    }
    files.update(more)
    return files


def folder_ctx(tmp_path, files):
    """A Context whose data folder holds ``files`` ({path: doc}): its prefab table reads them, as the World's does."""
    for path, doc in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(doc), encoding="utf-8")
    return systems.Context(data_dir=tmp_path)


def rows_by_name(w):
    return {name: r for r, name in w.names.items()}


def place(w, c, path, overrides=None, name=None):
    """One entity of a doc that names the prefab ``path`` (as a scene does), spread; its root's ID."""
    e = {"id": 1, "prefab": path}
    if overrides:
        e["overrides"] = overrides
    if name:
        e["name"] = name
    return scene.instantiate(w, c, {"format": 1, "entities": [e]}, prefabs=requests_.prefab_table(c).read).roots[0]


def test_spawn_and_prefabs_in_prefabs_give_the_roots_their_origin(tmp_path):
    files = car_files(**{"prefabs/body.prefab.json": prefab({"Tag": {"n": 9}}, prefab_of_root=CAR)})
    c = folder_ctx(tmp_path, files)
    w = make_world()
    number = requests_.prefab_table(c).number("car")
    ids = w.create_many(2)
    w.add(ids, "SpawnRequest", prefab=np.full(2, number, np.uint16), pos=np.zeros((2, 3), np.float32),
          params=np.zeros((2, 4), np.float32))
    systems.spawner(w, c)
    hubs = [r for r, name in w.names.items() if name == "wheel"]
    assert {r: w.origins[r] for r in w.indices(ids).tolist()} == {r: CAR for r in w.indices(ids).tolist()}
    assert len(hubs) == 2 and all(w.origins[r] == WHEEL for r in hubs)  # the prefab a prefab holds
    assert len(w.origins) == 4  # the tyres and nothing else have none

    w2 = make_world()
    plain = w2.create()
    top = place(w2, c, CAR)  # a doc (a scene) that names the prefab
    body = place(w2, c, "prefabs/body.prefab.json")  # a prefab whose root is a prefab: the outermost is the origin
    assert w2.origins[int(id_index(top))] == CAR and w2.origins[int(id_index(body))] == "prefabs/body.prefab.json"
    assert int(id_index(plain)) not in w2.origins
    assert sorted(w2.origins.values()) == sorted([CAR, WHEEL, "prefabs/body.prefab.json", WHEEL])


def test_destroy_takes_the_origin_off_with_the_row(tmp_path):
    c = folder_ctx(tmp_path, car_files())
    w = make_world()
    top = place(w, c, CAR)
    wheel = rows_by_name(w)["wheel"]
    row = int(id_index(top))
    assert w.destroy(top) == 1
    assert row not in w.origins and w.origins == {wheel: WHEEL}  # only that row's
    again = w.create()
    assert int(id_index(again)) == row and row not in w.origins  # the row used again starts without one


def test_to_doc_writes_prefab_and_only_what_differs_as_overrides(tmp_path):
    c = folder_ctx(tmp_path, car_files())
    w = make_world()
    same = place(w, c, CAR, name="same")
    changed = place(w, c, CAR, overrides={"wheel/tyre": {"Tag": {"n": 40}}}, name="changed")
    rows = {r: name for r, name in w.names.items()}
    tyres = [r for r, name in rows.items() if name == "tyre"]
    w.col("Tag", "n")[tyres[1]] = 41  # a value set after it was made
    w.col("Tag", "v")[int(id_index(changed))] = [5, 6]
    w.add(changed, "Params", values=np.array([1, 0, 0, 0], np.float32))  # a type the prefab root does not have
    w.add(changed, "Temp", x=2.0)  # not persist: not written, not compared

    doc = scene.to_doc(w, c)
    assert doc["entities"] == [
        {"id": 1, "name": "same", "prefab": CAR, "components": {}},
        {"id": 2, "name": "changed", "prefab": CAR,
         "components": {"Tag": {"v": [5.0, 6.0]}, "Params": {"values": [1.0, 0.0, 0.0, 0.0]}},
         "overrides": {"wheel/tyre": {"Tag": {"n": 41}}}}]  # the entities under them are not written
    assert scene.to_doc(w, c, root=changed)["entities"] == [{**doc["entities"][1], "id": 1}]  # a tree: the same
    # the wheel (of "changed") is a prefab entity too: written alone, it is its own prefab with the tyre's difference
    wheel = w.ids(np.array([rows_by_name(w)["wheel"]]))[0]
    assert scene.to_doc(w, c, root=wheel)["entities"] == [
        {"id": 1, "name": "wheel", "prefab": WHEEL, "components": {"Tag": {"n": 2}}, "overrides": {"tyre": {"Tag": {"n": 41}}}}]
    assert scene.to_doc(w, c, root=same)["entities"] == [{"id": 1, "name": "same", "prefab": CAR, "components": {}}]


def test_a_difference_no_path_can_name_writes_that_prefab_entity_spread_out(tmp_path):
    """a difference at an entity no path leads to (a name two siblings have, no name), a child more,
    less or named otherwise, or a persist type taken off: that entity is written spread out as any other (its values
    are kept, the link is dropped; save is not refused). A prefab entity under it is still written as its prefab."""
    twins = {"format": 1, "entities": [{"id": 1, "name": "t", "components": {}},
                                       named("arm", {"Tag": {"n": 1}}, i=2), named("arm", {"Tag": {"n": 2}}, i=3),
                                       {"id": 4, "parent": 1, "components": {"Tag": {"n": 5}}}]}
    c = folder_ctx(tmp_path, car_files(**{"prefabs/twins.prefab.json": twins}))

    def doc_after(path, change):
        w = make_world()
        top = place(w, c, path)
        change(w, top)
        return scene.to_doc(w, c), w

    def arm(w, k):
        return sorted(r for r, name in w.names.items() if name == "arm")[k]

    doc, _ = doc_after("prefabs/twins.prefab.json", lambda w, top: None)
    assert [e.get("prefab") for e in doc["entities"]] == ["prefabs/twins.prefab.json"]  # nothing differs: linked
    for change in (lambda w, top: w.col("Tag", "n").__setitem__(arm(w, 1), 9),  # one of two siblings named arm
                   lambda w, top: w.col("Tag", "n").__setitem__(  # the child with no name
                       next(r for r in w.view("Tag") if int(w.col("Tag", "n")[r]) == 5), 9),
                   lambda w, top: w.destroy(w.ids(np.array([arm(w, 0)]))),  # a child less
                   lambda w, top: w.set_name(w.ids(np.array([arm(w, 0)])), "leg"),  # named otherwise
                   lambda w, top: w.remove(w.ids(np.array([arm(w, 0)])), "Tag")):  # a persist type taken off
        doc, w = doc_after("prefabs/twins.prefab.json", change)
        assert all("prefab" not in e for e in doc["entities"]), doc
        w2 = make_world()
        scene.instantiate(w2, c, doc)  # read back: the values are the same
        assert scene.to_doc(w2, c) == doc

    def more(w, top):  # a child more under the car, and the tyre changed: the car spread out, the wheel linked
        w.add(w.create(), "Parent", parent=top)
        w.col("Tag", "n")[rows_by_name(w)["tyre"]] = 44
    doc, _ = doc_after(CAR, more)
    assert [(e.get("name"), e.get("prefab"), e.get("overrides")) for e in doc["entities"]] == [
        ("car", None, None), ("wheel", WHEEL, {"tyre": {"Tag": {"n": 44}}}), (None, None, None)]


def test_a_tree_with_an_entity_that_holds_only_its_parent_is_written_with_one_root():
    """would an entity with nothing to write between the root and its children make two roots? No:
    ``Parent`` is persist, so a child is always written (``{}`` components); the tree's doc has one root."""
    w = make_world()
    a, b, k = w.create_many(3)
    w.add(a, "Tag")
    w.add(b, "Parent", parent=a)
    w.add(k, "Tag", n=5)
    w.add(k, "Parent", parent=b)
    doc = scene.to_doc(w, ctx(), root=a)
    assert [(e["id"], e.get("parent"), e["components"]) for e in doc["entities"]] == [
        (1, None, {"Tag": {"v": [0.0, 0.0], "n": 3}}), (2, 1, {}), (3, 2, {"Tag": {"v": [0.0, 0.0], "n": 5}})]
    scene.root_value(doc, "Tag", "n")  # one root (two would be a SceneError)
