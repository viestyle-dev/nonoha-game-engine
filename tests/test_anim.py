"""Animation clips (anim.py, format 1) and the clip table ``ctx.anims`` (requests.NamedFiles, the prefabs' table too):
a clip is read from ``anims/<name>.anim.json`` of the data folder, checked against the world, and its values taken
with ``linear``, ``step`` and ``nlerp``."""

import numpy as np
import pytest

from chain import Folder, edit, make_chain
from nonoha_game_engine import anim, datafiles

TICK = [np.array([True])]
WAVE = {"format": 1, "duration": 2.0, "tracks": [
    {"path": "", "type": "LocalTransform", "field": "pos", "interp": "linear",
     "times": [0, 1, 2], "values": [[0, 0, 0], [2, 4, 0], [0, 0, 0]]},
    {"path": "arm/hand", "type": "LocalTransform", "field": "rot", "interp": "nlerp",
     "times": [0, 2], "values": [[0, 0, 0, 1], [0, 1, 0, 0]]},
    {"path": "arm", "type": "Renderable", "field": "kind", "interp": "step",
     "times": [0, 0.5, 1.5], "values": [[1], [2], [3]]}]}


@pytest.fixture
def run(tmp_path, request):
    """A chain whose World has the data folder ``tmp_path``, with the clip files ``docs`` written first."""
    def make(docs):
        for path, doc in docs.items():
            datafiles.write_json(tmp_path / path, doc)
        chain = make_chain()
        request.addfinalizer(chain.close)
        chain.graph.set_persist(Folder(tmp_path))
        chain.world.activate()  # the World reads the data folder again
        return chain.world
    return make


def test_a_clip_is_read_from_its_file_by_name(run, tmp_path):
    (tmp_path / "anims/dir.anim.json").mkdir(parents=True)  # a folder where a file is read: an OSError naming the machine's path
    node = run({"anims/wave.anim.json": WAVE})
    clip = node.ctx.anims.get("wave")
    assert isinstance(clip, anim.Clip) and clip.duration == 2.0
    assert [(t.path, t.type, t.field, t.interp) for t in clip.tracks] == [
        ("", "LocalTransform", "pos", "linear"), ("arm/hand", "LocalTransform", "rot", "nlerp"),
        ("arm", "Renderable", "kind", "step")]
    assert clip.tracks[0].values.shape == (3, 3)
    anim.fit(clip, node.world)  # every track fits the world's fields
    assert node.ctx.anims.names == ["wave"] and node.ctx.anims.get("wave") is clip  # read once
    assert node.ctx.anims.get("nope") is None
    assert node.ctx.anims.problem("nope") == "anim: no file 'anims/nope.anim.json'"
    assert node.ctx.anims.get("dir") is None  # the texts of a file not read name the data folder's path only
    assert node.ctx.anims.problem("dir").startswith("anim: cannot read 'anims/dir.anim.json': ")
    assert str(tmp_path) not in node.ctx.anims.problem("dir")


def test_another_format_or_a_wrong_form_is_refused(run):
    node = run({"anims/two.anim.json": dict(WAVE, format=2)})
    with pytest.raises(anim.ClipError, match="format 1, got 2"):
        anim.read_clip(dict(WAVE, format=2))
    assert node.ctx.anims.get("two") is None
    assert node.ctx.anims.problem("two") == "anim: 'anims/two.anim.json': a clip is format 1, got 2"
    track = WAVE["tracks"][0]
    for bad, text in [(dict(track, times=[0, 2, 1]), "rise"), (dict(track, interp="cubic"), "'interp'"),
                      (dict(track, values=[[0, 0, 0], [1, 1]] + [[0, 0, 0]]), "as long as"),
                      (dict(track, values=[[0, 0, 0]]), "a row for each time"),
                      (dict(WAVE["tracks"][1], values=[[0, 0, 1], [0, 1, 0]]), "rows of 4")]:
        with pytest.raises(anim.ClipError, match=text):
            anim.read_clip(dict(WAVE, tracks=[bad]))
    with pytest.raises(anim.ClipError, match="'duration'"):
        anim.read_clip(dict(WAVE, duration=0))


def test_each_interpolation_gives_its_values():
    pos, rot, kind = anim.read_clip(WAVE).tracks
    t = np.array([-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    np.testing.assert_allclose(anim.sample(pos, t)[:, :2],
                               [[0, 0], [0, 0], [1, 2], [2, 4], [1, 2], [0, 0], [0, 0]], atol=1e-6)
    assert anim.sample(kind, t)[:, 0].tolist() == [1, 1, 2, 2, 3, 3, 3]  # the key at or before t; held at the ends
    q = anim.sample(rot, np.array([0.0, 1.0, 2.0]))
    h = np.sqrt(0.5)
    np.testing.assert_allclose(q, [[0, 0, 0, 1], [0, h, 0, h], [0, 1, 0, 0]], atol=1e-6)  # normalized halfway
    short = anim.read_clip({"format": 1, "duration": 1, "tracks": [
        {"path": "", "type": "LocalTransform", "field": "rot", "interp": "nlerp",
         "times": [0, 1], "values": [[0, 0, 0, 1], [0, 0, 0, -1]]}]}).tracks[0]
    np.testing.assert_allclose(anim.sample(short, 0.5), [[0, 0, 0, 1]], atol=1e-6)  # q and -q: the short way
    assert anim.sample(pos, 0.5).dtype == np.float32


def test_a_stack_of_tracks_gives_what_sample_gives_each_to_the_bit():
    rng = np.random.default_rng(7)

    def rotations(n):
        q = rng.normal(size=(n, 4))
        return (q / np.linalg.norm(q, axis=1, keepdims=True)).tolist()

    shared = [0.0, 0.4, 0.9, 1.3, 2.0]
    docs = [{"joint": "a", "interp": "nlerp", "times": shared, "values": rotations(5)},
            {"joint": "b", "interp": "nlerp", "times": [0.0, 2.0], "values": [[0, 0, 0, 1], [0, 0, 0, -1]]},  # q, -q
            {"joint": "c", "interp": "nlerp", "times": shared, "values": rotations(5)},  # the times of "a"
            {"joint": "d", "interp": "nlerp", "times": [0.0], "values": rotations(1)},  # one key
            {"joint": "e", "interp": "nlerp", "times": sorted(rng.uniform(0, 2, 9).tolist()), "values": rotations(9)},
            {"path": "", "type": "LocalTransform", "field": "rot", "interp": "linear", "times": [0.0, 0.5, 2.0],
             "values": rng.normal(size=(3, 4)).tolist()},
            {"path": "", "type": "LocalTransform", "field": "rot", "interp": "step", "times": shared,
             "values": rng.normal(size=(5, 4)).tolist()}]
    tracks = anim.read_tracks(docs, 2.0)
    stack = anim.TrackStack(tracks)
    # before the first key, on keys, between them, after the last, and the times of a world's ticks
    for t in [-0.5, 0.0, 0.4, 0.41, 1.3, 1.999, 2.0, 2.5, *np.arange(0.0, 2.0, 1 / 60).tolist()]:
        got = stack.at(t)
        assert got.dtype == np.float32 and got.shape == (len(tracks), 4)
        for row, track in zip(got, tracks):
            assert row.tobytes() == anim.sample(track, t)[0].tobytes()
    assert anim.TrackStack([]).at(0.3).shape == (0, 0)
    with pytest.raises(ValueError, match="as many numbers"):
        anim.TrackStack(anim.read_tracks([docs[0], dict(docs[5], values=[[0, 0, 0]] * 3)], 2.0))


def test_a_track_that_does_not_fit_the_world_is_refused(run):
    node = run({})
    track = WAVE["tracks"][0]
    for bad, text in [(dict(track, type="Nope"), "no type 'Nope'"), (dict(track, field="nope"), "no field 'nope'"),
                      (dict(track, values=[[0, 0], [1, 1], [0, 0]]), "holds 3 numbers, a row has 2"),
                      (dict(WAVE["tracks"][2], interp="linear"), "takes a float field")]:
        with pytest.raises(anim.ClipError, match=text):
            anim.fit(anim.read_clip(dict(WAVE, tracks=[bad])), node.world)


def test_reload_reads_a_clip_again(run, tmp_path):
    node = run({"anims/wave.anim.json": WAVE})
    assert node.ctx.anims.get("wave").duration == 2.0
    datafiles.write_json(tmp_path / "anims/wave.anim.json", dict(WAVE, duration=4.0))
    assert node.ctx.anims.get("wave").duration == 2.0  # kept until reload
    edit(node, {"op": "reload"})
    node.inputs["tick"].dispatch(TICK)
    assert node.ctx.anims.get("wave").duration == 4.0
    assert node.ctx.anims.names == ["wave"]


# -- AnimationSystem and Animator: not in the world template; each test chains it after LifetimeSystem --

class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


SLIDE = {"format": 1, "duration": 2.0, "tracks": [
    {"path": "", "type": "LocalTransform", "field": "pos", "interp": "linear",
     "times": [0, 2], "values": [[0, 0, 0], [2, 0, 0]]}]}
POSE = {"format": 1, "duration": 1.0, "tracks": [
    {"path": "arm/hand", "type": "LocalTransform", "field": "rot", "interp": "nlerp",
     "times": [0, 1], "values": [[0, 0, 0, 1], [0, 1, 0, 0]]},
    {"path": "leg", "type": "LocalTransform", "field": "pos", "interp": "linear",
     "times": [0, 1], "values": [[0, 0, 0], [1, 1, 1]]}]}


@pytest.fixture
def animated(tmp_path, request):
    """``(chain, system)``: ``AnimationSystem`` after ``LifetimeSystem``, the clips ``slide`` and ``pose`` in the data
    folder and the list ``anims`` of resources.json; the clock fixed (``now`` is known). The first tick has gone
    (the system has registered ``Animator``)."""
    from chain import put_resources
    from nonoha_game_engine.anim import AnimationSystem
    datafiles.write_json(tmp_path / "anims/slide.anim.json", SLIDE)
    datafiles.write_json(tmp_path / "anims/pose.anim.json", POSE)
    put_resources(tmp_path, {"format": 1, "kinds": ["none"], "anims": ["slide", "pose"]})
    chain = make_chain()
    request.addfinalizer(chain.close)
    system = AnimationSystem("anim")
    chain.graph.add_node(system)
    chain.graph.connect_nodes("LifetimeSystem", "step", "anim", "step")
    chain.graph.set_persist(Folder(tmp_path))
    chain.world.activate()
    chain.world._clock = Clock()
    _tick(chain)
    assert "Animator" in chain.world.world.types
    return chain, system


def _tick(chain, dt=0.0):
    chain.world._clock.t += dt
    chain.world.inputs["tick"].dispatch(TICK)


def _animated(ref, clip, t0=0.0, flags=0, parent=None, name=None, **more):
    ops = [{"op": "create", "ref": ref, "parent": parent,
            "components": {"LocalTransform": {"pos": [5, 5, 5]}, "Animator": {"clip": clip, "t0": t0, "flags": flags, **more}}}]
    return ops + ([{"op": "name", "ids": [ref], "name": name}] if name else [])


def _ids(chain):
    """The IDs of the world's entities by name."""
    w = chain.world.world
    return {n: int(w.ids([r])[0]) for r, n in w.names.items()}


def _col(chain, eid, type_name, field):
    w = chain.world.world
    return w.col(type_name, field)[w.indices([eid])[0]].tolist()


def test_the_clip_is_written_at_the_step_and_late_shows_it(animated):
    chain, system = animated
    now = chain.world.ctx.now
    edit(chain.world, *_animated("a", "slide", t0=now, name="a"))
    _tick(chain, 0.5)  # applied at the head of this tick; update writes u = 0.5 (and late the same tick)
    assert chain.world.ctx.rejected_edits == 0 and system.errors == 0
    eid = _ids(chain)["a"]
    assert _col(chain, eid, "LocalTransform", "pos") == pytest.approx([0.5, 0, 0])
    assert _col(chain, eid, "LocalToWorld", "pos") == pytest.approx([0.5, 0, 0])  # HierarchySystem (late) saw it
    _tick(chain, 0.5)
    assert _col(chain, eid, "LocalToWorld", "pos") == pytest.approx([1.0, 0, 0])


def test_nothing_is_written_in_edit(animated):
    chain, system = animated
    edit(chain.world, {"op": "mode", "mode": "edit"}, *_animated("a", "slide", t0=0.0, name="a"))
    _tick(chain, 0.5)
    _tick(chain, 0.5)
    assert chain.world.ctx.running is False and chain.world.ctx.rejected_edits == 0
    assert _col(chain, _ids(chain)["a"], "LocalTransform", "pos") == [5, 5, 5]


def test_a_loop_starts_again_and_without_it_the_clip_stops_at_the_end(animated):
    from nonoha_game_engine.anim import FLAG_LOOP
    chain, system = animated
    now = chain.world.ctx.now
    edit(chain.world, *_animated("a", "slide", t0=now, flags=FLAG_LOOP, name="loop"),
         *_animated("b", "slide", t0=now, name="once"), *_animated("c", "slide", t0=now + 10, name="later"))
    _tick(chain, 2.5)  # u = 2.5: the loop at 0.5, the other held at the end (the step before was before it)
    ids = _ids(chain)
    assert _col(chain, ids["loop"], "LocalTransform", "pos") == pytest.approx([0.5, 0, 0])
    assert _col(chain, ids["once"], "LocalTransform", "pos") == pytest.approx([2.0, 0, 0])
    assert _col(chain, ids["later"], "LocalTransform", "pos") == [5, 5, 5]  # t0 has not come
    edit(chain.world, {"op": "set", "ids": [ids["once"], ids["loop"]], "type": "LocalTransform",
                       "values": {"pos": [9, 9, 9]}})
    _tick(chain, 0.5)  # past the end: the field is the edits' again; the loop goes on (u = 3.0 -> 1.0)
    assert _col(chain, ids["once"], "LocalTransform", "pos") == [9, 9, 9]
    assert _col(chain, ids["loop"], "LocalTransform", "pos") == pytest.approx([1.0, 0, 0])
    edit(chain.world, {"op": "set", "ids": [ids["once"]], "type": "Animator",
                       "values": {"t0": chain.world.ctx.now + 0.5}})
    _tick(chain, 1.0)  # a new t0 plays it again: u = 0.5
    assert _col(chain, ids["once"], "LocalTransform", "pos") == pytest.approx([0.5, 0, 0])


def test_a_track_writes_the_child_its_path_leads_to_and_a_path_to_none_warns_once(animated, caplog):
    from nonoha_game_engine.anim import FLAG_LOOP
    chain, system = animated
    now = chain.world.ctx.now
    edit(chain.world, *_animated("body", "pose", t0=now, flags=FLAG_LOOP, name="body"),
         {"op": "create", "ref": "arm", "parent": "body", "components": {"LocalTransform": {}}},
         {"op": "name", "ids": ["arm"], "name": "arm"},
         {"op": "create", "ref": "hand", "parent": "arm", "components": {"LocalTransform": {}}},
         {"op": "name", "ids": ["hand"], "name": "hand"})
    with caplog.at_level("WARNING"):
        for dt in (0.5, 1.0, 1.0):  # a loop: written at each of the three steps, u = 0.5 each time
            _tick(chain, dt)
    assert chain.world.ctx.rejected_edits == 0 and system.errors == 0
    ids = _ids(chain)
    half = 0.5 ** 0.5
    assert _col(chain, ids["hand"], "LocalTransform", "rot") == pytest.approx([0, half, 0, half], abs=1e-6)
    assert _col(chain, ids["arm"], "LocalTransform", "rot") == [0, 0, 0, 1]
    assert _col(chain, ids["body"], "LocalTransform", "pos") == [5, 5, 5]  # the track 'leg' led to none
    warned = [r.getMessage() for r in caplog.records if "'leg'" in r.getMessage()]
    assert warned == ["anim: the clip 'pose', track 1: 'leg' leads to no entity ('leg'); the track is passed over there"]


def test_the_clip_plays_again_in_the_second_run_after_edit(animated):
    """run -> edit builds the world again from the copy (``scene.to_doc``): ``Animator`` is in it (persist)."""
    chain, system = animated
    edit(chain.world, {"op": "mode", "mode": "edit"}, *_animated("a", "slide", t0=0.0, flags=1, name="a"))
    for mode in ("run", "edit", "run"):
        edit(chain.world, {"op": "mode", "mode": mode})
        _tick(chain, 0.5)
    assert chain.world.ctx.running is True and chain.world.ctx.rejected_edits == 0
    eid = _ids(chain)["a"]
    w = chain.world.world
    assert w.has("Animator")[w.indices([eid])[0]]
    first = _col(chain, eid, "LocalTransform", "pos")
    _tick(chain, 0.5)
    assert _col(chain, eid, "LocalTransform", "pos") != first  # the clip moves it in the second run


def test_a_joint_track_names_a_joint_and_is_passed_over_by_the_fields():
    doc = {"format": 1, "duration": 1.0, "tracks": [
        {"joint": "leftUpperArm", "interp": "nlerp", "times": [0, 1], "values": [[0, 0, 0, 1], [0, 0, 0.7071, 0.7071]]}]}
    clip = anim.read_clip(doc)
    assert clip.tracks[0].joint == "leftUpperArm"
    assert (clip.tracks[0].path, clip.tracks[0].type, clip.tracks[0].field) == ("", "", "")
    anim.fit(clip, None)  # a joint track is not a field of the world: nothing to look up
    for track, message in [
        ({"joint": "", "interp": "nlerp"}, "'joint' is a joint's name"),
        ({"joint": "head", "interp": "linear"}, "a joint track is 'nlerp'"),
        ({"joint": "head", "path": "", "interp": "nlerp"}, "no 'path', 'type' or 'field'"),
        ({"joint": "head", "interp": "nlerp", "times": [0], "values": [[0, 0, 1]]}, "rows of 4"),
    ]:
        with pytest.raises(anim.ClipError, match=message):
            anim.read_clip({"format": 1, "duration": 1.0,
                            "tracks": [{"times": [0], "values": [[0, 0, 0, 1]], **track}]})
