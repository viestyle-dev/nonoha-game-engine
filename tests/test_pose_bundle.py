"""PoseBundle: the poses of the Articulated entities as one bundle for the pages (pose_bundle.py).

The page side (static/nge-pose.js) reads the same files in tests/js/fixtures/pose/: the bundle made here, and the
joint order of the joint table. These tests keep those files equal to what the Python side makes now.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from test_articulation import model_doc

from nonoha_game_engine import worlds
from nonoha_game_engine.articulation import (
    ARTICULATED,
    DENTS,
    JOINT_POSE,
    JOINT_TARGETS,
    MAX_DENTS,
    MAX_FORCES,
    MAX_JOINTS,
)
from nonoha_game_engine.drops import FALLING, MAX_DROPS, NO_DROP, WATER_DROPS
from nonoha_game_engine.ecs import World
from nonoha_game_engine.pose_bundle import (
    DENT_ROW,
    DROP_ROW,
    EXPRESSIONS,
    FORMAT,
    HEAD,
    JIGGLE_DTYPE,
    JIGGLE_ROW,
    JIGGLE_STEP,
    MAX_EXPRESSIONS,
    PALE_ROW,
    ROOT,
    ROW,
    SURFACE,
    Dent,
    Drop,
    Jiggle,
    Pale,
    PoseBundleNode,
    Surface,
    pose_bundle,
    quantize,
    surface_bytes,
)
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.skeleton import joint_table
from nonoha_game_engine.step import PHASE_PUBLISH, PHASE_UPDATE, make_step
from nonoha_game_engine.systems import Context
from nonoha_game_engine.water import JOINT_WATER

FIXTURES = Path(__file__).parent / "js" / "fixtures" / "pose"
HALF = math.sqrt(0.5)


def fixture_bundle() -> bytes:
    """Two rows: a turn of 90° about z beside the identity, its root 12, -34 and 5.6 mm off its rest place, with two
    expressions, water on its joints (film 0.5 and 1, soak 0 and 0.25), a dent (one that bulges and comes back, one that sinks while pressed),
    two drops (one sliding on joint 1, one falling), two pale spots (one drained, one redder than at rest) and a flush
    on joint 0; then a -q and a row of zeros (both read as w >= 0), its root in
    place, with no surface (dry)."""
    return pose_bundle(7, 1.25, [3, (1 << 20) | 5], [0, 1],
                       [np.array([[0, 0, HALF, HALF], [0, 0, 0, 1]]),
                        np.array([[0, -HALF, 0, -HALF], [0, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]])],
                       [Surface([1.0, 0.5], [0.5, 1.0], [0.0, 0.25],
                                [Dent(1, [0.01, -0.02, 0.003], 0.04, 0.0015, True, 0), Dent(0, [0, 0, 0], 0.03, -0.0002, False, 3)],
                                [Drop(9, False, 1, [0.0123, -0.05, 0.0], 0.0021, [0.0, -0.04, 0.001]),
                                 Drop(200, True, 0, [0.1, 0.8, -0.02], 0.0026, [0.0, -1.5, 0.0])],
                                [Pale(0, 0.75, 1, [0.01, -0.02, 0.003], 0.017), Pale(9, -0.2, 0, [0.0, 0.004, 0.0], 0.009)],
                                [0.4, 0.0], [0.0, 0.0124], Jiggle([1], [[0.002, -0.0034, 0.0254]])),
                        Surface()],
                       [[0.012, -0.034, 0.0056], [0.0, 0.0, 0.0]])


def test_the_bundle_is_the_file_the_page_reads():
    assert (FIXTURES / "bundle.bin").read_bytes() == fixture_bundle()


def test_the_joint_order_is_the_one_the_page_takes():
    doc = model_doc()
    written = json.loads((FIXTURES / "joints.json").read_text())
    assert written["gltf"] == doc
    assert [doc["nodes"][n]["name"] for n in written["order"]] == list(joint_table(doc).names)


def test_the_bundle_has_a_head_and_a_row_per_entity_with_its_surface():
    bundle = fixture_bundle()
    assert HEAD.unpack_from(bundle) == (7, FORMAT, 2, 1.25)
    assert ROW.unpack_from(bundle, HEAD.size) == (3, 0, 2)
    assert ROOT.unpack_from(bundle, HEAD.size + ROW.size) == pytest.approx((0.012, -0.034, 0.0056, 0), abs=1e-7)  # less than a mm is kept
    surface = HEAD.size + ROW.size + ROOT.size + 2 * 8
    # 2 expressions, 2 dents, water on 2 joints, 2 drops, 2 pale spots, a flush and a fold on 2 joints, a joint sways
    assert SURFACE.unpack_from(bundle, surface) == (2, 2, 2, 2, 2, 2, 2, 1)
    assert bundle[surface + SURFACE.size:surface + SURFACE.size + 2] == bytes([255, 128])
    water = surface + SURFACE.size + 2
    assert bundle[water:water + 4] == bytes([128, 255, 0, 64])  # each joint's film, then each joint's soak
    assert bundle[water + 4:water + 6] == bytes([102, 0])  # each joint's flush
    assert bundle[water + 6:water + 8] == bytes([0, 62])  # each joint's fold, in steps of 0.2 mm
    dents = water + 8
    assert DENT_ROW.unpack_from(bundle, dents) == (1, 10, -20, 3, 40, 15, 1, 0)  # pressed, in slot 0
    assert DENT_ROW.unpack_from(bundle, dents + DENT_ROW.size) == (0, 0, 0, 0, 30, -2, 0, 3)  # coming back, slot 3
    drops = dents + 2 * DENT_ROW.size
    assert DROP_ROW.unpack_from(bundle, drops) == (9, 0, 1, 123, -500, 0, 210, 0, -40, 1)  # 0.1 mm, 0.01 mm, mm/s
    assert DROP_ROW.unpack_from(bundle, drops + DROP_ROW.size) == (200, 1, 0, 1000, 8000, -200, 260, 0, -1500, 0)
    pale = drops + 2 * DROP_ROW.size
    assert PALE_ROW.unpack_from(bundle, pale) == (0, 95, 1, 10, -20, 3, 17)  # drained in 1/127, mm
    assert PALE_ROW.unpack_from(bundle, pale + PALE_ROW.size) == (9, -25, 0, 0, 4, 0, 9)  # below 0: redder than at rest
    assert JIGGLE_ROW.unpack_from(bundle, pale + 2 * PALE_ROW.size) == (1, 10, -17, 127)  # steps of 0.2 mm
    second = surface + 120  # 12 + 2 + 4 + 2 + 2 + 2 × 14 + 2 × 18 + 2 × 12 + 5 = 115, to a multiple of 8

    assert ROW.unpack_from(bundle, second) == ((1 << 20) | 5, 1, 3)
    assert ROOT.unpack_from(bundle, second + ROW.size) == (0, 0, 0, 0)
    assert SURFACE.unpack_from(bundle, second + ROW.size + ROOT.size + 3 * 8) == (0, 0, 0, 0, 0, 0, 0, 0)
    assert len(bundle) == second + ROW.size + ROOT.size + 3 * 8 + 16
    assert second % 8 == 0 and len(bundle) % 8 == 0


def test_a_swaying_joint_is_sent_as_its_row_packs_it():
    """The swaying joints go out as numpy records: each the bytes JIGGLE_ROW packs of it, with its steps rounded as
    _steps rounds them (half to even, past the end to the end)."""
    shifts = np.array([[0.0001, -0.0001, 0.0003], [0.03, -0.03, 0.00005], [-0.0254, 0.0254, 0.0]])
    sent = surface_bytes(Surface(jiggle=Jiggle([2, 300, 65535], shifts)))
    rows = sent[SURFACE.size:SURFACE.size + 3 * JIGGLE_ROW.size]
    packed = b"".join(JIGGLE_ROW.pack(j, *(int(min(max(round(v / JIGGLE_STEP), -127), 127)) for v in shift))
                      for j, shift in zip([2, 300, 65535], shifts))
    assert rows == packed
    assert JIGGLE_ROW.unpack_from(rows, JIGGLE_ROW.size) == (300, 127, -127, 0)  # past 25.4 mm: at its end
    assert JIGGLE_DTYPE.itemsize == JIGGLE_ROW.size


def test_each_joints_value_is_sent_as_it_rounds_on_its_own():
    # every value a step and a half step apart, from under 0 to over 1, as f32 rows hold them and as a list
    values = np.arange(-6, 518, dtype=np.float32) / np.float32(510)
    one_by_one = bytes(int(min(max(round(float(v) * 255), 0), 255)) for v in values.tolist())
    surface = surface_bytes(Surface(film=values.tolist(), soak=values.tolist(), flush=values.tolist()))
    start = SURFACE.size
    assert surface[start:start + len(values)] == one_by_one  # film
    assert surface[start + len(values):start + 2 * len(values)] == one_by_one  # soak
    assert surface[start + 2 * len(values):start + 3 * len(values)] == one_by_one  # flush
    assert one_by_one[:7] == bytes(7) and one_by_one[-6:] == bytes([255] * 6)  # out of range: the nearer end


def test_quantize_keeps_w_not_below_zero_and_reads_zeros_as_the_identity():
    q = quantize(np.array([[0, 0, 0, -1], [0, 0, 0, 0], [0, 0, 2, 2], [1, 0, 0, 0]]))
    assert q.dtype == np.dtype("<i2")
    assert q.tolist() == [[0, 0, 0, 32767], [0, 0, 0, 32767], [0, 0, 23170, 23170], [32767, 0, 0, 0]]


@pytest.fixture
def world_entry():
    """A world (4 rows) with the types of Articulation, taken out of the table at the end."""
    world = World(4, SCHEMA)
    for name, spec in (("JointTargets", JOINT_TARGETS), ("JointPose", JOINT_POSE), ("Articulated", ARTICULATED)):
        world.register(name, spec)
    entry = worlds.WorldEntry(world, Context(), 3)
    world_id = worlds.put(entry)
    entry.ctx.world_id = world_id
    yield world_id, entry
    worlds.drop(world_id, entry)


def publish(node: PoseBundleNode, world_id: int, entry, tick: int, now: float) -> list[tuple[str, list]]:
    sent: list[tuple[str, list]] = []
    for name in ("bundle", "step"):
        node.outputs[name].subscribe(id(sent), lambda values, name=name: sent.append((name, values)))
    node.inputs["step"].dispatch(make_step(world_id, entry.epoch, tick, PHASE_PUBLISH, now, 0.0))
    for name in ("bundle", "step"):
        node.outputs[name].unsubscribe(id(sent))
    return sent


def test_node_sends_the_poses_then_the_step(world_entry):
    world_id, entry = world_entry
    world = entry.world
    a, b = world.create(), world.create()
    world.add(a, "Articulated", model=1)
    world.add(b, "Articulated", model=0)
    rows = world.indices(a)
    world.col("JointPose", "rot")[rows, :2] = [[0, 0, HALF, HALF], [0, 0, 0, 1]]
    world.col("JointPose", "count")[rows] = 2
    world.col("JointPose", "root")[rows] = [0.25, -0.0104, 0.0]
    node = PoseBundleNode("pose")
    assert list(node.outputs) == ["bundle", "step"]
    sent = publish(node, world_id, entry, 12, 0.5)
    assert [name for name, _ in sent] == ["bundle", "step"]
    bundle = np.asarray(sent[0][1][0]).tobytes()
    assert HEAD.unpack_from(bundle) == (12, FORMAT, 2, 0.5)
    by_id = {}
    at = HEAD.size
    for _ in range(2):
        entity, model, count = ROW.unpack_from(bundle, at)
        root = ROOT.unpack_from(bundle, at + ROW.size)
        at += ROW.size + ROOT.size
        by_id[entity] = (model, root, np.frombuffer(bundle, "<i2", count * 4, at).reshape(count, 4).tolist())
        at += count * 8
        assert SURFACE.unpack_from(bundle, at) == (0, 0, 0, 0, 0, 0, 0, 0)  # the world has none of the surface's types
        at += 16  # the empty surface, 12 bytes, padded to 16
    assert at == len(bundle)
    model, root, rot = by_id[int(a)]
    assert (model, rot) == (1, [[0, 0, 23170, 23170], [0, 0, 0, 32767]])
    assert root == pytest.approx((0.25, -0.0104, 0.0, 0), abs=1e-7)  # less than a millimetre is kept
    assert by_id[int(b)] == (0, (0, 0, 0, 0), [])  # no pose yet: no joints, the root in place
    assert world.col("JointPose", "rot").shape[1] == MAX_JOINTS
    assert node.errors == 0


def test_node_sends_nothing_without_articulated_entities_and_warns_once_in_another_phase(world_entry, caplog):
    world_id, entry = world_entry
    node = PoseBundleNode("pose")
    assert [name for name, _ in publish(node, world_id, entry, 1, 0.0)] == ["step"]
    for _ in range(2):
        node.inputs["step"].dispatch(make_step(world_id, entry.epoch, 2, PHASE_UPDATE, 0.0, 0.0))
    assert sum("runs in" in r.getMessage() for r in caplog.records) == 1


def test_node_does_not_run_on_a_world_without_the_types():
    world = World(4, SCHEMA)
    entry = worlds.WorldEntry(world, Context(), 1)
    world_id = worlds.put(entry)
    entry.ctx.world_id = world_id
    try:
        node = PoseBundleNode("pose")
        assert [name for name, _ in publish(node, world_id, entry, 1, 0.0)] == ["step"]
        assert "Articulated" not in world.types  # a node of publish only does not register
    finally:
        worlds.drop(world_id, entry)


def test_node_sends_the_expressions_water_and_dents_the_world_has(world_entry, caplog):
    world_id, entry = world_entry
    world = entry.world
    world.register("Expressions", EXPRESSIONS)
    world.register("JointWater", JOINT_WATER)
    world.register("Dents", DENTS)
    a = world.create()
    world.add(a, "Articulated", model=0)
    world.add(a, "Expressions", weight=[0.0, 1.0] + [0.0] * (MAX_EXPRESSIONS - 2))
    world.col("JointPose", "count")[world.indices(a)] = 2
    film, soak = [0.0] * MAX_JOINTS, [0.0] * MAX_JOINTS
    film[0], film[1], soak[1], film[2] = 0.5, 1.0, 0.25, 1.0  # the third joint is not the row's: not sent
    world.add(a, "JointWater", film=film, soak=soak)
    joint: list[int] = [-1] * MAX_DENTS
    point: list[list[float]] = [[0.0, 0.0, 0.0]] * MAX_DENTS
    radius: list[float] = [0.0] * MAX_DENTS
    depth: list[float] = [0.0] * MAX_DENTS
    joint[1], point[1], radius[1], depth[1] = 2, [0.001, 0.002, 0.003], 0.04, 0.005  # a force's
    joint[MAX_FORCES], point[MAX_FORCES], radius[MAX_FORCES], depth[MAX_FORCES] = 5, [0.0, 0.01, 0.0], 0.04, 0.007  # a grab's
    pressed = [0] * MAX_DENTS
    pressed[MAX_FORCES] = 1  # the grab holds; the force's dent comes back
    world.add(a, "Dents", joint=joint, point=point, radius=radius, depth=depth, pressed=pressed)
    bundle = np.asarray(publish(PoseBundleNode("pose"), world_id, entry, 1, 0.0)[0][1][0]).tobytes()
    at = HEAD.size + ROW.size + ROOT.size + 2 * 8  # two joints
    assert SURFACE.unpack_from(bundle, at) == (MAX_EXPRESSIONS, 2, 2, 0, 0, 0, 0, 0)
    assert bundle[at + SURFACE.size:at + SURFACE.size + 2] == bytes([0, 255])
    water = at + SURFACE.size + MAX_EXPRESSIONS
    assert bundle[water:water + 4] == bytes([128, 255, 0, 64])  # film of each joint, then soak of each
    first = water + 4
    assert DENT_ROW.unpack_from(bundle, first) == (2, 1, 2, 3, 40, 50, 0, 1)  # its slot of Dents
    assert DENT_ROW.unpack_from(bundle, first + DENT_ROW.size) == (5, 0, 10, 0, 40, 70, 1, MAX_FORCES)


def test_node_sends_the_drops_the_world_has_and_none_when_there_are_none(world_entry):
    world_id, entry = world_entry
    world = entry.world
    world.register("WaterDrops", WATER_DROPS)
    a = world.create()
    world.add(a, "Articulated", model=0)
    world.col("JointPose", "count")[world.indices(a)] = 2
    world.add(a, "WaterDrops")
    node = PoseBundleNode("pose")
    at = HEAD.size + ROW.size + ROOT.size + 2 * 8
    bundle = np.asarray(publish(node, world_id, entry, 1, 0.0)[0][1][0]).tobytes()
    assert SURFACE.unpack_from(bundle, at) == (0, 0, 0, 0, 0, 0, 0, 0)  # none on the body: none sent
    row = int(world.indices(a)[0])
    joint = world.col("WaterDrops", "joint")[row]
    joint[3], joint[7] = 1, FALLING
    world.col("WaterDrops", "at")[row, 3] = [0.01, -0.02, 0.0]
    world.col("WaterDrops", "at")[row, 7] = [0.0, 0.5, 0.0]
    world.col("WaterDrops", "vel")[row, 7] = [0.0, -2.0, 0.0]
    world.col("WaterDrops", "size")[row, [3, 7]] = [0.002, 0.003]
    world.col("WaterDrops", "id")[row, [3, 7]] = [4, 5]
    bundle = np.asarray(publish(node, world_id, entry, 2, 0.0)[0][1][0]).tobytes()
    assert SURFACE.unpack_from(bundle, at) == (0, 0, 0, 2, 0, 0, 0, 0)
    first = at + SURFACE.size
    assert DROP_ROW.unpack_from(bundle, first) == (4, 0, 1, 100, -200, 0, 200, 0, 0, 0)
    assert DROP_ROW.unpack_from(bundle, first + DROP_ROW.size) == (5, 1, 0, 0, 5000, 0, 300, 0, -2000, 0)
    assert len(joint) == MAX_DROPS and (joint == NO_DROP).sum() == MAX_DROPS - 2


def test_node_does_not_read_a_type_of_another_form_and_warns_once(world_entry, caplog):
    world_id, entry = world_entry
    world = entry.world
    world.register("JointWater", {"fields": {"film": {"dtype": "u8", "shape": [MAX_JOINTS]}}})
    a = world.create()
    world.add(a, "Articulated", model=0)
    world.add(a, "JointWater", film=[3] * MAX_JOINTS)
    node = PoseBundleNode("pose")
    for tick in (1, 2):
        bundle = np.asarray(publish(node, world_id, entry, tick, 0.0)[0][1][0]).tobytes()
        assert SURFACE.unpack_from(bundle, HEAD.size + ROW.size + ROOT.size) == (0, 0, 0, 0, 0, 0, 0, 0)
    assert sum("another form" in r.getMessage() for r in caplog.records) == 1
