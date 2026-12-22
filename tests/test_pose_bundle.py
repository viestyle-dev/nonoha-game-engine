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
    JOINT_POSE,
    JOINT_TARGETS,
    MAX_JOINTS,
)
from nonoha_game_engine.ecs import World
from nonoha_game_engine.pose_bundle import (
    FORMAT,
    HEAD,
    ROW,
    PoseBundleNode,
    pose_bundle,
    quantize,
)
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.skeleton import joint_table
from nonoha_game_engine.step import PHASE_PUBLISH, PHASE_UPDATE, make_step
from nonoha_game_engine.systems import Context

FIXTURES = Path(__file__).parent / "js" / "fixtures" / "pose"
HALF = math.sqrt(0.5)


def fixture_bundle() -> bytes:
    """Two rows: a turn of 90° about z beside the identity, then a -q and a row of zeros (both read as w >= 0)."""
    return pose_bundle(7, 1.25, [3, (1 << 20) | 5], [0, 1],
                       [np.array([[0, 0, HALF, HALF], [0, 0, 0, 1]]),
                        np.array([[0, -HALF, 0, -HALF], [0, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]])])


def test_the_bundle_is_the_file_the_page_reads():
    assert (FIXTURES / "bundle.bin").read_bytes() == fixture_bundle()


def test_the_joint_order_is_the_one_the_page_takes():
    doc = model_doc()
    written = json.loads((FIXTURES / "joints.json").read_text())
    assert written["gltf"] == doc
    assert [doc["nodes"][n]["name"] for n in written["order"]] == list(joint_table(doc).names)


def test_the_bundle_has_a_head_and_a_row_per_entity():
    bundle = fixture_bundle()
    assert HEAD.unpack_from(bundle) == (7, FORMAT, 2, 1.25)
    assert ROW.unpack_from(bundle, HEAD.size) == (3, 0, 2)
    second = HEAD.size + ROW.size + 2 * 8
    assert ROW.unpack_from(bundle, second) == ((1 << 20) | 5, 1, 3)
    assert len(bundle) == HEAD.size + 2 * ROW.size + 5 * 8
    assert second % 8 == 0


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
        at += ROW.size
        by_id[entity] = (model, np.frombuffer(bundle, "<i2", count * 4, at).reshape(count, 4).tolist())
        at += count * 8
    assert at == len(bundle)
    assert by_id[int(a)] == (1, [[0, 0, 23170, 23170], [0, 0, 0, 32767]])
    assert by_id[int(b)] == (0, [])  # no pose yet: no joints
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
