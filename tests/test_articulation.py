"""Articulation and the joint table: a small skinned model (a body, a head, hair and a ribbon) read from a glb, solved
by MuJoCo, and the node that solves the Articulated entities of a world.

What is checked is what the node is for: the joints hold their rest pose under gravity, follow their targets, and a
force on one body moves the others through the one solver (a push on the head swings the hair).
"""

import base64
import json
import logging
import math
import struct
import sys

import numpy as np
import pytest

from nonoha_game_engine import requests, systems, worlds
from nonoha_game_engine.anim import FLAG_LOOP, AnimationSystem
from nonoha_game_engine.articulation import (
    ARMATURE,
    AROUND_KEEP,
    CLEARANCE_BAND,
    CLEARANCE_RELAX,
    CLEARANCE_SPEED,
    CONTACT_CORE,
    DEFAULT_CLEARANCE,
    MAX_JOINTS,
    REACH,
    SKEW_PARTS,
    SKEW_SIGNS,
    THINNEST,
    ArticulationSystem,
    Body,
    BodyValues,
    Solver,
    blend_rotations,
    capsules_apart,
    clearance_push,
    fitted_section,
    fitted_touch_body,
    kept_while_round,
    model_to_rest,
    quat_mul,
    quat_rotate,
    rotation_of,
    section_round,
    turned_by,
    unit_rotations,
)
from nonoha_game_engine.ecs import World
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.skeleton import (
    joint_table,
    model_table,
    read_gltf,
    read_joint_table,
    skin_faces,
    skin_points,
)
from nonoha_game_engine.step import PHASE_UPDATE, make_step

HZ = 60.0
SPINE, HEAD, HAIR, RIBBON, TIP = 1, 2, 3, 4, 5  # joints of the table, in its order


def model_doc(vrm0: bool = False) -> dict:
    """A glTF of 8 nodes: Armature > Hips > Spine > Head > (Hair > HairTip, Extra > Ribbon); Armature and Extra are not
    joints. VRM 1.0 (or 0.x) names hips, spine and head, and the hair as its secondary motion."""
    nodes = [
        {"name": "Armature", "children": [1]},
        {"name": "Hips", "translation": [0, 1, 0], "children": [2]},
        {"name": "Spine", "translation": [0, 0.2, 0], "children": [3]},
        {"name": "Head", "translation": [0, 0.3, 0], "children": [4, 5]},
        {"name": "Hair", "translation": [0, 0.1, -0.05], "children": [6]},
        {"name": "Extra", "translation": [0, 0.05, 0], "children": [7]},
        {"name": "HairTip", "translation": [0, -0.1, 0]},
        {"name": "Ribbon", "translation": [0.02, 0, 0], "rotation": [0, 0, math.sin(0.25), math.cos(0.25)]},
    ]
    doc: dict = {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": [7, 6, 4, 3, 2, 1]}]}
    if vrm0:
        doc["extensions"] = {"VRM": {"humanoid": {"humanBones": [{"bone": "hips", "node": 1}, {"bone": "spine", "node": 2},
                                                                {"bone": "head", "node": 3}]},
                                     "secondaryAnimation": {"boneGroups": [{"bones": [4]}]}}}
    else:
        doc["extensions"] = {"VRMC_vrm": {"humanoid": {"humanBones": {"hips": {"node": 1}, "spine": {"node": 2},
                                                                      "head": {"node": 3}}}},
                             "VRMC_springBone": {"springs": [{"joints": [{"node": 4}, {"node": 6}]}]}}
    return doc


def glb(doc: dict, binary: bytes = b"") -> bytes:
    """``doc`` as a glb: the header, one JSON chunk (padded with spaces to 4 bytes) and the binary chunk if given."""
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    chunks = struct.pack("<II", len(body), 0x4E4F534A) + body
    if binary:
        binary += b"\0" * (-len(binary) % 4)
        chunks += struct.pack("<II", len(binary), 0x004E4942) + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def skinned(doc: dict, weighted: list[int]) -> tuple[dict, bytes]:
    """``doc`` with a mesh of one vertex per number of the skin's joints in ``weighted`` (weight 1), and its bytes."""
    joints = b"".join(struct.pack("<4B", j, 0, 0, 0) for j in weighted)
    weights = b"".join(struct.pack("<4f", 1.0, 0.0, 0.0, 0.0) for _ in weighted)
    accessors = [{"bufferView": 0, "componentType": 5121, "count": len(weighted), "type": "VEC4"},
                 {"bufferView": 1, "componentType": 5126, "count": len(weighted), "type": "VEC4"}]
    return {**doc, "nodes": [*doc["nodes"], {"name": "Body", "mesh": 0, "skin": 0}],
            "buffers": [{"byteLength": len(joints) + len(weights)}],
            "bufferViews": [{"buffer": 0, "byteLength": len(joints)},
                            {"buffer": 0, "byteOffset": len(joints), "byteLength": len(weights)}],
            "accessors": accessors,
            "meshes": [{"primitives": [{"attributes": {"JOINTS_0": 0, "WEIGHTS_0": 1}}]}]}, joints + weights


def angle(q: np.ndarray) -> float:
    """Degrees of the rotation ``q`` (x, y, z, w)."""
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(unit_rotations(q)[3])))))


def about_z(degrees: float) -> list[float]:
    half = math.radians(degrees) / 2
    return [0.0, 0.0, math.sin(half), math.cos(half)]


@pytest.fixture
def solver() -> Solver:
    return Solver(Body(joint_table(model_doc()), BodyValues.read({})), HZ)


def run(solver: Solver, seconds: float, targets=None, forces=None) -> list[np.ndarray]:
    """The poses of ``seconds`` of ticks of 1/60 s."""
    n = solver.body.size
    targets = np.zeros((n, 4)) if targets is None else targets
    forces = np.zeros((n, 3)) if forces is None else forces
    poses = []
    for _ in range(round(seconds * HZ)):
        solver.advance(1.0 / HZ, targets, forces, 4)
        poses.append(solver.pose())
    return poses


# -- rotations --

@pytest.mark.parametrize(("q_shape", "v_shape"), [((), ()), ((154,), (154,)), ((154,), ()), ((), (154,)),
                                                   ((2, 5), (2, 5))])
def test_quat_rotate_gives_the_bits_of_the_cross_products_for_every_broadcast(q_shape, v_shape):
    rng = np.random.default_rng(3)
    q = rng.normal(size=q_shape + (4,))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    v = rng.normal(size=v_shape + (3,))
    for dtype in (np.float64, np.float32):
        qd, vd = q.astype(dtype), v.astype(dtype)
        u, w = qd[..., :3], qd[..., 3:4]
        t = 2.0 * np.cross(u, vd)
        expected = vd + w * t + np.cross(u, t)
        out = quat_rotate(qd, vd)
        assert out.shape == expected.shape and out.dtype == expected.dtype
        assert np.array_equal(out, expected)



def test_quat_rotate_of_one_vector_in_floats_gives_the_bits_of_the_arrays():
    """One float64 vector by one rotation is turned in Python's floats: the bits of the same arithmetic on arrays (the
    rows of one call on many), for vectors near 0 and far, rotations near none and half round."""
    rng = np.random.default_rng(5)
    q = rng.normal(size=(2000, 4)) * np.array([1.0, 1.0, 1.0, 1.0])
    q[:500, :3] *= 1e-6  # near no turn
    q[500:1000, 3] *= 1e-6  # near half round
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    v = rng.normal(size=(2000, 3)) * np.logspace(-6, 3, 2000)[:, None]
    rows = quat_rotate(q, v)
    for k in range(2000):
        assert np.array_equal(quat_rotate(q[k], v[k]), rows[k])

# -- the joint table --

def test_table_orders_parents_first_and_composes_through_nodes_that_are_not_joints(tmp_path):
    path = tmp_path / "m.vrm"
    path.write_bytes(glb(model_doc()))
    table = read_joint_table(path, ("Ribbon",))
    assert table.names == ("Hips", "Spine", "Head", "Hair", "Ribbon", "HairTip")
    assert table.parents == (-1, 0, 1, 2, 2, 3)
    assert table.offsets[RIBBON] == pytest.approx((0.02, 0.05, 0.0))  # Extra's translation, then its own
    assert table.rotations[RIBBON] == pytest.approx((0, 0, math.sin(0.25), math.cos(0.25)))
    assert table.offsets[0] == pytest.approx((0, 1, 0))
    assert table.humanoid == {"hips": 0, "spine": SPINE, "head": HEAD}
    assert table.springs == (HAIR, RIBBON, TIP)  # the VRM's springs and the name given


def test_table_reads_the_springs_of_vrm0_with_the_joints_under_them():
    table = joint_table(model_doc(vrm0=True))
    assert table.humanoid == {"hips": 0, "spine": SPINE, "head": HEAD}
    assert table.springs == (HAIR, TIP)


def test_gltf_reads_a_glb_and_a_json_file(tmp_path):
    (tmp_path / "a.glb").write_bytes(glb({"nodes": []}))
    (tmp_path / "a.gltf").write_text(json.dumps({"nodes": [{}]}))
    (tmp_path / "bad.glb").write_bytes(b"glTF" + struct.pack("<II", 2, 12))
    assert read_gltf(tmp_path / "a.glb") == {"nodes": []}
    assert read_gltf(tmp_path / "a.gltf") == {"nodes": [{}]}
    with pytest.raises(ValueError, match="without a JSON chunk"):
        read_gltf(tmp_path / "bad.glb")


def test_table_names_the_joints_no_vertex_follows(tmp_path):
    doc, binary = skinned(model_doc(), [5, 4, 3, 2])  # the skin's hips, spine, head and hair; not the ribbon, the tip
    (tmp_path / "m.vrm").write_bytes(glb(doc, binary))
    assert read_joint_table(tmp_path / "m.vrm").undrawn == (RIBBON, TIP)
    uri = "data:application/octet-stream;base64," + base64.b64encode(binary).decode()
    (tmp_path / "m.gltf").write_text(json.dumps({**doc, "buffers": [{"byteLength": len(binary), "uri": uri}]}))
    assert read_joint_table(tmp_path / "m.gltf").undrawn == (RIBBON, TIP)
    (tmp_path / "m bin.bin").write_bytes(binary)
    (tmp_path / "n.gltf").write_text(json.dumps({**doc, "buffers": [{"byteLength": len(binary), "uri": "m%20bin.bin"}]}))
    assert read_joint_table(tmp_path / "n.gltf").undrawn == (RIBBON, TIP)
    (tmp_path / "bones.vrm").write_bytes(glb(model_doc()))
    assert read_joint_table(tmp_path / "bones.vrm").undrawn == ()  # no skinned mesh: no joint is taken as undrawn


def test_table_refuses_a_scaled_or_matrix_node():
    doc = model_doc()
    doc["nodes"][2]["scale"] = [2, 2, 2]
    with pytest.raises(ValueError, match="scaled"):
        joint_table(doc)
    doc = model_doc()
    doc["nodes"][5]["matrix"] = [1] * 16
    with pytest.raises(ValueError, match="matrix"):
        joint_table(doc)


@pytest.mark.parametrize("entries, message", [
    ({}, "must be a list"),
    (["a"], "a dict with a name"),
    ([{"name": "a"}], "'file' must be"),
    ([{"name": "a", "file": "a.png"}], "'file' must be"),
    ([{"name": "a", "file": "a.vrm"}, {"name": "a", "file": "b.vrm"}], "written twice"),
    ([{"name": "a", "file": []}], "'file' must be"),
    ([{"name": "a", "file": ["a.vrm", "a.png"]}], "'file' must be"),
])
def test_model_table_refuses(entries, message):
    with pytest.raises(ValueError, match=message):
        model_table(entries)


def test_resources_give_models_names_and_defs(tmp_path):
    (tmp_path / "resources.json").write_text(json.dumps(
        {"format": 1, "kinds": ["none"], "models": [{"name": "m", "file": "models/m.vrm", "springs": ["Ribbon"]}]}))
    ctx = systems.Context(data_dir=tmp_path)
    assert requests.load_resources(ctx) is None
    assert ctx.resources["models"] == ["m"]
    assert ctx.resources["model_defs"] == [{"file": "models/m.vrm", "springs": ["Ribbon"]}]


def test_model_table_takes_the_first_file_present_else_the_last():
    entries = [{"name": "m", "file": ["models/own.vrm", "models/sample.vrm"], "springs": ["Bust"]}]
    assert model_table(entries, lambda path: path == "models/own.vrm")[1] == [
        {"file": "models/own.vrm", "springs": ["Bust"]}]
    assert model_table(entries, lambda _path: False)[1][0]["file"] == "models/sample.vrm"


def test_resources_take_a_model_file_put_in_the_data_folder_when_read_again(tmp_path):
    (tmp_path / "resources.json").write_text(json.dumps(
        {"format": 1, "kinds": ["none"], "models": [{"name": "m", "file": ["models/own.vrm", "models/m.vrm"]}]}))
    (tmp_path / "models").mkdir()
    (tmp_path / "models/m.vrm").write_bytes(b"")
    ctx = systems.Context(data_dir=tmp_path)
    assert requests.load_resources(ctx) is None
    assert ctx.resources["model_defs"] == [{"file": "models/m.vrm"}]
    (tmp_path / "models/own.vrm").write_bytes(b"")
    assert requests.load_resources(ctx) is None
    assert ctx.resources["model_defs"] == [{"file": "models/own.vrm"}]


def test_a_vrm_0_model_is_turned_half_round_to_face_plus_z():
    vrm1, vrm0 = joint_table(model_doc()), joint_table(model_doc(vrm0=True))
    assert vrm1.rotations[0] == (0.0, 0.0, 0.0, 1.0)
    assert vrm0.rotations[0] == pytest.approx((0.0, 1.0, 0.0, 0.0))  # the root: half round about Y
    assert vrm0.offsets[0] == pytest.approx(vrm1.offsets[0])  # on the Y axis: not moved
    assert vrm0.rotations[1:] == vrm1.rotations[1:] and vrm0.offsets[1:] == vrm1.offsets[1:]  # under it: as they were
    # the same nodes read as a VRM 0.x (it faces -Z) are turned half round: what was at -Z of the head is at +Z
    hair1, hair0 = (quat_rotate(Body(t, BodyValues.read({})).rest_world[HEAD], np.array(t.offsets[HAIR]))
                    for t in (vrm1, vrm0))
    assert hair1 == pytest.approx((0.0, 0.1, -0.05))
    assert hair0 == pytest.approx((0.0, 0.1, 0.05))


@pytest.mark.parametrize("entry, message", [
    ({"springs": "Hair"}, "'springs'"),
    ({"gains": {"tail": [1, 1]}}, "kinds"),
    ({"gravity": {"spring": 1.5}}, "gravity.spring"),
    ({"gains": {"spring": [1]}}, "gains.spring"),
    ({"radii": {"other": 0}}, "radii.other"),
    ({"bone_gains": ["head"]}, "'bone_gains'"),
    ({"bone_gains": {"": [1, 1]}}, "'bone_gains'"),
    ({"bone_gains": {"head": [12]}}, "bone_gains.head"),
    ({"contacts": "arms"}, "'contacts'"),
    ({"contacts": [[["Hand"]]]}, "'contacts'"),
    ({"contacts": [[["Hand"], []]]}, "'contacts'"),
    ({"fit": 1.5}, "fit"),
])
def test_body_values_refuse(entry, message):
    with pytest.raises(ValueError, match=message):
        BodyValues.read(entry)


def test_bone_gains_give_the_humanoid_bones_with_a_part_their_own_spring_the_first_part_written_first():
    table = joint_table(model_doc())
    plain = Body(table, BodyValues.read({}))
    body = Body(table, BodyValues.read({"bone_gains": {"hea": [12, 0.5], "head": [2, 1], "Hair": [12, 1]}}))
    assert body.kp[HEAD] == pytest.approx(plain.kp[HEAD] * 9.0)  # (12 / 4)², 4 Hz the humanoid kind's
    assert body.kd[HEAD] == pytest.approx(plain.kd[HEAD] * 3.0 * 0.5)  # 2 ζ ω: ω three times, ζ half
    assert body.kp[SPINE] == plain.kp[SPINE] and body.kd[SPINE] == plain.kd[SPINE]  # "spine" has no part
    assert body.kp[HAIR] == plain.kp[HAIR]  # a spring joint is not a humanoid bone: its kind's spring


def test_a_stiffer_head_swings_less_from_its_target_when_the_spine_turns():
    swings = []
    for values in ({}, {"bone_gains": {"head": [12, 1]}}):
        solver = Solver(Body(joint_table(model_doc()), BodyValues.read(values)), HZ)
        targets = np.zeros((solver.body.size, 4))
        targets[SPINE] = about_z(46)  # the spine turns at once; the head's target is its rest
        swings.append(max(angle(pose[HEAD]) for pose in run(solver, 1.0, targets)))
    assert swings[1] < 0.5 * swings[0]


# -- the solver --

def test_rest_pose_holds_and_springs_hang_by_the_part_of_gravity_given(solver):
    assert max(angle(q) for q in run(solver, 2.0)[-1]) < 0.5  # no gravity felt by default
    values = BodyValues.read({"springs": ["Ribbon"], "gravity": {"spring": 1.0}})
    heavy = Solver(Body(joint_table(model_doc(), values.springs), values), HZ)
    last = run(heavy, 2.0)[-1]
    assert angle(last[RIBBON]) > 5.0  # the ribbon (out to the side) sags under its weight
    assert max(angle(last[j]) for j in (SPINE, HEAD)) < 3.0  # the head holds against the ribbon's weight


def test_the_root_turns_to_its_target_and_carries_the_joints_above_it(solver):
    targets = np.zeros((solver.body.size, 4))
    targets[:, 3] = 1.0
    targets[0] = about_z(20)  # the hips, the root
    last = run(solver, 1.0, targets)[-1]
    assert angle(last[0]) == pytest.approx(20.0, abs=0.01)  # the pose gives the root's turn
    assert angle(last[SPINE]) < 1.0  # the spine keeps its target relative to the hips
    _, rotations = solver.frames()
    assert angle(rotations[SPINE]) == pytest.approx(20.0, abs=1.0)  # and turns with them in the model's frame


def test_joint_follows_its_target(solver):
    targets = np.zeros((solver.body.size, 4))
    targets[SPINE] = about_z(30)
    last = run(solver, 2.0, targets)[-1]
    assert angle(last[SPINE]) == pytest.approx(30.0, abs=3.0)
    assert angle(last[HEAD]) < 3.0  # the head keeps its own target (rest) relative to the spine


def test_push_on_the_head_swings_the_hair_and_the_head_returns(solver):
    still = max(angle(p[HAIR]) for p in run(solver, 1.0))
    forces = np.zeros((solver.body.size, 3))
    forces[HEAD] = (30.0, 0.0, 0.0)
    pushed = run(solver, 0.1, forces=forces)
    after = run(solver, 2.0)
    assert max(angle(p[HEAD]) for p in pushed) > 1.0
    assert max(angle(p[HAIR]) for p in pushed + after) > still + 5.0  # one solver: the head's push reaches the hair
    assert angle(after[-1][HEAD]) < 1.0


def test_an_end_joint_no_vertex_follows_has_no_joint_and_moves_with_its_parent():
    table = joint_table(model_doc(), weighted={1, 2, 3})  # hips, spine, head: the hair has a child, so it keeps a joint
    solver = Solver(Body(table, BodyValues.read({})), HZ)
    assert solver.model.njnt == 3
    assert solver.body.jointed.tolist() == [False, True, True, True, False, False]
    targets = np.zeros((solver.body.size, 4))
    targets[HEAD], targets[RIBBON] = about_z(30), about_z(40)
    before = solver.frames()[0][RIBBON].copy()
    last = run(solver, 2.0, targets)[-1]
    assert angle(last[HEAD]) == pytest.approx(30.0, abs=3.0)
    assert angle(last[RIBBON]) < 1e-6 and angle(last[TIP]) < 1e-6  # their rest rotation: their targets are not read
    assert np.linalg.norm(solver.frames()[0][RIBBON] - before) > 0.01  # fixed to the head, it moves with it


def test_targets_turn_toward_the_written_ones_at_most_max_turn(solver):
    targets, forces = np.zeros((solver.body.size, 4)), np.zeros((solver.body.size, 3))
    targets[SPINE] = about_z(90)
    for _ in range(6):  # 0.1 s
        solver.advance(1.0 / HZ, targets, forces, 4, max_turn=2.0)
    assert angle(solver.driven[SPINE]) == pytest.approx(math.degrees(0.2), abs=0.01)
    for _ in range(round(2.0 * HZ)):
        solver.advance(1.0 / HZ, targets, forces, 4, max_turn=2.0)
    assert angle(solver.driven[SPINE]) == pytest.approx(90.0, abs=0.01)
    assert angle(solver.pose()[SPINE]) == pytest.approx(90.0, abs=3.0)
    solver.advance(1.0 / HZ, np.zeros((solver.body.size, 4)), forces, 4)  # 0: at once
    assert angle(solver.driven[SPINE]) < 1e-6


def test_a_target_that_jumps_flings_the_hair_less_when_its_turn_is_limited():
    def swing(max_turn: float) -> float:
        solver = Solver(Body(joint_table(model_doc()), BodyValues.read({})), HZ)
        targets, forces = np.zeros((solver.body.size, 4)), np.zeros((solver.body.size, 3))
        targets[SPINE] = about_z(60)  # without the limit the hair swings past 170°
        most = 0.0
        for _ in range(round(2.0 * HZ)):
            solver.advance(1.0 / HZ, targets, forces, 4, max_turn=max_turn)
            most = max(most, angle(solver.pose()[HAIR]))
        return most

    assert swing(4.0) < 0.5 * swing(0.0)


def press_hair(max_bend: float, newtons: float = 12.0) -> tuple[int, float]:
    """(resets, the most the hair turned in degrees) of 2 s of ticks of 1/45 s, pressing the hair from the front at its
    surface (as RayHit pushes) from 0.67 s to 2 s."""
    solver = Solver(Body(joint_table(model_doc()), BodyValues.read({})), HZ)
    n = solver.body.size
    targets = np.zeros((n, 4))
    most = 0.0
    for k in range(90):
        forces, torques = np.zeros((n, 3)), None
        if k >= 30:
            point = solver.center(HAIR) + np.array([0.0, 0.0, 0.03])
            force = solver.bounded(HAIR, point, np.array([0.0, 0.0, -newtons]), max_bend)
            forces[HAIR], torques = force, np.zeros((n, 3))
            torques[HAIR] = solver.torque_at(HAIR, point, force)
        solver.advance(1.0 / 45.0, targets, forces, 4, torques)
        most = max(most, angle(solver.pose()[HAIR]))
    return solver.resets, most


def test_a_force_on_a_light_body_is_scaled_down_to_max_bend_and_the_solver_stays_stable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MuJoCo writes MUJOCO_LOG.TXT where it runs when it goes unstable
    assert press_hair(0.0)[1] > 150.0  # as given, 12 N on 22 g of hair flings it round
    assert press_hair(0.0, 200.0)[0] > 0  # and 200 N makes MuJoCo put the body back at rest
    for newtons in (12.0, 50.0):
        resets, most = press_hair(0.5, newtons)
        assert resets == 0 and 10.0 < most < 60.0  # it bends, within about twice max_bend (the spring overshoots)


def strand_doc(links: int) -> dict:
    """``model_doc`` with its hair a strand of ``links`` spring joints of 9 cm hung from the head (and a tip no vertex
    follows)."""
    doc = model_doc()
    nodes = doc["nodes"]
    first = len(nodes)
    nodes[4]["children"] = [first]
    nodes.extend({"name": f"Strand{k}", "translation": [0.0, -0.09, -0.01] if k else [0.0, 0.1, -0.05],
                  "children": [first + k + 1]} for k in range(links))
    nodes.append({"name": "StrandTip", "translation": [0.0, -0.09, 0.0]})
    doc["skins"][0]["joints"] = list(range(1, len(nodes)))
    doc["extensions"]["VRMC_springBone"] = {
        "springs": [{"joints": [{"node": 4}, *({"node": first + k} for k in range(links + 1))]}]}
    return doc


def test_a_spring_joint_has_an_armature_of_the_inertia_it_carries_and_keeps_its_frequency_and_ratio():
    body = Body(joint_table(model_doc()), BodyValues.read({}))
    carried = body.armature[HAIR]
    assert carried > 0.0 and body.armature[HEAD] == 0.0 and body.armature[SPINE] == 0.0
    omega = 2.0 * math.pi * 1.5  # the spring kind's 1.5 Hz, ratio 0.3
    assert body.kp[HAIR] == pytest.approx(2.0 * carried * omega**2)  # sized for what it carries and the armature
    assert body.kd[HAIR] == pytest.approx(2.0 * 0.3 * 2.0 * carried * omega)
    assert f'<joint name="j{HAIR}" type="ball"' in body.mjcf(1.0 / HZ)
    assert f'armature="{carried:.9g}"' in body.mjcf(1.0 / HZ)


def shake_head(armature: float, monkeypatch) -> int:
    """The resets of 10 s of ticks of 1/60 s of a model with a strand of 5 links of hair and a person's range, its head
    turned to ±80° (held at its edge) every 0.25 s and pushed back at 12 N every 0.75 s, the spring kind's armature
    ``armature``."""
    monkeypatch.setitem(ARMATURE, "spring", armature)
    solver = Solver(Body(joint_table(strand_doc(5)), BodyValues.read({"limits": True})), HZ)
    n = solver.body.size
    for k in range(round(10.0 * HZ)):
        targets, forces = np.zeros((n, 4)), np.zeros((n, 3))
        targets[HEAD] = about_z(80.0 if (k // 15) % 2 else -80.0)
        if (k // 45) % 2:
            forces[HEAD] = (0.0, 0.0, -12.0)
        solver.advance(1.0 / HZ, targets, forces, 4)
    return solver.resets


def test_a_strand_of_hair_on_a_head_shaken_to_its_edge_stays_stable_with_its_armature(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MuJoCo writes MUJOCO_LOG.TXT where it runs when it goes unstable
    share = ARMATURE["spring"]
    assert shake_head(0.0, monkeypatch) > 0  # without: the strand swings ever faster and the body is put back at rest
    assert shake_head(share, monkeypatch) == 0


def test_a_force_is_scaled_so_no_joint_from_it_up_is_held_more_than_max_bend(solver):
    point = solver.center(HAIR) + np.array([0.0, 0.0, 0.03])
    positions, _ = solver.frames()

    def bends(force: np.ndarray) -> list[float]:  # radians the force would hold the hair, head and spine from their targets
        return [float(np.linalg.norm(np.cross(point - positions[j], force)) / solver.body.kp[j])
                for j in (HAIR, HEAD, SPINE)]

    held = solver.bounded(HAIR, point, np.array([0.0, 0.0, -12.0]), 0.5)
    assert max(bends(held)) == pytest.approx(0.5)
    assert held / np.linalg.norm(held) == pytest.approx([0.0, 0.0, -1.0])  # the same way
    within = 0.5 * held
    assert solver.bounded(HAIR, point, within, 0.5) == pytest.approx(within)  # within the bend: as given
    assert solver.bounded(HAIR, point, np.array([0.0, 0.0, -12.0]), 0.0) == pytest.approx([0.0, 0.0, -12.0])


def test_a_tick_is_solved_whole_in_equal_steps_and_the_time_beyond_the_limit_is_dropped(solver):
    targets, forces = np.zeros((solver.body.size, 4)), np.zeros((solver.body.size, 3))
    solved = lambda dt: (solver.data.time, solver.advance(dt, targets, forces, 4), solver.data.time)
    before, steps, after = solved(0.05)
    assert steps == 3 and after - before == pytest.approx(0.05)  # three steps of 1/60 s
    before, steps, after = solved(1 / 60)
    assert steps == 1 and after - before == pytest.approx(1 / 60)
    for _ in range(3):  # a world of 44 ticks a second: two steps of 1/88 s each tick, none carried on
        before, steps, after = solved(1 / 44)
        assert steps == 2 and after - before == pytest.approx(1 / 44)
    before, steps, after = solved(0.01)
    assert steps == 1 and after - before == pytest.approx(0.01)  # less than a step: solved in one shorter step
    assert solver.advance(0.0, targets, forces, 4) == 0
    before, steps, after = solved(1.0)
    assert steps == 4 and after - before == pytest.approx(4 * solver.h)  # the time beyond 4 steps is dropped


# -- the node --

@pytest.fixture
def world_of(tmp_path):
    """A world (8 rows) with a data folder holding the model; taken out of the table at the end."""
    put = []
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.vrm").write_bytes(glb(model_doc()))
    (tmp_path / "resources.json").write_text(json.dumps(
        {"format": 1, "kinds": ["none"], "models": [{"name": "m", "file": "models/m.vrm"}]}))

    def make():
        ctx = systems.Context(data_dir=tmp_path)
        requests.load_resources(ctx)
        entry = worlds.WorldEntry(World(8, SCHEMA), ctx, 7)
        world_id = worlds.put(entry)
        ctx.world_id = world_id
        put.append((world_id, entry))
        return world_id, entry

    yield make
    for world_id, entry in put:
        worlds.drop(world_id, entry)


def tick(node: AnimationSystem | ArticulationSystem, world_id: int, entry, ticks: int = 1):
    for _ in range(ticks):
        entry.ctx.tick += 1
        entry.ctx.dt = 1.0 / HZ
        node.inputs["step"].dispatch(make_step(world_id, entry.epoch, entry.ctx.tick, PHASE_UPDATE, 0.0, 1.0 / HZ))


def test_node_refuses_a_max_bend_below_0():
    node = ArticulationSystem("articulation")
    with pytest.raises(ValueError, match="max_bend"):
        node.set_properties({"max_bend": -0.1})
    node.set_properties({"max_bend": 0.0})
    assert node.max_bend == 0.0


def test_node_says_each_time_a_body_is_put_back_at_rest_1_2_4_times(world_of, caplog, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    node.set_properties({"max_bend": 0.0})  # forces as given: 60 N on the hair is far beyond what it carries
    tick(node, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    with caplog.at_level(logging.WARNING):
        for _ in range(120):
            world.add(e, "JointForces", joint=[HAIR, -1, -1, -1], force=[[0, 0, -60], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                      at=[1, 0, 0, 0], point=[[0, 1.6, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
            tick(node, world_id, entry)
            world.clear_commands()
    resets = next(iter(node._solvers.values()))[1].resets
    said = [r.getMessage() for r in caplog.records if "put back at rest" in r.getMessage()]
    assert resets >= 2
    assert len(said) == resets.bit_length()  # at 1, 2, 4, ...
    assert said[0].endswith("(1 times)")


def test_node_refuses_a_max_turn_below_0():
    node = ArticulationSystem("articulation")
    with pytest.raises(ValueError, match="max_turn"):
        node.set_properties({"max_turn": -1.0})
    node.set_properties({"max_turn": 0.0})
    assert node.max_turn == 0.0


def test_node_registers_its_types_and_writes_the_pose(world_of):
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    tick(node, world_id, entry)  # the first step registers the types
    world = entry.world
    assert {"Articulated", "JointTargets", "JointForces", "JointPose"} <= set(world.types)
    e = world.create()
    world.add(e, "Articulated", model=0)  # gives JointTargets and JointPose too
    world.col("JointTargets", "rot")[world.indices(e), SPINE] = about_z(30)
    tick(node, world_id, entry, 120)
    row = int(world.indices(e)[0])
    assert world.col("JointPose", "count")[row] == 6
    assert angle(world.col("JointPose", "rot")[row, SPINE]) == pytest.approx(30.0, abs=3.0)
    assert not world.col("JointPose", "rot")[row, 6:].any()
    assert world.col("JointPose", "rot").shape[1] == MAX_JOINTS
    assert node.errors == 0


def test_node_applies_the_forces_of_the_tick(world_of):
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    tick(node, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    tick(node, world_id, entry, 30)
    row = int(world.indices(e)[0])
    before = angle(world.col("JointPose", "rot")[row, HEAD])
    for _ in range(6):
        world.add(e, "JointForces", joint=[HEAD, -1, -1, -1], force=[[30, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        tick(node, world_id, entry)
        world.clear_commands()  # the World takes commands off at the end of update
    assert angle(world.col("JointPose", "rot")[row, HEAD]) > before + 1.0


def test_a_press_dents_the_point_it_touched_of_a_joint_that_moves_in_the_tick(world_of):
    """A force's point is where the pose the tick starts from has it (the pose a line is tested on: ``JointCapsules``
    before the tick). Its dent is that point of its joint, though the joint moves in the tick (not the point of the
    joint that is at the same place of the model after it: on a quick hand, a tick's move off it, 2 cm)."""
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    tick(node, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    tick(node, world_id, entry, 30)
    row = int(world.indices(e)[0])
    touched = np.array([0.0, 0.1, 0.08])  # a point of the head's frame, before its face
    world.col("JointTargets", "rot")[row, SPINE] = about_z(60)  # the spine swings over: the head moves fast
    tick(node, world_id, entry, 2)
    moved = []
    for _ in range(3):
        a = world.col("JointCapsules", "a")[row, HEAD].astype(np.float64)
        turn = world.col("JointCapsules", "rot")[row, HEAD].astype(np.float64)
        at = a + quat_rotate(turn, touched)
        world.add(e, "JointForces", joint=[HEAD, -1, -1, -1], force=[[0, 0, -12], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                  at=[1, 0, 0, 0], point=[at.tolist(), [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        tick(node, world_id, entry)
        world.clear_commands()
        after = world.col("JointCapsules", "a")[row, HEAD] + quat_rotate(
            world.col("JointCapsules", "rot")[row, HEAD].astype(np.float64), touched)
        moved.append(float(np.linalg.norm(after - at)))
        k = world.col("Dents", "joint")[row].tolist().index(HEAD)
        assert world.col("Dents", "point")[row, k] == pytest.approx(touched, abs=1e-5)
    assert min(moved) > 0.005  # the point moved in each tick


def test_node_warns_once_for_a_model_the_table_does_not_have(world_of, caplog):
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    tick(node, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=3)
    with caplog.at_level(logging.WARNING):
        tick(node, world_id, entry, 3)
    assert [r.getMessage() for r in caplog.records].count(
        "articulation: the resource table has no model 3 (models: 1)") == 1
    assert world.col("JointPose", "count")[world.indices(e)[0]] == 0
    assert node.errors == 0


def test_node_without_mujoco_warns_and_does_nothing(world_of, caplog, monkeypatch):
    monkeypatch.setitem(sys.modules, "mujoco", None)  # import mujoco raises ImportError
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    tick(node, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    with caplog.at_level(logging.WARNING):
        tick(node, world_id, entry, 2)
    assert any("install nonoha-game-engine[physics]" in r.getMessage() for r in caplog.records)
    assert world.col("JointPose", "count")[world.indices(e)[0]] == 0


# -- clips with joint tracks --

def test_a_turn_in_the_model_frame_is_made_relative_to_the_rest_rotation():
    rest = np.array(about_z(40))
    turn = np.array([math.sin(math.radians(15)), 0.0, 0.0, math.cos(math.radians(15))])  # 30° about the model's x
    relative = model_to_rest(rest, turn)
    assert np.allclose(quat_mul(rest, relative), quat_mul(turn, rest), atol=1e-9)  # W rel = q W
    assert np.allclose(model_to_rest(rest, np.array([0.0, 0.0, 0.0, 1.0])), [0, 0, 0, 1], atol=1e-9)  # rest stays


def test_node_plays_the_joint_tracks_of_the_animator_clip_and_warns_once_for_a_joint_not_there(world_of, caplog):
    world_id, entry = world_of()
    data = entry.ctx.data_dir
    (data / "anims").mkdir()
    (data / "anims" / "bow.anim.json").write_text(json.dumps({"format": 1, "duration": 1.0, "tracks": [
        {"joint": "spine", "interp": "nlerp", "times": [0], "values": [about_z(30)]},
        {"joint": "Ribbon", "interp": "nlerp", "times": [0], "values": [about_z(20)]},
        {"joint": "tail", "interp": "nlerp", "times": [0], "values": [about_z(10)]}]}))
    (data / "resources.json").write_text(json.dumps({"format": 1, "kinds": ["none"], "anims": ["bow"],
                                                     "models": [{"name": "m", "file": "models/m.vrm"}]}))
    requests.load_resources(entry.ctx)
    animation, node = AnimationSystem("animation"), ArticulationSystem("articulation")
    for system in (animation, node):  # the first steps register the types
        tick(system, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    world.add(e, "Animator", clip=0, flags=FLAG_LOOP)
    world.col("JointTargets", "rot")[world.indices(e), HEAD] = about_z(-25)  # a joint the clip does not name
    with caplog.at_level(logging.WARNING):
        tick(node, world_id, entry, 120)
    row = int(world.indices(e)[0])
    targets, pose = world.col("JointTargets", "rot")[row], world.col("JointPose", "rot")[row]
    assert np.allclose(targets[SPINE], about_z(30), atol=1e-6)  # the humanoid name; the spine rests unturned
    ribbon_rest = np.array([0, 0, math.sin(0.25), math.cos(0.25)])  # in the model's frame: the joints above rest unturned
    assert np.allclose(quat_mul(ribbon_rest, targets[RIBBON]), quat_mul(np.array(about_z(20)), ribbon_rest), atol=1e-6)
    assert np.allclose(targets[HEAD], about_z(-25), atol=1e-6)  # kept
    assert angle(pose[SPINE]) == pytest.approx(30.0, abs=3.0)
    assert sum("'tail'" in r.getMessage() for r in caplog.records) == 1
    assert node.errors == 0


def test_node_plays_a_clip_read_again_as_it_is_now(world_of):
    world_id, entry = world_of()
    data = entry.ctx.data_dir
    (data / "anims").mkdir()

    def write_bow(degrees: float) -> None:
        (data / "anims" / "bow.anim.json").write_text(json.dumps({"format": 1, "duration": 1.0, "tracks": [
            {"joint": "spine", "interp": "nlerp", "times": [0, 1], "values": [about_z(degrees)] * 2}]}))

    write_bow(30)
    (data / "resources.json").write_text(json.dumps({"format": 1, "kinds": ["none"], "anims": ["bow"],
                                                     "models": [{"name": "m", "file": "models/m.vrm"}]}))
    requests.load_resources(entry.ctx)
    animation, node = AnimationSystem("animation"), ArticulationSystem("articulation")
    for system in (animation, node):  # the first steps register the types
        tick(system, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    world.add(e, "Animator", clip=0, flags=FLAG_LOOP)
    tick(node, world_id, entry, 2)
    row = int(world.indices(e)[0])
    assert np.allclose(world.col("JointTargets", "rot")[row, SPINE], about_z(30), atol=1e-6)
    write_bow(50)
    requests.anim_table(entry.ctx).forget(entry.ctx)  # the op reload: the clip is read from its file again
    tick(node, world_id, entry, 2)
    assert np.allclose(world.col("JointTargets", "rot")[row, SPINE], about_z(50), atol=1e-6)
    assert node.errors == 0


def test_blend_rotations_goes_the_short_way_and_stays_unit():
    a, b = np.array([about_z(0)]), -np.array([about_z(40)])  # the same turn as about_z(40), written the long way round
    half = blend_rotations(a, b, 0.5)
    assert angle(half[0]) == pytest.approx(20.0, abs=0.5)
    assert np.linalg.norm(half[0]) == pytest.approx(1.0)


def test_node_refuses_a_fade_below_0():
    node = ArticulationSystem("articulation")
    with pytest.raises(ValueError, match="fade"):
        node.set_properties({"fade": -0.5})
    node.set_properties({"fade": 0.8})
    assert node.fade == 0.8


def spine_after_a_change(world_of, fade: float) -> list[float]:
    """The spine's target (degrees) each tick after the Animator changes from a clip holding it at 0° to one holding it
    at 40°, with ``fade`` seconds of fading (the world's time goes on 1/60 s a tick)."""
    world_id, entry = world_of()
    data = entry.ctx.data_dir
    (data / "anims").mkdir(exist_ok=True)  # the same data folder for each world of the test
    for name, degrees in (("stand", 0), ("bow", 40)):
        (data / "anims" / f"{name}.anim.json").write_text(json.dumps({"format": 1, "duration": 1.0, "tracks": [
            {"joint": "spine", "interp": "nlerp", "times": [0], "values": [about_z(degrees)]}]}))
    (data / "resources.json").write_text(json.dumps({"format": 1, "kinds": ["none"], "anims": ["stand", "bow"],
                                                     "models": [{"name": "m", "file": "models/m.vrm"}]}))
    requests.load_resources(entry.ctx)
    node = ArticulationSystem("articulation")
    node.set_properties({"fade": fade, "max_turn": 0.0})  # the fade alone
    animation = AnimationSystem("animation")
    clock = {"tick": 0}

    def tick_on(system, ticks: int = 1) -> None:
        for _ in range(ticks):
            clock["tick"] += 1
            entry.ctx.tick, entry.ctx.dt, entry.ctx.now = clock["tick"], 1.0 / HZ, clock["tick"] / HZ  # the World's
            system.inputs["step"].dispatch(make_step(world_id, entry.epoch, clock["tick"], PHASE_UPDATE,
                                                     clock["tick"] / HZ, 1.0 / HZ))

    for system in (animation, node):  # the first steps register the types
        tick_on(system)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    world.add(e, "Animator", clip=0, flags=FLAG_LOOP)
    tick_on(node, 30)
    row = int(world.indices(e)[0])
    world.col("Animator", "clip")[row], world.col("Animator", "t0")[row] = 1, clock["tick"] / HZ  # it starts now
    seen = []
    for _ in range(90):
        tick_on(node)
        seen.append(angle(world.col("JointTargets", "rot")[row, SPINE]))
    return seen


def test_a_changed_clip_fades_into_the_targets_over_fade_seconds_without_a_jump(world_of):
    faded = spine_after_a_change(world_of, 1.0)
    steps = np.diff([0.0, *faded])
    assert faded[0] < 1.0  # it starts from the clip before
    assert faded[29] == pytest.approx(20.0, abs=1.5)  # half way at half the fade (smoothstep)
    assert faded[-1] == pytest.approx(40.0, abs=1e-3)  # the clip's own target after the fade
    assert (steps >= -1e-6).all() and steps.max() < 1.1  # never back, and at most 1.5 × 40° / 60 a tick
    at_once = spine_after_a_change(world_of, 0.0)
    assert at_once[0] == pytest.approx(40.0, abs=1e-3)  # 0: the jump as before


# -- contacts --

def arm_doc() -> dict:
    """A glTF of a trunk (hips > spine > chest > neck and shoulders) with a left arm out to the side in the T pose
    (upper arm 25 cm, lower arm 22 cm, hand 6 cm, a finger 4 cm), with VRM 1.0 humanoid names."""
    nodes = [
        {"name": "Hips", "translation": [0, 1, 0], "children": [1]},
        {"name": "Spine", "translation": [0, 0.15, 0], "children": [2]},
        {"name": "Chest", "translation": [0, 0.15, 0], "children": [3, 8, 9]},
        {"name": "Shoulder.L", "translation": [0.05, 0.15, 0], "children": [4]},
        {"name": "UpperArm.L", "translation": [0.1, 0, 0], "children": [5]},
        {"name": "LowerArm.L", "translation": [0.25, 0, 0], "children": [6]},
        {"name": "Hand.L", "translation": [0.22, 0, 0], "children": [7]},
        {"name": "Index.L", "translation": [0.06, 0, 0], "children": [10]},
        {"name": "Neck", "translation": [0, 0.2, 0]},
        {"name": "Shoulder.R", "translation": [-0.05, 0.15, 0]},
        {"name": "IndexTip.L", "translation": [0.04, 0, 0]},
    ]
    bones = {"hips": 0, "spine": 1, "chest": 2, "leftShoulder": 3, "leftUpperArm": 4, "leftLowerArm": 5,
             "leftHand": 6, "leftIndexProximal": 7, "neck": 8, "rightShoulder": 9}
    return {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": list(range(11))}],
            "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": {b: {"node": n} for b, n in bones.items()}}}}}


ARM_AT = {4: (0.15, 1.45, 0.0), 6: (0.62, 1.45, 0.0), 7: (0.68, 1.45, 0.0)}  # rest positions of nodes of arm_doc


def ring(center_x: tuple[float, float], radius: float, count: int = 16) -> np.ndarray:
    """``count`` points (model frame) around the line y 1.45, z 0, spread along x from ``center_x[0]`` to
    ``center_x[1]``, at ``radius`` from it."""
    k = np.arange(count)
    turn = 2.0 * np.pi * k / count
    return np.stack([np.linspace(*center_x, count), 1.45 + radius * np.cos(turn), radius * np.sin(turn)], axis=1)


def with_skin(doc: dict, points: dict[int, np.ndarray],
              at: dict[int, tuple[float, float, float]] = ARM_AT, triangles: bool = False,
              blend: tuple[float, int, float] | None = None) -> tuple[dict, bytes]:
    """``doc`` with a skinned mesh whose vertices ``points[node]`` (model frame) follow that joint node alone, and the
    skin's inverse bind matrices (each joint's rest position ``at[node]``, its rotation the identity); and its bytes.
    The mesh draws its vertices as points (mode 0), or with ``triangles`` three by three as triangles (mode 4). With
    ``blend`` (w, node, v), each vertex follows its node by w and the node ``node`` by v."""
    nodes = list(points)
    positions = np.concatenate([points[n] for n in nodes]).astype("<f4")
    other, given = (0, (1.0, 0.0)) if blend is None else (blend[1], (blend[0], blend[2]))
    joints = np.concatenate([np.tile([n, other, 0, 0], (len(points[n]), 1)) for n in nodes]).astype("<u1")
    weights = np.tile(np.array([*given, 0.0, 0.0], dtype="<f4"), (len(positions), 1))
    binds = np.tile(np.eye(4, dtype="<f4"), (len(doc["nodes"]), 1, 1))
    for n, place in at.items():
        binds[n][:3, 3] = -np.asarray(place)  # column-major: the translation is the last column
    blobs = [positions.tobytes(), joints.tobytes(), weights.tobytes(), binds.transpose(0, 2, 1).tobytes()]
    views, offset = [], 0
    for blob in blobs:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob)})
        offset += len(blob)
    count = len(positions)
    accessors = [{"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3"},
                 {"bufferView": 1, "componentType": 5121, "count": count, "type": "VEC4"},
                 {"bufferView": 2, "componentType": 5126, "count": count, "type": "VEC4"},
                 {"bufferView": 3, "componentType": 5126, "count": len(binds), "type": "MAT4"}]
    skins = [{**doc["skins"][0], "inverseBindMatrices": 3}]
    return {**doc, "nodes": [*doc["nodes"], {"name": "Body", "mesh": 0, "skin": 0}], "skins": skins,
            "buffers": [{"byteLength": offset}], "bufferViews": views, "accessors": accessors,
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                                        "mode": 4 if triangles else 0}]}]}, \
        b"".join(blobs)


def test_a_body_without_contacts_has_no_contact_bodies():
    body = Body(joint_table(arm_doc()), BodyValues.read({}))
    assert body.contact_pairs == ()
    assert "<geom" not in body.mjcf(1.0 / HZ) and "<contact>" not in body.mjcf(1.0 / HZ)


def test_contacts_pair_the_arm_with_the_trunk_but_not_a_joint_with_its_parent_nor_bodies_touching_at_rest():
    table = joint_table(arm_doc())
    joint = table.humanoid
    body = Body(table, BodyValues.read({"contacts": True}))
    assert (joint["hips"], joint["leftLowerArm"]) in body.contact_pairs
    assert (joint["chest"], joint["leftHand"]) in body.contact_pairs
    assert (joint["chest"], joint["leftUpperArm"]) in body.contact_pairs
    assert all(joint["neck"] not in pair and joint["leftShoulder"] not in pair for pair in body.contact_pairs)
    assert Body(table, BodyValues.read({"contacts": [[["UpperArm"], ["LowerArm"]]]})).contact_pairs == ()  # parent
    assert f'<pair geom1="g{joint["hips"]}" geom2="g{joint["leftLowerArm"]}"' in body.mjcf(1.0 / HZ)
    fat = Body(table, BodyValues.read({"contacts": True, "radii": {"humanoid": 0.12}}))
    assert (joint["spine"], joint["leftUpperArm"]) not in fat.contact_pairs  # 21 cm apart at rest: touching
    assert (joint["spine"], joint["leftLowerArm"]) in fat.contact_pairs


def turn_arm_into_trunk(values: dict, degrees: float) -> float:
    """How deep (metres) the left arm is in the trunk the most over the last second of 2 s of its upper arm's target
    turned ``degrees`` about Y (the arm swung back through the chest)."""
    table = joint_table(arm_doc())
    solver = Solver(Body(table, BodyValues.read(values)), HZ)
    measured = Body(table, BodyValues.read({"contacts": True}))
    targets = np.zeros((solver.body.size, 4))
    half = math.radians(degrees) / 2
    targets[table.humanoid["leftUpperArm"]] = (0.0, math.sin(half), 0.0, math.cos(half))
    deepest = 0.0
    for k in range(round(2.0 * HZ)):
        solver.advance(1.0 / HZ, targets, np.zeros((solver.body.size, 3)), 4)
        if k >= HZ:
            deepest = max(deepest, measured.deepest_contact(*solver.frames())[0])
    return deepest


def test_contacts_push_an_arm_turned_into_the_trunk_out_toward_its_surface():
    # the target holds the upper arm 3.1 cm and 4.4 cm into the chest; MuJoCo's contacts are soft against the drive
    assert turn_arm_into_trunk({}, 165.0) > 0.03 and turn_arm_into_trunk({}, 170.0) > 0.04
    assert turn_arm_into_trunk({"contacts": True, "clearance": None}, 165.0) < 0.025
    assert turn_arm_into_trunk({"contacts": True, "clearance": None}, 170.0) < 0.033
    # with held targets (the default) the upper arm, the top of its chain, is not held, and its contacts push only below
    # their core: what its own target puts into the chest is held back less (the price of no jerk when a hand meets it)
    assert 0.025 < turn_arm_into_trunk({"contacts": True}, 170.0) < turn_arm_into_trunk({}, 170.0)


# -- clearance --

def about_y(degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) / 2
    return (0.0, math.sin(half), 0.0, math.cos(half))


FOREARM_IN = (-80.0, -151.9)  # the upper arm forward, the forearm and hand pointed at the chest: the hand 3.7 cm in


def bend_hand_into_trunk(values: dict, sweep: float = 0.0) -> tuple[float, float, list[np.ndarray]]:
    """Over 2 s of the left upper arm's target turned forward and the lower arm's bent toward the chest (``FOREARM_IN``;
    over the first ``sweep`` seconds from straight): how deep (metres) the lower arm and hand are in the trunk the most
    over the last second, and the upper arm; and the targets the solver drove the joints toward, each tick."""
    table = joint_table(arm_doc())
    joint = table.humanoid
    solver = Solver(Body(table, BodyValues.read(values)), HZ)
    measured = Body(table, BodyValues.read({"contacts": True}))
    held, upper, driven = 0.0, 0.0, []
    for k in range(round(2.0 * HZ)):
        share = min(1.0, k / (sweep * HZ)) if sweep > 0 else 1.0
        targets = np.zeros((solver.body.size, 4))
        targets[:, 3] = 1.0
        targets[joint["leftUpperArm"]] = about_y(FOREARM_IN[0])
        targets[joint["leftLowerArm"]] = about_y(FOREARM_IN[1] * share)
        solver.advance(1.0 / HZ, targets, np.zeros((solver.body.size, 3)), 4)
        driven.append(solver.driven.copy())
        if k < HZ:
            continue
        positions, rotations = solver.frames()
        ends = positions + quat_rotate(rotations, measured.contact_tip)
        for a, b in measured.contact_pairs:
            depth = float(measured.contact_radius[a] + measured.contact_radius[b]
                          - capsules_apart(positions[a], ends[a], positions[b], ends[b]))
            if joint["leftUpperArm"] in (a, b):
                upper = max(upper, depth)
            else:
                held = max(held, depth)
    return held, upper, driven


def test_clearance_push_grows_smoothly_from_the_band_to_the_whole_depth():
    apart = np.linspace(-0.05, 0.05, 2001)
    push = clearance_push(apart, 0.02, 0.01)
    assert (push[apart >= 0.03] == 0.0).all()
    assert np.allclose(push[apart <= 0.01], 0.02 - apart[apart <= 0.01])  # the whole way to 2 cm apart
    assert (apart + push >= 0.02 - 1e-12).all()  # never held nearer than the clearance
    step = np.diff(push)
    assert np.abs(step).max() <= (apart[1] - apart[0]) * 1.0001  # no jump; the slope at most 1
    assert np.abs(np.diff(step)).max() < 1e-6  # nor a kink


def test_turned_by_is_the_product_with_the_rotation_of_each_vector():
    rng = np.random.default_rng(7)
    q = unit_rotations(rng.normal(size=(6, 4)))
    v = rng.normal(size=(6, 3)) * [[0.0], [1e-9], [0.05], [1.0], [3.0], [6.0]]  # none, tiny, a tick's turn, large
    turned = turned_by(q, v)
    assert np.allclose(turned, unit_rotations(quat_mul(q, rotation_of(v))), atol=1e-14)
    assert np.allclose(turned[0], q[0]) and np.allclose(np.linalg.norm(turned, axis=1), 1.0)


def test_a_row_times_the_skew_matrix_of_a_vector_is_their_cross_product():
    rng = np.random.default_rng(3)
    a, d = rng.normal(size=(5, 4, 3)), rng.normal(size=(5, 3))
    assert np.allclose(a @ (d[:, SKEW_PARTS] * SKEW_SIGNS), np.cross(a, d[:, None, :]))


def test_clearance_is_read_as_metres_or_null():
    assert BodyValues.read({}).clearance == DEFAULT_CLEARANCE
    assert BodyValues.read({"clearance": 0.03}).clearance == 0.03
    assert BodyValues.read({"clearance": None}).clearance is None
    for wrong in (-0.01, True, "1 cm"):
        with pytest.raises(ValueError, match="clearance"):
            BodyValues.read({"clearance": wrong})


def test_the_chains_turning_a_body_out_are_the_joints_of_its_group_above_it():
    table = joint_table(arm_doc())
    joint = table.humanoid
    body = Body(table, BodyValues.read({"contacts": True}))
    assert body.contact_chains[joint["leftHand"]] == (joint["leftHand"], joint["leftLowerArm"], joint["leftUpperArm"])
    assert body.contact_chains[joint["leftUpperArm"]] == (joint["leftUpperArm"],)  # the shoulder is not in the group
    assert joint["chest"] not in body.contact_chains  # the second group is not turned


def test_with_held_targets_the_solver_contacts_are_the_core_of_the_contact_bodies():
    table = joint_table(arm_doc())
    joint = table.humanoid
    held = Body(table, BodyValues.read({"contacts": True}))
    only_contacts = Body(table, BodyValues.read({"contacts": True, "clearance": None}))
    assert held.held_bodies == {joint["leftHand"], joint["leftLowerArm"]}  # the upper arm is the top of its chain
    for bone in ("leftHand", "leftUpperArm", "chest"):
        radius = float(held.contact_radius[joint[bone]])
        assert f'name="g{joint[bone]}" type="capsule"' in held.mjcf(1.0 / HZ)
        assert f'size="{radius * CONTACT_CORE:.9g}"' in held.mjcf(1.0 / HZ)
        assert f'size="{radius:.9g}"' in only_contacts.mjcf(1.0 / HZ)


def test_held_targets_keep_a_hand_bent_into_the_trunk_out_of_it():
    # without contacts the hand is 3.7 cm in; MuJoCo's contacts push it out only part of the way, the target still in
    assert bend_hand_into_trunk({})[0] > 0.03
    assert bend_hand_into_trunk({"contacts": True, "clearance": None})[0] > 0.005
    assert bend_hand_into_trunk({"contacts": True})[0] == 0.0  # held DEFAULT_CLEARANCE off: not touching


def test_held_targets_turn_no_faster_than_the_targets_and_the_clearance_speed():
    # the forearm swept into the chest over 1 s: the held targets move on smoothly, no jump when the hand reaches it
    *_, given = bend_hand_into_trunk({"contacts": True, "clearance": None}, sweep=1.0)
    *_, held = bend_hand_into_trunk({"contacts": True}, sweep=1.0)

    def most_step(driven: list[np.ndarray]) -> float:
        q = np.array(driven)
        dot = np.abs(np.sum(q[1:] * q[:-1], axis=2)).clip(0.0, 1.0)
        return float((2.0 * np.arccos(dot)).max())

    assert most_step(held) <= most_step(given) + CLEARANCE_SPEED / HZ * 1.01
    assert bend_hand_into_trunk({"contacts": True}, sweep=1.0)[0] < CLEARANCE_BAND


def swing_hand_behind_trunk(values: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """The left upper arm hanging, its lower arm bent level (the hand at the spine's height), the upper arm's target
    twisted about the vertical from -60° (the hand before the spine, held out of it) to -150° (the hand 19 cm behind it)
    over 0.8 s from 1 s, the lower arm sweeping through the trunk on the way; over 4 s: the hand's places each tick, its
    target's at the end, and how deep the arm went in the trunk the most."""
    table = joint_table(arm_doc())
    joint = table.humanoid
    solver = Solver(Body(table, BodyValues.read(values)), HZ)
    measured = Body(table, BodyValues.read({"contacts": True}))
    hand, deepest, aim = [], 0.0, np.zeros(3)
    for k in range(round(4.0 * HZ)):
        share = min(max((k / HZ - 1.0) / 0.8, 0.0), 1.0)
        twist = -60.0 - 90.0 * share * share * (3.0 - 2.0 * share)
        targets = np.zeros((solver.body.size, 4))
        targets[:, 3] = 1.0
        targets[joint["leftUpperArm"]] = quat_mul(np.array([about_y(twist)]), np.array([about_z(-90.0)]))[0]
        targets[joint["leftLowerArm"]] = about_y(-90.0)
        solver.advance(1.0 / HZ, targets, np.zeros((solver.body.size, 3)), 4)
        positions, rotations = solver.frames()
        hand.append(positions[joint["leftHand"]])
        aim = solver.body.frames(targets)[0][joint["leftHand"]]
        if k >= HZ:
            deepest = max(deepest, measured.deepest_contact(positions, rotations)[0])
    return np.array(hand), aim, deepest


def test_a_hand_whose_target_swings_behind_the_trunk_goes_round_its_shoulders_side():
    # the target's way goes through the spine; held out of it, the hand stayed before it (z +8 cm, 27 cm from its
    # target); the shorter way round its back went past the far side, the arm across the chest (x -12 cm), and stayed
    hand, aim, deepest = swing_hand_behind_trunk({"contacts": True})
    assert aim[2] < -0.18  # the target 19 cm behind the spine
    assert np.linalg.norm(hand[-1] - aim) < 0.02
    start = round(HZ)
    assert hand[start:, 0].max() > 0.12 and hand[start:, 0].min() > -0.07  # round the left (the shoulder's) side
    assert deepest < CLEARANCE_BAND


def held_hand_behind_trunk(ticks: np.ndarray) -> np.ndarray:
    """The left hand's held target (the targets of ``swing_hand_behind_trunk`` through ``Clearance``) at each 0.05 s of
    the first 3 s, the world's time cut into ticks ending at ``ticks`` (seconds)."""
    table = joint_table(arm_doc())
    joint = table.humanoid
    solver = Solver(Body(table, BodyValues.read({"contacts": True})), HZ)
    clear = solver.clear
    assert clear is not None
    held, last = [], 0.0
    for now in ticks:
        share = min(max((now - 1.0) / 0.8, 0.0), 1.0)
        twist = -60.0 - 90.0 * share * share * (3.0 - 2.0 * share)
        targets = np.zeros((solver.body.size, 4))
        targets[:, 3] = 1.0
        targets[joint["leftUpperArm"]] = quat_mul(np.array([about_y(twist)]), np.array([about_z(-90.0)]))[0]
        targets[joint["leftLowerArm"]] = about_y(-90.0)
        out = clear.hold(targets, targets, float(now - last), 4)
        last = float(now)
        held.append(solver.body.frames(out)[0][joint["leftHand"]])
    places = np.array(held)
    times = np.arange(0.05, 3.0, 0.05)
    return np.stack([np.interp(times, ticks, places[:, j]) for j in range(3)], axis=1)


def test_held_targets_go_the_same_way_however_the_world_cuts_its_time_into_ticks():
    # stepped at each tick by its time, a hand passing the hips into a motion behind the back went round them in one
    # run of the bundled model's world and stayed on their side in another (ticks of a real-time clock, about 1/43 s)
    # (here, stepped at each tick: 1.8 to 12.5 cm off the hand of ticks of 1/60 s while it swings, one 5.2 cm at the end)
    fixed = held_hand_behind_trunk(np.arange(1, round(3.2 * HZ)) / HZ)
    for seed in (1, 2, 3, 4):
        rng = np.random.default_rng(seed)
        lengths = np.clip(rng.normal(1.0 / 43.0, 0.003, 200), 0.01, 0.035)
        lengths[rng.random(200) < 0.05] *= 2.0  # some ticks twice as long
        ticks = np.cumsum(lengths)
        apart = np.linalg.norm(held_hand_behind_trunk(ticks[ticks < 3.2]) - fixed, axis=1)
        assert apart.max() < 0.015  # 0.8 to 1.2 cm: the targets blended between ticks, read between ticks
        assert apart[-1] < 0.005


def test_a_turn_is_kept_while_its_point_goes_round_for_a_while_and_then_goes_back():
    # a hand caught at the waist's side (the hips below it, the spine and chest beside it, its target behind the hips)
    # went round every tick of a 6 s motion: its kept turns held it there, 1.2 rad, the whole motion
    dt = 1.0 / HZ
    kept_for = np.zeros((2, 1))
    rounding = np.array([[1.0], [0.0]])  # the hand's chain goes round, another joint does not
    kept_over = []
    for _ in range(round(3.0 * HZ)):
        kept, kept_for = kept_while_round(rounding, kept_for, dt)
        kept_over.append(kept[:, 0].copy())
    kept_over = np.array(kept_over)
    whole = round(AROUND_KEEP * HZ)
    assert np.all(kept_over[:whole, 0] == 1.0)  # kept whole for AROUND_KEEP seconds
    assert np.all(np.diff(kept_over[whole:, 0]) <= 0.0)  # then less
    assert np.all(kept_over[round((AROUND_KEEP + CLEARANCE_RELAX) * HZ) + 1:, 0] == 0.0)  # and none, going back
    assert np.all(kept_over[:, 1] == 0.0) and kept_for[1, 0] == 0.0  # a joint not going round is not kept
    assert kept_for[0, 0] == pytest.approx(AROUND_KEEP + CLEARANCE_RELAX)  # counted no further
    for _ in range(round((AROUND_KEEP + CLEARANCE_RELAX) * HZ)):  # not going round, the seconds count down
        kept, kept_for = kept_while_round(np.zeros((2, 1)), kept_for, dt)
        assert np.all(kept == 0.0)
    assert kept_for[0, 0] == pytest.approx(0.0, abs=1e-9)
    kept, _ = kept_while_round(np.array([[0.5], [0.0]]), kept_for, dt)
    assert kept[0, 0] == 0.5  # going round again: kept by its share at once


def test_frames_of_a_pose_carry_the_joints_below_a_turned_one():
    table = joint_table(arm_doc())
    joint = table.humanoid
    body = Body(table, BodyValues.read({}))
    pose = np.tile([0.0, 0.0, 0.0, 1.0], (body.size, 1))
    pose[joint["leftUpperArm"]] = about_z(-90.0)  # the arm hangs down
    positions, rotations = body.frames(pose)
    rest, _ = body.frames()
    assert positions[joint["leftHand"]] == pytest.approx([0.15, 1.45 - 0.47, 0.0])
    assert angle(rotations[joint["leftHand"]]) == pytest.approx(90.0)
    assert positions[joint["chest"]] == pytest.approx(rest[joint["chest"]])


def test_skin_points_are_the_vertices_a_joint_follows_most_in_its_frame_at_rest():
    doc, binary = with_skin(arm_doc(), {4: ring((0.17, 0.38), 0.04)})
    found = skin_points(doc, [binary])
    assert set(found) == {4}
    assert np.abs(found[4] - (ring((0.17, 0.38), 0.04) - ARM_AT[4])).max() < 1e-6



def test_skin_faces_are_the_triangles_a_joint_carries_in_its_frame_at_rest():
    """A triangle is carried by the joint two or three of its corners follow most, else by its first corner's, its
    three corners in that joint's frame at rest, with the joints each corner follows, how much (over their sum) and
    where it is in each of their frames at rest; a mesh drawn as points has none."""
    a, b, c = np.array([0.2, 1.47, 0.03]), np.array([0.6, 1.47, 0.03]), np.array([0.65, 1.42, 0.03])
    for points, carrier in (({4: [a, b], 6: [c]}, 4), ({4: [a], 6: [b, c]}, 6), ({6: [a], 7: [b], 4: [c]}, 6)):
        doc, binary = with_skin(arm_doc(), {n: np.array(p) for n, p in points.items()}, triangles=True)
        found = skin_faces(doc, [binary])
        assert set(found) == {carrier}
        assert np.abs(found[carrier].corners[0] - (np.array([a, b, c]) - ARM_AT[carrier])).max() < 1e-6
        follows = [n for n, p in points.items() for _ in p]
        assert found[carrier].joints[0, :, 0].tolist() == follows  # each its own
        assert found[carrier].weights[0, :, 0].tolist() == [1.0, 1.0, 1.0]
        assert np.abs(found[carrier].places[0, :, 0] - (np.array([a, b, c]) - [ARM_AT[n] for n in follows])).max() < 1e-6
    doc, binary = with_skin(arm_doc(), {4: np.array([a, b, c])}, triangles=True, blend=(0.6, 6, 0.2))
    faces = skin_faces(doc, [binary])[4]
    assert faces.joints[0, :, :2].tolist() == [[4, 6]] * 3
    assert faces.weights[0, :, :2] == pytest.approx(np.array([[0.75, 0.25]] * 3))  # 0.6 and 0.2 over their sum
    assert np.abs(faces.places[0, :, 1] - (np.array([a, b, c]) - ARM_AT[6])).max() < 1e-6  # in the frame of node 6
    doc, binary = with_skin(arm_doc(), {4: np.array([a, b, c])})
    assert skin_faces(doc, [binary]) == {}


def test_a_touch_body_spans_its_skin_where_its_round_ends_cover_it():
    """A tapered tip (hair's) ends a radius short of its farthest vertex, so a line past the drawn tip does not touch
    it; a blunt end (a cylinder's) ends at it; and the end covers the REACH share of the vertices, no further than the
    joint's own tip. The start covers them the same way from the other side: the skin of a twist bone that lies along
    its limb behind the joint is covered where it is, by a body as wide as the limb (not a ball about the joint as wide
    as its farthest vertex), and that of a sleeve's bone that begins down its line begins there."""
    tip = np.array([0.0, 0.1, 0.0])
    turn = 2.0 * np.pi * np.arange(16) / 16
    def rings(radii: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return np.concatenate([np.stack([r * np.sin(turn), np.full(16, y), r * np.cos(turn)], axis=1)
                               for r, y in zip(radii, ys, strict=True)])
    ys = np.linspace(0.0, 0.1, 21)
    for points, short in ((rings(0.03 * (1.0 - ys / 0.1), ys), True), (rings(np.full(21, 0.03), ys), False)):
        base, end, _, thin, radius = fitted_touch_body(points, tip, 0.5)
        assert thin == pytest.approx(1.0) and np.abs(base[[0, 2]]).max() < 1e-9 and np.abs(end[[0, 2]]).max() < 1e-9
        assert 0.0 <= base[1] <= end[1] <= 0.1
        reach = float(points[:, 1].max())
        if short:  # the cone: its round end is about at its point, not a radius past it
            assert end[1] + radius == pytest.approx(reach, abs=0.25 * radius)
            assert end[1] + radius < reach + 0.25 * radius
        else:  # the cylinder: at its vertices' REACH quantile along the line, a radius past the cone's
            assert radius == pytest.approx(0.03)
            assert end[1] == pytest.approx(float(np.quantile(points[:, 1], REACH)), abs=1e-9)
            assert base[1] == pytest.approx(float(np.quantile(points[:, 1], 1.0 - REACH)), abs=1e-9)
        apart = np.linalg.norm(points - np.clip(points[:, 1:2], base[1], end[1]) * np.array([0.0, 1.0, 0.0]), axis=1)
        inside = np.abs(np.linalg.norm(points[:, [0, 2]], axis=1)) <= radius + 1e-9
        assert (apart[inside] <= radius + 1e-9).mean() >= REACH - 0.06  # the ends cover the skin within the radius
    forearm = rings(np.full(15, 0.03), np.linspace(-0.08, -0.01, 15))  # a twist bone's skin, behind it along the limb
    base, end, _, _, radius = fitted_touch_body(forearm, tip, 0.5)
    assert radius == pytest.approx(0.03)  # as wide as the limb
    assert base[1] == pytest.approx(float(np.quantile(forearm[:, 1], 1.0 - REACH)), abs=1e-9)
    assert end[1] == pytest.approx(float(np.quantile(forearm[:, 1], REACH)), abs=1e-9)
    sleeve = rings(np.full(9, 0.02), np.linspace(0.08, 0.16, 9))  # a sleeve's skin, down a longer bone's line
    base, end, _, _, _ = fitted_touch_body(sleeve, np.array([0.0, 0.2, 0.0]), 0.5)
    assert base[1] == pytest.approx(0.08, abs=0.01) and end[1] == pytest.approx(0.16, abs=0.01)
    ball = rings(np.full(3, 0.02), np.full(3, 0.05))  # about one point: a ball there, its two ends met
    base, end, _, _, _ = fitted_touch_body(ball, tip, 0.5)
    assert base.tolist() == end.tolist() and base[1] == pytest.approx(0.05)
    base, end, _, _, _ = fitted_touch_body(forearm, np.zeros(3), 0.04)
    assert base.tolist() == [0.0, 0.0, 0.0] and end.tolist() == [0.0, 0.0, 0.0]  # no line: a ball at the joint


def test_a_touch_body_runs_through_the_middle_of_a_flat_strip_beside_its_bone_and_is_as_flat():
    """A strip of hair 5 cm wide and 1 cm thick that hangs to one side of its bone: the section's middle is midway
    between its sides, it is thinnest across the strip's faces, as thin as the strip, stretched there it is as thick as
    wide, and its body is as wide as the strip; a tube about its bone is round and on it; a head fuller behind its bone
    than before it has its middle behind the bone, so its body reaches the face and not before it."""
    tip = np.array([0.0, 0.1, 0.0])
    grid = np.stack(np.meshgrid(np.linspace(0.01, 0.06, 11), np.linspace(0.0, 0.1, 11), [-0.005, 0.005]),
                    axis=-1).reshape(-1, 3)
    base, across, thin = fitted_section(grid, tip)[:3]
    assert base == pytest.approx([0.035, 0.0, 0.0], abs=1e-9)
    assert abs(float(across[2])) == pytest.approx(1.0, abs=1e-6)  # across the faces
    assert thin == pytest.approx(0.01 / 0.05)
    round_ = section_round(grid, base, across, thin)
    assert np.ptp(round_[:, 2]) == pytest.approx(np.ptp(round_[:, 0]))
    assert fitted_touch_body(grid, tip, 0.5)[4] == pytest.approx(0.025)  # its half width: covered to its edges
    turn = 2.0 * np.pi * np.arange(16) / 16
    def ring(front: float, back: float) -> np.ndarray:  # a section 0.1 m wide, reaching front and back of the bone
        z = np.where(np.cos(turn) > 0, front, back) * np.cos(turn)
        return np.concatenate([np.stack([0.05 * np.sin(turn), np.full(16, y), z], axis=1)
                               for y in np.linspace(0.0, 0.1, 11)])
    base, _, thin = fitted_section(ring(0.05, 0.05), tip)[:3]
    assert np.abs(base).max() < 1e-9 and thin == pytest.approx(1.0, abs=1e-6)
    head = ring(0.04, 0.06)  # 4 cm before the bone, 6 cm behind it
    base, across, thin = fitted_section(head, tip)[:3]
    assert base[2] == pytest.approx(-0.01, abs=1e-3) and thin == pytest.approx(1.0, abs=1e-6)
    radius = fitted_touch_body(head, tip, 0.5)[4]
    assert base[2] + radius == pytest.approx(0.04, abs=1e-3)  # at the face, not before it
    one_face = grid[grid[:, 2] > 0]  # drawn one face thick: as thin as THINNEST
    assert fitted_section(one_face, tip)[2] == pytest.approx(THINNEST)
    assert fitted_section(grid[:2], tip)[2] == 1.0  # too few to have a section: round, on the line
    assert fitted_section(grid, np.zeros(3))[0].tolist() == [0.0, 0.0, 0.0]


def test_contact_bodies_are_fitted_to_the_skin_and_a_hand_covers_its_fingers(tmp_path):
    doc, binary = with_skin(arm_doc(), {4: ring((0.17, 0.38), 0.04), 6: ring((0.62, 0.67), 0.02),
                                        7: ring((0.68, 0.72), 0.01)})
    path = tmp_path / "arm.glb"
    path.write_bytes(glb(doc, binary))
    table = read_joint_table(path)
    joint = table.humanoid
    body = Body(table, BodyValues.read({"contacts": True}))
    assert body.contact_radius[joint["leftUpperArm"]] == pytest.approx(0.04, abs=1e-4)
    hand = joint["leftHand"]
    assert body.contact_radius[hand] < 0.02  # the finger's thinner skin is half of its points
    assert np.linalg.norm(body.contact_tip[hand]) == pytest.approx(0.098, abs=0.003)  # on to the finger's end
    assert np.linalg.norm(body.tip[hand]) == pytest.approx(0.06)  # its mass stays the hand's own
    assert all(joint["leftIndexProximal"] not in pair for pair in body.contact_pairs)  # covered by the hand
    assert body.contact_radius[joint["leftLowerArm"]] == pytest.approx(0.035)  # no skin: its kind's radius

