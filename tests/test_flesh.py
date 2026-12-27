"""The depth of a person's flesh over the bones, from a model's vertices (``flesh``), and the dents it shapes."""

from __future__ import annotations

import math

import numpy as np
import pytest
import test_touch
from test_articulation import (
    ARM_AT,
    HAIR,
    HEAD,
    arm_doc,
    glb,
    model_doc,
    tick,
    with_skin,
)
from test_articulation import ring as arm_ring
from test_touch import Chain, character, viewer_row

from nonoha_game_engine.articulation import (
    DEFAULT_DENT,
    ArticulationSystem,
    Body,
    BodyValues,
)
from nonoha_game_engine.flesh import (
    CHEEK,
    CHEEK_RADIUS,
    EAR_RADIUS,
    NOSE_RADIUS,
    SCALP,
    SKIN,
    flesh_depths,
    flush_places,
)
from nonoha_game_engine.skeleton import joint_table

world_of = test_touch.world_of  # the fixture: a world whose data folder holds the test model

# an arm along +X in a T pose, palms down: shoulder, upper arm, lower arm, hand, a finger's two bones, and a hair joint
NAMES = ("leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand", "leftIndexProximal", "leftIndexIntermediate")
PLACES = np.array([[0.05, 1.4, 0.0], [0.15, 1.4, 0.0], [0.40, 1.4, 0.0], [0.62, 1.4, 0.0], [0.72, 1.4, 0.0],
                   [0.76, 1.4, 0.0], [0.15, 1.45, 0.0]])
PARENTS = (-1, 0, 1, 2, 3, 4, 0)
SPRING = 6


def ring(x: float, radius: float, thick: float | None = None, count: int = 24) -> np.ndarray:
    """Vertices round the arm's line at ``x``: a circle of ``radius``, or as flat as ``thick`` up and down (Y)."""
    turn = 2.0 * np.pi * np.arange(count) / count
    return np.stack([np.full(count, x), 1.4 + (thick or radius) * np.sin(turn), radius * np.cos(turn)], axis=1)


def arm() -> list[np.ndarray]:
    """Each joint's vertices (model frame): a round arm, a flat hand (1.2 cm up and down, 4 cm across), a finger."""
    upper = np.concatenate([ring(x, 0.035) for x in np.linspace(0.16, 0.39, 12)])
    lower = np.concatenate([ring(x, 0.028) for x in np.linspace(0.41, 0.61, 10)])
    hand = np.concatenate([ring(x, 0.04, 0.012) for x in np.linspace(0.63, 0.71, 6)])
    finger = np.concatenate([ring(x, 0.009) for x in np.linspace(0.725, 0.755, 4)])
    tip = np.concatenate([ring(x, 0.008) for x in np.linspace(0.765, 0.79, 4)])
    shoulder = np.concatenate([ring(x, 0.05) for x in np.linspace(0.06, 0.14, 5)])
    hair = np.array([[0.15, 1.5, -0.02], [0.16, 1.52, -0.02]])
    return [shoulder, upper, lower, hand, finger, tip, hair]


def depth_at(depths: tuple[np.ndarray, ...], placed: list[np.ndarray], joint: int, at) -> float:
    """The depth at the joint's vertex nearest ``at``."""
    return float(depths[joint][np.argmin(np.linalg.norm(placed[joint] - np.asarray(at), axis=1))])


def test_the_flesh_is_thin_over_the_ends_of_bones_and_deep_in_the_middle_of_a_limb():
    placed = arm()
    depths = flesh_depths(placed, PLACES, PARENTS, {name: i for i, name in enumerate(NAMES)}, springs=(SPRING,))
    middle = depth_at(depths, placed, 1, (0.27, 1.4 - 0.035, 0.0))  # under the upper arm, halfway
    elbow = depth_at(depths, placed, 1, (0.39, 1.4, -0.035))  # the back of the elbow
    assert middle > 0.02  # most of the arm's 3.5 cm is flesh: the bone is 0.3 of it
    assert elbow < 0.4 * middle  # a bone's end is wide
    knuckle = depth_at(depths, placed, 4, (0.725, 1.409, 0.0))  # the top of the finger's first knuckle
    assert knuckle < 0.003


def test_the_back_of_a_hand_is_thin_and_its_palm_deep():
    placed = arm()
    depths = flesh_depths(placed, PLACES, PARENTS, {name: i for i, name in enumerate(NAMES)}, springs=(SPRING,))
    back = depth_at(depths, placed, 3, (0.67, 1.412, 0.0))  # palms down: the back is up (+Y)
    palm = depth_at(depths, placed, 3, (0.67, 1.388, 0.0))
    assert back == pytest.approx(SKIN)
    assert palm > back + 0.004


def test_a_spring_and_a_joint_with_no_bone_above_have_no_flesh_depth():
    placed = arm()
    depths = flesh_depths(placed, PLACES, PARENTS, {name: i for i, name in enumerate(NAMES[1:], start=1)},
                          springs=(SPRING,))
    assert np.isinf(depths[SPRING]).all()  # hair: no bone under it
    assert np.isinf(depths[0]).all()  # the shoulder is no humanoid bone here, and none is above it
    assert np.isfinite(depths[1]).all() and (depths[1] >= SKIN).all()


def head_points() -> np.ndarray:
    """A head: a sphere of 10 cm about (0, 1.5, 0), its joint at its bottom (0, 1.4, 0)."""
    rng = np.random.default_rng(3)
    way = rng.normal(size=(2000, 3))
    return np.array([0.0, 1.5, 0.0]) + 0.1 * way / np.linalg.norm(way, axis=1, keepdims=True)


@pytest.mark.parametrize("eyes", [True, False])
def test_the_flesh_over_the_skull_is_thin_and_a_cheek_deep(eyes):
    places = np.array([[0.0, 1.4, 0.0], [0.03, 1.5, 0.07], [-0.03, 1.5, 0.07]])
    humanoid = {"head": 0, **({"leftEye": 1, "rightEye": 2} if eyes else {})}
    points = head_points()
    placed = [points, np.zeros((0, 3)), np.zeros((0, 3))]
    depths = flesh_depths(placed, places, (-1, 0, 0), humanoid)
    height = float(np.quantile(points[:, 1] - 1.4, 0.98))
    forehead = depth_at(depths, placed, 0, (0.0, 1.56, 0.08))
    crown = depth_at(depths, placed, 0, (0.0, 1.6, 0.0))
    cheek = depth_at(depths, placed, 0, (0.045, 1.45, 0.08))
    assert forehead == pytest.approx(SCALP * height) and crown == pytest.approx(SCALP * height)
    assert cheek == pytest.approx(CHEEK * height, rel=0.15)


@pytest.mark.parametrize("eyes", [True, False])
def test_a_face_flushes_on_its_cheeks_below_and_out_from_the_eyes_its_ears_at_their_height_and_its_nose(eyes):
    points = head_points()
    joint = np.array([0.0, 1.4, 0.0])
    eye_at = {"leftEye": np.array([0.03, 1.5, 0.07]), "rightEye": np.array([-0.03, 1.5, 0.07])} if eyes else {}
    places = flush_places(points, joint, eye_at)
    assert [p.name for p in places] == ["cheek", "ear", "cheek", "ear", "nose"]  # the left side (+X) first
    height = float(np.quantile(points[:, 1] - 1.4, 0.98))
    eye_y = 1.5 if eyes else 1.4 + 0.45 * height
    left_cheek, left_ear, right_cheek, right_ear, nose = places
    for cheek, sign in ((left_cheek, 1), (right_cheek, -1)):
        assert sign * cheek.point[0] > 0.02 and cheek.point[2] > 0.05  # out from the middle, on the face's front
        assert cheek.point[1] == pytest.approx(eye_y - 0.17 * height, abs=0.04 * height)  # the front-most near it
        assert cheek.radius == pytest.approx(CHEEK_RADIUS * height)
    for ear, sign in ((left_ear, 1), (right_ear, -1)):
        assert sign * ear.point[0] > 0.08 and abs(ear.point[2]) < 0.04  # the side of the head
        assert eye_y - 0.30 * height < ear.point[1] < eye_y + 0.12 * height
        assert ear.radius == pytest.approx(EAR_RADIUS * height)  # no ear stands out: the side, at most this wide
    assert abs(nose.point[0]) < 0.04 * height and nose.point[2] > 0.09  # the front-most point in the middle
    assert eye_y - 0.30 * height < nose.point[1] < eye_y - 0.05 * height
    assert nose.radius == pytest.approx(NOSE_RADIUS * height)
    assert left_cheek.point[0] == pytest.approx(-right_cheek.point[0], abs=0.01)  # a round head: the same both sides
    assert flush_places(np.zeros((0, 3)), joint, eye_at) == []  # no head vertices: no places


def test_an_ear_flushes_all_over_its_middle_to_its_rim_and_not_the_face_in_front():
    """A round head with an ear on each side: a flap 1.5 cm out from the head, 6 cm high and 4 cm deep, behind the eyes
    and reaching below them (as an ear does). Its place is in the flap's middle and as wide as the flap, so its rim
    flushes with it; the eyes, in front, do not."""
    rng = np.random.default_rng(5)
    flap = np.column_stack([rng.uniform(0.112, 0.118, 400), rng.uniform(1.44, 1.50, 400), rng.uniform(-0.05, -0.01, 400)])
    points = np.concatenate([head_points(), flap, flap * np.array([-1.0, 1.0, 1.0])])
    eye_at = {"leftEye": np.array([0.03, 1.5, 0.07]), "rightEye": np.array([-0.03, 1.5, 0.07])}
    places = {(p.name, p.point[0] > 0): p for p in flush_places(points, np.array([0.0, 1.4, 0.0]), eye_at)}

    def share(place, at: np.ndarray) -> np.ndarray:  # the pale spot's shape a page draws: (1 - s^2)^2
        s = np.linalg.norm(at - place.point, axis=1) / place.radius
        return np.clip(1.0 - s * s, 0.0, 1.0) ** 2

    for sign, on in ((1.0, True), (-1.0, False)):
        ear, own = places[("ear", on)], flap * np.array([sign, 1.0, 1.0])
        assert np.linalg.norm(ear.point - own.mean(axis=0)) < 0.01  # the flap's middle
        assert share(ear, own).mean() > 0.6 and share(ear, own).min() > 0.1  # all over to its rim
        assert share(ear, np.array([[sign * 0.03, 1.5, 0.095]]))[0] == 0.0  # the eye, in front, not
    # the place the ear had before, the outermost vertices' mean with a radius by the head's height, left the flap's
    # lower half white: the flap's lowest point is 5 cm below its top


def test_a_dent_is_as_deep_and_wide_as_the_flesh_under_the_point(world_of, tmp_path):
    """The test model's head as a sphere of skin: a press on the forehead (skull) dents shallow and small."""
    skin = {3: head_points() + np.array([0.0, 0.0, 0.0])}  # node 3: Head
    (tmp_path / "models" / "m.vrm").write_bytes(glb(*with_skin(model_doc(), skin, at={3: (0.0, 1.5, 0.0)})))
    world_id, entry = world_of(touch=["Head"])
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(2)
    world = entry.world
    press = viewer_row(1, (0, 1.585, 1), touch=True, origin=(0, 1.585, 1), direction=(0, 0, -1))  # the brow
    depths = []
    for _ in range(30):
        chain.tick(row=press)
        depths.append(float(world.col("Dents", "depth")[row, 0]))
    assert world.col("Dents", "joint")[row, 0] == HEAD
    # the head's joint is at 1.5 and its vertices reach 1.6: the flesh is SCALP of 0.1 m, 2.5 mm
    flesh = SCALP * float(np.quantile(skin[3][:, 1] - 1.5, 0.98))
    assert world.col("Dents", "radius")[row, 0] == pytest.approx(DEFAULT_DENT["tip"] + flesh, abs=1e-4)
    bone = DEFAULT_DENT["share"] * flesh
    assert max(depths) <= bone + 1e-7  # the flesh stops it: a spring toward it no longer overshoots there
    assert max(depths) > 0.9 * bone  # 12 N would go 7.2 mm: it reaches the bone
    assert not math.isclose(world.col("Dents", "radius")[row, 0], DEFAULT_DENT["radius"])


def body_of(doc: dict) -> Body:
    return Body(joint_table(doc), BodyValues.read({}))


def press_deepest(world_of, tmp_path, doc: dict, skin: dict, at: dict, joint: int, point, force) -> tuple[float, float]:
    """The deepest dent of 40 ticks of a press of ``force`` at ``point`` (the model's frame) on ``joint`` of the model
    ``doc`` skinned with ``skin``, and its radius (``tip`` and the flesh under the point, at most ``radius``)."""
    (tmp_path / "models" / "m.vrm").write_bytes(glb(*with_skin(doc, skin, at=at)))
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    tick(node, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    tick(node, world_id, entry, 30)
    row = int(world.indices(e)[0])
    depths = []
    for _ in range(40):
        world.add(e, "JointForces", joint=[joint, -1, -1, -1], force=[list(force)] + [[0, 0, 0]] * 3,
                  at=[1, 0, 0, 0], point=[list(point)] + [[0, 0, 0]] * 3)
        tick(node, world_id, entry)
        world.clear_commands()
        depths.append(float(world.col("Dents", "depth")[row, 0]))
    assert world.col("Dents", "joint")[row, 0] == joint
    return max(depths), float(world.col("Dents", "radius")[row, 0])


def test_skin_on_a_light_twist_bone_takes_the_press_as_given(world_of, tmp_path):
    """A forearm's twist bone (light: a press of 12 N turns it at most ``max_bend``, so it is scaled to a few
    hundredths of a newton) carrying the forearm's skin: the forearm's bone holds the skin up, so its dent goes to the
    depth 12 N gives (the flesh lets it). Scaled as the twist bone's move is, it was a hundredth of a millimetre."""
    doc = arm_doc()
    doc["nodes"][5]["children"] = [6, 11]  # the lower arm: the hand and a twist bone half way to it
    doc["nodes"] += [{"name": "LowerArmTwist.L", "translation": [0.11, 0, 0], "children": [12]},
                     {"name": "LowerArmTwistTip.L", "translation": [0.05, 0, 0]}]
    doc["skins"][0]["joints"] = list(range(13))
    skin = {4: arm_ring((0.17, 0.38), 0.04), 11: arm_ring((0.42, 0.60), 0.03)}  # the upper arm's and the forearm's
    at = {**ARM_AT, 11: (0.51, 1.45, 0.0)}
    twist = body_of(doc).joint_of["LowerArmTwist.L"]
    deepest, radius = press_deepest(world_of, tmp_path, doc, skin, at, twist, (0.55, 1.48, 0.0), (0.0, -12.0, 0.0))
    flesh = radius - DEFAULT_DENT["tip"]
    assert 0.0 < flesh < DEFAULT_DENT["radius"] - DEFAULT_DENT["tip"] - 1e-6  # a bone is under the forearm's skin
    lets = min(12.0 * DEFAULT_DENT["per_newton"], DEFAULT_DENT["most"], DEFAULT_DENT["share"] * flesh)
    assert deepest > 0.9 * lets  # (a spring: it overshoots a little)


def test_a_strand_of_hair_gives_way_to_a_press(world_of, tmp_path):
    """A strand of hair (a spring: no bone under it) is not held up: its dent is of the newtons that move it."""
    strand = np.stack([np.zeros(6), np.linspace(1.5, 1.6, 6), np.full(6, -0.06)], axis=1)
    skin = {3: head_points(), 4: strand}  # nodes: Head, Hair
    at = {3: (0.0, 1.5, 0.0), 4: (0.0, 1.6, -0.05)}
    deepest, radius = press_deepest(world_of, tmp_path, model_doc(), skin, at, HAIR, (0.0, 1.55, -0.06),
                                    (0.0, 0.0, 12.0))
    assert radius == pytest.approx(DEFAULT_DENT["radius"])  # no bone under it
    assert deepest < 0.001  # 12 N as given would go 7.2 mm into it


def test_a_press_that_slides_onto_thin_flesh_is_no_deeper_than_it_lets(world_of, tmp_path):
    """A press whose dent is deep (it was on deep flesh) goes on over the skull: from the first tick it is at most
    `share` of the skull's flesh deep, and it is sent as pressed however shallow; let go, it comes back unpressed."""
    skin = {3: head_points()}
    (tmp_path / "models" / "m.vrm").write_bytes(glb(*with_skin(model_doc(), skin, at={3: (0.0, 1.5, 0.0)})))
    world_id, entry = world_of(touch=["Head"])
    chain = Chain(world_id, entry)
    chain.tick()
    _, row = character(entry)
    chain.tick(2)
    world = entry.world
    press = viewer_row(1, (0, 1.585, 1), touch=True, origin=(0, 1.585, 1), direction=(0, 0, -1))  # the brow
    chain.tick(row=press)
    bone = DEFAULT_DENT["share"] * SCALP * float(np.quantile(skin[3][:, 1] - 1.5, 0.98))
    world.col("Dents", "depth")[row, 0], world.col("Dents", "speed")[row, 0] = 0.009, 0.05  # deep and sinking
    depths, pressed = [], []
    for _ in range(10):
        chain.tick(row=press)
        depths.append(float(world.col("Dents", "depth")[row, 0]))
        pressed.append(int(world.col("Dents", "pressed")[row, 0]))
    assert max(depths) <= bone + 1e-7
    assert pressed == [1] * 10
    assert bone < 0.002  # a dent this shallow is told from one coming back by `pressed`, not by its depth
    release = viewer_row(1, (0, 1.585, 1))
    chain.tick(row=release)
    assert world.col("Dents", "joint")[row, 0] == HEAD and world.col("Dents", "pressed")[row, 0] == 0  # coming back
