"""Grabs (``JointGrabs``): a point of a joint's body drawn toward a finger, in the same solver as the joints."""

import math

import numpy as np
import pytest
from test_articulation import HEAD, HZ, SPINE, angle, model_doc, tick, world_of  # noqa: F401  # world_of: a fixture

from nonoha_game_engine.articulation import (
    GRAB_REACH,
    ArticulationSystem,
    Body,
    BodyValues,
    Grabs,
    Solver,
)
from nonoha_game_engine.skeleton import joint_table

POINT = np.array([0.0, 0.1, 0.0])  # 10 cm up the head's body (the head's frame)


def held_point(solver: Solver, joint: int) -> np.ndarray:
    """Where ``POINT`` of ``joint`` is in the model's frame after the last step."""
    positions, rotations = solver.frames()
    x, y, z, w = rotations[joint]
    q = np.array([x, y, z])
    return positions[joint] + POINT + 2.0 * np.cross(q, np.cross(q, POINT) + w * POINT)


def grab_run(way: str, seconds: float, finger: np.ndarray | None, ray=(0.0, 0.0, -1.0),
             solver: Solver | None = None) -> Solver:
    """``seconds`` of ticks of a solver whose head is held at ``POINT`` by a finger at ``finger`` (None: let go)."""
    solver = solver or Solver(Body(joint_table(model_doc()), BodyValues.read({})), HZ)
    n = solver.body.size
    grabs = None if finger is None else Grabs(np.array([HEAD, -1]), np.array([POINT, POINT]),
                                              np.array([finger, finger]), np.array([ray, ray], dtype=np.float64))
    for _ in range(round(seconds * HZ)):
        solver.advance(1.0 / HZ, np.zeros((n, 4)), np.zeros((n, 3)), 4, grabs=grabs, grab=way)
    return solver


@pytest.mark.parametrize("way", ["pull", "spring"])
def test_a_grab_draws_its_point_toward_the_finger_and_the_body_goes_back_when_let_go(way):
    rest = held_point(grab_run(way, 0.5, None), HEAD)
    finger = rest + np.array([0.08, 0.0, 0.0])
    solver = grab_run(way, 1.5, finger)
    assert np.linalg.norm(held_point(solver, HEAD) - finger) < (0.015 if way == "pull" else 0.04)
    assert angle(solver.pose()[SPINE]) > 1.0  # the spine bends to bring the head there: one body
    grab_run(way, 3.0, None, solver=solver)
    assert np.linalg.norm(held_point(solver, HEAD) - rest) < 0.005
    assert solver.resets == 0


def test_a_push_draws_only_into_the_body_along_the_ray():
    rest = held_point(grab_run("push", 0.5, None), HEAD)
    toward_viewer = grab_run("push", 1.0, rest + np.array([0.0, 0.0, 0.08]))  # the viewer looks down -Z
    assert np.linalg.norm(held_point(toward_viewer, HEAD) - rest) < 0.005  # a push does not pull
    into = grab_run("push", 1.0, rest + np.array([0.0, 0.0, -0.08]))
    assert held_point(into, HEAD)[2] < rest[2] - 0.03


def test_a_finger_far_off_draws_as_from_the_reach_and_the_solver_stays_stable():
    rest = held_point(grab_run("pull", 0.5, None), HEAD)
    solver = grab_run("pull", 0.2, rest + np.array([5.0, 0.0, 0.0]))
    assert solver.resets == 0
    assert np.linalg.norm(held_point(solver, HEAD) - rest) < GRAB_REACH + 0.01


def test_the_node_takes_the_grabs_of_the_entity(world_of):  # noqa: F811  # the fixture of test_articulation
    world_id, entry = world_of()
    node = ArticulationSystem("articulation")
    tick(node, world_id, entry)
    world = entry.world
    e = world.create()
    world.add(e, "Articulated", model=0)
    tick(node, world_id, entry, 30)
    row = int(world.indices(e)[0])
    world.add(e, "JointGrabs", joint=[HEAD, -1], point=[POINT.tolist()] * 2, to=[[0.3, 1.6, 0.0]] * 2,
              ray=[[0.0, 0.0, -1.0]] * 2)
    tick(node, world_id, entry, 30)
    assert angle(world.col("JointPose", "rot")[row, SPINE]) > 3.0


def test_the_node_refuses_a_way_of_grabbing_it_does_not_know():
    with pytest.raises(ValueError, match="grab must be one of pull, spring, push"):
        ArticulationSystem("articulation").set_properties({"grab": "drag"})
    assert math.isfinite(GRAB_REACH)
