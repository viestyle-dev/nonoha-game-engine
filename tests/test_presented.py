"""Presented: what a renderer says it has shown, met with the times of the world's ticks (presented.py)."""

import math

import numpy as np

import nonoha_game_engine
from nonoha_game_engine.presented import PresentedNode

from chain import make_chain


def chain_with_presented():
    chain = make_chain()
    node = PresentedNode("Presented")
    chain.graph.add_node(node)
    chain.graph.connect_nodes("Delivery", "step", "Presented", "step")
    answers = []
    node.outputs["presented"].subscribe(1, lambda values: answers.append([np.array(v) for v in values]))
    clock = [100.0]
    chain.world._clock = lambda: clock[0]
    chain.world._perf = node._perf = lambda: clock[0]

    def tick(n=1, dt=1 / 60):
        for _ in range(n):
            clock[0] += dt
            chain.world.inputs["tick"].dispatch([np.array([True])])

    def say(*rows, at=0.0):
        node.inputs["presented"].dispatch([np.array([r[:3] for r in rows], np.uint32), np.array([r[3] for r in rows], np.float64)])

    return chain, node, answers, clock, tick, say


def test_the_node_is_registered_and_keeps_the_ports_of_a_system():
    registered = {}

    class Registry:
        def register_node(self, name, cls):
            registered[name] = cls

    nonoha_game_engine.register_nodes(Registry())
    assert registered["Presented"] is PresentedNode
    node = PresentedNode("p")
    assert [n for n in node.inputs if not n.startswith("@")] == ["step", "presented"]  # beside the properties' ports
    assert list(node.outputs) == ["step", "presented"]


def test_a_presented_tick_comes_back_with_its_now_its_age_and_how_far_the_world_is_ahead():
    chain, node, answers, clock, tick, say = chain_with_presented()
    try:
        tick(10)  # now of tick k is (k - 1) / 60
        clock[0] += 0.004  # the renderer says tick 8, 4 ms after tick 10 began
        say((chain.world.epoch, 8, 1, 7.25))
        (head, times), = answers
        assert head.dtype == np.uint32 and head.tolist() == [[chain.world.epoch, 8, 1, 2]]
        renderer, now_of_tick, age, world_now = times[0]
        assert renderer == 7.25 and math.isclose(now_of_tick, 7 / 60)
        assert math.isclose(age, 2 / 60 + 0.004) and math.isclose(world_now, 9 / 60 + 0.004)
        assert (node.received, node.passed_over, node.unknown) == (1, 1, 0)
        # a batch is read row by row, and answered as one batch
        say((chain.world.epoch, 9, 0, 7.3), (chain.world.epoch, 10, 0, 7.4))
        assert answers[1][0][:, 1].tolist() == [9, 10] and answers[1][0][:, 3].tolist() == [1, 0]
        assert (node.received, node.passed_over) == (3, 1)
    finally:
        chain.close()


def test_a_tick_that_is_not_kept_or_of_another_run_gives_nan_and_is_counted():
    chain, node, answers, clock, tick, say = chain_with_presented()
    try:
        node.set_properties({"keep": 4})
        tick(10)
        say((chain.world.epoch, 3, 0, 1.0))  # older than the 4 kept
        say((chain.world.epoch ^ 1, 10, 0, 1.0))  # another run of the world
        say((chain.world.epoch, 7, 0, 1.0))  # the oldest kept
        old, other, kept = (a for a in answers)
        assert math.isnan(old[1][0, 1]) and math.isnan(old[1][0, 2]) and old[0][0, 3] == 7 and not math.isnan(old[1][0, 3])
        assert math.isnan(other[1][0, 1]) and math.isnan(other[1][0, 3]) and other[0][0, 3] == 0
        assert math.isclose(kept[1][0, 1], 6 / 60) and node.unknown == 2
        for bad in (0, 65536):
            try:
                node.set_properties({"keep": bad})
            except ValueError as e:
                assert str(e) == "keep must be 1..65535"
            else:
                raise AssertionError("no error")
        assert node.properties["keep"] == 4
    finally:
        chain.close()
