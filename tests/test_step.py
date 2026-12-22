import numpy as np
import pytest

from nonoha_core.data_type import data_type_to_numpy_dtype, name_to_port_value_type
from nonoha_core.port import StaticTypeInputPort, StaticTypeOutputPort, port_values_to_bytes

from nonoha_game_engine import step
from nonoha_game_engine.step import NO_STEP, PHASE_LATE, PHASE_PUBLISH, PHASE_UPDATE, Step, make_step, read_step


def test_the_form_is_the_numbers_first_then_the_times_one_row_each():
    assert step.STEP_TYPES == ("u32[4]", "f64[2]")  # the numbers first: an edge of one value carries the first value
    values = make_step(7, 0x89ABCDEF, 3, PHASE_UPDATE, 1.5, 0.25)
    assert len(values) == len(step.STEP_TYPES)
    for value, name in zip(values, step.STEP_TYPES):
        t = name_to_port_value_type(name)
        assert value.dtype == data_type_to_numpy_dtype(t.data_type)
        assert value.shape == (1, *t.shape)  # the batch is the first axis
    assert values[0].tolist() == [[7, 0x89ABCDEF, 3, 1]] and values[1].tolist() == [[1.5, 0.25]]
    types = [name_to_port_value_type(n) for n in step.STEP_TYPES]
    wire = bytes(port_values_to_bytes(values, types, bytearray()))  # the engine's own encoding takes it
    assert wire[0] == 2 and len(wire) == 1 + 2 * (1 + 1 + 2 + 4 + 16)  # count; per value: type, ndim, dim, length, 16 bytes


def test_the_phases_are_1_2_3_and_0_is_none():
    assert (PHASE_UPDATE, PHASE_LATE, PHASE_PUBLISH) == (1, 2, 3) and step.PHASES == (1, 2, 3)
    assert NO_STEP.phase == 0 and NO_STEP.world_id == 0
    for phase in (0, 4, -1):
        with pytest.raises(ValueError):
            make_step(1, 1, 1, phase, 0.0, 0.0)


def test_what_is_made_is_read_back_the_same():
    for phase in step.PHASES:
        made = Step(0xFFFFFFFF, 0xFFFFFFFF, 123456, phase, 1234.000001, 1 / 30)
        got = read_step(make_step(*made))
        assert got == made
        assert all(type(v) is int for v in got[:4]) and all(type(v) is float for v in got[4:])
    # the tick goes round at 2**32 (the other numbers are given within a u32 by their makers)
    assert read_step(make_step(1, 1, 2**32 + 5, PHASE_LATE, 0.0, 0.0)).tick == 5


def test_a_step_goes_through_ports_of_the_declared_types():
    types = [name_to_port_value_type(n) for n in step.STEP_TYPES]
    out, into = StaticTypeOutputPort("step", types), StaticTypeInputPort("step", types)
    got = []
    into.subscribe(1, lambda values: got.append(read_step(values)))
    out.subscribe(1, into.dispatch)
    out.dispatch(make_step(2, 9, 1, PHASE_PUBLISH, 0.5, 0.5))
    assert got == [Step(2, 9, 1, PHASE_PUBLISH, 0.5, 0.5)]
    assert read_step(out.current_values) == got[0]


def test_values_that_hold_no_step_read_as_none():
    empty = [np.zeros((0, 4), dtype=np.uint32), np.zeros((0, 2), dtype=np.float64)]
    assert read_step(empty) == NO_STEP and read_step([]) == NO_STEP
    assert read_step([np.zeros((1, 4), dtype=np.uint32)]) == NO_STEP  # the times are missing
    zeros = [np.zeros((1, 4), dtype=np.uint32), np.zeros((1, 2), dtype=np.float64)]
    assert read_step(zeros).phase == 0  # a value never set is not a phase
    # a phase this module does not name is given as it is (the reader passes it over)
    odd = make_step(1, 1, 1, PHASE_UPDATE, 0.0, 0.0)
    odd[0][0, 3] = 9
    assert read_step(odd).phase == 9
