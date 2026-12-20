import math

import numpy as np
import pytest

from cf2zarr import conventions as conv
from cf2zarr.utils import (
    history_entry,
    is_regular,
    json_number,
    jsonable,
    near,
    optimal_chunking,
    plan_slabs,
    split_history,
    zarr_dtype,
)

# optimal_chunking -----------------------------------------------------------

def test_chunking_small_array_is_one_chunk():
    assert optimal_chunking([10, 20, 30]) == [10, 20, 30]


def test_chunking_large_array_near_budget():
    # The even-tiling pass may overshoot the budget somewhat, as in R
    ch = optimal_chunking([10000, 1000, 1000])
    assert 0.5 < math.prod(ch) / (4 * 1024 * 1024) < 1.25


def test_chunking_tiles_evenly():
    ch = optimal_chunking([3000, 3000], chunk_values=1000 * 1000)
    assert ch == [1000, 1000]


def test_chunking_weights_favour_dimension():
    a = optimal_chunking([4000, 4000], [2, 1], chunk_values=10000)
    assert a[0] > a[1]


def test_chunking_length_one_dimension():
    assert optimal_chunking([1, 5000, 5000])[0] == 1


@pytest.mark.parametrize("weights", [[1], [0, 1]])
def test_chunking_bad_weights(weights):
    with pytest.raises(ValueError):
        optimal_chunking([10, 10], weights)


# regularity, tolerance -------------------------------------------------------

def test_is_regular_single_value_is_not_regular():
    assert not is_regular([1.0])


def test_is_regular_equal_steps():
    assert is_regular(np.arange(10) * 0.1)


def test_is_regular_unequal_steps():
    assert not is_regular([0, 1, 3])


def test_is_regular_constant_values():
    assert is_regular([2, 2, 2])


def test_near_relative_tolerance():
    assert near(1e6, 1e6 + 1).all()
    assert not near(1.0, 1.1).any()


# JSON ---------------------------------------------------------------------------

def test_json_number_float32_precision():
    assert json_number(np.float32(0.1), np.float32) == 0.1
    assert json_number(np.float64(np.float32(0.1))) != 0.1


def test_json_number_types():
    assert json_number(np.int16(3)) == 3 and isinstance(json_number(np.int16(3)), int)
    assert json_number(np.bool_(True)) is True
    assert json_number(b"x") == "x"
    assert json_number(np.str_("y")) == "y"


def test_jsonable_nested_and_length_one():
    out = jsonable({"a": np.array([1]), "b": np.array([1.5, 2.5]), "c": (np.int8(1),), "d": np.array(["s"])})
    assert out == {"a": 1, "b": [1.5, 2.5], "c": [1], "d": "s"}


def test_jsonable_non_finite_is_null():
    assert jsonable(np.float64("nan")) is None


def test_zarr_dtype():
    assert zarr_dtype(np.float32) == "float32"
    assert zarr_dtype(np.dtype("<U5")) == "string"


# plan_slabs -----------------------------------------------------------------------

def _cover(lo, hi, chunks, max_bytes):
    seen = np.zeros([h for h in hi], int)
    slabs = list(plan_slabs(lo, hi, chunks, max_bytes))
    for s in slabs:
        seen[s] += 1
    return seen, slabs


def test_plan_slabs_cover_window_once():
    seen, _ = _cover([3, 0], [17, 10], [5, 4], 8 * 40)
    assert (seen[3:17] == 1).all() and (seen[:3] == 0).all()


def test_plan_slabs_on_chunk_boundaries():
    _, slabs = _cover([3, 0], [17, 10], [5, 4], 8 * 20)
    starts = {s[0].start for s in slabs}
    assert starts <= {3, 5, 10, 15}


def test_plan_slabs_grow_to_budget():
    _, small = _cover([0, 0], [20, 20], [5, 5], 8 * 25)
    _, big = _cover([0, 0], [20, 20], [5, 5], 8 * 400)
    assert len(big) == 1 and len(small) == 16


def test_plan_slabs_scalar():
    assert list(plan_slabs([], [], [], 100)) == [()]


# history ---------------------------------------------------------------------------

def test_split_history_iso_oldest_first_is_reversed():
    h = "2020-01-01T00:00:00Z: a\n2021-01-01T00:00:00Z: b"
    assert split_history(h) == ["2021-01-01T00:00:00Z: b", "2020-01-01T00:00:00Z: a"]


def test_split_history_ctime_newest_first_is_kept():
    h = "Tue Jan 02 00:00:00 2024: b\nMon Jan 01 00:00:00 2024: a"
    assert split_history(h) == ["Tue Jan 02 00:00:00 2024: b", "Mon Jan 01 00:00:00 2024: a"]


def test_split_history_semicolon_separator():
    assert len(split_history("2020-01-01 10:00 one; 2020-01-02 10:00 two;")) == 2


def test_split_history_without_stamps_stays_whole():
    assert split_history("made by hand") == ["made by hand"]


def test_history_entry_format():
    e = history_entry("x")
    assert e.endswith("cf2zarr 0.1.0: x") and e[10] == "T"


# conventions ---------------------------------------------------------------------------

def test_register_is_idempotent():
    a = conv.register({}, conv.CS, conv.REF)
    conv.register(a, conv.CS)
    assert [c["name"] for c in a["zarr_conventions"]] == ["cs", "ref"]


def test_ref():
    assert conv.ref("../x") == {"ref": {"node": "../x"}}


def test_jsonable_passes_other_values():
    assert jsonable(None) is None
