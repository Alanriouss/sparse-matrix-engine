"""Kiểm thử chuyển đổi COO -> CSR trực tiếp trên coo_to_csr_arrays()."""
import numpy as np
import pytest

from src.core.conversion import coo_to_csr_arrays
from tests.reference_dense import DenseReference

NAN, INF = float("nan"), float("inf")
SAMPLE = [(0, 2, 5), (2, 0, 2), (2, 3, 7)]


def arrays_as_lists(arrays):
    row_ptr, col_idx, values = arrays
    return row_ptr.tolist(), col_idx.tolist(), values.tolist()


def test_sample_matrix_conversion():
    row_ptr, col_idx, values = coo_to_csr_arrays(3, 4, SAMPLE)
    assert (row_ptr.tolist(), col_idx.tolist(), values.tolist()) == (
        [0, 1, 1, 3],
        [2, 0, 3],
        [5.0, 2.0, 7.0],
    )
    assert row_ptr.shape == (4,) and col_idx.shape == (3,) and values.shape == (3,)
    assert (row_ptr.dtype, col_idx.dtype, values.dtype) == (np.int64, np.int64, np.float64)


CANONICAL_CASES = {
    "empty 4x5": (4, 5, [], [0, 0, 0, 0, 0], [], []),
    "zero rows 5x4": (
        5, 4, [(1, 1, 2), (1, 3, 4), (3, 0, 6)],
        [0, 0, 2, 2, 3, 3], [1, 3, 0], [2.0, 4.0, 6.0],
    ),
    "negative values 3x3": (
        3, 3, [(0, 0, -1), (0, 2, 2), (1, 1, -3), (2, 0, 4), (2, 2, -5)],
        [0, 2, 3, 5], [0, 2, 1, 0, 2], [-1.0, 2.0, -3.0, 4.0, -5.0],
    ),
    "duplicates added 3x3": (
        3, 3, [(0, 1, 2), (0, 1, 3), (1, 0, 1), (2, 2, 4), (2, 2, -1)],
        [0, 1, 2, 3], [1, 0, 2], [5.0, 1.0, 3.0],
    ),
    "duplicates cancel to zero 3x3": (
        3, 3, [(0, 0, 2), (0, 0, -2), (1, 1, 3), (2, 2, 1.5), (2, 2, -1.5), (2, 0, 4)],
        [0, 0, 1, 2], [1, 0], [3.0, 4.0],
    ),
    "single nonzero 1x1": (1, 1, [(0, 0, 3)], [0, 1], [0], [3.0]),
    "single nonzero 5x5": (5, 5, [(3, 1, 7)], [0, 0, 0, 0, 1, 1], [1], [7.0]),
    "unsorted 3x4": (
        3, 4, [(2, 3, 7), (0, 2, 5), (2, 0, 2)],
        [0, 1, 1, 3], [2, 0, 3], [5.0, 2.0, 7.0],
    ),
}


@pytest.mark.parametrize("case", CANONICAL_CASES.values(), ids=CANONICAL_CASES.keys())
def test_canonical_conversion_cases(case):
    n_rows, n_cols, entries, exp_ptr, exp_col, exp_val = case
    row_ptr, col_idx, values = coo_to_csr_arrays(n_rows, n_cols, entries)
    assert (row_ptr.tolist(), col_idx.tolist(), values.tolist()) == (exp_ptr, exp_col, exp_val)
    assert (row_ptr.dtype, col_idx.dtype, values.dtype) == (np.int64, np.int64, np.float64)


def test_columns_are_sorted_within_each_row():
    _, col_idx, values = coo_to_csr_arrays(1, 5, [(0, 4, 1), (0, 0, 2), (0, 2, 3)])
    assert col_idx.tolist() == [0, 2, 4]
    assert values.tolist() == [2.0, 3.0, 1.0]


def test_explicit_zero_and_negative_zero_are_dropped():
    row_ptr, col_idx, values = coo_to_csr_arrays(
        2, 2, [(0, 0, 0.0), (0, 1, -0.0), (1, 1, 3.0)]
    )
    assert (row_ptr.tolist(), col_idx.tolist(), values.tolist()) == ([0, 0, 1], [1], [3.0])


def test_duplicates_are_summed_in_input_order():
    # Cộng số thực không có tính kết hợp, nên thứ tự xuất hiện quyết định kết quả.
    _, col_a, val_a = coo_to_csr_arrays(1, 1, [(0, 0, 1e16), (0, 0, 1.0), (0, 0, -1e16)])
    assert col_a.size == 0 and val_a.size == 0

    _, col_b, val_b = coo_to_csr_arrays(1, 1, [(0, 0, 1e16), (0, 0, -1e16), (0, 0, 1.0)])
    assert col_b.tolist() == [0] and val_b.tolist() == [1.0]


def test_large_float_input_is_bit_exact_with_dense_reference():
    # Kiểm tra stable sort + cộng dồn theo đúng thứ tự input khớp từng bit với DenseReference.
    rng = np.random.default_rng(11)
    pattern = [1e16, 1.0, -1e16, 3.0, -1.0, 1e16, -1e16, 0.1]
    entries = [
        (int(rng.integers(4)), int(rng.integers(4)), pattern[k % len(pattern)])
        for k in range(5000)
    ]
    actual = coo_to_csr_arrays(4, 4, entries)
    expected = DenseReference.from_coo(4, 4, entries).to_csr_arrays()
    for arr_actual, arr_expected in zip(actual, expected):
        np.testing.assert_array_equal(arr_actual, arr_expected)


def test_accepted_input_forms():
    expected = ([0, 1, 1, 3], [2, 0, 3], [5.0, 2.0, 7.0])
    as_floats = [(0.0, 2.0, 5), (2.0, 0.0, 2), (2.0, 3.0, 7)]
    as_numpy = [(np.int64(r), np.int32(c), np.float64(v)) for r, c, v in SAMPLE]
    for entries in (as_floats, as_numpy, tuple(SAMPLE), iter(SAMPLE), np.array(SAMPLE)):
        assert arrays_as_lists(coo_to_csr_arrays(3, 4, entries)) == expected

    for empty_entries in ([], (), iter([]), np.empty((0, 3))):
        row_ptr, col_idx, values = coo_to_csr_arrays(3, 4, empty_entries)
        assert row_ptr.tolist() == [0, 0, 0, 0]
        assert col_idx.size == 0 and values.size == 0
        assert (row_ptr.dtype, col_idx.dtype, values.dtype) == (np.int64, np.int64, np.float64)


def test_huge_dimensions_do_not_overflow_sort_key():
    # 2 x 2^62 ô: khóa row * n_cols + col vượt int64, phải dùng nhánh np.lexsort.
    n_cols = 2**62
    entries = [(1, n_cols - 1, 1), (0, 5, 2), (1, 0, 3), (0, 5, 1)]
    assert arrays_as_lists(coo_to_csr_arrays(2, n_cols, entries)) == (
        [0, 1, 3],
        [5, 0, n_cols - 1],
        [3.0, 3.0, 1.0],
    )


@pytest.mark.parametrize("shape", [
    (0, 3), (3, 0), (-1, 3), (1.5, 3), ("3", 3), (None, 3), (True, 3), (3, True),
])
def test_invalid_dimensions_raise_value_error(shape):
    with pytest.raises(ValueError):
        coo_to_csr_arrays(*shape, [])


@pytest.mark.parametrize("entry", [(3, 0, 1), (-1, 0, 1), (0, 4, 1), (0, -1, 1)])
def test_out_of_bounds_integer_coordinates_raise_index_error(entry):
    with pytest.raises(IndexError):
        coo_to_csr_arrays(3, 4, [entry])


@pytest.mark.parametrize("entry", [
    (0.5, 0, 1),
    (1.5, 0, 1.0),
    (0, NAN, 1),
    (0, INF, 1),
    (float(2**53), 0, 1.0),
])
def test_non_integer_or_imprecise_float_indices_raise_value_error(entry):
    with pytest.raises(ValueError):
        coo_to_csr_arrays(3, 4, [entry])


@pytest.mark.parametrize("entries", [
    [()],
    [(), ()],
    np.empty((0, 4)),
    np.empty((2, 0, 3)),
])
def test_malformed_empty_inputs_raise_value_error(entries):
    with pytest.raises(ValueError):
        coo_to_csr_arrays(3, 4, entries)


def test_uint64_and_oversized_python_int_coordinates():
    big_u64 = np.array([[2**63, 0, 1]], dtype=np.uint64)
    with pytest.raises(IndexError, match=str(2**63)):
        coo_to_csr_arrays(3, 4, big_u64)

    for bad_row in (2**63, 2**100, -(2**100)):
        with pytest.raises(IndexError, match=str(bad_row)):
            coo_to_csr_arrays(3, 4, [(bad_row, 0, 1)])
        with pytest.raises(IndexError, match=str(bad_row)):
            coo_to_csr_arrays(3, 4, [(bad_row, 0, 1.0)])

    oversized_gen = ((2**100, 0, 1) for _ in range(1))
    with pytest.raises(IndexError, match=str(2**100)):
        coo_to_csr_arrays(3, 4, oversized_gen)

    with pytest.raises(ValueError):
        coo_to_csr_arrays(3, 4, np.array([[0, 0, 1]], dtype=object))


@pytest.mark.parametrize("value", [NAN, INF, -INF, 2**2000])
def test_non_finite_or_overflowing_values_raise_value_error(value):
    with pytest.raises(ValueError, match="entry #1: value must be finite"):
        coo_to_csr_arrays(3, 4, [(0, 0, 1), (1, 1, value)])


@pytest.mark.parametrize("entries", [
    [(0, 0)],
    [(0, 0, 1, 2)],
    ["abc"],
    [None],
    [(0, 0, "3")],
    [(0, 0, 1), (1, 1)],
])
def test_malformed_and_ragged_entries_raise_value_error(entries):
    with pytest.raises(ValueError):
        coo_to_csr_arrays(3, 4, entries)


def test_duplicate_sum_overflow_raises_value_error():
    with pytest.raises(ValueError):
        coo_to_csr_arrays(1, 1, [(0, 0, 1e308), (0, 0, 1e308)])


@pytest.mark.parametrize("entries", [
    np.array([[True, False, True]]),
    [(True, 0, 1)],
    [(0, True, 1)],
    [(0, 0, True)],
    [(0, 0, 1.5), (np.True_, 1, 2)],
])
def test_bool_entries_raise_value_error(entries):
    with pytest.raises(ValueError):
        coo_to_csr_arrays(3, 4, entries)
