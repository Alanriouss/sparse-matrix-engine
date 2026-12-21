"""Kiểm thử ca biên Core (index, from_coo, read-only, invariants) trực tiếp trên CSRMatrix và read_coo()."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import CSRMatrix
from src.io.reader import read_coo
from tests.reference_dense import DenseReference, random_entries_with_duplicates

SAMPLE = [(0, 2, 5), (2, 0, 2), (2, 3, 7)]


def make_sample():
    return CSRMatrix.from_coo(3, 4, SAMPLE)


def assert_csr_invariants(A):
    n_rows, n_cols = A.shape
    ptr, col, val = A.row_ptr.tolist(), A.col_idx.tolist(), A.values.tolist()
    assert (A.row_ptr.dtype, A.col_idx.dtype, A.values.dtype) == (
        np.int64, np.int64, np.float64)
    assert len(ptr) == n_rows + 1
    assert ptr[0] == 0 and ptr[-1] == len(val)
    assert len(col) == len(val)
    assert all(ptr[i] <= ptr[i + 1] for i in range(n_rows))
    for i in range(n_rows):
        cols_in_row = col[ptr[i]:ptr[i + 1]]
        assert all(0 <= c < n_cols for c in cols_in_row)
        assert all(a < b for a, b in zip(cols_in_row, cols_in_row[1:]))
    assert all(math.isfinite(v) and v != 0 for v in val)


''' get / row_sum: chỉ nhận số nguyên thật, từ chối float, bool, None, chuỗi. '''
@pytest.mark.parametrize("j", [0.5, 1.0, np.float64(1.0), float("nan"), float("inf"), None, "1"])
def test_get_non_integer_column_raises_index_error(j):
    A = make_sample()
    with pytest.raises(IndexError):
        A.get(0, j)


def test_get_and_row_sum_accept_numpy_integers():
    A = make_sample()
    assert A.get(np.int64(2), np.uint8(3)) == 7.0
    assert A.row_sum(np.int32(2)) == 9.0


def test_get_and_row_sum_reject_numpy_bool():
    A = make_sample()
    with pytest.raises(IndexError):
        A.get(np.True_, 0)
    with pytest.raises(IndexError):
        A.get(0, np.False_)
    with pytest.raises(IndexError):
        A.row_sum(np.True_)


''' from_coo: nhận float nguyên, giữ chính xác int lớn, chặn giá trị phức/None/tràn số. '''
def test_from_coo_accepts_numpy_integer_dimensions_and_rejects_numpy_bool():
    A = CSRMatrix.from_coo(np.int64(3), np.int32(4), SAMPLE)
    assert A.shape == (3, 4)
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(np.True_, 3, [])


def test_from_coo_float_index_just_below_2_pow_53_is_kept_exactly():
    # Arrange: cột lớn nhất còn biểu diễn chính xác bằng float64
    big = 2**53 - 1
    # Act
    A = CSRMatrix.from_coo(1, 2**53, [(0, float(big), 1.5)])
    # Assert
    assert A.col_idx.tolist() == [big]
    assert A.get(0, big) == 1.5


@pytest.mark.parametrize("col", [2**60, 2**60 + 1])
def test_from_coo_large_python_int_index_is_not_rounded_through_float(col):
    # 2**60 + 1 không biểu diễn được bằng float64: nếu bị ép float sẽ thành 2**60.
    A = CSRMatrix.from_coo(1, 2**61, [(0, col, 1.5)])
    assert A.col_idx.tolist() == [col]


@pytest.mark.parametrize("entry", [(-1.0, 0, 1), (0, -1.0, 1)])
def test_from_coo_negative_integral_float_is_out_of_range(entry):
    with pytest.raises(IndexError):
        CSRMatrix.from_coo(3, 4, [entry])


def test_from_coo_negative_zero_index_is_column_zero():
    A = CSRMatrix.from_coo(2, 2, [(0, -0.0, 2.0)])
    assert A.col_idx.tolist() == [0]
    assert A.get(0, 0) == 2.0


@pytest.mark.parametrize("value", [1 + 2j, None])
def test_from_coo_rejects_complex_and_none_values(value):
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(3, 4, [(0, 0, value)])


def test_from_coo_intermediate_overflow_raises_even_if_true_sum_is_finite():
    # 1e308 + 1e308 = inf, nên (1e308, 1e308, -1e308) vẫn lỗi dù tổng toán học = 1e308.
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(1, 1, [(0, 0, 1e308), (0, 0, 1e308), (0, 0, -1e308)])


''' Read-only: mảng CSR của A và A.T không được ghi đè '''
@pytest.mark.parametrize("which", ["A", "A_T"])
@pytest.mark.parametrize("name", ["row_ptr", "col_idx", "values"])
def test_csr_arrays_are_read_only_for_matrix_and_its_transpose(which, name):
    A = make_sample()
    M = A if which == "A" else A.transpose()
    arr = getattr(M, name)
    assert arr.flags.writeable is False
    with pytest.raises(ValueError):
        arr[0] = arr[0]


''' Invariants: checker độc lập và so ma trận ngẫu nhiên với bản dense '''
def test_invariant_checker_catches_a_broken_matrix():
    broken = SimpleNamespace(
        shape=(1, 3),
        row_ptr=np.array([0, 2], dtype=np.int64),
        col_idx=np.array([1, 1], dtype=np.int64),
        values=np.array([1.0, 2.0], dtype=np.float64),
    )
    with pytest.raises(AssertionError):
        assert_csr_invariants(broken)


@pytest.mark.parametrize("n_rows, n_cols, n_entries, seed", [
    (1, 1, 5, 0),
    (5, 7, 40, 1),
    (10, 3, 60, 2),
    (30, 30, 300, 3),
])
def test_random_from_coo_and_transpose_satisfy_invariants_and_match_dense(
        n_rows, n_cols, n_entries, seed):
    # Arrange: COO có trùng tọa độ, giá trị nguyên nhỏ nên cộng chính xác
    entries = random_entries_with_duplicates(n_rows, n_cols, n_entries, seed)
    ref = DenseReference.from_coo(n_rows, n_cols, entries)
    # Act
    A = CSRMatrix.from_coo(n_rows, n_cols, entries)
    At = A.transpose()
    # Assert
    assert_csr_invariants(A)
    assert_csr_invariants(At)
    for actual, expected in zip((A.row_ptr, A.col_idx, A.values), ref.to_csr_arrays()):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip((At.row_ptr, At.col_idx, At.values),
                                ref.transpose().to_csr_arrays()):
        np.testing.assert_array_equal(actual, expected)


''' 3 cửa vào index: cùng "1.0" nhưng mỗi hàm xử lý khác nhau '''
def _via_read_coo(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("3,3\n1.0,1,5\n")
    read_coo(path)


def _via_from_coo(tmp_path):
    A = CSRMatrix.from_coo(3, 3, [(1.0, 1.0, 5)])
    assert A.get(1, 1) == 5.0


def _via_get(tmp_path):
    CSRMatrix.from_coo(3, 3, [(1, 1, 5)]).get(1.0, 1)


def _via_row_sum(tmp_path):
    CSRMatrix.from_coo(3, 3, [(1, 1, 5)]).row_sum(1.0)


@pytest.mark.parametrize("action, expected", [
    pytest.param(_via_read_coo, ValueError, id="read_coo-chuoi-float-nguyen"),
    pytest.param(_via_from_coo, None, id="from_coo-float-nguyen"),
    pytest.param(_via_get, IndexError, id="get-float-nguyen"),
    pytest.param(_via_row_sum, IndexError, id="row_sum-float-nguyen"),
])
def test_integral_float_index_is_treated_differently_by_each_entry_point(
        tmp_path, action, expected):
    if expected is None:
        action(tmp_path)
    else:
        with pytest.raises(expected):
            action(tmp_path)