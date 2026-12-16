"""Test cho CSR core (TV4): from_coo, constructor, get, row_sum.

Chạy từ thư mục gốc repo:  python -m pytest tests/test_csr_core.py -v
"""
import copy
import pickle

import numpy as np
import pytest

from src.core.csr import CSRMatrix

NAN, INF = float("nan"), float("inf")

# Ma trận mẫu chung của nhóm (Week 1, mục 4).
SAMPLE = [(0, 2, 5), (2, 0, 2), (2, 3, 7)]


def sample():
    return CSRMatrix.from_coo(3, 4, SAMPLE)


def csr_lists(A):
    return A.row_ptr.tolist(), A.col_idx.tolist(), A.values.tolist()


def dense_reference(n_rows, n_cols, entries):
    """Dense tham chiếu: cộng dồn từng entry theo thứ tự input."""
    dense = np.zeros((n_rows, n_cols))
    for r, c, v in entries:
        dense[r, c] += v
    return dense


# ---------------------------------------------------------------- from_coo

def test_sample_matrix():
    A = sample()
    assert csr_lists(A) == ([0, 1, 1, 3], [2, 0, 3], [5, 2, 7])
    assert (A.shape, A.nnz) == ((3, 4), 3)
    assert (A.row_ptr.dtype, A.col_idx.dtype, A.values.dtype) == (np.int64, np.int64, np.float64)


# Bảng expected của TV2 (tests/test_cases.md):
# (n_rows, n_cols, entries, row_ptr, col_idx, values, row_sums)
TV2_CASES = {
    "TC02 empty": (4, 5, [], [0, 0, 0, 0, 0], [], [], [0, 0, 0, 0]),
    "TC03 zero rows": (5, 4, [(1, 1, 2), (1, 3, 4), (3, 0, 6)],
                       [0, 0, 2, 2, 3, 3], [1, 3, 0], [2, 4, 6], [0, 6, 0, 6, 0]),
    "TC04 negative": (3, 3, [(0, 0, -1), (0, 2, 2), (1, 1, -3), (2, 0, 4), (2, 2, -5)],
                      [0, 2, 3, 5], [0, 2, 1, 0, 2], [-1, 2, -3, 4, -5], [1, -3, -1]),
    "TC05 duplicates": (3, 3, [(0, 1, 2), (0, 1, 3), (1, 0, 1), (2, 2, 4), (2, 2, -1)],
                        [0, 1, 2, 3], [1, 0, 2], [5, 1, 3], [5, 1, 3]),
    "TC06 zero sum": (3, 3, [(0, 0, 2), (0, 0, -2), (1, 1, 3),
                             (2, 2, 1.5), (2, 2, -1.5), (2, 0, 4)],
                      [0, 0, 1, 2], [1, 0], [3, 4], [0, 3, 4]),
    "TC07 1x1": (1, 1, [(0, 0, 3)], [0, 1], [0], [3], [3]),
    "TC07 5x5": (5, 5, [(3, 1, 7)], [0, 0, 0, 0, 1, 1], [1], [7], [0, 0, 0, 7, 0]),
    "TC08 unsorted": (3, 4, [(2, 3, 7), (0, 2, 5), (2, 0, 2)],
                      [0, 1, 1, 3], [2, 0, 3], [5, 2, 7], [5, 0, 9]),
}


@pytest.mark.parametrize("case", TV2_CASES.values(), ids=TV2_CASES.keys())
def test_tv2_expected_cases(case):
    n_rows, n_cols, entries, row_ptr, col_idx, values, row_sums = case
    A = CSRMatrix.from_coo(n_rows, n_cols, entries)
    assert csr_lists(A) == (row_ptr, col_idx, values)
    assert [A.row_sum(i) for i in range(n_rows)] == row_sums


def test_columns_are_sorted_within_each_row():
    A = CSRMatrix.from_coo(1, 5, [(0, 4, 1), (0, 0, 2), (0, 2, 3)])
    assert A.col_idx.tolist() == [0, 2, 4]


def test_explicit_zero_is_dropped():
    assert CSRMatrix.from_coo(2, 2, [(0, 0, 0), (1, 1, 3)]).nnz == 1


def test_duplicates_are_summed_in_input_order():
    # Cộng số thực không có tính kết hợp, nên thứ tự cộng quyết định kết quả.
    assert CSRMatrix.from_coo(1, 1, [(0, 0, 1e16), (0, 0, 1.0), (0, 0, -1e16)]).nnz == 0
    assert CSRMatrix.from_coo(1, 1, [(0, 0, 1e16), (0, 0, -1e16), (0, 0, 1.0)]).get(0, 0) == 1


def test_accepted_input_forms():
    expected = csr_lists(sample())
    as_floats = [(0.0, 2.0, 5), (2.0, 0.0, 2), (2.0, 3.0, 7)]          # như np.loadtxt trả về
    as_numpy = [(np.int64(r), np.int32(c), np.float64(v)) for r, c, v in SAMPLE]
    for entries in (as_floats, as_numpy, tuple(SAMPLE), iter(SAMPLE), np.array(SAMPLE)):
        assert csr_lists(CSRMatrix.from_coo(3, 4, entries)) == expected
    assert CSRMatrix.from_coo(3, 4, np.empty((0, 3))).nnz == 0


def test_huge_dimensions_do_not_overflow_the_sort_key():
    # 2 x 2^62 ô: khoá row * n_cols + col sẽ tràn int64, phải dùng cách sort dự phòng.
    n_cols = 2**62
    A = CSRMatrix.from_coo(2, n_cols, [(1, n_cols - 1, 1), (0, 5, 2), (1, 0, 3), (0, 5, 1)])
    assert csr_lists(A) == ([0, 1, 3], [5, 0, n_cols - 1], [3, 3, 1])


def test_random_inputs_match_dense_reference():
    rng = np.random.default_rng(42)
    for _ in range(300):
        m, n = (int(x) for x in rng.integers(1, 10, 2))
        count = int(rng.integers(0, 3 * m * n + 1))           # đủ nhiều để có entry trùng
        entries = list(zip(rng.integers(m, size=count).tolist(),
                           rng.integers(n, size=count).tolist(),
                           rng.integers(-3, 4, size=count).tolist()))
        dense = dense_reference(m, n, entries)
        A = CSRMatrix.from_coo(m, n, entries)
        np.testing.assert_array_equal(A.to_dense(), dense)
        assert A.nnz == np.count_nonzero(dense)
        assert [A.row_sum(i) for i in range(m)] == pytest.approx(dense.sum(axis=1).tolist())


def test_large_float_input_is_bit_exact_with_dense_reference():
    # Mảng lớn, nhiều trùng, giá trị khiến thứ tự cộng làm đổi kết quả:
    # bắt lỗi nếu sort không ổn định hoặc cộng không theo thứ tự input.
    rng = np.random.default_rng(11)
    pattern = [1e16, 1.0, -1e16, 3.0, -1.0, 1e16, -1e16, 0.1]
    entries = [(int(rng.integers(4)), int(rng.integers(4)), pattern[k % len(pattern)])
               for k in range(5000)]
    np.testing.assert_array_equal(CSRMatrix.from_coo(4, 4, entries).to_dense(),
                                  dense_reference(4, 4, entries))


# ------------------------------------------------------------ get / row_sum

def test_get_every_cell_of_sample():
    dense = dense_reference(3, 4, SAMPLE)
    A = sample()
    for i in range(3):
        for j in range(4):
            assert A.get(i, j) == dense[i, j]


def test_get_misses_before_between_and_after_stored_columns():
    A = CSRMatrix.from_coo(1, 10, [(0, 2, 1), (0, 5, 2), (0, 8, 3)])
    assert [A.get(0, j) for j in (0, 3, 9)] == [0, 0, 0]
    assert [A.get(0, j) for j in (2, 5, 8)] == [1, 2, 3]


def test_get_and_row_sum_return_python_floats():
    assert type(sample().get(0, 2)) is float
    assert type(sample().row_sum(1)) is float


# ------------------------------------------------------------- input sai

@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (-1, 3), (1.5, 3), ("3", 3), (None, 3),
                                   (True, 3), (3, True)])
def test_invalid_dimensions(shape):
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(*shape, [])


@pytest.mark.parametrize("entry", [(3, 0, 1), (-1, 0, 1), (0, 4, 1), (0, -1, 1),
                                   (0.5, 0, 1), (0, NAN, 1), (0, INF, 1)])  # ngoài ma trận hoặc không nguyên
def test_invalid_entry_index(entry):
    with pytest.raises(IndexError):
        CSRMatrix.from_coo(3, 4, [entry])


@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_non_finite_value(value):
    with pytest.raises(ValueError, match="entry #1: value must be finite"):
        CSRMatrix.from_coo(3, 4, [(0, 0, 1), (1, 1, value)])


@pytest.mark.parametrize("entry", [
    (0, 0), (0, 0, 1, 2), "abc", None, (0, 0, "3"),     # sai dạng
])
def test_malformed_entry(entry):
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(3, 4, [entry])


def test_ragged_entries():
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(3, 4, [(0, 0, 1), (1, 1)])


def test_sum_overflow():
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(1, 1, [(0, 0, 1e308), (0, 0, 1e308)])


@pytest.mark.parametrize("i, j", [(-1, 0), (3, 0), (0, -1), (0, 4), (0.5, 0), (True, 0), (0, True)])
def test_get_invalid_index(i, j):
    with pytest.raises(IndexError):
        sample().get(i, j)


@pytest.mark.parametrize("i", [-1, 3, 1.0, True])
def test_row_sum_invalid_index(i):
    with pytest.raises(IndexError):
        sample().row_sum(i)


# ------------------------------------------------- constructor / invariant

@pytest.mark.parametrize("args", [
    (2, 2, [0, 0], [], []),               # row_ptr thiếu phần tử
    (1, 2, [1, 1], [0], [1]),             # row_ptr[0] khác 0
    (1, 2, [0, 0], [0], [1]),             # row_ptr[-1] khác nnz
    (2, 2, [0, 2, 1], [0], [1]),          # row_ptr giảm
    (1, 2, [0, 1], [0], [1, 2]),          # col_idx và values lệch độ dài
    (1, 2, [0, 1], [2], [1]),             # cột >= n_cols
    (1, 2, [0, 1], [-1], [1]),            # cột âm
    (1, 2, [0, 1], [0.5], [1]),           # cột không nguyên
    (1, 2, [[0, 1]], [0], [1]),           # row_ptr không phải 1 chiều
    (1, 2, [0, 2], [1, 1], [1, 2]),       # cột trùng trong hàng
    (1, 2, [0, 2], [1, 0], [1, 2]),       # cột giảm trong hàng
    (3, 4, [0, 1, 3, 3], [0, 3, 1], [1, 2, 3]),   # cột giảm ở hàng sau
    (1, 2, [0, 1], [0], [0]),             # value bằng 0
    (1, 2, [0, 1], [0], [NAN]),           # value NaN
])
def test_constructor_rejects_broken_invariants(args):
    with pytest.raises(ValueError):
        CSRMatrix(*args)


def test_columns_may_decrease_across_rows():
    A = CSRMatrix(2, 4, [0, 1, 2], [3, 0], [1, 2])   # hàng 0 hết ở cột 3, hàng 1 mở ở cột 0
    assert (A.get(0, 3), A.get(1, 0)) == (1, 2)


def test_arrays_are_copied_and_read_only():
    values = np.array([5.0, 2.0, 7.0])
    A = CSRMatrix(3, 4, [0, 1, 1, 3], [2, 0, 3], values)
    values[0] = 0                         # sửa mảng gốc không ảnh hưởng A
    assert A.get(0, 2) == 5
    with pytest.raises(ValueError):
        A.values[0] = 0


# ----------------------------------------------------- tiện ích cho nhóm

def test_equality_and_repr():
    assert sample() == CSRMatrix.from_coo(3, 4, SAMPLE[::-1])
    assert sample() != CSRMatrix.from_coo(3, 4, SAMPLE[:1])
    assert sample() != "not a matrix"
    assert repr(sample()) == "CSRMatrix(shape=(3, 4), nnz=3)"
    with pytest.raises(TypeError):
        hash(sample())


def test_to_dense_refuses_large_matrices():
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(10_000, 10_000, [(0, 0, 1)]).to_dense()


def test_bool_entries_are_rejected():
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(3, 4, np.array([[True, False, True]]))


@pytest.mark.parametrize("entries", [
    [(True, 0, 1)], [(0, True, 1)], [(0, 0, True)],
    [(0, 0, 1.5), (np.True_, 1, 2)],
])
def test_bool_inside_list_is_rejected(entries):
    with pytest.raises(ValueError):
        CSRMatrix.from_coo(3, 4, entries)


def test_copy_and_pickle_keep_the_matrix():
    A = sample()
    for B in (copy.copy(A), copy.deepcopy(A), pickle.loads(pickle.dumps(A))):
        assert B == A and B is not A
        assert not B.values.flags.writeable
        with pytest.raises(AttributeError):
            B.values = None


def test_matrix_is_immutable():
    A = sample()
    for name in ("n_rows", "row_ptr", "values", "thuoc_tinh_la"):
        with pytest.raises(AttributeError):
            setattr(A, name, 1)
    with pytest.raises(AttributeError):
        del A.values
