"""Kiểm thử lớp CSRMatrix: constructor, 7 invariants, bất biến, get, row_sum, to_dense."""
import copy
import pickle

import numpy as np
import pytest

from src.core import CSRMatrix
from tests.reference_dense import DenseReference

NAN, INF = float("nan"), float("inf")
SAMPLE = [(0, 2, 5), (2, 0, 2), (2, 3, 7)]


def make_sample():
    return CSRMatrix(3, 4, [0, 1, 1, 3], [2, 0, 3], [5.0, 2.0, 7.0])


def test_direct_constructor_properties_and_valid_empty_arrays():
    A = make_sample()
    assert A.shape == (3, 4) and A.nnz == 3
    assert (A.row_ptr.dtype, A.col_idx.dtype, A.values.dtype) == (np.int64, np.int64, np.float64)

    empty_from_lists = CSRMatrix(2, 3, [0, 0, 0], [], [])
    empty_from_arrays = CSRMatrix(
        2, 3, [0, 0, 0], np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    )
    assert empty_from_lists == empty_from_arrays
    assert empty_from_lists.shape == (2, 3) and empty_from_lists.nnz == 0


def test_columns_may_decrease_across_rows():
    # Điều kiện cột tăng nghiêm ngặt chỉ áp dụng trong cùng một hàng.
    A = CSRMatrix(2, 4, [0, 1, 2], [3, 0], [1.0, 2.0])
    assert (A.get(0, 3), A.get(1, 0)) == (1.0, 2.0)


@pytest.mark.parametrize("n_rows, n_cols, row_ptr", [
    (0, 3, [0]),
    (3, 0, [0, 0, 0, 0]),
    (-1, 3, [0]),
    (1.5, 3, [0, 0]),
    ("3", 3, [0, 0, 0, 0]),
    (None, 3, [0]),
    (True, 3, [0, 0]),
    (3, True, [0, 0, 0, 0]),
])
def test_constructor_rejects_invalid_dimensions(n_rows, n_cols, row_ptr):
    with pytest.raises(ValueError):
        CSRMatrix(n_rows, n_cols, row_ptr, [], [])


@pytest.mark.parametrize("args", [
    (2, 2, [0, 0], [], []),                         # len(row_ptr) != n_rows + 1
    (1, 2, [1, 1], [0], [1]),                       # row_ptr[0] != 0
    (1, 2, [0, 0], [0], [1]),                       # row_ptr[-1] != nnz
    (2, 2, [0, 2, 1], [0], [1]),                    # row_ptr giảm
    (1, 2, [0, 1], [0], [1, 2]),                    # col_idx và values lệch độ dài
    (1, 2, [0, 1], [2], [1]),                       # col_idx >= n_cols
    (1, 2, [0, 1], [-1], [1]),                      # col_idx âm
    (1, 2, [0, 1], [0.5], [1]),                     # col_idx không nguyên
    (1, 2, [[0, 1]], [0], [1]),                     # row_ptr không phải 1D
    (1, 2, [0, 2], [1, 1], [1, 2]),                 # cột trùng trong cùng hàng
    (1, 2, [0, 2], [1, 0], [1, 2]),                 # cột giảm trong cùng hàng
    (3, 4, [0, 1, 3, 3], [0, 3, 1], [1, 2, 3]),     # cột giảm ở hàng sau
    (1, 2, [0, 1], [0], [0]),                       # value bằng 0
    (1, 2, [0, 1], [0], [NAN]),                     # value NaN
    (1, 2, [0, 1], [0], [INF]),                     # value inf
])
def test_constructor_rejects_broken_invariants(args):
    with pytest.raises(ValueError):
        CSRMatrix(*args)


@pytest.mark.parametrize("args", [
    (1, 2, [0, True], [0], [1.0]),                                  # bool trộn int trong row_ptr
    (1, 2, [0, 1], [False], [1.0]),                                 # bool trong col_idx
    (1, 2, [0, 1], [0], [True]),                                    # bool trong values
    (1, 2, [0, 2], [0, 1], [1.5, True]),                            # bool trộn float trong values
    (1, 2, [0, 1], [0], np.array([True])),                          # ndarray bool trong values
    (1, 2, [0, 1], [0], ["1.5"]),                                   # chuỗi số trong values
    (1, 2, [0, 1], [0], [1 + 2j]),                                  # số phức trong values
    (1, 2, [0, 1], [0], np.array([1.0], dtype=object)),             # object array trong values
    (1, 2, [0, 1], [0], [object()]),                                # object không phải số
    (1, 2, np.array([0, 2**63], dtype=np.uint64), [0], [1.0]),      # uint64 tràn int64
    (1, 2, [0, 0], np.array([], dtype=bool), []),                   # mảng rỗng sai dtype (col_idx)
    (1, 2, [0, 0], np.array([], dtype=str), []),                    # mảng rỗng sai dtype (col_idx)
    (1, 2, [0, 0], [], np.array([], dtype=bool)),                   # mảng rỗng sai dtype (values)
    (1, 2, [0, 0], [], np.array([], dtype=complex)),                # mảng rỗng sai dtype (values)
    (1, 2, [0, 0], [], np.array([], dtype=object)),                 # mảng rỗng sai dtype (values)
])
def test_constructor_rejects_invalid_dtypes_and_coercions(args):
    with pytest.raises(ValueError):
        CSRMatrix(*args)


def test_arrays_are_copied_and_read_only():
    values = np.array([5.0, 2.0, 7.0])
    A = CSRMatrix(3, 4, [0, 1, 1, 3], [2, 0, 3], values)
    values[0] = 0.0  # sửa mảng nguồn không ảnh hưởng A
    assert A.get(0, 2) == 5.0
    with pytest.raises(ValueError):
        A.values[0] = 0.0


def test_matrix_attributes_are_immutable():
    A = make_sample()
    for name in ("n_rows", "row_ptr", "values", "extra_attr"):
        with pytest.raises(AttributeError):
            setattr(A, name, 1)
    with pytest.raises(AttributeError):
        del A.values


def test_get_every_cell_boundaries_and_empty_matrix():
    A = make_sample()
    ref = DenseReference.from_coo(3, 4, SAMPLE)
    for i in range(3):
        for j in range(4):
            assert A.get(i, j) == ref.get(i, j)

    # Kiểm tra binary search miss trước, giữa và sau các cột đã lưu
    B = CSRMatrix(1, 10, [0, 3], [2, 5, 8], [1.0, 2.0, 3.0])
    assert [B.get(0, j) for j in (0, 3, 9)] == [0.0, 0.0, 0.0]
    assert [B.get(0, j) for j in (2, 5, 8)] == [1.0, 2.0, 3.0]

    # Empty matrix trả 0.0 ở mọi tọa độ hợp lệ
    empty = CSRMatrix(4, 5, [0, 0, 0, 0, 0], [], [])
    assert empty.get(0, 0) == 0.0 and empty.get(3, 4) == 0.0


def test_row_sum_basic_empty_and_cancelling_rows():
    A = make_sample()
    assert [A.row_sum(i) for i in range(3)] == [5.0, 0.0, 9.0]

    empty = CSRMatrix(4, 5, [0, 0, 0, 0, 0], [], [])
    assert [empty.row_sum(i) for i in range(4)] == [0.0, 0.0, 0.0, 0.0]

    cancelling = CSRMatrix(1, 2, [0, 2], [0, 1], [3.5, -3.5])
    assert cancelling.row_sum(0) == 0.0


@pytest.mark.parametrize("row", [
    [1e308, 1e308],            # tổng vượt mức lớn nhất: inf
    [-1e308, -1e308],          # -inf
    [1e308, 1e308, -1e308],    # tràn giữa chừng, dù tổng thật vẫn hữu hạn
])
def test_row_sum_rejects_arithmetic_overflow(row):
    A = CSRMatrix.from_coo(2, 3, [(1, j, value) for j, value in enumerate(row)])
    with pytest.raises(ValueError, match="row_sum overflow at row 1"):
        A.row_sum(1)
    assert A.row_sum(0) == 0.0  # hàng khác vẫn dùng bình thường


def test_get_and_row_sum_return_python_floats():
    A = make_sample()
    assert type(A.get(0, 2)) is float
    assert type(A.get(0, 0)) is float
    assert type(A.row_sum(1)) is float


@pytest.mark.parametrize("i, j", [
    (-1, 0), (3, 0), (0, -1), (0, 4), (0.5, 0), (1.0, 0), (True, 0), (0, True),
])
def test_get_invalid_index_raises_index_error(i, j):
    with pytest.raises(IndexError):
        make_sample().get(i, j)


@pytest.mark.parametrize("i", [-1, 3, 1.0, True])
def test_row_sum_invalid_index_raises_index_error(i):
    with pytest.raises(IndexError):
        make_sample().row_sum(i)


def test_to_dense_small_empty_and_size_limit():
    A = make_sample()
    ref = DenseReference.from_coo(3, 4, SAMPLE)
    np.testing.assert_array_equal(A.to_dense(), ref.to_array())

    empty = CSRMatrix(4, 5, [0, 0, 0, 0, 0], [], [])
    np.testing.assert_array_equal(empty.to_dense(), np.zeros((4, 5), dtype=np.float64))

    with pytest.raises(ValueError):
        CSRMatrix.from_coo(10_000, 10_000, [(0, 0, 1)]).to_dense()


def test_equality_repr_and_unhashable():
    A = make_sample()
    assert A == CSRMatrix.from_coo(3, 4, SAMPLE[::-1])
    assert A != CSRMatrix.from_coo(3, 4, SAMPLE[:1])
    assert A != "not a matrix"
    assert repr(A) == "CSRMatrix(shape=(3, 4), nnz=3)"
    with pytest.raises(TypeError):
        hash(A)


def test_copy_deepcopy_and_pickle_preserve_immutability():
    A = make_sample()
    for B in (copy.copy(A), copy.deepcopy(A), pickle.loads(pickle.dumps(A))):
        assert B == A and B is not A
        assert not B.values.flags.writeable
        with pytest.raises(AttributeError):
            B.values = None
