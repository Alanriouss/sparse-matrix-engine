"""Kiểm thử các phép toán lõi của TV5 trên CSRMatrix: matvec() và transpose()."""
import numpy as np
import pytest

from src.core import CSRMatrix
from tests.reference_dense import ATOL, RTOL, DenseReference, random_entries

NAN, INF = float("nan"), float("inf")
SAMPLE = [(0, 2, 5), (2, 0, 2), (2, 3, 7)]

OPERATION_CASES = {
    "shared sample 3x4": (3, 4, SAMPLE, [1.0, 2.0, 3.0, 4.0]),
    "empty 4x5": (4, 5, [], [1.0, 2.0, 3.0, 4.0, 5.0]),
    "zero rows & empty col 5x4": (
        5, 4, [(1, 1, 2), (1, 3, 4), (3, 0, 6)], [1.0, 2.0, 3.0, 4.0],
    ),
    "negative values 3x3": (
        3, 3, [(0, 0, -1), (0, 2, 2), (1, 1, -3), (2, 0, 4), (2, 2, -5)], [1.0, 2.0, 3.0],
    ),
    "single nonzero 1x1": (1, 1, [(0, 0, 3)], [2.0]),
    "empty 1x1": (1, 1, [], [2.0]),
    "rectangular 1x5": (1, 5, [(0, 0, 2.0), (0, 4, -3.0)], [1.0, 2.0, 3.0, 4.0, 5.0]),
    "rectangular 5x1": (5, 1, [(0, 0, 2.0), (3, 0, -4.0)], [2.5]),
}


@pytest.mark.parametrize("case", OPERATION_CASES.values(), ids=OPERATION_CASES.keys())
def test_matvec_matches_dense_reference(case):
    n_rows, n_cols, entries, x = case
    A = CSRMatrix.from_coo(n_rows, n_cols, entries)
    ref = DenseReference.from_coo(n_rows, n_cols, entries)

    y = A.matvec(x)
    assert isinstance(y, np.ndarray) and y.ndim == 1
    assert y.dtype == np.float64 and y.shape == (n_rows,)
    np.testing.assert_allclose(y, ref.matvec(x), rtol=RTOL, atol=ATOL)


def test_matvec_accepts_int_sequences_and_cancels_to_zero():
    A = CSRMatrix.from_coo(3, 4, SAMPLE)
    for x in ([1, 2, 3, 4], (1, 2, 3, 4), np.array([1, 2, 3, 4], dtype=np.int64)):
        y = A.matvec(x)
        assert y.dtype == np.float64
        np.testing.assert_allclose(y, [15.0, 0.0, 30.0], rtol=RTOL, atol=ATOL)

    # Hàng khác rỗng nhưng tích vô hướng triệt tiêu về 0.0
    B = CSRMatrix.from_coo(1, 2, [(0, 0, 2.0), (0, 1, -2.0)])
    np.testing.assert_allclose(B.matvec([1.5, 1.5]), [0.0], rtol=RTOL, atol=ATOL)


def test_matvec_preserves_input_vector_and_matrix():
    A = CSRMatrix.from_coo(3, 4, SAMPLE)
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    x_before = x.copy()
    ptr_before, col_before, val_before = A.row_ptr.copy(), A.col_idx.copy(), A.values.copy()

    _ = A.matvec(x)

    np.testing.assert_array_equal(x, x_before)
    np.testing.assert_array_equal(A.row_ptr, ptr_before)
    np.testing.assert_array_equal(A.col_idx, col_before)
    np.testing.assert_array_equal(A.values, val_before)
    assert not A.values.flags.writeable


@pytest.mark.parametrize("bad_x", [
    [],                                            # sai độ dài (0 != 4)
    [1.0, 2.0, 3.0],                               # sai độ dài (3 != 4)
    [1.0, 2.0, 3.0, 4.0, 5.0],                     # sai độ dài (5 != 4)
    [[1.0, 2.0, 3.0, 4.0]],                        # 2D
    1.0,                                           # 0D scalar
    None,                                          # None
    [True, 2.0, 3.0, 4.0],                         # bool trộn float
    np.array([True, False, True, False]),          # ndarray bool
    ["1", "2", "3", "4"],                          # chuỗi số
    [1 + 2j, 0, 0, 0],                             # số phức
    np.array([1.0, 2.0, 3.0, 4.0], dtype=object),  # object array
    [1.0, NAN, 3.0, 4.0],                          # NaN
    [1.0, INF, 3.0, 4.0],                          # +inf
    [1.0, -INF, 3.0, 4.0],                         # -inf
])
def test_matvec_rejects_invalid_vectors(bad_x):
    A = CSRMatrix.from_coo(3, 4, SAMPLE)
    with pytest.raises(ValueError):
        A.matvec(bad_x)


def test_matvec_rejects_arithmetic_overflow():
    A_mul = CSRMatrix.from_coo(1, 1, [(0, 0, 1e308)])
    with pytest.raises(ValueError):
        A_mul.matvec([10.0])

    A_add = CSRMatrix.from_coo(1, 2, [(0, 0, 1e308), (0, 1, 1e308)])
    with pytest.raises(ValueError):
        A_add.matvec([1.0, 1.0])


@pytest.mark.parametrize("case", OPERATION_CASES.values(), ids=OPERATION_CASES.keys())
def test_transpose_matches_dense_reference_and_is_involutive(case):
    n_rows, n_cols, entries, _ = case
    A = CSRMatrix.from_coo(n_rows, n_cols, entries)
    ref_t = DenseReference.from_coo(n_rows, n_cols, entries).transpose()
    exp_ptr, exp_col, exp_val = ref_t.to_csr_arrays()

    ptr_before, col_before, val_before = A.row_ptr.copy(), A.col_idx.copy(), A.values.copy()
    AT = A.transpose()

    assert isinstance(AT, CSRMatrix)
    assert AT.shape == (n_cols, n_rows) and AT.nnz == A.nnz
    assert (AT.row_ptr.dtype, AT.col_idx.dtype, AT.values.dtype) == (np.int64, np.int64, np.float64)
    np.testing.assert_array_equal(AT.row_ptr, exp_ptr)
    np.testing.assert_array_equal(AT.col_idx, exp_col)
    np.testing.assert_allclose(AT.values, exp_val, rtol=RTOL, atol=ATOL)

    # Tính đối hợp (A^T)^T == A và ma trận gốc không thay đổi, vẫn bất biến
    assert AT.transpose() == A
    np.testing.assert_array_equal(A.row_ptr, ptr_before)
    np.testing.assert_array_equal(A.col_idx, col_before)
    np.testing.assert_array_equal(A.values, val_before)
    assert not A.values.flags.writeable and not AT.values.flags.writeable


def test_randomized_matvec_transpose_and_adjoint_identity():
    # Seed cố định 2026 để kiểm thử ngẫu nhiên 100 ma trận thưa có thể tái lập 100%.
    rng = np.random.default_rng(2026)
    for idx in range(100):
        n_rows = int(rng.integers(1, 16))
        n_cols = int(rng.integers(1, 16))
        if idx % 10 == 0:
            entries = []  # chèn ma trận rỗng định kỳ
        else:
            density = float(rng.uniform(0.05, 0.6))
            entries = random_entries(n_rows, n_cols, density=density, seed=2026 + idx)

        x = rng.uniform(-5.0, 5.0, size=n_cols)
        w = rng.uniform(-5.0, 5.0, size=n_rows)

        A = CSRMatrix.from_coo(n_rows, n_cols, entries)
        ref = DenseReference.from_coo(n_rows, n_cols, entries)

        y = A.matvec(x)
        np.testing.assert_allclose(y, ref.matvec(x), rtol=RTOL, atol=ATOL)

        AT = A.transpose()
        exp_ptr, exp_col, exp_val = ref.transpose().to_csr_arrays()
        np.testing.assert_array_equal(AT.row_ptr, exp_ptr)
        np.testing.assert_array_equal(AT.col_idx, exp_col)
        np.testing.assert_allclose(AT.values, exp_val, rtol=RTOL, atol=ATOL)
        assert AT.transpose() == A

        # Đồng nhất thức đại số: <A x, w> == <x, A^T w>
        lhs = float(np.dot(y, w))
        rhs = float(np.dot(x, AT.matvec(w)))
        np.testing.assert_allclose(lhs, rhs, rtol=RTOL, atol=ATOL)
