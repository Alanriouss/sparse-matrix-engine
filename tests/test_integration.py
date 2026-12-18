"""Kiểm thử tích hợp toàn luồng lõi: IO (read_coo) -> COO -> CSRMatrix.from_coo() -> ops."""
from pathlib import Path

import numpy as np

from src.core import CSRMatrix
from src.io.reader import read_coo
from tests.reference_dense import (
    ATOL,
    RTOL,
    DenseReference,
    random_entries_with_duplicates,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def _assert_full_pipeline_matches_oracle(n_rows, n_cols, entries, x, w):
    A = CSRMatrix.from_coo(n_rows, n_cols, entries)
    ref = DenseReference.from_coo(n_rows, n_cols, entries)

    assert A.shape == ref.shape and A.nnz == ref.nnz
    np.testing.assert_allclose(A.to_dense(), ref.to_array(), rtol=RTOL, atol=ATOL)

    for i in range(n_rows):
        np.testing.assert_allclose(A.row_sum(i), ref.row_sum(i), rtol=RTOL, atol=ATOL)
        for j in range(n_cols):
            np.testing.assert_allclose(A.get(i, j), ref.get(i, j), rtol=RTOL, atol=ATOL)

    y = A.matvec(x)
    np.testing.assert_allclose(y, ref.matvec(x), rtol=RTOL, atol=ATOL)

    AT = A.transpose()
    ref_t = ref.transpose()
    assert AT.shape == ref_t.shape and AT.nnz == ref_t.nnz
    for i in range(n_cols):
        np.testing.assert_allclose(AT.row_sum(i), ref_t.row_sum(i), rtol=RTOL, atol=ATOL)
        for j in range(n_rows):
            np.testing.assert_allclose(AT.get(i, j), ref_t.get(i, j), rtol=RTOL, atol=ATOL)

    z = AT.matvec(w)
    np.testing.assert_allclose(z, ref_t.matvec(w), rtol=RTOL, atol=ATOL)
    assert AT.transpose() == A


def test_complete_core_pipeline_with_unsorted_duplicates_and_zeros():
    # COO chưa sắp xếp, có duplicate cộng dồn, duplicate triệt tiêu thành 0,
    # explicit zero, số âm, hàng rỗng (hàng 1) và cột rỗng (cột 2).
    entries = [
        (2, 3, 7.0),
        (0, 1, 2.0),
        (2, 3, -2.0),
        (0, 4, 0.0),
        (3, 0, 5.0),
        (0, 1, 4.0),
        (1, 2, 3.0),
        (1, 2, -3.0),
        (3, 4, -1.5),
    ]
    _assert_full_pipeline_matches_oracle(
        n_rows=4,
        n_cols=5,
        entries=entries,
        x=[1.0, -2.0, 3.0, 0.5, 4.0],
        w=[2.0, -1.0, 0.5, 3.0],
    )


def test_complete_core_pipeline_empty_and_single_entry():
    _assert_full_pipeline_matches_oracle(
        n_rows=4, n_cols=5, entries=[], x=[1.0, 2.0, 3.0, 4.0, 5.0], w=[1.0, 2.0, 3.0, 4.0]
    )
    _assert_full_pipeline_matches_oracle(
        n_rows=1, n_cols=1, entries=[(0, 0, -4.5)], x=[2.0], w=[3.0]
    )


def test_randomized_end_to_end_pipeline_matches_dense_reference():
    # Seed cố định 42 kiểm thử 50 ma trận ngẫu nhiên có duplicate qua toàn bộ luồng lõi.
    rng = np.random.default_rng(42)
    for step in range(50):
        n_rows = int(rng.integers(1, 10))
        n_cols = int(rng.integers(1, 10))
        n_entries = int(rng.integers(0, 3 * n_rows * n_cols + 1))
        entries = random_entries_with_duplicates(n_rows, n_cols, n_entries, seed=100 + step)
        x = rng.uniform(-4.0, 4.0, size=n_cols)
        w = rng.uniform(-4.0, 4.0, size=n_rows)
        _assert_full_pipeline_matches_oracle(n_rows, n_cols, entries, x, w)


def test_io_to_core_sample_team_matrix():
    coo = read_coo(SAMPLE_DIR / "team_matrix.csv")
    A = CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)

    assert A.shape == (3, 4)
    assert A.nnz == 3
    assert A.get(0, 2) == 5.0
    assert A.get(0, 0) == 0.0
    assert A.get(2, 3) == 7.0
    assert [A.row_sum(i) for i in range(3)] == [5.0, 0.0, 9.0]
    np.testing.assert_allclose(A.matvec([1, 2, 3, 4]), [15.0, 0.0, 30.0], rtol=RTOL, atol=ATOL)

    AT = A.transpose()
    assert AT.shape == (4, 3)
    assert AT.nnz == 3
    assert AT.get(2, 0) == 5.0
    assert AT.get(3, 2) == 7.0
    assert AT.transpose() == A


def test_io_to_core_duplicates_and_explicit_zero():
    coo = read_coo(SAMPLE_DIR / "special_cases.csv")
    assert len(coo.entries) == 4  # TV3 giữ nguyên duplicate và explicit zero

    A = CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)
    assert A.shape == (4, 3)
    assert A.nnz == 2  # (2, 1) gộp 5 + 4 = 9; (1, 0, 0) bị loại
    assert A.get(2, 1) == 9.0
    assert A.get(0, 2) == 3.0
    assert A.get(1, 0) == 0.0
    assert A.row_sum(1) == 0.0
    assert A.row_sum(2) == 9.0
    np.testing.assert_allclose(
        A.matvec([1.0, 2.0, 3.0]), [9.0, 0.0, 18.0, 0.0], rtol=RTOL, atol=ATOL
    )

    AT = A.transpose()
    assert AT.shape == (3, 4)
    assert AT.nnz == 2
    assert AT.get(1, 2) == 9.0
    assert AT.get(2, 0) == 3.0
    assert AT.transpose() == A


def test_io_to_core_empty_matrix():
    coo = read_coo(SAMPLE_DIR / "empty_matrix.csv")
    A = CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)

    assert A.shape == (4, 4)
    assert A.nnz == 0
    assert A.get(0, 0) == 0.0
    assert A.get(3, 3) == 0.0
    assert A.row_sum(0) == 0.0
    np.testing.assert_allclose(
        A.matvec([1.0, 2.0, 3.0, 4.0]), [0.0, 0.0, 0.0, 0.0], rtol=RTOL, atol=ATOL
    )

    AT = A.transpose()
    assert AT.shape == (4, 4)
    assert AT.nnz == 0
    assert AT == A
