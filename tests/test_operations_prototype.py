import math
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR), str(_TESTS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reference_dense import ATOL, RTOL, DenseReference

NAN, INF = float("nan"), float("inf")


'''========== EXPECTED DATA =========='''
SHARED = dict(
    n_rows=3, n_cols=4, entries=[(0, 2, 5), (2, 0, 2), (2, 3, 7)], x=[1, 2, 3, 4],
    row_ptr=[0, 1, 1, 3], col_idx=[2, 0, 3], values=[5, 2, 7],
    gets={(2, 3): 7, (0, 0): 0, (0, 2): 5, (2, 0): 2},
    row_sums=[5, 0, 9], matvec=[15, 0, 30],
    t_row_ptr=[0, 1, 1, 2, 3], t_col_idx=[2, 0, 2], t_values=[2, 5, 7],
)

CASES = {
    "TC01": [SHARED],
    "TC02": [dict(  # matrix 4x5 rỗng
        n_rows=4, n_cols=5, entries=[], x=[1, 2, 3, 4, 5],
        row_ptr=[0, 0, 0, 0, 0], col_idx=[], values=[],
        gets={(0, 0): 0, (3, 4): 0}, row_sums=[0, 0, 0, 0], matvec=[0, 0, 0, 0],
        t_row_ptr=[0] * 6, t_col_idx=[], t_values=[],
    )],
    "TC03": [dict(  # zero rows: first, middle, last
        n_rows=5, n_cols=4, entries=[(1, 1, 2), (1, 3, 4), (3, 0, 6)], x=[1, 2, 3, 4],
        row_ptr=[0, 0, 2, 2, 3, 3], col_idx=[1, 3, 0], values=[2, 4, 6],
        gets={(1, 3): 4, (3, 0): 6, (0, 0): 0, (4, 3): 0},
        row_sums=[0, 6, 0, 6, 0], matvec=[0, 20, 0, 6, 0],
        t_row_ptr=[0, 1, 2, 2, 3], t_col_idx=[3, 1, 1], t_values=[6, 2, 4],
    )],
    "TC04": [dict(  # cả values và results âm
        n_rows=3, n_cols=3,
        entries=[(0, 0, -1), (0, 2, 2), (1, 1, -3), (2, 0, 4), (2, 2, -5)], x=[1, 2, 3],
        row_ptr=[0, 2, 3, 5], col_idx=[0, 2, 1, 0, 2], values=[-1, 2, -3, 4, -5],
        gets={(1, 1): -3, (2, 2): -5, (0, 1): 0},
        row_sums=[1, -3, -1], matvec=[5, -6, -11],
        t_row_ptr=[0, 2, 3, 5], t_col_idx=[0, 2, 1, 0, 2], t_values=[-1, 4, -3, 2, -5],
    )],
    "TC05": [dict(  # thêm duplicates
        n_rows=3, n_cols=3,
        entries=[(0, 1, 2), (0, 1, 3), (1, 0, 1), (2, 2, 4), (2, 2, -1)], x=[1, 2, 3],
        row_ptr=[0, 1, 2, 3], col_idx=[1, 0, 2], values=[5, 1, 3],
        gets={(0, 1): 5, (2, 2): 3, (1, 0): 1},
        row_sums=[5, 1, 3], matvec=[10, 1, 9],
        t_row_ptr=[0, 1, 2, 3], t_col_idx=[1, 0, 2], t_values=[1, 5, 3],
    )],
    "TC06": [dict(  # Duplicate sum bằng 0 + loại bỏ
        n_rows=3, n_cols=3,
        entries=[(0, 0, 2), (0, 0, -2), (1, 1, 3), (2, 2, 1.5), (2, 2, -1.5), (2, 0, 4)], x=[1, 2, 3],
        row_ptr=[0, 0, 1, 2], col_idx=[1, 0], values=[3, 4],
        gets={(0, 0): 0, (2, 2): 0, (1, 1): 3, (2, 0): 4},
        row_sums=[0, 3, 4], matvec=[0, 6, 4],
        t_row_ptr=[0, 1, 2, 2], t_col_idx=[2, 1], t_values=[4, 3],
    )],
    "TC07": [
        dict(  # 1x1 with one entry
            n_rows=1, n_cols=1, entries=[(0, 0, 3)], x=[2],
            row_ptr=[0, 1], col_idx=[0], values=[3],
            gets={(0, 0): 3}, row_sums=[3], matvec=[6],
            t_row_ptr=[0, 1], t_col_idx=[0], t_values=[3],
        ),
        dict(  # 5x5 with one entry
            n_rows=5, n_cols=5, entries=[(3, 1, 7)], x=[1, 2, 3, 4, 5],
            row_ptr=[0, 0, 0, 0, 1, 1], col_idx=[1], values=[7],
            gets={(3, 1): 7, (1, 3): 0, (3, 0): 0}, row_sums=[0, 0, 0, 7, 0], matvec=[0, 0, 0, 14, 0],
            t_row_ptr=[0, 0, 1, 1, 1, 1], t_col_idx=[3], t_values=[7],
        ),
    ],
    # TC08: matrix giống TC01 but entries are unsorted
    "TC08": [{**SHARED, "entries": [(2, 3, 7), (0, 2, 5), (2, 0, 2)]}],
}
ALL_CASES = [c for group in CASES.values() for c in group]


''' ========= Các HÀM HỖ TRỢ =========='''
'''Hàm kiểm tra cấu trúc CSR có hợp lệ hay không'''
def assert_csr_invariants(n_rows, n_cols, row_ptr, col_idx, values):
    """The 7 CSR invariants (+ dtype)."""
    row_ptr, col_idx, values = map(np.asarray, (row_ptr, col_idx, values))
    nnz = len(values)
    assert len(row_ptr) == n_rows + 1
    assert row_ptr[0] == 0
    assert np.all(np.diff(row_ptr) >= 0)
    assert len(col_idx) == len(values) == nnz
    assert row_ptr[-1] == nnz
    for i in range(n_rows):
        cols = col_idx[row_ptr[i]:row_ptr[i + 1]]
        assert np.all(np.diff(cols) > 0), f"row {i}: col_idx not strictly increasing"
        assert np.all((cols >= 0) & (cols < n_cols))
    assert np.all(np.isfinite(values)) and np.all(values != 0)
    assert row_ptr.dtype == np.int64 and col_idx.dtype == np.int64 and values.dtype == np.float64


''' Hàm so sánh real CSR vs expected CSR'''
def assert_csr_equal(actual, row_ptr, col_idx, values):
    """row_ptr / col_idx exactly; values with tolerance."""
    a_ptr, a_col, a_val = (np.asarray(a) for a in actual)
    assert a_ptr.tolist() == list(row_ptr)
    assert a_col.tolist() == list(col_idx)
    assert np.allclose(a_val, values, rtol=RTOL, atol=ATOL)


def check_dense_reference(c):
    """Verify DenseReference on one case: CSR arrays + get, row_sum, matvec, transpose."""
    ref = DenseReference.from_coo(c["n_rows"], c["n_cols"], c["entries"])
    assert ref.shape == (c["n_rows"], c["n_cols"])
    assert ref.nnz == len(c["values"])

    arrays = ref.to_csr_arrays()
    assert_csr_equal(arrays, c["row_ptr"], c["col_idx"], c["values"])
    assert_csr_invariants(c["n_rows"], c["n_cols"], *arrays)

    for (i, j), expected in c["gets"].items():
        assert math.isclose(ref.get(i, j), expected, rel_tol=RTOL, abs_tol=ATOL)
    for i, expected in enumerate(c["row_sums"]):
        assert math.isclose(ref.row_sum(i), expected, rel_tol=RTOL, abs_tol=ATOL)

    y = ref.matvec(c["x"])
    assert y.shape == (c["n_rows"],) and y.dtype == np.float64
    assert np.allclose(y, c["matvec"], rtol=RTOL, atol=ATOL)

    t = ref.transpose()
    assert t.shape == (c["n_cols"], c["n_rows"])
    t_arrays = t.to_csr_arrays()
    assert_csr_equal(t_arrays, c["t_row_ptr"], c["t_col_idx"], c["t_values"])
    assert_csr_invariants(c["n_cols"], c["n_rows"], *t_arrays)


def check_error_rules(make, get, row_sum, matvec):
    """Exception rules on the 3x4 shared sample."""
    obj = make(3, 4, SHARED["entries"])
    for i, j in [(-1, 0), (0, -1), (3, 0), (0, 4), (3, 4), (True, 0), (0, False)]:
        with pytest.raises(IndexError):
            get(obj, i, j)
    for i in (-1, 3, True, False):
        with pytest.raises(IndexError):
            row_sum(obj, i)
    for n_rows, n_cols in [(0, 3), (3, 0), (-1, 3), (True, 3), (3, False)]:
        with pytest.raises(ValueError):
            make(n_rows, n_cols, [])
    for bad_coord in [(3, 0, 1.0), (0, 4, 1.0), (-1, 0, 1.0)]:
        with pytest.raises(IndexError):
            make(3, 4, [bad_coord])
    for bad_entry in [
        (True, 0, 1.0),
        (0, False, 1.0),
        (0, 0, True),
        (0, 0, False),
        (0, 0, np.bool_(True)),
        (0, 0, np.bool_(False)),
        (0, 0, NAN),
        (0, 0, INF),
        (0, 0, -INF),
    ]:
        with pytest.raises(ValueError):
            make(3, 4, [bad_entry])
    for bad_len in (0, 3, 5):
        with pytest.raises(ValueError):
            matvec(obj, [1.0] * bad_len)



''' ========== TEST ========== '''
def test_tc01_shared_sample():
    check_dense_reference(SHARED)


def test_tc02_empty_matrix():
    check_dense_reference(CASES["TC02"][0])


def test_tc03_zero_rows():
    check_dense_reference(CASES["TC03"][0])


def test_tc04_negative_values():
    check_dense_reference(CASES["TC04"][0])


def test_tc05_duplicates_are_added():
    check_dense_reference(CASES["TC05"][0])


def test_tc06_duplicates_cancel_to_zero():
    check_dense_reference(CASES["TC06"][0])


def test_tc07_single_nonzero():
    for case in CASES["TC07"]:
        check_dense_reference(case)


def test_tc08_unsorted_entries_and_errors():
    check_dense_reference(CASES["TC08"][0])
    sorted_ref = DenseReference.from_coo(3, 4, sorted(SHARED["entries"]))
    unsorted_ref = DenseReference.from_coo(3, 4, CASES["TC08"][0]["entries"])
    assert np.array_equal(sorted_ref.to_array(), unsorted_ref.to_array())

    check_error_rules(
        make=DenseReference.from_coo,
        get=lambda m, i, j: m.get(i, j),
        row_sum=lambda m, i: m.row_sum(i),
        matvec=lambda m, x: m.matvec(x),
    )