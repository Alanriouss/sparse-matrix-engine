"""Week 1 Prototype (Member 5): CSR matvec and transpose operations.

The core DSA operations are implemented with explicit loops:
- matvec: traverse the non-zero entries row by row.
- transpose: count entries per column, build a prefix-sum row pointer,
  then scatter entries into the transposed CSR representation.

NumPy is used for typed arrays, numeric conversion, and small-matrix testing.
It is NOT used to perform the core sparse algorithms (no np.dot or np.cumsum).

Conventions:
- 0-based indexing.
- row_ptr and col_idx use int64.
- values use float64.
- Explicit zero values are not stored.
- Column indices are strictly increasing within each CSR row.

Run the built-in demo:
    python operations_prototype_revised.py
"""

from __future__ import annotations

from typing import Protocol, Sequence, Tuple

import numpy as np


class CSRMatrixLike(Protocol):
    """Minimal interface expected from the group's CSRMatrix class."""

    n_rows: int
    n_cols: int
    row_ptr: np.ndarray
    col_idx: np.ndarray
    values: np.ndarray


def _as_int64_1d(data: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    """Convert a one-dimensional sequence to int64 without truncating floats."""
    raw = np.asarray(data)

    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence, got shape {raw.shape}")

    result = np.empty(raw.shape[0], dtype=np.int64)
    int64_min = np.iinfo(np.int64).min
    int64_max = np.iinfo(np.int64).max

    for i in range(raw.shape[0]):
        value = raw[i]

        # bool is a subclass of int in Python, but it is not a valid index.
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name}[{i}] must be an integer, not bool")

        if isinstance(value, (int, np.integer)):
            integer_value = int(value)
        elif isinstance(value, (float, np.floating)):
            if not np.isfinite(value) or not float(value).is_integer():
                raise ValueError(f"{name}[{i}] must be an exact integer")
            integer_value = int(value)
        else:
            raise ValueError(f"{name}[{i}] must be an integer")

        if integer_value < int64_min or integer_value > int64_max:
            raise ValueError(f"{name}[{i}] is outside the int64 range")

        result[i] = integer_value

    return result


def validate_csr(
    n_rows: int,
    n_cols: int,
    row_ptr: np.ndarray | Sequence[int],
    col_idx: np.ndarray | Sequence[int],
    values: np.ndarray | Sequence[float],
) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Validate CSR invariants and return normalized NumPy arrays.

    Validation includes dimensions, array lengths, row pointer monotonicity,
    column bounds, strictly increasing columns per row, finite values, and
    the absence of explicitly stored zeros.
    """
    if isinstance(n_rows, (bool, np.bool_)) or not isinstance(
        n_rows, (int, np.integer)
    ):
        raise ValueError("n_rows must be an integer")

    if isinstance(n_cols, (bool, np.bool_)) or not isinstance(
        n_cols, (int, np.integer)
    ):
        raise ValueError("n_cols must be an integer")

    n_rows = int(n_rows)
    n_cols = int(n_cols)

    if n_rows < 0 or n_cols < 0:
        raise ValueError("Matrix dimensions must be non-negative")

    row_ptr_arr = _as_int64_1d(row_ptr, "row_ptr")
    col_idx_arr = _as_int64_1d(col_idx, "col_idx")

    try:
        values_arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"values must be convertible to float64: {exc}") from exc



# ---------------------------------------------------------------------------
# Self-check with the shared sample matrix from the task document
# ---------------------------------------------------------------------------

def _self_check() -> None:
    # A = [[0,0,5,0],
    #      [0,0,0,0],
    #      [2,0,0,7]]
    A = CSRMatrix(
        n_rows=3, n_cols=4,
        row_ptr=[0, 1, 1, 3],
        col_idx=[2, 0, 3],
        values=[5.0, 2.0, 7.0],
    )

    # --- matvec ---
    x = [1.0, 2.0, 3.0, 4.0]
    y = matvec(A, x)
    print("A @ x =", y)
    assert y == [15.0, 0.0, 30.0], f"matvec mismatch: {y}"

    # dimension error
    try:
        matvec(A, [1.0, 2.0])
        raise AssertionError("expected ValueError for wrong x length")
    except ValueError:
        pass

    # --- transpose ---
    AT = transpose(A)
    print("A^T shape   =", (AT.n_rows, AT.n_cols))
    print("A^T row_ptr =", AT.row_ptr)
    print("A^T col_idx =", AT.col_idx)
    print("A^T values  =", AT.values)

    assert (AT.n_rows, AT.n_cols) == (4, 3)
    assert AT.row_ptr == [0, 1, 1, 2, 3]
    assert AT.col_idx == [2, 0, 2]
    assert AT.values == [2.0, 5.0, 7.0]

    # transpose is involutive: (A^T)^T == A
    ATT = transpose(AT)
    assert ATT.n_rows == A.n_rows and ATT.n_cols == A.n_cols
    assert ATT.row_ptr == A.row_ptr
    assert ATT.col_idx == A.col_idx
    assert ATT.values == A.values

    # --- edge cases ---
    # empty matrix
    E = CSRMatrix(0, 0, [0], [], [])
    assert matvec(E, []) == []
    ET = transpose(E)
    assert ET.n_rows == 0 and ET.n_cols == 0 and ET.nnz == 0

    # zero rows only
    Z = CSRMatrix(3, 2, [0, 0, 0, 0], [], [])
    assert matvec(Z, [1.0, 2.0]) == [0.0, 0.0, 0.0]

    print("All TV5 Week 1 checks passed.")


if __name__ == "__main__":
    _self_check()
from __future__ import annotations

from collections.abc import Sequence
class CSRMatrix:
    """Minimal CSR wrapper for the prototype.

    Invariants (assumed to have been validated by TV4's CSR core):
      - len(row_ptr) == n_rows + 1
      - row_ptr[0] == 0, row_ptr[-1] == nnz, non-decreasing
      - len(col_idx) == len(values) == nnz
      - 0 <= col_idx[k] < n_cols
      - col_idx sorted inside each row
    """

    def __init__(
        self,
        n_rows: int,
        n_cols: int,
        row_ptr: Sequence[int],
        col_idx: Sequence[int],
        values: Sequence[float],
    ) -> None:
        if n_rows < 0 or n_cols < 0:
            raise ValueError("n_rows and n_cols must be non-negative")
        if len(row_ptr) != n_rows + 1:
            raise ValueError("row_ptr must have length n_rows + 1")
        if len(col_idx) != len(values):
            raise ValueError("col_idx and values must have the same length")
        if row_ptr[0] != 0 or row_ptr[-1] != len(values):
            raise ValueError("row_ptr must start at 0 and end at nnz")
        for k in range(n_rows):
            if row_ptr[k] > row_ptr[k + 1]:
                raise ValueError("row_ptr must be non-decreasing")

        self.n_rows = n_rows
        self.n_cols = n_cols
        self.row_ptr: list[int] = [int(v) for v in row_ptr]
        self.col_idx: list[int] = [int(v) for v in col_idx]
        self.values: list[float] = [float(v) for v in values]

    @property
    def nnz(self) -> int:
        return len(self.values)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------

def matvec(A: CSRMatrix, x: Sequence[float]) -> list[float]:
    """Return y = A @ x without densifying A.

    Raises ValueError if len(x) != A.n_cols.
    Complexity: O(nnz + n_rows) time, O(n_rows) extra space.
    """
    if len(x) != A.n_cols:
        raise ValueError(
            f"matvec: vector length {len(x)} != n_cols {A.n_cols}"
        )

    n = A.n_rows
    y: list[float] = [0.0] * n
    row_ptr = A.row_ptr
    col_idx = A.col_idx
    values = A.values

    for i in range(n):
        acc = 0.0
        for k in range(row_ptr[i], row_ptr[i + 1]):
            acc += values[k] * x[col_idx[k]]
        y[i] = acc
    return y


def transpose(A: CSRMatrix) -> CSRMatrix:
    """Return a new CSRMatrix representing A^T.

    Does NOT densify. Uses the classic two-pass CSR transpose:
      1) Count entries per column of A  -> row_ptr of A^T
      2) Scatter entries from A into A^T using a cursor array

    Complexity: O(nnz + n_cols) time, O(nnz + n_cols) extra space.
    """
    n_rows_T = A.n_cols
    n_cols_T = A.n_rows
    nnz = A.nnz

    # Pass 1: number of nonzeros per column of A (= per row of A^T)
    row_counts = [0] * n_rows_T
    for j in A.col_idx:
        row_counts[j] += 1

    row_ptr_T = [0] * (n_rows_T + 1)
    for j in range(n_rows_T):
        row_ptr_T[j + 1] = row_ptr_T[j] + row_counts[j]

    # Pass 2: scatter
    col_idx_T = [0] * nnz
    values_T = [0.0] * nnz
    cursor = row_ptr_T[:-1]  # next write slot per row of A^T

    for i in range(A.n_rows):
        for k in range(A.row_ptr[i], A.row_ptr[i + 1]):
            j = A.col_idx[k]
            pos = cursor[j]
            col_idx_T[pos] = i
            values_T[pos] = A.values[k]
            cursor[j] += 1

    return CSRMatrix(n_rows_T, n_cols_T, row_ptr_T, col_idx_T, values_T)


# ---------------------------------------------------------------------------
# Self-check with the shared sample matrix from the task document
# ---------------------------------------------------------------------------

def _self_check() -> None:
    # A = [[0,0,5,0],
    #      [0,0,0,0],
    #      [2,0,0,7]]
    A = CSRMatrix(
        n_rows=3, n_cols=4,
        row_ptr=[0, 1, 1, 3],
        col_idx=[2, 0, 3],
        values=[5.0, 2.0, 7.0],
    )

    # --- matvec ---
    x = [1.0, 2.0, 3.0, 4.0]
    y = matvec(A, x)
    print("A @ x =", y)
    assert y == [15.0, 0.0, 30.0], f"matvec mismatch: {y}"

    # dimension error
    try:
        matvec(A, [1.0, 2.0])
        raise AssertionError("expected ValueError for wrong x length")
    except ValueError:
        pass

    # --- transpose ---
    AT = transpose(A)
    print("A^T shape   =", (AT.n_rows, AT.n_cols))
    print("A^T row_ptr =", AT.row_ptr)
    print("A^T col_idx =", AT.col_idx)
    print("A^T values  =", AT.values)

    assert (AT.n_rows, AT.n_cols) == (4, 3)
    assert AT.row_ptr == [0, 1, 1, 2, 3]
    assert AT.col_idx == [2, 0, 2]
    assert AT.values == [2.0, 5.0, 7.0]

    # transpose is involutive: (A^T)^T == A
    ATT = transpose(AT)
    assert ATT.n_rows == A.n_rows and ATT.n_cols == A.n_cols
    assert ATT.row_ptr == A.row_ptr
    assert ATT.col_idx == A.col_idx
    assert ATT.values == A.values

    # --- edge cases ---
    # empty matrix
    E = CSRMatrix(0, 0, [0], [], [])
    assert matvec(E, []) == []
    ET = transpose(E)
    assert ET.n_rows == 0 and ET.n_cols == 0 and ET.nnz == 0
            f"row_ptr={self.row_ptr.tolist()}, "
            f"col_idx={self.col_idx.tolist()}, "
            f"values={self.values.tolist()})"
        )


def matvec(matrix: CSRMatrixLike, x: np.ndarray | Sequence[float]) -> np.ndarray:
    """Wrapper compatible with the group's future CSRMatrix class."""
    return csr_matvec(
        matrix.n_rows,
        matrix.n_cols,
        matrix.row_ptr,
        matrix.col_idx,
        matrix.values,
        x,
        validate=True,
    )


def transpose(matrix: CSRMatrixLike) -> CSRPrototype:
    """Wrapper returning the transpose as a new CSRPrototype."""
    t_rows, t_cols, t_row_ptr, t_col_idx, t_values = csr_transpose(
        matrix.n_rows,
        matrix.n_cols,
        matrix.row_ptr,
        matrix.col_idx,
        matrix.values,
        validate=True,
    )
    return CSRPrototype(t_rows, t_cols, t_row_ptr, t_col_idx, t_values)


def _run_demo() -> None:
    """Run shared sample checks and a few important edge cases."""
    matrix = CSRPrototype(
        n_rows=3,
        n_cols=4,
        row_ptr=[0, 1, 1, 3],
        col_idx=[2, 0, 3],
        values=[5.0, 2.0, 7.0],
    )
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

    # Check matvec against the known expected result.
    result = matrix.matvec(x)
    expected = np.array([15.0, 0.0, 30.0], dtype=np.float64)
    assert np.allclose(result, expected)

    # Check transpose dimensions and CSR arrays.
    transposed = matrix.transpose()
    assert transposed.shape == (4, 3)
    assert transposed.row_ptr.tolist() == [0, 1, 1, 2, 3]
    assert transposed.col_idx.tolist() == [2, 0, 2]
    assert transposed.values.tolist() == [2.0, 5.0, 7.0]

    # Dense conversion is used only as a small test reference.
    dense_matrix = matrix.to_dense()
    assert np.allclose(result, dense_matrix @ x)
    assert np.allclose(transposed.to_dense(), dense_matrix.T)

    # Transposing twice should recover the original CSR representation.
    transposed_twice = transposed.transpose()
    assert transposed_twice.shape == matrix.shape
    assert np.array_equal(transposed_twice.row_ptr, matrix.row_ptr)
    assert np.array_equal(transposed_twice.col_idx, matrix.col_idx)
    assert np.array_equal(transposed_twice.values, matrix.values)

    # A matrix with no stored entries but non-zero dimensions.
    empty_matrix = CSRPrototype(3, 4, [0, 0, 0, 0], [], [])
    assert empty_matrix.matvec([1, 2, 3, 4]).tolist() == [0.0, 0.0, 0.0]
    empty_transpose = empty_matrix.transpose()
    assert empty_transpose.shape == (4, 3)
    assert empty_transpose.row_ptr.tolist() == [0, 0, 0, 0, 0]

    # Matrices with zero rows or zero columns.
    zero_row_matrix = CSRPrototype(0, 3, [0], [], [])
    assert zero_row_matrix.matvec([1, 2, 3]).tolist() == []
    assert zero_row_matrix.transpose().shape == (3, 0)

    zero_col_matrix = CSRPrototype(2, 0, [0, 0, 0], [], [])
    assert zero_col_matrix.matvec([]).tolist() == [0.0, 0.0]
    assert zero_col_matrix.transpose().shape == (0, 2)

    # Reject fractional indices instead of silently truncating them.
    try:
        validate_csr(2, 2, [0, 1.5, 1], [0], [1.0])
    except ValueError:
        pass
    else:
        raise AssertionError("Fractional row_ptr values must be rejected")

    print("Shared sample matvec:", result.tolist())
    print("Transposed CSR:", transposed)
    print("All demo checks passed.")


if __name__ == "__main__":
    _run_demo()
