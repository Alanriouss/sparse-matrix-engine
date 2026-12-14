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

    if values_arr.ndim != 1:
        raise ValueError("values must be a 1D sequence")

    if len(row_ptr_arr) != n_rows + 1:
        raise ValueError("len(row_ptr) must equal n_rows + 1")

    if len(row_ptr_arr) == 0 or row_ptr_arr[0] != 0:
        raise ValueError("row_ptr[0] must equal 0")

    nnz = len(values_arr)

    if len(col_idx_arr) != nnz:
        raise ValueError("col_idx and values must have the same length")

    if int(row_ptr_arr[-1]) != nnz:
        raise ValueError("row_ptr[-1] must equal nnz")

    # row_ptr must be non-decreasing. Equal adjacent values represent empty rows.
    for i in range(1, len(row_ptr_arr)):
        if row_ptr_arr[i] < row_ptr_arr[i - 1]:
            raise ValueError("row_ptr must be non-decreasing")

    # Validate each stored entry and the ordering inside every row.
    for row in range(n_rows):
        start = int(row_ptr_arr[row])
        end = int(row_ptr_arr[row + 1])
        previous_col = -1

        for k in range(start, end):
            col = int(col_idx_arr[k])
            value = float(values_arr[k])

            if col < 0 or col >= n_cols:
                raise ValueError(f"col_idx[{k}] is outside the matrix column range")

            if col <= previous_col:
                raise ValueError(
                    f"Column indices in row {row} must be strictly increasing"
                )

            if not np.isfinite(value):
                raise ValueError("CSR values must be finite (no NaN or infinity)")

            if value == 0.0:
                raise ValueError("CSR must not store explicit zero values")

            previous_col = col

    return n_rows, n_cols, row_ptr_arr, col_idx_arr, values_arr


def csr_matvec(
    n_rows: int,
    n_cols: int,
    row_ptr: np.ndarray | Sequence[int],
    col_idx: np.ndarray | Sequence[int],
    values: np.ndarray | Sequence[float],
    x: np.ndarray | Sequence[float],
    *,
    validate: bool = True,
) -> np.ndarray:
    """Compute y = A*x directly from CSR arrays using explicit loops.

    Time complexity: O(n_rows + nnz).
    Output space: O(n_rows). This excludes conversion of x to a NumPy array.
    """
    if validate:
        n_rows, n_cols, row_ptr, col_idx, values = validate_csr(
            n_rows, n_cols, row_ptr, col_idx, values
        )

    try:
        x_arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Vector x must be convertible to float64: {exc}") from exc

    if x_arr.ndim != 1:
        raise ValueError("Input vector x must be one-dimensional")

    if len(x_arr) != n_cols:
        raise ValueError(
            f"Vector length ({len(x_arr)}) must equal n_cols ({n_cols})"
        )

    for i in range(len(x_arr)):
        if not np.isfinite(x_arr[i]):
            raise ValueError("Vector x must contain only finite values")

    # Allocate one output value for each matrix row.
    y = np.zeros(n_rows, dtype=np.float64)

    # DSA core: visit only stored non-zero entries in each row.
    for row in range(n_rows):
        start = int(row_ptr[row])
        end = int(row_ptr[row + 1])

        for k in range(start, end):
            col = int(col_idx[k])
            y[row] += values[k] * x_arr[col]

    return y


def csr_transpose(
    n_rows: int,
    n_cols: int,
    row_ptr: np.ndarray | Sequence[int],
    col_idx: np.ndarray | Sequence[int],
    values: np.ndarray | Sequence[float],
    *,
    validate: bool = True,
) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Return A.T in CSR using counting, manual prefix sum, and scattering.

    Time complexity: O(n_rows + n_cols + nnz).
    Output space: O(n_cols + nnz); auxiliary space: O(n_cols).
    """
    if validate:
        n_rows, n_cols, row_ptr, col_idx, values = validate_csr(
            n_rows, n_cols, row_ptr, col_idx, values
        )

    nnz = len(values)

    # A.T has n_cols rows and n_rows columns.
    t_row_ptr = np.zeros(n_cols + 1, dtype=np.int64)
    t_col_idx = np.empty(nnz, dtype=np.int64)
    t_values = np.empty(nnz, dtype=np.float64)

    # Step 1: Count how many entries each old column contains.
    # Each old column becomes one row in the transposed matrix.
    col_counts = np.zeros(n_cols, dtype=np.int64)

    for k in range(nnz):
        old_col = int(col_idx[k])
        col_counts[old_col] += 1

    # Step 2: Build t_row_ptr with a manual exclusive prefix sum.
    for row in range(n_cols):
        t_row_ptr[row + 1] = t_row_ptr[row] + col_counts[row]

    # Step 3: Track the next free output position in each transposed row.
    next_pos = np.empty(n_cols, dtype=np.int64)
    for row in range(n_cols):
        next_pos[row] = t_row_ptr[row]

    # Step 4: Scatter old entries (i, j, value) to new entries (j, i, value).
    # Visiting old rows in ascending order keeps new column indices sorted.
    for old_row in range(n_rows):
        start = int(row_ptr[old_row])
        end = int(row_ptr[old_row + 1])

        for k in range(start, end):
            new_row = int(col_idx[k])
            destination = int(next_pos[new_row])

            t_col_idx[destination] = old_row
            t_values[destination] = values[k]

            next_pos[new_row] += 1

    return n_cols, n_rows, t_row_ptr, t_col_idx, t_values


class CSRPrototype:
    """Small CSR container for testing the Week 1 operations."""

    def __init__(
        self,
        n_rows: int,
        n_cols: int,
        row_ptr: np.ndarray | Sequence[int],
        col_idx: np.ndarray | Sequence[int],
        values: np.ndarray | Sequence[float],
    ) -> None:
        (
            self.n_rows,
            self.n_cols,
            self.row_ptr,
            self.col_idx,
            self.values,
        ) = validate_csr(n_rows, n_cols, row_ptr, col_idx, values)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.n_rows, self.n_cols

    @property
    def nnz(self) -> int:
        return len(self.values)

    def matvec(self, x: np.ndarray | Sequence[float]) -> np.ndarray:
        return csr_matvec(
            self.n_rows,
            self.n_cols,
            self.row_ptr,
            self.col_idx,
            self.values,
            x,
            validate=False,
        )

    def transpose(self) -> "CSRPrototype":
        t_rows, t_cols, t_row_ptr, t_col_idx, t_values = csr_transpose(
            self.n_rows,
            self.n_cols,
            self.row_ptr,
            self.col_idx,
            self.values,
            validate=False,
        )
        return CSRPrototype(t_rows, t_cols, t_row_ptr, t_col_idx, t_values)

    def to_dense(self) -> np.ndarray:
        """Convert to dense only for small-matrix tests and demonstrations."""
        dense = np.zeros((self.n_rows, self.n_cols), dtype=np.float64)

        for row in range(self.n_rows):
            start = int(self.row_ptr[row])
            end = int(self.row_ptr[row + 1])

            for k in range(start, end):
                col = int(self.col_idx[k])
                dense[row, col] = self.values[k]

        return dense

    def __repr__(self) -> str:
        return (
            f"CSRPrototype(shape={self.shape}, nnz={self.nnz}, "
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
