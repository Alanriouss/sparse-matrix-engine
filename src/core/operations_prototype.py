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

    # zero rows only
    Z = CSRMatrix(3, 2, [0, 0, 0, 0], [], [])
    assert matvec(Z, [1.0, 2.0]) == [0.0, 0.0, 0.0]

    print("All TV5 Week 1 checks passed.")


if __name__ == "__main__":
    _self_check()
