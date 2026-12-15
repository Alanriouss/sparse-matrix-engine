# Algorithm Analysis – `matvec` and `transpose` (Week 1)

Notation: `n_rows`, `n_cols`, `nnz` = number of stored nonzeros.

## 1. `matvec(A, x)` – CSR SpMV

For each row `i`, iterate over `k ∈ [row_ptr[i], row_ptr[i+1])` and accumulate
`values[k] * x[col_idx[k]]`. Zero entries are never touched because they are
not stored.

| Metric | Bound |
|---|---|
| Time  | **O(nnz + n_rows)** |
| Extra space (excluding `y`) | **O(1)** |
| Output `y` space | O(n_rows) |

Comparison with dense: dense SpMV is O(n_rows · n_cols). For sparse matrices
(`nnz ≪ n_rows · n_cols`) CSR matvec is asymptotically much faster and
requires much less memory.

Dimension check: `len(x) != n_cols` raises `ValueError` before any work.

## 2. `transpose(A)` – CSR → CSR

Classic two-pass transpose:

1. **Count pass** – walk `col_idx`, increment `row_counts[j]` for each `j`.
   Time O(nnz). Build `row_ptr_T` with a prefix sum in O(n_cols).
2. **Scatter pass** – walk `A` in row-major order; for each entry `(i, j, v)`
   write `i` and `v` into the next free slot of row `j` of `A^T`
   (tracked by a `cursor` array). Time O(nnz).

| Metric | Bound |
|---|---|
| Time  | **O(nnz + n_cols)** |
| Extra space | **O(nnz + n_cols)** (result + cursor) |

Why this preserves CSR invariants of `A^T`:
- `row_ptr_T` starts at 0, ends at `nnz`, is non-decreasing (from prefix sum).
- Within each row of `A^T` (i.e., each column of `A`), entries are written in
  increasing order of `i` because the scatter walk visits `A` in row-major
  order, so `col_idx_T` is sorted per row.

This avoids the O(n_rows · n_cols) dense-transpose cost.

## 3. Correctness on the shared sample

Matrix `A` (`3×4`), `row_ptr=[0,1,1,3]`, `col_idx=[2,0,3]`, `values=[5,2,7]`,
`x=[1,2,3,4]`:

- `A x = [5·3, 0, 2·1 + 7·4] = [15, 0, 30]` ✓
- `A^T` (`4×3`) is `row_ptr=[0,1,1,2,3]`, `col_idx=[2,0,2]`, `values=[2,5,7]` ✓
- `(A^T)^T == A` ✓ (verified in `_self_check`)

## 4. Review checklist for TV4's CSR core

To be filled in on the actual PR review, checking:

- [ ] `row_ptr` length == `n_rows + 1`, starts at 0, ends at `nnz`, non-decreasing.
- [ ] `col_idx` sorted within each row; `0 <= col_idx[k] < n_cols`.
- [ ] `len(col_idx) == len(values) == nnz`.
- [ ] Duplicate COO coordinates: values summed, zero sums dropped.
- [ ] Unsorted COO input handled (sort before assembling).
- [ ] Empty matrix (0×0) and all-zero-rows cases handled.
- [ ] `get(i, j)` raises `IndexError` on out-of-range indices, returns `0`
      for stored-nothing entries.
- [ ] `row_sum(i)` works for empty rows (returns `0`).
- [ ] `dtype`: `row_ptr`/`col_idx` are `int64`, `values` are `float64`.
