# Algorithm Analysis – Sparse Matrix Representation & CSR Core Operations

> **Status:** `VERIFIED — Synchronized with final-rc implementation`
> Tài liệu phân tích cấu trúc dữ liệu, giải thuật và độ phức tạp cho lõi CSR (`src/core/conversion.py`, `src/core/csr.py`, `src/core/_validation.py`). Đối chiếu quy ước chung tại `MATRIX_CONVENTIONS.md` và hợp đồng tích hợp tại `docs/INTEGRATION_CONTRACT.md`.

## Notation

- $m = n_{\text{rows}}$: number of rows ($m \ge 1$)
- $n = n_{\text{cols}}$: number of columns ($n \ge 1$)
- $k$: number of input COO entries before duplicate aggregation and zero removal
- $\text{nnz}$: number of stored nonzero entries in CSR ($\text{nnz} \le k$)
- $k_i = \text{row\_ptr}[i + 1] - \text{row\_ptr}[i]$: number of stored nonzeros in row $i$ ($\sum_{i=0}^{m-1} k_i = \text{nnz}$)

## 0. Data Structures & Representation Trade-offs

| Structure | Stored Arrays / Layout | Array Storage (`int64` + `float64`) | Strengths | Weaknesses |
|---|---|---|---|---|
| **COO** (`COOData`) | List/arrays of `(row, col, value)` triples | $24k$ B (raw numeric arrays; higher as Python tuples) | Simple append/parsing, order-independent input | Slow row lookup ($O(k)$), stores duplicates and explicit zeros |
| **CSR** (`CSRMatrix`) | `row_ptr` (`int64`, len $m+1$), `col_idx` (`int64`, len $\text{nnz}$), `values` (`float64`, len $\text{nnz}$) | $16 \cdot \text{nnz} + 8(m + 1)$ B | $O(1)$ row boundaries, $O(\log k_i)$ lookup, $O(k_i)$ row sum, $O(m+\text{nnz})$ SpMV kernel, compact for sparse matrices | Expensive dynamic insertion, overhead exceeds Dense when density $> d_{\text{threshold}}$ |
| **Dense** (baseline / reference) | 2D contiguous `float64` array of shape $(m, n)$ | $8mn$ B | $O(1)$ random access, SIMD/BLAS-friendly `D @ x`, smaller than CSR when dense | Infeasible memory for large sparse matrices ($10^5 \times 10^5 \Rightarrow 80$ GB) |

**Exact Theoretical Storage-Payload Crossover Threshold:** Setting $16 \cdot \text{nnz} + 8(m+1) = 8mn$ gives $d_{\text{threshold}} = \frac{mn - m - 1}{2mn}$, which approaches **50%** as $m, n$ grow.
- **Scope:** This is a **theoretical array-storage-payload crossover ONLY**, **NOT** a runtime performance crossover (runtime depends on implementation overhead such as Python loops vs. compiled C/BLAS kernels; see Section 1 and `reports/benchmark_report.md`).
- **Assumptions:** `row_ptr` (`int64`, 8 B), `col_idx` (`int64`, 8 B), `values` (`float64`, 8 B), and Dense reference (`float64`, 8 B).
- **Exclusions:** This formula excludes NumPy array metadata, Python object overhead, memory allocator overhead, and actual process RSS; therefore real runtime memory measurements (process RSS) may differ significantly from theoretical payload calculations.

## 0.1 Unified Complexity Summary (Verified from `src/core/`)

| Algorithm / Operation | Core Mechanism | Best Case | Average / Typical | Worst Case | Auxiliary Space | Output Space |
|---|---|---|---|---|---|---|
| **COO → CSR (`from_coo`)** | Parse + stable sort (`argsort`/`lexsort`) + adjacent duplicate aggregation & zero removal + row-count prefix sum | $O(k \log k + m)$ | $O(k \log k + m)$ | $O(k \log k + m)$ | $O(k + m)$ | $O(m + \text{nnz})$ |
| **`get(i, j)`** | `check_index` + lower-bound binary search (`while lo < hi`) on `col_idx[row_ptr[i]:row_ptr[i+1]]` (no early exit on midpoint match) | $O(1)$ *(if $k_i \le 1$)*; $\Theta(\log k_i)$ *(if $k_i \ge 2$)* | $\Theta(\log k_i)$ *(for $k_i \ge 2$)* | $\Theta(\log k_i) \le O(\log \min(n, \text{nnz}))$ | $O(1)$ | $O(1)$ |
| **`row_sum(i)`** | `check_index` + linear traversal over `[row_ptr[i], row_ptr[i+1])` + `isfinite` overflow check | $O(1)$ *(empty row, $k_i = 0$)* | $O(k_i)$ | $O(\min(n, \text{nnz}))$ | $O(1)$ | $O(1)$ |
| **`matvec(x)` — CSR kernel** | Row-major loop over $m$ rows and $\text{nnz}$ entries with overflow check | $O(m)$ *($\text{nnz} = 0$)* | $O(m + \text{nnz})$ | $O(m + \text{nnz})$ | $O(1)$ | $O(m)$ |
| **`matvec(x)` — Complete public call** | `check_vector_1d` (`O(n)` copy & finite check) + CSR kernel | $O(n + m)$ *($\text{nnz} = 0$)* | $O(n + m + \text{nnz})$ | $O(n + m + \text{nnz})$ | $O(n)$ | $O(m)$ |
| **`transpose()`** | 2-pass counting + prefix sum + row-major scatter (no sorting) | $O(m + n + \text{nnz})$ | $O(m + n + \text{nnz})$ | $O(m + n + \text{nnz})$ | $O(n)$ | $O(n + \text{nnz})$ |

> **Why stable sort matters in `from_coo()`:** Floating-point addition is not strictly associative; using stable sort (`kind="stable"` / `np.lexsort`) guarantees that duplicate entries at `(row, col)` are summed in their exact input order before dropping zero sums and rejecting non-finite overflow.

## 1. `matvec(A, x)` – CSR SpMV

Implemented in `CSRMatrix.matvec()` (`src/core/csr.py`) using `check_vector_1d()` (`src/core/_validation.py`).

1. **Input validation (`check_vector_1d`):** checks 1D shape, rejects `bool` / non-numeric dtypes, verifies `len(x) == n_cols`, creates a `float64` copy (`vec`) so the caller's vector is never mutated, and checks `np.all(np.isfinite(vec))`. Scanning and copying all `n_cols` entries takes **O(n_cols)** time and **O(n_cols)** auxiliary space.
2. **CSR computation kernel:** for each row `i`, iterate over `k ∈ [row_ptr[i], row_ptr[i+1])` and accumulate `values[k] * vec[col_idx[k]]` (with `math.isfinite(acc)` overflow check). Zero entries are never touched because they are not stored.

| Scope / Metric | Bound |
|---|---|
| **CSR computation kernel** (after validation) — Time | **O(nnz + n_rows)** |
| **CSR computation kernel** — Auxiliary space (excluding `vec`, `y`) | **O(1)** |
| **Complete public `matvec()` call** — Time | **O(n_cols + nnz + n_rows)** |
| **Complete public `matvec()` call** — Auxiliary space (normalized `vec` copy) | **O(n_cols)** |
| **Complete public `matvec()` call** — Output `y` space | **O(n_rows)** |
| **Complete public `matvec()` call** — Total extra space | **O(n_cols + n_rows)** |

Comparison with dense: dense SpMV is O(n_rows · n_cols). For sparse matrices
(`nnz ≪ n_rows · n_cols`) CSR `matvec` is asymptotically much faster and
requires much less memory, even including the O(n_cols) vector validation pass.

**Algorithmic complexity vs. implementation overhead:** While CSR `matvec` is asymptotically
`O(n_rows + nnz)` vs. Dense `O(n_rows · n_cols)`, our `CSRMatrix.matvec()` executes an explicit
Python loop (~0.2 µs/NNZ in benchmarks), whereas NumPy's dense `D @ x` delegates to compiled
native C/BLAS kernels. Consequently, on small matrices (e.g., `1,000 × 1,000` at 1% or 60% density),
NumPy Dense is faster in wall-clock time despite doing more arithmetic operations; CSR's decisive
advantage at large scale (`100k × 100k`, `1M NNZ`) is memory feasibility (`16.8 MB` vs. `80 GB` dense)
and linear `O(n_rows + nnz)` scaling (verified in `reports/benchmark_report.md`).

Dimension check: `len(x) != n_cols` raises `ValueError` before any CSR work.

## 2. `transpose(A)` – CSR → CSR

Classic two-pass transpose (implemented in `CSRMatrix.transpose()` in `src/core/csr.py`):

1. **Count pass** – initialize `row_counts` of length `n_cols` in `O(n_cols)`, then walk
   `col_idx` and increment `row_counts[j]` for each stored column `j` in `O(nnz)`.
2. **Prefix sum** – build `row_ptr_t` (length `n_cols + 1`) from `row_counts` in `O(n_cols)`.
3. **Scatter pass** – iterate over all `n_rows` rows of `A` in ascending order `i = 0..n_rows-1`,
   and for each entry `(i, j, v)` in `[row_ptr[i], row_ptr[i+1])`, write `i` and `v` into the
   next free slot of row `j` of `A^T` (tracked by `cursor`). Because the outer loop visits all
   `n_rows` rows (including empty rows) and the inner loop processes all `nnz` entries, this
   phase takes `O(n_rows + nnz)`.

| Metric | Bound |
|---|---|
| Time | **O(n_rows + n_cols + nnz)** |
| Auxiliary space (`row_counts`, `cursor`) | **O(n_cols)** |
| Output CSR space (`row_ptr_t`, `col_idx_t`, `values_t`) | **O(n_cols + nnz)** |
| Total space (auxiliary + output) | **O(n_cols + nnz)** |

Why this preserves CSR invariants of `A^T`:
- `row_ptr_t` starts at 0, ends at `nnz`, is non-decreasing (from prefix sum).
- Within each row of `A^T` (i.e., each column of `A`), entries are written in
  increasing order of `i` because the scatter walk visits `A` in row-major
  order, so `col_idx_t` is strictly increasing per row.

This avoids the O(n_rows · n_cols) dense-transpose cost.

## 3. Correctness on the shared sample

Matrix `A` (`3×4`), `row_ptr=[0,1,1,3]`, `col_idx=[2,0,3]`, `values=[5,2,7]`,
`x=[1,2,3,4]`:

- `A x = [5·3, 0, 2·1 + 7·4] = [15, 0, 30]` ✓
- `A^T` (`4×3`) is `row_ptr=[0,1,1,2,3]`, `col_idx=[2,0,2]`, `values=[2,5,7]` ✓
- `(A^T)^T == A` ✓ (verified in `tests/test_operations.py` and `tests/test_integration.py`)

## 4. Review checklist for TV4's CSR core

Status legend: **Verified** (confirmed in current source and passing tests),
**Not applicable**, **Deferred** (scheduled for Week 2), **Not verified**.

- [x] **Verified** — `row_ptr` length == `n_rows + 1`, starts at 0, ends at `nnz`, non-decreasing (`src/core/csr.py::_check_invariants`, `tests/test_csr_matrix.py`).
- [x] **Verified** — `col_idx` strictly increasing within each row; `0 <= col_idx[k] < n_cols` (`src/core/csr.py::_check_invariants`, `tests/test_csr_matrix.py`).
- [x] **Verified** — `len(col_idx) == len(values) == nnz` (`src/core/csr.py::_check_invariants`, `tests/test_csr_matrix.py`).
- [x] **Verified** — Duplicate COO coordinates: values summed in input order, zero sums dropped, overflow rejected (`src/core/conversion.py::_aggregate_duplicates`, `tests/test_conversion.py`).
- [x] **Verified** — Unsorted COO input handled via stable sort before assembling (`src/core/conversion.py::_sort_coo_entries`, `tests/test_conversion.py`).
- [x] **Verified** — Empty matrix with valid positive dimensions (`n_rows >= 1`, `n_cols >= 1`, `nnz == 0`) and all-zero-rows cases handled; `0×0` / `0×n` / `m×0` rejected with `ValueError` (`src/core/_validation.py`, `src/io/reader.py`, `tests/test_conversion.py`, `tests/test_csr_matrix.py`, `tests/test_reader.py`).
- [x] **Verified** — `get(i, j)` raises `IndexError` on out-of-range or non-integer/bool indices, returns `0.0` for missing entries (`src/core/csr.py::get`, `tests/test_csr_matrix.py`).
- [x] **Verified** — `row_sum(i)` works for empty rows (returns `0.0`), raises `IndexError` on invalid row indices, and raises `ValueError` on `float64` overflow (`src/core/csr.py::row_sum`, `tests/test_csr_matrix.py`).
- [x] **Verified** — `dtype`: `row_ptr`/`col_idx` are `int64`, `values` are `float64` (`src/core/conversion.py`, `src/core/csr.py::_frozen_array`, `tests/test_conversion.py`, `tests/test_csr_matrix.py`).
- [x] **Verified** — End-to-end GUI integration with `src/io/reader.py`, `src/io/csr_store.py`, and `CSRMatrix` (`src/gui/app.py`, `src/gui/state.py`, `src/gui/heatmap.py`, verified by headless GUI tests `tests/test_gui_*.py`; historical Week 1 prototype backend was removed in Cleanup 1).
