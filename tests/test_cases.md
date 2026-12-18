# Test Cases – Sparse Matrix Computation Engine
- Run oracle scenario tests: `python -m pytest -v tests/test_operations_prototype.py`
- Run full test suite: `python -m pytest -v`

## Conventions
| Rule | Value |
|---|---|
| Indexing | 0-based |
| Dtypes | `row_ptr`, `col_idx`: `int64` · `values`: `float64` |
| Duplicate coordinates | values are **added**; a sum equal to exactly `0` is **removed** |
| Missing element | `get` returns `0` |
| Invalid index (negative, `>=` size, or `bool`/non-int) in `get` / `row_sum`; out-of-range integer COO coordinate | `IndexError` |
| Invalid dimensions (`< 1` or `bool`/non-int), non-integer COO index, `NaN`/`inf`/`-inf`, wrong `x` length | `ValueError` |
| Float comparison | `np.allclose` / `math.isclose`, `rtol=1e-9`, `atol=1e-12` |

## Hand-calculation formulas

```
CSR:        row_ptr[0] = 0,  row_ptr[i+1] = row_ptr[i] + (non-zeros in row i)
get(i,j):   search j in col_idx[row_ptr[i] : row_ptr[i+1]], else 0
row_sum(i): sum of values[row_ptr[i] : row_ptr[i+1]]
matvec:     y[i] = sum over k in [row_ptr[i], row_ptr[i+1]) of values[k] * x[col_idx[k]]
transpose:  A (m x n) -> A^T (n x m); row j of A^T = column j of A, rows of A visited in order
```

## Summary

| TC | Scenario | Matrix | Edge case covered |
|---|---|---|---|
| TC01 | Shared sample | 3×4 | group baseline |
| TC02 | Empty matrix | 4×5 | `nnz = 0` |
| TC03 | Zero rows | 5×4 | first, middle and last row empty |
| TC04 | Negative values | 3×3 | negative inputs and results |
| TC05 | Duplicates added | 3×3 | merge by addition |
| TC06 | Duplicates cancel | 3×3 | zero-sum removed |
| TC07 | Single non-zero | 1×1 and 5×5 | exactly one entry |
| TC08 | Unsorted entries + errors | 3×4 | normalisation, `IndexError`, `ValueError` |

---

## TC01 – Shared sample matrix (3×4)

**Input:** `n_rows=3, n_cols=4`, `entries=[(0,2,5), (2,0,2), (2,3,7)]`, `x=[1,2,3,4]`

```
[0 0 5 0]
[0 0 0 0]
[2 0 0 7]
```

| Expected CSR | |
|---|---|
| `row_ptr` | `[0, 1, 1, 3]` |
| `col_idx` | `[2, 0, 3]` |
| `values` | `[5.0, 2.0, 7.0]` |

| Operation | Working | Expected |
|---|---|---|
| `get(2,3)` / `get(0,0)` | row 2 holds cols `[0,3]` → 7; row 0 holds `[2]` → none | `7` / `0` |
| `row_sum(0,1,2)` | `5`; empty; `2+7` | `5, 0, 9` |
| `matvec(x)` | `5·3`; `0`; `2·1 + 7·4` | `[15, 0, 30]` |
| `transpose()` (4×3) | col 0 → `(2,2)`; col 1 → none; col 2 → `(0,5)`; col 3 → `(2,7)` | `row_ptr=[0,1,1,2,3]`, `col_idx=[2,0,2]`, `values=[2,5,7]` |

## TC02 – Empty matrix (4×5)

**Input:** `n_rows=4, n_cols=5`, `entries=[]`, `x=[1,2,3,4,5]`

| Expected CSR | |
|---|---|
| `row_ptr` | `[0, 0, 0, 0, 0]` |
| `col_idx`, `values` | `[]`, `[]` (`nnz = 0`) |

| Operation | Expected |
|---|---|
| `get(0,0)`, `get(3,4)` | `0`, `0` |
| `row_sum(0..3)` | `[0, 0, 0, 0]` |
| `matvec(x)` | `[0, 0, 0, 0]` (length `n_rows`) |
| `transpose()` (5×4) | `row_ptr=[0,0,0,0,0,0]`, `col_idx=[]`, `values=[]` |

## TC03 – Zero rows (5×4)

**Input:** `n_rows=5, n_cols=4`, `entries=[(1,1,2), (1,3,4), (3,0,6)]`, `x=[1,2,3,4]`

```
[0 0 0 0]   row 0 empty (first)
[0 2 0 4]
[0 0 0 0]   row 2 empty (middle)
[6 0 0 0]
[0 0 0 0]   row 4 empty (last)
```

| Expected CSR | |
|---|---|
| `row_ptr` | `[0, 0, 2, 2, 3, 3]` (empty row ⇒ equal consecutive pointers) |
| `col_idx` | `[1, 3, 0]` |
| `values` | `[2, 4, 6]` |

| Operation | Working | Expected |
|---|---|---|
| `get(1,3)`, `get(3,0)`, `get(0,0)`, `get(4,3)` | | `4, 6, 0, 0` |
| `row_sum(0..4)` | `0; 2+4; 0; 6; 0` | `[0, 6, 0, 6, 0]` |
| `matvec(x)` | `y1 = 2·2 + 4·4 = 20`, `y3 = 6·1 = 6` | `[0, 20, 0, 6, 0]` |
| `transpose()` (4×5) | col 0 → `(3,6)`; col 1 → `(1,2)`; col 2 → none; col 3 → `(1,4)` | `row_ptr=[0,1,2,2,3]`, `col_idx=[3,1,1]`, `values=[6,2,4]` |

## TC04 – Negative values (3×3)

**Input:** `n_rows=3, n_cols=3`, `entries=[(0,0,-1), (0,2,2), (1,1,-3), (2,0,4), (2,2,-5)]`, `x=[1,2,3]`

```
[-1  0  2]
[ 0 -3  0]
[ 4  0 -5]
```

| Expected CSR | |
|---|---|
| `row_ptr` | `[0, 2, 3, 5]` |
| `col_idx` | `[0, 2, 1, 0, 2]` |
| `values` | `[-1, 2, -3, 4, -5]` |

| Operation | Working | Expected |
|---|---|---|
| `get(1,1)`, `get(2,2)`, `get(0,1)` | | `-3, -5, 0` |
| `row_sum(0..2)` | `-1+2; -3; 4-5` | `[1, -3, -1]` |
| `matvec(x)` | `-1+6; -6; 4-15` | `[5, -6, -11]` |
| `transpose()` | col 0 → `(0,-1),(2,4)`; col 1 → `(1,-3)`; col 2 → `(0,2),(2,-5)` | `row_ptr=[0,2,3,5]`, `col_idx=[0,2,1,0,2]`, `values=[-1,4,-3,2,-5]` |

## TC05 – Duplicate coordinates are added (3×3)

**Input:** `n_rows=3, n_cols=3`, `entries=[(0,1,2), (0,1,3), (1,0,1), (2,2,4), (2,2,-1)]`, `x=[1,2,3]`  
Merge: `(0,1) = 2+3 = 5`, `(1,0) = 1`, `(2,2) = 4-1 = 3` → `nnz = 3`.

```
[0 5 0]
[1 0 0]
[0 0 3]
```

| Expected CSR | |
|---|---|
| `row_ptr` | `[0, 1, 2, 3]` |
| `col_idx` | `[1, 0, 2]` |
| `values` | `[5, 1, 3]` |

| Operation | Working | Expected |
|---|---|---|
| `get(0,1)`, `get(2,2)`, `get(1,0)` | | `5, 3, 1` |
| `row_sum(0..2)` | | `[5, 1, 3]` |
| `matvec(x)` | `5·2; 1·1; 3·3` | `[10, 1, 9]` |
| `transpose()` | col 0 → `(1,1)`; col 1 → `(0,5)`; col 2 → `(2,3)` | `row_ptr=[0,1,2,3]`, `col_idx=[1,0,2]`, `values=[1,5,3]` |

## TC06 – Duplicates cancel to zero (3×3)

**Input:** `n_rows=3, n_cols=3`, `entries=[(0,0,2), (0,0,-2), (1,1,3), (2,2,1.5), (2,2,-1.5), (2,0,4)]`, `x=[1,2,3]`  
Merge: `(0,0) = 0` → removed; `(2,2) = 0` → removed; `(1,1) = 3`; `(2,0) = 4` → `nnz = 2`, row 0 becomes a zero row.

```
[0 0 0]
[0 3 0]
[4 0 0]
```

| Expected CSR | |
|---|---|
| `row_ptr` | `[0, 0, 1, 2]` |
| `col_idx` | `[1, 0]` |
| `values` | `[3, 4]` (no stored zero) |

| Operation | Working | Expected |
|---|---|---|
| `get(0,0)`, `get(2,2)`, `get(1,1)`, `get(2,0)` | | `0, 0, 3, 4` |
| `row_sum(0..2)` | | `[0, 3, 4]` |
| `matvec(x)` | `0; 3·2; 4·1` | `[0, 6, 4]` |
| `transpose()` | col 0 → `(2,4)`; col 1 → `(1,3)`; col 2 → none | `row_ptr=[0,1,2,2]`, `col_idx=[2,1]`, `values=[4,3]` |

## TC07 – Matrix with a single non-zero

### TC07a – 1×1
**Input:** `n_rows=1, n_cols=1`, `entries=[(0,0,3)]`, `x=[2]`

| Expected CSR | `row_ptr=[0,1]`, `col_idx=[0]`, `values=[3]` |
|---|---|

| Operation | Expected |
|---|---|
| `get(0,0)` / `row_sum(0)` | `3` / `3` |
| `matvec(x)` | `[6]` |
| `transpose()` | same: `row_ptr=[0,1]`, `col_idx=[0]`, `values=[3]` |

### TC07b – 5×5
**Input:** `n_rows=5, n_cols=5`, `entries=[(3,1,7)]`, `x=[1,2,3,4,5]`

| Expected CSR | `row_ptr=[0,0,0,0,1,1]`, `col_idx=[1]`, `values=[7]` |
|---|---|

| Operation | Working | Expected |
|---|---|---|
| `get(3,1)`, `get(1,3)`, `get(3,0)` | no symmetry assumed | `7, 0, 0` |
| `row_sum(0..4)` | | `[0, 0, 0, 7, 0]` |
| `matvec(x)` | `y3 = 7·x[1] = 14` | `[0, 0, 0, 14, 0]` |
| `transpose()` | entry moves to `(1,3)` | `row_ptr=[0,0,1,1,1,1]`, `col_idx=[3]`, `values=[7]` |

## TC08 – Unsorted entries and exceptions

### TC08a – Unsorted COO entries
**Input:** `n_rows=3, n_cols=4`, `entries=[(2,3,7), (0,2,5), (2,0,2)]` (TC01 matrix, shuffled), `x=[1,2,3,4]`  
**Expected:** identical to TC01 – CSR `row_ptr=[0,1,1,3]`, `col_idx=[2,0,3]`, `values=[5,2,7]`; `matvec = [15,0,30]`; `row_sum = [5,0,9]`; transpose as in TC01.

### TC08b – Exceptions (3×4 shared sample)

| Call | Expected |
|---|---|
| `get(-1,0)`, `get(0,-1)`, `get(3,0)`, `get(0,4)`, `get(3,4)` | `IndexError` |
| `row_sum(-1)`, `row_sum(3)` | `IndexError` |
| `from_coo(0,3,[])`, `from_coo(3,0,[])`, `from_coo(-1,3,[])` | `ValueError` |
| `from_coo(3,4,[(3,0,1.0)])`, `[(0,4,1.0)]`, `[(-1,0,1.0)]` (index out of range) | `IndexError` |
| `from_coo(3,4,[(0,0,nan)])`, `[(0,0,inf)]`, `[(0,0,-inf)]` | `ValueError` |
| `matvec([])`, `matvec([1,2,3])`, `matvec([1,2,3,4,5])` (need length 4) | `ValueError` |

---

## CSR invariants checked on every expected CSR

1. `len(row_ptr) == n_rows + 1` 2. `row_ptr[0] == 0` 3. `row_ptr` non-decreasing 4. `len(col_idx) == len(values) == nnz` 5. `row_ptr[-1] == nnz` 6. `col_idx` strictly increasing within each row 7. `values` non-zero and finite.

## Mapping to tests

> **Lưu ý phân biệt quan trọng:** `tests/test_operations_prototype.py` (TC01–TC08) gọi `check_dense_reference()` và `check_error_rules()` trên **`DenseReference`** — tức là kiểm chứng **test oracle**, **không** trực tiếp kiểm thử `CSRMatrix`. Việc kiểm thử implementation thật nằm ở các file test chuyên biệt bên dưới.

| Nhóm kiểm thử | File test | Đối tượng kiểm chứng thực tế |
|---|---|---|
| Dense Reference oracle scenarios (TC01–TC08) | `tests/test_operations_prototype.py` | `DenseReference` trong `tests/reference_dense.py` (không test `CSRMatrix`) |
| Actual COO → CSR conversion | `tests/test_conversion.py` | `coo_to_csr_arrays()` trong `src/core/conversion.py` |
| CSR invariants & basic operations | `tests/test_csr_matrix.py` | `CSRMatrix` (`__init__`, 7 invariants, `get`, `row_sum`, `to_dense`) trong `src/core/csr.py` |
| `matvec` & `transpose` operations | `tests/test_operations.py` | `CSRMatrix.matvec()` và `CSRMatrix.transpose()` (gồm randomized & algebraic tests) |
| IO → Core integration | `tests/test_integration.py` | Chuỗi `read_coo()` → `CSRMatrix.from_coo()` → `get` / `row_sum` / `matvec` / `transpose` |
| CSV parser & invalid fixtures | `tests/test_reader.py` | `read_coo()` và `COOData` trong `src/io/reader.py` |
| GUI mock backend (Week 1 prototype) | `tests/test_gui_mock_backend.py` | `MockCSR` và `run_operation()` trong `src/gui/mock_backend.py` |