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
| Core edge cases (Week 2) | `tests/test_core_edge_cases.py` | `CSRMatrix.get/row_sum/from_coo`, read-only, invariants (xem mục Week 2 bên dưới) |
| I/O edge cases (Week 2) | `tests/test_io_edge_cases.py` | `read_coo()`: chuỗi float nguyên (`"1.0"`), file không phải UTF-8, thư mục, `1e999`, index rất lớn |
| CSR NPZ persistence | `tests/test_csr_store.py` | `save_csr()` và `load_csr()` trong `src/io/csr_store.py` (round-trip, 100k×100k / 1M NNZ, corrupt/invalid NPZ) |
| GUI Nonzero Pattern & Theme | `tests/test_gui_heatmap.py` | `draw_heatmap()` và bảng màu `src/gui/theme.py` (Exact Grid, Enlarged Markers, Disabled, Input A vs Result Aᵀ) |
| GUI helpers, state & `matvec` | `tests/test_gui_helpers.py` | Helper chuyển đổi/format, `MatrixState`, kịch bản `demo_cases/`, và luồng `matvec` qua `SparseMatrixApp._run_operation()` |
| GUI CSR Inspector & Row Tracer | `tests/test_gui_csr_inspector.py` | `format_bounded_csr_array()`, `trace_csr_row()`, tách biệt highlight & truy vết trên Input A / Result Aᵀ |
| GUI Dense vs CSR Storage | `tests/test_gui_storage.py` | `compute_storage_comparison()`, `format_bytes()`, thang linear/`log10`, không cấp phát Dense |
| GUI CSR NPZ Open/Save integration | `tests/test_gui_csr_io.py` | Luồng `Mở CSR...` (`load_csr` trực tiếp), `Lưu CSR...` (`displayed_matrix`), hủy dialog, lỗi I/O, không gọi `to_dense()` |

---

## Week 2 – Core / I-O edge cases

Các test này kiểm thử implementation thật (`CSRMatrix`, `read_coo`), bổ sung cho test Tuần 1. Mỗi ID ứng với đúng một hàm test.
Chạy: `python -m pytest -v tests/test_core_edge_cases.py tests/test_io_edge_cases.py`.

### Ma trận dùng chung trong các ví dụ

**Ma trận mẫu 3×4** (chính là TC01): `n_rows=3, n_cols=4`, `entries=[(0,2,5), (2,0,2), (2,3,7)]` → `row_ptr=[0,1,1,3]`, `col_idx=[2,0,3]`, `values=[5.0,2.0,7.0]`. Dùng trong W2-C01, C02, C03, C11.

**Ma trận 3×3 một phần tử** (dùng trong W2-C14): `entries=[(1,1,5)]` → `row_ptr=[0,0,1,1]`, `col_idx=[1]`, `values=[5.0]`.

```
[0 0 0]
[0 5 0]
[0 0 0]
```

### Core – `tests/test_core_edge_cases.py`

| ID | Test function | Input / call cụ thể | Expected | Ghi chú |
|---|---|---|---|---|
| W2-C01 | `test_get_non_integer_column_raises_index_error` | ma trận mẫu 3×4; `A.get(0, j)` với `j` = `0.5`, `1.0`, `np.float64(1.0)`, `nan`, `inf`, `None`, `"1"` | `IndexError` (cả 7 ca) | Cột `j` là float/không phải số nguyên; test cũ chỉ thử float ở vị trí hàng `i` |
| W2-C02 | `test_get_and_row_sum_accept_numpy_integers` | ma trận mẫu; `A.get(np.int64(2), np.uint8(3))`; `A.row_sum(np.int32(2))` | `7.0`; `9.0` | Kiểu số nguyên NumPy được nhận |
| W2-C03 | `test_get_and_row_sum_reject_numpy_bool` | ma trận mẫu; `A.get(np.True_, 0)`; `A.get(0, np.False_)`; `A.row_sum(np.True_)` | `IndexError` (cả 3 lời gọi) | `np.bool_` bị từ chối |
| W2-C04 | `test_from_coo_accepts_numpy_integer_dimensions_and_rejects_numpy_bool` | `from_coo(np.int64(3), np.int32(4), [(0,2,5),(2,0,2),(2,3,7)])`; `from_coo(np.True_, 3, [])` | `shape == (3, 4)`; `ValueError` | Dimension kiểu NumPy |
| W2-C05 | `test_from_coo_float_index_just_below_2_pow_53_is_kept_exactly` | `from_coo(1, 2**53, [(0, float(2**53-1), 1.5)])` | `col_idx == [9007199254740991]`; `get(0, 2**53-1) == 1.5` | `2**53-1` là cột lớn nhất float64 còn biểu diễn chính xác |
| W2-C06 | `test_from_coo_large_python_int_index_is_not_rounded_through_float` | `from_coo(1, 2**61, [(0, col, 1.5)])` với `col` = `2**60` và `2**60 + 1` | `col_idx == [col]` (cả 2 ca) | `2**60+1` mà bị ép float sẽ thành `2**60` |
| W2-C07 | `test_from_coo_negative_integral_float_is_out_of_range` | `from_coo(3, 4, [(-1.0, 0, 1)])` và `from_coo(3, 4, [(0, -1.0, 1)])` | `IndexError` | `-1.0` hợp lệ về kiểu nhưng ngoài biên |
| W2-C08 | `test_from_coo_negative_zero_index_is_column_zero` | `from_coo(2, 2, [(0, -0.0, 2.0)])` | `col_idx == [0]`; `get(0, 0) == 2.0` | `-0.0 == 0` |
| W2-C09 | `test_from_coo_rejects_complex_and_none_values` | `from_coo(3, 4, [(0, 0, value)])` với `value` = `1+2j` và `None` | `ValueError` (cả 2 ca) | Hai kiểu đi hai nhánh khác nhau trong `conversion.py` |
| W2-C10 | `test_from_coo_intermediate_overflow_raises_even_if_true_sum_is_finite` | `from_coo(1, 1, [(0,0,1e308), (0,0,1e308), (0,0,-1e308)])` | `ValueError` | `1e308 + 1e308 = inf`, trừ `1e308` vẫn là `inf` |
| W2-C11 | `test_csr_arrays_are_read_only_for_matrix_and_its_transpose` | ma trận mẫu `A` và `A.transpose()`; mỗi mảng `row_ptr`, `col_idx`, `values`; gán `arr[0] = arr[0]` | `flags.writeable is False`; gán → `ValueError` (6 ca) | Test cũ chỉ kiểm `values` của `A` |
| W2-C12 | `test_invariant_checker_catches_a_broken_matrix` | đối tượng giả: `shape=(1,3)`, `row_ptr=[0,2]`, `col_idx=[1,1]`, `values=[1.0,2.0]` | `assert_csr_invariants(...)` ném `AssertionError` | Cột trùng trong một hàng; chứng minh checker ở C13 không "pass mù" |
| W2-C13 | `test_random_from_coo_and_transpose_satisfy_invariants_and_match_dense` | `random_entries_with_duplicates(n_rows, n_cols, n_entries, seed)` với `(1,1,5,0)`, `(5,7,40,1)`, `(10,3,60,2)`, `(30,30,300,3)`; `A = from_coo(...)`, `At = A.transpose()` | checker độc lập đúng trên `A` và `At`; 3 mảng bằng `DenseReference.to_csr_arrays()` và `.transpose().to_csr_arrays()` (4 ca) | Giá trị nguyên nhỏ (-3..3) nên cộng float chính xác, so từng bit được |
| W2-C14 | `test_integral_float_index_is_treated_differently_by_each_entry_point` | ma trận 3×3 một phần tử: (a) file `3,3\n1.0,1,5\n` qua `read_coo`; (b) `from_coo(3, 3, [(1.0, 1.0, 5)])`; (c) `A.get(1.0, 1)`; (d) `A.row_sum(1.0)` | (a) `ValueError`; (b) nhận, `get(1, 1) == 5.0`; (c) `IndexError`; (d) `IndexError` | Cùng một giá trị 1.0 nhưng 3 cửa vào có quy tắc khác nhau (contract §3) |

### I/O – `tests/test_io_edge_cases.py`

| ID | Test function | Input / call cụ thể | Expected | Ghi chú |
|---|---|---|---|---|
| W2-I01 | `test_row_index_integral_float_text_raises_value_error` | file `3,3\n1.0,0,5\n` | `ValueError` | `"1.0"` là chuỗi, không phải số nguyên chuẩn |
| W2-I02 | `test_col_index_integral_float_text_raises_value_error` | file `3,3\n0,1.0,5\n` | `ValueError` | Như I01, ở vị trí col |
| W2-I03 | `test_header_dimension_integral_float_text_raises_value_error` | file chỉ có header `1.0,4` và file chỉ có header `3,1.0` | `ValueError` (2 ca) | Header parse riêng với entry |
| W2-I04 | `test_non_utf8_file_raises_unicode_decode_error` | file ghi bytes của `"3,4\n0,2,5 é\n"` mã hoá `latin-1`; file ghi bytes của `"3,4\n0,2,5\n"` mã hoá `utf-16` | `UnicodeDecodeError`; `isinstance(exc, ValueError)` đúng; `isinstance(exc, OSError)` sai (2 ca) | Contract §7: kế thừa `ValueError`, không phải `OSError` |
| W2-I05 | `test_directory_path_raises_os_error` | `read_coo(tmp_path)` (truyền một thư mục) | `OSError` | Windows: `PermissionError`; Linux: `IsADirectoryError` |
| W2-I06 | `test_value_overflowing_float_raises_value_error` | file `3,3\n0,0,1e999\n` và file `3,3\n0,0,-1e999\n` | `ValueError` (2 ca) | `float("1e999")` cho ra `inf` |
| W2-I07 | `test_huge_row_index_raises_index_error` | file `3,3\n{big},0,5\n` với `big` = 30 chữ số `9` và `-` + 30 chữ số `9` | `IndexError` (2 ca) | `int()` không tràn, nên bị chặn bởi kiểm tra biên |
| W2-I08 | `test_huge_col_index_raises_index_error` | file `3,3\n0,{big},5\n` với `big` như I07 | `IndexError` (2 ca) | Như I07, ở vị trí col |