# CSR Core (TV4 & TV5)

Lưu ma trận thưa dạng CSR, chuyển đổi COO → CSR và thực hiện các phép toán lõi.
**Trạng thái:** hoàn chỉnh `CSRMatrix`, `from_coo`, `get`, `row_sum`, `matvec`, `transpose`, `to_dense`.

## Chạy kiểm thử

```bash
pip install -r requirements.txt     # numpy, matplotlib, pytest
python -m pytest tests/test_conversion.py tests/test_csr_matrix.py tests/test_operations.py tests/test_integration.py -v
```

Chạy từ thư mục gốc repo. Yêu cầu Python 3.11+.

## Cách dùng

```python
from src.core import CSRMatrix

A = CSRMatrix.from_coo(3, 4, [(0, 2, 5), (2, 0, 2), (2, 3, 7)])

A.get(2, 3)                  # 7.0
A.get(0, 0)                  # 0.0  (vị trí hợp lệ nhưng không được lưu)
A.row_sum(2)                 # 9.0
A.matvec([1, 2, 3, 4])       # array([15.,  0., 30.])  (dtype=float64, shape=(3,))
AT = A.transpose()           # CSRMatrix(shape=(4, 3), nnz=3)
AT.row_ptr                   # array([0, 1, 1, 2, 3])
AT.col_idx                   # array([2, 0, 2])
AT.values                    # array([2., 5., 7.])
A.to_dense()                 # chỉ dùng để kiểm tra nhanh / test quy mô nhỏ (GUI không gọi hàm này)
```

`entries` có thể ở thứ tự bất kỳ. Entry trùng tọa độ được cộng theo thứ tự input, tổng bằng 0 thì bị bỏ.

## Ví dụ kiểm tra (ma trận mẫu `3 × 4`)

| Operation | Tham số | Kết quả |
|---|---|---|
| `get` | `i=2, j=3` | `7.0` |
| `get` | `i=0, j=0` | `0.0` |
| `row_sum` | `i=0` / `i=1` | `5.0` / `0.0` |
| `matvec` | `x=[1, 2, 3, 4]` | `[15.0, 0.0, 30.0]` (`float64`) |
| `transpose` | — | `shape=(4, 3)`, `row_ptr=[0, 1, 1, 2, 3]`, `col_idx=[2, 0, 2]`, `values=[2.0, 5.0, 7.0]` |
| `from_coo` | trùng `(0,1,2), (0,1,3)` | `get(0, 1) == 5.0` |
| `from_coo` | triệt tiêu `(0,0,2), (0,0,-2)` | không lưu, `nnz` giảm 1 |

## Cấu trúc

| File | Vai trò |
|---|---|
| `csr.py` | `CSRMatrix` chính thức: invariants, khóa thuộc tính & mảng read-only, `from_coo`, `get`, `row_sum`, `matvec`, `transpose`, `to_dense` |
| `conversion.py` | `coo_to_csr_arrays`: validate và chuẩn hoá COO thành `(row_ptr, col_idx, values)` |
| `_validation.py` | Helper dùng chung: `check_dimension`, `check_index`, `check_vector_1d`, `contains_bool` |
| `__init__.py` | Export công khai `CSRMatrix` |

## Lỗi (theo `MATRIX_CONVENTIONS.md`)

| Tình huống | Lỗi |
|---|---|
| Kích thước `< 1` hoặc không phải số nguyên (`bool`, float, chuỗi, `None`) | `ValueError` |
| COO entry sai cấu trúc, chứa `bool`/phi số, hoặc COO index không biểu diễn số nguyên hợp lệ (`2.5`, `NaN`, `inf`) | `ValueError` |
| Value không hữu hạn (`NaN`, `±inf`) hoặc tổng duplicate / phép tính `row_sum`, `matvec` tràn thành không hữu hạn | `ValueError` |
| CSR arrays vi phạm invariants, sai dtype/`bool`, hoặc vector `matvec` sai chiều/độ dài/kiểu/`NaN`/`inf` | `ValueError` |
| COO coordinate nguyên nằm ngoài dimensions | `IndexError` |
| `get()` / `row_sum()` nhận index không phải số nguyên (`bool`, `1.0`) hoặc nằm ngoài phạm vi | `IndexError` |

## Đảm bảo về tính bất biến (Immutability Guarantees)

- `CSRMatrix` chặn gán lại hoặc xóa thuộc tính (`__setattr__`, `__delattr__` raise `AttributeError`).
- `_frozen_array()` luôn tạo bản sao mảng NumPy riêng và đặt `array.flags.writeable = False`, giúp ngăn sửa nhầm dữ liệu trực tiếp (ví dụ `A.values[0] = 0` raise `ValueError`).
- **Giới hạn đã xác minh:** đây là cơ chế bảo vệ chống sửa nhầm trên NumPy; mã nguồn cố ý vẫn có thể bật lại quyền ghi bằng `A.values.setflags(write=True)`. Không cần cơ chế immutable phức tạp hơn cho phạm vi hiện tại (có thể xem xét sau nếu cần).

## Tích hợp

- **TV4 & TV5:** cùng dùng một lớp `CSRMatrix` duy nhất trong `src/core/csr.py` (`from src.core import CSRMatrix`).
- **TV1 (GUI):** dùng `A.shape`, `A.nnz`, `A.row_ptr`, `A.col_idx`, `A.values`, `A.get`, `A.row_sum`, `A.matvec`, và `A.transpose`.
- **TV3 (Input):** trả về list `(row, col, value)` hoặc mảng NumPy shape `(m, 3)` rồi gọi `CSRMatrix.from_coo` (và đọc/ghi trực tiếp CSR `.npz` qua `src/io/csr_store.py`).

### Phân biệt 4 vai trò liên quan đến Dense & Trực quan hóa

1. **Trực quan hóa thưa (`src/gui/heatmap.py`):** đọc trực tiếp `row_ptr`, `col_idx`, `values` — **không** gọi `A.to_dense()`.
2. **Kiểm chứng đối chiếu Dense (`tests/reference_dense.py` và kiểm chứng nhỏ trên GUI với $m \cdot n \le 40{,}000$):** dựng mảng Dense `float64` độc lập để đối chiếu sai số (`rtol=1e-9, atol=1e-12`), không thay thế kết quả CSR.
3. **Kiểm tra ma trận nhỏ (`A.to_dense()`):** chỉ là tiện ích gỡ lỗi / kiểm thử cho ma trận nhỏ; có giới hạn tránh OOM và không dùng trong luồng tính toán hay vẽ heatmap.
4. **Ước lượng bộ nhớ Dense lý thuyết ($8 \cdot m \cdot n$ bytes):** chỉ là công thức phân tích cho `float64`, **không** cấp phát mảng Dense.
