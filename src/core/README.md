# CSR Core - Week 1 (TV4: anhdaden)

Lưu ma trận thưa dạng CSR và chuyển đổi COO → CSR.
**Trạng thái:** hoàn chỉnh `CSRMatrix`, `from_coo`, `get`, `row_sum`. Chưa có `matvec`, `transpose` (TV5).

## Chạy

```bash
pip install -r requirements.txt     # numpy, pytest
python -m pytest tests/test_csr_core.py -v
```

Chạy từ thư mục gốc repo. Yêu cầu Python 3.11+.

## Cách dùng

```python
from src.core import CSRMatrix

A = CSRMatrix.from_coo(3, 4, [(0, 2, 5), (2, 0, 2), (2, 3, 7)])

A.get(2, 3)      # 7.0
A.get(0, 0)      # 0.0  (vị trí hợp lệ nhưng không được lưu)
A.row_sum(2)     # 9.0
A.row_ptr        # [0 1 1 3]
A.col_idx        # [2 0 3]
A.values         # [5. 2. 7.]
```

`entries` có thể ở thứ tự bất kỳ. Entry trùng tọa độ được cộng lại, tổng bằng 0 thì bị bỏ.

## Ví dụ kiểm tra (ma trận mẫu)

| Operation | Tham số | Kết quả |
|---|---|---|
| get | i=2, j=3 | 7 |
| get | i=0, j=0 | 0 |
| row_sum | i=0 | 5 |
| row_sum | i=1 | 0 |
| from_coo | entries trùng `(0,1,2), (0,1,3)` | `get(0, 1) = 5` |
| from_coo | entries triệt tiêu `(0,0,2), (0,0,-2)` | không lưu, `nnz` giảm 1 |

## Cấu trúc

| File | Vai trò |
|---|---|
| `csr.py` | `CSRMatrix`: kiểm tra invariant, `from_coo`, `get`, `row_sum`, `shape`, `nnz`, `to_dense` |
| `conversion.py` | `coo_to_csr_arrays`: chuẩn hoá COO thành `row_ptr`, `col_idx`, `values` |
| `_validation.py` | Kiểm tra kích thước, index; lớp lỗi `COOIndexError` |

## Lỗi

| Tình huống | Lỗi |
|---|---|
| Kích thước < 1 (ma trận 0 chiều không hỗ trợ), kích thước là `bool`, entry sai dạng, value NaN/inf, tổng tràn | `ValueError` |
| Entry nằm ngoài ma trận; `get` / `row_sum` với index sai (kể cả `bool`) | `IndexError` |

## Tích hợp

- **TV5:** đọc `row_ptr`, `col_idx`, `values` (chỉ đọc); tạo kết quả bằng `CSRMatrix(n_rows, n_cols, row_ptr, col_idx, values)`.
- **TV1:** dùng `A.shape` và `A.to_dense()` (chỉ để vẽ heatmap) thay cho `MockCSR`.
- **TV3:** trả về list `(row, col, value)` hoặc mảng NumPy shape `(m, 3)` rồi gọi `CSRMatrix.from_coo`.
