# GUI Prototype - Week 1 (TV1: Mai Hoàng Gia Bảo)

Giao diện Tkinter cho Sparse Matrix Computation Engine.
**Trạng thái:** prototype dùng dữ liệu mock (ma trận mẫu 3x4 của nhóm), chưa kết nối CSR Core thật.

## Chạy

```bash
pip install -r requirements.txt     # numpy, matplotlib, pytest
python src/gui/app.py
```

Yêu cầu Python 3.11+ có Tkinter (Windows/macOS cài sẵn; Ubuntu/Debian: `sudo apt install python3-tk`).

## Cách dùng

1. **Matrix file**: `Browse...` để chọn file (Week 1 chỉ ghi nhận đường dẫn), hoặc `Dùng ma trận mẫu`.
2. **Operation**: chọn `get`, `row_sum`, `matvec` hoặc `transpose`.
3. **Tham số**: ô nhập tự đổi theo operation (`i, j` / `i` / vector `x` / không có).
4. Bấm **Run** (hoặc Enter) -> kết quả hiện ở khung *Kết quả*, heatmap cập nhật và viền xanh ô/hàng bị tác động.
   Lỗi hiện màu đỏ: `IndexError` (index sai), `ValueError` (vector sai kích thước / nhập sai).

## Ví dụ kiểm tra (ma trận mẫu)

| Operation | Tham số | Kết quả |
|---|---|---|
| get | i=2, j=3 | 7 |
| get | i=0, j=0 | 0 |
| row_sum | i=0 | 5 |
| row_sum | i=1 | 0 |
| matvec | x = 1, 2, 3, 4 | [15, 0, 30] |
| transpose | - | ma trận 4x3 |

Kiểm tra tự động phần logic: `pytest tests/test_gui_mock_backend.py`

## Cấu trúc

| File | Vai trò |
|---|---|
| `app.py` | Cửa sổ Tkinter |
| `heatmap.py` | Vẽ heatmap bằng Matplotlib |
| `mock_backend.py` | `MockCSR` + `run_operation()` giả lập CSR Core |

## Tích hợp Week 2

Chỉ cần đổi `MockCSR` bằng `CSRMatrix` thật (cần `get`, `row_sum`, `matvec`, `transpose`, `shape`,
`row_ptr`, `col_idx`, `values`) và đọc file qua `src/io/reader.py` trong `_browse_file()`.
Heatmap dùng `to_dense()` chỉ để **vẽ**, không dùng để tính toán.

## Screenshot

Lưu ảnh chụp cửa sổ thật vào `reports/gui_prototype.png`.
