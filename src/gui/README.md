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

## Tích hợp Week 2 (Kế hoạch — chưa triển khai)

- Thay `MockCSR` bằng IO parser thật (`src/io/reader.py::read_coo`) và `CSRMatrix` thật (`src/core/csr.py`); **không** duy trì một mock computation backend riêng trong ứng dụng chính.
- Ảnh **Sparse Matrix Workbench** của giảng viên là **tài liệu tham khảo khái niệm (conceptual reference)**, không bắt buộc sao chép pixel-perfect.
- Giao diện hướng tới 3 khu vực khái niệm:
  1. **Controls / Inputs** — chọn file, chọn phép toán, nhập tham số.
  2. **Live Workspace / Visual Trace** — hiển thị trực quan hóa và dấu vết thao tác.
  3. **Visible Evidence** — kết quả tính toán, thông số ma trận (kích thước, NNZ, density, dung lượng CSR) và trạng thái xác minh từ kết quả chạy thật.
- Trực quan hóa chính dự kiến là **Nonzero Map** dựa trên dữ liệu CSR thực tế.
- Parser hiện tại (`src/io/reader.py`) chỉ hỗ trợ định dạng CSV của dự án; hộp thoại chọn file ở Week 2 chỉ nên lọc file `.csv`.
- Chỉ hiển thị các tham số phù hợp với phép toán đang chọn; mọi kết quả và trạng thái xác minh phải lấy từ tính toán thực tế trên `CSRMatrix`.
- Giới hạn trực quan hóa cho ma trận lớn **không được cản trở** việc chạy các phép toán CSR (`get`, `row_sum`, `matvec`, `transpose`).
- *(Nhóm đã thống nhất không bắt buộc chụp ảnh màn hình GUI cho mốc này.)*
