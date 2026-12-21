# Bản nháp thiết kế I/O on-disk CSR (TV3)

## 1. Định dạng đĩa

**Đề xuất: một file `.npz` không nén, ghi bằng `numpy.savez`.**

| Phương án | Ưu | Nhược |
|---|---|---|
| **A. Một file `.npz` (chọn)** | Một file duy nhất, dễ đưa cho GUI/test; chỉ cần NumPy; chứa được cả metadata lẫn 3 mảng | Không `mmap` được (`mmap_mode` bị bỏ qua với npz) |
| B. 3 file `.npy` + `metadata.json` | `mmap` được | Nhiều file, dễ lệch bộ; `CSRMatrix(...)` vẫn copy nên `mmap` không giảm RAM đỉnh |
| C. `.npz` nén (`savez_compressed`) | File nhỏ hơn | Chậm hơn, tốn CPU, giá trị `float` ngẫu nhiên nén kém |

Chọn A vì RAM đỉnh khi load chủ yếu do bước `CSRMatrix(...)` copy mảng (xem mục 5), nên `mmap` không mang lại lợi ích thực tế.

Quy ước:
- Phần mở rộng khuyến nghị `.npz`. Hàm ghi qua file object đã mở nên NumPy **không tự thêm** đuôi `.npz`; đường dẫn do người dùng đưa vào được giữ nguyên.
- Ghi an toàn: ghi ra file tạm cùng thư mục rồi `os.replace` sang tên đích, tránh để lại file hỏng nếu bị ngắt giữa chừng.
- Khi đọc luôn dùng `allow_pickle=False`, không bao giờ nạp dữ liệu pickle từ file ngoài.

## 2. Metadata bắt buộc và mảng dữ liệu

| Khóa trong `.npz` | Kiểu | Ý nghĩa |
|---|---|---|
| `format_version` | chuỗi unicode, giá trị `"csr-npz-1"` | Nhận diện định dạng, cho phép đổi format sau này |
| `n_rows` | `int64` (0 chiều) | Số hàng, `>= 1` |
| `n_cols` | `int64` (0 chiều) | Số cột, `>= 1` — **luôn lưu**, kể cả khi `nnz == 0` |
| `nnz` | `int64` (0 chiều) | Số phần tử khác 0 |
| `row_ptr` | `int64`, 1 chiều, độ dài `n_rows + 1` | Con trỏ đầu hàng |
| `col_idx` | `int64`, 1 chiều, độ dài `nnz` | Chỉ số cột |
| `values` | `float64`, 1 chiều, độ dài `nnz` | Giá trị |

Khi load phải kiểm tra theo thứ tự: đủ khóa → `format_version` đúng → 3 mảng đúng dtype (`int64`/`int64`/`float64`, không tự ép kiểu) → metadata là số nguyên 0 chiều → `len(row_ptr) == n_rows + 1` và `len(col_idx) == len(values) == nnz` → dựng bằng `CSRMatrix(n_rows, n_cols, row_ptr, col_idx, values)` để constructor tự chạy `_check_invariants()` (7 invariants) và khóa read-only.

## 3. Ma trận rỗng và hàng rỗng

- **Ma trận rỗng (`nnz == 0`):** vẫn lưu `n_rows`, `n_cols`; `row_ptr` là mảng `n_rows + 1` số 0; `col_idx` và `values` là mảng độ dài 0 với đúng dtype. Load lại phải giữ đúng `shape`. (Lỗi hay gặp: quên `n_cols` nên mất shape.)
- **Hàng rỗng:** biểu diễn tự nhiên bằng `row_ptr[i] == row_ptr[i+1]`, không cần xử lý riêng; round-trip phải giữ nguyên.
- Đã thử bằng prototype: ma trận 4×7 rỗng và ma trận 5×5 có hàng rỗng đều round-trip đúng (`loaded == original`, dtype giữ nguyên).

## 4. Chữ ký hàm và ngoại lệ

```python
# src/io/csr_store.py, export trong src/io/__init__.py
def save_csr(path, matrix: CSRMatrix) -> None: ...
def load_csr(path) -> CSRMatrix: ...
```

| Tình huống | Ngoại lệ |
|---|---|
| Không mở/ghi/đọc được file (không tồn tại, không quyền, là thư mục, đĩa đầy) | `OSError` (giữ nguyên các lớp con) |
| `load_csr`: file không phải `.npz` hợp lệ (kể cả zip hỏng, file chứa pickle), thiếu khóa, sai `format_version`, sai dtype/số chiều, metadata không khớp độ dài mảng, vi phạm 7 invariants | `ValueError` (message nêu rõ khóa/điều kiện sai) |
| `save_csr` nhận đối tượng không phải `CSRMatrix` | `TypeError` (lỗi lập trình, không phải lỗi dữ liệu) |

`zipfile.BadZipFile` và lỗi tương tự phải được bắt và chuyển thành `ValueError`. Không dùng `except Exception: pass`.

`load_csr` đọc thẳng 3 mảng, **không đi qua `read_coo()` hay `from_coo()`**. Contract hiện có không bị đổi.

## 5. Hành vi RAM kỳ vọng

Dung lượng file ≈ CSR Array Storage + vài trăm byte metadata. Với 100k×1M: 16.800.008 bytes mảng, file thực tế khoảng 16.801.812 bytes (prototype).

Kỳ vọng `load_csr`: đỉnh RAM ≈ nền Python + NumPy + **khoảng 2× CSR Array Storage**, vì có một bản mảng đọc từ file và một bản copy khi `CSRMatrix(...)` gọi `_frozen_array`. Không có list tuple Python nên không có chi phí kiểu `COOData.entries`.

Số tham khảo từ prototype (Linux, Python 3.13.18, NumPy 2.5.3, ma trận 100k×1M): nền sau khi import ≈ 29,8 MiB, đỉnh khi load ≈ 64,7 MiB (tăng ≈ 35 MiB ≈ 2 × 16 MiB). **Đây chỉ là kỳ vọng thăm dò trên máy khác.** Con số chính thức là Workload 3 sẽ đo trên máy của TV3, bằng Peak Process RSS trong process riêng. Mốc so sánh: baseline W1 = 380,5 MiB, ngân sách 1 GiB.

Quy tắc đo W3: tạo file on-disk ở một process riêng, rồi đo `load_csr` trong process mới, không gọi `from_coo`.

