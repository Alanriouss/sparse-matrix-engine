# Thiết kế I/O on-disk CSR

> **Trạng thái:** đã cài đặt tại `src/io/csr_store.py`, test tại `tests/test_csr_store.py`. Phụ trách: TV4 (anhdaden).

## 1. Định dạng đĩa

**Một file `.npz` không nén, ghi bằng `numpy.savez`.**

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

Khi load phải kiểm tra theo thứ tự: đủ khóa → `format_version` đúng → metadata là số nguyên 0 chiều → 3 mảng đúng dtype (`int64`/`int64`/`float64`, không tự ép kiểu) → dựng bằng `CSRMatrix(n_rows, n_cols, row_ptr, col_idx, values)` để constructor tự kiểm tra độ dài mảng, 7 invariants và khóa read-only → `nnz` ghi trong file khớp số phần tử thật.

## 3. Ma trận rỗng và hàng rỗng

- **Ma trận rỗng (`nnz == 0`):** vẫn lưu `n_rows`, `n_cols`; `row_ptr` là mảng `n_rows + 1` số 0; `col_idx` và `values` là mảng độ dài 0 với đúng dtype. Load lại phải giữ đúng `shape`. (Lỗi hay gặp: quên `n_cols` nên mất shape.)
- **Hàng rỗng:** biểu diễn tự nhiên bằng `row_ptr[i] == row_ptr[i+1]`, không cần xử lý riêng; round-trip phải giữ nguyên.
- Có test round-trip cho ma trận 4×7 rỗng, ma trận 5×5 có hàng rỗng, ví dụ 2×3 của giảng viên, và ma trận 100.000 hàng với 1.000.000 phần tử.

## 4. Chữ ký hàm và ngoại lệ

```python
# from src.io.csr_store import load_csr, save_csr
def save_csr(path, matrix: CSRMatrix) -> None: ...
def load_csr(path) -> CSRMatrix: ...
```

| Tình huống | Ngoại lệ |
|---|---|
| Không mở/ghi/đọc được file (không tồn tại, không quyền, là thư mục, đĩa đầy) | `OSError` (giữ nguyên các lớp con) |
| `load_csr`: file không phải `.npz` hợp lệ (kể cả zip hỏng, file chứa pickle), thiếu khóa, sai `format_version`, sai dtype/số chiều, metadata không khớp độ dài mảng, vi phạm 7 invariants | `ValueError` (message nêu rõ khóa/điều kiện sai) |
| `save_csr` nhận đối tượng không phải `CSRMatrix` | `TypeError` (lỗi lập trình, không phải lỗi dữ liệu) |

**Tách lỗi đĩa với lỗi nội dung.** `load_csr` đọc hết byte của file trước, bước này hỏng thì là `OSError`. Sau đó mới gỡ gói từ byte trong RAM; lúc này đĩa không còn liên quan, nên mọi lỗi đều do nội dung và được đổi thành `ValueError`. Bản đầu để NumPy đọc thẳng từ đĩa rồi bắt từng loại lỗi. Thử 40.000 file hỏng ngẫu nhiên thì khoảng 20% ném ra `OSError`, `NotImplementedError` hoặc `RuntimeError`, trái với bảng trên. Test `test_any_damaged_byte_is_caught` giữ cho lỗi này không quay lại.

`load_csr` đọc thẳng 3 mảng, **không đi qua `read_coo()` hay `from_coo()`**. Contract hiện có không bị đổi.

## 5. Hành vi RAM

Dung lượng file ≈ CSR Array Storage + vài trăm byte metadata. Với 100k×1M: 16.800.008 bytes mảng, file thực tế khoảng 16.801.812 bytes.

Theo thiết kế, `load_csr` có đỉnh RAM ≈ nền Python + NumPy + **khoảng 2× CSR Array Storage**. Lúc gỡ gói có byte thô và ba mảng cùng tồn tại; lúc dựng thì byte thô đã bỏ, còn ba mảng và bản copy của `_frozen_array`. Đo thật trên macOS: 81,5 MiB, gồm khoảng 29 MiB nền, tức cao hơn thiết kế khoảng một lần dung lượng ba mảng. Có thể macOS chưa thu lại ngay vùng nhớ của byte thô; chưa kiểm chứng. Không có list tuple Python nên không có chi phí kiểu `COOData.entries`.

Số đo thật và cách đo: `reports/baseline_ram.md`.

Quy tắc đo: tạo file `.npz` ở một tiến trình riêng, rồi đo `load_csr` trong tiến trình mới, không gọi `from_coo`.

