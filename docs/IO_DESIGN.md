# Bản nháp thiết kế I/O on-disk CSR (TV3, hạn 19/12 — chốt tại CP0 20/12)

> **Trạng thái:** DRAFT để nhóm duyệt tại CP0. Mục có đánh dấu **[CẦN CHỐT CP0]** là quyết định chưa được nhóm xác nhận.
> Không sửa `src/core/`, không đổi `read_coo()`/`CSRMatrix`. Căn cứ: `docs/week2.md`, `docs/INTEGRATION_CONTRACT.md`, `MATRIX_CONVENTIONS.md`, và số đo trong `docs/IO_BASELINE_RAM.md`.

## 0. Mục tiêu và luồng

Lưu một `CSRMatrix` xuống đĩa và nạp lại **thẳng ra `CSRMatrix`**, không đi qua CSV, `read_coo()` hay `from_coo()` (đúng Sơ đồ 1, luồng 2). Khi nạp, ba mảng được đưa qua constructor `CSRMatrix(n_rows, n_cols, row_ptr, col_idx, values)` nên 7 invariants được kiểm tra lại tự động và mảng được khóa read-only.

## 1. Định dạng trên đĩa — đề xuất: **một file `.npz` (NumPy), không nén** [CẦN CHỐT CP0]

| Phương án | Ưu | Nhược | Kết luận |
|---|---|---|---|
| **`.npz` một file, không nén** | Chỉ cần NumPy (đã là dependency); một file nên không bị lệch cặp; mảng và metadata cùng chỗ; đo thử: 100k×1M nạp 0.03 s, ~61.6 MiB peak | Không đọc được bằng mắt | **Chọn** |
| `.npy` ×3 + `metadata.json` | Đọc được metadata bằng mắt; có thể `mmap_mode` | 4 file dễ thất lạc/lệch phiên bản; phải tự bảo đảm tính nhất quán | Dự phòng |
| `.npz` nén (`savez_compressed`) | File nhỏ hơn ~42% (9.74 MB so với 16.80 MB trên dữ liệu thử) | Chậm hơn khi nạp, không có lợi RAM | Có thể thêm cờ tùy chọn sau; không phải mặc định |
| Pickle | — | Không an toàn, phụ thuộc phiên bản | **Loại** (và luôn dùng `allow_pickle=False`) |

Đuôi file đề xuất: `.npz` (cần chốt với TV1 nếu GUI có nút nạp CSR; hộp thoại chỉ lọc `*.csv` ở prototype).

## 2. Metadata bắt buộc

Các khóa trong file `.npz`:

| Khóa | Kiểu | Ý nghĩa |
|---|---|---|
| `format_version` | int64 scalar | `1`. Version lạ → `ValueError` |
| `n_rows` | int64 scalar | ≥ 1 |
| `n_cols` | int64 scalar | ≥ 1 — **luôn lưu, kể cả khi `nnz == 0`** (không suy ra từ `col_idx`) |
| `nnz` | int64 scalar | phải bằng `len(values)` và `len(col_idx)` và `row_ptr[-1]` |
| `row_ptr` | mảng `int64`, độ dài `n_rows + 1` | |
| `col_idx` | mảng `int64`, độ dài `nnz` | |
| `values` | mảng `float64`, độ dài `nnz` | |

Dtype cố định `int64 / int64 / float64` đúng như `MATRIX_CONVENTIONS`. Khi nạp, **kiểm tra dtype trước** khi gọi constructor, vì constructor sẽ âm thầm ép kiểu (ví dụ `int32` → `int64`) và che mất file sai định dạng.

## 3. Ma trận rỗng và hàng rỗng

- **Ma trận rỗng** (`nnz == 0`, kích thước dương, ví dụ 4×5): `row_ptr = [0,0,0,0,0]`, `col_idx` và `values` là mảng rỗng đúng dtype. `n_rows/n_cols` nằm ở metadata nên không mất shape. Đã thử thủ công: 4×5 round-trip đúng (`==`, shape, nnz, dtypes).
- **Hàng rỗng:** biểu diễn tự nhiên bằng `row_ptr[i] == row_ptr[i+1]`, không cần xử lý riêng.
- Không lưu và không chấp nhận ma trận 0 chiều (khớp contract: dimension ≥ 1).

## 4. Giao diện đọc/ghi và ngoại lệ [CẦN CHỐT CP0]

Module mới `src/io/csr_io.py`, export trong `src/io/__init__.py`:

```python
def save_csr(matrix: CSRMatrix, path) -> None
def load_csr(path) -> CSRMatrix
```

| Tình huống | Ngoại lệ |
|---|---|
| File không tồn tại / không đọc-ghi được / thư mục cha không có | `OSError` (giữ nguyên ngoại lệ của hệ điều hành) |
| Không phải `.npz` hợp lệ, file cắt cụt, zip hỏng | `ValueError` (bọc `zipfile.BadZipFile` và các lỗi giải nén của NumPy; thông báo ghi rõ đường dẫn) |
| Thiếu khóa metadata hoặc thiếu mảng | `ValueError`, nêu tên khóa thiếu |
| `format_version` lạ | `ValueError` |
| Sai dtype, sai số chiều, `nnz`/độ dài mảng không khớp | `ValueError` |
| Vi phạm 7 invariants (ví dụ `row_ptr` không đơn điệu) | `ValueError` do chính constructor ném |
| `matrix` không phải `CSRMatrix` | `TypeError` (do người gọi truyền sai, không phải lỗi file) |

Quy tắc cài đặt:
- `np.load(..., allow_pickle=False)` và dùng `with` để đóng file.
- Ghi vào **file tạm cùng thư mục rồi `os.replace`** để file đích không bị hỏng nửa chừng khi lỗi. Ghi qua file object (không truyền chuỗi đường dẫn thẳng cho `np.savez`, vì nó tự thêm đuôi `.npz`).
- Không dùng `to_dense()`. Không giữ thêm bản sao ngoài những gì NumPy và constructor bắt buộc.
- Không sửa `setflags(write=True)` trên mảng (contract).

Tùy chọn cho TV1 (Visible Evidence), không bắt buộc: hàm thuần `csr_storage_report(matrix) -> dict` trả `nnz`, `index_overhead_bytes`, `csr_array_bytes`, `dense_theoretical_bytes` (công thức `8*n_rows*n_cols`). Cần chốt có làm hay để TV1 tự tính.

## 5. Hành vi RAM kỳ vọng

Mọi con số dưới đây là **đo thật** ở `docs/IO_BASELINE_RAM.md` (sandbox Linux, Python 3.12.3, NumPy 2.5.4; cần chạy lại trên máy nhóm), trên ma trận 100k×1M:

| | Peak Process RSS | Ghi chú |
|---|---|---|
| Baseline CSV → COO → CSR (W1) | 379.4 MiB (≈ 37% của 1 GiB) | ≈ 397.8 bytes/NNZ |
| CSV → COO (W2) | 174.4 MiB | list tuple Python |
| CSR Array Storage | 16.02 MiB | 16.80 bytes/NNZ |
| **Nạp `.npz` (số thăm dò)** | **~61.6 MiB** | ≈ process rỗng (26.8) + 2 bản CSR (np.load + copy của constructor) |

**Kỳ vọng thiết kế:** peak khi nạp ≈ process rỗng + khoảng 2× CSR Array Storage; **không có list tuple Python** và không có sort. Đây là kỳ vọng đã có số thăm dò hỗ trợ, nhưng **chỉ khẳng định chính thức sau khi đo bằng module thật** ở CP1/CP2, và vẫn chỉ nêu theo số đo thực tế (không khẳng định chung "luôn nhanh hơn/ít RAM hơn CSV").

RAM budget công bố: **1 GiB (mục tiêu quy hoạch)**. Baseline hiện đã dưới budget ở 100k×1M, vì vậy theo kế hoạch **chưa tối ưu/viết lại `read_coo()`** khi chưa có bằng chứng bottleneck.

## 6. Kế hoạch kiểm thử (phối hợp TV2)

Round-trip kiểm tra tường minh: `shape`, `nnz`, dtypes, `np.array_equal` cho cả 3 mảng, `loaded == original`, kết quả 4 phép toán; áp dụng cho ma trận thường, `empty_matrix.csv` (4×5), ma trận có hàng rỗng và `special_cases.csv`. Test lỗi: file không tồn tại (`OSError`), file không phải npz / cắt cụt, thiếu khóa, sai dtype, sai `nnz`, `row_ptr` hỏng (`ValueError`). Test 100k×1M gắn `@pytest.mark.slow`, ghi file bằng `tmp_path`.

## 7. Fixture demo

`data/sample/demo_2x3.csv` (đã tạo): ma trận 2×3, nnz = 3, density 50%, `x = [5, 6, 7]` → `Ax = [18, 38]`. Đã kiểm: CSR Array Storage = 72 bytes, Dense lý thuyết float64 = 48 bytes. **[CẦN CHỐT CP0]** tên file (TV1 đang tham chiếu `demo_2x3.csv`).

## 8. Danh sách cần nhóm xác nhận tại CP0

1. Định dạng: `.npz` không nén một file (đề xuất) hay `.npy` + `metadata.json`.
2. Tên và chữ ký API: `save_csr(matrix, path)` / `load_csr(path)` trong `src/io/csr_io.py`; ngoại lệ như mục 4.
3. Có làm `csr_storage_report` hay không, và ai sở hữu (TV3 hay TV1).
4. Tên fixture `demo_2x3.csv`.
5. Chia sẻ helper đo Peak RSS với TV4: dùng `benchmarks/io_baseline/measure_ram.py::get_peak_rss_bytes()` hay gộp vào module chung của TV4.
