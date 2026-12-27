# Week 2 Integration Contract — Sparse Matrix Computation Engine

> **Mục đích:** Xác định giao diện tích hợp chính thức giữa IO (`src/io/`), CSR Core (`src/core/`), GUI (`src/gui/`) và Tests (`tests/`) cho giai đoạn tích hợp Week 2.
> **Nguồn chuẩn đối chiếu:** `MATRIX_CONVENTIONS.md`, `src/io/reader.py`, `src/core/csr.py`, `src/core/_validation.py`, `src/core/conversion.py`, `tests/test_integration.py`.
> **Nguyên tắc & Phạm vi tài liệu:** Không bịa API mới và không sửa API công khai hiện có chỉ để khớp tài liệu.
> - Mọi thay đổi liên quan đến biểu diễn ma trận, 7 CSR invariants, public APIs và quy ước dữ liệu chung phải được cả nhóm phê duyệt và cập nhật vào tài liệu quy ước chuẩn tương ứng (`MATRIX_CONVENTIONS.md`).
> - Các quyết định tích hợp Week 2 và hành vi giao diện GUI được duy trì tại `docs/INTEGRATION_CONTRACT.md`.

---

## 1. Module Imports và Luồng Dữ Liệu (Data Flow)

### Import chính thức (chạy từ thư mục gốc repository)

```python
from src.io.reader import read_coo
from src.io.csr_store import load_csr, save_csr
from src.core import CSRMatrix
```

*(Có thể import thêm `COOData` từ `src.io.reader` khi cần type annotation hoặc kiểm tra kiểu.)*

### Luồng dữ liệu chuẩn

```text
CSV file (.csv)
  -> read_coo(path)                               [src/io/reader.py]
  -> COOData(n_rows, n_cols, entries)             [raw COO, giữ nguyên thứ tự/trùng/0]
  -> CSRMatrix.from_coo(n_rows, n_cols, entries)  [src/core/csr.py -> conversion.py]
  -> CSRMatrix (7 invariants, read-only arrays)
  -> CSR Operations: get() / row_sum() / matvec() / transpose()

CSR NPZ file (.npz) — On-disk Persistence
  -> save_csr(path, matrix)                       [src/io/csr_store.py, atomic write]
  -> load_csr(path) -> CSRMatrix                  [đọc trực tiếp 3 mảng + metadata, không qua COO/Dense]
```

### Cấu trúc `COOData` (`src/io/reader.py`)

- `n_rows: int` — số hàng ($\ge 1$).
- `n_cols: int` — số cột ($\ge 1$).
- `entries: list` — danh sách các tuple `(row: int, col: int, value: float)` đúng theo thứ tự trong file CSV (không tự sort, không gộp duplicate, không xóa explicit zero).

### Ví dụ khởi tạo chuẩn (khớp `tests/test_integration.py`)

```python
from src.io.reader import read_coo
from src.core import CSRMatrix

coo = read_coo("data/sample/team_matrix.csv")
matrix = CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)
y = matrix.matvec([1.0, 2.0, 3.0, 4.0])
```

---

## 2. Public CSR API (`src/core/csr.py::CSRMatrix`)

Các thuộc tính và phương thức công khai đã được kiểm chứng từ `src/core/csr.py`:

| Thành phần | Kiểu / Chữ ký | Mô tả & Giá trị trả về | Ngoại lệ (Exceptions) |
|---|---|---|---|
| `CSRMatrix.from_coo(...)` | `(n_rows, n_cols, entries) -> CSRMatrix` | Chuẩn hóa COO sang CSR (stable sort, cộng duplicate theo thứ tự input, bỏ tổng `= 0`, kiểm tra 7 invariants). | `ValueError` (dimension `< 1`, entry sai dạng, tọa độ `bool`, index phân số/không hữu hạn/không an toàn `|x| >= 2**53`, value không hợp lệ/`NaN`/`±inf`, tràn tổng duplicate); `IndexError` (tọa độ đã chuẩn hóa nằm ngoài biên ma trận). |
| `shape` | `@property -> tuple[int, int]` | Trả về `(n_rows, n_cols)`. *(Cũng có thuộc tính `n_rows: int`, `n_cols: int`.)* | — |
| `nnz` | `@property -> int` | Số phần tử khác `0` đang lưu (`len(self.values)`). | — |
| `row_ptr` | `np.ndarray` (`int64`, 1D, shape `(n_rows + 1,)`) | Mốc ranh giới từng hàng `[row_ptr[i], row_ptr[i+1])`. **Read-only** (`flags.writeable == False`). | Gán trực tiếp `A.row_ptr[...] = ...` raise `ValueError`. |
| `col_idx` | `np.ndarray` (`int64`, 1D, shape `(nnz,)`) | Chỉ số cột tăng nghiêm ngặt trong mỗi hàng. **Read-only** (`flags.writeable == False`). | Gán trực tiếp `A.col_idx[...] = ...` raise `ValueError`. |
| `values` | `np.ndarray` (`float64`, 1D, shape `(nnz,)`) | Giá trị hữu hạn khác `0` tương ứng. **Read-only** (`flags.writeable == False`). | Gán trực tiếp `A.values[...] = ...` raise `ValueError`. |
| `get(i, j)` | `(i, j) -> float` | Trả về `float` tại `(i, j)` bằng binary search $O(\log k_i)$, hoặc `0.0` nếu không lưu. | `IndexError` nếu `i` hoặc `j` âm, vượt biên, `bool`, hoặc không phải số nguyên (kể cả `1.0`). |
| `row_sum(i)` | `(i) -> float` | Trả về tổng `float` các phần tử hàng `i` trong $O(k_i)$; hàng rỗng trả `0.0`. | `IndexError` nếu `i` âm, vượt biên, `bool`, hoặc không phải số nguyên (kể cả `1.0`); `ValueError` nếu tổng hàng tràn `float64` (`overflow`). |
| `matvec(x)` | `(x) -> np.ndarray` (`float64`, 1D, shape `(n_rows,)`) | Tính $y = A x$ trực tiếp trên CSR (validate vector qua `check_vector_1d`, không sửa `x` gốc). | `ValueError` nếu `x` không phải 1D, sai độ dài `!= n_cols`, chứa `bool`/phi số/`NaN`/`±inf`, hoặc tràn số (`overflow`). |
| `transpose()` | `() -> CSRMatrix` | Trả về đối tượng `CSRMatrix` **mới** có `shape == (n_cols, n_rows)` và `nnz == self.nnz`, không sửa `self`. | — |

> **Quy ước sử dụng mảng CSR:** Ba mảng `row_ptr`, `col_idx`, `values` được xem là **read-only trong mọi luồng ứng dụng bình thường** (mọi code GUI/IO/Tests không được gọi `setflags(write=True)` để sửa trực tiếp).

---

## 3. Ngữ nghĩa Phép toán (Operation Semantics)

- **`get(i, j)`:** Nhận chỉ số hàng `i` và cột `j` kiểu số nguyên thật (`0 <= i < n_rows`, `0 <= j < n_cols`).
- **`row_sum(i)`:** Nhận chỉ số hàng `i` kiểu số nguyên thật (`0 <= i < n_rows`).
- **`matvec(x)`:** Nhận vector 1 chiều gồm `n_cols` số thực hữu hạn (list, tuple hoặc 1D `np.ndarray`, không chứa `bool`).
- **`transpose()`:** Luôn trả về một `CSRMatrix` mới độc lập, giữ nguyên ma trận gốc.
- **Cấm densify trong phép toán:** Toàn bộ 4 phép toán phải gọi trực tiếp API của `CSRMatrix`; không chuyển ma trận sang Dense (`to_dense()`) để tính toán.

### Phân biệt quy tắc chấp nhận chỉ số (Index Acceptance) theo từng cửa vào

- **CSV input (`src/io/reader.py::read_coo`):** Chỉ chấp nhận chuỗi số nguyên chuẩn qua `_parse_int()` (từ chối `"1.0"`, `"1.5"`, `"1e0"`, `"1_0"`, `"0x1"` bằng `ValueError`).
- **`CSRMatrix.from_coo()` (`src/core/conversion.py::_to_index`):** Chấp nhận tọa độ số thực có giá trị nguyên chính xác khi biểu diễn an toàn (`|x| < 2**53`, ví dụ `2.0`); từ chối số thực phân số (`2.5`), `NaN`/`±inf` và `bool` bằng `ValueError`.
- **`get(i, j)` và `row_sum(i)` (`src/core/_validation.py::check_index`):** Bắt buộc số nguyên thật (`int`, `np.integer`); từ chối mọi `float` (kể cả `1.0`) và `bool` bằng `IndexError`.

---

## 4. Quản lý Trạng thái Ma trận trên GUI (GUI Matrix State)

GUI Week 2 bắt buộc tách rõ 2 biến trạng thái độc lập:

- **`input_matrix`:** `CSRMatrix` gốc đang được nạp hiện tại.
- **`operation_result`:** Kết quả của phép toán vừa thực thi (scalar `float` từ `get`/`row_sum`, vector `np.ndarray` từ `matvec`, hoặc `CSRMatrix` chuyển vị mới từ `transpose`).

**Trạng thái khởi tạo (Initial GUI State):**
- GUI khởi động ở trạng thái chưa nạp ma trận (`input_matrix = None`, `operation_result = None`), trừ khi nhóm phê duyệt riêng tính năng nạp ma trận mẫu.
- Khi `input_matrix = None`: nút `Run` phải bị vô hiệu hóa (disabled) hoặc hiển thị thông báo hướng dẫn dễ hiểu khi bấm; **không** được hardcode ma trận mẫu trong code GUI; nút `Reset` phải xử lý an toàn trạng thái chưa có ma trận (không crash).
- Nếu có tính năng nạp ma trận mẫu được nhóm phê duyệt, dữ liệu mẫu **bắt buộc** đi qua đúng pipeline thật `read_coo()` → `CSRMatrix.from_coo()`.

**Quy trình chuyển trạng thái khi nạp file mới thành công:**
1. Đọc COO bằng `read_coo(path)`.
2. Khởi tạo `CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)`.
3. Chỉ thay thế `input_matrix` **sau khi cả hai bước 1 và 2 đều thành công**.
4. Xóa `operation_result`, các ô tham số nhập và highlight trực quan hóa cũ.
5. Cập nhật thông số *Visible Evidence* và trực quan hóa *Nonzero Map*.

**Quy tắc bảo toàn trạng thái bắt buộc:**
1. **Nạp file thất bại:** Nếu bước 1 hoặc 2 raise lỗi, hiển thị thông báo lỗi rõ ràng và **giữ nguyên trạng thái hợp lệ trước đó** (`input_matrix`, kết quả và trực quan hóa trước khi nạp).
2. **Thực thi phép toán mới & xử lý phép toán thất bại:**
   - Khi bắt đầu chạy bất kỳ phép toán mới nào, xóa `operation_result` và highlight cũ trước.
   - Khôi phục *Nonzero Map* và *Visible Evidence* về `input_matrix` trước khi thực thi phép toán mới (không bao giờ giữ lại bản hiển thị $A^T$ cũ của lần `transpose` trước).
   - Chỉ gán `operation_result` **sau khi phép toán thực thi thành công**; nếu `transpose` thành công thì hiển thị `operation_result` ($A^T$).
   - Nếu bất kỳ phép toán nào thất bại, tiếp tục hiển thị `input_matrix` và thông báo lỗi dễ hiểu.
   - **Không bao giờ** hiển thị kết quả cũ (kể cả kết quả `transpose` trước đó) như thể là kết quả của phép toán vừa thất bại hoặc đang chạy.
3. **`transpose()` không được âm thầm ghi đè `input_matrix`:** Kết quả chuyển vị $A^T$ chỉ lưu vào `operation_result`. Các phép toán tiếp theo vẫn tiếp tục chạy trên `input_matrix` cho đến khi người dùng nạp thành công một file CSV mới.
4. **Nút Reset:** Xóa tham số nhập, xóa `operation_result` và bỏ highlight trực quan hóa, nhưng **giữ nguyên `input_matrix`** đang nạp.

---

## 5. Nonzero Map (Trực quan hóa chính)

- **Đọc trực tiếp từ CSR:** Nonzero Map phải duyệt trực tiếp `row_ptr`, `col_idx`, `values` (ví dụ duyệt từng hàng `i` với đoạn `[row_ptr[i], row_ptr[i+1])` để lấy tọa độ `(i, col_idx[k])` và giá trị `values[k]`).
- **Không dùng Dense cho trực quan hóa chính:** Không gọi `to_dense()` để vẽ Nonzero Map.
- **Quy tắc chọn ma trận hiển thị trên Nonzero Map:**
  - Sau khi nạp file thành công: hiển thị `input_matrix`.
  - Sau khi chạy `get` / `row_sum` / `matvec`: tiếp tục hiển thị `input_matrix` gốc và highlight ô/hàng liên quan khi hữu ích.
  - Sau khi chạy `transpose`: hiển thị `operation_result` dưới dạng ma trận chuyển vị, gắn nhãn rõ ràng là **$A^T$** (`input_matrix` gốc vẫn không thay đổi).
  - Sau khi bấm `Reset`: khôi phục trực quan hóa về `input_matrix`.
- **Trực quan hóa một phần / giới hạn cho ma trận lớn:** Khi kích thước hoặc `nnz` vượt ngưỡng vẽ đầy đủ trên Matplotlib/Tkinter, phải hiển thị tường minh:
  - Tổng `nnz` thực tế của ma trận đang hiển thị.
  - Số phần tử thực sự được vẽ trên biểu đồ.
  - Trạng thái trực quan hóa: **`Complete`**, **`Partial`**, hoặc **`Disabled`**.
  - **Không bao giờ** gây hiểu nhầm rằng bản vẽ `Partial` thể hiện đủ toàn bộ phần tử khác `0`.
  - Mọi phép toán CSR (`get`, `row_sum`, `matvec`, `transpose`) phải tiếp tục hoạt động bình thường, độc lập với giới hạn trực quan hóa.

---

## 6. Visible Evidence (Thông số & Bằng chứng hiển thị)

**Quy tắc đồng bộ ma trận hiển thị:** *Visible Evidence* luôn phản ánh đúng đối tượng `CSRMatrix` đang được hiển thị trên *Nonzero Map*:
- Bình thường (sau khi nạp file, sau `get` / `row_sum` / `matvec`): dùng `input_matrix`.
- Sau `transpose`: dùng `operation_result` ($A^T$).
- Sau `Reset`: quay về `input_matrix`.
- Cả 4 chỉ số **Dimensions**, **NNZ**, **Density (%)** và **CSR storage bytes** phải cùng tính trên đúng một ma trận đang hiển thị đó.

Các đại lượng hiển thị:

1. **Dimensions:** `n_rows × n_cols` (`displayed_matrix.shape`).
2. **NNZ:** `displayed_matrix.nnz`.
3. **Density (%):** $\dfrac{\text{nnz}}{n_{\text{rows}} \cdot n_{\text{cols}}} \times 100\%$.
4. **CSR storage bytes:**
   ```python
   csr_bytes = (
       displayed_matrix.row_ptr.nbytes
       + displayed_matrix.col_idx.nbytes
       + displayed_matrix.values.nbytes
   )
   ```
   *(Phải ghi rõ là **CSR array storage / payload bytes**, tuyệt đối **không** gắn nhãn là tổng RAM của tiến trình Python.)*
5. **Actual operation results:** Kết quả thực tế trả về từ `CSRMatrix.get/row_sum/matvec/transpose`.
6. **Phạm vi kiểm chứng (Verification Scope):**
   - **TV2** sở hữu kiểm chứng tự động bằng `DenseReference` trong `tests/`.
   - **GUI (`src/gui/app.py`)** cung cấp kiểm chứng đối chiếu độc lập tối giản **chỉ cho ma trận nhỏ** ($m \cdot n \le 40{,}000$, với `rtol=1e-9, atol=1e-12`, hiển thị `MATCH` / `MISMATCH` + `max_abs_diff`, không import `tests/reference_dense.py` và không thay thế kết quả CSR); với ma trận lớn ($m \cdot n > 40{,}000$) hiển thị rõ `N/A — Matrix too large` và tuyệt đối không densify.

---

## 7. Xử lý Lỗi (Error Handling)

### Bảng ngoại lệ thực tế từ IO và Core

| Nguồn & Tình huống lỗi | Exception thực tế | Ghi chú từ source code |
|---|---|---|
| Lỗi truy cập file (không tìm thấy file, không có quyền đọc, đường dẫn là thư mục) | `OSError` (`FileNotFoundError`, `PermissionError`, `IsADirectoryError`) | `open(path, "r", encoding="utf-8-sig")` trong `src/io/reader.py#L68` |
| File không phải UTF-8 hợp lệ | `UnicodeDecodeError` *(kế thừa từ `ValueError`, **không** kế thừa từ `OSError`)* | Phát sinh khi đọc nội dung qua `encoding="utf-8-sig"` trong `src/io/reader.py#L68` |
| File CSV rỗng, header sai (không đủ 2 trường, không phải số nguyên, `< 1`), dòng entry không đủ 3 trường, `value` không phải số hoặc `NaN`/`±inf`, số có dấu `_` | `ValueError` | Kèm số dòng vật lý `Line N:` trong `src/io/reader.py` |
| Tọa độ nguyên trong CSV âm hoặc `>= n_rows` / `>= n_cols` | `IndexError` | Kèm số dòng vật lý `Line N:` trong `src/io/reader.py#L98-L105` |
| Lỗi dữ liệu khi tạo `CSRMatrix.from_coo()` (dimension `< 1`, `bool`, tràn tổng duplicate thành `inf`, vi phạm 7 invariants) | `ValueError` | `src/core/conversion.py`, `src/core/csr.py` |
| Tọa độ nguyên vượt biên khi gọi `CSRMatrix.from_coo()` hoặc chỉ số sai trong `get()` / `row_sum()` | `IndexError` | `src/core/conversion.py`, `src/core/_validation.py::check_index` |
| `row_sum()` tràn số học `float64` (`inf`/`-inf`/`NaN`) | `ValueError` | `src/core/csr.py#L99-L100` (`row_sum overflow at row i`) |
| Vector `x` của `matvec()` sai độ dài/chiều, chứa `bool`/`NaN`/`±inf`, hoặc phép nhân/cộng bị overflow | `ValueError` | `src/core/_validation.py::check_vector_1d`, `src/core/csr.py#L118-L119` |
| Nạp tệp `.npz` hỏng, thiếu khóa, sai `format_version`/dtype, lệch `nnz`, vi phạm 7 invariants hoặc chứa pickle (`allow_pickle=False`) | `ValueError` | `src/io/csr_store.py::load_csr` |
| Tệp CSV hoặc nội dung giải nén `.npz` vượt ngân sách RAM trên GUI, hoặc phát sinh `MemoryError` / `OverflowError` | `ValueError` / `MemoryError` / `OverflowError` | `src/gui/app.py` (hiển thị banner lỗi nội tuyến và giữ nguyên `MatrixState`) |
| Người dùng nhập sai định dạng ô tham số trên GUI (ô trống, chữ thay vì số) | `ValueError` | Tầng parse tham số của GUI trước khi gọi Core |

### Quy tắc xử lý lỗi trên GUI
- Bắt tường minh các nhóm lỗi dự kiến (`OSError`, `UnicodeDecodeError` / `ValueError`, `IndexError`) và hiển thị nguyên nhân rõ ràng cho người dùng.
- **Không** dùng `except Exception: pass` hoặc nuốt lỗi âm thầm làm người dùng không biết thao tác đã thất bại.

---

## 8. Phân công Sở hữu & Quy tắc Thay đổi (Ownership & Change Rules)

| Thành viên | Quyền sở hữu & Trách nhiệm ở Week 2 | Ràng buộc bắt buộc |
|---|---|---|
| **TV1** | Sở hữu triển khai và tích hợp GUI (`src/gui/`). | Phải tái sử dụng `read_coo()` và `CSRMatrix`; **không** tự cài lại một CSR engine hay giữ mock computation backend trong app chính; không import `tests/reference_dense.py`. |
| **TV2** | Sở hữu integration tests và kiểm chứng đối chiếu bằng `DenseReference` (`tests/`). | Giữ `DenseReference` độc lập với `src/core/`. |
| **TV3** | Sở hữu input contract và hỗ trợ CSV parser (`src/io/reader.py`, `data/sample/`). | Bảo toàn nguyên tắc chỉ đọc & kiểm tra, không chuẩn hóa thay Core. |
| **TV4** | Sở hữu hỗ trợ CSR Core (`src/core/_validation.py`, `conversion.py`, `csr.py`). | Bảo toàn 7 invariants và exception contract trong `MATRIX_CONVENTIONS.md`. |
| **TV5** | Sở hữu technical integration review, nghiệm thu contract và điều phối khớp nối. | Rà soát tuân thủ contract trước khi merge vào **nhánh mục tiêu do nhóm chỉ định**. |

---

## 9. Phân biệt Yêu cầu Cố định (Frozen) vs Quyết định Linh hoạt (Flexible)

### Yêu cầu cố định (Frozen Requirements — không tự ý thay đổi)
- Import công khai (`read_coo`, `CSRMatrix`), chữ ký phương thức, kiểu trả về, phân biệt quy tắc index và quy ước ngoại lệ (`OSError`, `UnicodeDecodeError` / `ValueError`, `IndexError`) theo mục 1–3 & 7.
- Quy tắc trạng thái GUI (`input_matrix = None` khi khởi tạo trừ khi có mẫu được duyệt qua IO→CSR, chuyển trạng thái 5 bước khi nạp thành công, xóa kết quả cũ khi chạy phép toán mới & không giữ kết quả cũ nếu phép toán lỗi, `transpose()` không ghi đè `input_matrix`, Reset giữ `input_matrix`, load lỗi giữ nguyên trạng thái trước đó).
- Nonzero Map đọc trực tiếp từ `row_ptr`, `col_idx`, `values` (không densify), hiển thị `input_matrix` cho load/`get`/`row_sum`/`matvec`/`Reset` và `operation_result` gắn nhãn $A^T$ cho `transpose`; khi vẽ giới hạn phải báo rõ tổng `nnz`, số điểm đang vẽ và trạng thái `Complete` / `Partial` / `Disabled` mà không chặn phép toán CSR.
- *Visible Evidence* luôn đồng bộ với đúng ma trận đang hiển thị trên *Nonzero Map*; CSR storage bytes tính bằng tổng `.nbytes` của 3 mảng (tách biệt với Process RSS); kiểm chứng đối chiếu tối giản trên GUI chỉ chạy với $m \cdot n \le 40{,}000$ và không import `tests/reference_dense.py`.
- Hộp thoại chọn tệp hỗ trợ **`.csv`** (qua `read_coo()` → `CSRMatrix.from_coo()`) và **`.npz`** (trực tiếp qua `load_csr()` / `save_csr()` trong `src/io/csr_store.py`).

### Quyết định thiết kế GUI linh hoạt (Flexible Design Decisions — TV1 có thể đề xuất/chọn phương án đơn giản nhất)
- Bố cục chi tiết, màu sắc, font chữ, kích thước cửa sổ của 3 khu vực (*Controls / Inputs*, *Live Workspace / Visual Trace*, *Visible Evidence*).
- Ngưỡng số điểm cụ thể để chuyển trạng thái Nonzero Map sang `Partial` hoặc `Disabled` trên ma trận lớn.
- Cách hiển thị rút gọn mảng `row_ptr`, `col_idx`, `values` khi `nnz` lớn.
- Định dạng dấu phân cách cho ô nhập vector `x` (dấu phẩy, khoảng trắng, chấm phẩy) miễn parse ra list `float` hợp lệ trước khi gọi `matvec(x)`.

---

## 10. Trạng thái Backlog đã giải quyết

- **`row_sum()` arithmetic overflow — ĐÃ GIẢI QUYẾT:** `CSRMatrix.row_sum()` (`src/core/csr.py#L99-L100`) đã kiểm tra `math.isfinite(total)` và raise `ValueError(f"row_sum overflow at row {i}")` tương tự `matvec()`, được kiểm chứng trong `tests/test_csr_matrix.py::test_row_sum_rejects_arithmetic_overflow`.
- **CSR On-Disk Persistence (`.npz`) — ĐÃ TÍCH HỢP:** `src/io/csr_store.py` (`save_csr`, `load_csr`) đã được tích hợp trực tiếp vào `src/gui/app.py` và kiểm thử đầy đủ trong `tests/test_csr_store.py` cùng `tests/test_gui_csr_io.py`.
