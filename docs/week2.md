# Kế hoạch Thực thi Tuần 2 — Sparse Matrix Computation Engine

> **Trạng thái:** Đã hoàn tất triển khai kỹ thuật trên nhánh `final-rc` (cập nhật ngày 26/12/2026; chờ kiểm chứng desktop macOS thủ công và duyệt merge vào `main`)
> **Mốc thuyết trình:** 29/12/2026
> **Hợp đồng tích hợp:** `docs/INTEGRATION_CONTRACT.md`
> **Quy ước dữ liệu chuẩn:** `MATRIX_CONVENTIONS.md`
> **Lịch sử baseline khởi đầu Tuần 2:** `main` tại `df72ca4` (243 tests) → hiện tại trên `final-rc`: **386 tests pass** (xem mục 10)

---

## 1. Mục tiêu dự án và Yêu cầu chính thức

Hoàn thiện **Sparse Matrix Computation Engine** từ baseline lõi Tuần 1 thành sản phẩm tích hợp hoàn chỉnh đáp ứng đầy đủ rubric đánh giá: **Core CSR chuẩn xác**, **Large-scale I/O có bằng chứng RAM thực tế**, **GUI Workbench nối backend thật**, **Benchmark hiệu năng tái lập được**, và **bài demo/thuyết trình mạch lạc**.

### 1.1. Các yêu cầu chính thức theo Rubric

- **Core (Đa phần đã xong ở Tuần 1 — cần bảo toàn):**
  - Parse bộ ba tọa độ chưa sắp xếp với 0-based indexing.
  - Gộp tọa độ trùng bằng phép cộng (giữ thứ tự input), loại bỏ tổng bằng `0`.
  - Từ chối kích thước không hợp lệ (`< 1`, `bool`, phi số) và giá trị không hữu hạn (`NaN`, `±inf`).
  - Hỗ trợ `get(i, j)`, `row_sum(i)`, `matvec(x)` và `transpose()` trực tiếp trên CSR — **không** chuyển toàn bộ ma trận sang Dense để tính toán.
- **Large-scale I/O và Bộ nhớ (Bắt buộc trong Tuần 2):**
  - Hỗ trợ đọc/ghi trên đĩa (on-disk I/O) với quy mô ít nhất **100,000 hàng và 1,000,000 phần tử khác 0 (1M NNZ)**.
  - Công bố **RAM budget** rõ ràng và đo đạc **peak process memory thực tế** trên toàn bộ pipeline I/O đầu–cuối (không giả định rằng chỉ viết hàm serialize CSR cơ bản là đủ).
  - Hỗ trợ hàng rỗng và ma trận rỗng (kích thước dương, `nnz == 0`).
  - Báo cáo số phần tử khác `0` đã lưu (`nnz`), chi phí chỉ mục (`index overhead`), dung lượng mảng CSR (`CSR storage`) và bộ nhớ làm việc thực tế (`actual working memory`).
- **GUI Workbench (Tích hợp & thiết kế lại ở Tuần 2):**
  - Lấy ảnh chụp Workbench của giảng viên làm **tham chiếu ý tưởng chính** (không bắt buộc giống từng pixel; TV1 chủ động bố cục hợp lý, đơn giản và dễ giải thích).
  - Gồm: khu vực nhập/chỉnh sửa ma trận (có thể là **COO text input/editor đơn giản**, không cần trình soạn thảo dạng bảng tính/spreadsheet đầy đủ), một **Nonzero Map / heatmap thống nhất** dựng trực tiếp từ mảng CSR (không gọi `to_dense()`), chọn phép toán, nhập vector cho `matvec`, chỉ số so sánh Dense vs. Sparse (tách bạch dung lượng Dense lý thuyết `float64`, dung lượng mảng CSR thực tế, thời gian thực thi đo được cho phép toán tương đương và bằng chứng bộ nhớ tiến trình khi có sẵn), kết quả số trực tiếp, kiểm chứng độ đúng độc lập tối giản cho ma trận nhỏ (`Match`/`Mismatch` kèm sai số số học, báo không khả dụng/không chạy với ma trận lớn), và bằng chứng RAM thực tế.
  - Không tạo nhiều biểu đồ trùng lặp không cần thiết.
- **Testing và Performance (Bắt buộc trong Tuần 2):**
  - Đối chiếu mọi phép toán với reference độc lập (`DenseReference`) trên ma trận nhỏ có dung sai số thực (`rtol=1e-9, atol=1e-12`).
  - Benchmark 2 phân bố độ chiếm hàng: **uniform** và **power-law** ở các mốc **10k, 100k và 1M NNZ**.
  - Báo cáo: **conversion time**, **matvec time**, **peak process RSS** (chỉ số bộ nhớ thực tế chính; phân biệt rạch ròi với Dense theoretical storage, CSR array storage `nbytes` và `tracemalloc` bổ sung), và **memory per nonzero**.
  - Chứng minh tối thiểu **1 workload mà Dense hiệu quả hơn Sparse**.

### 1.2. Ví dụ chuẩn cho Presentation Demo

Dùng ví dụ đầu vào tọa độ từ tài liệu giảng viên làm **fixture chuẩn** cho demo (ảnh minh họa của giảng viên có sự lệch giữa ma trận hiển thị và danh sách tọa độ; thống nhất dùng danh sách tọa độ và kết quả tính toán đúng dưới đây):

- **Kích thước:** $2 \times 3$, `nnz = 3`, `density = 50%`
- **CSV input:**
  ```csv
  2,3
  0,1,3
  1,0,2
  1,2,4
  ```
- **Vector:** `x = [5, 6, 7]`
- **Ma trận và kết quả kỳ vọng:**
  $$A = \begin{bmatrix} 0 & 3 & 0 \\ 2 & 0 & 4 \end{bmatrix}, \qquad Ax = \begin{bmatrix} 18 \\ 38 \end{bmatrix}$$

> **Trạng thái kiểm chứng:** File fixture chuẩn này **đã được tạo và kiểm thử** tại `data/sample/demo_2x3.csv` (và bản trình diễn tương đương `demo_cases/01_basic_2x3.csv`), pass round-trip CSV → COO → CSR → NPZ → CSR (`Ax = [18, 38]`) trong `tests/test_csr_store.py`.

---

## 2. Phạm vi và Mức độ ưu tiên (Scope & Priority)

### P0 — Bắt buộc hoàn thành trước Feature Freeze (27/12)
- Nối GUI (`src/gui/`) với `read_coo()` và `CSRMatrix.from_coo()`, gỡ bỏ `MockCSR` khỏi luồng chạy chính, hỗ trợ đủ 4 phép toán, Nonzero Map trực tiếp từ CSR arrays, quản lý trạng thái (`input_matrix`, `operation_result`, `transpose`, `Reset`, giữ state khi lỗi) và nhãn `Complete` / `Partial` / `Disabled`.
- Hỗ trợ và kiểm thử **on-disk I/O quy mô lớn** ($\ge 100{,}000$ hàng, $\ge 1{,}000{,}000$ NNZ), kiểm tra round-trip và đo **peak process memory thực tế** so với RAM budget.
- Thực hiện bộ **benchmark tái lập được** (uniform & power-law; 10k / 100k / 1M NNZ; conversion time, matvec time, peak memory, memory per NNZ; kèm ít nhất 1 dense-preferred workload).
- Mở rộng test cho I/O mới, trạng thái GUI (headless), và đảm bảo toàn bộ regression suite pass.

### P1 — Cần thiết cho bản demo & thuyết trình 29/12
- Hiển thị trên GUI các chỉ số Dense vs. Sparse tách bạch rõ: Dense theoretical storage ($8 \cdot n_{\text{rows}} \cdot n_{\text{cols}}$ bytes ở `float64` — **không** cấp phát ma trận Dense khổng lồ chỉ để tính dung lượng hay hiển thị so sánh), dung lượng mảng CSR thực tế (`nbytes`), thời gian thực thi đo được cho các phép toán tương đương, bằng chứng bộ nhớ tiến trình (RSS) khi có sẵn, và kiểm chứng độ đúng độc lập tối giản cho ma trận nhỏ (`Match`/`Mismatch` + sai số số học; hiển thị rõ không chạy/không khả dụng cho ma trận lớn).
- Bộ fixture chuẩn hóa cho demo (gồm ví dụ `2×3` ở Mục 1.2) và cập nhật `README.md`, `src/gui/README.md`, `reports/algo_analysis.md` khớp hoàn toàn với phiên bản cuối.
- Diễn tập thuyết trình (rehearsal) đảm bảo từng thành viên giải thích được chính phần code mình viết.

### Ngoài phạm vi (Out of Scope)
- Viết lại hoặc refactor CSR Core khi không có lỗi tái lập được.
- Thêm phép toán ma trận mới ngoài 4 phép toán (`get`, `row_sum`, `matvec`, `transpose`).
- Hỗ trợ định dạng file ngoài quy ước dự án (ví dụ Matrix Market `.mtx`) trừ khi cần cho định dạng lưu đĩa CSR do TV3 đề xuất.
- Thay thế thuật toán lõi bằng `scipy.sparse`.
- Cứng hóa bất biến (immutability) sâu hơn `flags.writeable = False` hiện tại.
- Yêu cầu bắt buộc chụp ảnh màn hình GUI tĩnh làm cổng nghiệm thu (nhóm đã thống nhất bỏ yêu cầu này).

---

## 3. Hiện trạng Repository (Cập nhật tại Final RC — 26/12/2026)

| Khu vực | File hiện có | Trạng thái thực tế | Ghi chú xác minh |
|---|---|---|---|
| **CSR Core & Validation** | `src/core/_validation.py`, `conversion.py`, `csr.py`, `__init__.py` | **Hoàn thành & kiểm thử** | Đủ `CSRMatrix`, 7 invariants, bất biến 2 lớp, `from_coo`, `get`, `row_sum` (đã thêm kiểm tra overflow), `matvec` (có kiểm tra overflow), `transpose`, `to_dense`. |
| **CSV Reader, CSR NPZ & Fixtures** | `src/io/reader.py`, `src/io/csr_store.py`, `data/sample/demo_2x3.csv`, `demo_cases/` (5 kịch bản) | **Hoàn thành & đo RAM 100k×1M** | Hỗ trợ CSV/COO và lưu/mở trực tiếp `.npz` (`allow_pickle=False`, ghi atomic). Đo thực tế macOS: Peak RSS `431.3 MiB` / ngân sách `1 GiB` (`reports/baseline_ram.md`). |
| **Test Suite & Oracle** | `tests/reference_dense.py`, 13 file `tests/test_*.py`, `tests/test_cases.md` | **Hoàn thành (pass 100%)** | Phủ Core, I/O edge cases, NPZ round-trip & negative validation, và toàn bộ GUI headless tests. |
| **GUI Workbench** | `src/gui/app.py`, `heatmap.py`, `state.py`, `theme.py`, `README.md` | **Hoàn thành (headless verified; chờ kiểm tra desktop macOS)** | Đã gỡ bỏ hoàn toàn prototype backend Tuần 1; nối trực tiếp `read_coo`, `load_csr`/`save_csr`, `CSRMatrix`; 3 tab (Nonzero Pattern 3 chế độ, CSR Inspector + Row Tracer, Dense vs CSR + Process RSS & timing nhỏ); kiểm chứng `MATCH`/`MISMATCH` cho $m \cdot n \le 40{,}000$; nút dùng `ttk.Button` (`clam`). |
| **Benchmarks & Reports** | `benchmarks/*.py`, `reports/algo_analysis.md`, `io_design.md`, `baseline_ram.md`, `benchmark_design.md`, `benchmark_report.md`, `benchmark_results.csv`, `figures/*.png` | **Hoàn thành trên nền tảng chính macOS** | Số liệu chính thức đo trên macOS 26.7.3 (Python 3.13.5, NumPy 2.5.4, seed 42, repeat 5) cho 7 ca (uniform/power-law 10k/100k/1M + dense-preferred 60%). |
| **Contract & Quy ước** | `MATRIX_CONVENTIONS.md`, `docs/INTEGRATION_CONTRACT.md` | **Đã đồng bộ** | Đã bổ sung quy ước NPZ persistence, `row_sum()`/`matvec()` overflow và kiểm chứng đối chiếu ma trận nhỏ trên GUI. |

---

## 4. Phân công Đầu việc và Trách nhiệm

| Thành viên | Khu vực sở hữu | Trách nhiệm chính Tuần 2 | Đầu ra bắt buộc |
|---|---|---|---|
| **TV1** (Mai Hoàng Gia Bảo) | `src/gui/` | Thiết kế lại GUI theo hướng Workbench, nối `read_coo()` & `CSRMatrix`, bỏ `MockCSR`, dựng Nonzero Map từ CSR arrays, quản lý state & hiển thị bằng chứng. | GUI chạy IO & Core thật theo 3 mốc (vertical slice → 4 ops → state & evidence); tự giải thích được toàn bộ code mình viết. |
| **TV2** (Nguyễn Trần Phước Lộc) | `tests/` | Audit bộ test hiện tại (giữ nguyên coverage Tuần 1), viết test cho I/O quy mô lớn/round-trip, test state GUI (headless), đối chiếu `DenseReference`. | Bộ test mở rộng pass 100%, phủ state GUI (`transpose`, `Reset`, lỗi, chống stale result) và I/O mới. |
| **TV3** (Trần Như Phú) | `src/io/`, `data/`, docs input | Đo RAM pipeline CSV→COO→CSR hiện tại, viết bản đặc tả thiết kế I/O ngắn (format, metadata, empty handling, interface, RAM behavior), triển khai on-disk I/O cho ma trận lớn ($\ge 100\text{k}$ hàng, $1\text{M}$ NNZ), test round-trip, tạo fixture demo (`2×3`). | Bản đặc tả thiết kế I/O ngắn + pipeline I/O đĩa đạt mốc 100k×1M có đo peak process RSS (phối hợp TV4) + bộ fixture demo/valid/invalid. |
| **TV4** (anhdaden) | `benchmarks/`, `reports/` *(hỗ trợ `src/core/` khi có bug repro)* | Xây dựng workload uniform & power-law, benchmark 10k/100k/1M NNZ, chứng minh dense-preferred workload, hỗ trợ TV3 đo peak process RSS (tách bạch 4 chỉ số bộ nhớ); chỉ sửa Core khi có lỗi tái lập. | Script benchmark tái lập được, kết quả máy đọc được (CSV/JSON) + báo cáo hiệu năng & RAM tách rõ 4 chỉ số bộ nhớ. |
| **TV5** (Technical Coordinator) | Tích hợp, Review & Nghiệm thu | Tạo nhánh `week2-integration` từ `main`, review PR theo contract, theo dõi rubric, chạy regression & nghiệm thu end-to-end, điều phối báo cáo/slides/rehearsal. | Nhánh tích hợp sạch, acceptance checklist hoàn chỉnh, bản RC sẵn sàng thuyết trình 29/12. |

### Chi tiết triển khai & ranh giới theo từng thành viên

- **TV1 — Chia 3 mốc thực hiện (tránh code phức tạp kiểu framework/factory):**
  1. *Mốc 1 (Vertical Slice):* Nạp CSV thật qua `read_coo()` → `CSRMatrix.from_coo()`, hiển thị kích thước, `nnz`, density, CSR storage bytes và Nonzero Map cơ bản từ `row_ptr`/`col_idx`/`values`.
  2. *Mốc 2 (4 Operations):* Nối `get`, `row_sum`, `matvec`, `transpose`, thêm **COO text input/editor đơn giản** (không cần spreadsheet editor) & nhập vector `x`, gỡ `MockCSR` khỏi luồng chính.
  3. *Mốc 3 (State & Evidence):* Hoàn thiện quản lý `input_matrix` / `operation_result`, `Reset`, giữ state khi lỗi, trạng thái `Complete`/`Partial`/`Disabled`, hiển thị bằng chứng Dense vs. Sparse tách bạch (Dense theoretical storage `float64` không cấp phát mảng lớn, CSR array `nbytes`, thời gian chạy phép toán tương đương, bằng chứng RSS khi có sẵn) và **kiểm chứng độ đúng độc lập tối giản cho ma trận nhỏ** (`Match`/`Mismatch` + sai số số học theo `rtol=1e-9, atol=1e-12`; hiển thị rõ không chạy/không khả dụng trên ma trận lớn; không import `tests/reference_dense.py`, không thay thế tính toán CSR bằng Dense, không hardcode nhãn `Verified`).
  - *Yêu cầu bắt buộc:* TV1 phải hiểu và giải thích được từng hàm chính mình viết trong buổi thuyết trình.
- **TV2 — Kế thừa thay vì viết lại:**
  - Rà soát `tests/test_conversion.py`, `test_csr_matrix.py`, `test_operations.py`, `test_integration.py`, `test_reader.py` trước; **không** viết lại các Core integration test đã hoàn thiện ở Tuần 1.
  - Tập trung viết test cho: I/O đĩa mới & round-trip của TV3; logic quản lý state GUI (tách khỏi Tkinter để chạy headless bằng `pytest`: `transpose` không ghi đè `input_matrix`, `Reset`, lỗi không để lại kết quả cũ).
- **TV3 — Đo trước khi tối ưu & Đặc tả thiết kế I/O trước khi code:**
  - Đo đạc mức tiêu thụ bộ nhớ thực tế của toàn bộ pipeline `CSV → read_coo() → CSRMatrix.from_coo()` hiện tại (lưu ý `read_coo()` đọc tuần tự từng dòng nhưng vẫn nạp toàn bộ `COOData.entries` vào RAM); xác định rõ bottleneck bộ nhớ trước khi tối ưu và **tránh viết lại parser nếu chưa có bằng chứng bottleneck**.
  - **Sản phẩm bàn giao trung gian bắt buộc (trước khi triển khai I/O đĩa):** Viết một **bản đặc tả thiết kế I/O ngắn (short I/O design specification)** gồm: (1) định dạng lưu trên đĩa (chọn sau khi kiểm tra tương thích với repository, không áp đặt trước), (2) metadata bắt buộc (`n_rows`, `n_cols`, `nnz`, tên mảng và `dtypes`), (3) cách xử lý ma trận rỗng (`nnz == 0`, kích thước dương) và hàng rỗng, (4) giao diện đọc/ghi (read/write interface), và (5) hành vi RAM kỳ vọng.
  - Triển khai đọc–ghi đĩa cho ma trận CSR quy mô lớn (giữ tương thích `COOData` và `CSRMatrix`), kiểm thử round-trip ở quy mô $\ge 100\text{k}$ hàng & $1\text{M}$ NNZ, và tạo fixture demo `2×3` ở Mục 1.2.
- **TV4 — Số liệu thật, không suy đoán & Phân biệt rõ 4 chỉ số bộ nhớ:**
  - Chạy đo thực tế trên cùng cấu hình máy với seed cố định cho cả 2 phân bố (uniform, power-law) ở 10k / 100k / 1M NNZ; xuất số liệu máy đọc được (CSV/JSON) và bảng so sánh với Dense (gồm 1 workload mà Dense tốt hơn Sparse, ví dụ ma trận mật độ cao).
  - Dùng **peak process RSS** làm chỉ số bộ nhớ thực tế chính; chỉ dùng `tracemalloc` làm thông tin bổ sung về cấp phát Python (vì `tracemalloc` đứng một mình **không đủ** để phản ánh toàn bộ bộ nhớ tiến trình gồm C-buffer của NumPy), và tách riêng **CSR array `nbytes`** là chỉ số dung lượng mảng.
  - Báo cáo benchmark bắt buộc tách bạch **4 chỉ số** (không dùng lẫn lộn): (1) Dense theoretical storage, (2) CSR array storage, (3) Actual peak process RSS, và (4) Memory per nonzero.
  - Hỗ trợ TV3 đo peak process RSS trên pipeline I/O 100k×1M. Không tự sửa Core nếu không có test tái hiện lỗi.
- **TV5 — Review và điều phối, không làm thay code của nhóm:**
  - Đóng vai trò người gác cổng contract (`MATRIX_CONVENTIONS.md`, `docs/INTEGRATION_CONTRACT.md`), điều phối xử lý xung đột tích hợp và tổng hợp checklist nghiệm thu.

---

## 5. Phụ thuộc và Các Mốc kiểm soát (Dependencies & Checkpoints)

```mermaid
flowchart TD
    CP0["CP0 (18-20/12): Baseline main + nhánh week2-integration\n+ TV1 vertical slice nạp CSV thật"]
    CP0 --> TV1_OP["TV1: Nối 4 phép toán + COO text editor + vector input"]
    CP0 --> TV3_IO["TV3: Đo RAM pipeline + I/O design spec + On-disk I/O + fixture 2x3"]
    CP0 --> TV4_BM["TV4: Script workload uniform/power-law + dense-preferred"]
    CP0 --> TV2_AU["TV2: Audit suite + chuẩn bị test state GUI"]

    TV1_OP --> CP12["CP1-CP2 (21-23/12): GUI chạy 4 ops thật + I/O cơ bản"]
    TV3_IO --> CP12
    TV2_AU --> CP12

    CP12 --> TV1_ST["TV1: State handling, Evidence, Partial/Disabled"]
    CP12 --> TV3_LG["TV3 + TV4: Test I/O 100k rows / 1M NNZ & đo peak RAM"]
    TV4_BM --> CP3["CP3 (24-26/12): Large-scale I/O, Benchmark & RAM evidence"]
    TV3_LG --> CP3
    TV1_ST --> CP3
    CP12 --> TV2_IT["TV2: Test I/O mới + GUI state + regression"]
    TV2_IT --> CP3

    CP3 --> FF["27/12: Feature Freeze (chỉ sửa bug thiết yếu)"]
    FF --> RC["28/12: Final RC (Full regression, docs, rehearsal)"]
    RC --> DEMO["29/12: Presentation"]
```

---

## 6. Quy trình Git và Pull Request

- **Nhánh tích hợp Tuần 2:** `week2-integration`, tạo trực tiếp từ `main` mới nhất (`df72ca4`).
- **Nhánh làm việc gợi ý:**
  - TV1: `feat/gui-workbench`
  - TV2: `test/week2-integration-gui`
  - TV3: `feat/large-scale-io`
  - TV4: `feat/benchmarks-profiling`
  - TV5: quản lý `week2-integration`, review & duyệt PR.
- **Quy tắc PR bắt buộc:**
  - Mọi PR mở vào `week2-integration` (chỉ merge về `main` tại mốc Final RC sau khi TV5 nghiệm thu).
  - PR phải nêu rõ: phạm vi thay đổi, lệnh test đã chạy và kết quả thực tế.
  - Không thay đổi public CSR API, `MATRIX_CONVENTIONS.md`, hay `docs/INTEGRATION_CONTRACT.md` khi chưa có thống nhất nhóm.
  - Không commit dữ liệu sinh tự động (`data/generated/*`), cache (`__pycache__`, `.pytest_cache`), file IDE (`.idea/`) hay file agent cục bộ.
  - Khi merge PR lên GitHub, ưu tiên dùng **Squash and merge** để giữ lịch sử nhánh tích hợp gọn gàng.

---

## 7. Lịch trình thực hiện: 18/12 – 29/12/2026

| Ngày | Mốc | Mục tiêu chính | Sản phẩm bàn giao theo thành viên |
|---|---|---|---|
| **18–20/12** | **CP0** | Chốt baseline, tạo nhánh `week2-integration`, đạt GUI vertical slice đầu tiên | **TV5:** Tạo `week2-integration` từ `main`. **TV1:** Mốc 1 — nạp CSV thật → `CSRMatrix` → Nonzero Map cơ bản. **TV3:** Tạo fixture demo `2×3`, đo RAM pipeline `read_coo()` → `from_coo()` và soạn **bản đặc tả thiết kế I/O ngắn**. **TV4:** Khung script sinh ma trận uniform/power-law và công cụ đo peak process RSS. **TV2:** Audit test suite & chốt ranh giới test state GUI với TV1. |
| **21–23/12** | **CP1–CP2** | Tích hợp GUI chạy đủ 4 phép toán thật + I/O đĩa cơ bản | **TV1:** Mốc 2 — nối `get`, `row_sum`, `matvec`, `transpose`, gỡ `MockCSR`, thêm COO text editor đơn giản & nhập vector. **TV3:** Triển khai I/O đĩa theo bản đặc tả đã chốt + test round-trip nhỏ/vừa. **TV4:** Chạy benchmark mốc 10k & 100k NNZ + dense-preferred workload. **TV2:** Test tích hợp I/O mới & test headless cho state GUI. **TV5:** Review các PR CP1–CP2 theo contract. |
| **24–26/12** | **CP3** | Hoàn tất kiểm thử quy mô lớn (100k×1M), benchmark đầy đủ và bằng chứng RAM | **TV1:** Mốc 3 — hoàn thiện state (`transpose`, `Reset`, lỗi), `Complete`/`Partial`/`Disabled`, hiển thị bằng chứng Dense/Sparse, kiểm chứng độc lập tối giản cho ma trận nhỏ & bằng chứng RAM. **TV3 + TV4:** Chạy kiểm chứng I/O 100k hàng / 1M NNZ, đo peak process RSS thực tế so với RAM budget. **TV4:** Hoàn tất benchmark 10k / 100k / 1M NNZ + xuất CSV/JSON & báo cáo tách rõ 4 chỉ số bộ nhớ. **TV2:** Phủ đủ ca biên, failure & stale-result prevention. **TV5:** Review CP3 & cập nhật bảng tiến độ rubric. |
| **27/12** | **Feature Freeze** | Dừng thêm tính năng mới; chỉ sửa lỗi thiết yếu (P0/P1) | Toàn nhóm khóa tính năng; sửa bug tích hợp/I/O/GUI phát hiện ở CP3; TV2 & TV5 chạy full regression suite. |
| **28/12** | **Final RC** | Chốt bản ứng viên phát hành, đồng bộ tài liệu & diễn tập | Cập nhật `README.md`, `src/gui/README.md`, `reports/algo_analysis.md` theo số liệu thật; chạy thử demo `2×3` & file lớn; tổng duyệt thuyết trình (mỗi thành viên tự giải thích phần mình). |
| **29/12** | **Presentation** | Thuyết trình & demo cuối kỳ | Trình bày kiến trúc, demo trực tiếp Workbench, trình bày số liệu benchmark/RAM và trả lời câu hỏi kỹ thuật. |

---

## 8. Definition of Done (Tiêu chí hoàn tất Tuần 2)

- **Chức năng & Hợp đồng:** Toàn bộ luồng `CSV → read_coo() → CSRMatrix.from_coo() → 4 operations → GUI` chạy trên backend thật (không `MockCSR`), tuân thủ 100% `MATRIX_CONVENTIONS.md` và `docs/INTEGRATION_CONTRACT.md`.
- **Quy mô lớn & Bộ nhớ:** Có bằng chứng chạy thật on-disk I/O với $\ge 100{,}000$ hàng và $\ge 1{,}000{,}000$ NNZ, round-trip chính xác, kèm số đo peak process memory so với RAM budget đã công bố.
- **Hiệu năng:** Có script benchmark tái lập được và số liệu thực đo cho 10k / 100k / 1M NNZ (uniform & power-law) cùng ít nhất 1 dense-preferred workload.
- **Kiểm thử & Tài liệu:** `python -m pytest -q` pass 100% (không regression so với baseline 243 tests); tài liệu phản ánh đúng thực tế; mọi thành viên giải thích được phần code mình phụ trách.

---

## 9. Các mục hoãn (Deferred Items) và Rủi ro

### 9.1. Quyết định kỹ thuật & Trạng thái kiểm chứng
- **RAM budget (`1 GiB`) — ĐÃ ĐO KIỂM TRÊN MACOS:** Ngân sách `1 GiB` ban đầu được đặt làm mục tiêu quy hoạch; kết quả đo thực tế trên quy mô `100,000 × 100,000`, `1,000,000` NNZ (`reports/baseline_ram.md`, macOS 26.7.3) cho thấy đỉnh RSS cao nhất là **`431.3 MiB`** (`~42.1%` ngân sách `1 GiB`, làm tròn `42%` trong `reports/baseline_ram.md`) cho toàn bộ pipeline `csv_to_npz` (`read_coo` → `from_coo` → `save_csr`), **`192.8 MiB`** cho riêng `csv_to_coo`, và **`81.5 MiB`** (`0.013 s`) khi nạp lại từ `.npz` qua `load_csr()`. Trên GUI, các ngưỡng dung lượng tệp (`256 MiB` CSV, `512 MiB` `.npz` giải nén) đóng vai trò biện pháp phòng vệ đầu vào (heuristic input safeguards), không thay thế số đo RSS cô lập.
- **So sánh Dense vs. Sparse trên GUI — ĐÃ TRIỂN KHAI:** Tab 3 (`3. Dense vs CSR`) tách bạch rõ 4 thành phần: (1) Dense theoretical storage tính bằng công thức $8 \cdot m \cdot n$ bytes ở `float64` (không cấp phát mảng Dense lớn), (2) CSR array storage thực tế (`row_ptr.nbytes + col_idx.nbytes + values.nbytes`), (3) thời gian `matvec` thực đo (CSR vòng lặp Python vs NumPy C/BLAS) chỉ trên ma trận nhỏ ($m \cdot n \le 40{,}000$), và (4) bằng chứng Peak/Current Process RSS của tiến trình GUI (tách biệt với số đo cô lập từng workload tại `reports/baseline_ram.md`).
- **Kiểm chứng độ đúng trên GUI — ĐÃ TRIỂN KHAI & ĐỒNG BỘ HỢP ĐỒNG:**
  - `src/gui/app.py::verify_operation_against_reference()` thực hiện kiểm chứng đối chiếu độc lập trên ma trận nhỏ ($m \cdot n \le 40{,}000$, `rtol=1e-9, atol=1e-12`), hiển thị `MATCH` / `MISMATCH` kèm `max_abs_diff`; với ma trận lớn ($m \cdot n > 40{,}000$) hiển thị `N/A — Matrix too large` và không cấp phát Dense.
  - Tuân thủ nghiêm ràng buộc: không import `tests/reference_dense.py`, không thay thế kết quả CSR bằng kết quả Dense, không hardcode nhãn `Verified`. Đã được đồng bộ chính thức vào `docs/INTEGRATION_CONTRACT.md` §6.

### 9.2. Các mục hoãn (Không thuộc yêu cầu bắt buộc của rubric)
- *(Đã giải quyết)* Xử lý `row_sum()` arithmetic overflow (`src/core/csr.py#L99-L100`) — đã kiểm tra `math.isfinite(total)` và raise `ValueError`, có test kiểm chứng tại `tests/test_csr_matrix.py`.
- Cơ chế immutability sâu hơn `flags.writeable = False` (giới hạn `setflags(write=True)` đã được ghi nhận trong `src/core/README.md`).
- Các phép toán bổ sung ngoài 4 phép toán lõi (ví dụ `matmul`, cộng 2 ma trận CSR).
- Hỗ trợ định dạng file ngoài phạm vi (như Matrix Market) ngoài CSV/COO và CSR `.npz`.

### 9.3. Rủi ro chính & Cách giảm thiểu

| Rủi ro | Ảnh hưởng | Biện pháp giảm thiểu |
|---|---|---|
| 1M NNZ gây tràn RAM hoặc quá chậm khi tạo list tuple Python trong `read_coo()` / `conversion.py` | Không đạt yêu cầu 100k×1M hoặc vượt RAM budget | TV3 + TV4 đo sớm ở CP0–CP2 (18–23/12) thay vì đợi đến 26/12; TV3 chốt định dạng on-disk CSR phù hợp trong bản đặc tả thiết kế I/O sau khi kiểm tra tương thích repository và hành vi RAM. |
| TV1 bị kẹt ở phần thiết kế giao diện làm trễ tích hợp 4 phép toán | Trễ CP1–CP2 | Bắt buộc giao vertical slice đơn giản ở CP0 (20/12) trước khi trau chuốt giao diện; giữ code Tkinter đơn giản, dễ hiểu. |
| Vẽ Nonzero Map trên ma trận lớn làm treo Tkinter | Hỏng trải nghiệm demo | Áp dụng nghiêm trạng thái `Complete` / `Partial` / `Disabled` từ `docs/INTEGRATION_CONTRACT.md`, không gọi `to_dense()`. |
| Thời gian từ 18/12 đến 29/12 ngắn (11 ngày) | Dồn việc cuối kỳ | Chạy song song GUI (TV1), Test (TV2), Large-scale I/O (TV3), Benchmark (TV4) ngay từ CP0; khóa tính năng ngày 27/12. |

---

## 10. Final Acceptance Checklist (Cập nhật 26/12/2026)

### Core Correctness
- [x] Cả 4 phép toán (`get`, `row_sum`, `matvec`, `transpose`) hoạt động chính xác trực tiếp trên CSR (không densify).
- [x] Duplicate coordinates cộng dồn theo đúng thứ tự input; tổng bằng `0` và explicit zero bị loại bỏ.
- [x] Ma trận rỗng (kích thước dương, `nnz == 0`) và hàng rỗng xử lý đúng.
- [x] Đối chiếu với `DenseReference` pass trên toàn bộ test suite (`rtol=1e-9, atol=1e-12`).

### Large-scale I/O & Memory
- [x] Hỗ trợ đọc/ghi trên đĩa cho ma trận CSR (`src/io/csr_store.py`) và vượt qua kiểm thử round-trip + negative validation.
- [x] Đã chạy và xác minh thực tế quy mô tối thiểu **100,000 hàng và 1,000,000 NNZ**.
- [x] RAM budget (`1 GiB`) được công bố rõ ràng và đã đo **peak process RSS thực tế** trên toàn bộ pipeline (`431.3 MiB` trên macOS — `reports/baseline_ram.md`).
- [x] Báo cáo đầy đủ và tách bạch: `nnz`, index overhead, CSR array storage (`nbytes`) và actual peak process RSS.

### GUI Workbench
- [x] Dùng IO parser (`read_coo`, `load_csr`/`save_csr`) và `CSRMatrix` thật; đã gỡ bỏ hoàn toàn prototype backend Tuần 1.
- [x] Đủ điều khiển: nạp/chỉnh sửa ma trận (CSV, CSR `.npz`, Demo Scenarios, COO text), chọn phép toán, nhập vector `x` cho `matvec`, `Reset`.
- [x] Một Nonzero Map thống nhất đọc trực tiếp từ `row_ptr`, `col_idx`, `values` (không `to_dense()`), có nhãn `Complete` / `Complete — Enlarged Markers` / `Disabled` trung thực.
- [x] Hiển thị tách bạch Dense vs. Sparse (Dense theoretical storage `float64` không cấp phát mảng lớn, CSR array storage, thời gian `matvec` CSR vs NumPy Dense trên ma trận nhỏ, Process RSS khi OS hỗ trợ), kết quả số thực tế, và kiểm chứng độc lập tối giản cho ma trận nhỏ (`MATCH`/`MISMATCH` + `max_abs_diff`; `N/A — Matrix too large` khi $m \cdot n > 40{,}000$; không import `tests/reference_dense.py`).
- [x] Chuyển trạng thái đúng `docs/INTEGRATION_CONTRACT.md` (`transpose` không ghi đè `input_matrix`, phép toán lỗi/nạp file lỗi/tệp quá lớn không phá state hợp lệ, không lộ kết quả cũ).
- [x] Kiểm thử chấp nhận GUI tự động trên Fedora Linux (Xvfb, Tk 9.0.4, Matplotlib 3.11.2): 10/10 kịch bản chức năng pass, `0` ngoại lệ, `1024×700` và `1280×800` không cắt chữ sau bản sửa bố cục.
- [ ] Kiểm tra trực tiếp trên desktop thật (Niri Wayland compositor và/hoặc macOS Aqua, xác nhận độ tương phản `ttk.Button` `clam` và tương tác chuột trực tiếp) — *chờ xác nhận thủ công của người dùng*.

### Performance & Benchmarks
- [x] Benchmark chạy tái lập được cho cả phân bố **uniform** và **power-law**.
- [x] Có kết quả đo thực tế (macOS) tại các mốc **10k, 100k và 1M NNZ** (`reports/benchmark_results.csv`, `reports/benchmark_report.md`).
- [x] Báo cáo đủ thời gian (**conversion time**, **matvec time**) và tách bạch rõ 4 chỉ số bộ nhớ: **Dense theoretical storage**, **CSR array storage**, **actual peak process RSS** và **memory per nonzero**.
- [x] Có workload chứng minh Dense ưu thế hơn Sparse (`dense_preferred`, mật độ 60%) kèm số liệu thực tế và phân tích Python loop vs NumPy C/BLAS.

### Documentation & Presentation
- [x] `README.md`, `src/gui/README.md`, `reports/algo_analysis.md`, `MATRIX_CONVENTIONS.md`, `docs/INTEGRATION_CONTRACT.md`, `demo_cases/DEMO_GUIDE.md` đã đồng bộ với mã nguồn hiện hành.
- [x] Demo chuẩn `2×3` (`Ax = [18, 38]`) và luồng demo quy mô lớn tái lập được ổn định.
- [x] Các giới hạn còn tồn tại (hiển thị desktop macOS chưa xác minh trực tiếp, provenance Linux vs macOS, báo cáo tổng hợp ~20 trang) được ghi nhận trung thực.
- [ ] Hoàn thiện báo cáo kỹ thuật tổng hợp ~20 trang (8 chương), merge `final-rc` → `main` sau nghiệm thu TV5, và tổng duyệt thuyết trình cả 5 thành viên (TV1–TV5).
