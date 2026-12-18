# Kế hoạch Thực thi Tuần 2 — Sparse Matrix Computation Engine

> **Trạng thái:** Kế hoạch thực thi chính thức cho Tuần 2 (cập nhật ngày 18/12/2026)
> **Mốc thuyết trình:** 29/12/2026
> **Hợp đồng tích hợp:** `docs/INTEGRATION_CONTRACT.md`
> **Quy ước dữ liệu chuẩn:** `MATRIX_CONVENTIONS.md`
> **Baseline hiện tại:** Nhánh `main` tại commit `df72ca4` (243/243 tests pass)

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

> **Lưu ý kiểm chứng:** File fixture này **chưa tồn tại** trong `data/sample/` (hiện chỉ có `empty_matrix.csv`, `sample_matrix.csv`, `single_entry.csv`, `special_cases.csv`, `team_matrix.csv` và thư mục `invalid/`). TV3 chịu trách nhiệm tạo/chốt file demo này trong Tuần 2.

---

## 2. Phạm vi và Mức độ ưu tiên (Scope & Priority)

### P0 — Bắt buộc hoàn thành tại CP3 (25/12) và ổn định trước Feature Freeze (27/12)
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

## 3. Hiện trạng Repository (Current Repository Baseline)

Kiểm chứng trực tiếp trên nhánh `main` tại commit `df72ca4` (`python -m pytest -q` → **243 passed, 0 failed**):

| Khu vực | File hiện có | Trạng thái thực tế | Lưu ý để không làm lại việc đã xong |
|---|---|---|---|
| **CSR Core & Validation** | `src/core/_validation.py`, `conversion.py`, `csr.py`, `__init__.py` | **Đã hoàn thành & kiểm thử** | Đủ `CSRMatrix`, 7 invariants, `from_coo`, `get`, `row_sum`, `matvec`, `transpose`, `to_dense`. Không viết lại. |
| **CSV Reader & Fixtures** | `src/io/reader.py`, `data/sample/` (5 file hợp lệ + 12 file `invalid/`) | **Đã hoàn thành cho quy mô nhỏ/vừa** | `read_coo()` đọc file tuần tự từng dòng (`enumerate(f)`), **nhưng vẫn vật chất hóa toàn bộ bộ ba COO trong RAM** vào `COOData.entries` (không phải out-of-core hay memory-bounded); chặn dim `< 1`, giữ nguyên duplicate/zero. Chưa có ghi/đọc CSR trên đĩa và chưa kiểm thử 100k×1M kèm đo RAM. |
| **Test Suite & Oracle** | `tests/reference_dense.py`, 7 file `tests/test_*.py`, `tests/test_cases.md` | **Đã hoàn thành cho Core & IO hiện có** | 243 tests pass (gồm unit, randomized, đại số, `IO → Core` integration). Chưa có test cho I/O quy mô lớn và GUI state thật. |
| **GUI** | `src/gui/app.py`, `heatmap.py`, `mock_backend.py`, `README.md` | **Prototype / Mock (Tuần 1)** | Vẫn dùng `MockCSR` và stub `_browse_file()`. Trọng tâm tích hợp của TV1 ở Tuần 2. |
| **Benchmarks & Reports** | `benchmarks/.gitkeep`, `reports/algo_analysis.md` | **Chưa triển khai benchmark** | `reports/algo_analysis.md` là bản draft Tuần 1 (đã sửa complexity `matvec` & `transpose`); chưa có script benchmark. |
| **Contract & Quy ước** | `MATRIX_CONVENTIONS.md`, `docs/INTEGRATION_CONTRACT.md` | **Đã chốt (Frozen)** | Giữ nguyên làm chuẩn kiểm tra cho mọi PR Tuần 2. |

---

## 4. Phân công Đầu việc và Trách nhiệm

| Thành viên | Khu vực sở hữu | Trách nhiệm chính Tuần 2 | Đầu ra bắt buộc |
|---|---|---|---|
| **TV1** (Mai Hoàng Gia Bảo) | `src/gui/` | Thiết kế lại GUI theo hướng Workbench, nối `read_coo()` & `CSRMatrix`, bỏ `MockCSR`, dựng Nonzero Map từ CSR arrays, quản lý state & hiển thị bằng chứng. | GUI chạy IO & Core thật theo 3 mốc (vertical slice → 4 ops → state & evidence); tự giải thích được toàn bộ code mình viết. |
| **TV2** (Nguyễn Trần Phước Lộc) | `tests/` | Audit bộ test hiện tại (giữ nguyên coverage Tuần 1), viết test cho I/O quy mô lớn/round-trip, test state GUI (headless), đối chiếu `DenseReference`. | Bộ test mở rộng pass 100%, phủ state GUI (`transpose`, `Reset`, lỗi, chống stale result) và I/O mới. |
| **TV3** (Trần Như Phú) | `src/io/`, `data/`, docs input | Đo RAM pipeline CSV→COO→CSR hiện tại, viết bản đặc tả thiết kế I/O ngắn (format, metadata, empty handling, interface, RAM behavior), triển khai on-disk I/O cho ma trận lớn ($\ge 100\text{k}$ hàng, $1\text{M}$ NNZ), test round-trip, tạo fixture demo (`2×3`). | Bản đặc tả thiết kế I/O ngắn + pipeline I/O đĩa đạt mốc 100k×1M có đo peak process RSS (phối hợp TV4) + bộ fixture demo/valid/invalid. |
| **TV4** (anhdaden) | `benchmarks/`, `reports/` *(hỗ trợ `src/core/` khi có bug repro)* | Xây dựng workload uniform & power-law, benchmark 10k/100k/1M NNZ, chứng minh dense-preferred workload, hỗ trợ TV3 đo peak process RSS (tách bạch 4 chỉ số bộ nhớ); chỉ sửa Core khi có lỗi tái lập. | Script benchmark tái lập được, kết quả máy đọc được (CSV/JSON) + báo cáo hiệu năng & RAM tách rõ 4 chỉ số bộ nhớ. |
| **TV5** (Technical Coordinator) | Tích hợp, Review & Nghiệm thu | Tạo nhánh `week2-integration` từ `main`, review PR theo contract, theo dõi rubric, chạy regression & nghiệm thu end-to-end, điều phối báo cáo/slides/rehearsal. | Nhánh tích hợp sạch, acceptance checklist hoàn chỉnh, bản RC sẵn sàng thuyết trình 29/12. |

### Chi tiết triển khai, ranh giới & mốc bàn giao theo từng thành viên

> **Quy ước deadline:** `20:00 (GMT+7)` cho mọi mốc bàn giao, trừ khi có thông báo khác.

- **TV1 — GUI Workbench & Integration (tránh code phức tạp kiểu framework/factory):**
  - **19/12:** Nộp bản mockup GUI tĩnh bằng HTML (`docs/ui_reference/workbench_mockup.html`).
  - **20/12 (CP0):** Chốt bố cục GUI và thống nhất cách GUI gọi trực tiếp các hàm Core & I/O thật.
  - **22/12 (CP1):** Demo vertical slice chạy thật đầu tiên: nhập/nạp ma trận nhỏ → `CSRMatrix` → kết quả phép toán thật.
  - **24/12 (CP2):** Tích hợp đủ 4 phép toán (`get`, `row_sum`, `matvec`, `transpose`), thêm **COO text input/editor đơn giản** (không cần spreadsheet editor), nhập vector `x`, Nonzero Map trực tiếp từ `row_ptr`/`col_idx`/`values` và thống kê cơ bản.
  - **25/12 (CP3):** Gỡ bỏ `MockCSR` khỏi luồng chạy chính; hoàn thiện tích hợp backend thật, kiểm tra hợp lệ đầu vào, quản lý trạng thái (`input_matrix` / `operation_result`, `Reset`, giữ state khi lỗi, `Complete`/`Partial`/`Disabled`), bằng chứng Dense vs. Sparse tách bạch (Dense theoretical storage `float64` không cấp phát mảng lớn, CSR array `nbytes`, thời gian chạy phép toán tương đương, bằng chứng RSS khi có sẵn) và **kiểm chứng độ đúng độc lập tối giản cho ma trận nhỏ** (`Match`/`Mismatch` + sai số số học theo `rtol=1e-9, atol=1e-12`; báo không khả dụng/không chạy với ma trận lớn; không import `tests/reference_dense.py`, không thay thế tính toán CSR bằng Dense, không hardcode nhãn `Verified`).
  - **26/12 (Buffer):** Sửa lỗi GUI, xác minh tích hợp và chuẩn bị luồng demo cuối cùng. **Không thêm tính năng UI mới.**
  - *Yêu cầu bắt buộc:* TV1 phải hiểu và giải thích được từng hàm chính mình viết trong buổi thuyết trình.
- **TV2 — Testing & Correctness (kế thừa thay vì viết lại):**
  - Rà soát `tests/test_conversion.py`, `test_csr_matrix.py`, `test_operations.py`, `test_integration.py`, `test_reader.py` trước; **không** viết lại các Core integration test đã hoàn thiện ở Tuần 1.
  - **19/12:** Nộp báo cáo rà soát (audit) bộ test hiện có và các khoảng trống coverage cần bổ sung.
  - **21/12:** Nộp PR test đầu tiên phủ các ca Core/I/O quan trọng, đầu vào không hợp lệ và ca biên.
  - **23/12:** Hoàn thiện integration tests và kiểm chứng độc lập bằng `DenseReference` (`rtol=1e-9, atol=1e-12`) cho ma trận nhỏ.
  - **25/12 (CP3):** Hoàn thiện bộ test bắt buộc: ma trận rỗng, hàng rỗng, duplicate coordinates, zero cancellation, invalid indices, sai dimension, I/O mới & round-trip, và logic quản lý state GUI chạy headless (`transpose` không ghi đè `input_matrix`, `Reset`, lỗi không để lại kết quả cũ).
  - **26/12 (Buffer):** Nộp kết quả kiểm thử cuối cùng và các giới hạn đã biết; chạy lại toàn bộ regression tests và xác minh tích hợp.
- **TV3 — Large-scale I/O (đo trước khi tối ưu & chốt thiết kế I/O trước khi code):**
  - Đo đạc mức tiêu thụ bộ nhớ thực tế của toàn bộ pipeline `CSV → read_coo() → CSRMatrix.from_coo()` hiện tại (lưu ý `read_coo()` đọc tuần tự từng dòng nhưng vẫn nạp toàn bộ `COOData.entries` vào RAM); xác định rõ bottleneck bộ nhớ trước khi tối ưu và **tránh viết lại parser nếu chưa có bằng chứng bottleneck**.
  - **19/12:** Nộp **bản nháp thiết kế I/O (I/O design draft)** gồm: (1) định dạng lưu trên đĩa (chọn sau khi kiểm tra tương thích với repository, không áp đặt trước), (2) metadata bắt buộc (`n_rows`, `n_cols`, `nnz`, tên mảng và `dtypes`), (3) cách xử lý ma trận rỗng (`nnz == 0`, kích thước dương) và hàng rỗng, (4) giao diện đọc/ghi (read/write interface), và (5) hành vi RAM kỳ vọng.
  - **20/12 (CP0):** Chốt định dạng I/O và giao diện với TV1 và TV4 (kèm chuẩn bị fixture demo `2×3` ở Mục 1.2).
  - **22/12 (CP1):** Hoàn thiện chức năng lưu/đọc (save/load) cơ bản và demo round-trip thành công trên ma trận nhỏ.
  - **24/12 (CP2):** Demo I/O quy mô lớn với tối thiểu **100,000 hàng và 1,000,000 NNZ**.
  - **25/12 (CP3):** Hoàn thiện triển khai (giữ tương thích `COOData` và `CSRMatrix`), xác minh round-trip và bằng chứng bộ nhớ; hoàn tất giao diện I/O.
  - **26/12 (Buffer):** Sửa các lỗi còn lại, xác minh lại bằng chứng và xác nhận giao diện I/O đã đóng băng.
- **TV4 — Benchmark & Performance (số liệu thật & tách bạch 6 chỉ số đo):**
  - Chạy đo thực tế trên cùng cấu hình máy với seed cố định; xuất số liệu máy đọc được (CSV/JSON).
  - **Các chỉ số đo bắt buộc:** (1) **Conversion time**, (2) **Matvec time**, (3) **Actual peak process RSS** (chỉ số bộ nhớ thực tế chính), (4) **CSR array storage (`nbytes`)**, (5) **Memory per NNZ**, và (6) **Dense theoretical storage (`float64`)**. Tiếp tục tách bạch rõ dung lượng lý thuyết, CSR array storage, process RSS và `tracemalloc` (chỉ dùng `tracemalloc` làm thông tin bổ sung về cấp phát Python vì không phản ánh đầy đủ C-buffer của NumPy).
  - **20/12 (CP0):** Chốt thiết kế benchmark, workloads (uniform & power-law + dense-preferred), metrics và kích thước đo.
  - **22/12 (CP1):** Hoàn thiện script/khung benchmark và chạy demo thành công trên workload nhỏ.
  - **24/12 (CP2):** Nộp kết quả benchmark sơ bộ cho cả workload uniform và power-law.
  - **25/12 (CP3):** Hoàn tất benchmark đầy đủ cho các mốc **10k, 100k và 1M NNZ** (uniform, power-law và ít nhất 1 dense-preferred workload).
  - **26/12 (Buffer):** Xác minh khả năng tái lập, hoàn thiện bảng kết quả, biểu đồ và báo cáo hiệu năng; hỗ trợ TV3 đo peak process RSS khi cần. Không tự sửa Core nếu không có test tái hiện lỗi.
- **TV5 — Technical Review & Integration Lead (review và điều phối, không làm thay code của nhóm):**
  - Đóng vai trò người gác cổng contract (`MATRIX_CONVENTIONS.md`, `docs/INTEGRATION_CONTRACT.md`) và điều phối tích hợp:
  - **18/12:** Chốt nhánh tích hợp (`week2-integration`) và trách nhiệm từng thành viên.
  - **20/12 (CP0):** Review và phê duyệt các quyết định thiết kế/giao diện tại CP0.
  - **22/12 (CP1):** Review vertical slice hoạt động đầu tiên và nhận diện các integration blockers.
  - **23/12:** Hoàn tất review tại Integration Checkpoint, phân công chủ sở hữu và deadline cho từng blocker.
  - **25/12 (CP3):** Thực hiện review nghiệm thu P0 cuối cùng và ghi nhận rõ các yêu cầu đạt/chưa đạt.
  - **26/12 (Buffer):** Xác minh việc xử lý blocker và trạng thái regression.
  - **27/12:** Thực thi **Feature Freeze** chính thức.
  - **28/12:** Xác minh Final RC, báo cáo, slide và luồng thuyết trình.

---

## 5. Phụ thuộc và Các Mốc kiểm soát (Dependencies & Checkpoints)

```mermaid
flowchart TD
    CP0["CP0 (18-20/12): Design Freeze\nChốt nhánh week2-integration, GUI layout,\nđề xuất định dạng I/O, test audit & phương pháp benchmark"]

    CP0 --> TV1_VS["TV1: Vertical slice đầu tiên\n(Input -> CSR -> Operation -> Result)"]
    CP0 --> TV2_PR["TV2 (21/12): PR test đầu tiên\n(Core/IO, invalid inputs, edge cases)"]
    CP0 --> TV3_SL["TV3: Save/load cơ bản +\nround-trip ma trận nhỏ"]
    CP0 --> TV4_FW["TV4: Script/khung benchmark +\ndemo workload nhỏ"]

    TV1_VS --> CP1["CP1 (22/12): First Working Slice\nVertical slice GUI + I/O round-trip nhỏ + khung benchmark"]
    TV2_PR --> CP1
    TV3_SL --> CP1
    TV4_FW --> CP1

    CP1 --> IC["Integration Checkpoint (23/12)\nTích hợp thành phần, xử lý xung đột giao diện,\nTV2 hoàn thiện integration + DenseReference tests"]

    IC --> TV1_OPS["TV1: Tích hợp 4 phép toán CSR +\nvector input + Nonzero Map + thống kê cơ bản"]
    IC --> TV3_LG["TV3: Demo I/O quy mô lớn\n(>= 100k hàng, 1M NNZ)"]
    IC --> TV4_PRE["TV4: Kết quả benchmark sơ bộ\n(uniform & power-law)"]

    TV1_OPS --> CP2["CP2 (24/12): Core Features Complete\nĐủ 4 ops trên GUI, I/O quy mô lớn & benchmark sơ bộ"]
    TV3_LG --> CP2
    TV4_PRE --> CP2

    CP2 --> CP3["CP3 (25/12): Feature Complete\nHoàn tất mọi P0 (bỏ MockCSR, full test suite,\nI/O + RAM evidence, benchmark 10k/100k/1M + dense-preferred)"]

    CP3 --> BUF["Stabilization & Acceptance Buffer (26/12)\nSửa blocker, chạy lại test/benchmark, xác minh bằng chứng\n(KHÔNG thêm tính năng mới)"]
    BUF --> FF["Feature Freeze (27/12)\nKhóa tính năng chính thức; chỉ sửa lỗi thiết yếu & docs"]
    FF --> RC["Final RC (28/12)\nTích hợp cuối, clean-run, báo cáo, slides & rehearsal"]
    RC --> DEMO["Presentation (29/12)\nThuyết trình & demo cuối kỳ"]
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

> **Quy ước deadline:** `20:00 (GMT+7)` mỗi ngày, trừ khi có thông báo khác.
> **Điều chỉnh tiến độ:** Đẩy **CP3 – Feature Complete** lên **25/12** để dành riêng **26/12** làm ngày đệm ổn định & nghiệm thu (không thêm tính năng mới), giữ nguyên **Feature Freeze 27/12**, **Final RC 28/12** và **Presentation 29/12**.

| Ngày | Mốc | Kết quả bắt buộc (Required outcome) | Sản phẩm bàn giao theo thành viên |
|---|---|---|---|
| **18/12 (T6)** | **Task confirmation** | Chốt phân công, nhánh Git và danh mục bàn giao. | **TV5:** Tạo nhánh `week2-integration` từ `main` và xác nhận trách nhiệm từng thành viên. Toàn nhóm xác nhận phạm vi đầu việc Tuần 2. |
| **19/12 (T7)** | **Design & audit submission** | Hoàn tất mockup GUI, test audit, bản nháp thiết kế I/O và thiết kế benchmark. | **TV1:** Nộp static HTML GUI mockup (`docs/ui_reference/workbench_mockup.html`). **TV2:** Nộp audit bộ test hiện có & khoảng trống coverage. **TV3:** Nộp bản nháp thiết kế I/O (định dạng, metadata, dtypes, read/write interface) & đo RAM pipeline hiện tại. **TV4:** Chuẩn bị thiết kế benchmark. |
| **20/12 (CN)** | **CP0 – Design Freeze** | Chốt giao diện tích hợp, bố cục GUI, đề xuất định dạng I/O và phương pháp benchmark. | **TV1:** Chốt bố cục GUI & cách gọi Core/IO thật *(chưa yêu cầu vertical slice ở CP0)*. **TV3:** Chốt định dạng & giao diện I/O với TV1, TV4 (kèm fixture demo `2×3`). **TV4:** Chốt thiết kế benchmark, workloads, metrics & kích thước đo. **TV5:** Review & duyệt các quyết định thiết kế/giao diện tại CP0. |
| **21/12 (T2)** | **Implementation checkpoint 1** | Nộp các PR triển khai đầu tiên. | **TV2:** Nộp PR test đầu tiên cho các ca Core/IO quan trọng, invalid inputs & edge cases. **TV1, TV3, TV4:** Mở các PR triển khai đầu tiên hướng tới CP1. |
| **22/12 (T3)** | **CP1 – First Working Slice** | Demo luồng `Input → CSR → Operation → Result`; I/O round-trip cơ bản cho ma trận nhỏ hoạt động. | **TV1:** Demo vertical slice hoạt động đầu tiên (nạp/nhập ma trận nhỏ → `CSRMatrix` → kết quả phép toán thật). **TV3:** Hoàn thiện save/load cơ bản & demo round-trip ma trận nhỏ. **TV4:** Hoàn thiện script/khung benchmark & demo trên workload nhỏ. **TV5:** Review vertical slice và nhận diện các integration blockers. |
| **23/12 (T4)** | **Integration checkpoint** | Tích hợp các thành phần và xử lý xung đột giao diện. | **TV2:** Hoàn thiện integration tests và kiểm chứng độc lập bằng `DenseReference` cho ma trận nhỏ. **TV5:** Hoàn tất review Integration Checkpoint, gán chủ sở hữu & deadline cho từng blocker. **TV1, TV3, TV4:** Phối hợp xử lý xung đột giao diện. |
| **24/12 (T5)** | **CP2 – Core Features Complete** | Đủ 4 phép toán CSR tích hợp trên GUI, I/O cơ bản/quy mô lớn và benchmark sơ bộ. | **TV1:** Tích hợp đủ `get`, `row_sum`, `matvec`, `transpose`, nhập vector, Nonzero Map & thống kê cơ bản. **TV3:** Demo I/O quy mô lớn với $\ge 100{,}000$ hàng và $1{,}000{,}000$ NNZ. **TV4:** Nộp kết quả benchmark sơ bộ cho uniform & power-law. |
| **25/12 (T6)** | **CP3 – Feature Complete** | Hoàn tất toàn bộ yêu cầu P0 kèm đầy đủ bằng chứng test và benchmark. | **TV1:** Bỏ `MockCSR` khỏi luồng chính; hoàn thiện backend thật, validation, states, Dense vs. Sparse & kiểm chứng nhỏ. **TV2:** Hoàn thiện bộ test bắt buộc (ma trận rỗng, hàng rỗng, duplicate, zero cancellation, invalid indices, sai dimension, GUI state). **TV3:** Hoàn thiện I/O, xác minh round-trip & bằng chứng RAM, chốt giao diện. **TV4:** Hoàn tất benchmark 10k, 100k, 1M NNZ (uniform, power-law & $\ge 1$ dense-preferred). **TV5:** Nghiệm thu P0 cuối cùng, ghi nhận đạt/chưa đạt. |
| **26/12 (T7)** | **Stabilization & Acceptance Buffer** | Xử lý các blocker còn lại, xác minh kết quả, chạy lại test & benchmark. **Không thêm tính năng mới.** | **TV1:** Sửa lỗi GUI, xác minh tích hợp, chốt luồng demo (không thêm UI feature). **TV2:** Nộp kết quả test cuối, giới hạn đã biết & chạy lại regression. **TV3:** Sửa lỗi còn lại, xác minh bằng chứng & đóng băng giao diện I/O. **TV4:** Xác minh tái lập, chốt bảng/biểu đồ/báo cáo & hỗ trợ TV3 đo peak RSS nếu cần. **TV5:** Xác minh xử lý blocker & trạng thái regression. |
| **27/12 (CN)** | **Feature Freeze** | Khóa tính năng chính thức; chỉ sửa lỗi thiết yếu, chạy regression và hiệu chỉnh tài liệu. | **TV5:** Thực thi Feature Freeze chính thức. Toàn nhóm chỉ sửa bug P0/P1 thiết yếu, chạy lại regression suite và soát tài liệu. |
| **28/12 (T2)** | **Final Release Candidate** | Tích hợp cuối, kiểm chứng clean-run, hoàn thiện báo cáo, slides và diễn tập. | **TV5:** Xác minh Final RC, báo cáo, slides & luồng thuyết trình. Toàn nhóm cập nhật `README.md`, `src/gui/README.md`, `reports/algo_analysis.md` theo số liệu thật, chạy thử demo `2×3` & file lớn, tổng duyệt (rehearsal). |
| **29/12 (T3)** | **Presentation** | Thuyết trình và demo sản phẩm cuối kỳ. | Toàn nhóm trình bày kiến trúc, demo trực tiếp Workbench, trình bày số liệu benchmark/RAM và trả lời câu hỏi kỹ thuật (mỗi thành viên tự giải thích phần code mình phụ trách). |

---

## 8. Definition of Done (Tiêu chí hoàn tất Tuần 2)

- **Chức năng & Hợp đồng:** Toàn bộ luồng `CSV → read_coo() → CSRMatrix.from_coo() → 4 operations → GUI` chạy trên backend thật (không `MockCSR`), tuân thủ 100% `MATRIX_CONVENTIONS.md` và `docs/INTEGRATION_CONTRACT.md`.
- **Quy mô lớn & Bộ nhớ:** Có bằng chứng chạy thật on-disk I/O với $\ge 100{,}000$ hàng và $\ge 1{,}000{,}000$ NNZ, round-trip chính xác, kèm số đo peak process memory so với RAM budget đã công bố.
- **Hiệu năng:** Có script benchmark tái lập được và số liệu thực đo cho 10k / 100k / 1M NNZ (uniform & power-law) cùng ít nhất 1 dense-preferred workload.
- **Kiểm thử & Tài liệu:** `python -m pytest -q` pass 100% (không regression so với baseline 243 tests); tài liệu phản ánh đúng thực tế; mọi thành viên giải thích được phần code mình phụ trách.

---

## 9. Các mục hoãn (Deferred Items) và Rủi ro

### 9.1. Quyết định kỹ thuật & Giả định cần kiểm chứng
- **RAM budget đề xuất ban đầu: `1 GiB`** — đây là **mục tiêu quy hoạch (planning target)**, **chưa** phải năng lực đã được đo kiểm. TV3 và TV4 cần đo **peak process RSS** thực tế trên 100k hàng × 1M NNZ (lưu ý `read_coo()` đọc từng dòng nhưng vẫn nạp toàn bộ `COOData.entries` vào list tuple Python trong RAM, cộng với các mảng tạm trong `conversion.py`; nếu vượt target cần ghi nhận rõ nguyên nhân hoặc tối ưu có căn cứ). Chỉ dùng `tracemalloc` làm số liệu phụ cho cấp phát Python và tách biệt với CSR array `nbytes`.
- **So sánh Dense vs. Sparse trên GUI:** Phân biệt rõ 4 thành phần: (1) Dense theoretical storage tính bằng công thức $8 \cdot n_{\text{rows}} \cdot n_{\text{cols}}$ bytes ở `float64` (**tuyệt đối không** cấp phát mảng Dense khổng lồ chỉ để tính dung lượng hay hiển thị so sánh), (2) CSR array storage thực tế (`row_ptr.nbytes + col_idx.nbytes + values.nbytes`), (3) thời gian thực thi đo được cho các phép toán tương đương, và (4) bằng chứng bộ nhớ tiến trình (RSS) khi có sẵn.
- **Kiểm chứng độ đúng trên GUI (Ngoại lệ phạm vi hẹp cần nhóm xác nhận):**
  - Để đáp ứng yêu cầu rubric về reference correctness check mà vẫn giữ GUI đơn giản, GUI sẽ hỗ trợ một **kiểm chứng đối chiếu độc lập tối giản (minimal independent reference check)** chỉ chạy trên **ma trận nhỏ** (dưới ngưỡng kích thước nhóm thống nhất).
  - Kiểm chứng này đối chiếu kết quả CSR của phép toán đang chọn với phép tính đối chiếu độc lập theo dung sai số thực (`rtol=1e-9, atol=1e-12`), hiển thị rõ `Match` / `Mismatch` và sai số số học khi phù hợp; với **ma trận lớn**, hiển thị rõ ràng rằng kiểm chứng không khả dụng / không được thực thi.
  - **Ràng buộc bắt buộc:** Không import `tests/reference_dense.py` vào production GUI, không thay thế phép toán CSR thực tế bằng tính toán Dense, và không bao giờ hiển thị nhãn `Verified` hardcode.
  - *Ghi chú hợp đồng:* Đây là **ngoại lệ phạm vi hẹp (narrowly scoped exception)** so với giới hạn bỏ Verification UI trước đây trong `docs/INTEGRATION_CONTRACT.md`; cần nhóm duyệt chính thức nếu muốn cập nhật phụ lục/sửa đổi tài liệu hợp đồng đang freeze.

### 9.2. Các mục hoãn (Không thuộc yêu cầu bắt buộc của rubric)
- Đánh giá/xử lý `row_sum()` arithmetic overflow (`src/core/csr.py#L91-L97`) — backlog kỹ thuật riêng cho TV4, không chặn tích hợp trừ khi có yêu cầu P0.
- Cơ chế immutability sâu hơn `flags.writeable = False` (giới hạn `setflags(write=True)` đã được ghi nhận trong `src/core/README.md`).
- Các phép toán bổ sung ngoài 4 phép toán lõi (ví dụ `matmul`, cộng 2 ma trận CSR).
- Hỗ trợ định dạng file ngoài phạm vi (như Matrix Market) nếu không cần cho I/O đĩa.

### 9.3. Rủi ro chính & Cách giảm thiểu

| Rủi ro | Ảnh hưởng | Biện pháp giảm thiểu |
|---|---|---|
| 1M NNZ gây tràn RAM hoặc quá chậm khi tạo list tuple Python trong `read_coo()` / `conversion.py` | Không đạt yêu cầu 100k×1M hoặc vượt RAM budget | TV3 + TV4 đo sớm từ CP0–CP2 (18–24/12) thay vì đợi đến CP3 (25/12); TV3 chốt định dạng on-disk CSR phù hợp trong bản thiết kế I/O ở CP0 (20/12) sau khi kiểm tra tương thích repository và hành vi RAM. |
| TV1 bị kẹt ở phần thiết kế giao diện làm trễ tích hợp 4 phép toán | Trễ CP1–CP2 | Chốt mockup và bố cục ở CP0 (19–20/12), bắt buộc giao vertical slice đơn giản chạy thật tại **CP1 (22/12)** trước khi trau chuốt giao diện; giữ code Tkinter đơn giản, dễ hiểu. |
| Vẽ Nonzero Map trên ma trận lớn làm treo Tkinter | Hỏng trải nghiệm demo | Áp dụng nghiêm trạng thái `Complete` / `Partial` / `Disabled` từ `docs/INTEGRATION_CONTRACT.md`, không gọi `to_dense()`. |
| Thời gian từ 18/12 đến 29/12 ngắn (11 ngày) | Dồn việc cuối kỳ | Chạy song song GUI (TV1), Test (TV2), Large-scale I/O (TV3), Benchmark (TV4) ngay từ CP0; đẩy **CP3 – Feature Complete** lên **25/12**, dành riêng **26/12** làm ngày đệm ổn định & nghiệm thu (không thêm tính năng mới) trước **Feature Freeze 27/12**. |

---

## 10. Final Acceptance Checklist

### Core Correctness
- [ ] Cả 4 phép toán (`get`, `row_sum`, `matvec`, `transpose`) hoạt động chính xác trực tiếp trên CSR (không densify).
- [ ] Duplicate coordinates cộng dồn theo đúng thứ tự input; tổng bằng `0` và explicit zero bị loại bỏ.
- [ ] Ma trận rỗng (kích thước dương, `nnz == 0`) và hàng rỗng xử lý đúng.
- [ ] Đối chiếu với `DenseReference` pass trên toàn bộ test suite (`rtol=1e-9, atol=1e-12`).

### Large-scale I/O & Memory
- [ ] Hỗ trợ đọc/ghi trên đĩa cho ma trận CSR và vượt qua kiểm thử round-trip.
- [ ] Đã chạy và xác minh thực tế quy mô tối thiểu **100,000 hàng và 1,000,000 NNZ**.
- [ ] RAM budget được công bố rõ ràng và đã đo **peak process RSS thực tế** trên toàn bộ pipeline (không chỉ dựa vào `tracemalloc` hay `nbytes`).
- [ ] Báo cáo đầy đủ và tách bạch: `nnz`, index overhead, CSR array storage (`nbytes`) và actual peak process RSS.

### GUI Workbench
- [ ] Dùng IO parser (`read_coo`) và `CSRMatrix` thật; không còn `MockCSR` trong luồng thực thi chính.
- [ ] Đủ điều khiển: nạp/chỉnh sửa ma trận (COO text editor đơn giản), chọn phép toán, nhập vector `x` cho `matvec`, `Reset`.
- [ ] Một Nonzero Map thống nhất đọc trực tiếp từ `row_ptr`, `col_idx`, `values` (không `to_dense()`), có nhãn `Complete` / `Partial` / `Disabled` trung thực.
- [ ] Hiển thị tách bạch Dense vs. Sparse (Dense theoretical storage `float64` không cấp phát mảng lớn, CSR array storage, thời gian thực thi đo được, bằng chứng RSS khi có sẵn), kết quả số thực tế, và kiểm chứng độc lập tối giản cho ma trận nhỏ (`Match`/`Mismatch` + sai số số học; báo không khả dụng/không chạy với ma trận lớn; không hardcode `Verified`, không import `tests/reference_dense.py`).
- [ ] Chuyển trạng thái đúng `docs/INTEGRATION_CONTRACT.md` (`transpose` không ghi đè `input_matrix`, phép toán lỗi/nạp file lỗi không phá state hợp lệ, không lộ kết quả cũ).

### Performance & Benchmarks
- [ ] Benchmark chạy tái lập được cho cả phân bố **uniform** và **power-law**.
- [ ] Có kết quả đo thực tế tại các mốc **10k, 100k và 1M NNZ**.
- [ ] Báo cáo đủ thời gian (**conversion time**, **matvec time**) và tách bạch rõ 4 chỉ số bộ nhớ: **Dense theoretical storage**, **CSR array storage**, **actual peak process RSS** (chỉ số chính, không đánh đồng với `tracemalloc`), và **memory per nonzero**.
- [ ] Có ít nhất **1 workload chứng minh Dense ưu thế hơn Sparse** kèm số liệu thực tế.

### Documentation & Presentation
- [ ] `README.md`, `src/gui/README.md`, `reports/algo_analysis.md` phản ánh đúng sản phẩm cuối.
- [ ] Demo chuẩn `2×3` (`Ax = [18, 38]`) và luồng demo quy mô lớn tái lập được ổn định.
- [ ] Các lỗi còn tồn tại và mục hoãn được ghi nhận trung thực.
- [ ] Cả 5 thành viên (TV1–TV5) đều giải thích được rõ ràng phần implementation của mình.
