# Hướng dẫn Demo Thuyết trình — Sparse Matrix Computation Engine

Tài liệu này đi kèm 5 tệp dữ liệu chuẩn trong thư mục `demo_cases/`.

> **Phân biệt rõ trong tài liệu này:**
> - **[Đã kiểm chứng từ source/API]:** Mọi kích thước, `nnz`, mảng CSR, kết quả phép toán, độ phức tạp thuật toán và ngoại lệ đều được đối chiếu trực tiếp từ `src/io/reader.py`, `src/io/csr_store.py`, `src/core/csr.py`, `src/core/_validation.py`, `src/gui/state.py`, `src/gui/heatmap.py` và `src/gui/app.py`.
> - **[Đề xuất trình bày]:** Trình tự thao tác và câu trả lời gợi ý cho buổi thuyết trình.
> - **Các tính năng đã tích hợp trên Python GUI hiện tại:** chọn nhanh 5 kịch bản `demo_cases/` trên Header, banner lỗi nạp tệp nội tuyến (`Inline Load Error Banner`), nhập COO text, **Mở CSR (`.npz`)** trực tiếp qua `load_csr()`, **Lưu CSR (`.npz`)** qua `save_csr()`, cùng 3 tab Workspace (**Nonzero Pattern**, **CSR Inspector + Row Tracer**, **Dense vs CSR**).

> **Khởi chạy GUI hiện tại:** `python -m src.gui.app` (từ thư mục gốc repository).
> **Lưu & Mở CSR (`.npz`):**
> - **Mở CSR (`Mở CSR...`):** nạp trực tiếp tệp `.npz` qua `src.io.csr_store.load_csr()` (không đi qua `read_coo()` hay `CSRMatrix.from_coo()`).
> - **Lưu CSR (`Lưu CSR...`):** ghi ma trận đang hiển thị (`matrix_state.displayed_matrix`) xuống `.npz` qua `src.io.csr_store.save_csr()`:
>   - Trước khi `transpose()` (hoặc sau `get`, `row_sum`, `matvec`): lưu **`Input A`**.
>   - Sau khi `transpose()`: lưu **`Result Aᵀ`** (không ghi đè `Input A` gốc).
> **Lưu ý thuật ngữ bộ nhớ:** Phân biệt rạch ròi 3 đại lượng:
> 1. **CSR Array Storage:** `row_ptr.nbytes + col_idx.nbytes + values.nbytes` (dung lượng 3 mảng CSR).
> 2. **Dense Theoretical Storage:** `rows × cols × 8 bytes` (giả định `float64`, chỉ tính riêng mảng giá trị, chưa tính overhead runtime).
> 3. **Actual Process RSS:** Bộ nhớ tiến trình thực tế — trên macOS/Linux, Tab 3 (`Dense vs CSR`) hiển thị Peak Process RSS của tiến trình GUI qua `resource.getrusage` (tích lũy từ lúc khởi chạy ứng dụng, không thuộc riêng ma trận đang nạp; tách biệt hoàn toàn với CSR Array Storage); số đo cô lập từng tiến trình cho pipeline quy mô lớn nằm tại `reports/baseline_ram.md` và `reports/benchmark_report.md`.
> 4. **Kiểm chứng đối chiếu độc lập trên GUI:** Với ma trận nhỏ ($m \cdot n \le 40{,}000$), GUI đối chiếu tự động kết quả CSR với phép tính Dense độc lập (`rtol=1e-9, atol=1e-12`) và hiển thị `MATCH` / `MISMATCH` + `max_abs_diff`; với ma trận lớn ($m \cdot n > 40{,}000$) hiển thị `N/A — Matrix too large` và không bao giờ cấp phát Dense.

---

## 1. Lộ trình thuyết trình đề xuất (8–10 phút)

1. **Giới thiệu ma trận cơ bản (`01_basic_2x3.csv`):** Nạp file, giới thiệu kích thước `2 × 3`, `NNZ = 3`, `Density = 50%` và Nonzero Map.
2. **Giải thích cấu trúc CSR:** Chỉ đồng thời Nonzero Map và 3 mảng `row_ptr = [0, 1, 3]`, `col_idx = [1, 0, 2]`, `values = [3, 2, 4]`.
3. **Demo các phép toán trực tiếp trên CSR:** Chạy `get(1, 2)`, `get(0, 0)`, `row_sum(1)` và `matvec([5, 6, 7])`.
4. **Demo `transpose()` không ghi đè ma trận gốc:** Chạy `transpose()` để thấy `Aᵀ` (`3 × 2`, `col_idx = [1, 0, 1]`), sau đó chạy lại `get(1, 2)` hoặc `Reset` để chứng minh `input_matrix` (`A`) vẫn giữ nguyên `2 × 3`.
5. **So sánh Dense vs CSR (`02_dense_like_50x50.csv`):** Trình bày công thức ngưỡng mật độ chuyển giao $d_{\text{threshold}}$ và chứng minh trung thực rằng với ma trận dày (`100%`), CSR tốn `40,408 B` so với `20,000 B` của Dense (`2.02×`).
6. **Chứng minh ưu thế CSR trên ma trận lớn thưa (`03_large_sparse_100k_1200.csv`):** Nạp `100,000 × 100,000` (`1,200 NNZ`): Dense cần **80,000,000,000 bytes (80 GB thập phân, xấp xỉ 74.5 GiB)**, CSR chỉ cần **819,208 B (~819.2 KB)** (nhỏ hơn ~97,655×) và vẫn chạy `get`/`row_sum` tức thì mà không gọi `to_dense()`.
7. **Giải thích ngưỡng vẽ Heatmap (`04_visualization_limit_5001.csv`):** Nạp ma trận `5,001 NNZ` vượt ngưỡng `5,000` của `src/gui/heatmap.py` đúng 1 phần tử → Nonzero Map báo `Disabled`, nhưng mọi phép toán CSR vẫn hoạt động bình thường.
8. **Xử lý lỗi đầu vào (`05_invalid_coo.csv`, nếu còn thời gian):** Nạp file lỗi định dạng dòng 3 → `read_coo()` báo `ValueError` kèm số dòng trên banner lỗi nội tuyến và `MatrixState` **giữ nguyên hoàn toàn** ma trận hợp lệ trước đó.
9. **Lưu & mở lại CSR (`.npz`):** Bấm **`Lưu CSR...`** để lưu ma trận đang hiển thị (`Input A` trước `transpose()`, hoặc `Result Aᵀ` sau `transpose()`), sau đó dùng **`Mở CSR...`** để nạp trực tiếp từ `.npz` qua `load_csr()` mà không cần parse lại CSV/COO.

---

## 2. Công thức ngưỡng chuyển giao bộ nhớ Dense vs CSR

Với quy ước kiểu dữ liệu hiện hành của dự án (`MATRIX_CONVENTIONS.md` & `src/core/csr.py`):
- `row_ptr`: `int64` = 8 bytes/phần tử (độ dài $m + 1$)
- `col_idx`: `int64` = 8 bytes/phần tử (độ dài $\text{NNZ}$)
- `values`: `float64` = 8 bytes/phần tử (độ dài $\text{NNZ}$)
- Dense array: `float64` = 8 bytes/ô (tổng $m \cdot n$ ô)

Ta có dung lượng mảng chính xác:
$$S_{\text{CSR}} = 16 \cdot \text{NNZ} + 8(m + 1), \qquad S_{\text{Dense}} = 8mn$$

Đặt $S_{\text{CSR}} = S_{\text{Dense}}$:
$$16 \cdot \text{NNZ} + 8(m + 1) = 8mn \implies \text{NNZ}_{\text{threshold}} = \frac{mn - m - 1}{2}$$

Do đó, **ngưỡng mật độ chuyển giao chính xác** là:
$$d_{\text{threshold}} = \frac{\text{NNZ}_{\text{threshold}}}{mn} = \frac{mn - m - 1}{2mn}$$

- Khi mật độ **vượt quá** $d_{\text{threshold}}$, mảng CSR sẽ lớn hơn mảng Dense.
- Với ma trận đủ lớn, $\frac{m + 1}{2mn} \to 0$ nên $d_{\text{threshold}}$ tiệm cận **50%**.
- Với ma trận nhỏ, chi phí cố định $8(m+1)$ của `row_ptr` kéo ngưỡng thực tế xuống thấp hơn 50%:

| Kích thước ($m \times n$) | Ngưỡng chính xác $d_{\text{threshold}}$ | Ý nghĩa trong bộ demo |
|---|---|---|
| `2 × 3` | $\dfrac{6 - 2 - 1}{12} = \mathbf{25.00\%}$ | Case 01 có mật độ `50% > 25%` nên CSR (`72 B`) lớn hơn Dense (`48 B`). |
| `50 × 50` | $\dfrac{2500 - 50 - 1}{5000} = \mathbf{48.98\%}$ | Case 02 có mật độ `100% > 48.98%` nên CSR (`40,408 B`) lớn hơn Dense (`20,000 B`). |
| `100,000 × 100,000` | $\dfrac{10^{10} - 10^5 - 1}{2 \cdot 10^{10}} \approx \mathbf{49.9995\%}$ | Case 03 có mật độ `0.000012% << 49.9995%` nên CSR tiết kiệm ~97,655×. |

---

## 3. Độ phức tạp thuật toán đã kiểm chứng từ mã nguồn (`src/core/csr.py`)

Ký hiệu: $m = n_{\text{rows}}$, $n = n_{\text{cols}}$, $\text{nnz} = \text{len}(\text{values})$, $k_i = \text{row\_ptr}[i+1] - \text{row\_ptr}[i]$ (số phần tử khác `0` trên hàng $i$).

| Phép toán | Vị trí mã nguồn | Vòng lặp / Thủ tục thực tế | Độ phức tạp thời gian | Bộ nhớ phụ |
|---|---|---|---|---|
| **`get(i, j)`** | `src/core/csr.py#L69-L86` | `check_index` $O(1)$ + binary search trên đoạn `col_idx[row_ptr[i] : row_ptr[i+1]]` độ dài $k_i$. | **$O(\log k_i)$** (nếu $k_i \ge 1$; $O(1)$ nếu hàng rỗng). Trường hợp xấu nhất: $O(\log \min(n, \text{nnz}))$. | $O(1)$ |
| **`row_sum(i)`** | `src/core/csr.py#L88-L98` | `check_index` $O(1)$ + vòng `for k in range(row_ptr[i], row_ptr[i+1])` cộng dồn và kiểm `math.isfinite`. | **$O(k_i)$** (hoặc $O(1)$ nếu hàng rỗng). Trường hợp xấu nhất: $O(\min(n, \text{nnz}))$. | $O(1)$ |
| **`matvec(x)`** | `src/core/csr.py#L100-L119`, `_validation.py#L13-L37` | (1) `check_vector_1d(x, n)` copy & kiểm hữu hạn vector $x$ độ dài $n$: $O(n)$; (2) cấp phát `result` dài $m$ và vòng ngoài `for i in range(n_rows)` + vòng trong duyệt toàn bộ `nnz` phần tử: $O(m + \text{nnz})$. | **Vòng tính lõi:** **$O(m + \text{nnz})$** (vẫn duyệt qua cả $m$ hàng kể cả hàng rỗng). **Toàn bộ hàm (kèm validate vector `x`):** **$O(m + n + \text{nnz})$**. | $O(m + n)$ |
| **`transpose()`** | `src/core/csr.py#L121-L154` | Lượt 1: đếm cột trên `col_idx` ($O(\text{nnz})$) + prefix sum trên $n$ cột ($O(n)$). Lượt 2: duyệt $m$ hàng & scatter $\text{nnz}$ phần tử ($O(m + \text{nnz})$). Khởi tạo `CSRMatrix` mới & kiểm 7 invariants ($O(n + \text{nnz})$). | **$O(m + n + \text{nnz})$** (tuyến tính, không dùng sort $O(\text{nnz}\log\text{nnz})$). | $O(n + \text{nnz})$ |

---

## 4. Chi tiết 5 Demo Cases

### Case 01 — Basic CSR Demonstration

1. **Filename:** `demo_cases/01_basic_2x3.csv`
2. **Matrix dimensions:** `2 × 3`
3. **NNZ & Density:** `NNZ = 3`, `Density = 50.000000%`
4. **Expected storage [Đã kiểm chứng]:**
   - CSR array storage (`A`): `72 B` (`row_ptr`: 24 B + `col_idx`: 24 B + `values`: 24 B)
   - Dense theoretical storage (`float64`): `48 B`
   - CSR array storage (`Aᵀ`, `3 × 2`): `80 B` (`row_ptr` dài 4 → 32 B)
5. **Suggested operations [Đề xuất trình bày]:**
   - `get(1, 2)` và `get(0, 0)`
   - `row_sum(1)`
   - `matvec` với `x = 5, 6, 7`
   - `transpose()` → sau đó bấm `Reset` (hoặc chạy tiếp `get(1, 2)`)
6. **Expected results [Đã kiểm chứng]:**
   - `A` CSR: `row_ptr = [0, 1, 3]`, `col_idx = [1, 0, 2]`, `values = [3, 2, 4]`
   - `get(1, 2) = 4`, `get(0, 0) = 0`
   - `row_sum(1) = 6`
   - `matvec([5, 6, 7]) = [18, 38]`
   - `transpose()` → `Aᵀ` (`3 × 2`, `NNZ = 3`): `row_ptr = [0, 1, 2, 3]`, `col_idx = [1, 0, 1]`, `values = [2, 3, 4]`
   - Nonzero Map (`src/gui/heatmap.py`): `Complete` (`plotted_points = 3 / 3`).
7. **Điều cần nhấn mạnh khi thuyết trình:**
   - Cách đọc hàng `1`: `[row_ptr[1], row_ptr[2]) = [1, 3)` → `col_idx[1:3] = [0, 2]`, `values[1:3] = [2, 4]`.
   - `get(0, 0)` không lưu trong CSR nhưng trả về `0.0` qua binary search trong hàng `0`.
   - `transpose()` lưu `Aᵀ` vào `operation_result`, giữ nguyên `input_matrix` (`A`).
8. **Câu hỏi giảng viên hay hỏi:** *"Tại sao `row_ptr` có độ dài `m + 1` thay vì `m`?"*
9. **Câu trả lời ngắn gọn:** Phần tử cuối `row_ptr[m] = nnz` làm mốc kết thúc cho hàng cuối, giúp mọi hàng `i` (kể cả hàng cuối hoặc hàng rỗng) dùng chung một công thức `[row_ptr[i], row_ptr[i+1])` mà không cần nhánh đặc biệt.
10. **Giới hạn hiện tại:** Vì `d_threshold(2 × 3) = 25%` mà mật độ là `50%`, CSR (`72 B`) lớn hơn Dense (`48 B`) — dùng để dẫn sang Case 02 và Case 03.

---

### Case 02 — Dense-Like Matrix (Khi Dense tối ưu lưu trữ hơn CSR)

1. **Filename:** `demo_cases/02_dense_like_50x50.csv`
2. **Matrix dimensions:** `50 × 50`
3. **NNZ & Density:** `NNZ = 2,500`, `Density = 100.000000%`
4. **Expected storage [Đã kiểm chứng]:**
   - Dense theoretical storage (`float64`): `20,000 B` (`50 × 50 × 8`)
   - CSR array storage: `40,408 B` (`row_ptr`: 408 B + `col_idx`: 20,000 B + `values`: 20,000 B)
   - Tỷ lệ: **CSR lớn hơn Dense `2.02×`**.
5. **Suggested operations [Đề xuất trình bày]:**
   - `get(0, 0)`
   - `row_sum(0)`
6. **Expected results [Đã kiểm chứng]:**
   - `get(0, 0) = 1`
   - `row_sum(0) = 197`
   - Nonzero Map (`src/gui/heatmap.py`): `Complete` (`2,500 / 2,500` điểm, nằm trong ngưỡng `<= 5,000`).
7. **Điều cần nhấn mạnh khi thuyết trình:**
   - Theo công thức mục 2, ngưỡng của `50 × 50` là `48.98%`. Ở `100%` mật độ, CSR tốn hơn gấp đôi Dense do phải lưu thêm `col_idx` (8 B/NNZ) và `row_ptr` (408 B).
8. **Câu hỏi giảng viên hay hỏi:** *"Vậy ngưỡng mật độ bao nhiêu thì Dense tiết kiệm bộ nhớ hơn CSR?"*
9. **Câu trả lời ngắn gọn:** Chính xác là $d_{\text{threshold}} = \frac{mn - m - 1}{2mn}$ (với `int64` + `float64`); trên ma trận lớn con số này tiệm cận `50%`, còn trên `50 × 50` là `48.98%`.
10. **Giới hạn hiện tại:** Case này minh họa **dung lượng mảng**; bằng chứng tốc độ Dense vs CSR trên workload mật độ cao nằm ở `reports/benchmark_report.md`.

---

### Case 03 — Large Sparse Matrix (Ưu thế vượt trội của CSR)

1. **Filename:** `demo_cases/03_large_sparse_100k_1200.csv`
2. **Matrix dimensions:** `100,000 × 100,000`
3. **NNZ & Density:** `NNZ = 1,200`, `Density = 0.000012%`
4. **Expected storage [Đã kiểm chứng]:**
   - Dense theoretical storage (`float64`): Một mảng Dense `float64` sẽ cần **80,000,000,000 bytes (80 GB hệ thập phân, xấp xỉ 74.5 GiB hệ nhị phân)** chỉ riêng cho phần tử mảng, chưa tính chi phí runtime bổ sung.
   - CSR array storage: `819,208 B` (~819.2 KB thập phân / ~800.0 KiB nhị phân).
   - Tỷ lệ: **Dense lớn hơn CSR ~97,655×**.
5. **Suggested operations [Đề xuất trình bày]:**
   - `get(0, 5)` và `get(0, 0)`
   - `row_sum(0)` và `row_sum(1)`
6. **Expected results [Đã kiểm chứng]:**
   - `get(0, 5) = 2.5`, `get(0, 0) = 0`
   - `row_sum(0) = 4` (từ `(0, 5)=2.5` và `(0, 42000)=1.5`)
   - `row_sum(1) = 10` (từ `(1, 100)=3` và `(1, 99999)=7`)
   - Nonzero Map (`src/gui/heatmap.py`): **`Complete — Enlarged Markers`** (`plotted_points = 1,200 / 1,200`; lưới ô `0` được bỏ qua vì `total_cells = 10^10 > 5,000`, toàn bộ `1,200` phần tử khác `0` được vẽ bằng điểm phóng to tối thiểu `14–18 pt²` kèm thông báo tường minh không theo tỉ lệ ô thật).
7. **Điều cần nhấn mạnh khi thuyết trình:**
   - Ma trận Dense `100k × 100k` `float64` đòi hỏi **80 GB (≈ 74.5 GiB)** chỉ riêng mảng dữ liệu — vượt xa RAM máy cá nhân, trong khi CSR chỉ tốn **819 KB** và **không bao giờ gọi `to_dense()`**.
8. **Câu hỏi giảng viên hay hỏi:** *"Tại sao `row_ptr` chiếm tới ~800 KB trong tổng 819 KB dù chỉ có 1,200 phần tử khác 0?"*
9. **Câu trả lời ngắn gọn:** Vì `row_ptr` có độ dài `m + 1 = 100,001` (`800,008 B`), phụ thuộc vào số hàng `m` ngay cả khi nhiều hàng rỗng. Đây là đánh đổi có chủ đích của CSR để truy cập ranh giới từng hàng trong $O(1)$.
10. **Lưu ý trực quan hóa [Đã kiểm chứng trong `src/gui/heatmap.py#L130-L148`, `#L342-L369`]:** Vì kích thước `100,000 × 100,000` có kích thước ô ước lượng nhỏ hơn ngưỡng đọc `3.0 pt`, `draw_heatmap()` tự động chuyển sang chế độ **`Complete — Enlarged Markers`** (`marker_area = max(14.0, 18.0) pt²`) để mọi phần tử khác `0` đều nhìn rõ, kèm banner cảnh báo rằng kích thước điểm đã được phóng to và không phản ánh tỉ lệ ô thật.

---

### Case 04 — Visualization Threshold (`NNZ = 5,001`)

1. **Filename:** `demo_cases/04_visualization_limit_5001.csv`
2. **Matrix dimensions:** `10,000 × 10,000`
3. **NNZ & Density:** `NNZ = 5,001`, `Density = 0.005001%`
4. **Expected storage [Đã kiểm chứng]:**
   - Dense theoretical storage (`float64`): `800,000,000 B` (800 MB thập phân, xấp xỉ 762.9 MiB)
   - CSR array storage: `160,024 B` (~160.0 KB)
   - Tỷ lệ: **Dense lớn hơn CSR ~4,999×**.
5. **Suggested operations [Đề xuất trình bày]:**
   - `get(0, 10)`
   - `row_sum(0)`
6. **Expected results [Đã kiểm chứng]:**
   - Nonzero Map (`src/gui/heatmap.py`): **`Disabled`** (`plotted_points = 0`, `total_nnz = 5,001`, vượt ngưỡng `DEFAULT_MAX_POINTS = 5,000` đúng 1 phần tử).
   - `get(0, 10) = 4`
   - `row_sum(0) = 10` (từ `(0, 10)=4` và `(0, 2500)=6`).
7. **Điều cần nhấn mạnh khi thuyết trình:**
   - Giới hạn `5,000 NNZ` chỉ là ngưỡng bảo vệ lớp vẽ Matplotlib/Tkinter, **không phải** giới hạn xử lý của CSR Core.
   - Cả 4 phép toán vẫn chạy chính xác và độc lập hoàn toàn với trạng thái `Disabled`.
8. **Câu hỏi giảng viên hay hỏi:** *"Nếu muốn trực quan hóa ma trận có hơn 5,000 phần tử khác 0 mà không densify thì làm sao?"*
9. **Câu trả lời ngắn gọn:** Dùng **Aggregated Density Map** — chia không gian tọa độ thành các block (ví dụ `20 × 20` hoặc `50 × 50`), duyệt trực tiếp các tọa độ `(row, col)` từ CSR để đếm số phần tử trong mỗi block theo $O(\text{nnz})$ mà không tạo ma trận Dense. *(Ghi chú rõ: đây là ý tưởng mở rộng ngoài phạm vi Tuần 2, chưa cài đặt trong Python GUI hiện tại.)*
10. **Giới hạn hiện tại:** Python GUI hiện tại chỉ hỗ trợ Exact Sparsity Pattern với ngưỡng `5,000 NNZ`.

---

### Case 05 — Invalid Input (`05_invalid_coo.csv`)

1. **Filename:** `demo_cases/05_invalid_coo.csv`
2. **Nội dung file:**
   ```csv
   2,3
   0,1,3
   1,2
   ```
3. **Lỗi thực tế [Đã kiểm chứng từ `src/io/reader.py#L72-L74`]:**
   `ValueError: Line 3: entry must be 'row,col,value' (3 fields), got 2 field(s)`
4. **Expected behavior trên GUI [Đã kiểm chứng từ `src/gui/app.py#L244-L284` & `state.py`]:**
   - Đảm bảo đang có ma trận hợp lệ (ví dụ Case 01) trước khi nạp Case 05.
   - Nạp `05_invalid_coo.csv` → `read_coo()` raise `ValueError` kèm số dòng `Line 3`.
   - `MatrixState.load_success()` không được gọi → `input_matrix`, `operation_result` và Nonzero Map của ma trận hợp lệ trước đó được **giữ nguyên 100%**.
5. **Điều cần nhấn mạnh khi thuyết trình:**
   - Phân tách trạng thái: `Current Input` (vẫn là `01_basic_2x3.csv`) vs `Last Load Attempt` (`05_invalid_coo.csv — Failed`).
   - Dữ liệu lỗi không bao giờ làm hỏng trạng thái hợp lệ đang hiển thị.
6. **Câu hỏi giảng viên hay hỏi:** *"Nếu file lỗi ở dòng giữa thì các dòng hợp lệ đọc trước đó có bị ghi đè vào ma trận hiện tại không?"*
7. **Câu trả lời ngắn gọn:** Không. `read_coo()` ném ngoại lệ ngay khi gặp dòng lỗi trước khi trả về `COOData`, nên `MatrixState` chỉ cập nhật khi toàn bộ quá trình parse và dựng `CSRMatrix` thành công.
8. **Hiển thị lỗi trên GUI hiện tại:** Khi nạp CSV/COO hoặc CSR `.npz` bị lỗi, `src/gui/app.py` hiển thị banner lỗi nội tuyến ngay đầu Controls Pane kèm dòng trạng thái ở Status Bar, đồng thời giữ nguyên ma trận hợp lệ và kết quả trước đó.

---

## 5. Tài liệu tra cứu nhanh Q&A cho nhóm

| Câu hỏi thường gặp | Trả lời ngắn gọn, bám sát mã nguồn thực tế |
|---|---|
| **Tại sao cần CSR?** | Tránh lưu trữ các phần tử `0`. CSR gom toàn bộ phần tử khác `0` liên tiếp theo hàng, giúp `row_sum(i)` chạy $O(k_i)$, `get(i, j)` chạy $O(\log k_i)$ (binary search trên `col_idx` đã sắp xếp), `matvec(x)` chạy $O(m + \text{nnz})$ ở vòng tính lõi ($O(m + n + \text{nnz})$ kèm validate vector `x`), và `transpose()` chạy $O(m + n + \text{nnz})$. |
| **Mỗi mảng CSR biểu diễn gì?** | `row_ptr` (`int64`, dài $m+1$): mốc ranh giới hàng; `col_idx` (`int64`, dài $\text{nnz}$): chỉ số cột tăng nghiêm ngặt trong mỗi hàng; `values` (`float64`, dài $\text{nnz}$): giá trị hữu hạn khác `0`. Cả 3 mảng bị khóa `read-only` (`flags.writeable == False`). |
| **Tại sao CSR đôi khi lớn hơn Dense?** | Vì mỗi phần tử CSR tốn `16 B` (`int64` + `float64`) so với `8 B` của Dense, cộng thêm `8(m+1)` bytes cho `row_ptr`. Khi mật độ vượt $d_{\text{threshold}} = \frac{mn - m - 1}{2mn}$ (như Case 02 — `100%`), CSR tốn bộ nhớ hơn Dense. |
| **Mật độ ảnh hưởng lưu trữ thế nào?** | Dung lượng mảng Dense cố định `8mn` bytes; CSR tăng tuyến tính theo `nnz` (`16·nnz + 8(m+1)`). Khi mật độ cực thấp (Case 03 — `0.000012%`), CSR nhỏ hơn Dense tới ~97,655×. |
| **Tại sao ma trận lớn vẫn chạy phép toán được khi Heatmap bị `Disabled`?** | Ngưỡng `5,000 NNZ` chỉ nằm ở lớp vẽ `src/gui/heatmap.py` để tránh đơ UI; toàn bộ phép toán nằm trong `src/core/csr.py` và chạy trực tiếp trên mảng CSR độc lập với lớp đồ họa. |
| **`transpose()` có sửa ma trận gốc không?** | Không. `CSRMatrix.transpose()` trả về một đối tượng `CSRMatrix` mới; trên GUI, `MatrixState` giữ riêng `input_matrix` và lưu `Aᵀ` vào `operation_result`. |
| **Chuyện gì xảy ra khi nạp file COO không hợp lệ?** | `src/io/reader.py` raise `ValueError` hoặc `IndexError` kèm số dòng `Line N:`; GUI bắt lỗi và bảo toàn nguyên trạng ma trận hợp lệ trước đó. |
