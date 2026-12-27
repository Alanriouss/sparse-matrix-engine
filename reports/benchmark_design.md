# Thiết kế benchmark (TV4 - anhdaden)

## 1. Mục tiêu

Benchmark này trả lời ba câu hỏi:

- CSR tiết kiệm bộ nhớ so với Dense bao nhiêu lần khi ma trận thưa?
- Khi số phần tử khác 0 (nnz) tăng từ 10k lên 100k rồi 1M, thời gian `from_coo` và `matvec` tăng thế nào?
- Khi ma trận đặc (dense-preferred), Dense có gọn hơn CSR không?

## 2. Workload

Hai phân bố độ chiếm hàng: **uniform** (mọi hàng gần bằng nhau) và **power-law**
(vài hàng rất đông, nhiều hàng rỗng, gần với dữ liệu thật). Ma trận vuông n x n.

| Ca | Phân bố | n | nnz | Mật độ | Vì sao chọn |
|---|---|---|---|---|---|
| uniform_10k | uniform | 1.000 | 10.000 | 1% | ca nhỏ, chạy nhanh, làm khung demo |
| powerlaw_10k | power-law | 1.000 | 10.000 | 1% | so với uniform cùng kích thước |
| dense_preferred | uniform | 1.000 | 600.000 | 60% | CSR (~9,6 MB) lớn hơn Dense (8 MB): bằng chứng Dense thắng khi ma trận đặc |
| uniform_100k | uniform | 10.000 | 100.000 | 0,1% | mốc giữa |
| powerlaw_100k | power-law | 10.000 | 100.000 | 0,1% | mốc giữa |
| uniform_1M | uniform | 100.000 | 1.000.000 | 0,01% | đúng mốc 100k hàng x 1M nnz mà đề yêu cầu |
| powerlaw_1M | power-law | 100.000 | 1.000.000 | 0,01% | đúng mốc 100k hàng x 1M nnz mà đề yêu cầu |

### Cách sinh phân bố power-law
Chỉ **hàng** bị lệch; **cột** luôn được chọn đều trong mọi ca.

- **Công thức:** hàng thứ k (đếm từ 1) được chọn với xác suất `p_k = (1/k) / H`, trong đó `H = 1 + 1/2 + ... + 1/n_rows`
  để các xác suất cộng lại bằng 1 (dạng Zipf, số mũ 1). Ví dụ 4 hàng: p = 0,48; 0,24; 0,16; 0,12.
- **Vì sao chọn `1/k`:** dữ liệu thật (khách dồn vào vài quầy, tần suất từ vựng, trang web nổi tiếng) thường lệch kiểu
  "vài đối tượng rất đông, đa số rất thưa". Dạng `1/k` là mô hình đơn giản, không có tham số tự đặt, nên dễ tái lập.
- **Xác suất bốc khác tỉ lệ thực tế:** mỗi ô chỉ được xuất hiện một lần, nên hàng đông bị loại bớt ô trùng.
  Với n = 1.000, xác suất bốc hàng 1 là 13,4% nhưng trong ma trận thực chỉ còn 6,7%.
- **Số đo thực tế (seed 42):**

| Ca | Hàng 1 chiếm | 10 hàng đầu chiếm | Hàng rỗng |
|---|---|---|---|
| powerlaw_10k (n = 1.000) | 6,7% | 29,9% | 8,0% |
| powerlaw_100k (n = 10.000) | 5,7% | 23,6% | 12,2% |
| powerlaw_1M (n = 100.000) | 5,1% | 19,5% | 17,7% |

Ca uniform_10k làm đối chứng: hàng đông nhất có 23 phần tử, không có hàng rỗng.

## 3. Sáu chỉ số

Thời gian tính bằng giây, RAM tính bằng **byte** (chỉ đổi sang MiB khi hiển thị).

| # | Chỉ số | Cột trong CSV | Cách đo |
|---|---|---|---|
| 1 | Conversion time | `t_conv_median_s`, `_min_s`, `_max_s` | 5 lần `CSRMatrix.from_coo`: median, min, max |
| 2 | Matvec time (CSR) | `t_matvec_median_s`, `_min_s`, `_max_s` | 5 lần `A.matvec(x)` sau khi đã chuyển đổi |
| 3 | Actual peak process RSS (chỉ số bộ nhớ chính) | `csr_rss_peak_bytes`, `dense_rss_peak_bytes` | `ru_maxrss` của tiến trình, CSR và Dense đo ở **hai tiến trình riêng**. Ca lớn không đo Dense: ghi `N/A` |
| 4 | CSR array storage | `csr_bytes` | tổng `nbytes` của `row_ptr`, `col_idx`, `values` |
| 5 | Memory per NNZ (ba cột, xem dưới) | `csr_array_bytes_per_nnz`, `csr_rss_peak_bytes_per_nnz`, `csr_rss_delta_bytes_per_nnz` | chia cho `actual_nnz`; `actual_nnz` = 0 thì ghi `N/A` |
| 6 | Dense theoretical storage | `dense_theoretical_bytes` | 8 x n_rows x n_cols, chỉ là phép tính để tham khảo, **không** thay cho peak RSS của Dense |

Ba cột Memory per NNZ đo ba thứ khác nhau, không so lẫn với nhau:

- `csr_array_bytes_per_nnz` = `csr_bytes` / nnz: chi phí của riêng cấu trúc CSR (khoảng 16,8 byte).
- `csr_rss_peak_bytes_per_nnz` = peak RSS cả tiến trình / nnz: bị RAM nền của Python và NumPy chi phối, chỉ có ý nghĩa ở ca lớn.
- `csr_rss_delta_bytes_per_nnz` = (peak RSS - RAM nền) / nnz: chi phí của cả quá trình chuyển đổi, gồm mảng COO đầu vào và danh sách tạm của `from_coo`.

Chỉ số bổ sung: `t_dense_matvec_*` và `t_dense_build_*` (Dense thật, chỉ ca nhỏ), `dense_nbytes` (byte thật của mảng Dense),
`target_nnz` (số đặt hàng), `actual_nnz` (số thực tế sau khi chuyển đổi), `nnz_match`, `csr_correct`, `csr_dense_match`, `max_abs_diff`.

## 4. Phương pháp đo

- **Phạm vi đo thời gian:** dữ liệu COO đã nằm sẵn trong RAM (mảng NumPy). Đo `from_coo` và `matvec` **riêng**, không cộng lại;
  không tính thời gian sinh dữ liệu và đọc file. Pipeline thật (CSV, `read_coo()`, danh sách tuple, `from_coo`) được đo riêng ở `baseline_ram.md`.
- Seed cố định 42: cùng seed cho ra cùng ma trận, nên chạy lại tái lập được dữ liệu.
- Mỗi số đo chạy 5 lần, báo median, min và max; chạy khởi động một ca nhỏ trước khi đo.
- CSR và Dense mỗi phương pháp chạy trong **một tiến trình Python riêng** (`measure_case.py`), vì peak RSS là đỉnh của cả tiến trình
  và không bao giờ giảm; chạy chung thì phương pháp trước làm bẩn phương pháp sau. Dense dựng thẳng từ COO bằng NumPy, không qua CSR.
- RAM nền (`*_rss_base_bytes`) đo ngay sau khi import, trước khi nạp dữ liệu, để trừ ra phần RAM tăng thêm.
- **Kiểm tra đúng sai trước khi so thời gian:** CSR và Dense cùng nhân với một vector x (`make_x`, seed 42, giá trị 0,5 đến 1,5).
  Kết quả CSR phải khớp đáp án chuẩn tính thẳng từ COO (mọi ca) và khớp Dense (ca nhỏ), sai thì chương trình dừng.
- `target_nnz` và `actual_nnz` được lưu riêng để khi lệch nhau dễ tìm nguyên nhân.
- Ma trận thử không có tọa độ trùng, thứ tự dòng bị xáo trộn (COO thật chưa sắp xếp).
- Dense thật chỉ tạo cho ca nhỏ để không tràn RAM; ca lớn ghi `N/A`.
- Cách chạy: `python3 benchmarks/run_benchmarks.py` (thêm `--quick` để chỉ chạy ca nhỏ).
  Kết quả ghi vào `benchmarks/results/results.csv` và `results.json` (kèm phiên bản Python, NumPy, hệ điều hành).

## 5. Rủi ro và hạn chế

- Đo peak RSS dùng module `resource` nên chỉ chạy trên macOS/Linux. Số liệu chính thức lấy từ
  một máy (máy của TV4); báo cáo ghi rõ hệ điều hành, Python, NumPy.
- Thời gian và RAM tuyệt đối khác nhau giữa các máy; chỉ so sánh trong cùng một máy.
- Peak RSS của tiến trình lớn hơn nhiều `csr_bytes` (gồm mảng COO đầu vào, danh sách tạm
  của `from_coo` và RAM nền), nên hai chỉ số này được báo cáo tách biệt.
- Vòng lặp 5 lần giữ kết quả lần trước trong khi tạo kết quả lần sau, nên peak RSS của cả CSR lẫn Dense
  có lúc chứa hai bản; hai phương pháp chịu cùng hiệu ứng này nên vẫn so sánh được.
- Ở ca nhỏ, `csr_rss_peak_bytes_per_nnz` bị RAM nền chi phối, và `csr_rss_delta_bytes_per_nnz` có thể gần 0
  hoặc nhiễu (đặc biệt trên Linux) vì đỉnh RAM đã được đặt từ lúc khởi động.
- `matvec` của Core là vòng lặp Python, còn Dense dùng NumPy tối ưu, nên ở ca nhỏ Dense nhanh hơn.
  Lợi thế chính của CSR là bộ nhớ, không phải tốc độ ở quy mô nhỏ.
- Không dùng `tracemalloc`: nó chỉ đếm bộ nhớ cấp phát qua Python, bỏ qua phần của trình thông dịch và thư viện, nên peak RSS đủ và sát thực tế hơn. RAM của phần đọc/ghi file 100k x 1M nằm ở `baseline_ram.md`.