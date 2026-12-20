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
| uniform_1M | uniform | 100.000 | 1.000.000 | 0,01% | khớp mốc 100k hàng x 1M nnz của TV3 |
| powerlaw_1M | power-law | 100.000 | 1.000.000 | 0,01% | khớp mốc 100k hàng x 1M nnz của TV3 |

## 3. Sáu chỉ số

| # | Chỉ số | Cột trong CSV | Cách đo |
|---|---|---|---|
| 1 | Conversion time | `t_conv_s` | median 5 lần `CSRMatrix.from_coo` |
| 2 | Matvec time | `t_matvec_s` | median 5 lần `A.matvec(x)`, x là vector toàn số 1 |
| 3 | Actual peak process RSS (chỉ số bộ nhớ chính) | `rss_peak_mb` | `ru_maxrss` của tiến trình, đọc sau khi đo xong CSR, trước khi tạo Dense |
| 4 | CSR array storage | `csr_bytes` | tổng `nbytes` của `row_ptr`, `col_idx`, `values` |
| 5 | Memory per NNZ | `bytes_per_nnz` | (`rss_peak_mb` - `rss_base_mb`) x 1 MiB / nnz |
| 6 | Dense theoretical storage | `dense_theoretical_bytes` | 8 x n_rows x n_cols, chỉ là phép tính, không cấp phát Dense |

Chỉ số bổ sung: `t_dense_matvec_s` (matvec Dense thật bằng NumPy), chỉ đo ở ca nhỏ.

## 4. Phương pháp đo

- Seed cố định 42: cùng seed cho ra cùng ma trận, nên chạy lại tái lập được dữ liệu.
- Mỗi số đo lấy median của 5 lần chạy; chạy khởi động một ca nhỏ trước khi đo.
- Mỗi ca chạy trong một tiến trình Python riêng (`measure_case.py`), vì peak RSS là
  đỉnh của cả tiến trình và không bao giờ giảm; chạy chung thì ca trước làm bẩn ca sau.
- RAM nền (`rss_base_mb`) đo ngay sau khi import, trước khi nạp dữ liệu, để trừ ra memory per NNZ.
- Ma trận thử không có tọa độ trùng, thứ tự dòng bị xáo trộn (COO thật chưa sắp xếp).
- Dense thật chỉ tạo cho ca nhỏ để không tràn RAM.
- Cách chạy: `python3 benchmarks/run_benchmarks.py` (thêm `--quick` để chỉ chạy ca nhỏ).
  Kết quả ghi vào `benchmarks/results/results.csv` và `results.json` (kèm phiên bản Python, NumPy, hệ điều hành).

## 5. Rủi ro và hạn chế

- Đo peak RSS dùng module `resource` nên chỉ chạy trên macOS/Linux. Số liệu chính thức lấy từ
  một máy (máy của TV4); báo cáo ghi rõ hệ điều hành, Python, NumPy.
- Thời gian và RAM tuyệt đối khác nhau giữa các máy; chỉ so sánh trong cùng một máy.
  Chạy lặp 3 lần: thời gian lệch khoảng 2-4%, peak RSS ca 1M dao động khoảng 280-300 MB.
- Peak RSS của tiến trình lớn hơn nhiều `csr_bytes` (gồm cả mảng COO đầu vào, danh sách tạm
  của `from_coo` và RAM nền), nên hai chỉ số này được báo cáo tách biệt.
- `matvec` của Core là vòng lặp Python, còn Dense dùng NumPy tối ưu, nên ở ca nhỏ Dense nhanh hơn.
  Lợi thế chính của CSR là bộ nhớ, không phải tốc độ ở quy mô nhỏ.
- Chưa làm: chỉ số phụ `tracemalloc`; đo I/O ma trận 100k x 1M (phần của TV3, TV4 chỉ hỗ trợ đo peak RSS).