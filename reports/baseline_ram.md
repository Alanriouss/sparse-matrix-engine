# Báo cáo baseline RAM (TV3)

## Workload
- Ma trận 100.000 × 100.000, seed 42, không trùng tọa độ. NNZ yêu cầu 1.000.000; Actual NNZ đọc từ output của script: W1 `nnz=1000000`, W2 `entries=1000000`.
- File: `data/generated/large_100k_1M.csv` (không commit)

## Lệnh tái lập (chạy từ thư mục gốc repo)
    python benchmarks/gen_large.py
    python -m benchmarks.measure_win w1
    python -m benchmarks.measure_win w2

## Môi trường
- OS: Microsoft Windows 11 Home Single Language (10.0.26300)
- RAM máy: 3,7 GiB; RAM trống trước khi đo: 0,44 GiB
- Python: 3.15.1
- NumPy: 2.5.4
- Chạy trong terminal của VS Code (VS Code đang mở)

## Kết quả
Peak RSS đo bằng Peak Working Set (Windows), mỗi lần chạy là một process mới. Đo ngày 22/12/2026. Bảng lấy giá trị lớn nhất trong 5 lần; Peak Commit (PeakPagefileUsage) là chỉ số bổ sung.

| Stage | Actual NNZ | Peak RSS (MiB) | Peak Commit (MiB) | CSR Array Storage | Peak RSS / NNZ (bytes) |
|---|---|---|---|---|---|
| W1: CSV → COO → CSR | 1.000.000 | 380,5 | 598,2 | 16.800.008 bytes (≈ 16,02 MiB) | ≈ 399,0 |
| W2: CSV → COO | 1.000.000 | 192,1 | 187,0 | N/A | ≈ 201,4 |
| W3: CSR Load | Chưa đo (chờ save/load) | | | | |

| Từng lần chạy (MiB) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| W1 Peak RSS | 369,0 | 380,5 | 378,2 | 315,0 | 379,9 |
| W1 Peak Commit | 597,4 | 598,2 | 597,3 | 597,5 | 597,7 |
| W2 Peak RSS | 128,0 | 192,0 | 192,1 | 192,0 | 185,0 |
| W2 Peak Commit | 186,8 | 187,0 | 186,7 | 186,4 | 186,6 |

## Số đối chiếu
- Dense lý thuyết float64: 80.000.000.000 bytes (≈ 74,51 GiB)
- Index overhead: 8.800.008 bytes (≈ 8,39 MiB)
- CSR Storage / NNZ ≈ 16,80 bytes

## Kết luận
- W1 đạt ngân sách 1 GiB: Peak RSS cao nhất 380,5 MiB (37,2% của 1024 MiB); Peak Commit cao nhất 598,2 MiB (58,4%).
- Đỉnh RSS của W1 gấp khoảng 23,7 lần dung lượng CSR cuối cùng.

- Bottleneck nằm ở pipeline đọc và chuyển đổi, không phải ở ba mảng CSR cuối: Peak RSS của W1 gấp khoảng 23,7 lần CSR Array Storage, và W1 cao hơn W2 khoảng 188 MiB (380,5 − 192,1), phần chênh này phát sinh ở bước `from_coo`.
- Nguyên nhân cụ thể trong `conversion.py` chưa được đo riêng. Theo đọc code, nghi ngờ do các list Python trung gian (`.tolist()` trong `_sort_coo_entries`, các list `out_*` trong `_aggregate_duplicates`); đây là giả thuyết, chưa có số đo xác nhận.

- Chưa cần tối ưu CSV reader vì chưa vượt ngân sách.
- Hạn chế: máy còn ít RAM trống khi đo. Peak RSS có lần thấp hẳn (W1: 315,0; W2: 128,0 MiB) trong khi Peak Commit gần như không đổi; khả năng do Windows cắt bớt Working Set, chưa được kiểm chứng.
