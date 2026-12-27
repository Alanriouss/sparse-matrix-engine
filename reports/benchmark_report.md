# Báo cáo benchmark

**Kết luận: với 1 triệu phần tử trong ma trận 100.000 × 100.000, CSR cần 16,8 MB còn Dense cần 80 GB. Đổi lại, trong mọi ca nhỏ đo được cả hai, `matvec` của Dense nhanh hơn. Lợi thế của CSR là bộ nhớ.**

Cách đo, công thức sinh ma trận và ý nghĩa từng cột nằm ở `benchmark_design.md`. RAM của phần đọc/ghi file nằm ở `baseline_ram.md`.

Số đo gốc, đủ mọi cột và chưa làm tròn: `benchmark_results.csv`.

Máy đo: macOS 26.7.3 (arm64), Python 3.13.5, NumPy 2.5.4, seed 42, đo 23/12/2026. Mỗi thời gian là trung vị của 5 lần. Ở cả 7 ca, `matvec` của CSR đều khớp đáp án tính thẳng từ COO; 3 ca nhỏ còn khớp cả Dense.

## 1. Ma trận càng rỗng, CSR càng tiết kiệm

![Dung lượng CSR và Dense](figures/memory.png)

| Kích thước | Phần tử khác 0 | Mật độ | CSR (byte) | Dense lý thuyết (byte) | Dense / CSR |
|---|---|---|---|---|---|
| 1.000 × 1.000 | 600.000 | 60% | 9.608.008 | 8.000.000 | **0,83 (Dense gọn hơn)** |
| 1.000 × 1.000 | 10.000 | 1% | 168.008 | 8.000.000 | 48 |
| 10.000 × 10.000 | 100.000 | 0,1% | 1.680.008 | 800.000.000 | 476 |
| 100.000 × 100.000 | 1.000.000 | 0,01% | 16.800.008 | 80.000.000.000 | 4.762 |

Hai công thức giải thích cả bảng, với `n` là số hàng và cũng là số cột:

- CSR = `16 × nnz + 8 × (n + 1)`. Mỗi phần tử tốn 8 byte giá trị và 8 byte số cột; `row_ptr` có `n + 1` số, mỗi số 8 byte.
- Dense = `8 × n × n`. Ô nào cũng tốn 8 byte, kể cả ô bằng 0.

**Khi nào hai bên bằng nhau?** Cho hai công thức bằng nhau thì ra mật độ khoảng 50%. Lý do: mỗi phần tử của CSR tốn gấp đôi một ô của Dense, nên CSR chỉ gọn hơn khi có chưa tới một nửa số ô khác 0.

## 2. Phần tử tăng 10 lần thì thời gian tăng khoảng 10 lần

![Thời gian theo số phần tử](figures/time.png)

| Ca | COO → CSR (ms) | `matvec` (ms) |
|---|---|---|
| `uniform_10k` | 2,93 | 1,96 |
| `powerlaw_10k` | 2,82 | 1,95 |
| `uniform_100k` | 32,00 | 19,45 |
| `powerlaw_100k` | 30,73 | 19,40 |
| `uniform_1M` | 361,21 | 194,01 |
| `powerlaw_1M` | 357,74 | 193,58 |

- **`matvec` tăng đúng 9,9 rồi 10,0 lần**, khớp với độ phức tạp `O(n + nnz)`, vì trong các ca này `n` cũng tăng 10 lần.
- **Chuyển đổi tăng 10,9 rồi 11,3 lần**, hơn 10 một chút. Điều này hợp với việc có bước sắp xếp `O(k log k)`, với `k` là số phần tử đầu vào.
- **Phân bố hầu như không ảnh hưởng.** Uniform và power-law lệch nhau dưới 1% ở `matvec` và dưới 5% ở chuyển đổi, vì chi phí phụ thuộc tổng số phần tử, không phụ thuộc chúng nằm ở hàng nào.

## 3. Ca Dense thắng: ma trận 1.000 × 1.000, mật độ 60%

![Dense thắng ở mật độ 60%](figures/dense_wins.png)

| Chỉ số | CSR | Dense |
|---|---|---|
| Dung lượng ma trận | 9,61 MB | 8,00 MB |
| Đỉnh RSS của tiến trình | 184,6 MiB | 72,0 MiB |
| Dựng từ COO | 209,93 ms | 7,94 ms |
| `matvec` | 103,55 ms | 0,036 ms |

Dense thắng cả bốn chỉ số. Ma trận đầy hơn một nửa thì nên dùng Dense.

**Dense còn nhanh hơn ở mật độ 1%.** Với `uniform_10k`, `matvec` của Dense mất 0,052 ms, của CSR mất 1,96 ms, dù CSR chỉ nhân 10.000 lần còn Dense nhân 1.000.000 lần. Lý do nằm ở cách cài đặt: `matvec` của nhóm là vòng lặp Python, mỗi phần tử mất khoảng 0,2 micro giây; Dense gọi phép nhân đã biên dịch sẵn của NumPy.

**Ở 100k và 1M phần tử không có số Dense để so**, vì bảng đủ cần 0,8 GB và 80 GB. Báo cáo ghi `N/A`, không lấy số lý thuyết thay cho số đo.

## 4. RAM thật của tiến trình lớn hơn ma trận nhiều

| Ca | Ba mảng CSR (MiB) | Đỉnh RSS của CSR (MiB) | Đỉnh RSS của Dense (MiB) | Byte mỗi phần tử, riêng ba mảng | Byte mỗi phần tử, phần RSS tăng thêm |
|---|---|---|---|---|---|
| `uniform_10k` | 0,16 | 36,3 | 49,2 | 16,8 | 779,9 |
| `powerlaw_10k` | 0,16 | 36,0 | 49,2 | 16,8 | 761,9 |
| `dense_preferred` | 9,16 | 184,6 | 72,0 | 16,0 | 272,2 |
| `uniform_100k` | 1,60 | 61,0 | N/A | 16,8 | 337,2 |
| `powerlaw_100k` | 1,60 | 59,3 | N/A | 16,8 | 318,8 |
| `uniform_1M` | 16,02 | 296,6 | N/A | 16,8 | 280,8 |
| `powerlaw_1M` | 16,02 | 282,7 | N/A | 16,8 | 266,4 |

- **Riêng Python và NumPy đã chiếm khoảng 29 MiB** trước khi nạp dữ liệu. Ở ca 10k, phần lớn RSS là phần nền này.
- **Phần RAM tăng thêm là của lúc dựng**: mảng COO đầu vào, các mảng tạm để sắp xếp và danh sách Python để gộp ô trùng. Dựng xong, ba mảng CSR chỉ còn 16,8 byte mỗi phần tử.

## 5. Giới hạn của số liệu

- Thời gian chỉ tính `from_coo` và `matvec` khi dữ liệu đã nằm trong RAM, không gồm đọc file.
- Số tuyệt đối khác nhau giữa các máy. Chỉ nên so các dòng trong cùng báo cáo này.
- `matvec` của Dense chỉ mất vài chục micro giây nên dễ nhiễu: ở `uniform_10k`, 5 lần đo nằm trong khoảng 0,033 đến 2,166 ms. Kết luận Dense nhanh hơn dựa trên trung vị.
- Chưa đo được mật độ và kích thước nào để CSR bắt đầu nhanh hơn Dense.

## 6. Chạy lại

```bash
python3 benchmarks/run_benchmarks.py   # đo, ghi vào benchmarks/results/
python3 benchmarks/plot_results.py     # vẽ lại ba hình từ số vừa đo
```

Nếu muốn thay số trong báo cáo, chép `benchmarks/results/results.csv` đè lên `reports/benchmark_results.csv` rồi sửa các bảng theo.
