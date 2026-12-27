# RAM của phần đọc/ghi file quy mô lớn

**Kết luận: cả quy trình cần tối đa 431,3 MiB, bằng ~42,1% ngân sách 1 GiB (1.024 MiB). Khi đã cất sẵn `.npz`, mở lại chỉ cần 81,5 MiB và 0,013 giây.**

> **Lưu ý về ý nghĩa ngân sách RAM (`RAM_BUDGET_MIB = 1024` trong `benchmarks/measure_io.py`):**
> - Ngân sách `1 GiB` (`1.024 MiB`) là **ngưỡng chấp nhận kiểm thử (benchmark acceptance threshold)** dùng để đánh giá `worst_peak_rss <= 1024 MiB`.
> - Đây **không phải** bộ nhớ cấp phát trước/đặt trước (preallocated/reserved memory), **không phải** giới hạn cưỡng chế cấp hệ điều hành (không dùng `setrlimit` hay cgroups), và **không phải** dung lượng của riêng 3 mảng CSR.
> - Đỉnh RSS được thu thập bằng `resource.getrusage(RUSAGE_SELF).ru_maxrss` (`benchmarks/measure_case.py::peak_rss_bytes`) trên tiến trình con độc lập cho mỗi lần chạy (5 lần/công đoạn), lấy giá trị lớn nhất (`max`) để đánh giá trường hợp xấu nhất.

## Đo cái gì

Ma trận 100.000 × 100.000, 1.000.000 phần tử khác 0, phân bố đều, seed 42, không trùng tọa độ.

| Công đoạn | Làm gì | Trả lời câu hỏi |
|---|---|---|
| `csv_to_coo` | Chỉ đọc CSV bằng `read_coo` | Riêng việc đọc chữ tốn bao nhiêu? |
| `csv_to_npz` | Đọc CSV, dựng bằng `from_coo`, cất bằng `save_csr` | Cả quy trình cần bao nhiêu? |
| `npz_to_csr` | Mở lại bằng `load_csr` | Đã cất sẵn thì lần sau cần bao nhiêu? |

Mỗi lần đo là một tiến trình Python mới, mỗi công đoạn đo 5 lần. Đỉnh RSS là RAM cao nhất cả tiến trình từng dùng, gồm cả Python, NumPy và đồ tạm.

## Kết quả

Máy đo: macOS 26.7.3 (arm64), Python 3.13.5, NumPy 2.5.4, đo 23/12/2026.

| Công đoạn | Đỉnh RSS cao nhất trong 5 lần (MiB) | Thấp nhất (MiB) | Thời gian trung vị (s) |
|---|---|---|---|
| `csv_to_coo` | 192,8 | 192,8 | 0,745 |
| `csv_to_npz` | 431,3 | 358,2 | 1,720 |
| `npz_to_csr` | 81,5 | 81,3 | 0,013 |

`csv_to_npz` dao động nhiều: 358,2 / 431,2 / 431,3 / 382,3 / 422,5 MiB. Báo cáo dùng số cao nhất, vì ngân sách phải đủ cho lần tệ nhất. Chưa kiểm chứng vì sao macOS dao động như vậy.

Ma trận mở lại từ `.npz` giống hệt ma trận dựng từ CSV, từng phần tử một.

## Phân biệt rõ các đại lượng bộ nhớ (không được lẫn với nhau)

| Chỉ số | Giá trị | Nghĩa là |
|---|---|---|
| Ngân sách RAM khai báo (`RAM_BUDGET_MIB`) | 1.024 MiB (1 GiB) | Ngưỡng chấp nhận benchmark (không phải giới hạn cưỡng chế OS hay RAM cấp phát trước) |
| `nnz` | 1.000.000 | Số phần tử khác 0 |
| Phần chỉ mục (`row_ptr` + `col_idx`) | 8.800.008 byte (8,39 MiB) | Chi phí lưu chỉ mục vị trí |
| Dung lượng 3 mảng CSR (`CSR array storage`) | 16.800.008 byte (16,02 MiB) | Riêng payload 3 mảng CSR, ≈ 16,8 byte mỗi phần tử |
| Chi phí trung gian lúc dựng (`intermediate overhead`) | ~415 MiB (đỉnh RSS trừ CSR array) | Nền Python/NumPy (~29 MiB) + danh sách tuple `COOData.entries` + mảng tạm lúc sort/gộp |
| Đỉnh RSS thực tế (`Actual Peak RSS`) | 431,3 MiB (`csv_to_npz`) / 192,8 MiB (`csv_to_coo`) / 81,5 MiB (`npz_to_csr`) | Bộ nhớ thường trú cao nhất của tiến trình trong từng công đoạn (~42,1% ngưỡng 1 GiB ở công đoạn nặng nhất) |

Để so sánh: file `.npz` 16.801.812 byte, file CSV 31.168.396 byte, Dense lý thuyết 80.000.000.000 byte (74,51 GiB).

## Nhận xét

- **RAM tốn ở lúc dựng, không ở kết quả.** Đỉnh gấp khoảng 27 lần dung lượng ba mảng CSR.
- **Phần nặng nhất của bước đọc là list bộ ba của Python.** `read_coo` đọc từng dòng nhưng giữ lại mọi bộ ba, nên RAM vẫn tăng theo số dòng.
- **Chưa cần viết lại `read_coo`.** Đang dùng 42% ngân sách. Nếu sau này cần lớn hơn, hướng đi là đọc file hai lượt: lượt đầu chỉ đếm số phần tử mỗi hàng, lượt sau đặt thẳng vào mảng.

## Chạy lại

```bash
python3 benchmarks/measure_io.py
```

Chạy từ thư mục gốc repo, trên macOS hoặc Linux. File CSV và `.npz` nằm trong `data/generated/`, kết quả nằm trong `benchmarks/results/io_memory.json`; không commit các file này.
