# RAM của phần đọc/ghi file quy mô lớn

**Kết luận: cả quy trình cần tối đa 381 MiB, bằng 37% ngân sách 1 GiB. Khi đã cất sẵn `.npz`, mở lại chỉ cần 66 MiB.**

## Đo cái gì

Ma trận 100.000 × 100.000, 1.000.000 phần tử khác 0, phân bố đều, seed 42, không trùng tọa độ.

| Công đoạn | Làm gì | Trả lời câu hỏi |
|---|---|---|
| `csv_to_coo` | Chỉ đọc CSV bằng `read_coo` | Riêng việc đọc chữ tốn bao nhiêu? |
| `csv_to_npz` | Đọc CSV, dựng bằng `from_coo`, cất bằng `save_csr` | Cả quy trình cần bao nhiêu? |
| `npz_to_csr` | Mở lại bằng `load_csr` | Đã cất sẵn thì lần sau cần bao nhiêu? |

Mỗi lần đo là một tiến trình Python mới, mỗi công đoạn đo 5 lần. Đỉnh RSS là RAM cao nhất cả tiến trình từng dùng, gồm cả Python, NumPy và đồ tạm.

## Kết quả

Linux x86_64, Python 3.13.18, NumPy 2.5.4 (cài bằng pip), đo 22/12/2026.

| Công đoạn | Đỉnh RSS cao nhất trong 5 lần (MiB) | Thấp nhất (MiB) | Thời gian trung vị (s) |
|---|---|---|---|
| `csv_to_coo` | 191,3 | 191,0 | 1,300 |
| `csv_to_npz` | 381,3 | 381,0 | 3,095 |
| `npz_to_csr` | 66,3 | 66,2 | 0,034 |

Ma trận mở lại từ `.npz` giống hệt ma trận dựng từ CSV, từng phần tử một.

## Bốn con số không được lẫn với nhau

| Chỉ số | Giá trị | Nghĩa là |
|---|---|---|
| `nnz` | 1.000.000 | Số phần tử khác 0 |
| Phần chỉ mục | 8.800.008 byte (8,39 MiB) | `row_ptr` và `col_idx`: cái giá để nhớ vị trí |
| Cả ba mảng CSR | 16.800.008 byte (16,02 MiB) | Riêng ma trận nặng bao nhiêu, ≈ 16,8 byte mỗi phần tử |
| Đỉnh RSS | 381,3 MiB | Máy cần bao nhiêu RAM để dựng nó từ CSV |

Để so sánh: file `.npz` 16.801.812 byte, file CSV 31.168.396 byte, Dense lý thuyết 80.000.000.000 byte (74,51 GiB).

## Đo độc lập trên Windows (Trần Như Phú)

Đo bằng Peak Working Set, script cũ ở commit `4c8eb79`. Windows 11, RAM 3,7 GiB, Python 3.15.1, NumPy 2.5.4. Lúc đó chưa có `save_csr` và `load_csr`.

| Công đoạn | Đỉnh cao nhất trong 5 lần (MiB) | Từng lần đo (MiB) |
|---|---|---|
| CSV → COO | 192,1 | 128,0 / 192,0 / 192,1 / 192,0 / 185,0 |
| CSV → COO → CSR | 380,5 | 369,0 / 380,5 / 378,2 / 315,0 / 379,9 |

Hai máy, hai hệ điều hành, hai cách đo mà đỉnh chỉ lệch nhau khoảng 1 MiB. Vài lần đo trên Windows thấp hẳn, khả năng do máy còn ít RAM trống nên Windows cắt bớt Working Set; chưa kiểm chứng.

## Nhận xét

- **RAM tốn ở lúc dựng, không ở kết quả.** Đỉnh gấp khoảng 24 lần dung lượng ba mảng CSR.
- **Phần nặng nhất của bước đọc là list bộ ba của Python.** `read_coo` đọc từng dòng nhưng giữ lại mọi bộ ba, nên RAM vẫn tăng theo số dòng.
- **Chưa cần viết lại `read_coo`.** Đang dùng 37% ngân sách. Nếu sau này cần lớn hơn, hướng đi là đọc file hai lượt: lượt đầu chỉ đếm số phần tử mỗi hàng, lượt sau đặt thẳng vào mảng.

## Chạy lại

```bash
python3 benchmarks/measure_io.py
```

Chạy từ thư mục gốc repo, trên macOS hoặc Linux. File CSV và `.npz` nằm trong `data/generated/`, kết quả nằm trong `benchmarks/results/io_memory.json`; không commit các file này.
