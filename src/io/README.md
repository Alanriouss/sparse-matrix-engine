# Đọc và cất ma trận (`src/io`)

Hai file, hai việc:

```text
file CSV ──read_coo──> COOData ──CSRMatrix.from_coo──> CSRMatrix ──save_csr──> file .npz
         (reader.py)              (src/core)                      (csr_store.py)    │
                                                       CSRMatrix <──load_csr────────┘
```

Lần đầu đi hết đường trên. Lần sau chỉ cần `load_csr`, bỏ qua bước đọc chữ và sắp xếp.

## Dùng thế nào

```python
from src.core import CSRMatrix
from src.io.csr_store import load_csr, save_csr
from src.io.reader import read_coo

coo = read_coo("data/sample/demo_2x3.csv")
A = CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)
print(A.matvec([5, 6, 7]))        # [18. 38.]

save_csr("data/generated/demo.npz", A)
print(load_csr("data/generated/demo.npz") == A)   # True
```

## Lỗi nào báo gì

| Tình huống | `read_coo` | `load_csr` |
|---|---|---|
| Không có file, không có quyền, là thư mục | `OSError` | `OSError` |
| Nội dung sai định dạng hoặc hỏng | `ValueError`, kèm số dòng | `ValueError` |
| Hàng hoặc cột nằm ngoài ma trận | `IndexError`, kèm số dòng | `ValueError` |

`save_csr` nhận thứ không phải `CSRMatrix` thì báo `TypeError`; không ghi được thì báo `OSError`, file cũ còn nguyên.

## Vì sao làm như vậy

**Vì sao `read_coo` không gộp thẻ trùng, không bỏ số 0?** Quy tắc đó nằm ở `from_coo`. Để ở hai nơi thì sớm muộn hai nơi cũng lệch nhau.

**Vì sao cất `.npz` mà không cất lại CSV?** CSV lưu số thành chữ, mở lại phải đổi chữ ra số, sắp và gộp lại từ đầu. `.npz` lưu thẳng các byte của mảng. Với 1 triệu phần tử: mở `.npz` mất 0,013 giây, còn đi từ CSV mất 1,7 giây (macOS, xem `reports/baseline_ram.md`).

**Vì sao ghi file tạm rồi mới đổi tên?** Ghi đè trực tiếp mà bị ngắt giữa chừng thì mất cả bản cũ lẫn bản mới. Đổi tên là một thao tác duy nhất, nên lúc nào ở `path` cũng là một file trọn vẹn.

**Vì sao `load_csr` đọc hết byte trước rồi mới gỡ gói?** Để tách hai loại lỗi. Đọc byte hỏng là lỗi đĩa (`OSError`). Đã có byte trong tay mà gỡ không ra thì chắc chắn do nội dung (`ValueError`). Nếu để NumPy đọc thẳng từ đĩa, một file hỏng có thể ném `OSError`, `NotImplementedError` hay `RuntimeError`, và nơi gọi không biết đường xử lý.

**Vì sao không kiểm 7 điều kiện CSR trong `load_csr`?** Constructor của `CSRMatrix` đã kiểm đủ. Viết lại lần nữa là thừa.

## Kiểm tra

```bash
python3 -m pytest tests/test_reader.py tests/test_csr_store.py -v
python3 benchmarks/measure_io.py      # đo RAM ở quy mô 100.000 hàng, 1.000.000 phần tử
```

Thiết kế định dạng: `reports/io_design.md`. Số đo RAM: `reports/baseline_ram.md`.
