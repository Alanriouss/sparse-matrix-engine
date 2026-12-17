# Sparse Matrix Computation Engine — Matrix Conventions

Tài liệu này quy định cách biểu diễn, kiểm tra, chuẩn hóa và thao tác với ma trận trong toàn bộ project. TV1–TV5 cần sử dụng cùng một quy ước khi phát triển, kiểm thử và tích hợp các module.

## 1. Quy ước dimensions

Project hiện tại **không hỗ trợ ma trận có dimension bằng 0**. Mỗi ma trận phải có ít nhất một hàng và một cột:

\[
A \in \mathbb{R}^{m \times n}, \qquad m \geq 1,\ n \geq 1
\]

| Dimensions | Hợp lệ? | Ghi chú |
|---|---|---|
| `3 × 4` | Có | Ma trận chữ nhật |
| `1 × 1` | Có | Ma trận nhỏ nhất |
| `1 × 5` | Có | Một hàng |
| `5 × 1` | Có | Một cột |
| `0 × 4` | Không | Không hỗ trợ zero rows ở cấp dimensions |
| `3 × 0` | Không | Không hỗ trợ zero columns ở cấp dimensions |
| `0 × 0` | Không | Không hỗ trợ zero-dimensional matrix |
| `-1 × 4` | Không | Dimension âm |

Yêu cầu đối với dimensions:

- `n_rows` và `n_cols` phải là số nguyên.
- Cả hai phải lớn hơn hoặc bằng `1`.
- Không chấp nhận số thực như `2.5`, chuỗi như `"3"`, `None` hoặc boolean (`True`/`False`).
- Dimension không hợp lệ phải raise `ValueError`.

> **Phân biệt:** Empty matrix trong project là ma trận có dimensions hợp lệ nhưng không có entries, ví dụ ma trận `4 × 5` với `nnz = 0`. Điều này khác với ma trận `0 × 0`.

## 2. Empty matrix và empty rows

Project phải hỗ trợ:

### 2.1. Empty matrix

Ma trận có dimensions hợp lệ nhưng không chứa bất kỳ entry nào:

```python
n_rows = 4
n_cols = 5
entries = []
```

CSR tương ứng:

```python
row_ptr = [0, 0, 0, 0, 0]
col_idx = []
values = []
```

### 2.2. Empty rows

Ma trận vẫn có số hàng và số cột dương, nhưng một hoặc nhiều hàng không có nonzero entries.

Ví dụ ma trận `5 × 4` có entries ở row 1 và row 3:

```python
entries = [
    (1, 1, 2),
    (1, 3, 4),
    (3, 0, 6),
]
```

CSR tương ứng:

```python
row_ptr = [0, 0, 2, 2, 3, 3]
col_idx = [1, 3, 0]
values = [2.0, 4.0, 6.0]
```

Một row rỗng được biểu diễn khi hai giá trị `row_ptr[i]` và `row_ptr[i + 1]` bằng nhau.

## 3. Indexing convention

Project sử dụng **0-based indexing**.

Với ma trận `3 × 4`:

\[
0 \leq row < 3
\]

\[
0 \leq col < 4
\]

- Row hợp lệ: `0`, `1`, `2`.
- Column hợp lệ: `0`, `1`, `2`, `3`.
- Index âm hoặc index bằng/vượt dimension đều không hợp lệ.
- `get()` và `row_sum()` phải từ chối index không phải integer, bao gồm boolean và số thực như `1.0`.
- Index không hợp lệ khi truy cập ma trận phải raise `IndexError`.

Ví dụ:

| Index | Hợp lệ? | Lý do |
|---|---|---|
| `(0, 0)` | Có | Nằm trong phạm vi |
| `(2, 3)` | Có | Index lớn nhất hợp lệ của ma trận `3 × 4` |
| `(3, 0)` | Không | Row vượt phạm vi |
| `(0, 4)` | Không | Column vượt phạm vi |
| `(-1, 0)` | Không | Index âm |

## 4. COO input convention

Mỗi COO entry có dạng:

```python
(row, col, value)
```

Ví dụ:

```python
n_rows = 3
n_cols = 4
entries = [
    (0, 2, 5),
    (2, 0, 2),
    (2, 3, 7),
]
```

### 4.1. Quy tắc đọc COO

- COO entries có thể xuất hiện theo bất kỳ thứ tự nào.
- Mỗi entry phải có đúng ba trường: `row`, `col`, `value`.
- `row` và `col` phải biểu diễn số nguyên hợp lệ và nằm trong dimensions.
- `value` phải chuyển được sang số dấu phẩy động hữu hạn.
- Không chấp nhận `NaN`, `Infinity` hoặc `-Infinity`.
- Input COO có thể chứa duplicate coordinates.
- Input COO có thể chứa explicit zero values.

**Quy ước về kiểu index đầu vào:** index dạng integer được chấp nhận. Một số nguồn đọc dữ liệu dạng số có thể tạo ra `2.0`; nếu giá trị float là số nguyên chính xác thì bộ chuyển đổi COO hiện tại có thể chấp nhận và chuyển thành integer. Giá trị phân số như `2.5`, giá trị không hữu hạn và boolean không phải index hợp lệ. Boolean cần được kiểm tra trước khi NumPy coercion làm mất thông tin kiểu ban đầu.

### 4.2. Trách nhiệm của TV3 và TV4

**TV3 — Input / COO Parser**

TV3 đọc và trả về dữ liệu COO. Parser phải bảo toàn entries theo input:

- Không tự sort entries.
- Không tự merge duplicate coordinates.
- Không tự xóa explicit zero values.
- Không chuyển COO sang CSR.

**TV4 — COO to CSR conversion**

TV4 chuẩn hóa dữ liệu khi tạo CSR:

- Sắp xếp entries theo row tăng dần, sau đó column tăng dần.
- Giữ thứ tự tương đối ban đầu của các entries có cùng tọa độ khi cộng duplicate.
- Cộng các values có cùng `(row, col)`.
- Loại bỏ tọa độ có tổng bằng `0`.
- Báo lỗi nếu tổng duplicate trở thành giá trị không hữu hạn do overflow.

Ví dụ:

Input COO:

```python
[
    (0, 1, 5),
    (0, 1, 3),
    (1, 2, 0),
]
```

Sau chuẩn hóa COO → CSR, hai entries tại `(0, 1)` được gộp thành `8`; entry explicit zero tại `(1, 2)` không được lưu trong CSR.

## 5. Values convention

- Values được lưu trong CSR dưới kiểu `float64`.
- Giá trị dương, âm và số thực hữu hạn đều hợp lệ.
- `NaN`, `Infinity` và `-Infinity` không hợp lệ.
- Explicit zero có thể xuất hiện trong COO input, nhưng không được lưu trong CSR sau bước chuẩn hóa.
- Nếu tổng các duplicate bằng `0`, tọa độ đó bị loại khỏi CSR.
- Nếu tổng các duplicate overflow thành giá trị không hữu hạn, conversion phải raise `ValueError`.

Ví dụ:

| Value / Input | Hợp lệ ở COO input? | Được lưu trong CSR? |
|---|---|---|
| `5` | Có | Có |
| `-5` | Có | Có |
| `3.14` | Có | Có |
| `0` | Có | Không |
| `NaN` | Không | Không |
| `Infinity` | Không | Không |

## 6. CSR representation convention

CSR sử dụng ba arrays:

| Array | Kiểu dữ liệu | Vai trò |
|---|---|---|
| `row_ptr` | `int64` | Xác định phạm vi entries của từng row |
| `col_idx` | `int64` | Lưu column index của từng nonzero entry |
| `values` | `float64` | Lưu giá trị khác 0 |

Với ma trận có `n_rows = m` và `nnz` nonzero entries:

\[
\operatorname{len}(row\_ptr) = m + 1
\]

\[
\operatorname{len}(col\_idx) = \operatorname{len}(values) = nnz
\]

CSR invariants:

1. `row_ptr[0] == 0`.
2. `row_ptr[-1] == nnz`.
3. `row_ptr` không giảm: `row_ptr[i] <= row_ptr[i + 1]`.
4. `col_idx[k]` nằm trong `[0, n_cols)`.
5. Column indices tăng **nghiêm ngặt trong từng row**; không có duplicate column trong cùng một row sau chuẩn hóa.
6. Mọi `values[k]` đều hữu hạn và khác `0`.
7. `col_idx` và `values` có cùng số phần tử.

Column indices có thể giảm khi chuyển từ cuối một row sang đầu row tiếp theo. Điều kiện sorted chỉ áp dụng bên trong từng row.

Ví dụ CSR cho ma trận mẫu `3 × 4`:

```python
row_ptr = [0, 1, 1, 3]
col_idx = [2, 0, 3]
values = [5.0, 2.0, 7.0]
```

## 7. Core operations convention

| Operation | Input | Output | Quy tắc |
|---|---|---|---|
| `get(i, j)` | Row và column index | Một scalar | Trả `0.0` nếu vị trí hợp lệ nhưng không được lưu |
| `row_sum(i)` | Row index | Một scalar | Row rỗng trả `0.0` |
| `matvec(x)` | Vector có độ dài `n_cols` | Vector có độ dài `n_rows` | Tính trực tiếp trên CSR, không densify |
| `transpose()` | CSR matrix | CSR matrix mới | Đổi shape từ `(m, n)` thành `(n, m)` |

Với `A` có shape `(m, n)`:

\[
A_{m\times n}x_{n\times1}=y_{m\times1}
\]

Vector đầu vào của `matvec()` phải có đúng `n_cols` phần tử. Nếu độ dài không khớp, raise `ValueError`.

Transpose phải trả về ma trận mới có:

\[
shape(A^T)=(n\_cols, n\_rows)
\]

Các core operations phải thao tác trực tiếp trên CSR. Không chuyển ma trận sang dense để triển khai `get`, `row_sum`, `matvec` hoặc `transpose`.

## 8. Error conventions

| Tình huống | Exception |
|---|---|
| Dimension không phải integer, là boolean hoặc nhỏ hơn `1` | `ValueError` |
| COO entry sai cấu trúc hoặc không đủ ba trường | `ValueError` |
| COO index không biểu diễn số nguyên hợp lệ | `ValueError` |
| COO coordinate nằm ngoài dimensions | `IndexError` |
| `get()` / `row_sum()` nhận index không hợp lệ | `IndexError` |
| Value không phải số hữu hạn | `ValueError` |
| Tổng duplicate overflow thành giá trị không hữu hạn | `ValueError` |
| CSR arrays vi phạm invariants | `ValueError` |
| Vector length không bằng `n_cols` trong `matvec()` | `ValueError` |

Thông báo lỗi nên nêu nguyên nhân và, khi có thể, vị trí entry hoặc số dòng gây lỗi.

## 9. Dense matrix và thư viện bên ngoài

- Dense matrix chỉ dùng làm reference implementation trong testing hoặc hiển thị ma trận nhỏ trong GUI.
- Không dùng dense representation để triển khai các core operations.
- Không sử dụng `scipy.sparse` để thay thế các thuật toán CSR cốt lõi mà project yêu cầu tự triển khai.
- `to_dense()` chỉ dành cho trường hợp nhỏ và phải có giới hạn kích thước để tránh sử dụng quá nhiều memory.

## 10. Summary — Quy ước chung

| Hạng mục | Quy ước |
|---|---|
| Dimensions | Integer, mỗi dimension `>= 1` |
| Zero-dimensional matrix | Không hỗ trợ |
| Empty matrix | Hỗ trợ nếu dimensions hợp lệ và `nnz = 0` |
| Empty rows | Hỗ trợ |
| Indexing | 0-based |
| COO entry | `(row, col, value)` |
| COO ordering | Không yêu cầu sorted |
| Duplicate trong COO input | Chấp nhận và giữ nguyên ở parser |
| Duplicate khi COO → CSR | Cộng theo thứ tự input |
| Duplicate sum bằng 0 | Loại khỏi CSR |
| Explicit zero trong COO | Chấp nhận; không lưu trong CSR sau chuẩn hóa |
| Negative values | Chấp nhận |
| NaN / Infinity | Từ chối |
| CSR `row_ptr` / `col_idx` | `int64` |
| CSR `values` | `float64`, finite và nonzero |
| Column ordering trong CSR | Tăng nghiêm ngặt trong từng row |
| Missing element | Trả `0.0` nếu index hợp lệ |
| Invalid dimensions | `ValueError` |
| Invalid access index | `IndexError` |
| Dense conversion | Chỉ dùng cho reference/display quy mô nhỏ |
| Core algorithms | Tự triển khai trên CSR, không dùng SciPy Sparse |

## 11. Ghi chú khi cập nhật implementation

Tài liệu này mô tả quy ước mong muốn của project. Khi code hoặc test hiện tại chưa thực thi đúng một quy tắc, cần tạo test tái hiện vấn đề và cập nhật implementation tương ứng; không tự ý thay đổi quy ước chỉ để khớp với một lỗi hiện có.

Các thay đổi đối với quy ước chung (ví dụ cho phép dimension bằng `0`, thay đổi indexing hoặc thay đổi cách xử lý duplicate) cần được cả nhóm thống nhất trước khi cập nhật tài liệu và code.
