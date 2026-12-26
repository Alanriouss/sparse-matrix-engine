# Sparse Matrix Computation Engine — Matrix Conventions

> **Mục đích:** Tài liệu này quy định thống nhất cách biểu diễn, kiểm tra, chuẩn hóa và thao tác với ma trận trong toàn bộ dự án. Toàn bộ thành viên (**TV1–TV5**) cần tuân thủ cùng một quy ước khi phát triển, kiểm thử và tích hợp các module.

---

## Mục lục

1. [Quy ước Dimensions](#1-quy-ước-dimensions)
2. [Empty Matrix và Empty Rows](#2-empty-matrix-và-empty-rows)
3. [Indexing Convention](#3-indexing-convention)
4. [COO Input Convention](#4-coo-input-convention)
5. [Values Convention](#5-values-convention)
6. [CSR Representation Convention](#6-csr-representation-convention)
7. [Core Operations Convention](#7-core-operations-convention)
8. [Error Conventions](#8-error-conventions)
9. [Dense Matrix và Thư viện bên ngoài](#9-dense-matrix-và-thư-viện-bên-ngoài)
10. [Tổng hợp Quy ước chung (Summary)](#10-tổng-hợp-quy-ước-chung-summary)
11. [Ghi chú khi cập nhật Implementation](#11-ghi-chú-khi-cập-nhật-implementation)

---

## 1. Quy ước Dimensions

Project hiện tại **không hỗ trợ ma trận có dimension bằng $0$**. Mỗi ma trận bắt buộc phải có ít nhất một hàng và một cột:

$$A \in \mathbb{R}^{m \times n}, \qquad m \geq 1, \quad n \geq 1$$

### Bảng kiểm tra Dimensions

|  Dimensions   | Hợp lệ? | Ghi chú                                    |
| :-----------: | :-----: | :----------------------------------------- |
| $3 \times 4$  |   Có    | Ma trận chữ nhật                           |
| $1 \times 1$  |   Có    | Ma trận nhỏ nhất                           |
| $1 \times 5$  |   Có    | Ma trận một hàng                           |
| $5 \times 1$  |   Có    | Ma trận một cột                            |
| $0 \times 4$  |  Không  | Không hỗ trợ zero rows ở cấp dimensions    |
| $3 \times 0$  |  Không  | Không hỗ trợ zero columns ở cấp dimensions |
| $0 \times 0$  |  Không  | Không hỗ trợ zero-dimensional matrix       |
| $-1 \times 4$ |  Không  | Dimension âm                               |

### Yêu cầu kỹ thuật

- `n_rows` và `n_cols` phải là số nguyên (`int`).
- Cả hai phải thỏa mãn điều kiện $\geq 1$.
- **Từ chối:** số thực (ví dụ `2.5`), chuỗi (ví dụ `"3"`), `None`, hoặc kiểu boolean (`True`/`False`).
- Dimension không hợp lệ phải raise `ValueError`.

> **Phân biệt quan trọng:** *Empty matrix* trong project là ma trận có dimensions hợp lệ ($m \ge 1, n \ge 1$) nhưng không có phần tử khác $0$ nào ($\text{nnz} = 0$), ví dụ ma trận $4 \times 5$ với `nnz = 0`. Điều này hoàn toàn khác với ma trận $0 \times 0$.

---

## 2. Empty Matrix và Empty Rows

### 2.1. Empty Matrix

Là ma trận có dimensions hợp lệ nhưng không chứa bất kỳ entry nào ($\text{nnz} = 0$).

- **COO:**
  ```python
  n_rows = 4
  n_cols = 5
  entries = []
  ```
- **CSR tương ứng:**
  ```python
  row_ptr = [0, 0, 0, 0, 0]
  col_idx = []
  values = []
  ```

### 2.2. Empty Rows

Ma trận vẫn có số hàng và số cột dương, nhưng một hoặc nhiều hàng không có nonzero entries.

Ví dụ với ma trận $5 \times 4$ chỉ có entries ở row `1` và row `3`:

- **COO:**
  ```python
  entries = [
      (1, 1, 2),
      (1, 3, 4),
      (3, 0, 6),
  ]
  ```
- **CSR tương ứng:**
  ```python
  row_ptr = [0, 0, 2, 2, 3, 3]
  col_idx = [1, 3, 0]
  values = [2.0, 4.0, 6.0]
  ```

> **Cách nhận biết row rỗng:** Row thứ $i$ là rỗng khi và chỉ khi `row_ptr[i] == row_ptr[i + 1]`.

---

## 3. Indexing Convention

Project sử dụng **0-based indexing**. Với một ma trận có kích thước $m \times n$ (ví dụ $3 \times 4$):

$$0 \leq \text{row} < m \qquad (0 \leq \text{row} < 3)$$
$$0 \leq \text{col} < n \qquad (0 \leq \text{col} < 4)$$

- **Row hợp lệ ($3 \times 4$):** `0`, `1`, `2`.
- **Column hợp lệ ($3 \times 4$):** `0`, `1`, `2`, `3`.
- Index âm hoặc bằng/vượt quá dimension đều không hợp lệ.
- `get()` và `row_sum()` phải từ chối index không phải integer (bao gồm `bool` và `float` như `1.0`).
- Index không hợp lệ khi truy cập ma trận phải raise `IndexError`.

| Index (ma trận $3 \times 4$) | Hợp lệ? | Lý do |
| :---: | :---: | :--- |
| `(0, 0)` | Có | Nằm trong phạm vi |
| `(2, 3)` | Có | Index lớn nhất hợp lệ |
| `(3, 0)` | Không | Row vượt phạm vi |
| `(0, 4)` | Không | Column vượt phạm vi |
| `(-1, 0)` | Không | Index âm |

---

## 4. COO Input Convention

Mỗi COO entry là một tuple gồm 3 phần tử: `(row, col, value)`.

```python
n_rows = 3
n_cols = 4
entries = [
    (0, 2, 5),
    (2, 0, 2),
    (2, 3, 7),
]
```

### 4.1. Quy tắc đọc dữ liệu COO

- Các entries có thể xuất hiện theo **bất kỳ thứ tự nào** (không yêu cầu sorted).
- Mỗi entry phải có đúng $3$ trường: `row`, `col`, `value`.
- `row` và `col` phải biểu diễn số nguyên hợp lệ và nằm trong dimensions.
- `value` phải chuyển được sang số dấu phẩy động hữu hạn. Không chấp nhận `NaN`, `Infinity`, hoặc `-Infinity`.
- Input COO có thể chứa **duplicate coordinates** (trùng tọa độ) và **explicit zero values** (giá trị `0` tường minh).

> **Lưu ý về kiểu index đầu vào:** Index dạng integer được chấp nhận. Một số nguồn đọc dữ liệu số có thể tạo ra `2.0`; nếu giá trị float là số nguyên chính xác thì bộ chuyển đổi COO hiện tại có thể chấp nhận và ép kiểu thành `int`. Giá trị phân số (`2.5`), không hữu hạn, và boolean đều **không hợp lệ**. Cần kiểm tra kiểu boolean trước khi NumPy coercion làm mất thông tin kiểu ban đầu.

### 4.2. Phân chia trách nhiệm giữa TV3 và TV4

| Thành viên | Vai trò                  | Yêu cầu bắt buộc                                                                                                                                                                                                                                                                                                                              |
| :--------- | :----------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **TV3**    | Input / COO Parser       | Đọc và trả về dữ liệu COO nguyên bản từ input:<br>• **Không** tự sort entries.<br>• **Không** tự merge duplicate coordinates.<br>• **Không** tự xóa explicit zero values.<br>• **Không** chuyển COO sang CSR.                                                                                                                                 |
| **TV4**    | COO $\to$ CSR Conversion | Chuẩn hóa dữ liệu khi khởi tạo CSR:<br>• Sắp xếp entries theo `row` tăng dần, sau đó `col` tăng dần.<br>• Giữ thứ tự tương đối ban đầu của các entries trùng tọa độ khi cộng dồn.<br>• Cộng các `values` có cùng `(row, col)`.<br>• Loại bỏ tọa độ có tổng bằng $0$.<br>• Báo lỗi nếu tổng duplicate bị overflow thành giá trị không hữu hạn. |

**Ví dụ minh họa chuẩn hóa (TV4):**

- **Input COO:** `[(0, 1, 5), (0, 1, 3), (1, 2, 0)]`
- **Kết quả trong CSR:**
  - Hai entries tại `(0, 1)` được gộp thành `8.0`.
  - Entry explicit zero tại `(1, 2)` bị loại bỏ hoàn toàn.

---

## 5. Values Convention

- Mọi `values` trong CSR được lưu dưới kiểu `float64`.
- Số dương, số âm và số thực hữu hạn đều hợp lệ.
- `NaN`, `Infinity` và `-Infinity` bị từ chối ở mọi bước.
- Explicit zero được phép có ở COO input, nhưng **không được lưu** trong CSR sau bước chuẩn hóa.
- Nếu tổng các duplicate bằng $0$, tọa độ đó bị loại khỏi CSR.
- Nếu tổng các duplicate bị overflow thành giá trị không hữu hạn, conversion phải raise `ValueError`.

| Value / Input | Hợp lệ ở COO input? | Được lưu trong CSR? |
| :---: | :---: | :---: |
| `5` | Có | Có |
| `-5` | Có | Có |
| `3.14` | Có | Có |
| `0` | Có | Không |
| `NaN` | Không | Không |
| `Infinity` | Không | Không |

---

## 6. CSR Representation Convention

Biểu diễn CSR (Compressed Sparse Row) sử dụng ba mảng 1 chiều:

| Array | Kiểu dữ liệu | Vai trò |
| :--- | :---: | :--- |
| `row_ptr` | `int64` | Xác định phạm vi entries của từng row |
| `col_idx` | `int64` | Lưu column index của từng nonzero entry |
| `values` | `float64` | Lưu giá trị khác $0$ tương ứng |

Với ma trận có `n_rows` $= m$ và `nnz` nonzero entries:

$$\operatorname{len}(\text{row\_ptr}) = m + 1$$
$$\operatorname{len}(\text{col\_idx}) = \operatorname{len}(\text{values}) = \text{nnz}$$

### 7 CSR Invariants (Bất biến bắt buộc)

1. `row_ptr[0] == 0`.
2. `row_ptr[-1] == nnz`.
3. `row_ptr` là dãy không giảm: $\text{row\_ptr}[i] \leq \text{row\_ptr}[i + 1]$.
4. Mọi `col_idx[k]` nằm trong khoảng $[0, n_{\text{cols}})$.
5. Column indices tăng **nghiêm ngặt trong từng row** (không có duplicate column trong cùng một row sau chuẩn hóa).
6. Mọi `values[k]` đều hữu hạn và khác $0$.
7. `col_idx` và `values` luôn có cùng độ dài.

> **Lưu ý:** `col_idx` có thể giảm khi chuyển từ cuối một row sang đầu row kế tiếp. Điều kiện sắp xếp tăng dần chỉ áp dụng **bên trong từng row**.

**Ví dụ CSR cho ma trận mẫu $3 \times 4$:**

```python
row_ptr = [0, 1, 1, 3]
col_idx = [2, 0, 3]
values = [5.0, 2.0, 7.0]
```

---

## 7. Core Operations Convention

Toàn bộ các phép toán cốt lõi phải thao tác **trực tiếp trên cấu trúc CSR**. Tuyệt đối không chuyển ma trận sang dense để triển khai `get`, `row_sum`, `matvec`, hoặc `transpose`.

| Operation | Input | Output | Quy tắc |
| :--- | :--- | :--- | :--- |
| `get(i, j)` | Row & column index | Scalar | Trả về `0.0` nếu vị trí hợp lệ nhưng không được lưu |
| `row_sum(i)` | Row index | Scalar | Row rỗng trả về `0.0` |
| `matvec(x)` | Vector dài `n_cols` | Vector dài `n_rows` | Tính trực tiếp trên CSR, không densify |
| `transpose()` | CSR matrix | CSR matrix mới | Đổi shape từ $(m, n)$ thành $(n, m)$ |

Với ma trận $A$ có shape $(m, n)$:

- **Phép nhân ma trận - vector (`matvec`):**
  $$A_{m \times n} x_{n \times 1} = y_{m \times 1}$$
  Vector đầu vào $x$ phải có đúng `n_cols` phần tử. Nếu độ dài không khớp, raise `ValueError`.

- **Phép chuyển vị (`transpose`):**
  $$\operatorname{shape}(A^T) = (n_{\text{cols}}, n_{\text{rows}})$$

---

## 8. Error Conventions

> **Khuyến nghị:** Thông báo lỗi (error message) nên nêu rõ nguyên nhân và, khi có thể, chỉ rõ vị trí entry hoặc số dòng gây lỗi.

| Tình huống lỗi | Exception |
| :--- | :---: |
| Dimension không phải integer, là boolean, hoặc $< 1$ | `ValueError` |
| COO entry sai cấu trúc hoặc không đủ $3$ trường | `ValueError` |
| COO index không biểu diễn số nguyên hợp lệ | `ValueError` |
| Value không phải số hữu hạn (`NaN`, `Inf`, `-Inf`) | `ValueError` |
| Tổng duplicate overflow thành giá trị không hữu hạn trong `from_coo()` | `ValueError` |
| Tổng hàng tràn `float64` (`inf` / `-inf` / `NaN`) trong `row_sum()` | `ValueError` |
| Tích hoặc tổng tích lũy tràn `float64` trong `matvec()` | `ValueError` |
| CSR arrays vi phạm invariants | `ValueError` |
| Vector length không bằng `n_cols` trong `matvec()` | `ValueError` |
| COO coordinate nằm ngoài dimensions | `IndexError` |
| `get()` / `row_sum()` nhận index không hợp lệ | `IndexError` |

---

## 9. Dense Matrix và Thư viện bên ngoài

- **Dense matrix** chỉ được dùng làm *reference implementation* khi viết test hoặc để hiển thị ma trận nhỏ trên GUI.
- **Không** dùng dense representation để triển khai các core operations.
- **Không** sử dụng `scipy.sparse` để thay thế các thuật toán CSR cốt lõi mà project yêu cầu tự triển khai.
- Hàm `to_dense()` chỉ dành cho ma trận kích thước nhỏ và cần có giới hạn kích thước nhằm tránh tràn bộ nhớ (OOM).

---

## 10. Tổng hợp Quy ước chung (Summary)

| Hạng mục | Quy ước chuẩn |
| :--- | :--- |
| **Dimensions** | Integer, mỗi dimension $\geq 1$ |
| **Zero-dimensional matrix** | Không hỗ trợ |
| **Empty matrix** | Hỗ trợ nếu dimensions hợp lệ và $\text{nnz} = 0$ |
| **Empty rows** | Hỗ trợ |
| **Indexing** | 0-based |
| **COO entry** | `(row, col, value)` |
| **COO ordering** | Không yêu cầu sorted |
| **Duplicate trong COO input** | Chấp nhận và giữ nguyên ở parser (TV3) |
| **Duplicate khi COO $\to$ CSR** | Cộng theo thứ tự input (TV4) |
| **Duplicate sum bằng $0$** | Loại khỏi CSR |
| **Explicit zero trong COO** | Chấp nhận; loại bỏ khi chuyển sang CSR |
| **Negative values** | Chấp nhận |
| **`NaN` / `Infinity`** | Từ chối |
| **CSR `row_ptr` / `col_idx`** | `int64` |
| **CSR `values`** | `float64`, hữu hạn và khác $0$ |
| **Column ordering trong CSR** | Tăng nghiêm ngặt trong từng row |
| **Missing element** | Trả về `0.0` nếu index hợp lệ |
| **Invalid dimensions** | Raise `ValueError` |
| **Invalid access index** | Raise `IndexError` |
| **Dense conversion** | Chỉ dùng cho reference / display quy mô nhỏ |
| **Core algorithms** | Tự triển khai trên CSR, không dùng `scipy.sparse` |

---

## 11. Ghi chú khi cập nhật Implementation

- Tài liệu này mô tả quy ước chuẩn mong muốn của toàn project. Khi code hoặc test hiện tại chưa thực thi đúng một quy tắc, cần **tạo test tái hiện vấn đề và cập nhật implementation tương ứng**; không tự ý thay đổi quy ước chỉ để khớp với một lỗi hiện có.
- Mọi thay đổi đối với quy ước chung (ví dụ: cho phép dimension bằng $0$, đổi indexing, hoặc thay đổi cách xử lý duplicate) phải được **cả nhóm thống nhất** trước khi cập nhật tài liệu và source code.