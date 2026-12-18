# Sparse Matrix Computation Engine

> **Historical document — Week 1 task allocation. Not the current task assignment.**

## Week 1 – Task Allocation

**Phase:** Preparation & Initial Prototype  
**Deadline:** Cuối Week 1  
**Team size:** 5 members

## 1. Mục tiêu của Week 1

Tuần đầu tiên tập trung vào việc chuẩn bị và xây dựng prototype nhỏ cho từng phần của project. Chưa yêu cầu hoàn thành sản phẩm hoặc tích hợp toàn bộ hệ thống.

Đến cuối tuần, nhóm cần:

- Mỗi thành viên có một prototype chạy được cho phần mình phụ trách.
- Các thành viên hiểu nhiệm vụ và đầu ra của mình.
- Nhóm thống nhất cách biểu diễn dữ liệu, API cơ bản và quy ước chung.
- Có thể bắt đầu tích hợp các module trong Week 2.

## 2. Bảng phân công tổng thể

| Thành viên | Vai trò | Task chính | Branch |
|---|---|---|---|
| **TV1 – Mai Hoàng Gia Bảo** | GUI Lead | GUI Prototype & Visualization | `feat/gui-prototype` |
| **TV2 – Nguyễn Trần Phước Lộc** | Testing Lead | Test Cases & Dense Reference | `test/initial-test-cases` |
| **TV3 – Trần Như Phú** | Input/Data Lead | File Reader & COO Parser | `feat/input-coo-parser` |
| **TV4 – anhdaden** | Core Lead | CSR Data Structure & Basic Operations | `feat/csr-core` |
| **TV5 – Bạn** | Algorithm Lead / Reviewer | `matvec()`, `transpose()` & Algorithm Analysis | `feat/matvec-transpose` |

---

## 3. Chi tiết công việc theo thành viên

### TV1 – Mai Hoàng Gia Bảo: GUI Prototype

**Yêu cầu công việc**

- Tạo giao diện cơ bản bằng Tkinter.
- Có khu vực chọn file matrix.
- Có operation selector: `get`, `row_sum`, `matvec`, `transpose`.
- Có khu vực nhập tham số.
- Có khu vực hiển thị kết quả.
- Thử hiển thị một matrix mẫu bằng heatmap.

**Expected output**

| File / Artifact | Nội dung |
|---|---|
| `src/gui/app.py` | GUI prototype |
| README hoặc mô tả ngắn | Hướng dẫn chạy GUI |
| Screenshot | Ảnh chụp giao diện |

**Acceptance criteria**

- [ ] Chạy được chương trình GUI.
- [ ] Người dùng có thể chọn operation.
- [ ] Hiển thị được kết quả mẫu (có thể hardcode trong Week 1).
- [ ] Chưa cần kết nối với CSR Core thật.

### TV2 – Nguyễn Trần Phước Lộc: Testing Preparation

**Yêu cầu công việc**

- Chuẩn bị test cases cho 4 phép toán.
- Tạo cách tính Dense Reference đơn giản để đối chiếu.
- Chuẩn bị các trường hợp đặc biệt:
  - Empty matrix.
  - Zero rows.
  - Negative values.
  - Duplicate coordinates.
  - Matrix chỉ có một phần tử khác 0.
- Tính expected output cho từng trường hợp.

**Expected output**

| File / Artifact | Nội dung |
|---|---|
| `tests/test_cases.md` | Danh sách test cases và expected output |
| `tests/reference_dense.py` | Các phép toán tham chiếu bằng Dense |
| `tests/` | Một số test prototype ban đầu |

**Acceptance criteria**

- [ ] Có test cho cả 4 operations.
- [ ] Expected output có thể kiểm chứng bằng tính toán thủ công hoặc Dense Reference.
- [ ] Có test cho các trường hợp biên quan trọng.

### TV3 – Trần Như Phú: Input / COO Parser

**Yêu cầu công việc**

- Thống nhất định dạng file input.
- Đọc kích thước ma trận và coordinate triples.
- Chuyển dữ liệu file thành danh sách `(row, col, value)`.
- Kiểm tra:
  - File sai định dạng.
  - Index ngoài phạm vi.
  - Giá trị không hữu hạn (`NaN`, `inf`, `-inf`).
- Chuẩn bị dữ liệu mẫu cho nhóm.

**Expected output**

| File / Artifact | Nội dung |
|---|---|
| `src/io/reader.py` | Đọc dữ liệu từ file |
| `data/sample/sample_matrix.csv` | Matrix mẫu |
| Test hoặc ví dụ chạy | Kiểm tra parser |

**Acceptance criteria**

- [ ] Đọc được file mẫu.
- [ ] Trả về đúng `n_rows`, `n_cols`, `entries`.
- [ ] Phát hiện được dữ liệu không hợp lệ.

**Lưu ý:** Việc gộp duplicate coordinates và loại bỏ zero-sum thuộc phần chuẩn hóa trong `from_coo()` của TV4. TV3 cần bảo toàn các entries đọc được, không tự ý loại duplicate.

### TV4 – anhdaden: CSR Core

**Yêu cầu công việc**

- Thiết kế class `CSRMatrix`.
- Xây dựng constructor và kiểm tra CSR invariants.
- Triển khai `from_coo()`.
- Xử lý:
  - Unsorted entries.
  - Duplicate coordinates.
  - Duplicate sum bằng 0.
  - Empty rows.
- Triển khai `get(i, j)`.
- Triển khai `row_sum(i)`.

**Expected output**

| File / Artifact | Nội dung |
|---|---|
| `src/core/csr.py` | Class `CSRMatrix` |
| `src/core/conversion.py` | COO → CSR nếu tách riêng |
| Test/example | Chứng minh conversion và hai operation hoạt động |

**Acceptance criteria**

- [ ] Tạo được CSR hợp lệ từ COO.
- [ ] Các CSR invariants được kiểm tra.
- [ ] `get()` trả đúng giá trị hoặc `0` nếu phần tử không được lưu.
- [ ] `row_sum()` xử lý được cả hàng rỗng.

### TV5 – Bạn: Matrix Operations & Algorithm Analysis

**Yêu cầu công việc**

1. Triển khai prototype `matvec(x)` trực tiếp trên CSR.
2. Triển khai prototype `transpose()` trả về một CSR Matrix mới.
3. Kiểm tra vector dimension và kích thước ma trận.
4. Phân tích time complexity và space complexity.
5. Review thiết kế CSR của TV4:
   - `row_ptr` có hợp lệ không?
   - `col_idx` có được sắp xếp không?
   - Duplicate đã được xử lý đúng chưa?
   - Có xử lý zero rows và empty matrix không?

**Expected output**

| File / Artifact | Nội dung |
|---|---|
| `src/core/operations_prototype.py` | Prototype `matvec()` và `transpose()` |
| `reports/algorithm_analysis.md` | Giải thích thuật toán và complexity |
| GitHub Pull Request review | Feedback cho TV4 |

**Acceptance criteria**

- [ ] `matvec()` tính đúng trên matrix mẫu, không chuyển sang Dense.
- [ ] `transpose()` tạo ra matrix có kích thước đảo chiều và dữ liệu đúng.
- [ ] Có phân tích complexity.
- [ ] Có review feedback cho CSR Core.

**Lưu ý:** TV4 và TV5 có thể cùng chỉnh sửa `csr.py` sau này. Trong Week 1, nên để TV5 triển khai ở file riêng `operations_prototype.py`, sau đó tích hợp vào class khi CSR Core đã ổn định.

---

## 4. Matrix mẫu dùng chung cho cả nhóm

Tất cả thành viên sử dụng cùng dữ liệu sau để kiểm tra prototype.

### Matrix

\[
A =
\begin{bmatrix}
0 & 0 & 5 & 0\\
0 & 0 & 0 & 0\\
2 & 0 & 0 & 7
\end{bmatrix}
\]

### COO input

```python
entries = [
    (0, 2, 5),
    (2, 0, 2),
    (2, 3, 7)
]
```

### CSR expected output

```python
row_ptr = [0, 1, 1, 3]
col_idx = [2, 0, 3]
values  = [5, 2, 7]
```

### Vector dùng để kiểm tra `matvec()`

```python
x = [1, 2, 3, 4]
```

Expected output:

\[
Ax = [15, 0, 30]
\]

### Một số expected output khác

| Operation | Expected output |
|---|---:|
| `get(2, 3)` | `7` |
| `get(0, 0)` | `0` |
| `row_sum(0)` | `5` |
| `row_sum(1)` | `0` |
| `matvec(x)` | `[15, 0, 30]` |

---

## 5. Quy ước chung trong Week 1

| Vấn đề | Quy ước |
|---|---|
| Indexing | 0-based |
| `row_ptr`, `col_idx` | `int64` |
| `values` | `float64` |
| Duplicate coordinates | Cộng giá trị |
| Duplicate sum bằng 0 | Loại bỏ |
| Element không tồn tại | Trả về `0` |
| Invalid index | Raise `IndexError` |
| Invalid matrix/vector dimensions | Raise `ValueError` |
| Branch | Mỗi thành viên làm trên branch riêng |
| Merge | Pull Request vào `main`, cần review trước khi merge |

**Lưu ý:** Không sử dụng `scipy.sparse` để thay thế các thuật toán CSR cốt lõi. Nhóm tự triển khai `get`, `row_sum`, `matvec`, `transpose` và COO-to-CSR conversion.

## 6. Tiêu chí hoàn thành cuối Week 1

| Thành viên | Điều kiện nghiệm thu |
|---|---|
| TV1 | GUI prototype chạy được |
| TV2 | Có test cases và Dense Reference |
| TV3 | Đọc được file và tạo COO entries |
| TV4 | Tạo được CSR, chạy `get()` và `row_sum()` |
| TV5 | Chạy được `matvec()`, `transpose()` prototype và hoàn thành review |

Tất cả thành viên cần:

- [ ] Push code lên branch riêng.
- [ ] Tạo Pull Request vào `main`.
- [ ] Có hướng dẫn chạy prototype.
- [ ] Có ít nhất một ví dụ kiểm tra kết quả.

**Deadline:** Cuối Week 1.

## 7. GitHub Issues đề xuất

Tạo 5 Issues tương ứng với các task:

| Issue title | Assignee |
|---|---|
| `[W1] Build GUI Prototype` | Gia Bảo |
| `[W1] Prepare Test Cases and Dense Reference` | Phước Lộc |
| `[W1] Implement Input Reader and COO Parser` | Như Phú |
| `[W1] Implement CSR Core and Basic Operations` | anhdaden |
| `[W1] Implement Matrix Operations and Algorithm Analysis` | TV5 |

---

**Document:** Week 1 Task Allocation  
**Project:** Sparse Matrix Computation Engine  
**Version:** 1.0
