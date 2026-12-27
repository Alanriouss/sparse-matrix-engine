"""CSRMatrix: ma trận thưa lưu theo dạng Compressed Sparse Row.

Ba mảng mô tả ma trận:
    row_ptr   độ dài n_rows + 1; hàng i nằm ở đoạn [row_ptr[i], row_ptr[i+1])
    col_idx   độ dài nnz; cột của từng phần tử, tăng dần trong mỗi hàng
    values    độ dài nnz; các giá trị khác 0 và hữu hạn

Ví dụ:
    [[0, 0, 5, 0],        row_ptr = [0, 1, 1, 3]
     [0, 0, 0, 0],   ->   col_idx = [2, 0, 3]
     [2, 0, 0, 7]]        values  = [5, 2, 7]
"""
import math

import numpy as np

from ._validation import check_dimension, check_index, check_vector_1d, contains_bool
from .conversion import coo_to_csr_arrays

_INT64_MAX = np.iinfo(np.int64).max


class CSRMatrix:
    """Ma trận CSR bất biến, khoá hai lớp:
       1. ba mảng bị khoá ghi: A.values[0] = 0 báo lỗi;
       2. thuộc tính bị khoá: A.values = ... báo lỗi.
    """

    __slots__ = ("n_rows", "n_cols", "row_ptr", "col_idx", "values")  # không thêm được thuộc tính lạ

    def __init__(self, n_rows, n_cols, row_ptr, col_idx, values):
        """Tạo từ ba mảng CSR có sẵn. Dữ liệu được copy, khoá ghi và kiểm tra."""
        init = object.__setattr__  # __setattr__ đã bị chặn, lần gán đầu phải đi đường này
        init(self, "n_rows", check_dimension(n_rows, "n_rows"))
        init(self, "n_cols", check_dimension(n_cols, "n_cols"))
        init(self, "row_ptr", _frozen_array(row_ptr, np.int64, "row_ptr"))
        init(self, "col_idx", _frozen_array(col_idx, np.int64, "col_idx"))
        init(self, "values", _frozen_array(values, np.float64, "values"))
        self._check_invariants()

    def __setattr__(self, name, value):
        raise AttributeError("CSRMatrix is immutable")

    def __delattr__(self, name):
        raise AttributeError("CSRMatrix is immutable")

    def __reduce__(self):
        """Cho copy.copy, copy.deepcopy và pickle hoạt động dù thuộc tính bị khoá:
        dựng lại bằng constructor (cũng kiểm tra lại invariant)."""
        return (CSRMatrix, (self.n_rows, self.n_cols, self.row_ptr, self.col_idx, self.values))

    @classmethod
    def from_coo(cls, n_rows, n_cols, entries):
        """Tạo từ các bộ (row, col, value) theo thứ tự bất kỳ.

        Entry trùng được cộng, tổng bằng 0 bị bỏ (xem coo_to_csr_arrays).
        """
        return cls(n_rows, n_cols, *coo_to_csr_arrays(n_rows, n_cols, entries))

    @property
    def shape(self):
        """(n_rows, n_cols)."""
        return (self.n_rows, self.n_cols)

    @property
    def nnz(self):
        """Số phần tử khác 0 đang lưu."""
        return len(self.values)

    def get(self, i, j):
        """Phần tử A[i, j]; trả 0.0 nếu vị trí hợp lệ nhưng không được lưu.

        Cột trong hàng i đã tăng dần nên tìm j bằng binary search tự viết:
        O(log k_i), với k_i là số phần tử khác 0 của hàng i.
        """
        i = check_index(i, self.n_rows, "row")
        j = check_index(j, self.n_cols, "column")
        lo, hi = int(self.row_ptr[i]), int(self.row_ptr[i + 1])
        end = hi                          # cận phải của hàng i
        while lo < hi:                    # đáp án luôn nằm trong [lo, hi]
            mid = (lo + hi) // 2
            if self.col_idx[mid] < j:
                lo = mid + 1              # cột ở mid nhỏ hơn j: loại nửa trái
            else:
                hi = mid                  # cột ở mid >= j: mid có thể là đáp án
        # lo = vị trí đầu tiên trong hàng có cột >= j (bằng end nếu không có)
        if lo < end and self.col_idx[lo] == j:
            return float(self.values[lo])
        return 0.0

    def row_sum(self, i):
        """Tổng hàng i bằng cách duyệt các phần tử khác 0 của hàng đó: O(k_i)."""
        i = check_index(i, self.n_rows, "row")
        total = 0.0
        for k in range(self.row_ptr[i], self.row_ptr[i + 1]):
            total += float(self.values[k])
        # Số thực 64 bit chỉ tới khoảng 1.8e308, cộng vượt mức đó thì thành inf.
        # Kiểm một lần ở cuối là đủ: đã thành inf thì cộng thêm gì cũng chỉ ra inf hoặc nan.
        if not math.isfinite(total):
            raise ValueError(f"row_sum overflow at row {i}")
        return total

    def matvec(self, x):
        """Nhân ma trận với vector y = A @ x trực tiếp trên CSR: O(n_rows + nnz)."""
        vec = check_vector_1d(x, self.n_cols, "x")
        result = np.zeros(self.n_rows, dtype=np.float64)
        row_ptr = self.row_ptr
        col_idx = self.col_idx
        values = self.values

        for i in range(self.n_rows):
            acc = 0.0
            row_start = int(row_ptr[i])
            row_end = int(row_ptr[i + 1])
            for k in range(row_start, row_end):
                prod = float(values[k]) * float(vec[col_idx[k]])
                acc += prod
                if not math.isfinite(acc):
                    raise ValueError(f"matvec overflow at row {i}")
            result[i] = acc
        return result

    def transpose(self):
        """Trả về ma trận chuyển vị A^T dạng CSR mới bằng thuật toán 2 lượt:
        đếm theo cột -> prefix sum -> scatter. Độ phức tạp: O(n_rows + n_cols + nnz).
        """
        n_rows_t = self.n_cols
        n_cols_t = self.n_rows
        nnz = self.nnz

        # Lượt 1: đếm số phần tử khác 0 trên mỗi cột của A (= mỗi hàng của A^T)
        row_counts = np.zeros(n_rows_t, dtype=np.int64)
        for col in self.col_idx:
            row_counts[col] += 1

        row_ptr_t = np.zeros(n_rows_t + 1, dtype=np.int64)
        for j in range(n_rows_t):
            row_ptr_t[j + 1] = row_ptr_t[j] + row_counts[j]

        # Lượt 2: duyệt các hàng của A theo thứ tự tăng dần i = 0..n_rows-1 rồi scatter.
        # Vì i tăng dần tự nhiên, col_idx trong mỗi hàng của A^T tự động tăng nghiêm ngặt.
        col_idx_t = np.empty(nnz, dtype=np.int64)
        values_t = np.empty(nnz, dtype=np.float64)
        cursor = row_ptr_t[:-1].copy()

        for i in range(self.n_rows):
            row_start = int(self.row_ptr[i])
            row_end = int(self.row_ptr[i + 1])
            for k in range(row_start, row_end):
                col = int(self.col_idx[k])
                pos = int(cursor[col])
                col_idx_t[pos] = i
                values_t[pos] = self.values[k]
                cursor[col] = pos + 1

        return CSRMatrix(n_rows_t, n_cols_t, row_ptr_t, col_idx_t, values_t)

    def to_dense(self, max_cells=4_000_000):
        """Ma trận Dense, CHỈ dùng để hiển thị hoặc đối chiếu ở quy mô nhỏ.

        Từ chối ma trận lớn hơn max_cells ô để tránh tràn RAM khi gọi nhầm.
        """
        if self.n_rows * self.n_cols > max_cells:
            raise ValueError(f"shape {self.shape} is too large for to_dense()")
        dense = np.zeros(self.shape)
        rows = np.repeat(np.arange(self.n_rows), np.diff(self.row_ptr))  # hàng của từng phần tử
        dense[rows, self.col_idx] = self.values
        return dense

    def __eq__(self, other):
        """Bằng nhau khi cùng kích thước và cùng ba mảng CSR."""
        if not isinstance(other, CSRMatrix):
            return NotImplemented
        return self.shape == other.shape and all(
            np.array_equal(a, b)
            for a, b in [(self.row_ptr, other.row_ptr),
                         (self.col_idx, other.col_idx),
                         (self.values, other.values)])

    __hash__ = None  # so sánh theo giá trị nên không dùng làm key của dict/set

    def __repr__(self):
        return f"CSRMatrix(shape={self.shape}, nnz={self.nnz})"

    def _check_invariants(self):
        """Kiểm tra 7 điều kiện CSR (Primer mục 3.3); sai thì raise ValueError."""
        ptr, col, val = self.row_ptr, self.col_idx, self.values
        nnz = len(val)
        _require(len(ptr) == self.n_rows + 1, "len(row_ptr) must equal n_rows + 1")
        _require(len(col) == nnz, "col_idx and values must have the same length")
        _require(ptr[0] == 0 and ptr[-1] == nnz, "row_ptr must start at 0 and end at nnz")
        _require(np.all(ptr[:-1] <= ptr[1:]), "row_ptr must be non-decreasing")
        _require(np.all(np.isfinite(val) & (val != 0)), "values must be finite and non-zero")
        _require(np.all((col >= 0) & (col < self.n_cols)), "column index out of range")

        # Cột tăng nghiêm ngặt trong từng hàng: so từng cặp phần tử liền nhau,
        # bỏ qua cặp mà phần tử sau mở đầu một hàng mới (sang hàng thì cột được giảm).
        opens_row = np.zeros(nnz + 1, dtype=bool)
        opens_row[ptr] = True
        _require(np.all((col[1:] > col[:-1]) | opens_row[1:nnz]),
                 "columns must strictly increase within each row")


def _frozen_array(data, dtype, name):
    """Copy data thành mảng 1 chiều kiểu dtype, rồi khoá ghi.

    Kiểm tra số chiều và kiểu dữ liệu trước khi ép kiểu để chặn bool, chuỗi số,
    số phức, mảng object và số nguyên uint64 tràn int64.
    """
    is_ndarray = isinstance(data, np.ndarray)
    raw = np.asarray(data)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not is_ndarray and contains_bool(data):
        raise ValueError(f"{name} must not contain bool values")

    if dtype is np.int64:
        if (is_ndarray or raw.size > 0) and raw.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integers")
        if raw.dtype.kind == "u" and raw.size > 0 and np.any(raw > _INT64_MAX):
            raise ValueError(f"{name} contains integer outside int64 range")
    else:
        if (is_ndarray or raw.size > 0) and raw.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain real numbers")

    array = np.array(raw, dtype=dtype)
    array.flags.writeable = False
    return array


def _require(condition, message):
    if not condition:
        raise ValueError(message)
