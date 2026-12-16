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
import numpy as np

from ._validation import check_dimension, check_index
from .conversion import coo_to_csr_arrays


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
            total += self.values[k]
        return float(total)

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

    Mảng index phải là số nguyên thật: ép [1.5] sang int64 sẽ âm thầm thành
    [1], nên ta báo lỗi thay vì để dữ liệu sai lọt qua.
    """
    raw = np.asarray(data)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if dtype is np.int64 and raw.size and raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    array = np.array(raw, dtype=dtype)
    array.flags.writeable = False
    return array


def _require(condition, message):
    if not condition:
        raise ValueError(message)
