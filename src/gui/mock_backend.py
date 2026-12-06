"""Mock backend cho GUI prototype (Week 1).

Module này KHÔNG phải CSR Core thật. Nó chỉ giả lập giao diện (interface)
mà GUI cần: get / row_sum / matvec / transpose trên ma trận mẫu của nhóm,
để GUI chạy độc lập trong Week 1.

Week 2: thay `MockCSR` bằng `CSRMatrix` thật của TV4/TV5 (xem README).
Module này không import tkinter nên có thể test bằng pytest.

Quy ước chung của nhóm:
  - 0-based indexing
  - get() ngoài phạm vi  -> IndexError
  - kích thước vector sai -> ValueError
  - phần tử không lưu     -> 0
"""

from __future__ import annotations

from dataclasses import dataclass, field

OPERATIONS = ("get", "row_sum", "matvec", "transpose")

# Ma trận mẫu dùng chung của cả nhóm (Week1_Task_Allocation, mục 4)
SAMPLE_N_ROWS = 3
SAMPLE_N_COLS = 4
SAMPLE_ENTRIES = [(0, 2, 5), (2, 0, 2), (2, 3, 7)]
SAMPLE_X = [1, 2, 3, 4]


class MockCSR:
    """CSR tối giản chỉ phục vụ GUI prototype."""

    def __init__(self, n_rows, n_cols, row_ptr, col_idx, values):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.row_ptr = list(row_ptr)
        self.col_idx = list(col_idx)
        self.values = [float(v) for v in values]

    # ---- khởi tạo ---------------------------------------------------------
    @classmethod
    def sample(cls) -> "MockCSR":
        """CSR mẫu, khớp 'CSR expected output' trong tài liệu phân công."""
        return cls(SAMPLE_N_ROWS, SAMPLE_N_COLS, [0, 1, 1, 3], [2, 0, 3], [5, 2, 7])

    # ---- thuộc tính -------------------------------------------------------
    @property
    def shape(self):
        return (self.n_rows, self.n_cols)

    @property
    def nnz(self):
        return len(self.values)

    # ---- các phép toán ----------------------------------------------------
    def get(self, i: int, j: int) -> float:
        self._check_row(i)
        self._check_col(j)
        for k in range(self.row_ptr[i], self.row_ptr[i + 1]):
            if self.col_idx[k] == j:
                return self.values[k]
        return 0.0

    def row_sum(self, i: int) -> float:
        self._check_row(i)
        return sum(self.values[self.row_ptr[i]:self.row_ptr[i + 1]])

    def matvec(self, x) -> list:
        if len(x) != self.n_cols:
            raise ValueError(
                f"Vector x có {len(x)} phần tử, nhưng ma trận có {self.n_cols} cột."
            )
        y = [0.0] * self.n_rows
        for i in range(self.n_rows):
            for k in range(self.row_ptr[i], self.row_ptr[i + 1]):
                y[i] += self.values[k] * x[self.col_idx[k]]
        return y

    def transpose(self) -> "MockCSR":
        # Đếm số phần tử mỗi cột -> row_ptr của ma trận chuyển vị
        counts = [0] * self.n_cols
        for c in self.col_idx:
            counts[c] += 1
        t_ptr = [0]
        for c in counts:
            t_ptr.append(t_ptr[-1] + c)
        nxt = t_ptr[:-1].copy()
        t_col = [0] * self.nnz
        t_val = [0.0] * self.nnz
        for i in range(self.n_rows):
            for k in range(self.row_ptr[i], self.row_ptr[i + 1]):
                pos = nxt[self.col_idx[k]]
                t_col[pos] = i
                t_val[pos] = self.values[k]
                nxt[self.col_idx[k]] += 1
        return MockCSR(self.n_cols, self.n_rows, t_ptr, t_col, t_val)

    # ---- phục vụ hiển thị -------------------------------------------------
    def to_dense(self) -> list:
        """Chỉ dùng để VẼ heatmap, không dùng cho tính toán."""
        dense = [[0.0] * self.n_cols for _ in range(self.n_rows)]
        for i in range(self.n_rows):
            for k in range(self.row_ptr[i], self.row_ptr[i + 1]):
                dense[i][self.col_idx[k]] = self.values[k]
        return dense

    # ---- kiểm tra chỉ số --------------------------------------------------
    def _check_row(self, i):
        if not 0 <= i < self.n_rows:
            raise IndexError(f"Row index {i} ngoài phạm vi [0, {self.n_rows - 1}].")

    def _check_col(self, j):
        if not 0 <= j < self.n_cols:
            raise IndexError(f"Col index {j} ngoài phạm vi [0, {self.n_cols - 1}].")


# --------------------------------------------------------------------------
# Parse input người dùng nhập trong GUI
# --------------------------------------------------------------------------
def parse_index(text: str, name: str) -> int:
    text = text.strip()
    if not text:
        raise ValueError(f"Chưa nhập {name}.")
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"{name} phải là số nguyên, nhận được: {text!r}.") from None


def parse_vector(text: str) -> list:
    tokens = text.replace(",", " ").replace(";", " ").split()
    if not tokens:
        raise ValueError("Chưa nhập vector x (ví dụ: 1, 2, 3, 4).")
    out = []
    for t in tokens:
        try:
            out.append(float(t))
        except ValueError:
            raise ValueError(f"Giá trị không hợp lệ trong vector x: {t!r}.") from None
    return out


def fmt(v: float) -> str:
    """5.0 -> '5', 2.5 -> '2.5'."""
    return f"{v:g}"


def fmt_list(values) -> str:
    return "[" + ", ".join(fmt(v) for v in values) + "]"


# --------------------------------------------------------------------------
# Chạy một operation và trả về dữ liệu cho GUI
# --------------------------------------------------------------------------
@dataclass
class OperationResult:
    text: str                                   # nội dung hiển thị ở khu vực kết quả
    matrix: MockCSR                             # ma trận sẽ vẽ heatmap
    title: str = ""                             # tiêu đề heatmap
    highlight_cells: list = field(default_factory=list)  # [(r, c), ...]
    highlight_row: int | None = None


def run_operation(matrix: MockCSR, op: str, i_text="", j_text="", x_text="") -> OperationResult:
    """Chạy operation. Raise IndexError / ValueError theo quy ước nhóm."""
    if op == "get":
        i = parse_index(i_text, "i")
        j = parse_index(j_text, "j")
        v = matrix.get(i, j)
        return OperationResult(
            text=f"get({i}, {j}) = {fmt(v)}",
            matrix=matrix,
            title=f"get({i}, {j})",
            highlight_cells=[(i, j)],
        )
    if op == "row_sum":
        i = parse_index(i_text, "i")
        s = matrix.row_sum(i)
        return OperationResult(
            text=f"row_sum({i}) = {fmt(s)}",
            matrix=matrix,
            title=f"row_sum({i})",
            highlight_row=i,
        )
    if op == "matvec":
        x = parse_vector(x_text)
        y = matrix.matvec(x)
        return OperationResult(
            text=f"x  = {fmt_list(x)}\nAx = {fmt_list(y)}",
            matrix=matrix,
            title="matvec(x): ma trận A",
        )
    if op == "transpose":
        t = matrix.transpose()
        r, c = t.shape
        return OperationResult(
            text=(
                f"transpose() -> ma trận {r} x {c}, nnz = {t.nnz}\n"
                f"row_ptr = {t.row_ptr}\n"
                f"col_idx = {t.col_idx}\n"
                f"values  = {fmt_list(t.values)}"
            ),
            matrix=t,
            title="transpose(): Aᵀ",
        )
    raise ValueError(f"Operation không hỗ trợ: {op!r}.")
