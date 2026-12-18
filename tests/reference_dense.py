from __future__ import annotations

import operator
from typing import Iterable

import numpy as np

RTOL: float = 1e-9
ATOL: float = 1e-12


"""=============== Các hàm CHECK ==============="""
"""Kiểm tra một kích thước ma trận: phải là số nguyên > 0, ngược lại ValueError."""
def _check_dimension(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, received {value!r}")
    try:
        as_int = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, received {value!r}") from exc
    if as_int <= 0:
        raise ValueError(f"{name} must be > 0, received {as_int}")
    return as_int


"""Kiểm tra số index 0 <= value < bound, ngược lại IndexError."""
def _check_index(name: str, value: object, bound: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise IndexError(f"{name} must be an integer, received {value!r}")
    try:
        as_int = operator.index(value)
    except TypeError as exc:
        raise IndexError(f"{name} must be an integer, received {value!r}") from exc
    if as_int < 0 or as_int >= bound:
        raise IndexError(f"{name}={as_int} is out of bounds [0, {bound})")
    return as_int


"""Ép value về float và bảo đảm finite, ngược lại ValueError."""
def _to_finite_float(value: object, where: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{where}: value {value!r} is not a valid real number")
    try:
        as_float = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{where}: value {value!r} is not a valid real number") from exc
    if not np.isfinite(as_float):
        raise ValueError(f"{where}: value is not finite ({as_float!r})")
    return as_float



"""=============== DenseReference ==============="""
class DenseReference:
    def __init__(self, matrix: np.ndarray) -> None:
        try:
            data = np.array(matrix, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Can not convert to float64: {exc}") from exc
        if data.ndim != 2:
            raise ValueError(f"matrix must be a 2D array, received ndim={data.ndim}")
        n_rows, n_cols = data.shape
        if n_rows <= 0 or n_cols <= 0:
            raise ValueError(f"Dimensions must be positive, received {n_rows} x {n_cols}")
        if not np.all(np.isfinite(data)):
            raise ValueError("matrix contains non-finite values (NaN / inf / -inf)")
        data = data + 0.0
        self._data: np.ndarray = data


    """ Tạo ma trận từ danh sách các bộ ba COO (row, col, value) """
    @classmethod
    def from_coo(
        cls,
        n_rows: int,
        n_cols: int,
        entries: list[tuple[int, int, float]],
    ) -> "DenseReference":
        rows = _check_dimension("n_rows", n_rows)
        cols = _check_dimension("n_cols", n_cols)
        data = np.zeros((rows, cols), dtype=np.float64)

        for position, entry in enumerate(entries):
            try:
                row, col, value = entry
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"entries[{position}] must be a triple (row, col, value), received {entry!r}"
                ) from exc
            if isinstance(row, (bool, np.bool_)) or isinstance(col, (bool, np.bool_)):
                raise ValueError(
                    f"entries[{position}]: coordinates must be integers, received ({row!r}, {col!r})"
                )
            try:
                row_i = operator.index(row)
                col_i = operator.index(col)
            except TypeError as exc:
                raise ValueError(
                    f"entries[{position}]: coordinates must be integers, received ({row!r}, {col!r})"
                ) from exc
            if row_i < 0 or row_i >= rows:
                raise IndexError(f"entries[{position}]: row={row_i} outside [0, {rows})")
            if col_i < 0 or col_i >= cols:
                raise IndexError(f"entries[{position}]: col={col_i} outside [0, {cols})")
            value_f = _to_finite_float(value, f"entries[{position}]")
            with np.errstate(over="ignore"):
                data[row_i, col_i] += value_f

        return cls(data)


    """ ===== Các hàm LẤY ATTRIBUTE của matrix ====="""
    @property
    def data(self) -> np.ndarray:
        return self._data.copy()

    @property
    def shape(self) -> tuple[int, int]:
        """(n_rows, n_cols)."""
        return (int(self._data.shape[0]), int(self._data.shape[1]))

    @property
    def n_rows(self) -> int:
        return int(self._data.shape[0])

    @property
    def n_cols(self) -> int:
        return int(self._data.shape[1])


    """ Trả về SỐ PHẦN TỬ KHÁC 0 của matrix (number of non-zero elements) """
    @property
    def nnz(self) -> int:
        return int(np.count_nonzero(self._data))


    """ Hàm lấy VALUE tại vị trí (i, j) của matrix """
    def get(self, i: int, j: int) -> float:
        row = _check_index("i", i, self.n_rows)
        col = _check_index("j", j, self.n_cols)
        return float(self._data[row, col])


    """ ========== Các THUẬT TOÁN =========="""
    """ Hàm tính TỔNG các phần tử của HÀNG i """
    def row_sum(self, i: int) -> float:
        row = _check_index("i", i, self.n_rows)
        return float(self._data[row].sum())


    """ Hàm NHÂN matrix vs vector """
    def matvec(self, x: list[float] | np.ndarray) -> np.ndarray:
        try:
            vector = np.asarray(x, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"x can not be converted to a 1D array of float64: {exc}") from exc
        if vector.ndim != 1:
            raise ValueError(f"x m must be a 1D array, received ndim={vector.ndim}")
        if vector.shape[0] != self.n_cols:
            raise ValueError(
                f"Length of x = {vector.shape[0]} is different from n_cols = {self.n_cols}"
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError("x contains non-finite values (NaN / inf / -inf)")
        result = self._data @ vector
        return np.asarray(result, dtype=np.float64).reshape(self.n_rows)


    """ TRANPOSE matrix """
    def transpose(self) -> "DenseReference":
        return DenseReference(self._data.T.copy())
    

    """ Hàm chuyển sang CSR """
    def to_csr_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mask = self._data != 0.0
        counts_per_row = mask.sum(axis=1).astype(np.int64)
        row_ptr = np.zeros(self.n_rows + 1, dtype=np.int64)
        np.cumsum(counts_per_row, out=row_ptr[1:])
        _, cols = np.nonzero(mask)
        col_idx = cols.astype(np.int64)
        values = self._data[mask].astype(np.float64)
        return row_ptr, col_idx, values

    def to_array(self) -> np.ndarray:
        """Bản sao mảng dense 2D (float64)."""
        return self._data.copy()


    """ So sánh hai matrix bằng toán tử == """
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DenseReference):
            return NotImplemented
        return self.shape == other.shape and bool(np.array_equal(self._data, other._data))

    __hash__ = None

    def allclose(self, other: "DenseReference", rtol: float = RTOL, atol: float = ATOL) -> bool:
        return self.shape == other.shape and bool(
            np.allclose(self._data, other._data, rtol=rtol, atol=atol)
        )

    def __repr__(self) -> str:
        return f"DenseReference(shape={self.shape}, nnz={self.nnz})"


"""=============== Tạo RANDOM DATA để TEST ==============="""
''' Tạo COO ngẫu nhiên không trùng '''
def random_entries(
    n_rows: int,
    n_cols: int,
    density: float,
    seed: int,
) -> list[tuple[int, int, float]]:
    if not 0.0 < density <= 1.0:
        raise ValueError(f"Density must be in (0, 1], received {density}")
    rng = np.random.default_rng(seed)
    total = n_rows * n_cols
    k = min(total, max(1, int(round(density * total))))
    flat_positions = rng.choice(total, size=k, replace=False)
    magnitudes = rng.uniform(0.5, 10.0, size=k)
    signs = rng.choice(np.array([-1.0, 1.0]), size=k)
    entries: list[tuple[int, int, float]] = []
    for pos, mag, sign in zip(flat_positions, magnitudes, signs):
        entries.append((int(pos // n_cols), int(pos % n_cols), float(mag * sign)))
    return entries


''' Tạo COO ngẫu nhiên có thể trùng '''
def random_entries_with_duplicates(
    n_rows: int,
    n_cols: int,
    n_entries: int,
    seed: int,
) -> list[tuple[int, int, float]]:
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, n_rows, size=n_entries)
    cols = rng.integers(0, n_cols, size=n_entries)
    raw = rng.integers(-3, 4, size=n_entries)
    raw = np.where(raw == 0, 1, raw)
    return [(int(r), int(c), float(v)) for r, c, v in zip(rows, cols, raw)]


''' Chuyển danh sách các bộ ba COO (row, col, value) thành dict {(row, col): value} '''
def entries_to_dict(entries: Iterable[tuple[int, int, float]]) -> dict[tuple[int, int], float]:
    merged: dict[tuple[int, int], float] = {}
    for row, col, value in entries:
        merged[(row, col)] = merged.get((row, col), 0.0) + float(value)
    return {key: val for key, val in merged.items() if val != 0.0}