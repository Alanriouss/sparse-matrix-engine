"""Chuyển các bộ COO (row, col, value) thành ba mảng CSR đã chuẩn hoá."""
import math

import numpy as np

from ._validation import check_dimension, contains_bool

_EXACT_INT_LIMIT = 2**53  # float64 biểu diễn chính xác mọi số nguyên nhỏ hơn mốc này
_INT64_MAX = np.iinfo(np.int64).max


def coo_to_csr_arrays(n_rows, n_cols, entries):
    """Trả về (row_ptr, col_idx, values) từ các entry theo thứ tự bất kỳ.

    Quy tắc chuẩn hoá:
        - entry trùng tọa độ được cộng lại, theo đúng thứ tự trong input;
        - tổng bằng 0 thì bỏ;
        - hàng không có phần tử nào vẫn được giữ (hai mốc row_ptr bằng nhau).

    Lỗi:
        ValueError  kích thước < 1, entry sai dạng hoặc chứa bool/không phải số,
                    index không phải số nguyên hợp lệ, value NaN/inf, tổng bị tràn thành inf.
        IndexError  tọa độ nguyên nằm ngoài ma trận.

    Độ phức tạp: O(k log k) do bước sort, k là số entry; còn lại O(k + n_rows).
    """
    n_rows = check_dimension(n_rows, "n_rows")
    n_cols = check_dimension(n_cols, "n_cols")
    rows, cols, vals = _parse_entries(entries, n_rows, n_cols)

    sorted_rows, sorted_cols, sorted_vals = _sort_coo_entries(
        rows, cols, vals, n_rows, n_cols
    )
    out_rows, out_cols, out_vals = _aggregate_duplicates(
        sorted_rows, sorted_cols, sorted_vals
    )
    row_ptr = _build_row_ptr(n_rows, out_rows)

    return (row_ptr,
            np.array(out_cols, dtype=np.int64),
            np.array(out_vals, dtype=np.float64))


def _sort_coo_entries(rows, cols, vals, n_rows, n_cols):
    """Sort ổn định theo (row, col) và trả về ba list (rows, cols, vals).

    Dùng stable sort để giữ nguyên thứ tự xuất hiện của các entry trùng tọa độ.
    Khi n_rows * n_cols < 2**63, gộp hai khoá thành row * n_cols + col để
    không tràn int64; ngược lại dùng np.lexsort làm phương án dự phòng.
    """
    if n_rows * n_cols < 2**63:
        order = np.argsort(rows * n_cols + cols, kind="stable")
    else:
        order = np.lexsort((cols, rows))
    return rows[order].tolist(), cols[order].tolist(), vals[order].tolist()


def _aggregate_duplicates(rows, cols, vals):
    """Gộp các entry liền kề có cùng (row, col) và loại bỏ tọa độ có tổng bằng 0.

    Yêu cầu đầu vào đã được sort ổn định theo (row, col) để phép cộng diễn ra
    theo đúng thứ tự input. Trả về (out_rows, out_cols, out_vals).
    """
    out_rows, out_cols, out_vals = [], [], []
    n_entries = len(rows)
    idx = 0
    while idx < n_entries:
        row, col, total = rows[idx], cols[idx], vals[idx]
        idx += 1
        while idx < n_entries and rows[idx] == row and cols[idx] == col:
            total += vals[idx]
            idx += 1
        if not math.isfinite(total):
            raise ValueError(f"sum at ({row}, {col}) overflows to a non-finite value")
        if total != 0:
            out_rows.append(row)
            out_cols.append(col)
            out_vals.append(total)
    return out_rows, out_cols, out_vals


def _build_row_ptr(n_rows, rows):
    """Xây dựng mảng row_ptr (int64) bằng đếm phần tử mỗi hàng rồi prefix sum.

    Hàng rỗng có số đếm 0 nên hai mốc liên tiếp row_ptr[i] và row_ptr[i + 1] bằng nhau.
    """
    row_ptr = [0] * (n_rows + 1)
    for row in rows:
        row_ptr[row + 1] += 1
    for i in range(n_rows):
        row_ptr[i + 1] += row_ptr[i]
    return np.array(row_ptr, dtype=np.int64)


def _parse_entries(entries, n_rows, n_cols):
    """Tách entries thành ba mảng (rows, cols, vals) và kiểm tra từng giá trị.

    Nhận list hoặc tuple các bộ ba, generator, hoặc mảng NumPy shape (m, 3).
    """
    is_ndarray = isinstance(entries, np.ndarray)
    if not isinstance(entries, (list, tuple, np.ndarray)):
        entries = list(entries)
    try:
        arr = np.asarray(entries)
    except ValueError:  # các entry có độ dài khác nhau
        raise ValueError("every entry must be a (row, col, value) triple") from None
    if arr.shape == (0,):
        arr = arr.reshape(0, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("every entry must be a (row, col, value) triple")
    if not is_ndarray and arr.dtype.kind == "O":
        return _parse_object_entries(entries, n_rows, n_cols)
    if arr.dtype.kind not in "iuf":  # chặn bool, chuỗi, None, complex và object ndarray
        raise ValueError(f"entries must contain numbers only, got dtype {arr.dtype}")
    if not is_ndarray and _contains_bool(entries):
        # NumPy âm thầm đổi True thành 1 khi trộn với số khác, nên phải soi list gốc.
        raise ValueError("entries must not contain bool values")
    if (
        not is_ndarray
        and arr.dtype.kind == "f"
        and np.any(~np.isfinite(arr[:, :2]) | (np.abs(arr[:, :2]) >= _EXACT_INT_LIMIT))
    ):
        # Khi list trộn Python int >= 2^53 với float, np.asarray ép cả tọa độ sang float64
        # làm mất giá trị nguyên gốc; đọc lại entries gốc để giữ đúng kiểu và giá trị.
        return _parse_object_entries(entries, n_rows, n_cols)

    rows = _to_index(arr[:, 0], "row", n_rows)
    cols = _to_index(arr[:, 1], "col", n_cols)
    vals = arr[:, 2].astype(np.float64)

    bad_idx = _first((rows < 0) | (rows >= n_rows) | (cols < 0) | (cols >= n_cols))
    if bad_idx is not None:
        raise IndexError(
            f"entry #{bad_idx}: ({rows[bad_idx]}, {cols[bad_idx]}) is outside the {n_rows}x{n_cols} matrix")
    bad_idx = _first(~np.isfinite(vals))
    if bad_idx is not None:
        raise ValueError(f"entry #{bad_idx}: value must be finite, got {vals[bad_idx]}")
    return rows, cols, vals


def _parse_object_entries(entries, n_rows, n_cols):
    """Validate list/tuple khi NumPy suy ra dtype=object (ví dụ chứa Python int vượt 64-bit)."""
    rows_list, cols_list, vals_list = [], [], []
    for idx, (raw_row, raw_col, raw_val) in enumerate(entries):
        row = _parse_scalar_index(raw_row, idx, "row", n_rows)
        col = _parse_scalar_index(raw_col, idx, "col", n_cols)
        if isinstance(raw_val, (bool, np.bool_)) or not isinstance(
            raw_val, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"entry #{idx}: value must be a real number, got {raw_val!r}")
        try:
            val = float(raw_val)
        except OverflowError:
            raise ValueError(f"entry #{idx}: value must be finite, got {raw_val!r}") from None
        if not math.isfinite(val):
            raise ValueError(f"entry #{idx}: value must be finite, got {val}")
        rows_list.append(row)
        cols_list.append(col)
        vals_list.append(val)
    return (np.array(rows_list, dtype=np.int64),
            np.array(cols_list, dtype=np.int64),
            np.array(vals_list, dtype=np.float64))


def _parse_scalar_index(value, entry_idx, name, limit):
    """Kiểm tra một tọa độ đơn lẻ cho nhánh Python int lớn, giữ nguyên giá trị gốc khi báo lỗi."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("entries must not contain bool values")
    if isinstance(value, (int, np.integer)):
        idx_val = int(value)
        if idx_val < 0 or idx_val >= limit:
            raise IndexError(f"entry #{entry_idx}: {name} index {idx_val} is outside [0, {limit})")
        if idx_val > _INT64_MAX:
            raise ValueError(f"entry #{entry_idx}: {name} index {idx_val} exceeds int64 range")
        return idx_val
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval) or fval != round(fval) or abs(fval) >= _EXACT_INT_LIMIT:
            raise ValueError(f"entry #{entry_idx}: {name} index must be an integer, got {value}")
        idx_val = int(fval)
        if idx_val < 0 or idx_val >= limit:
            raise IndexError(f"entry #{entry_idx}: {name} index {idx_val} is outside [0, {limit})")
        return idx_val
    raise ValueError(f"entry #{entry_idx}: {name} index must be an integer, got {value!r}")


def _to_index(column, name, limit):
    """Đổi cột index sang int64.

    Nhận số nguyên, hoặc số thực có giá trị nguyên chính xác (ví dụ 2.0 khi đọc bằng
    np.loadtxt); từ chối 2.5, NaN, inf bằng ValueError. Với kiểu unsigned, kiểm tra
    vượt biên trước khi ép int64 để không bị tràn sang số âm.
    """
    if column.dtype.kind == "f":
        bad = ~np.isfinite(column) | (column != np.round(column))
        bad_idx = _first(bad | (np.abs(column) >= _EXACT_INT_LIMIT))
        if bad_idx is not None:
            raise ValueError(f"entry #{bad_idx}: {name} index must be an integer, got {column[bad_idx]}")
    elif column.dtype.kind == "u":
        if limit <= np.iinfo(column.dtype).max:
            bad_idx = _first(column >= limit)
            if bad_idx is not None:
                raise IndexError(
                    f"entry #{bad_idx}: {name} index {int(column[bad_idx])} is outside [0, {limit})"
                )
        bad_idx = _first(column > _INT64_MAX)
        if bad_idx is not None:
            raise ValueError(
                f"entry #{bad_idx}: {name} index {int(column[bad_idx])} exceeds int64 range"
            )
    return column.astype(np.int64)


def _contains_bool(entries):
    """True nếu có phần tử bool (kể cả np.bool_) trong list/tuple các bộ ba."""
    return any(contains_bool(entry) for entry in entries)


def _first(mask):
    """Vị trí True đầu tiên trong mask, hoặc None nếu không có."""
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None
