"""Chuyển các bộ COO (row, col, value) thành ba mảng CSR đã chuẩn hoá."""
import math

import numpy as np

from ._validation import check_dimension

_EXACT_INT_LIMIT = 2**53  # float64 biểu diễn chính xác mọi số nguyên nhỏ hơn mốc này


def coo_to_csr_arrays(n_rows, n_cols, entries):
    """Trả về (row_ptr, col_idx, values) từ các entry theo thứ tự bất kỳ.

    Quy tắc chuẩn hoá:
        - entry trùng tọa độ được cộng lại, theo đúng thứ tự trong input;
        - tổng bằng 0 thì bỏ;
        - hàng không có phần tử nào vẫn được giữ (hai mốc row_ptr bằng nhau).

    Lỗi:
        ValueError  kích thước < 1, entry sai dạng hoặc chứa bool/không phải số,
                    value NaN/inf, tổng bị tràn thành inf.
        IndexError  index sai: nằm ngoài ma trận hoặc không phải số nguyên.

    Độ phức tạp: O(m log m) do bước sort, m là số entry; còn lại O(m + n_rows).
    """
    n_rows = check_dimension(n_rows, "n_rows")
    n_cols = check_dimension(n_cols, "n_cols")
    rows, cols, vals = _parse_entries(entries, n_rows, n_cols)

    # 1. Sort ổn định theo (row, col). Dùng np.argsort có sẵn vì nhanh hơn hẳn
    #    counting sort tự viết bằng Python (1 triệu entry: 0,01 giây so với 1,1 giây).
    #    Gộp hai khoá thành một số nguyên; "ổn định" giữ các entry trùng tọa độ theo
    #    thứ tự input. Khoá chỉ tràn int64 khi ma trận có từ 2^63 ô trở lên.
    if n_rows * n_cols < 2**63:
        order = np.argsort(rows * n_cols + cols, kind="stable")
    else:
        order = np.lexsort((cols, rows))
    rows = rows[order].tolist()
    cols = cols[order].tolist()
    vals = vals[order].tolist()

    # 2. Gộp entry trùng. Sau khi sort, các entry cùng tọa độ nằm liền nhau:
    #    quét một lượt, cộng dồn từng nhóm theo đúng thứ tự input (khớp từng bit
    #    với cách cộng dồn của Dense tham chiếu).
    out_rows, out_cols, out_vals = [], [], []
    m, k = len(rows), 0
    while k < m:
        r, c, total = rows[k], cols[k], vals[k]
        k += 1
        while k < m and rows[k] == r and cols[k] == c:
            total += vals[k]
            k += 1
        if not math.isfinite(total):
            raise ValueError(f"sum at ({r}, {c}) overflows to a non-finite value")
        if total != 0:  # tổng bằng 0 thì không lưu
            out_rows.append(r)
            out_cols.append(c)
            out_vals.append(total)

    # 3. Prefix sum: đếm số phần tử mỗi hàng, rồi cộng dồn thành row_ptr.
    #    Hàng rỗng có số đếm 0, nên hai mốc liên tiếp bằng nhau.
    row_ptr = [0] * (n_rows + 1)
    for r in out_rows:
        row_ptr[r + 1] += 1
    for i in range(n_rows):
        row_ptr[i + 1] += row_ptr[i]

    return (np.array(row_ptr, dtype=np.int64),
            np.array(out_cols, dtype=np.int64),
            np.array(out_vals, dtype=np.float64))


def _parse_entries(entries, n_rows, n_cols):
    """Tách entries thành ba mảng (rows, cols, vals) và kiểm tra từng giá trị.

    Nhận list hoặc tuple các bộ ba, generator, hoặc mảng NumPy shape (m, 3).
    """
    if not isinstance(entries, (list, tuple, np.ndarray)):
        entries = list(entries)
    try:
        arr = np.asarray(entries)
    except ValueError:  # các entry có độ dài khác nhau
        raise ValueError("every entry must be a (row, col, value) triple") from None
    if arr.size == 0:
        arr = arr.reshape(0, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("every entry must be a (row, col, value) triple")
    if arr.dtype.kind not in "iuf":  # chặn bool, chuỗi, None và object
        raise ValueError(f"entries must contain numbers only, got dtype {arr.dtype}")
    if not isinstance(entries, np.ndarray) and _contains_bool(entries):
        # NumPy âm thầm đổi True thành 1 khi trộn với số khác, nên phải soi list gốc.
        raise ValueError("entries must not contain bool values")

    rows = _to_index(arr[:, 0], "row")
    cols = _to_index(arr[:, 1], "col")
    vals = arr[:, 2].astype(np.float64)

    k = _first((rows < 0) | (rows >= n_rows) | (cols < 0) | (cols >= n_cols))
    if k is not None:
        raise IndexError(
            f"entry #{k}: ({rows[k]}, {cols[k]}) is outside the {n_rows}x{n_cols} matrix")
    k = _first(~np.isfinite(vals))
    if k is not None:
        raise ValueError(f"entry #{k}: value must be finite, got {vals[k]}")
    return rows, cols, vals


def _to_index(column, name):
    """Đổi cột index sang int64. Nhận số nguyên, hoặc số thực có giá trị nguyên
    (ví dụ 2.0 khi đọc file bằng np.loadtxt); từ chối 2.5, NaN, inf bằng IndexError."""
    if column.dtype.kind == "f":
        bad = ~np.isfinite(column) | (column != np.round(column))
        k = _first(bad | (np.abs(column) >= _EXACT_INT_LIMIT))
        if k is not None:
            raise IndexError(f"entry #{k}: {name} index must be an integer, got {column[k]}")
    return column.astype(np.int64)


def _contains_bool(entries):
    """True nếu có phần tử bool (kể cả np.bool_) trong list/tuple các bộ ba."""
    kinds = {type(x) for entry in entries for x in entry}
    return any(issubclass(kind, (bool, np.bool_)) for kind in kinds)


def _first(mask):
    """Vị trí True đầu tiên trong mask, hoặc None nếu không có."""
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None
