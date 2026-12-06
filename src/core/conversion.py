"""Chuyển các bộ COO (row, col, value) thành ba mảng CSR đã chuẩn hoá."""
import numpy as np

from ._validation import COOIndexError, check_dimension

_EXACT_INT_LIMIT = 2**53  # float64 biểu diễn chính xác mọi số nguyên nhỏ hơn mốc này


def coo_to_csr_arrays(n_rows, n_cols, entries):
    """Trả về (row_ptr, col_idx, values) từ các entry theo thứ tự bất kỳ.

    Quy tắc chuẩn hoá:
        - entry trùng tọa độ được cộng lại, theo đúng thứ tự trong input;
        - tổng bằng 0 thì bỏ;
        - hàng không có phần tử nào vẫn được giữ (hai mốc row_ptr bằng nhau).

    Lỗi:
        ValueError     kích thước < 1, entry sai dạng, index không nguyên,
                       value NaN/inf, tổng bị tràn thành inf.
        COOIndexError  tọa độ nằm ngoài ma trận.

    Độ phức tạp: O(m log m) do bước sort, m là số entry; còn lại O(m + n_rows).
    """
    n_rows = check_dimension(n_rows, "n_rows")
    n_cols = check_dimension(n_cols, "n_cols")
    rows, cols, vals = _parse_entries(entries, n_rows, n_cols)

    # 1. Sort ổn định theo (row, col). Gộp hai khoá thành một số nguyên vì sort
    #    một mảng nhanh hơn lexsort hai mảng khoảng 20 lần. "Ổn định" giữ các
    #    entry trùng theo thứ tự input. Khoá chỉ tràn int64 khi ma trận >= 2^63 ô.
    if n_rows * n_cols < 2**63:
        order = np.argsort(rows * n_cols + cols, kind="stable")
    else:
        order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]

    # 2. Gom nhóm: mỗi nhóm là một đoạn liền nhau có cùng (row, col).
    is_first = np.ones(len(rows), dtype=bool)
    is_first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    group = np.cumsum(is_first) - 1          # số thứ tự nhóm của từng entry
    rows, cols = rows[is_first], cols[is_first]

    # 3. Cộng từng nhóm. bincount cộng tuần tự theo thứ tự mảng, nên kết quả
    #    giống hệt cộng dồn bằng tay (np.add.reduceat có thể lệch ở bit cuối).
    sums = np.bincount(group, weights=vals, minlength=len(rows))
    k = _first(~np.isfinite(sums))
    if k is not None:
        raise ValueError(f"sum at ({rows[k]}, {cols[k]}) overflows to a non-finite value")

    # 4. Bỏ tổng bằng 0, đếm phần tử mỗi hàng rồi cộng dồn thành row_ptr.
    keep = sums != 0
    rows, cols, sums = rows[keep], cols[keep], sums[keep]
    row_ptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n_rows), out=row_ptr[1:])
    return row_ptr, cols, sums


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
    if arr.dtype.kind not in "biuf":  # chặn chuỗi, None và object
        raise ValueError(f"entries must contain numbers only, got dtype {arr.dtype}")

    rows = _to_index(arr[:, 0], "row")
    cols = _to_index(arr[:, 1], "col")
    vals = arr[:, 2].astype(np.float64)

    k = _first((rows < 0) | (rows >= n_rows) | (cols < 0) | (cols >= n_cols))
    if k is not None:
        raise COOIndexError(
            f"entry #{k}: ({rows[k]}, {cols[k]}) is outside the {n_rows}x{n_cols} matrix")
    k = _first(~np.isfinite(vals))
    if k is not None:
        raise ValueError(f"entry #{k}: value must be finite, got {vals[k]}")
    return rows, cols, vals


def _to_index(column, name):
    """Đổi cột index sang int64. Nhận số nguyên, hoặc số thực có giá trị nguyên
    (ví dụ 2.0 khi đọc file bằng np.loadtxt); từ chối 2.5, NaN, inf."""
    if column.dtype.kind == "f":
        bad = ~np.isfinite(column) | (column != np.round(column))
        k = _first(bad | (np.abs(column) >= _EXACT_INT_LIMIT))
        if k is not None:
            raise ValueError(f"entry #{k}: {name} must be an integer, got {column[k]}")
    return column.astype(np.int64)


def _first(mask):
    """Vị trí True đầu tiên trong mask, hoặc None nếu không có."""
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None
