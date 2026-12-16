"""Input reader / COO parser.

Đọc sparse matrix từ file text và trả về dạng COO (Coordinate Format).

Định dạng file (CSV, 0-based indexing):

    n_rows,n_cols      <- dòng header
    row,col,value      <- mỗi dòng tiếp theo là một COO entry
    ...

Parser CHỈ đọc và kiểm tra dữ liệu. Parser KHÔNG sắp xếp, KHÔNG gộp
duplicate, KHÔNG xóa entry có value = 0 (việc đó thuộc from_coo() của TV4).

Lỗi:
    ValueError  - sai định dạng (header, số trường, không phải số, NaN/inf, ...)
    IndexError  - row/col nằm ngoài phạm vi ma trận (kể cả index âm)
    Mọi thông báo lỗi đều có số dòng trong file.
"""

import math
from dataclasses import dataclass


@dataclass
class COOData:
    n_rows: int
    n_cols: int
    entries: list  # list các tuple (row, col, value), đúng thứ tự trong file


def _parse_int(text, name, line_no):
    text = text.strip()
    try:
        if "_" in text:  # int("1_0") == 10 trong Python, không chấp nhận
            raise ValueError
        return int(text)
    except ValueError:
        raise ValueError(
            f"Line {line_no}: {name} must be an integer, got {text!r}"
        ) from None


def _parse_value(text, line_no):
    text = text.strip()
    try:
        if "_" in text:
            raise ValueError
        value = float(text)
    except ValueError:
        raise ValueError(
            f"Line {line_no}: value must be a number, got {text!r}"
        ) from None
    if not math.isfinite(value):  # loại NaN, inf, -inf
        raise ValueError(
            f"Line {line_no}: value must be finite (not NaN/inf), got {text!r}"
        )
    return value


def read_coo(path):
    """Đọc file COO và trả về COOData(n_rows, n_cols, entries)."""
    n_rows = None
    n_cols = None
    entries = []

    # Duyệt file tuần tự từng dòng -> không nạp cả file vào bộ nhớ.
    # utf-8-sig: bỏ BOM nếu file được lưu từ Excel/Notepad.
    with open(path, "r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:  # bỏ qua dòng trống (vd: xuống dòng cuối file)
                continue
            fields = line.split(",")

            if n_rows is None:  # dòng có nội dung đầu tiên = header
                if len(fields) != 2:
                    raise ValueError(
                        f"Line {line_no}: header must be 'n_rows,n_cols' "
                        f"(2 fields), got {len(fields)} field(s)"
                    )
                n_rows = _parse_int(fields[0], "n_rows", line_no)
                n_cols = _parse_int(fields[1], "n_cols", line_no)
                if n_rows < 0 or n_cols < 0:
                    raise ValueError(
                        f"Line {line_no}: dimensions must be non-negative, "
                        f"got {n_rows},{n_cols}"
                    )
                continue

            if len(fields) != 3:
                raise ValueError(
                    f"Line {line_no}: entry must be 'row,col,value' "
                    f"(3 fields), got {len(fields)} field(s)"
                )
            row = _parse_int(fields[0], "row index", line_no)
            col = _parse_int(fields[1], "col index", line_no)
            value = _parse_value(fields[2], line_no)
            if not 0 <= row < n_rows:
                raise IndexError(
                    f"Line {line_no}: row index {row} out of range [0, {n_rows - 1}]"
                )
            if not 0 <= col < n_cols:
                raise IndexError(
                    f"Line {line_no}: col index {col} out of range [0, {n_cols - 1}]"
                )
            entries.append((row, col, value))

    if n_rows is None:
        raise ValueError("File is empty: missing header 'n_rows,n_cols'")
    return COOData(n_rows, n_cols, entries)
