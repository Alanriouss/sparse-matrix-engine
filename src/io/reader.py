"""Đọc ma trận thưa từ file CSV, trả về dạng COO.

COO (Coordinate Format) là một xấp thẻ: mỗi phần tử một thẻ ghi (hàng, cột, giá trị).

File trông như sau, hàng và cột đếm từ 0:

    2,3         <- dòng đầu: ma trận có 2 hàng, 3 cột
    0,1,3       <- hàng 0, cột 1, giá trị 3
    1,0,2
    1,2,4

File này CHỈ đọc và kiểm tra. Nó không sắp xếp, không gộp thẻ trùng ô, không bỏ số 0:
các việc đó là của CSRMatrix.from_coo(). Tách như vậy để mỗi quy tắc chỉ nằm ở một nơi.

Lỗi trong file luôn báo kèm số dòng, để người dùng biết phải sửa ở đâu:
    ValueError   sai định dạng: thiếu trường, không phải số, NaN, vô cực...
    IndexError   hàng hoặc cột nằm ngoài ma trận (kể cả số âm)
"""
import math
from dataclasses import dataclass


@dataclass
class COOData:
    """Kết quả đọc file. @dataclass tự viết sẵn hàm __init__ cho ba thuộc tính này."""

    n_rows: int
    n_cols: int
    entries: list  # các bộ ba (hàng, cột, giá trị), đúng thứ tự trong file


def read_coo(path):
    """Đọc file CSV ở path, trả về COOData. Chi phí O(số dòng), cả thời gian lẫn bộ nhớ."""
    size = None    # (số hàng, số cột), chưa biết cho tới khi gặp dòng đầu
    entries = []

    # "utf-8-sig" bỏ giúp ký tự ẩn (BOM) mà Excel và Notepad hay chèn vào đầu file.
    with open(path, encoding="utf-8-sig") as file:
        # Lặp thẳng trên file thì mỗi lúc chỉ có một dòng chữ trong RAM, không nạp cả file.
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue  # dòng trống, thường là ở cuối file

            fields = line.split(",")
            if size is None:
                size = _parse_header(fields, line_no)
            else:
                entries.append(_parse_entry(fields, size, line_no))

    if size is None:
        raise ValueError("File is empty: missing header 'n_rows,n_cols'")
    n_rows, n_cols = size
    return COOData(n_rows, n_cols, entries)


def _parse_header(fields, line_no):
    """Dòng đầu "2,3" thành (2, 3)."""
    if len(fields) != 2:
        raise ValueError(
            f"Line {line_no}: header must be 'n_rows,n_cols' (2 fields), got {len(fields)} field(s)")
    n_rows = _parse_int(fields[0], "n_rows", line_no)
    n_cols = _parse_int(fields[1], "n_cols", line_no)
    if n_rows < 1 or n_cols < 1:
        raise ValueError(f"Line {line_no}: dimensions must be >= 1, got {n_rows},{n_cols}")
    return n_rows, n_cols


def _parse_entry(fields, size, line_no):
    """Dòng "0,1,3" thành bộ ba (0, 1, 3.0), sau khi chắc chắn nó nằm trong ma trận."""
    if len(fields) != 3:
        raise ValueError(
            f"Line {line_no}: entry must be 'row,col,value' (3 fields), got {len(fields)} field(s)")
    row = _parse_int(fields[0], "row index", line_no)
    col = _parse_int(fields[1], "col index", line_no)
    value = _parse_value(fields[2], line_no)

    n_rows, n_cols = size
    if not 0 <= row < n_rows:
        raise IndexError(f"Line {line_no}: row index {row} out of range [0, {n_rows - 1}]")
    if not 0 <= col < n_cols:
        raise IndexError(f"Line {line_no}: col index {col} out of range [0, {n_cols - 1}]")
    return row, col, value


def _parse_int(text, name, line_no):
    """Đổi chữ thành số nguyên. "1.0" và "1e3" bị từ chối, vì tọa độ phải là số nguyên."""
    text = text.strip()
    try:
        if "_" in text:  # Python hiểu "1_0" là 10, nhưng trong file dữ liệu thì đó là gõ nhầm
            raise ValueError
        return int(text)
    except ValueError:
        # "from None": giấu lỗi gốc của Python, người dùng chỉ cần thấy câu có số dòng.
        raise ValueError(f"Line {line_no}: {name} must be an integer, got {text!r}") from None


def _parse_value(text, line_no):
    """Đổi chữ thành số thực, và từ chối NaN với vô cực."""
    text = text.strip()
    try:
        if "_" in text:
            raise ValueError
        value = float(text)
    except ValueError:
        raise ValueError(f"Line {line_no}: value must be a number, got {text!r}") from None

    # float("nan") và float("inf") không hề báo lỗi, nên phải tự kiểm.
    # Để lọt một NaN thì tổng của cả hàng đó thành NaN.
    if not math.isfinite(value):
        raise ValueError(f"Line {line_no}: value must be finite (not NaN/inf), got {text!r}")
    return value
