"""Unit tests cho src/io/reader.py (TV3).

Chạy từ thư mục gốc repo:  pytest tests/test_reader.py -v
"""

from pathlib import Path

import pytest

from src.io.reader import COOData, read_coo

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "sample"
INVALID_DIR = SAMPLE_DIR / "invalid"


def write(tmp_path, text):
    """Ghi `text` ra file tạm và trả về đường dẫn."""
    p = tmp_path / "m.csv"
    p.write_text(text)
    return p


# ---------------------------------------------------------------- 4. Testing
# Mỗi test dưới đây ứng với một dòng trong bảng "Yêu cầu kiểm thử" của đề.

def test_valid_input(tmp_path):
    data = read_coo(write(tmp_path, "3,4\n0,2,5\n2,0,2\n2,3,7\n"))
    assert isinstance(data, COOData)
    assert (data.n_rows, data.n_cols) == (3, 4)
    assert data.entries == [(0, 2, 5), (2, 0, 2), (2, 3, 7)]


def test_empty_matrix(tmp_path):
    data = read_coo(write(tmp_path, "6,7\n"))
    assert (data.n_rows, data.n_cols) == (6, 7)
    assert data.entries == []


def test_single_entry(tmp_path):
    data = read_coo(write(tmp_path, "2,3\n1,2,7.25\n"))
    assert data.entries == [(1, 2, 7.25)]


def test_unordered_entries_keep_order(tmp_path):
    data = read_coo(write(tmp_path, "5,5\n4,4,1\n0,0,2\n2,3,3\n0,1,4\n"))
    assert data.entries == [(4, 4, 1), (0, 0, 2), (2, 3, 3), (0, 1, 4)]


def test_duplicate_coordinates_kept(tmp_path):
    data = read_coo(write(tmp_path, "3,3\n1,1,5\n1,1,4\n1,1,-9\n"))
    assert data.entries == [(1, 1, 5), (1, 1, 4), (1, 1, -9)]  # không gộp


def test_explicit_zero_kept(tmp_path):
    data = read_coo(write(tmp_path, "3,3\n1,0,0\n2,2,0.0\n"))
    assert data.entries == [(1, 0, 0), (2, 2, 0)]  # không xóa


def test_negative_index_raises(tmp_path):
    with pytest.raises(IndexError):
        read_coo(write(tmp_path, "3,3\n-1,0,5\n"))
    with pytest.raises(IndexError):
        read_coo(write(tmp_path, "3,3\n0,-2,5\n"))


def test_index_out_of_range_raises(tmp_path):
    with pytest.raises(IndexError):
        read_coo(write(tmp_path, "3,4\n3,0,5\n"))  # row == n_rows
    with pytest.raises(IndexError):
        read_coo(write(tmp_path, "3,4\n0,4,5\n"))  # col == n_cols


@pytest.mark.parametrize(
    "header",
    ["0,4", "3,0", "0,0", "3.5,4", "a,4", "3,", ",4", "-3,4", "3,-4", "1_0,4"],
)
def test_invalid_dimensions_raise(tmp_path, header):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, header + "\n"))


@pytest.mark.parametrize("value", ["abc", "", "1.2.3", "5x", "1_0"])
def test_non_numeric_value_raises(tmp_path, value):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, f"3,3\n0,0,{value}\n"))


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-inf", "Infinity", "-Infinity"])
def test_nan_and_infinity_raise(tmp_path, value):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, f"3,3\n0,0,{value}\n"))


@pytest.mark.parametrize("entry", ["0,0", "0", "0,0,5,9", "0,0,5,"])
def test_wrong_number_of_fields_raises(tmp_path, entry):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, f"3,3\n{entry}\n"))


@pytest.mark.parametrize("text", [
    "",               # file rỗng, không có header
    "\n\n",           # chỉ có dòng trống
    "3\n",            # header thiếu 1 trường
    "3,4,5\n",        # header thừa trường (giống entry)
    "rows,cols\n",    # header là chữ
])
def test_missing_or_bad_header_raises(tmp_path, text):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, text))


# ------------------------------------------------------- Thông báo lỗi + dòng

def test_error_message_contains_line_number(tmp_path):
    # lỗi nằm ở dòng 4 của file
    with pytest.raises(ValueError, match=r"Line 4"):
        read_coo(write(tmp_path, "3,3\n0,0,1\n1,1,2\n2,2,abc\n"))
    with pytest.raises(IndexError, match=r"Line 3"):
        read_coo(write(tmp_path, "3,3\n0,0,1\n9,1,2\n"))
    with pytest.raises(ValueError, match=r"Line 1"):
        read_coo(write(tmp_path, "3;3\n"))


def test_line_number_counts_blank_lines(tmp_path):
    with pytest.raises(ValueError, match=r"Line 5"):
        read_coo(write(tmp_path, "3,3\n\n0,0,1\n\n1,1,x\n"))


# ----------------------------------------------------------- Định dạng phụ

def test_whitespace_blank_lines_and_crlf(tmp_path):
    p = tmp_path / "m.csv"
    p.write_bytes(b"3,4\r\n 0 , 2 , 5 \r\n\r\n2,0,2\r\n")
    assert read_coo(p).entries == [(0, 2, 5), (2, 0, 2)]


def test_values_are_floats(tmp_path):
    data = read_coo(write(tmp_path, "2,2\n0,0,3\n1,1,-1.5\n"))
    assert all(isinstance(v, float) for _, _, v in data.entries)


def test_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_coo(tmp_path / "khong_ton_tai.csv")


def test_large_file(tmp_path):
    n = 200_000
    lines = ["1000,1000"] + [f"{i % 1000},{(i * 7) % 1000},{i}" for i in range(n)]
    data = read_coo(write(tmp_path, "\n".join(lines) + "\n"))
    assert len(data.entries) == n
    assert data.entries[0] == (0, 0, 0)
    assert data.entries[-1] == ((n - 1) % 1000, ((n - 1) * 7) % 1000, n - 1)


# ----------------------------------------- Đường dẫn + nội dung file sample

def test_sample_paths_match_repo_structure():
    """Các file sample dùng trong test phải tồn tại đúng chỗ trong repo."""
    assert SAMPLE_DIR.is_dir()
    assert INVALID_DIR.is_dir()
    for name in ["sample_matrix.csv", "empty_matrix.csv", "single_entry.csv",
                 "special_cases.csv", "team_matrix.csv"]:
        assert (SAMPLE_DIR / name).is_file(), name


def test_sample_matrix():
    data = read_coo(SAMPLE_DIR / "sample_matrix.csv")
    assert (data.n_rows, data.n_cols) == (5, 6)
    assert data.entries == [(3, 4, 9), (0, 1, 3.5), (4, 0, -2), (1, 5, 6), (3, 0, 1)]


def test_sample_empty_matrix():
    data = read_coo(SAMPLE_DIR / "empty_matrix.csv")
    assert (data.n_rows, data.n_cols, data.entries) == (4, 4, [])


def test_sample_single_entry():
    data = read_coo(SAMPLE_DIR / "single_entry.csv")
    assert (data.n_rows, data.n_cols, data.entries) == (2, 3, [(1, 2, 7.25)])


def test_sample_special_cases_unchanged():
    # đúng ví dụ ở mục 2.3 của đề: không sort / gộp / xóa zero
    data = read_coo(SAMPLE_DIR / "special_cases.csv")
    assert data.entries == [(2, 1, 5), (0, 2, 3), (2, 1, 4), (1, 0, 0)]


def test_sample_team_matrix():
    # ma trận dùng chung của nhóm (mục 4 file Week 1)
    data = read_coo(SAMPLE_DIR / "team_matrix.csv")
    assert (data.n_rows, data.n_cols) == (3, 4)
    assert data.entries == [(0, 2, 5), (2, 0, 2), (2, 3, 7)]


@pytest.mark.parametrize("name, exc", [
    ("index_out_of_range.csv", IndexError),
    ("negative_index.csv", IndexError),
    ("nan_value.csv", ValueError),
    ("inf_value.csv", ValueError),
    ("non_numeric_value.csv", ValueError),
    ("missing_field.csv", ValueError),
    ("extra_field.csv", ValueError),
    ("bad_header_three_fields.csv", ValueError),
    ("bad_header_text.csv", ValueError),
    ("negative_dimension.csv", ValueError),
    ("float_dimension.csv", ValueError),
    ("empty_file.csv", ValueError),
])
def test_invalid_sample_files(name, exc):
    path = INVALID_DIR / name
    assert path.is_file(), f"thiếu file {path}"
    with pytest.raises(exc):
        read_coo(path)


# ------------------------- Row / col index phải là số nguyên 

@pytest.mark.parametrize("bad", ["1.5", "a", "", "1e0", "1_0", "0x1"])
def test_row_index_not_integer_raises(tmp_path, bad):
    with pytest.raises(ValueError, match=r"Line 2: row index must be an integer"):
        read_coo(write(tmp_path, f"3,3\n{bad},0,5\n"))


@pytest.mark.parametrize("bad", ["1.5", "a", "", "1e0", "1_0", "0x1"])
def test_col_index_not_integer_raises(tmp_path, bad):
    with pytest.raises(ValueError, match=r"Line 2: col index must be an integer"):
        read_coo(write(tmp_path, f"3,3\n0,{bad},5\n"))
