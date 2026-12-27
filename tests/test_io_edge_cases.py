"""Kiểm thử các ca biên đọc file CSV trực tiếp trên read_coo()."""
import pytest
from src.io.reader import read_coo


def write(tmp_path, text):
    p = tmp_path / "m.csv"
    p.write_text(text)
    return p


''' Chặn kiểu float (1.0 == 1 trả về True trong Python) nhưng KHÔNG chặn kiểu int. '''
def test_row_index_integral_float_text_raises_value_error(tmp_path):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, "3,3\n1.0,0,5\n"))


def test_col_index_integral_float_text_raises_value_error(tmp_path):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, "3,3\n0,1.0,5\n"))


@pytest.mark.parametrize("header", ["1.0,4", "3,1.0"])
def test_header_dimension_integral_float_text_raises_value_error(tmp_path, header):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, header + "\n"))


''' ===== Lỗi đọc file: sai bảng mã UTF-8 or truyền nhầm thư mục ===== '''
@pytest.mark.parametrize("raw", [
    pytest.param("3,4\n0,2,5 é\n".encode("latin-1"), id="latin-1"),
    pytest.param("3,4\n0,2,5\n".encode("utf-16"), id="utf-16"),
])
def test_non_utf8_file_raises_unicode_decode_error(tmp_path, raw):
    # Arrange
    path = tmp_path / "bad.csv"
    path.write_bytes(raw)
    # Act
    with pytest.raises(UnicodeDecodeError) as exc_info:
        read_coo(path)
    # Assert: là ValueError nhưng KHÔNG phải OSError (contract §7)
    assert isinstance(exc_info.value, ValueError)
    assert not isinstance(exc_info.value, OSError)


def test_directory_path_raises_os_error(tmp_path):
    # Windows: PermissionError, Linux: IsADirectoryError; cả hai đều là OSError.
    with pytest.raises(OSError):
        read_coo(tmp_path)


''' ===== BIÊN giá trị lớn ===== '''
@pytest.mark.parametrize("text", ["1e999", "-1e999"])
def test_value_overflowing_float_raises_value_error(tmp_path, text):
    with pytest.raises(ValueError):
        read_coo(write(tmp_path, f"3,3\n0,0,{text}\n"))


@pytest.mark.parametrize("big", ["9" * 30, "-" + "9" * 30])
def test_huge_row_index_raises_index_error(tmp_path, big):
    # int() không tràn, nên phải bị chặn bởi kiểm tra biên -> IndexError
    with pytest.raises(IndexError):
        read_coo(write(tmp_path, f"3,3\n{big},0,5\n"))


@pytest.mark.parametrize("big", ["9" * 30, "-" + "9" * 30])
def test_huge_col_index_raises_index_error(tmp_path, big):
    with pytest.raises(IndexError):
        read_coo(write(tmp_path, f"3,3\n0,{big},5\n"))