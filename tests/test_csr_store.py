"""Test phần cất và mở lại CSRMatrix (src/io/csr_store.py).

Ý chính: save_csr rồi load_csr phải ra đúng ma trận cũ, và file hỏng thì phải báo lỗi,
không bao giờ âm thầm trả về ma trận sai.

Chạy từ thư mục gốc repo:  python3 -m pytest tests/test_csr_store.py -v
"""
from pathlib import Path

import numpy as np
import pytest

from src.core import CSRMatrix
from src.io.csr_store import load_csr, save_csr
from src.io.reader import read_coo

DEMO_CSV = Path(__file__).resolve().parents[1] / "data" / "sample" / "demo_2x3.csv"

SMALL = CSRMatrix.from_coo(3, 3, [(0, 0, 2), (0, 2, 1), (1, 1, 3), (2, 0, 1), (2, 2, 4)])


# ---------- Cất rồi mở lại ----------

@pytest.mark.parametrize("matrix", [
    SMALL,
    CSRMatrix.from_coo(4, 7, []),                          # không có phần tử nào
    CSRMatrix.from_coo(5, 5, [(1, 4, 2.5), (3, 0, -1)]),   # hàng 0, 2, 4 rỗng
], ids=["small", "empty", "empty_rows"])
def test_load_gives_back_the_saved_matrix(tmp_path, matrix):
    path = tmp_path / "matrix.npz"
    save_csr(path, matrix)
    assert load_csr(path) == matrix
    assert [p.name for p in tmp_path.iterdir()] == ["matrix.npz"]  # không sót file tạm


def test_demo_2x3_through_the_whole_pipeline(tmp_path):
    """Ví dụ của giảng viên: CSV -> COO -> CSR -> đĩa -> CSR, rồi tính Ax = [18, 38]."""
    coo = read_coo(DEMO_CSV)
    matrix = CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)
    path = tmp_path / "demo.npz"
    save_csr(path, matrix)

    loaded = load_csr(path)
    assert loaded.shape == (2, 3)
    assert loaded.nnz == 3
    assert loaded.matvec([5, 6, 7]).tolist() == [18, 38]


def test_100k_rows_1m_nonzeros(tmp_path):
    """Đúng quy mô đề yêu cầu: 100.000 hàng, mỗi hàng 10 phần tử."""
    matrix = CSRMatrix(100_000, 100_000,
                       row_ptr=np.arange(0, 1_000_001, 10),
                       col_idx=np.tile(np.arange(10) * 9_999, 100_000),
                       values=np.random.default_rng(42).uniform(0.5, 1.5, 1_000_000))
    path = tmp_path / "large.npz"
    save_csr(path, matrix)
    assert load_csr(path) == matrix


# ---------- Lỗi khi cất ----------

def test_save_rejects_other_types(tmp_path):
    with pytest.raises(TypeError):
        save_csr(tmp_path / "x.npz", [[1, 2]])


def test_failed_save_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "matrix.npz"
    save_csr(path, SMALL)

    def disk_full(file, **_):
        file.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", disk_full)  # giả làm đĩa đầy giữa lúc ghi
    with pytest.raises(OSError, match="disk full"):
        save_csr(path, CSRMatrix.from_coo(1, 1, []))
    assert load_csr(path) == SMALL
    assert len(list(tmp_path.iterdir())) == 1    # file tạm đã được dọn


# ---------- Lỗi khi mở ----------

def test_unreadable_path_is_an_os_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_csr(tmp_path / "nope.npz")
    with pytest.raises(OSError):
        load_csr(tmp_path)  # đây là thư mục


@pytest.mark.parametrize("content", [b"", b"hello", b"PK\x03\x04broken"])
def test_not_an_npz_file(tmp_path, content):
    path = tmp_path / "bad.npz"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        load_csr(path)


def test_any_damaged_byte_is_caught(tmp_path):
    """Làm hỏng lần lượt từng byte của file. Được phép báo ValueError, hoặc vẫn ra đúng
    ma trận cũ nếu byte đó không quan trọng. Không được ra ma trận khác hay lỗi loại khác."""
    path = tmp_path / "matrix.npz"
    save_csr(path, SMALL)
    good = path.read_bytes()

    rejected = 0
    for position in range(len(good)):
        damaged = bytearray(good)
        damaged[position] ^= 0xFF  # lật cả 8 bit của byte này
        path.write_bytes(damaged)
        try:
            matrix = load_csr(path)
        except ValueError:
            rejected += 1
        else:
            assert matrix == SMALL, f"byte {position}"
    assert rejected > len(good) / 2


@pytest.mark.parametrize("change", [
    {"values": None},                                          # thiếu mục
    {"format_version": "csr-npz-9"},                           # phiên bản lạ
    {"nnz": 99},                                               # nnz không khớp
    {"n_rows": 2.0},                                           # kích thước là số thực
    {"n_cols": [3]},                                           # kích thước là mảng
    {"col_idx": np.array([0, 2, 1, 0, 2], dtype=np.int32)},    # sai kiểu dữ liệu
    {"row_ptr": np.array([0, 3, 2, 5])},                       # mốc hàng đi lùi
    {"col_idx": np.array([2, 0, 1, 0, 2])},                    # cột trong hàng 0 bị đảo
], ids=lambda change: next(iter(change)))
def test_wrong_content(tmp_path, change):
    fields = {"format_version": "csr-npz-1", "n_rows": 3, "n_cols": 3, "nnz": 5,
              "row_ptr": SMALL.row_ptr, "col_idx": SMALL.col_idx, "values": SMALL.values, **change}
    path = tmp_path / "bad.npz"
    np.savez(path, **{name: value for name, value in fields.items() if value is not None})
    with pytest.raises(ValueError):
        load_csr(path)
