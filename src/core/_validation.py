"""Kiểm tra đầu vào dùng chung cho package core.

Quy ước lỗi của nhóm:
    kích thước sai ............ ValueError
    index sai ................. IndexError (ngoài phạm vi, hoặc không phải số nguyên)
"""
import operator

# Chính sách ma trận 0 chiều: KHÔNG hỗ trợ, theo test case TC08 của TV2
# (tests/test_cases.md). Đã thử đặt 0: from_coo, to_dense và row_sum vẫn chạy
# đúng với 0x3, 3x0 và 0x0. Muốn cho phép thì đổi thành 0 và sửa TC08.
MIN_DIMENSION = 1


def _integer(x):
    """Trả về x nếu là số nguyên thật, ngược lại trả None.

    Python coi bool là số nguyên (True == 1), nên phải loại riêng.
    """
    if isinstance(x, bool):
        return None
    try:
        return operator.index(x)  # nhận int, np.int64; từ chối 2.5, "3", None
    except TypeError:
        return None


def check_dimension(n, name):
    """Trả về n nếu n là số nguyên >= MIN_DIMENSION, nếu không raise ValueError."""
    value = _integer(n)
    if value is None:
        raise ValueError(f"{name} must be an integer, got {n!r}")
    if value < MIN_DIMENSION:
        raise ValueError(f"{name} must be >= {MIN_DIMENSION}, got {value}")
    return value


def check_index(i, size, name):
    """Trả về i nếu i là số nguyên trong [0, size), nếu không raise IndexError.

    Phải chặn cả index âm, vì Python sẽ âm thầm đọc từ cuối mảng.
    """
    value = _integer(i)
    if value is None:
        raise IndexError(f"{name} index must be an integer, got {i!r}")
    if not 0 <= value < size:
        raise IndexError(f"{name} index {value} out of range [0, {size})")
    return value
