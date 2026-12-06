"""Kiểm tra đầu vào dùng chung cho package core."""
import operator


class COOIndexError(IndexError, ValueError):
    """Entry COO có tọa độ nằm ngoài ma trận.

    Kế thừa cả hai lớp lỗi vì Primer ghi IndexError, còn test của TV2 ghi
    ValueError. Khi nhóm chốt một loại, chỉ cần sửa dòng `class` ở trên.
    """


def check_dimension(n, name):
    """Trả về n nếu n là số nguyên >= 1, nếu không raise ValueError."""
    try:
        n = operator.index(n)  # nhận int, np.int64; từ chối 2.5, "3", None
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {n!r}") from None
    if n < 1:
        raise ValueError(f"{name} must be >= 1, got {n}")
    return n


def check_index(i, size, name):
    """Trả về i nếu i là số nguyên trong [0, size), nếu không raise IndexError.

    Phải chặn cả index âm, vì Python sẽ âm thầm đọc từ cuối mảng.
    """
    try:
        i = operator.index(i)
    except TypeError:
        raise IndexError(f"{name} index must be an integer, got {i!r}") from None
    if not 0 <= i < size:
        raise IndexError(f"{name} index {i} out of range [0, {size})")
    return i
