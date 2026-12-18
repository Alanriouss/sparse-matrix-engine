import operator

import numpy as np

MIN_DIMENSION = 1  # Không hỗ trợ ma trận có n_rows = 0 hoặc n_cols = 0 (yêu cầu >= 1)


def contains_bool(values):
    """True nếu iterable 1 chiều có chứa phần tử bool (kể cả np.bool_)."""
    return any(isinstance(x, (bool, np.bool_)) for x in values)


def check_vector_1d(x, expected_len, name="x"):
    """Kiểm tra vector 1 chiều số thực hữu hạn có đúng độ dài expected_len.

    Trả về bản sao mảng NumPy 1D kiểu float64 (không làm thay đổi input gốc).
    """
    is_ndarray = isinstance(x, np.ndarray)
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a 1D real numeric vector") from exc
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {raw.ndim}D")
    if not is_ndarray and contains_bool(x):
        raise ValueError(f"{name} must not contain bool values")
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers, got dtype {raw.dtype}")
    if raw.shape[0] != expected_len:
        raise ValueError(f"{name} length {raw.shape[0]} does not match expected {expected_len}")
    try:
        vec = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} could not be converted to float64") from exc
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must contain finite values")
    return vec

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
    chặn cả index âm, vì Python sẽ âm thầm đọc từ cuối mảng.
    """
    value = _integer(i)
    if value is None:
        raise IndexError(f"{name} index must be an integer, got {i!r}")
    if not 0 <= value < size:
        raise IndexError(f"{name} index {value} out of range [0, {size})")
    return value
