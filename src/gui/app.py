"""Tkinter GUI workbench for the Sparse Matrix Computation Engine."""

from __future__ import annotations

import math
import os
import platform
import tempfile
import time
import tkinter as tk
import zipfile
from pathlib import Path
from tkinter import filedialog, ttk

try:
    import resource
except ImportError:  # pragma: no cover - Windows does not ship resource
    resource = None

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.core import CSRMatrix
from src.gui import theme
from src.gui.heatmap import DEFAULT_MAX_ANNOTATIONS, DEFAULT_MAX_POINTS, draw_heatmap
from src.gui.state import MatrixState
from src.io.csr_store import load_csr, save_csr
from src.io.reader import read_coo

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = REPO_ROOT / "demo_cases"

DEMO_SCENARIOS = (
    ("Kịch bản 01: Basic 2×3 (CSR vs Dense)", "01_basic_2x3.csv"),
    ("Kịch bản 02: Dense-like 50×50", "02_dense_like_50x50.csv"),
    ("Kịch bản 03: Large Sparse 100k×100k", "03_large_sparse_100k_1200.csv"),
    ("Kịch bản 04: Limit 5,001 NNZ (Disabled)", "04_visualization_limit_5001.csv"),
    ("Kịch bản 05: Invalid COO (Lỗi nạp)", "05_invalid_coo.csv"),
)

OPERATIONS = ("get", "row_sum", "matvec", "transpose")
OP_META = {
    "get": (
        "get(i, j)",
        "tra cứu",
        "O(log k_i)",
        "Tìm nhị phân trên col_idx của hàng i. Vị trí hợp lệ không lưu trả về 0.0.",
        ("i", "j"),
    ),
    "row_sum": (
        "row_sum(i)",
        "tổng hàng",
        "O(k_i)",
        "Cộng trực tiếp các phần tử khác 0 trên hàng i.",
        ("i",),
    ),
    "matvec": (
        "matvec(x)",
        "A × x",
        "O(m + nnz)",
        "Tính y = A × x trực tiếp trên CSR. Độ dài vector x phải bằng số cột.",
        ("x",),
    ),
    "transpose": (
        "transpose()",
        "tạo Aᵀ",
        "O(m + n + nnz)",
        "Tạo ma trận CSR mới Aᵀ; Input A gốc không bị ghi đè.",
        (),
    ),
}

TRANSPOSE_CONTEXT_MSG = (
    "Đang hiển thị Result Aᵀ. Phép toán tiếp theo sẽ chạy trên Input A (ma trận gốc)."
)

PREVIEW_HEAD = 4
PREVIEW_TAIL = 3
CSR_SMALL_CELL_LIMIT = 12
ROW_PILL_LIMIT = 8
DEFAULT_ROW_SLICE_MAX = 8

# Reference verification & safe small-matrix Dense comparison limits (Catalog A13).
REF_MAX_CELLS = 40_000
REF_RTOL = 1e-9
REF_ATOL = 1e-12
BENCH_TIMING_REPEAT = 5

# Documented GUI input resource guards aligned with the project's 1 GiB RAM budget.
# CSV->COO materializes Python tuples (~6x expansion); NPZ load peaks at ~2x raw arrays.
MAX_CSV_FILE_BYTES = 256 * 1024 * 1024
MAX_NPZ_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_COO_TEXT_CHARS = 5 * 1024 * 1024


def _fmt_scalar(val) -> str:
    """Format a scalar int/float/NumPy element concisely."""
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def format_array_preview(array, head: int = PREVIEW_HEAD, tail: int = PREVIEW_TAIL) -> str:
    """Format only the first/last elements of a 1D array; never stringify large arrays."""
    length = len(array)
    if length <= head + tail:
        indices = list(range(length))
        show_gap = False
    else:
        indices = list(range(head)) + list(range(length - tail, length))
        show_gap = True

    items = [_fmt_scalar(array[idx]) for idx in indices]
    if show_gap:
        items.insert(head, "...")
    return "[" + ", ".join(items) + "]"


def format_bounded_csr_array(
    array,
    head: int = PREVIEW_HEAD,
    tail: int = PREVIEW_TAIL,
    focus_indices=(),
) -> dict:
    """Build a selected-index-aware bounded preview without copying or stringifying full arrays.

    Always displays exact values for any valid index in `focus_indices` (marked
    as `*[idx]=val`) alongside head/tail elements, with `...` marking omitted gaps.
    """
    length = len(array)
    dtype_str = str(getattr(array, "dtype", type(array).__name__))
    focus_set = {
        int(idx)
        for idx in focus_indices
        if not isinstance(idx, bool)
        and isinstance(idx, (int, np.integer))
        and 0 <= int(idx) < length
    }

    if length == 0:
        return {
            "text": "[]",
            "dtype": dtype_str,
            "length": 0,
            "truncated": False,
            "shown_count": 0,
            "shown_indices": [],
            "selected_values": {},
            "truncation_note": "",
        }

    if length <= head + tail:
        shown_indices = list(range(length))
    else:
        idx_set = set(range(0, min(head, length)))
        idx_set.update(range(max(0, length - tail), length))
        idx_set.update(focus_set)
        shown_indices = sorted(idx_set)

    tokens: list[str] = []
    prev_idx: int | None = None
    for idx in shown_indices:
        if prev_idx is not None and idx > prev_idx + 1:
            tokens.append("...")
        val_str = _fmt_scalar(array[idx])
        if idx in focus_set:
            tokens.append(f"*[{idx}]={val_str}")
        else:
            tokens.append(val_str)
        prev_idx = idx

    truncated = len(shown_indices) < length
    selected_values = {idx: _fmt_scalar(array[idx]) for idx in sorted(focus_set)}
    truncation_note = (
        f"Đã rút gọn: hiển thị {len(shown_indices):,} / {length:,} phần tử "
        f"(phần bị lược bỏ được đánh dấu '...'; chỉ số đang truy vết đánh dấu '*[idx]=val')."
        if truncated
        else f"Hiển thị đầy đủ {length:,} / {length:,} phần tử."
    )

    return {
        "text": "[" + ", ".join(tokens) + "]",
        "dtype": dtype_str,
        "length": length,
        "truncated": truncated,
        "shown_count": len(shown_indices),
        "shown_indices": shown_indices,
        "selected_values": selected_values,
        "truncation_note": truncation_note,
    }


def trace_csr_row(
    matrix: CSRMatrix,
    row_index: int,
    max_entries: int = DEFAULT_ROW_SLICE_MAX,
) -> dict:
    """Inspect a single CSR row [row_ptr[i] : row_ptr[i+1]) without copying or densifying.

    Rejects bool and float (including 1.0) and raises IndexError for out-of-range rows.
    Respects `max_entries` exactly using head=(max_entries+1)//2, tail=max_entries//2.
    """
    if isinstance(row_index, bool) or not isinstance(row_index, (int, np.integer)):
        raise IndexError(
            f"row index must be an integer, got {type(row_index).__name__}: {row_index!r}"
        )
    idx = int(row_index)
    if idx < 0 or idx >= matrix.n_rows:
        raise IndexError(f"row index {idx} out of range [0, {matrix.n_rows - 1}]")
    if max_entries < 1:
        raise ValueError("max_entries must be >= 1")

    start = int(matrix.row_ptr[idx])
    end = int(matrix.row_ptr[idx + 1])
    count = end - start

    head = (max_entries + 1) // 2
    tail = max_entries // 2

    if count == 0:
        return {
            "row": idx,
            "start": start,
            "end": end,
            "count": 0,
            "is_empty": True,
            "slice_truncated": False,
            "col_preview": "[]",
            "val_preview": "[]",
            "focus_ptr_indices": [idx, idx + 1],
            "focus_slice_indices": [],
            "explanation": (
                f"Hàng {idx} rỗng: row_ptr[{idx}] = row_ptr[{idx + 1}] = {start} "
                f"→ lát cắt [{start}:{end}] không có phần tử khác 0."
            ),
        }

    # NumPy slicing on 1D arrays returns an O(1) read-only view (no copy).
    col_view = matrix.col_idx[start:end]
    val_view = matrix.values[start:end]
    col_info = format_bounded_csr_array(col_view, head=head, tail=tail)
    val_info = format_bounded_csr_array(val_view, head=head, tail=tail)

    if count <= max_entries:
        focus_slice_indices = list(range(start, end))
    else:
        focus_slice_indices = list(range(start, start + head)) + list(
            range(end - tail, end)
        )

    trunc_suffix = (
        f" (rút gọn còn {head + tail}/{count:,} phần tử theo giới hạn hiển thị)."
        if col_info["truncated"]
        else "."
    )
    return {
        "row": idx,
        "start": start,
        "end": end,
        "count": count,
        "is_empty": False,
        "slice_truncated": col_info["truncated"],
        "col_preview": col_info["text"],
        "val_preview": val_info["text"],
        "focus_ptr_indices": [idx, idx + 1],
        "focus_slice_indices": focus_slice_indices,
        "explanation": (
            f"Lát cắt [{start}:{end}] biểu diễn {count:,} phần tử khác 0 của hàng {idx} "
            f"trong col_idx và values{trunc_suffix}"
        ),
    }


STORAGE_DISCLAIMER = (
    "Dense Storage is a theoretical float64 estimate. No dense matrix is allocated. "
    "These figures represent array storage only, not total process RAM (RSS)."
)
LOG_SCALE_RATIO_THRESHOLD = 20.0


def format_bytes(num_bytes: int) -> str:
    """Format byte count cleanly (supports TiB and signed deltas) without claiming process RAM."""
    value = int(num_bytes)
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val < 1024:
        return f"{sign}{abs_val:,} B"
    if abs_val < 1024 ** 2:
        return f"{sign}{abs_val:,} B (~{sign}{abs_val / 1024:.1f} KiB)"
    if abs_val < 1024 ** 3:
        return f"{sign}{abs_val:,} B (~{sign}{abs_val / (1024 ** 2):.1f} MiB)"
    if abs_val < 1024 ** 4:
        return f"{sign}{abs_val:,} B (~{sign}{abs_val / (1024 ** 3):.1f} GiB)"
    if abs_val < 1024 ** 5:
        return f"{sign}{abs_val:,} B (~{sign}{abs_val / (1024 ** 4):.1f} TiB)"
    return f"{sign}{abs_val:,} B (~{sign}{abs_val / (1024 ** 5):.1f} PiB)"


def format_bytes_short(num_bytes: int) -> str:
    """Concise primary byte display (e.g. '74.5 GiB') for KPI/Storage cards at 1024–1280px."""
    value = int(num_bytes)
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val < 1024:
        return f"{sign}{abs_val:,} B"
    for unit, scale in (
        ("PiB", 1024 ** 5),
        ("TiB", 1024 ** 4),
        ("GiB", 1024 ** 3),
        ("MiB", 1024 ** 2),
        ("KiB", 1024),
    ):
        if abs_val >= scale:
            return f"{sign}{abs_val / scale:.1f} {unit}"
    return f"{sign}{abs_val:,} B"


def get_peak_rss_bytes() -> int | None:
    """Return actual peak process RSS in bytes via OS resource API, or None if unavailable."""
    if resource is None:
        return None
    try:
        raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (OSError, ValueError, AttributeError):
        return None
    if raw <= 0:
        return None
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    return raw if platform.system() == "Darwin" else raw * 1024


def get_current_rss_bytes() -> int | None:
    """Return current process RSS in bytes on Linux (/proc/self/statm), else None."""
    if platform.system() != "Linux":
        return None
    try:
        parts = Path("/proc/self/statm").read_text(encoding="ascii").split()
        if len(parts) < 2:
            return None
        pages = int(parts[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        rss = pages * page_size
        return rss if rss > 0 else None
    except (OSError, ValueError, AttributeError):
        return None


def _build_independent_dense(matrix: CSRMatrix, max_cells: int = REF_MAX_CELLS) -> np.ndarray:
    """Build a small float64 dense array directly from CSR arrays (never imports tests/)."""
    n_rows, n_cols = int(matrix.n_rows), int(matrix.n_cols)
    if n_rows * n_cols > max_cells:
        raise ValueError(
            f"Matrix ({n_rows:,} × {n_cols:,}) exceeds safe reference limit ({max_cells:,} cells)."
        )
    dense = np.zeros((n_rows, n_cols), dtype=np.float64)
    row_ptr = matrix.row_ptr
    col_idx = matrix.col_idx
    values = matrix.values
    for r in range(n_rows):
        start, end = int(row_ptr[r]), int(row_ptr[r + 1])
        for k in range(start, end):
            dense[r, int(col_idx[k])] = float(values[k])
    return dense


def verify_operation_against_reference(
    matrix: CSRMatrix,
    op: str,
    csr_result,
    *,
    i: int | None = None,
    j: int | None = None,
    x=None,
    max_cells: int = REF_MAX_CELLS,
    rtol: float = REF_RTOL,
    atol: float = REF_ATOL,
) -> dict:
    """Independently verify a CSR operation against a small dense reference (m*n <= max_cells).

    Never imports tests/reference_dense.py, never densifies large matrices, and never
    replaces CSR execution output. Unsupported operations never return MATCH.
    """
    supported_ops = ("get", "row_sum", "matvec", "transpose")
    if op not in supported_ops:
        return {
            "status": "UNSUPPORTED",
            "max_abs_diff": None,
            "rtol": rtol,
            "atol": atol,
            "reason": f"Phép toán {op!r} chưa hỗ trợ kiểm chứng đối chiếu.",
        }

    total_cells = int(matrix.n_rows) * int(matrix.n_cols)
    if total_cells > max_cells:
        return {
            "status": "N/A",
            "max_abs_diff": None,
            "rtol": rtol,
            "atol": atol,
            "reason": (
                f"N/A — Matrix too large ({matrix.n_rows:,} × {matrix.n_cols:,} = "
                f"{total_cells:,} ô > giới hạn {max_cells:,} ô)."
            ),
        }

    dense = _build_independent_dense(matrix, max_cells=max_cells)

    if op == "get":
        if i is None or j is None:
            raise ValueError("get() reference check requires integer indices i and j.")
        ref_val = float(dense[int(i), int(j)])
        actual_val = float(csr_result)
        diff = abs(actual_val - ref_val)
        matched = math.isclose(actual_val, ref_val, rel_tol=rtol, abs_tol=atol)
    elif op == "row_sum":
        if i is None:
            raise ValueError("row_sum() reference check requires integer index i.")
        ref_val = float(np.sum(dense[int(i)]))
        actual_val = float(csr_result)
        diff = abs(actual_val - ref_val)
        matched = math.isclose(actual_val, ref_val, rel_tol=rtol, abs_tol=atol)
    elif op == "matvec":
        if x is None:
            raise ValueError("matvec() reference check requires input vector x.")
        vec = np.asarray(x, dtype=np.float64)
        if vec.ndim != 1 or vec.shape[0] != matrix.n_cols:
            raise ValueError(
                f"Vector x length {vec.shape} does not match expected ({matrix.n_cols},)."
            )
        ref_vec = dense @ vec
        actual_vec = np.asarray(csr_result, dtype=np.float64)
        if actual_vec.shape != ref_vec.shape:
            return {
                "status": "MISMATCH",
                "max_abs_diff": float("inf"),
                "rtol": rtol,
                "atol": atol,
                "reason": f"Sai kích thước kết quả: {actual_vec.shape} != {ref_vec.shape}.",
            }
        diff = float(np.max(np.abs(actual_vec - ref_vec))) if ref_vec.size > 0 else 0.0
        matched = bool(np.allclose(actual_vec, ref_vec, rtol=rtol, atol=atol))
    else:  # transpose
        if not isinstance(csr_result, CSRMatrix):
            return {
                "status": "MISMATCH",
                "max_abs_diff": float("inf"),
                "rtol": rtol,
                "atol": atol,
                "reason": "Kết quả transpose không phải CSRMatrix.",
            }
        ref_t = dense.T
        if csr_result.shape != ref_t.shape:
            return {
                "status": "MISMATCH",
                "max_abs_diff": float("inf"),
                "rtol": rtol,
                "atol": atol,
                "reason": f"Sai kích thước Aᵀ: {csr_result.shape} != {ref_t.shape}.",
            }
        actual_t = _build_independent_dense(csr_result, max_cells=max_cells)
        diff = float(np.max(np.abs(actual_t - ref_t))) if ref_t.size > 0 else 0.0
        matched = bool(np.allclose(actual_t, ref_t, rtol=rtol, atol=atol))

    status = "MATCH" if matched else "MISMATCH"
    return {
        "status": status,
        "max_abs_diff": diff,
        "rtol": rtol,
        "atol": atol,
        "reason": f"{status} (max_abs_diff = {diff:.3e}; rtol={rtol:g}, atol={atol:g})",
    }


def benchmark_matvec_dense_vs_csr(
    matrix: CSRMatrix,
    x,
    *,
    max_cells: int = REF_MAX_CELLS,
    repeat: int = BENCH_TIMING_REPEAT,
    rtol: float = REF_RTOL,
    atol: float = REF_ATOL,
) -> dict:
    """Side-by-side NumPy Dense vs custom CSR matvec timing on safe small matrices.

    Verifies numerical correctness before accepting timing results, performs warm-up,
    and never allocates Dense when m*n > max_cells.
    """
    n_rows, n_cols = int(matrix.n_rows), int(matrix.n_cols)
    total_cells = n_rows * n_cols
    csr_bytes = int(
        matrix.row_ptr.nbytes + matrix.col_idx.nbytes + matrix.values.nbytes
    )
    dense_theoretical_bytes = 8 * total_cells

    if total_cells > max_cells:
        return {
            "available": False,
            "status": "N/A",
            "reason": f"N/A — Matrix too large ({n_rows:,} × {n_cols:,} > {max_cells:,} ô).",
            "csr_bytes": csr_bytes,
            "dense_bytes": dense_theoretical_bytes,
            "dense_allocated": False,
            "csr_median_s": None,
            "dense_median_s": None,
            "max_abs_diff": None,
            "repeat": 0,
        }

    vec = np.asarray(x, dtype=np.float64)
    dense = _build_independent_dense(matrix, max_cells=max_cells)

    # Warm-up + correctness check BEFORE accepting timing numbers.
    y_csr = matrix.matvec(vec)
    y_dense = dense @ vec
    diff = float(np.max(np.abs(y_csr - y_dense))) if y_dense.size > 0 else 0.0
    matched = bool(np.allclose(y_csr, y_dense, rtol=rtol, atol=atol))
    if not matched:
        return {
            "available": False,
            "status": "MISMATCH",
            "reason": f"MISMATCH (max_abs_diff = {diff:.3e}) — không chấp nhận số đo thời gian.",
            "csr_bytes": csr_bytes,
            "dense_bytes": int(dense.nbytes),
            "dense_allocated": True,
            "csr_median_s": None,
            "dense_median_s": None,
            "max_abs_diff": diff,
            "repeat": 0,
        }

    runs = max(1, int(repeat))
    csr_times = []
    dense_times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        matrix.matvec(vec)
        csr_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        _ = dense @ vec
        dense_times.append(time.perf_counter() - t1)

    csr_times.sort()
    dense_times.sort()
    mid = runs // 2
    csr_med = csr_times[mid] if runs % 2 == 1 else 0.5 * (csr_times[mid - 1] + csr_times[mid])
    dense_med = (
        dense_times[mid] if runs % 2 == 1 else 0.5 * (dense_times[mid - 1] + dense_times[mid])
    )

    return {
        "available": True,
        "status": "MATCH",
        "reason": f"MATCH (max_abs_diff = {diff:.3e}; median/{runs} lần)",
        "csr_bytes": csr_bytes,
        "dense_bytes": int(dense.nbytes),
        "dense_allocated": True,
        "csr_median_s": csr_med,
        "dense_median_s": dense_med,
        "max_abs_diff": diff,
        "repeat": runs,
    }


def compute_storage_comparison(matrix: CSRMatrix) -> dict:
    """Compute theoretical Dense vs CSR array storage directly from CSR metadata.

    Never calls to_dense() and never allocates a dense array. Uses Python int
    arithmetic so arbitrarily large dimensions cannot overflow fixed-width ints.
    """
    n_rows = int(matrix.n_rows)
    n_cols = int(matrix.n_cols)
    nnz = int(matrix.nnz)

    row_ptr_bytes = int(matrix.row_ptr.nbytes)
    col_idx_bytes = int(matrix.col_idx.nbytes)
    values_bytes = int(matrix.values.nbytes)
    csr_bytes = row_ptr_bytes + col_idx_bytes + values_bytes
    dense_bytes = 8 * n_rows * n_cols
    memory_saved_bytes = dense_bytes - csr_bytes

    compression_ratio = (dense_bytes / csr_bytes) if csr_bytes > 0 else None

    min_bytes = min(csr_bytes, dense_bytes)
    max_bytes = max(csr_bytes, dense_bytes)
    if max_bytes == 0:
        scale_mode = "linear"
        csr_bar_ratio = 0.0
        dense_bar_ratio = 0.0
    elif min_bytes > 0 and (max_bytes / min_bytes) > LOG_SCALE_RATIO_THRESHOLD:
        scale_mode = "log10"
        denom = math.log10(max_bytes + 1)
        csr_bar_ratio = math.log10(csr_bytes + 1) / denom
        dense_bar_ratio = math.log10(dense_bytes + 1) / denom
    else:
        scale_mode = "linear"
        csr_bar_ratio = csr_bytes / max_bytes
        dense_bar_ratio = dense_bytes / max_bytes

    ratio_text = f"{compression_ratio:,.2f}×" if compression_ratio is not None else "—"
    if memory_saved_bytes > 0:
        outcome = "saved"
        delta_heading = "Bộ nhớ tiết kiệm (Memory Saved)"
        delta_label = format_bytes(memory_saved_bytes)
        delta_short_label = format_bytes_short(memory_saved_bytes)
        explanation = (
            f"CSR tiết kiệm {format_bytes(memory_saved_bytes)} (nhỏ hơn {ratio_text} so với Dense float64 lý thuyết) "
            f"vì chi phí lưu {nnz:,} phần tử khác 0 cùng row_ptr ({row_ptr_bytes:,} B) thấp hơn lưu toàn bộ "
            f"{n_rows * n_cols:,} ô của ma trận đặc."
        )
    elif memory_saved_bytes < 0:
        outcome = "additional"
        extra_bytes = abs(memory_saved_bytes)
        delta_heading = "CSR tốn thêm (Additional Storage)"
        delta_label = f"+{format_bytes(extra_bytes)}"
        delta_short_label = f"+{format_bytes_short(extra_bytes)}"
        explanation = (
            f"CSR tốn thêm {format_bytes(extra_bytes)} so với Dense float64 lý thuyết (tỉ số nén {ratio_text}) "
            f"vì tổng chi phí metadata row_ptr ({row_ptr_bytes:,} B) và col_idx ({col_idx_bytes:,} B) "
            f"lớn hơn lượng bộ nhớ tiết kiệm từ các phần tử 0."
        )
    else:
        outcome = "equal"
        delta_heading = "Chênh lệch bộ nhớ (Equal Storage)"
        delta_label = "0 B (bằng nhau)"
        delta_short_label = "0 B"
        explanation = (
            f"CSR và Dense float64 lý thuyết dùng đúng bằng nhau ({format_bytes(csr_bytes)}, tỉ số nén 1.00×)."
        )

    scale_label = (
        "Thang đo: Log10 (tỉ lệ chênh lệch > 20× — cả hai thanh dùng chung thang log10)"
        if scale_mode == "log10"
        else "Thang đo: Tuyến tính (Linear — cả hai thanh dùng chung tỉ lệ)"
    )

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "nnz": nnz,
        "row_ptr_bytes": row_ptr_bytes,
        "col_idx_bytes": col_idx_bytes,
        "values_bytes": values_bytes,
        "csr_bytes": csr_bytes,
        "dense_bytes": dense_bytes,
        "memory_saved_bytes": memory_saved_bytes,
        "compression_ratio": compression_ratio,
        "compression_ratio_label": ratio_text,
        "csr_label": format_bytes(csr_bytes),
        "csr_short_label": format_bytes_short(csr_bytes),
        "dense_label": format_bytes(dense_bytes),
        "dense_short_label": format_bytes_short(dense_bytes),
        "outcome": outcome,
        "delta_heading": delta_heading,
        "delta_label": delta_label,
        "delta_short_label": delta_short_label,
        "scale_mode": scale_mode,
        "scale_label": scale_label,
        "csr_bar_ratio": csr_bar_ratio,
        "dense_bar_ratio": dense_bar_ratio,
        "explanation": explanation,
        "disclaimer": STORAGE_DISCLAIMER,
    }


def format_density(nnz: int, n_rows: int, n_cols: int) -> str:
    """Format nonzero density percentage with adaptive precision."""
    total_cells = n_rows * n_cols
    if total_cells <= 0:
        return "0.0%"
    pct = (nnz / total_cells) * 100.0
    if pct == 0.0:
        return "0.0%"
    if pct < 0.01:
        return f"{pct:.6f}%"
    return f"{pct:.2f}%"


def compute_matrix_metrics(matrix: CSRMatrix) -> dict:
    """Compute display metrics directly from a CSRMatrix (never calls to_dense)."""
    n_rows, n_cols = matrix.shape
    csr_bytes = (
        matrix.row_ptr.nbytes
        + matrix.col_idx.nbytes
        + matrix.values.nbytes
    )
    return {
        "dimensions": f"{n_rows:,} × {n_cols:,}",
        "nnz": f"{matrix.nnz:,}",
        "density": format_density(matrix.nnz, n_rows, n_cols),
        "csr_bytes": csr_bytes,
        "csr_storage_label": format_bytes(csr_bytes),
        "csr_storage_short_label": format_bytes_short(csr_bytes),
    }


def parse_int_param(text: str, field_name: str) -> int:
    """Parse a strict integer parameter from a GUI text entry."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"Vui lòng nhập {field_name}.")
    if "_" in cleaned:
        raise ValueError(f"{field_name} phải là số nguyên hợp lệ, nhận được {cleaned!r}.")
    try:
        return int(cleaned)
    except ValueError:
        raise ValueError(
            f"{field_name} phải là số nguyên hợp lệ, nhận được {cleaned!r}."
        ) from None


def parse_vector_text(text: str) -> list[float]:
    """Parse a comma/space/semicolon-separated 1D float vector; reject empty, underscores, or non-finite."""
    normalized = text.replace(",", " ").replace(";", " ")
    parts = normalized.split()
    if not parts:
        raise ValueError("Vui lòng nhập vector x.")
    vector: list[float] = []
    for token in parts:
        if "_" in token:
            raise ValueError(
                f"Các phần tử của vector x phải là số thực hợp lệ, nhận được {token!r}."
            )
        try:
            val = float(token)
        except ValueError:
            raise ValueError(
                f"Các phần tử của vector x phải là số thực hợp lệ, nhận được {token!r}."
            ) from None
        if not math.isfinite(val):
            raise ValueError("Các phần tử của vector x phải là số thực hữu hạn.")
        vector.append(val)
    return vector


def discover_demo_scenarios(demo_dir: Path = DEMO_DIR) -> list[tuple[str, Path]]:
    """Return available (label, path) pairs from demo_cases/ without hardcoding data."""
    if not demo_dir.is_dir():
        return []
    available = []
    for label, filename in DEMO_SCENARIOS:
        csv_path = demo_dir / filename
        if csv_path.is_file():
            available.append((label, csv_path))
    return available


def check_csv_file_budget(
    path: str | Path, max_bytes: int | None = None
) -> None:
    """Apply a heuristic CSV file-size safeguard before reading into Python tuple lists.

    Note: this is a pre-load input safeguard, not a strict guarantee that total process
    RAM stays below 1 GiB (actual RAM also depends on line count and Python object overhead).
    """
    limit = MAX_CSV_FILE_BYTES if max_bytes is None else max_bytes
    file_size = Path(path).stat().st_size
    if file_size > limit:
        raise ValueError(
            f"Tệp CSV quá lớn ({format_bytes_short(file_size)} > ngưỡng bảo vệ đầu vào "
            f"{format_bytes_short(limit)}). Đây là giới hạn heuristic để tránh tràn RAM sớm "
            "khi nạp danh sách tuple Python; hãy dùng định dạng .npz hoặc CLI benchmark."
        )


def check_npz_uncompressed_budget(
    path: str | Path, max_uncompressed_bytes: int | None = None
) -> None:
    """Apply a heuristic safeguard on total uncompressed ZIP entry sizes before loading NPZ.

    Compressed file size alone cannot indicate memory requirements, and this pre-load
    limit is a heuristic input safeguard rather than a strict total-RAM guarantee.
    """
    limit = MAX_NPZ_UNCOMPRESSED_BYTES if max_uncompressed_bytes is None else max_uncompressed_bytes
    p = Path(path)
    if not p.is_file():
        return  # Let load_csr() raise the standard OSError (FileNotFoundError / IsADirectoryError).
    try:
        with zipfile.ZipFile(p, "r") as zf:
            total_uncompressed = sum(info.file_size for info in zf.infolist())
    except zipfile.BadZipFile:
        return  # Let load_csr() raise its standard ValueError for malformed NPZ.
    if total_uncompressed > limit:
        raise ValueError(
            f"Nội dung giải nén của tệp .npz quá lớn ({format_bytes_short(total_uncompressed)} > "
            f"ngưỡng bảo vệ đầu vào {format_bytes_short(limit)} — giới hạn heuristic, không phải "
            "bảo chứng tuyệt đối cho tổng RAM tiến trình)."
        )


def load_csr_from_csv(
    path: str | Path, max_csv_bytes: int | None = None
) -> CSRMatrix:
    """Official CSV -> COOData -> CSRMatrix pipeline with pre-load size guard."""
    check_csv_file_budget(path, max_bytes=max_csv_bytes)
    coo = read_coo(path)
    return CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)


def load_csr_from_coo_text(
    content: str, max_chars: int | None = None
) -> CSRMatrix:
    """Route COO text through a temporary CSV file and the official read_coo pipeline."""
    limit = MAX_COO_TEXT_CHARS if max_chars is None else max_chars
    stripped = content.strip()
    if not stripped:
        raise ValueError("Vui lòng nhập dữ liệu COO trước khi nạp.")
    if len(stripped) > limit:
        raise ValueError(
            f"Dữ liệu COO text quá lớn ({len(stripped):,} ký tự > giới hạn {limit:,}). "
            "Hãy lưu ra tệp CSV hoặc .npz để nạp."
        )
    with tempfile.TemporaryDirectory(prefix="sparse_matrix_gui_") as temp_dir:
        temp_path = Path(temp_dir) / "coo_input.csv"
        temp_path.write_text(stripped + "\n", encoding="utf-8")
        return load_csr_from_csv(temp_path)


class SparseMatrixApp(tk.Tk):
    """Two-zone Tkinter workbench shell connected to the real CSR backend."""

    def __init__(self):
        super().__init__()
        self.title("Sparse Matrix Computation Engine")
        self.geometry("1280x800")
        self.minsize(1024, 700)
        self.configure(bg=theme.CANVAS)

        # Keep Tkinter style consistent across platforms (especially macOS Aqua).
        style = ttk.Style(self)
        self._using_clam = "clam" in style.theme_names()
        if self._using_clam:
            style.theme_use("clam")
        self._configure_ttk_styles(style)

        # Matrix state (avoid self.state which shadows tk.Tk.state).
        self.matrix_state = MatrixState()

        # GUI-only state (three independent highlight states).
        self._selected_op = "get"
        self._active_tab = "pattern"
        self._source_label = "Chưa có tệp"
        self._last_valid_scenario = "Chọn kịch bản mẫu (demo_cases)..."
        self._highlight_cells: tuple[tuple[int, int], ...] = ()
        self._highlight_row: int | None = None
        self._traced_row: int | None = None
        self._row_hl_source: str = "op"
        self._coo_open = False
        self._demo_map: dict[str, Path] = {}
        self._last_dense_bench: dict | None = None

        # Tkinter variables for inputs & status.
        self.i_var = tk.StringVar()
        self.j_var = tk.StringVar()
        self.x_var = tk.StringVar()
        self.row_spin_var = tk.StringVar(value="0")
        self.scenario_var = tk.StringVar()
        self.status_var = tk.StringVar(
            value="Sẵn sàng. Chọn Mở CSV, Mở CSR (.npz) hoặc kịch bản mẫu để nạp ma trận."
        )

        self._build_layout()
        self._populate_scenarios()
        self._select_op("get")
        self._set_result_box("idle", "Chưa chạy", "Chưa có kết quả. Nạp ma trận, chọn phép toán và bấm Chạy.", "")
        self._refresh_all()

    def _configure_ttk_styles(self, style: ttk.Style):
        """Configure cross-platform ttk button styles (readable on macOS, Linux, Windows)."""
        style.configure(
            "TCombobox",
            fieldbackground=theme.SURFACE,
            background=theme.SURFACE,
            foreground=theme.TEXT_PRIMARY,
            bordercolor=theme.BORDER_STRONG,
        )
        # On native macOS Aqua (if clam were ever unavailable), system buttons ignore custom
        # background colors, so keep dark foreground text as readable fallback.
        filled_fg = "#FFFFFF" if self._using_clam else theme.TEXT_PRIMARY

        style.configure(
            "Accent.TButton",
            background=theme.ACCENT,
            foreground=filled_fg,
            bordercolor=theme.ACCENT,
            lightcolor=theme.ACCENT,
            darkcolor=theme.ACCENT_HOVER,
            focuscolor=theme.ACCENT_HOVER,
            padding=(12, 7),
            font=(theme.FONT_FAMILY, 9, "bold"),
        )
        style.map(
            "Accent.TButton",
            background=[("active", theme.ACCENT_HOVER), ("pressed", theme.ACCENT_HOVER)],
            foreground=[("disabled", theme.TEXT_SECONDARY), ("active", filled_fg)],
        )

        style.configure(
            "Secondary.TButton",
            background=theme.SURFACE,
            foreground=theme.TEXT_PRIMARY,
            bordercolor=theme.BORDER_STRONG,
            padding=(8, 5),
            font=(theme.FONT_FAMILY, 9, "bold"),
        )
        style.map(
            "Secondary.TButton",
            background=[("active", theme.BAND), ("pressed", theme.BAND)],
            foreground=[("disabled", theme.TEXT_SECONDARY)],
        )

        style.configure(
            "Info.TButton",
            background=theme.INFO_SOFT,
            foreground=theme.SLATE_BLUE,
            bordercolor=theme.INFO_BORDER,
            padding=(8, 5),
            font=(theme.FONT_FAMILY, 9, "bold"),
        )
        style.map(
            "Info.TButton",
            background=[("active", theme.BAND), ("pressed", theme.BAND)],
            foreground=[("disabled", theme.TEXT_SECONDARY)],
        )

        style.configure(
            "OpActive.TButton",
            background=theme.ACCENT,
            foreground=filled_fg,
            bordercolor=theme.ACCENT,
            padding=(8, 5),
            anchor="w",
            font=(theme.FONT_MONO, 9, "bold"),
        )
        style.map(
            "OpActive.TButton",
            background=[("active", theme.ACCENT_HOVER), ("pressed", theme.ACCENT_HOVER)],
            foreground=[("active", filled_fg)],
        )

        style.configure(
            "OpIdle.TButton",
            background=theme.CANVAS,
            foreground=theme.TEXT_PRIMARY,
            bordercolor=theme.BORDER,
            padding=(8, 5),
            anchor="w",
            font=(theme.FONT_MONO, 9, "bold"),
        )
        style.map(
            "OpIdle.TButton",
            background=[("active", theme.BAND), ("pressed", theme.BAND)],
            foreground=[("active", theme.TEXT_PRIMARY)],
        )

        style.configure(
            "RowActive.TButton",
            background=theme.INFO_STRONG,
            foreground=filled_fg,
            bordercolor=theme.INFO_STRONG,
            padding=(8, 3),
            font=(theme.FONT_FAMILY, 8, "bold"),
        )
        style.map(
            "RowActive.TButton",
            background=[("active", theme.SLATE_BLUE)],
            foreground=[("active", filled_fg)],
        )

        style.configure(
            "RowATActive.TButton",
            background=theme.SLATE_BLUE,
            foreground=filled_fg,
            bordercolor=theme.SLATE_BLUE,
            padding=(8, 3),
            font=(theme.FONT_FAMILY, 8, "bold"),
        )
        style.map(
            "RowATActive.TButton",
            background=[("active", theme.SLATE_BLUE)],
            foreground=[("active", filled_fg)],
        )

        style.configure(
            "RowIdle.TButton",
            background=theme.SURFACE,
            foreground=theme.TEXT_PRIMARY,
            bordercolor=theme.BORDER_STRONG,
            padding=(8, 3),
            font=(theme.FONT_FAMILY, 8, "bold"),
        )
        style.map(
            "RowIdle.TButton",
            background=[("active", theme.BAND)],
            foreground=[("active", theme.TEXT_PRIMARY)],
        )

    # ------------------------------------------------------------------
    # Layout construction
    # ------------------------------------------------------------------

    def _build_layout(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=0)  # Header
        self.rowconfigure(1, weight=1)  # Main two-zone workbench
        self.rowconfigure(2, weight=0)  # Status bar

        self._build_header()

        # Two-zone workbench container
        body = tk.Frame(self, bg=theme.CANVAS)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=0, minsize=360)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_controls_pane(body)
        self._build_workspace_pane(body)
        self._build_status_bar()

    def _build_header(self):
        wrapper = tk.Frame(self, bg=theme.SURFACE)
        wrapper.grid(row=0, column=0, sticky="ew")
        wrapper.columnconfigure(0, weight=1)

        bar = tk.Frame(wrapper, bg=theme.SURFACE, height=50, padx=16, pady=8)
        bar.grid(row=0, column=0, sticky="ew")

        left = tk.Frame(bar, bg=theme.SURFACE)
        left.pack(side="left", fill="x", expand=True)

        tk.Label(
            left,
            text="SPARSE MATRIX ENGINE",
            bg=theme.SURFACE,
            fg=theme.TEXT_PRIMARY,
            font=(theme.FONT_FAMILY, 11, "bold"),
        ).pack(side="left")

        tk.Frame(left, bg=theme.BORDER, width=1, height=20).pack(side="left", padx=12)

        self.id_badge = tk.Label(
            left,
            text="Chưa nạp ma trận",
            bg=theme.BAND,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 9, "bold"),
            padx=9,
            pady=3,
            highlightthickness=1,
            highlightbackground=theme.BORDER_STRONG,
        )
        self.id_badge.pack(side="left")

        self.file_label = tk.Label(
            left,
            text=self._source_label,
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 9),
            padx=10,
        )
        self.file_label.pack(side="left")

        right = tk.Frame(bar, bg=theme.SURFACE)
        right.pack(side="right")

        self.scenario_combo = ttk.Combobox(
            right,
            textvariable=self.scenario_var,
            state="readonly",
            width=34,
        )
        self.scenario_combo.pack(side="left")
        self.scenario_combo.bind("<<ComboboxSelected>>", self._on_scenario_selected)

        tk.Frame(wrapper, bg=theme.BORDER, height=1).grid(row=1, column=0, sticky="ew")

    def _build_controls_pane(self, parent):
        outer = tk.Frame(parent, bg=theme.SURFACE, width=368)
        outer.grid(row=0, column=0, sticky="nsew")
        outer.grid_propagate(False)
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)

        # Scrollable canvas wrapper so 1024x768 remains accessible when COO drawer opens.
        scroll_canvas = tk.Canvas(
            outer, bg=theme.SURFACE, highlightthickness=0, bd=0
        )
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=scrollbar.set)

        scroll_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        # 1 px right divider separating Controls from Workspace
        tk.Frame(outer, bg=theme.BORDER, width=1).grid(row=0, column=2, sticky="ns")

        self.controls_inner = tk.Frame(scroll_canvas, bg=theme.SURFACE)
        inner_win = scroll_canvas.create_window((0, 0), window=self.controls_inner, anchor="nw")

        def _sync_scroll(_event=None):
            scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all"))

        def _sync_width(event):
            scroll_canvas.itemconfigure(inner_win, width=event.width)

        self.controls_inner.bind("<Configure>", _sync_scroll)
        scroll_canvas.bind("<Configure>", _sync_width)

        # Inline Load Error Banner (hidden by default)
        self.load_error_frame = tk.Frame(
            self.controls_inner,
            bg=theme.ERROR_SOFT,
            highlightthickness=1,
            highlightbackground=theme.ERROR,
        )
        err_bar = tk.Frame(self.load_error_frame, bg=theme.ERROR, width=4)
        err_bar.pack(side="left", fill="y")
        err_body = tk.Frame(self.load_error_frame, bg=theme.ERROR_SOFT, padx=10, pady=8)
        err_body.pack(side="left", fill="both", expand=True)

        err_head = tk.Frame(err_body, bg=theme.ERROR_SOFT)
        err_head.pack(fill="x")
        tk.Label(
            err_head,
            text="Lỗi nạp tệp — giữ nguyên ma trận hợp lệ trước đó",
            bg=theme.ERROR_SOFT,
            fg=theme.ERROR,
            font=(theme.FONT_FAMILY, 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=280,
        ).pack(side="left", fill="x", expand=True)
        tk.Button(
            err_head,
            text="✕",
            command=self._hide_load_error,
            bg=theme.ERROR_SOFT,
            fg=theme.ERROR,
            activebackground=theme.ERROR_SOFT,
            relief="flat",
            bd=0,
            font=(theme.FONT_FAMILY, 9, "bold"),
            cursor="hand2",
        ).pack(side="right")

        self.load_error_msg = tk.Label(
            err_body,
            text="",
            bg=theme.ERROR_SOFT,
            fg=theme.ERROR,
            font=(theme.FONT_MONO, 8),
            justify="left",
            anchor="w",
            wraplength=310,
        )
        self.load_error_msg.pack(fill="x", pady=(4, 0))

        self._build_input_section(self.controls_inner)
        self._build_operations_section(self.controls_inner)
        self._build_result_section(self.controls_inner)

    def _build_input_section(self, parent):
        sec = tk.Frame(parent, bg=theme.SURFACE, padx=14, pady=11)
        sec.pack(fill="x")

        head = tk.Frame(sec, bg=theme.SURFACE)
        head.pack(fill="x", pady=(0, 8))
        tk.Label(
            head,
            text="ĐẦU VÀO & LƯU TỆP",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
        ).pack(side="left")
        tk.Label(
            head,
            text="CSV/COO • CSR (.npz)",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 8),
        ).pack(side="right")

        file_row = tk.Frame(sec, bg=theme.SURFACE)
        file_row.pack(fill="x", pady=(0, 8))
        for col_idx in range(3):
            file_row.columnconfigure(col_idx, weight=1, uniform="io_btn")

        ttk.Button(
            file_row,
            text="Mở CSV...",
            command=self._browse_csv,
            style="Secondary.TButton",
            cursor="hand2",
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ttk.Button(
            file_row,
            text="Mở CSR...",
            command=self._browse_csr,
            style="Secondary.TButton",
            cursor="hand2",
        ).grid(row=0, column=1, sticky="ew", padx=2)

        self.save_csr_btn = ttk.Button(
            file_row,
            text="Lưu CSR...",
            command=self._browse_save_csr,
            style="Info.TButton",
            cursor="hand2",
        )
        self.save_csr_btn.grid(row=0, column=2, sticky="ew", padx=(4, 0))

        self.io_feedback_label = tk.Label(
            sec,
            text="",
            bg=theme.SURFACE,
            fg=theme.SUCCESS,
            font=(theme.FONT_MONO, 8),
            justify="left",
            anchor="w",
            wraplength=325,
        )

        self.coo_toggle_row = tk.Frame(sec, bg=theme.SURFACE)
        self.coo_toggle_row.pack(fill="x")
        self.coo_toggle_btn = tk.Button(
            self.coo_toggle_row,
            text="▸ Mở khung nhập COO text",
            command=self._toggle_coo_drawer,
            bg=theme.SURFACE,
            fg=theme.ACCENT,
            activebackground=theme.SURFACE,
            activeforeground=theme.ACCENT_HOVER,
            relief="flat",
            bd=0,
            font=(theme.FONT_FAMILY, 9, "bold"),
            cursor="hand2",
            anchor="w",
            padx=0,
        )
        self.coo_toggle_btn.pack(side="left")
        tk.Label(
            self.coo_toggle_row,
            text="0-based CSV",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 8),
        ).pack(side="right")

        self.coo_drawer = tk.Frame(sec, bg=theme.SURFACE, pady=6)
        tk.Label(
            self.coo_drawer,
            text="Dòng 1: n_rows,n_cols — Các dòng sau: row,col,value",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8),
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        self.coo_text = tk.Text(
            self.coo_drawer,
            height=5,
            wrap="none",
            bg=theme.CANVAS,
            fg=theme.TEXT_PRIMARY,
            font=(theme.FONT_MONO, 9),
            relief="solid",
            bd=1,
        )
        self.coo_text.pack(fill="x", pady=(0, 6))
        ttk.Button(
            self.coo_drawer,
            text="Nạp COO text",
            command=self._load_coo_text,
            style="Secondary.TButton",
            cursor="hand2",
        ).pack(anchor="w")

        tk.Frame(parent, bg=theme.BORDER, height=1).pack(fill="x")

    def _build_operations_section(self, parent):
        sec = tk.Frame(parent, bg=theme.SURFACE, padx=14, pady=12)
        sec.pack(fill="x")

        head = tk.Frame(sec, bg=theme.SURFACE)
        head.pack(fill="x", pady=(0, 8))
        tk.Label(
            head,
            text="PHÉP TOÁN CSR (TRÊN INPUT A)",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
        ).pack(side="left")
        self.op_comp_label = tk.Label(
            head,
            text="O(log k_i)",
            bg=theme.SURFACE,
            fg=theme.SLATE_BLUE,
            font=(theme.FONT_MONO, 8, "bold"),
        )
        self.op_comp_label.pack(side="right")

        # 2x2 operation selector grid
        op_grid = tk.Frame(sec, bg=theme.SURFACE)
        op_grid.pack(fill="x", pady=(0, 8))
        op_grid.columnconfigure(0, weight=1)
        op_grid.columnconfigure(1, weight=1)

        self.op_buttons: dict[str, ttk.Button] = {}
        for idx, op_key in enumerate(OPERATIONS):
            label, short_sub, _, _, _ = OP_META[op_key]
            btn = ttk.Button(
                op_grid,
                text=f"{label}\n{short_sub}",
                command=lambda k=op_key: self._select_op(k),
                style="OpIdle.TButton",
                cursor="hand2",
            )
            btn.grid(
                row=idx // 2,
                column=idx % 2,
                sticky="ew",
                padx=(0 if idx % 2 == 0 else 4, 0),
                pady=(0 if idx < 2 else 4, 0),
            )
            self.op_buttons[op_key] = btn

        self.op_desc_label = tk.Label(
            sec,
            text="",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8),
            justify="left",
            anchor="w",
            wraplength=325,
        )
        self.op_desc_label.pack(fill="x", pady=(0, 8))

        # Conditional Transpose context notice (shown whenever Result A^T is active)
        self.transpose_notice_frame = tk.Frame(
            sec,
            bg=theme.TRANSPOSE_SOFT,
            highlightthickness=1,
            highlightbackground=theme.TRANSPOSE_BORDER,
        )
        tk.Frame(self.transpose_notice_frame, bg=theme.SLATE_BLUE, width=3).pack(
            side="left", fill="y"
        )
        tk.Label(
            self.transpose_notice_frame,
            text=TRANSPOSE_CONTEXT_MSG,
            bg=theme.TRANSPOSE_SOFT,
            fg=theme.SLATE_BLUE,
            font=(theme.FONT_FAMILY, 8, "bold"),
            justify="left",
            anchor="w",
            wraplength=310,
            padx=8,
            pady=6,
        ).pack(side="left", fill="x", expand=True)

        # Dynamic parameter inputs container
        self.params_frame = tk.Frame(sec, bg=theme.SURFACE)
        self.params_frame.pack(fill="x", pady=(0, 10))
        self.params_frame.columnconfigure(1, weight=1)

        self.param_widgets: dict[str, tuple[tk.Label, tk.Entry]] = {}
        for row_idx, (key, caption, var) in enumerate(
            (
                ("i", "Hàng i:", self.i_var),
                ("j", "Cột j:", self.j_var),
                ("x", "Vector x:", self.x_var),
            )
        ):
            lbl = tk.Label(
                self.params_frame,
                text=caption,
                bg=theme.SURFACE,
                fg=theme.TEXT_PRIMARY,
                font=(theme.FONT_FAMILY, 9, "bold"),
            )
            entry = tk.Entry(
                self.params_frame,
                textvariable=var,
                bg=theme.SURFACE,
                fg=theme.TEXT_PRIMARY,
                font=(theme.FONT_MONO, 9),
                relief="solid",
                bd=1,
            )
            entry.bind("<Return>", lambda _e: self._run_operation())
            lbl.grid(row=row_idx, column=0, sticky="w", padx=(0, 8), pady=3)
            entry.grid(row=row_idx, column=1, sticky="ew", pady=3)
            self.param_widgets[key] = (lbl, entry)

        self.no_param_label = tk.Label(
            self.params_frame,
            text="Không cần tham số.",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8),
            anchor="w",
        )
        self.no_param_label.grid(row=3, column=0, columnspan=2, sticky="w", pady=2)

        # Action buttons
        actions = tk.Frame(sec, bg=theme.SURFACE)
        actions.pack(fill="x")
        actions.columnconfigure(0, weight=1)

        self.run_btn = ttk.Button(
            actions,
            text="Chạy phép toán",
            command=self._run_operation,
            style="Accent.TButton",
            cursor="hand2",
        )
        self.run_btn.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        ttk.Button(
            actions,
            text="Đặt lại",
            command=self._reset,
            style="Secondary.TButton",
            cursor="hand2",
        ).grid(row=0, column=1, sticky="ew")

        tk.Frame(parent, bg=theme.BORDER, height=1).pack(fill="x")

    def _build_result_section(self, parent):
        sec = tk.Frame(parent, bg=theme.SURFACE, padx=14, pady=12)
        sec.pack(fill="both", expand=True)

        head = tk.Frame(sec, bg=theme.SURFACE)
        head.pack(fill="x", pady=(0, 6))
        tk.Label(
            head,
            text="KẾT QUẢ PHÉP TOÁN",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
        ).pack(side="left")
        self.result_tag_label = tk.Label(
            head,
            text="Chưa chạy",
            bg=theme.SURFACE,
            fg=theme.SLATE_BLUE,
            font=(theme.FONT_MONO, 8, "bold"),
        )
        self.result_tag_label.pack(side="right")

        self.result_container = tk.Frame(
            sec,
            bg=theme.CANVAS,
            highlightthickness=1,
            highlightbackground=theme.BORDER,
        )
        self.result_container.pack(fill="x")

        self.result_accent_bar = tk.Frame(self.result_container, bg=theme.BORDER, width=3)
        self.result_accent_bar.pack(side="left", fill="y")

        text_wrap = tk.Frame(self.result_container, bg=theme.CANVAS)
        text_wrap.pack(side="left", fill="both", expand=True)
        text_wrap.columnconfigure(0, weight=1)

        self.result_text = tk.Text(
            text_wrap,
            height=4,
            wrap="word",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 9),
            relief="flat",
            bd=0,
            padx=8,
            pady=6,
            state="disabled",
        )
        res_scroll = ttk.Scrollbar(text_wrap, orient="vertical", command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=res_scroll.set)
        self.result_text.grid(row=0, column=0, sticky="nsew")
        res_scroll.grid(row=0, column=1, sticky="ns")

        self.result_time_label = tk.Label(
            sec,
            text="",
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 8),
            anchor="w",
            justify="left",
            wraplength=325,
        )
        self.result_time_label.pack(fill="x", pady=(6, 0))

        self.result_verify_label = tk.Label(
            sec,
            text="",
            bg=theme.SURFACE,
            fg=theme.SLATE_BLUE,
            font=(theme.FONT_MONO, 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=325,
        )
        self.result_verify_label.pack(fill="x", pady=(2, 0))

    def _build_workspace_pane(self, parent):
        ws = tk.Frame(parent, bg=theme.CANVAS)
        ws.grid(row=0, column=1, sticky="nsew")
        ws.columnconfigure(0, weight=1)
        ws.rowconfigure(0, weight=0)  # KPI strip
        ws.rowconfigure(1, weight=0)  # Tab-ready bar
        ws.rowconfigure(2, weight=1)  # Active tab stage

        # KPI Strip (4 equal metrics)
        kpi_wrap = tk.Frame(ws, bg=theme.SURFACE)
        kpi_wrap.grid(row=0, column=0, sticky="ew")
        kpi_wrap.columnconfigure(0, weight=1)

        kpi_grid = tk.Frame(kpi_wrap, bg=theme.SURFACE)
        kpi_grid.grid(row=0, column=0, sticky="ew")

        self.kpi_values: dict[str, tk.Label] = {}
        self.kpi_sub_values: dict[str, tk.Label] = {}
        kpi_defs = (
            ("dimensions", "Kích thước (m × n)"),
            ("nnz", "Số phần tử ≠ 0 (NNZ)"),
            ("density", "Mật độ (Density)"),
            ("csr_storage", "CSR Storage (≠ RSS)"),
        )
        for col_idx, (key, title) in enumerate(kpi_defs):
            kpi_grid.columnconfigure(col_idx * 2, weight=1)
            cell = tk.Frame(kpi_grid, bg=theme.SURFACE, padx=8, pady=8)
            cell.grid(row=0, column=col_idx * 2, sticky="nsew")
            tk.Label(
                cell,
                text=title,
                bg=theme.SURFACE,
                fg=theme.TEXT_SECONDARY,
                font=(theme.FONT_FAMILY, 8, "bold"),
                anchor="w",
            ).pack(fill="x")
            val_lbl = tk.Label(
                cell,
                text="—",
                bg=theme.SURFACE,
                fg=theme.TEXT_PRIMARY,
                font=(theme.FONT_MONO, 11, "bold"),
                anchor="w",
            )
            val_lbl.pack(fill="x", pady=(2, 0))
            sub_lbl = tk.Label(
                cell,
                text="",
                bg=theme.SURFACE,
                fg=theme.TEXT_SECONDARY,
                font=(theme.FONT_MONO, 7),
                anchor="w",
            )
            sub_lbl.pack(fill="x")
            self.kpi_values[key] = val_lbl
            self.kpi_sub_values[key] = sub_lbl
            if col_idx < len(kpi_defs) - 1:
                tk.Frame(kpi_grid, bg=theme.BORDER, width=1).grid(
                    row=0, column=col_idx * 2 + 1, sticky="ns"
                )

        tk.Frame(kpi_wrap, bg=theme.BORDER, height=1).grid(row=1, column=0, sticky="ew")

        # Workspace Tab Bar (1. Nonzero Pattern | 2. CSR Inspector | 3. Dense vs CSR Storage)
        tab_bar_wrap = tk.Frame(ws, bg=theme.BAND)
        tab_bar_wrap.grid(row=1, column=0, sticky="ew")
        tab_bar_wrap.columnconfigure(0, weight=1)

        tab_bar = tk.Frame(tab_bar_wrap, bg=theme.BAND, padx=6)
        tab_bar.grid(row=0, column=0, sticky="ew")

        self.tab_buttons: dict[str, tuple[tk.Frame, tk.Button, tk.Frame]] = {}
        for tab_key, tab_text in (
            ("pattern", "1. Nonzero Pattern"),
            ("csr", "2. CSR Inspector"),
            ("storage", "3. Dense vs CSR"),
        ):
            holder = tk.Frame(tab_bar, bg=theme.BAND)
            holder.pack(side="left", padx=(0, 2))
            btn = tk.Button(
                holder,
                text=tab_text,
                command=lambda k=tab_key: self._switch_tab(k),
                bg=theme.BAND,
                fg=theme.TEXT_SECONDARY,
                activebackground=theme.SURFACE,
                activeforeground=theme.TEXT_PRIMARY,
                relief="flat",
                bd=0,
                padx=6,
                pady=8,
                font=(theme.FONT_FAMILY, 9, "bold"),
                cursor="hand2",
            )
            btn.pack()
            underline = tk.Frame(holder, bg=theme.BAND, height=3)
            underline.pack(fill="x")
            self.tab_buttons[tab_key] = (holder, btn, underline)

        self.viz_status_label = tk.Label(
            tab_bar,
            text="Chưa nạp ma trận",
            bg=theme.BAND,
            fg=theme.SLATE_BLUE,
            font=(theme.FONT_MONO, 8, "bold"),
        )
        self.viz_status_label.pack(side="right", pady=8)

        tk.Frame(tab_bar_wrap, bg=theme.BORDER, height=1).grid(row=1, column=0, sticky="ew")

        # Main Stage Container (hosts Tab 1: Nonzero Pattern, Tab 2: CSR Inspector, Tab 3: Dense vs CSR Storage)
        self.stage_frame = tk.Frame(ws, bg=theme.SURFACE, padx=14, pady=12)
        self.stage_frame.grid(row=2, column=0, sticky="nsew")
        self.stage_frame.columnconfigure(0, weight=1)
        self.stage_frame.rowconfigure(0, weight=1)

        # Tab 1 View: Nonzero Pattern
        self.pattern_view = tk.Frame(self.stage_frame, bg=theme.SURFACE)
        self.pattern_view.grid(row=0, column=0, sticky="nsew")
        self.pattern_view.columnconfigure(0, weight=1)
        self.pattern_view.rowconfigure(0, weight=1)

        self.figure = Figure(figsize=(7.2, 5.0), dpi=100)
        self.figure.patch.set_facecolor(theme.CANVAS)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.pattern_view)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        self.empty_stage_label = tk.Label(
            self.pattern_view,
            text="Chưa có ma trận nào được nạp.\nChọn 'Mở CSV...', 'Mở CSR...', kịch bản mẫu trên thanh tiêu đề, hoặc nhập COO text.",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 10),
            justify="center",
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            padx=24,
            pady=24,
        )
        self.empty_stage_label.grid(row=0, column=0, sticky="nsew")

        # Tab 2 View: CSR Inspector + Row Tracer
        self.csr_view = tk.Frame(self.stage_frame, bg=theme.SURFACE)
        self.csr_view.columnconfigure(0, weight=1)
        self.csr_view.rowconfigure(0, weight=1)
        self._build_csr_inspector_view(self.csr_view)

        # Tab 3 View: Dense vs CSR Storage
        self.storage_view = tk.Frame(self.stage_frame, bg=theme.SURFACE)
        self.storage_view.columnconfigure(0, weight=1)
        self.storage_view.rowconfigure(0, weight=1)
        self._storage_bar_state = {"csr_ratio": 0.0, "dense_ratio": 0.0, "csr_color": theme.ACCENT}
        self._build_storage_view(self.storage_view)

        self.tab_views = {
            "pattern": self.pattern_view,
            "csr": self.csr_view,
            "storage": self.storage_view,
        }

        self._switch_tab("pattern")

    def _build_csr_inspector_view(self, parent):
        # Empty state overlay for CSR Inspector
        self.csr_empty_label = tk.Label(
            parent,
            text="Chưa có ma trận nào được nạp.\nNạp ma trận để kiểm tra 3 mảng CSR và truy vết từng hàng.",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 10),
            justify="center",
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            padx=24,
            pady=24,
        )
        self.csr_empty_label.grid(row=0, column=0, sticky="nsew")

        # Populated CSR Inspector content
        self.csr_content = tk.Frame(parent, bg=theme.SURFACE)
        self.csr_content.grid(row=0, column=0, sticky="nsew")
        self.csr_content.columnconfigure(0, weight=1)

        # Row Tracer & Identity Header Box
        self.tracer_bar = tk.Frame(
            self.csr_content,
            bg=theme.INFO_SOFT,
            highlightthickness=1,
            highlightbackground=theme.INFO_BORDER,
            padx=12,
            pady=10,
        )
        self.tracer_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.tracer_bar.columnconfigure(0, weight=1)

        top_row = tk.Frame(self.tracer_bar, bg=theme.INFO_SOFT)
        top_row.grid(row=0, column=0, sticky="ew")
        self.tracer_top_row = top_row

        self.csr_identity_label = tk.Label(
            top_row,
            text="Đang kiểm tra: Input A",
            bg=theme.INFO_SOFT,
            fg=theme.SLATE_BLUE,
            font=(theme.FONT_MONO, 10, "bold"),
            anchor="w",
        )
        self.csr_identity_label.pack(side="left")

        self.tracer_controls_frame = tk.Frame(top_row, bg=theme.INFO_SOFT)
        self.tracer_controls_frame.pack(side="right")

        self.tracer_error_label = tk.Label(
            self.tracer_bar,
            text="",
            bg=theme.INFO_SOFT,
            fg=theme.ERROR,
            font=(theme.FONT_MONO, 8, "bold"),
            anchor="w",
        )
        self.tracer_error_label.grid(row=1, column=0, sticky="ew")

        self.tracer_readout = tk.Text(
            self.tracer_bar,
            height=4,
            wrap="word",
            bg=theme.SURFACE,
            fg=theme.TEXT_PRIMARY,
            font=(theme.FONT_MONO, 9),
            relief="solid",
            bd=1,
            padx=8,
            pady=6,
            state="disabled",
        )
        self.tracer_readout.grid(row=2, column=0, sticky="ew", pady=(6, 0))

        # Three CSR Array Bands (row_ptr, col_idx, values)
        self.csr_bands: dict[str, dict] = {}
        band_specs = (
            (
                "row_ptr",
                "Mốc bắt đầu và kết thúc của từng hàng trong CSR.",
                theme.CANVAS,
                True,
            ),
            (
                "col_idx",
                "Chỉ số cột tăng nghiêm ngặt trong mỗi hàng.",
                theme.CANVAS,
                False,
            ),
            (
                "values",
                "Giá trị khác 0 hữu hạn tương ứng.",
                theme.SURFACE,
                False,
            ),
        )
        for idx, (arr_name, hint, bg_color, has_accent_bar) in enumerate(band_specs, start=1):
            band = tk.Frame(
                self.csr_content,
                bg=bg_color,
                highlightthickness=1,
                highlightbackground=theme.BORDER,
            )
            band.grid(row=idx, column=0, sticky="ew", pady=(0, 8))
            band.columnconfigure(1 if has_accent_bar else 0, weight=0, minsize=215)
            band.columnconfigure(2 if has_accent_bar else 1, weight=1)

            accent_bar = None
            col_offset = 0
            if has_accent_bar:
                accent_bar = tk.Frame(band, bg=theme.INFO, width=4)
                accent_bar.grid(row=0, column=0, sticky="ns")
                col_offset = 1

            left = tk.Frame(band, bg=bg_color, padx=12, pady=10)
            left.grid(row=0, column=col_offset, sticky="nsew")
            tk.Label(
                left,
                text=arr_name,
                bg=bg_color,
                fg=theme.TEXT_PRIMARY,
                font=(theme.FONT_MONO, 11, "bold"),
                anchor="w",
            ).pack(fill="x")
            meta_lbl = tk.Label(
                left,
                text="dtype=— • len=0",
                bg=bg_color,
                fg=theme.SLATE_BLUE,
                font=(theme.FONT_MONO, 8, "bold"),
                anchor="w",
            )
            meta_lbl.pack(fill="x", pady=(2, 2))
            tk.Label(
                left,
                text=hint,
                bg=bg_color,
                fg=theme.TEXT_SECONDARY,
                font=(theme.FONT_FAMILY, 8),
                anchor="w",
                justify="left",
                wraplength=195,
            ).pack(fill="x")

            right = tk.Frame(band, bg=bg_color, padx=10, pady=10)
            right.grid(row=0, column=col_offset + 1, sticky="nsew")
            right.columnconfigure(0, weight=1)

            cells_frame = tk.Frame(right, bg=bg_color)
            preview_text = tk.Text(
                right,
                height=2,
                wrap="word",
                bg=theme.SURFACE,
                fg=theme.TEXT_PRIMARY,
                font=(theme.FONT_MONO, 9),
                relief="solid",
                bd=1,
                padx=8,
                pady=5,
                state="disabled",
            )
            trunc_lbl = tk.Label(
                right,
                text="",
                bg=bg_color,
                fg=theme.TEXT_SECONDARY,
                font=(theme.FONT_FAMILY, 8),
                anchor="w",
                justify="left",
            )

            self.csr_bands[arr_name] = {
                "band": band,
                "bg": bg_color,
                "accent_bar": accent_bar,
                "meta_lbl": meta_lbl,
                "right": right,
                "cells_frame": cells_frame,
                "preview_text": preview_text,
                "trunc_lbl": trunc_lbl,
            }

    def _build_storage_view(self, parent):
        # Empty state overlay
        self.storage_empty_label = tk.Label(
            parent,
            text="Chưa có ma trận nào được nạp.\nNạp ma trận để so sánh bộ nhớ mảng lý thuyết giữa CSR và Dense (float64).",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 10),
            justify="center",
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            padx=24,
            pady=24,
        )
        self.storage_empty_label.grid(row=0, column=0, sticky="nsew")

        # Scrollable container for storage comparison so 1024x700 never clips RSS/timing
        storage_scroll_outer = tk.Frame(parent, bg=theme.SURFACE)
        storage_scroll_outer.grid(row=0, column=0, sticky="nsew")
        storage_scroll_outer.rowconfigure(0, weight=1)
        storage_scroll_outer.columnconfigure(0, weight=1)

        storage_canvas = tk.Canvas(
            storage_scroll_outer, bg=theme.SURFACE, highlightthickness=0, bd=0
        )
        storage_scrollbar = ttk.Scrollbar(
            storage_scroll_outer, orient="vertical", command=storage_canvas.yview
        )
        storage_canvas.configure(yscrollcommand=storage_scrollbar.set)
        storage_canvas.grid(row=0, column=0, sticky="nsew")
        storage_scrollbar.grid(row=0, column=1, sticky="ns")

        self.storage_content = tk.Frame(storage_canvas, bg=theme.SURFACE)
        self.storage_content.columnconfigure(0, weight=1)
        storage_win = storage_canvas.create_window(
            (0, 0), window=self.storage_content, anchor="nw"
        )

        # 1. Identity bar (stacked cleanly so scale note never collides at 1024px)
        self.storage_id_bar = tk.Frame(
            self.storage_content,
            bg=theme.INFO_SOFT,
            highlightthickness=1,
            highlightbackground=theme.INFO_BORDER,
            padx=12,
            pady=8,
        )
        self.storage_id_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.storage_identity_label = tk.Label(
            self.storage_id_bar,
            text="Đang so sánh bộ nhớ: Input A",
            bg=theme.INFO_SOFT,
            fg=theme.SLATE_BLUE,
            font=(theme.FONT_MONO, 10, "bold"),
            anchor="w",
        )
        self.storage_identity_label.pack(fill="x")
        self.storage_scale_label = tk.Label(
            self.storage_id_bar,
            text="",
            bg=theme.INFO_SOFT,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=580,
        )
        self.storage_scale_label.pack(fill="x", pady=(2, 0))

        # 2. Side-by-side CSR vs Dense panels with horizontal bars
        pair = tk.Frame(self.storage_content, bg=theme.SURFACE)
        pair.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        pair.columnconfigure(0, weight=1, uniform="st_pair")
        pair.columnconfigure(1, weight=1, uniform="st_pair")

        # CSR Panel
        csr_panel = tk.Frame(
            pair,
            bg=theme.CANVAS,
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            padx=12,
            pady=10,
        )
        csr_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        st_csr_title = tk.Label(
            csr_panel,
            text="CSR Array Storage (row_ptr + col_idx + values)",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=260,
        )
        st_csr_title.pack(fill="x")
        self.st_csr_val = tk.Label(
            csr_panel,
            text="—",
            bg=theme.CANVAS,
            fg=theme.ACCENT,
            font=(theme.FONT_MONO, 15, "bold"),
            anchor="w",
        )
        self.st_csr_val.pack(fill="x", pady=(4, 2))
        self.st_csr_breakdown = tk.Label(
            csr_panel,
            text="",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 8),
            anchor="w",
            justify="left",
            wraplength=260,
        )
        self.st_csr_breakdown.pack(fill="x", pady=(0, 8))
        self.st_csr_canvas = tk.Canvas(
            csr_panel,
            height=22,
            bg=theme.BAND,
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            bd=0,
        )
        self.st_csr_canvas.pack(fill="x")
        self.st_csr_canvas.bind("<Configure>", lambda _e: self._draw_storage_bars())

        # Dense Panel
        dense_panel = tk.Frame(
            pair,
            bg=theme.CANVAS,
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            padx=12,
            pady=10,
        )
        dense_panel.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        st_dense_title = tk.Label(
            dense_panel,
            text="Dense Theoretical Storage (float64 — không cấp phát)",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=260,
        )
        st_dense_title.pack(fill="x")
        self.st_dense_val = tk.Label(
            dense_panel,
            text="—",
            bg=theme.CANVAS,
            fg=theme.TEXT_PRIMARY,
            font=(theme.FONT_MONO, 15, "bold"),
            anchor="w",
        )
        self.st_dense_val.pack(fill="x", pady=(4, 2))
        self.st_dense_formula = tk.Label(
            dense_panel,
            text="",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 8),
            anchor="w",
            justify="left",
            wraplength=260,
        )
        self.st_dense_formula.pack(fill="x", pady=(0, 8))
        self.st_dense_canvas = tk.Canvas(
            dense_panel,
            height=22,
            bg=theme.BAND,
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            bd=0,
        )
        self.st_dense_canvas.pack(fill="x")
        self.st_dense_canvas.bind("<Configure>", lambda _e: self._draw_storage_bars())

        # 3. Memory Saved / Additional Storage + Compression Ratio strip
        summary = tk.Frame(self.storage_content, bg=theme.SURFACE)
        summary.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        summary.columnconfigure(0, weight=1, uniform="st_sum")
        summary.columnconfigure(1, weight=1, uniform="st_sum")

        self.st_delta_card = tk.Frame(
            summary,
            bg=theme.CANVAS,
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            padx=12,
            pady=10,
        )
        self.st_delta_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.st_delta_heading = tk.Label(
            self.st_delta_card,
            text="Bộ nhớ tiết kiệm (Memory Saved)",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
            anchor="w",
        )
        self.st_delta_heading.pack(fill="x")
        self.st_delta_val = tk.Label(
            self.st_delta_card,
            text="—",
            bg=theme.CANVAS,
            fg=theme.SUCCESS,
            font=(theme.FONT_MONO, 13, "bold"),
            anchor="w",
        )
        self.st_delta_val.pack(fill="x", pady=(3, 0))
        self.st_delta_sub = tk.Label(
            self.st_delta_card,
            text="",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 8),
            anchor="w",
        )
        self.st_delta_sub.pack(fill="x", pady=(1, 0))

        ratio_card = tk.Frame(
            summary,
            bg=theme.CANVAS,
            highlightthickness=1,
            highlightbackground=theme.BORDER,
            padx=12,
            pady=10,
        )
        ratio_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(
            ratio_card,
            text="Tỉ số nén (Dense / CSR)",
            bg=theme.CANVAS,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.st_ratio_val = tk.Label(
            ratio_card,
            text="—",
            bg=theme.CANVAS,
            fg=theme.TEXT_PRIMARY,
            font=(theme.FONT_MONO, 13, "bold"),
            anchor="w",
        )
        self.st_ratio_val.pack(fill="x", pady=(3, 0))

        # 4. Educational explanation box
        verdict_wrap = tk.Frame(
            self.storage_content,
            bg=theme.CANVAS,
            highlightthickness=1,
            highlightbackground=theme.BORDER,
        )
        verdict_wrap.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        tk.Frame(verdict_wrap, bg=theme.INFO, width=4).pack(side="left", fill="y")
        self.st_explanation_label = tk.Label(
            verdict_wrap,
            text="",
            bg=theme.CANVAS,
            fg=theme.TEXT_PRIMARY,
            font=(theme.FONT_FAMILY, 9),
            justify="left",
            anchor="w",
            wraplength=580,
            padx=12,
            pady=8,
        )
        self.st_explanation_label.pack(side="left", fill="x", expand=True)

        # 4b. Process RSS & Small-Matrix Dense vs CSR Timing Evidence
        runtime_card = tk.Frame(
            self.storage_content,
            bg=theme.INFO_SOFT,
            highlightthickness=1,
            highlightbackground=theme.INFO_BORDER,
            padx=12,
            pady=8,
        )
        runtime_card.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        tk.Label(
            runtime_card,
            text="Bằng chứng Runtime: Process RSS & Thời gian matvec (CSR vs NumPy Dense)",
            bg=theme.INFO_SOFT,
            fg=theme.SLATE_BLUE,
            font=(theme.FONT_FAMILY, 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.st_rss_label = tk.Label(
            runtime_card,
            text="",
            bg=theme.INFO_SOFT,
            fg=theme.TEXT_PRIMARY,
            font=(theme.FONT_MONO, 8),
            anchor="w",
            justify="left",
            wraplength=580,
        )
        self.st_rss_label.pack(fill="x", pady=(3, 2))
        self.st_timing_label = tk.Label(
            runtime_card,
            text="Chạy matvec(x) trên ma trận nhỏ (m×n ≤ 40,000) để đo so sánh thời gian CSR vs NumPy Dense.",
            bg=theme.INFO_SOFT,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 8),
            anchor="w",
            justify="left",
            wraplength=580,
        )
        self.st_timing_label.pack(fill="x")

        # 5. Mandatory Disclaimer footer
        disclaimer_wrap = tk.Frame(self.storage_content, bg=theme.SURFACE)
        disclaimer_wrap.grid(row=5, column=0, sticky="ew", pady=(0, 6))
        tk.Frame(disclaimer_wrap, bg=theme.BORDER, height=1).pack(fill="x", pady=(0, 6))
        self.st_disclaimer_label = tk.Label(
            disclaimer_wrap,
            text=STORAGE_DISCLAIMER,
            bg=theme.SURFACE,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8),
            justify="left",
            anchor="w",
            wraplength=580,
        )
        self.st_disclaimer_label.pack(fill="x")

        def _sync_storage_scroll(_event=None):
            storage_canvas.configure(scrollregion=storage_canvas.bbox("all"))

        def _sync_storage_width(event):
            w = max(event.width, 320)
            storage_canvas.itemconfigure(storage_win, width=w)
            full_wrap = max(w - 36, 260)
            half_wrap = max((w - 64) // 2, 180)
            self.storage_scale_label.configure(wraplength=full_wrap)
            self.st_explanation_label.configure(wraplength=full_wrap)
            self.st_rss_label.configure(wraplength=full_wrap)
            self.st_timing_label.configure(wraplength=full_wrap)
            self.st_disclaimer_label.configure(wraplength=full_wrap)
            st_csr_title.configure(wraplength=half_wrap)
            self.st_csr_breakdown.configure(wraplength=half_wrap)
            st_dense_title.configure(wraplength=half_wrap)
            self.st_dense_formula.configure(wraplength=half_wrap)

        self.storage_content.bind("<Configure>", _sync_storage_scroll)
        storage_canvas.bind("<Configure>", _sync_storage_width)
        # Keep empty overlay above scroll container until a matrix is loaded
        self.storage_empty_label.lift()

    def _draw_storage_bars(self):
        """Redraw horizontal comparison bars using the shared scale ratio."""
        state = self._storage_bar_state
        for canvas, ratio, fill_color in (
            (self.st_csr_canvas, state["csr_ratio"], state["csr_color"]),
            (self.st_dense_canvas, state["dense_ratio"], theme.TEXT_SECONDARY),
        ):
            canvas.delete("all")
            width = max(canvas.winfo_width(), 1)
            height = max(canvas.winfo_height(), 22)
            if ratio > 0.0:
                bar_w = max(6, int(round(width * ratio)))
                canvas.create_rectangle(0, 0, bar_w, height, fill=fill_color, outline="")

    def _switch_tab(self, tab_key: str):
        """Switch between Tab 1, Tab 2, and Tab 3 without resetting Row Tracer."""
        self._active_tab = tab_key
        for key, (holder, btn, underline) in self.tab_buttons.items():
            if key == tab_key:
                holder.configure(bg=theme.SURFACE)
                btn.configure(bg=theme.SURFACE, fg=theme.ACCENT)
                underline.configure(bg=theme.ACCENT)
            else:
                holder.configure(bg=theme.BAND)
                btn.configure(bg=theme.BAND, fg=theme.TEXT_SECONDARY)
                underline.configure(bg=theme.BAND)

        for key, view in self.tab_views.items():
            if key == tab_key:
                view.grid(row=0, column=0, sticky="nsew")
            else:
                view.grid_remove()

    def _build_status_bar(self):
        wrap = tk.Frame(self, bg=theme.BAND)
        wrap.grid(row=2, column=0, sticky="ew")
        wrap.columnconfigure(0, weight=1)

        tk.Frame(wrap, bg=theme.BORDER, height=1).grid(row=0, column=0, sticky="ew")
        tk.Label(
            wrap,
            textvariable=self.status_var,
            bg=theme.BAND,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_MONO, 8),
            anchor="w",
            padx=14,
            pady=4,
        ).grid(row=1, column=0, sticky="ew")

    # ------------------------------------------------------------------
    # Data loading (CSV, Demo Scenarios, COO Text)
    # ------------------------------------------------------------------

    def _populate_scenarios(self):
        scenarios = discover_demo_scenarios()
        self._demo_map = dict(scenarios)
        if scenarios:
            self.scenario_combo.configure(
                values=[label for label, _ in scenarios],
                state="readonly",
            )
            self.scenario_var.set("Chọn kịch bản mẫu (demo_cases)...")
        else:
            self.scenario_combo.configure(values=(), state="disabled")
            self.scenario_var.set("Không tìm thấy demo_cases/")

    def _toggle_coo_drawer(self):
        self._coo_open = not self._coo_open
        if self._coo_open:
            self.coo_drawer.pack(fill="x")
            self.coo_toggle_btn.configure(text="▾ Thu gọn khung nhập COO text")
        else:
            self.coo_drawer.pack_forget()
            self.coo_toggle_btn.configure(text="▸ Mở khung nhập COO text")

    def _browse_csv(self):
        path = filedialog.askopenfilename(
            title="Chọn tệp CSV ma trận thưa (0-based COO)",
            filetypes=(("CSV files", "*.csv"),),
        )
        if not path:
            return
        self._load_from_path(Path(path), display_source=path)

    def _browse_csr(self):
        path = filedialog.askopenfilename(
            title="Chọn tệp CSR (.npz)",
            filetypes=(("CSR NPZ files", "*.npz"), ("All files", "*.*")),
        )
        if not path:
            return
        self._load_csr_from_npz(Path(path), display_source=path)

    def _load_csr_from_npz(self, path: str | Path, display_source: str | None = None):
        source = display_source if display_source is not None else str(path)
        try:
            check_npz_uncompressed_budget(path)
            new_matrix = load_csr(path)
        except (OSError, ValueError, TypeError, IndexError, MemoryError, OverflowError) as exc:
            self._show_load_error(exc)
            return
        self._accept_loaded_matrix(new_matrix, source, pipeline_label="load_csr() (.npz)")

    def _browse_save_csr(self):
        displayed = self.matrix_state.displayed_matrix
        if displayed is None:
            self._show_io_feedback(
                "Chưa có ma trận để lưu. Vui lòng nạp ma trận trước.",
                is_error=True,
            )
            return

        default_name = "result_AT.npz" if self._is_transpose_displayed() else "input_A.npz"
        path = filedialog.asksaveasfilename(
            title="Lưu ma trận CSR (.npz)",
            defaultextension=".npz",
            initialfile=default_name,
            filetypes=(("CSR NPZ files", "*.npz"), ("All files", "*.*")),
        )
        if not path:
            return
        self._save_displayed_csr(Path(path))

    def _save_displayed_csr(self, path: str | Path) -> bool:
        displayed = self.matrix_state.displayed_matrix
        if displayed is None:
            self._show_io_feedback(
                "Chưa có ma trận để lưu. Vui lòng nạp ma trận trước.",
                is_error=True,
            )
            return False

        identity = "Result Aᵀ" if self._is_transpose_displayed() else "Input A"
        try:
            save_csr(path, displayed)
        except (OSError, TypeError, ValueError) as exc:
            detail = f"Lỗi lưu {identity}: {type(exc).__name__}: {exc}"
            self._show_io_feedback(detail, is_error=True)
            return False

        msg = f"Đã lưu {identity} thành công ({Path(path).name})."
        self._show_io_feedback(msg, is_error=False)
        return True

    def _show_io_feedback(self, message: str, *, is_error: bool):
        fg = theme.ERROR if is_error else theme.SUCCESS
        self.io_feedback_label.configure(text=message, fg=fg)
        if not self.io_feedback_label.winfo_ismapped():
            self.io_feedback_label.pack(fill="x", pady=(0, 6), before=self.coo_toggle_row)
        self.status_var.set(message)

    def _clear_io_feedback(self):
        self.io_feedback_label.configure(text="")
        if self.io_feedback_label.winfo_ismapped():
            self.io_feedback_label.pack_forget()

    def _on_scenario_selected(self, _event=None):
        label = self.scenario_var.get()
        csv_path = self._demo_map.get(label)
        if csv_path is None:
            self._show_load_error(FileNotFoundError(f"Không tìm thấy tệp kịch bản: {label}"))
            return
        self._load_from_path(
            csv_path,
            display_source=f"demo_cases/{csv_path.name}",
            scenario_label=label,
        )

    def _load_from_path(
        self,
        path: Path,
        display_source: str,
        scenario_label: str | None = None,
    ):
        try:
            new_matrix = load_csr_from_csv(path)
        except (OSError, UnicodeDecodeError, ValueError, IndexError, MemoryError, OverflowError) as exc:
            self._show_load_error(exc)
            return
        self._accept_loaded_matrix(
            new_matrix,
            display_source,
            scenario_label=scenario_label,
        )

    def _load_coo_text(self):
        content = self.coo_text.get("1.0", "end-1c")
        try:
            new_matrix = load_csr_from_coo_text(content)
        except (OSError, UnicodeDecodeError, ValueError, IndexError, MemoryError, OverflowError) as exc:
            self._show_load_error(exc)
            return
        self._accept_loaded_matrix(new_matrix, "COO text input")

    def _accept_loaded_matrix(
        self,
        matrix: CSRMatrix,
        source_label: str,
        pipeline_label: str = "read_coo() → CSRMatrix.from_coo()",
        scenario_label: str | None = None,
    ):
        # Replace MatrixState only after parsing and CSR construction succeeded.
        self.matrix_state.load_success(matrix)
        self._source_label = source_label
        if scenario_label is not None:
            self._last_valid_scenario = scenario_label
        else:
            self._last_valid_scenario = "Chọn kịch bản mẫu (demo_cases)..."
        if "scenario_var" in self.__dict__:
            self.scenario_var.set(self._last_valid_scenario)
        self._highlight_cells = ()
        self._highlight_row = None
        self._traced_row = None
        self._row_hl_source = "op"
        self._last_dense_bench = None
        self.row_spin_var.set("0")
        self.i_var.set("")
        self.j_var.set("")
        self.x_var.set("")
        self._hide_load_error()
        self._clear_io_feedback()
        self._set_result_box(
            "idle",
            "Đã nạp",
            f"Đã nạp {source_label} ({matrix.n_rows:,} × {matrix.n_cols:,}, NNZ = {matrix.nnz:,}).\nSẵn sàng chạy phép toán.",
            pipeline_label,
        )
        self._refresh_all()
        self.status_var.set(f"Đã nạp ma trận thành công: {source_label}.")

    def _show_load_error(self, error: Exception):
        # Keep existing valid MatrixState, KPIs, scenario selector and visualization intact.
        if "scenario_var" in self.__dict__ and "_last_valid_scenario" in self.__dict__:
            self.scenario_var.set(self._last_valid_scenario)
        detail = f"{type(error).__name__}: {error}"
        self.load_error_msg.configure(text=detail)
        if not self.load_error_frame.winfo_ismapped():
            children = self.controls_inner.winfo_children()
            if len(children) > 1:
                self.load_error_frame.pack(
                    fill="x", padx=12, pady=(10, 4), before=children[1]
                )
            else:
                self.load_error_frame.pack(fill="x", padx=12, pady=(10, 4))
        self.status_var.set(f"Lỗi nạp tệp: {detail}")

    def _hide_load_error(self):
        if self.load_error_frame.winfo_ismapped():
            self.load_error_frame.pack_forget()

    # ------------------------------------------------------------------
    # Operations & Reset
    # ------------------------------------------------------------------

    def _select_op(self, op_key: str):
        self._selected_op = op_key
        _, _, comp, desc, needed = OP_META[op_key]
        self.op_comp_label.configure(text=comp)
        self.op_desc_label.configure(text=desc)

        for key, btn in self.op_buttons.items():
            btn.configure(style="OpActive.TButton" if key == op_key else "OpIdle.TButton")

        for key, (lbl, entry) in self.param_widgets.items():
            if key in needed:
                lbl.grid()
                entry.grid()
            else:
                lbl.grid_remove()
                entry.grid_remove()

        if needed:
            self.no_param_label.grid_remove()
        else:
            self.no_param_label.grid()

    def _run_operation(self):
        matrix = self.matrix_state.input_matrix
        if matrix is None:
            self._set_result_box(
                "error",
                "Chưa có ma trận",
                "Vui lòng nạp tệp CSV, kịch bản mẫu hoặc COO text trước khi chạy phép toán.",
                "",
            )
            self.status_var.set("Không thể chạy phép toán: chưa nạp ma trận.")
            return

        op = self._selected_op
        was_transpose = self._is_transpose_displayed()
        # Step 1: clear previous result BEFORE parsing or executing.
        self.matrix_state.begin_operation()
        self._highlight_cells = ()
        self._highlight_row = None
        if was_transpose:
            # Displayed matrix reverted from Result A^T to Input A -> clear stale Row Tracer.
            self._traced_row = None
            self.row_spin_var.set("0")
        self._hide_load_error()

        started = time.perf_counter()
        self._last_dense_bench = None
        try:
            # Step 2 & 3: parse GUI parameters and call public CSRMatrix API on Input A.
            ref_kwargs: dict = {}
            if op == "get":
                i = parse_int_param(self.i_var.get(), "Hàng i")
                j = parse_int_param(self.j_var.get(), "Cột j")
                result = matrix.get(i, j)
                self._highlight_cells = ((i, j),)
                tag = f"get({i}, {j})"
                output = f"A[{i}, {j}] = {result:g}"
                box_kind = "ok"
                ref_kwargs = {"i": i, "j": j}
            elif op == "row_sum":
                i = parse_int_param(self.i_var.get(), "Hàng i")
                result = matrix.row_sum(i)
                self._highlight_row = i
                self._row_hl_source = "op"
                tag = f"row_sum({i})"
                output = f"Tổng hàng {i} = {result:g}"
                box_kind = "ok"
                ref_kwargs = {"i": i}
            elif op == "matvec":
                vector = parse_vector_text(self.x_var.get())
                result = matrix.matvec(vector)
                tag = "matvec(x)"
                output = (
                    f"y = A × x = {format_array_preview(result)}\n"
                    f"Tổng số phần tử kết quả: {len(result):,}"
                )
                box_kind = "ok"
                ref_kwargs = {"x": vector}
            elif op == "transpose":
                result = matrix.transpose()
                # Displayed matrix switches from Input A to Result A^T -> clear stale Row Tracer.
                self._traced_row = None
                self.row_spin_var.set("0")
                metrics_t = compute_matrix_metrics(result)
                tag = "transpose() → Aᵀ"
                output = (
                    f"Hoàn tất Result Aᵀ ({metrics_t['dimensions']}, NNZ = {metrics_t['nnz']}).\n"
                    f"CSR Array Storage: {metrics_t['csr_storage_label']}. Input A gốc không đổi."
                )
                box_kind = "transpose"
            else:
                raise ValueError(f"Phép toán không được hỗ trợ: {op}")

            elapsed = time.perf_counter() - started
            # Step 4: commit CSR result first (never replaced by reference calculation).
            self.matrix_state.complete_operation(result)

            # Independent reference check (small matrices m*n <= 40,000 only).
            ver = verify_operation_against_reference(matrix, op, result, **ref_kwargs)
            verify_text = f"Kiểm chứng đối chiếu: {ver['reason']}"
            time_line = f"Thời gian thực thi CSR: {elapsed:.6f} s"

            if op == "matvec":
                bench = benchmark_matvec_dense_vs_csr(matrix, ref_kwargs["x"])
                self._last_dense_bench = bench
                if bench["available"]:
                    time_line = (
                        f"CSR median ({bench['repeat']}×): {bench['csr_median_s'] * 1000:.3f} ms  |  "
                        f"NumPy Dense: {bench['dense_median_s'] * 1000:.3f} ms"
                    )

            self._set_result_box(box_kind, tag, output, time_line, verify_text=verify_text)
            self._refresh_all()
            self.status_var.set(f"Phép toán {op}() hoàn tất trong {elapsed:.6f} s.")

        except (ValueError, IndexError, TypeError, MemoryError, OverflowError) as exc:
            elapsed = time.perf_counter() - started
            # Do NOT call complete_operation() or begin_operation() again;
            # retain the clean Input A state already set by step 1.
            detail = f"{type(exc).__name__}: {exc}"
            self._set_result_box(
                "error",
                f"{op}() — Lỗi",
                f"{detail}\nĐã khôi phục hiển thị về Input A.",
                f"Thất bại sau {elapsed:.6f} s",
                verify_text="",
            )
            self._refresh_all()
            self.status_var.set(f"Lỗi phép toán {op}(): {detail}")

    def _reset(self):
        self.matrix_state.reset()
        self._highlight_cells = ()
        self._highlight_row = None
        self._traced_row = None
        self._row_hl_source = "op"
        self._last_dense_bench = None
        self.row_spin_var.set("0")
        self.i_var.set("")
        self.j_var.set("")
        self.x_var.set("")
        self._hide_load_error()
        self._clear_io_feedback()
        self._select_op("get")
        if self.matrix_state.input_matrix is None:
            self._set_result_box(
                "idle",
                "Chưa chạy",
                "Đã đặt lại. Nạp ma trận để bắt đầu.",
                "",
            )
            self.status_var.set("Đã đặt lại. Chưa có ma trận nào được nạp.")
        else:
            self._set_result_box(
                "idle",
                "Đã đặt lại",
                "Đã xóa kết quả phép toán và highlight. Input A gốc vẫn được giữ nguyên.",
                "",
            )
            self.status_var.set("Đã đặt lại kết quả phép toán. Giữ nguyên Input A.")
        self._refresh_all()

    # ------------------------------------------------------------------
    # Row Tracer interaction
    # ------------------------------------------------------------------

    def _trace_row(self, row_index: int):
        """Select a valid row of displayed_matrix in Row Tracer and highlight it on Pattern."""
        displayed = self.matrix_state.displayed_matrix
        if displayed is None:
            return
        try:
            trace_csr_row(displayed, row_index)
        except (IndexError, ValueError) as exc:
            self.tracer_error_label.configure(text=f"{type(exc).__name__}: {exc}")
            return

        self.tracer_error_label.configure(text="")
        self._traced_row = int(row_index)
        self._row_hl_source = "tracer"
        self.row_spin_var.set(str(self._traced_row))
        self._refresh_csr_inspector()
        self._refresh_pattern()

    def _on_trace_spinbox(self, _event=None):
        displayed = self.matrix_state.displayed_matrix
        if displayed is None:
            return
        try:
            row_idx = parse_int_param(self.row_spin_var.get(), "Hàng truy vết")
        except ValueError as exc:
            self.tracer_error_label.configure(text=f"{type(exc).__name__}: {exc}")
            return
        self._trace_row(row_idx)

    # ------------------------------------------------------------------
    # UI Refresh helpers (all driven by matrix_state.displayed_matrix)
    # ------------------------------------------------------------------

    def _is_transpose_displayed(self) -> bool:
        return isinstance(self.matrix_state.operation_result, CSRMatrix)

    def _active_pattern_row_highlight(self, is_t: bool) -> int | None:
        """Resolve which row highlight to draw without overwriting independent states."""
        if is_t:
            return self._traced_row
        if self._row_hl_source == "tracer" and self._traced_row is not None:
            return self._traced_row
        if self._highlight_row is not None:
            return self._highlight_row
        return self._traced_row

    def _refresh_all(self):
        self._refresh_header()
        self._refresh_transpose_notice()
        self._refresh_kpis()
        self._refresh_pattern()
        self._refresh_csr_inspector()
        self._refresh_storage()

    def _refresh_header(self):
        displayed = self.matrix_state.displayed_matrix
        self.file_label.configure(text=self._source_label)
        self.save_csr_btn.configure(state="normal" if displayed is not None else "disabled")

        if displayed is None:
            self.id_badge.configure(
                text="Chưa nạp ma trận",
                bg=theme.BAND,
                fg=theme.TEXT_SECONDARY,
                highlightbackground=theme.BORDER_STRONG,
            )
            return

        dim = f"{displayed.n_rows:,}×{displayed.n_cols:,}"
        if self._is_transpose_displayed():
            self.id_badge.configure(
                text=f"Result Aᵀ ({dim})",
                bg=theme.SLATE_BLUE,
                fg="#FFFFFF",
                highlightbackground=theme.SLATE_BLUE,
            )
        else:
            self.id_badge.configure(
                text=f"Input A ({dim})",
                bg=theme.INFO_SOFT,
                fg=theme.SLATE_BLUE,
                highlightbackground=theme.INFO,
            )

    def _refresh_transpose_notice(self):
        if self._is_transpose_displayed():
            if not self.transpose_notice_frame.winfo_ismapped():
                self.transpose_notice_frame.pack(
                    fill="x", pady=(0, 8), before=self.params_frame
                )
        else:
            if self.transpose_notice_frame.winfo_ismapped():
                self.transpose_notice_frame.pack_forget()

    def _refresh_kpis(self):
        displayed = self.matrix_state.displayed_matrix
        sub_map = getattr(self, "kpi_sub_values", {})
        if displayed is None:
            for lbl in self.kpi_values.values():
                lbl.configure(text="—")
            for sub in sub_map.values():
                sub.configure(text="")
            return

        metrics = compute_matrix_metrics(displayed)
        self.kpi_values["dimensions"].configure(text=metrics["dimensions"])
        self.kpi_values["nnz"].configure(text=metrics["nnz"])
        self.kpi_values["density"].configure(text=metrics["density"])
        self.kpi_values["csr_storage"].configure(text=metrics["csr_storage_short_label"])
        if "csr_storage" in sub_map:
            exact = f"{metrics['csr_bytes']:,} B" if metrics["csr_bytes"] >= 1024 else ""
            sub_map["csr_storage"].configure(text=exact)

    def _refresh_pattern(self):
        displayed = self.matrix_state.displayed_matrix
        if displayed is None:
            self.figure.clear()
            self.canvas.draw_idle()
            self.empty_stage_label.lift()
            self.viz_status_label.configure(text="Chưa nạp ma trận", fg=theme.TEXT_SECONDARY)
            return

        self.empty_stage_label.lower()
        is_t = self._is_transpose_displayed()
        title = "Result Aᵀ" if is_t else "Input A"
        map_info = draw_heatmap(
            self.figure,
            displayed,
            title=title,
            highlight_cells=() if is_t else self._highlight_cells,
            highlight_row=self._active_pattern_row_highlight(is_t),
            max_points=DEFAULT_MAX_POINTS,
            max_annotations=DEFAULT_MAX_ANNOTATIONS,
            is_transpose=is_t,
        )
        self.canvas.draw_idle()

        status_text = (
            f"{map_info['status']} ({map_info['plotted_points']:,}/{map_info['total_nnz']:,} NNZ)"
        )
        status_fg = theme.WARNING if map_info["regime"] != "exact_grid" else theme.SLATE_BLUE
        self.viz_status_label.configure(text=status_text, fg=status_fg)

    def _refresh_csr_inspector(self):
        displayed = self.matrix_state.displayed_matrix
        if displayed is None:
            self.csr_empty_label.lift()
            return

        self.csr_empty_label.lower()
        is_t = self._is_transpose_displayed()
        bar_bg = theme.TRANSPOSE_SOFT if is_t else theme.INFO_SOFT
        bar_border = theme.TRANSPOSE_BORDER if is_t else theme.INFO_BORDER
        accent_line = theme.SLATE_BLUE if is_t else theme.INFO
        who = (
            f"Result Aᵀ ({displayed.n_rows:,} × {displayed.n_cols:,})"
            if is_t
            else f"Input A ({displayed.n_rows:,} × {displayed.n_cols:,})"
        )

        self.tracer_bar.configure(bg=bar_bg, highlightbackground=bar_border)
        self.tracer_top_row.configure(bg=bar_bg)
        self.tracer_controls_frame.configure(bg=bar_bg)
        self.csr_identity_label.configure(
            text=f"Đang kiểm tra: {who}",
            bg=bar_bg,
            fg=theme.SLATE_BLUE,
        )
        self.tracer_error_label.configure(bg=bar_bg, text="")

        # Rebuild adaptive Row Tracer selector for displayed.n_rows.
        for child in self.tracer_controls_frame.winfo_children():
            child.destroy()

        tk.Label(
            self.tracer_controls_frame,
            text="Row Tracer:",
            bg=bar_bg,
            fg=theme.TEXT_SECONDARY,
            font=(theme.FONT_FAMILY, 8, "bold"),
        ).pack(side="left", padx=(0, 6))

        if displayed.n_rows <= ROW_PILL_LIMIT:
            active_style = "RowATActive.TButton" if is_t else "RowActive.TButton"
            for r in range(displayed.n_rows):
                is_sel = self._traced_row == r
                ttk.Button(
                    self.tracer_controls_frame,
                    text=f"Hàng {r}",
                    command=lambda row=r: self._trace_row(row),
                    style=active_style if is_sel else "RowIdle.TButton",
                    cursor="hand2",
                ).pack(side="left", padx=(0, 4))
        else:
            if self._traced_row is not None:
                self.row_spin_var.set(str(self._traced_row))
            spin = ttk.Spinbox(
                self.tracer_controls_frame,
                from_=0,
                to=max(0, displayed.n_rows - 1),
                textvariable=self.row_spin_var,
                width=9,
            )
            spin.pack(side="left", padx=(0, 6))
            spin.bind("<Return>", self._on_trace_spinbox)
            ttk.Button(
                self.tracer_controls_frame,
                text="Truy vết",
                command=self._on_trace_spinbox,
                style="RowATActive.TButton" if is_t else "RowActive.TButton",
                cursor="hand2",
            ).pack(side="left")

        # Update Row Tracer breakdown readout.
        trace = (
            trace_csr_row(displayed, self._traced_row)
            if self._traced_row is not None and 0 <= self._traced_row < displayed.n_rows
            else None
        )
        if trace is None:
            readout_txt = (
                f"{who} — Chưa chọn hàng truy vết.\n"
                f"Chọn một hàng (0..{displayed.n_rows - 1:,}) ở Row Tracer để xem "
                f"row_ptr[i], row_ptr[i+1], lát cắt [start:end], col_idx và values."
            )
            focus_ptr: list[int] = []
            focus_slice: list[int] = []
        else:
            i = trace["row"]
            s, e = trace["start"], trace["end"]
            readout_txt = (
                f"{who} • Hàng {i}: row_ptr[{i}] = {s}, row_ptr[{i + 1}] = {e}  →  lát cắt [{s}:{e}]\n"
                f"col_idx[{s}:{e}] = {trace['col_preview']}\n"
                f"values[{s}:{e}]  = {trace['val_preview']}\n"
                f"{trace['explanation']}"
            )
            focus_ptr = trace["focus_ptr_indices"]
            focus_slice = trace["focus_slice_indices"]

        self.tracer_readout.configure(state="normal")
        self.tracer_readout.delete("1.0", "end")
        self.tracer_readout.insert("1.0", readout_txt)
        self.tracer_readout.configure(state="disabled")

        # Update 3 CSR array bands (row_ptr, col_idx, values).
        if self.csr_bands["row_ptr"]["accent_bar"] is not None:
            self.csr_bands["row_ptr"]["accent_bar"].configure(bg=accent_line)

        self._render_csr_band("row_ptr", displayed.row_ptr, focus_ptr, is_t)
        self._render_csr_band("col_idx", displayed.col_idx, focus_slice, is_t)
        self._render_csr_band("values", displayed.values, focus_slice, is_t)

    def _render_csr_band(self, name: str, array, focus_indices: list[int], is_t: bool):
        band = self.csr_bands[name]
        bg = band["bg"]
        info = format_bounded_csr_array(array, focus_indices=focus_indices)
        band["meta_lbl"].configure(text=f"dtype={info['dtype']} • len={info['length']:,}")

        cells_frame = band["cells_frame"]
        preview_text = band["preview_text"]
        trunc_lbl = band["trunc_lbl"]

        if info["length"] <= CSR_SMALL_CELL_LIMIT:
            preview_text.grid_forget()
            trunc_lbl.grid_forget()
            for child in cells_frame.winfo_children():
                child.destroy()

            focus_set = set(focus_indices)
            sel_bg = theme.TRANSPOSE_SOFT if is_t else theme.INFO_SOFT
            sel_border = theme.SLATE_BLUE if is_t else theme.INFO
            sel_fg = theme.SLATE_BLUE if is_t else theme.TEXT_PRIMARY

            if info["length"] == 0:
                tk.Label(
                    cells_frame,
                    text="[] (mảng rỗng — 0 phần tử)",
                    bg=bg,
                    fg=theme.TEXT_SECONDARY,
                    font=(theme.FONT_MONO, 9),
                ).pack(side="left")
            else:
                for idx in range(info["length"]):
                    is_sel = idx in focus_set
                    cell = tk.Frame(
                        cells_frame,
                        bg=sel_bg if is_sel else theme.SURFACE,
                        highlightthickness=1,
                        highlightbackground=sel_border if is_sel else theme.BORDER_STRONG,
                        padx=8,
                        pady=4,
                    )
                    cell.pack(side="left", padx=(0, 6), pady=2)
                    tk.Label(
                        cell,
                        text=f"[{idx}]",
                        bg=sel_bg if is_sel else theme.SURFACE,
                        fg=theme.SLATE_BLUE,
                        font=(theme.FONT_MONO, 7, "bold" if is_sel else "normal"),
                    ).pack()
                    tk.Label(
                        cell,
                        text=_fmt_scalar(array[idx]),
                        bg=sel_bg if is_sel else theme.SURFACE,
                        fg=sel_fg if is_sel else theme.TEXT_PRIMARY,
                        font=(theme.FONT_MONO, 10, "bold"),
                    ).pack()

            cells_frame.grid(row=0, column=0, sticky="w")
        else:
            cells_frame.grid_forget()
            preview_text.configure(state="normal")
            preview_text.delete("1.0", "end")
            preview_text.insert("1.0", info["text"])
            preview_text.configure(state="disabled")
            preview_text.grid(row=0, column=0, sticky="ew")

            trunc_lbl.configure(text=info["truncation_note"])
            trunc_lbl.grid(row=1, column=0, sticky="w", pady=(4, 0))

    def _refresh_storage(self):
        displayed = self.matrix_state.displayed_matrix
        if displayed is None:
            self.storage_empty_label.lift()
            return

        self.storage_empty_label.lower()
        is_t = self._is_transpose_displayed()
        comp = compute_storage_comparison(displayed)

        bar_bg = theme.TRANSPOSE_SOFT if is_t else theme.INFO_SOFT
        bar_border = theme.TRANSPOSE_BORDER if is_t else theme.INFO_BORDER
        csr_color = theme.SLATE_BLUE if is_t else theme.ACCENT
        who = (
            f"Result Aᵀ ({comp['n_rows']:,} × {comp['n_cols']:,})"
            if is_t
            else f"Input A ({comp['n_rows']:,} × {comp['n_cols']:,})"
        )

        self.storage_id_bar.configure(bg=bar_bg, highlightbackground=bar_border)
        self.storage_identity_label.configure(
            text=f"Đang so sánh bộ nhớ: {who}",
            bg=bar_bg,
            fg=theme.SLATE_BLUE,
        )
        self.storage_scale_label.configure(text=comp["scale_label"], bg=bar_bg)

        self.st_csr_val.configure(text=comp["csr_short_label"], fg=csr_color)
        self.st_csr_breakdown.configure(
            text=(
                f"Chính xác: {comp['csr_bytes']:,} B  ("
                f"row_ptr: {comp['row_ptr_bytes']:,} B • "
                f"col_idx: {comp['col_idx_bytes']:,} B • "
                f"values: {comp['values_bytes']:,} B)"
            )
        )
        self.st_dense_val.configure(text=comp["dense_short_label"])
        self.st_dense_formula.configure(
            text=f"8 × {comp['n_rows']:,} × {comp['n_cols']:,} = {comp['dense_bytes']:,} B (float64)"
        )

        outcome_fg = (
            theme.SUCCESS
            if comp["outcome"] == "saved"
            else theme.WARNING
            if comp["outcome"] == "additional"
            else theme.SLATE_BLUE
        )
        self.st_delta_heading.configure(text=comp["delta_heading"])
        self.st_delta_val.configure(text=comp["delta_short_label"], fg=outcome_fg)
        if hasattr(self, "st_delta_sub"):
            exact_delta = (
                f"{comp['memory_saved_bytes']:+,} B"
                if comp["memory_saved_bytes"] != 0
                else "0 B"
            )
            self.st_delta_sub.configure(text=f"Chính xác: {exact_delta}")
        self.st_ratio_val.configure(text=comp["compression_ratio_label"])
        self.st_explanation_label.configure(text=comp["explanation"])

        if hasattr(self, "st_rss_label"):
            peak_rss = get_peak_rss_bytes()
            cur_rss = get_current_rss_bytes()
            parts = []
            if peak_rss is not None:
                parts.append(
                    f"Peak Process RSS (tiến trình GUI): {format_bytes_short(peak_rss)} ({peak_rss:,} B)"
                )
            else:
                parts.append(
                    "Peak Process RSS: không khả dụng trên nền tảng này (xem reports/baseline_ram.md)"
                )
            if cur_rss is not None:
                parts.append(f"Current Process RSS: {format_bytes_short(cur_rss)}")
            rss_note = (
                "Peak since application launch; not memory attributable exclusively "
                "to the currently loaded matrix. Per-workload RSS: reports/baseline_ram.md."
            )
            self.st_rss_label.configure(text="  |  ".join(parts) + "\n" + rss_note)

        if hasattr(self, "st_timing_label"):
            bench = getattr(self, "_last_dense_bench", None)
            if bench is None:
                self.st_timing_label.configure(
                    text=(
                        "Chạy matvec(x) trên ma trận nhỏ (m×n ≤ 40,000) để so sánh thời gian "
                        "CSR (vòng lặp Python) vs Dense (NumPy C/BLAS)."
                    )
                )
            elif bench["available"]:
                self.st_timing_label.configure(
                    text=(
                        f"matvec median ({bench['repeat']}×): CSR = {bench['csr_median_s'] * 1000:.3f} ms  vs  "
                        f"NumPy Dense (C/BLAS) = {bench['dense_median_s'] * 1000:.3f} ms  •  "
                        f"{bench['reason']} (Dense đã cấp phát: {format_bytes_short(bench['dense_bytes'])})"
                    )
                )
            else:
                self.st_timing_label.configure(text=f"So sánh thời gian matvec: {bench['reason']}")

        self._storage_bar_state = {
            "csr_ratio": comp["csr_bar_ratio"],
            "dense_ratio": comp["dense_bar_ratio"],
            "csr_color": csr_color,
        }
        self._draw_storage_bars()

    def _set_result_box(
        self,
        kind: str,
        tag: str,
        content: str,
        time_text: str,
        verify_text: str = "",
    ):
        styles = {
            "idle": (theme.CANVAS, theme.BORDER, theme.BORDER, theme.TEXT_SECONDARY),
            "ok": (theme.SUCCESS_SOFT, theme.SUCCESS, theme.SUCCESS, theme.SUCCESS),
            "transpose": (
                theme.TRANSPOSE_SOFT,
                theme.TRANSPOSE_BORDER,
                theme.SLATE_BLUE,
                theme.SLATE_BLUE,
            ),
            "error": (theme.ERROR_SOFT, theme.ERROR, theme.ERROR, theme.ERROR),
        }
        bg, border, bar, fg = styles.get(kind, styles["idle"])

        self.result_tag_label.configure(text=tag, fg=fg if kind != "idle" else theme.SLATE_BLUE)
        self.result_container.configure(bg=bg, highlightbackground=border)
        self.result_accent_bar.configure(bg=bar)
        self.result_text.configure(state="normal", bg=bg, fg=fg)
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", content)
        self.result_text.configure(state="disabled")
        self.result_time_label.configure(text=time_text)
        if hasattr(self, "result_verify_label"):
            v_fg = (
                theme.ERROR
                if "MISMATCH" in verify_text
                else theme.SUCCESS
                if "MATCH" in verify_text
                else theme.SLATE_BLUE
            )
            self.result_verify_label.configure(text=verify_text, fg=v_fg)


def main():
    SparseMatrixApp().mainloop()


if __name__ == "__main__":
    main()
