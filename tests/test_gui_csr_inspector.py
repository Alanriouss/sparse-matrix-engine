"""Headless tests for Step 3: CSR Inspector, Row Tracer, and state/highlight separation."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

matplotlib.use("Agg")

from src.core import CSRMatrix
from src.gui import theme
from src.gui.app import (
    DEMO_DIR,
    SparseMatrixApp,
    format_bounded_csr_array,
    load_csr_from_csv,
    trace_csr_row,
)
from src.gui.state import MatrixState


class _DummyVar:
    def __init__(self, value=""):
        self._v = value

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


class _DummyWidget:
    def __init__(self):
        self.last = {}
        self.text_content = ""

    def configure(self, **kw):
        self.last.update(kw)

    def lift(self):
        self.last["_lifted"] = True

    def lower(self):
        self.last["_lifted"] = False

    def winfo_ismapped(self):
        return False

    def winfo_children(self):
        return []

    def pack(self, **kw):
        pass

    def pack_forget(self):
        pass

    def grid(self, **kw):
        pass

    def grid_remove(self):
        pass

    def grid_forget(self):
        pass

    def delete(self, *args):
        self.text_content = ""

    def insert(self, _pos, text):
        self.text_content += text


class _DummyCanvas:
    def __init__(self, fig: Figure):
        self.fig = fig
        FigureCanvasAgg(fig)

    def draw_idle(self):
        self.fig.canvas.draw()


def _make_headless_app() -> SparseMatrixApp:
    """Create a headless SparseMatrixApp harness without requiring an X display."""
    app = SparseMatrixApp.__new__(SparseMatrixApp)
    app.matrix_state = MatrixState()
    app._selected_op = "get"
    app._active_tab = "pattern"
    app._source_label = "Chưa có tệp"
    app._highlight_cells = ()
    app._highlight_row = None
    app._traced_row = None
    app._row_hl_source = "op"
    app.i_var = _DummyVar()
    app.j_var = _DummyVar()
    app.x_var = _DummyVar()
    app.row_spin_var = _DummyVar("0")
    app.status_var = _DummyVar()
    app.id_badge = _DummyWidget()
    app.file_label = _DummyWidget()
    app.save_csr_btn = _DummyWidget()
    app.io_feedback_label = _DummyWidget()
    app.coo_toggle_row = _DummyWidget()
    app.controls_inner = _DummyWidget()
    app.load_error_frame = _DummyWidget()
    app.load_error_msg = _DummyWidget()
    app.transpose_notice_frame = _DummyWidget()
    app.params_frame = _DummyWidget()
    app.op_comp_label = _DummyWidget()
    app.op_desc_label = _DummyWidget()
    app.op_buttons = {k: _DummyWidget() for k in ("get", "row_sum", "matvec", "transpose")}
    app.param_widgets = {k: (_DummyWidget(), _DummyWidget()) for k in ("i", "j", "x")}
    app.no_param_label = _DummyWidget()
    app.result_tag_label = _DummyWidget()
    app.result_container = _DummyWidget()
    app.result_accent_bar = _DummyWidget()
    app.result_text = _DummyWidget()
    app.result_time_label = _DummyWidget()
    app.result_verify_label = _DummyWidget()
    app.kpi_values = {k: _DummyWidget() for k in ("dimensions", "nnz", "density", "csr_storage")}
    app.kpi_sub_values = {k: _DummyWidget() for k in ("dimensions", "nnz", "density", "csr_storage")}
    app._last_dense_bench = None
    app.viz_status_label = _DummyWidget()
    app.empty_stage_label = _DummyWidget()
    app.tab_buttons = {
        k: (_DummyWidget(), _DummyWidget(), _DummyWidget())
        for k in ("pattern", "csr", "storage")
    }
    app.pattern_view = _DummyWidget()
    app.csr_view = _DummyWidget()
    app.storage_view = _DummyWidget()
    app.tab_views = {
        "pattern": app.pattern_view,
        "csr": app.csr_view,
        "storage": app.storage_view,
    }
    app.csr_empty_label = _DummyWidget()
    app.storage_empty_label = _DummyWidget()
    app.storage_id_bar = _DummyWidget()
    app.storage_identity_label = _DummyWidget()
    app.storage_scale_label = _DummyWidget()
    app.st_csr_val = _DummyWidget()
    app.st_csr_breakdown = _DummyWidget()
    app.st_dense_val = _DummyWidget()
    app.st_dense_formula = _DummyWidget()
    app.st_delta_heading = _DummyWidget()
    app.st_delta_val = _DummyWidget()
    app.st_delta_sub = _DummyWidget()
    app.st_ratio_val = _DummyWidget()
    app.st_explanation_label = _DummyWidget()
    app.st_rss_label = _DummyWidget()
    app.st_timing_label = _DummyWidget()
    app._storage_bar_state = {"csr_ratio": 0.0, "dense_ratio": 0.0, "csr_color": ""}
    app._draw_storage_bars = lambda: None
    app.tracer_bar = _DummyWidget()
    app.tracer_top_row = _DummyWidget()
    app.tracer_controls_frame = _DummyWidget()
    app.csr_identity_label = _DummyWidget()
    app.tracer_error_label = _DummyWidget()
    app.tracer_readout = _DummyWidget()
    app.csr_bands = {
        name: {
            "band": _DummyWidget(),
            "bg": theme.CANVAS,
            "accent_bar": _DummyWidget() if name == "row_ptr" else None,
            "meta_lbl": _DummyWidget(),
            "right": _DummyWidget(),
            "cells_frame": _DummyWidget(),
            "preview_text": _DummyWidget(),
            "trunc_lbl": _DummyWidget(),
        }
        for name in ("row_ptr", "col_idx", "values")
    }
    app.figure = Figure(figsize=(7.2, 5.0), dpi=100)
    app.canvas = _DummyCanvas(app.figure)
    # Stub _refresh_csr_inspector's Tk widget instantiation for headless state tests.
    return app


def test_selected_index_aware_bounded_preview_large_array():
    # Simulate 100,001-element row_ptr and trace row 50,000 -> indices 50000 and 50001.
    arr = np.arange(100_001, dtype=np.int64)
    info = format_bounded_csr_array(arr, head=4, tail=3, focus_indices=[50_000, 50_001])

    assert info["dtype"] == "int64"
    assert info["length"] == 100_001
    assert info["truncated"] is True
    assert info["shown_count"] == 9  # 4 head + 2 focus + 3 tail
    assert "*[50000]=50000" in info["text"]
    assert "*[50001]=50001" in info["text"]
    assert info["text"].count("...") == 2
    assert info["selected_values"] == {50_000: "50000", 50_001: "50001"}
    assert "Đã rút gọn" in info["truncation_note"]


def test_trace_csr_row_small_input_a_and_result_at():
    m = CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    m_t = m.transpose()

    t_a = trace_csr_row(m, 1)
    assert t_a["row"] == 1
    assert (t_a["start"], t_a["end"], t_a["count"]) == (1, 3, 2)
    assert t_a["is_empty"] is False
    assert t_a["col_preview"] == "[0, 2]"
    assert t_a["val_preview"] == "[2, 4]"
    assert t_a["focus_ptr_indices"] == [1, 2]
    assert t_a["focus_slice_indices"] == [1, 2]

    # Result A^T is 3x2: row 2 has (2, 1)=4.
    t_at = trace_csr_row(m_t, 2)
    assert t_at["row"] == 2
    assert (t_at["start"], t_at["end"], t_at["count"]) == (2, 3, 1)
    assert t_at["col_preview"] == "[1]"
    assert t_at["val_preview"] == "[4]"
    assert t_at["focus_ptr_indices"] == [2, 3]


def test_trace_csr_row_empty_row_and_all_zero_matrix():
    m_empty_row = CSRMatrix.from_coo(3, 3, [(0, 2, 5.0), (2, 0, 7.0)])
    t = trace_csr_row(m_empty_row, 1)
    assert t["is_empty"] is True
    assert (t["start"], t["end"], t["count"]) == (1, 1, 0)
    assert t["col_preview"] == "[]"
    assert t["val_preview"] == "[]"
    assert t["focus_ptr_indices"] == [1, 2]
    assert t["focus_slice_indices"] == []
    assert "rỗng" in t["explanation"]

    m_zero = CSRMatrix.from_coo(2, 2, [])
    tz = trace_csr_row(m_zero, 0)
    assert tz["is_empty"] is True
    assert (tz["start"], tz["end"], tz["count"]) == (0, 0, 0)


def test_trace_csr_row_wide_row_exact_max_entries():
    # Row 0 has 50 nonzero entries (like Case 02).
    m = CSRMatrix.from_coo(2, 50, [(0, c, float(c + 1)) for c in range(50)])

    # Odd max_entries = 5 -> head = 3, tail = 2 (total 5).
    t_odd = trace_csr_row(m, 0, max_entries=5)
    assert t_odd["count"] == 50
    assert t_odd["slice_truncated"] is True
    assert t_odd["col_preview"] == "[0, 1, 2, ..., 48, 49]"
    assert t_odd["val_preview"] == "[1, 2, 3, ..., 49, 50]"
    assert len(t_odd["focus_slice_indices"]) == 5

    # Even max_entries = 8 -> head = 4, tail = 4 (total 8).
    t_even = trace_csr_row(m, 0, max_entries=8)
    assert t_even["col_preview"] == "[0, 1, 2, 3, ..., 46, 47, 48, 49]"
    assert len(t_even["focus_slice_indices"]) == 8


@pytest.mark.parametrize("bad_row", [True, False, 1.0, 0.5, -1, 2, 99, "0"])
def test_trace_csr_row_rejects_invalid_indices(bad_row):
    m = CSRMatrix.from_coo(2, 3, [(0, 1, 3.0)])
    with pytest.raises(IndexError):
        trace_csr_row(m, bad_row)


def test_trace_and_preview_preserve_readonly_and_no_dense():
    m = CSRMatrix.from_coo(
        100_000,
        100_000,
        [(0, 5, 2.5), (50_000, 123, 9.0), (50_000, 99_999, -1.5), (99_999, 0, 4.0)],
    )
    ptr_snap = m.row_ptr.copy()
    col_snap = m.col_idx.copy()
    val_snap = m.values.copy()

    t = trace_csr_row(m, 50_000)
    assert (t["start"], t["end"], t["count"]) == (1, 3, 2)
    assert t["col_preview"] == "[123, 99999]"
    assert t["val_preview"] == "[9, -1.5]"

    ptr_preview = format_bounded_csr_array(m.row_ptr, focus_indices=t["focus_ptr_indices"])
    assert "*[50000]=1" in ptr_preview["text"]
    assert "*[50001]=3" in ptr_preview["text"]

    # Read-only invariants and exact contents preserved.
    assert not m.row_ptr.flags.writeable
    assert not m.col_idx.flags.writeable
    assert not m.values.flags.writeable
    assert np.array_equal(m.row_ptr, ptr_snap)
    assert np.array_equal(m.col_idx, col_snap)
    assert np.array_equal(m.values, val_snap)


def test_headless_state_separation_tab_switch_and_result_at_tracing():
    app = _make_headless_app()
    # Replace _refresh_csr_inspector with a lightweight recorder (avoids Tk child widget creation).
    inspected_log: list[tuple[tuple[int, int], bool, int | None]] = []

    def _record_csr():
        d = app.matrix_state.displayed_matrix
        if d is not None:
            inspected_log.append((d.shape, app._is_transpose_displayed(), app._traced_row))

    app._refresh_csr_inspector = _record_csr

    m1 = (
        load_csr_from_csv(DEMO_DIR / "01_basic_2x3.csv")
        if (DEMO_DIR / "01_basic_2x3.csv").exists()
        else CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    )
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")
    assert app._traced_row is None

    # 1. Trace row 1 on Input A -> highlights row 1 on Pattern, persists across tab switches.
    app._trace_row(1)
    assert app._traced_row == 1
    rects_a = [p for p in app.figure.axes[0].patches if isinstance(p, Rectangle)]
    assert len(rects_a) == 1 and rects_a[0].get_xy() == (-0.5, 0.5)
    assert to_hex(app.figure.axes[0].collections[1].get_facecolors()[0]).upper() == theme.ACCENT

    app._switch_tab("csr")
    app._switch_tab("pattern")
    assert app._traced_row == 1  # Switching tabs never resets Row Tracer.

    # 2. Running get(0, 2) on Input A does NOT overwrite _traced_row.
    app._select_op("get")
    app.i_var.set("0")
    app.j_var.set("2")
    app._run_operation()
    assert app._highlight_cells == ((0, 2),)
    assert app._traced_row == 1

    # 3. Running row_sum(0) on Input A sets _highlight_row=0 without overwriting _traced_row=1.
    app._select_op("row_sum")
    app.i_var.set("0")
    app._run_operation()
    assert app._highlight_row == 0
    assert app._traced_row == 1

    # 4. Running transpose() switches displayed_matrix to Result A^T and clears stale _traced_row.
    app._select_op("transpose")
    app._run_operation()
    assert app._is_transpose_displayed() is True
    assert app._traced_row is None
    assert inspected_log[-1] == ((3, 2), True, None)

    # 5. Tracing row 2 on Result A^T highlights row 2 on A^T Pattern (Slate Blue).
    app._trace_row(2)
    assert app._traced_row == 2
    assert inspected_log[-1] == ((3, 2), True, 2)
    rects_at = [p for p in app.figure.axes[0].patches if isinstance(p, Rectangle)]
    assert len(rects_at) == 1 and rects_at[0].get_xy() == (-0.5, 1.5)
    assert to_hex(app.figure.axes[0].collections[1].get_facecolors()[0]).upper() == theme.SLATE_BLUE

    # 6. Running get(0, 2) while viewing Result A^T reverts displayed_matrix to Input A and clears stale _traced_row.
    app._select_op("get")
    app.i_var.set("0")
    app.j_var.set("2")
    app._run_operation()
    assert app._is_transpose_displayed() is False
    assert app._traced_row is None
    assert app.matrix_state.displayed_matrix == m1

    # 7. Reset clears _traced_row while keeping input_matrix.
    app._trace_row(0)
    assert app._traced_row == 0
    app._reset()
    assert app._traced_row is None
    assert app.matrix_state.input_matrix == m1
