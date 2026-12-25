"""Headless tests for the CSR-based heatmap visualization and B+ theme tokens."""

from __future__ import annotations

from pathlib import Path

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
from src.gui.heatmap import (
    DEFAULT_MAX_POINTS,
    ENLARGED_MARKERS_NOTICE,
    MIN_ENLARGED_MARKER_AREA,
    draw_heatmap,
    evaluate_visualization_status,
)
from src.io.reader import read_coo

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "demo_cases"


def _make_figure(figsize=(7.0, 5.0)) -> Figure:
    fig = Figure(figsize=figsize, dpi=100)
    FigureCanvasAgg(fig)
    return fig


def _load_demo_or_build(filename: str, fallback_builder):
    path = DEMO_DIR / filename
    if path.exists():
        coo = read_coo(path)
        return CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)
    return fallback_builder()


def _scatter_facecolor_hex(collection) -> str:
    facecolors = collection.get_facecolors()
    assert len(facecolors) > 0
    return to_hex(facecolors[0]).upper()


class _NoDenseMatrixProxy:
    """Delegate CSR attributes to a real CSRMatrix while failing if to_dense() is called."""

    def __init__(self, matrix: CSRMatrix):
        self._m = matrix

    @property
    def shape(self):
        return self._m.shape

    @property
    def n_rows(self):
        return self._m.n_rows

    @property
    def n_cols(self):
        return self._m.n_cols

    @property
    def nnz(self):
        return self._m.nnz

    @property
    def row_ptr(self):
        return self._m.row_ptr

    @property
    def col_idx(self):
        return self._m.col_idx

    @property
    def values(self):
        return self._m.values

    def to_dense(self, *args, **kwargs):
        raise AssertionError("to_dense() must never be called by draw_heatmap()")


def test_theme_b_plus_tokens():
    assert theme.CANVAS == "#F6F5F1"
    assert theme.SURFACE == "#FFFFFF"
    assert theme.ZERO_CELL == "#ECEBE5"
    assert theme.ACCENT == "#9A4A2E"
    assert theme.INFO == "#647F96"
    assert theme.INFO_STRONG == "#5F788E"
    assert theme.SLATE_BLUE == "#4E5D6C"
    assert theme.SUCCESS == "#2E6041"
    assert theme.ERROR == "#B91C1C"
    assert theme.WARNING == "#8F4B1E"
    assert theme.nonzero_color(False) == theme.ACCENT
    assert theme.nonzero_color(True) == theme.SLATE_BLUE


def test_case01_2x3_exact_grid_and_annotations():
    matrix = _load_demo_or_build(
        "01_basic_2x3.csv",
        lambda: CSRMatrix.from_coo(2, 3, [(0, 0, 10.0), (0, 2, 8.0), (1, 1, 5.0)]),
    )
    fig = _make_figure()
    info = draw_heatmap(fig, matrix, title="Input A")
    fig.canvas.draw()

    assert info["regime"] == "exact_grid"
    assert info["status"] == "Complete"
    assert info["plotted_points"] == matrix.nnz
    assert info["total_nnz"] == matrix.nnz
    assert info["annotated_points"] == matrix.nnz

    ax = fig.axes[0]
    # Zero grid collection + nonzero collection
    assert len(ax.collections) == 2
    assert len(ax.collections[0].get_offsets()) == matrix.n_rows * matrix.n_cols
    assert len(ax.collections[1].get_offsets()) == matrix.nnz
    assert _scatter_facecolor_hex(ax.collections[0]) == theme.ZERO_CELL
    assert _scatter_facecolor_hex(ax.collections[1]) == theme.ACCENT


def test_case02_50x50_exact_grid_without_annotations():
    matrix = _load_demo_or_build(
        "02_dense_like_50x50.csv",
        lambda: CSRMatrix.from_coo(
            50, 50, [(r, c, float((r + c) % 9 + 1)) for r in range(50) for c in range(50)]
        ),
    )
    fig = _make_figure()
    info = draw_heatmap(fig, matrix, title="Case 02")
    fig.canvas.draw()

    assert info["regime"] == "exact_grid"
    assert info["status"] == "Complete"
    assert info["plotted_points"] == 2500
    assert info["annotated_points"] == 0
    ax = fig.axes[0]
    assert len(ax.collections) == 2
    assert len(ax.collections[1].get_offsets()) == 2500


def test_case03_100k_enlarged_markers_plots_all_nnz():
    matrix = _load_demo_or_build(
        "03_large_sparse_100k_1200.csv",
        lambda: CSRMatrix.from_coo(
            100_000, 100_000, [(i * 80, (i * 73) % 100_000, 1.5) for i in range(1200)]
        ),
    )
    fig = _make_figure()
    info = draw_heatmap(fig, matrix, title="Case 03")
    fig.canvas.draw()

    assert info["regime"] == "enlarged_markers"
    assert info["status"] == "Complete — Enlarged Markers"
    assert info["plotted_points"] == matrix.nnz
    assert info["total_nnz"] == matrix.nnz
    assert info["notice"] == ENLARGED_MARKERS_NOTICE

    ax = fig.axes[0]
    # Only nonzero scatter (no dense zero grid)
    assert len(ax.collections) == 1
    assert len(ax.collections[0].get_offsets()) == matrix.nnz
    assert float(ax.collections[0].get_sizes()[0]) >= MIN_ENLARGED_MARKER_AREA
    assert _scatter_facecolor_hex(ax.collections[0]) == theme.ACCENT
    assert any(ENLARGED_MARKERS_NOTICE in t.get_text() for t in fig.texts)


def test_case04_over_limit_disabled():
    matrix = _load_demo_or_build(
        "04_visualization_limit_5001.csv",
        lambda: CSRMatrix.from_coo(
            10_000, 10_000, [(i, i % 10_000, 2.0) for i in range(5001)]
        ),
    )
    fig = _make_figure()
    info = draw_heatmap(fig, matrix, title="Case 04")
    fig.canvas.draw()

    assert info["regime"] == "disabled"
    assert info["status"] == "Disabled"
    assert info["plotted_points"] == 0
    assert info["total_nnz"] == matrix.nnz
    assert f"{matrix.nnz:,}" in info["notice"]
    assert f"{DEFAULT_MAX_POINTS:,}" in info["notice"]

    ax = fig.axes[0]
    assert len(ax.collections) == 0
    assert any("Visualization disabled" in t.get_text() for t in ax.texts)


def test_input_a_vs_result_at_colors():
    matrix = CSRMatrix.from_coo(2, 3, [(0, 0, 10.0), (0, 2, 8.0), (1, 1, 5.0)])
    matrix_t = matrix.transpose()

    fig_a = _make_figure()
    draw_heatmap(fig_a, matrix, title="Input A", is_transpose=False)
    fig_a.canvas.draw()

    fig_t = _make_figure()
    draw_heatmap(fig_t, matrix_t, title="Result Aᵀ", is_transpose=True)
    fig_t.canvas.draw()

    color_a = _scatter_facecolor_hex(fig_a.axes[0].collections[1])
    color_t = _scatter_facecolor_hex(fig_t.axes[0].collections[1])
    assert color_a == theme.ACCENT
    assert color_t == theme.SLATE_BLUE
    assert color_a != color_t


def test_get_and_row_sum_highlights_and_out_of_range_safety():
    matrix = CSRMatrix.from_coo(3, 4, [(0, 2, 5.0), (2, 0, 2.0), (2, 3, 7.0)])

    fig_cell = _make_figure()
    draw_heatmap(fig_cell, matrix, title="get", highlight_cells=((0, 2), (99, 99), (-1, 0)))
    fig_cell.canvas.draw()
    cell_rects = [p for p in fig_cell.axes[0].patches if isinstance(p, Rectangle)]
    assert len(cell_rects) == 1
    assert cell_rects[0].get_xy() == pytest.approx((1.5, -0.5))
    assert to_hex(cell_rects[0].get_edgecolor()).upper() == theme.TEXT_PRIMARY

    fig_row = _make_figure()
    draw_heatmap(fig_row, matrix, title="row_sum", highlight_row=2, is_transpose=True)
    fig_row.canvas.draw()
    row_rects = [p for p in fig_row.axes[0].patches if isinstance(p, Rectangle)]
    assert len(row_rects) == 1
    assert row_rects[0].get_xy() == pytest.approx((-0.5, 1.5))
    assert row_rects[0].get_width() == pytest.approx(4.0)
    assert to_hex(row_rects[0].get_edgecolor()).upper() == theme.TEXT_PRIMARY

    # Out-of-range highlight_row must not crash or add a patch.
    fig_oob = _make_figure()
    draw_heatmap(fig_oob, matrix, title="oob", highlight_row=10)
    fig_oob.canvas.draw()
    assert [p for p in fig_oob.axes[0].patches if isinstance(p, Rectangle)] == []


def test_empty_row_and_all_zero_matrix_render_cleanly():
    matrix_empty_row = CSRMatrix.from_coo(3, 3, [(0, 1, 3.0), (2, 2, 4.0)])
    fig1 = _make_figure()
    info1 = draw_heatmap(fig1, matrix_empty_row, title="Empty middle row")
    fig1.canvas.draw()
    assert info1["regime"] == "exact_grid"
    assert info1["plotted_points"] == 2

    matrix_zero = CSRMatrix.from_coo(3, 3, [])
    fig2 = _make_figure()
    info2 = draw_heatmap(fig2, matrix_zero, title="All zero")
    fig2.canvas.draw()
    assert info2["regime"] == "exact_grid"
    assert info2["plotted_points"] == 0
    assert info2["total_nnz"] == 0


def test_extreme_aspect_ratio_falls_back_to_enlarged_markers():
    # 1 x 500 has only 500 cells (<= 5000) but each cell is < 1 pt wide on a 7x5 figure.
    matrix = CSRMatrix.from_coo(1, 500, [(0, 10, 1.0), (0, 250, 2.0), (0, 490, 3.0)])
    fig = _make_figure(figsize=(7.0, 5.0))
    status = evaluate_visualization_status(matrix, fig)
    assert status["regime"] == "enlarged_markers"
    assert status["status"] == "Complete — Enlarged Markers"
    assert status["estimated_cell_pt"][0] < 3.0

    info = draw_heatmap(fig, matrix, title="Extreme aspect ratio")
    fig.canvas.draw()
    assert info["regime"] == "enlarged_markers"
    assert info["plotted_points"] == 3


def test_no_dense_called_and_csr_arrays_untouched():
    matrix = CSRMatrix.from_coo(100, 100, [(0, 1, 2.5), (50, 50, -3.0), (99, 98, 7.0)])
    ptr_before = matrix.row_ptr.copy()
    col_before = matrix.col_idx.copy()
    val_before = matrix.values.copy()

    proxy = _NoDenseMatrixProxy(matrix)
    fig = _make_figure()
    info = draw_heatmap(fig, proxy, title="No dense check")
    fig.canvas.draw()

    assert info["plotted_points"] == 3
    assert np.array_equal(matrix.row_ptr, ptr_before)
    assert np.array_equal(matrix.col_idx, col_before)
    assert np.array_equal(matrix.values, val_before)
    assert not matrix.row_ptr.flags.writeable
    assert not matrix.col_idx.flags.writeable
    assert not matrix.values.flags.writeable


def test_legacy_caller_signature_and_legend_present():
    matrix = CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    fig = _make_figure()
    # Exact call shape used by src/gui/app.py
    info = draw_heatmap(
        fig,
        matrix,
        title="Input matrix A",
        highlight_cells=((0, 1),),
        highlight_row=None,
        max_points=5000,
        max_annotations=100,
    )
    fig.canvas.draw()

    for key in ("status", "plotted_points", "annotated_points", "total_nnz"):
        assert key in info
    assert len(fig.legends) == 1
    legend_labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert len(legend_labels) == 4
