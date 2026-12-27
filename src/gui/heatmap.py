"""Draw a bounded Nonzero Pattern directly from CSR arrays."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from src.gui import theme

DEFAULT_MAX_POINTS = 5000
DEFAULT_MAX_ANNOTATIONS = 100
MIN_EXACT_CELL_PT = 3.0
MIN_ENLARGED_MARKER_AREA = 14.0
MAX_ANNOTATED_DIM = 10

# Conservative usable plot-box fractions of a Figure after axis labels, title,
# and the bottom legend are accounted for.
DEFAULT_AXES_WIDTH_FRACTION = 0.76
DEFAULT_AXES_HEIGHT_FRACTION = 0.68

ENLARGED_MARKERS_NOTICE = (
    "Tất cả NNZ được vẽ bằng điểm phóng to để dễ nhìn — không theo tỉ lệ ô thật."
)

# Retained baseline module-level aliases aligned with the B+ palette.
ZERO_COLOR = theme.ZERO_CELL
NONZERO_COLOR = theme.ACCENT
HIGHLIGHT_COLOR = theme.TEXT_PRIMARY


def estimate_cell_size_pt(
    fig: Figure,
    n_rows: int,
    n_cols: int,
    ax=None,
) -> tuple[float, float]:
    """Estimate rendered cell width and height in typographic points (pt).

    Uses the actual Axes position fraction when an Axes is provided, capped by
    conservative fractions that leave room for titles, axis labels, and legend.
    This 3.0 pt threshold is an initial readability heuristic, not a strict
    geometric guarantee.
    """
    if n_rows <= 0 or n_cols <= 0:
        return (0.0, 0.0)

    width_frac = DEFAULT_AXES_WIDTH_FRACTION
    height_frac = DEFAULT_AXES_HEIGHT_FRACTION
    if ax is not None:
        pos = ax.get_position()
        width_frac = min(width_frac, float(pos.width))
        height_frac = min(height_frac, float(pos.height))

    avail_w_pt = fig.get_figwidth() * 72.0 * width_frac
    avail_h_pt = fig.get_figheight() * 72.0 * height_frac
    return (avail_w_pt / n_cols, avail_h_pt / n_rows)


def evaluate_visualization_status(
    matrix,
    fig: Figure,
    max_points: int = DEFAULT_MAX_POINTS,
    min_cell_pt: float = MIN_EXACT_CELL_PT,
    ax=None,
) -> dict:
    """Determine the visualization regime, plotted count, and reason for a matrix.

    Args:
        matrix: A CSRMatrix (or compatible object with shape, nnz, row_ptr, col_idx, values).
        fig: Target Matplotlib Figure used to estimate available plot size.
        max_points: Maximum NNZ (and exact-grid cell count) allowed for plotting.
        min_cell_pt: Minimum estimated cell width and height (pt) for Exact Grid.
        ax: Optional Matplotlib Axes whose bounding box refines the area estimate.

    Returns:
        dict with keys:
            - regime: "exact_grid" | "enlarged_markers" | "disabled"
            - status: "Complete" | "Complete — Enlarged Markers" | "Disabled"
            - plotted_points: int
            - total_nnz: int
            - reason: str
            - notice: str
            - estimated_cell_pt: tuple[float, float] | None
    """
    n_rows, n_cols = matrix.shape
    nnz = matrix.nnz

    if nnz > max_points:
        message = (
            f"Visualization disabled: NNZ ({nnz:,}) exceeds the "
            f"{max_points:,} display limit;\nplotted = 0."
        )
        return {
            "regime": "disabled",
            "status": "Disabled",
            "plotted_points": 0,
            "total_nnz": nnz,
            "reason": f"NNZ ({nnz:,}) exceeds the {max_points:,} display limit.",
            "notice": message,
            "estimated_cell_pt": None,
        }

    total_cells = n_rows * n_cols
    cell_w_pt, cell_h_pt = estimate_cell_size_pt(fig, n_rows, n_cols, ax=ax)

    if (
        total_cells > 0
        and total_cells <= max_points
        and cell_w_pt >= min_cell_pt
        and cell_h_pt >= min_cell_pt
    ):
        return {
            "regime": "exact_grid",
            "status": "Complete",
            "plotted_points": nnz,
            "total_nnz": nnz,
            "reason": (
                f"Exact grid feasible ({total_cells:,} cells <= {max_points:,}; "
                f"estimated cell {cell_w_pt:.1f}×{cell_h_pt:.1f} pt >= {min_cell_pt:.1f} pt)."
            ),
            "notice": "",
            "estimated_cell_pt": (cell_w_pt, cell_h_pt),
        }

    if total_cells > max_points:
        reason = (
            f"Total cells ({total_cells:,}) exceed {max_points:,}; "
            f"rendering all {nnz:,} nonzero entries with enlarged markers."
        )
    else:
        reason = (
            f"Estimated cell size ({cell_w_pt:.2f}×{cell_h_pt:.2f} pt) is below "
            f"{min_cell_pt:.1f} pt; rendering all {nnz:,} nonzero entries with enlarged markers."
        )

    return {
        "regime": "enlarged_markers",
        "status": "Complete — Enlarged Markers",
        "plotted_points": nnz,
        "total_nnz": nnz,
        "reason": reason,
        "notice": ENLARGED_MARKERS_NOTICE,
        "estimated_cell_pt": (cell_w_pt, cell_h_pt),
    }


def _extract_nonzero_coordinates(matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover (rows, cols, values) directly from CSR arrays without densifying."""
    row_counts = np.diff(matrix.row_ptr)
    rows = np.repeat(np.arange(matrix.n_rows, dtype=np.int64), row_counts)
    return rows, matrix.col_idx, matrix.values


def _add_legend(fig: Figure) -> None:
    """Place a concise, non-intrusive legend explaining all marker colors."""
    handles = [
        Patch(facecolor=theme.ZERO_CELL, edgecolor=theme.BORDER_STRONG, label="Zero / chưa lưu"),
        Patch(facecolor=theme.ACCENT, edgecolor=theme.ACCENT, label="Input A nonzero"),
        Patch(facecolor=theme.SLATE_BLUE, edgecolor=theme.SLATE_BLUE, label="Result Aᵀ nonzero"),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="none",
            markeredgecolor=theme.TEXT_PRIMARY,
            markeredgewidth=1.8,
            markersize=8,
            label="Highlight get / row_sum",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor=theme.SURFACE,
        edgecolor=theme.BORDER,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
        handlelength=1.2,
        columnspacing=1.2,
    )


def _draw_highlights(ax, n_rows: int, n_cols: int, highlight_cells, highlight_row) -> None:
    """Outline selected cells (get) and/or row (row_sum), ignoring out-of-range indices."""
    for row, col in highlight_cells:
        if 0 <= row < n_rows and 0 <= col < n_cols:
            ax.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor=theme.TEXT_PRIMARY,
                    linewidth=2.2,
                    zorder=5,
                )
            )

    if highlight_row is not None and 0 <= highlight_row < n_rows:
        ax.add_patch(
            Rectangle(
                (-0.5, highlight_row - 0.5),
                n_cols,
                1,
                fill=False,
                edgecolor=theme.TEXT_PRIMARY,
                linewidth=2.2,
                zorder=5,
            )
        )


def draw_heatmap(
    fig: Figure,
    matrix,
    title: str = "",
    highlight_cells=(),
    highlight_row=None,
    max_points: int = DEFAULT_MAX_POINTS,
    max_annotations: int = DEFAULT_MAX_ANNOTATIONS,
    is_transpose: bool = False,
) -> dict:
    """Draw a bounded Nonzero Pattern directly from CSR arrays.

    Regimes:
        - Exact Grid: nnz <= max_points, n_rows * n_cols <= max_points, and
          estimated cell width/height >= 3.0 pt. Shows zero and nonzero cells.
        - Enlarged Markers: nnz <= max_points when Exact Grid is not readable.
          Plots all actual nonzero entries with area >= 14 pt^2 and an explicit notice.
        - Disabled: nnz > max_points. Plots 0 points and shows an explicit Disabled message.

    Args:
        fig: Matplotlib Figure to clear and render into.
        matrix: CSRMatrix (never densified or mutated).
        title: Plot title prefix.
        highlight_cells: Iterable of (row, col) pairs to outline (e.g., from get()).
        highlight_row: Optional row index to outline (e.g., from row_sum()).
        max_points: Maximum NNZ and exact-grid cell count (default 5,000).
        max_annotations: Maximum cell count eligible for numeric annotations.
        is_transpose: False for Input A (Terracotta), True for Result A^T (Slate Blue).

    Returns:
        dict containing status, regime, plotted_points, annotated_points,
        total_nnz, reason, notice, and estimated_cell_pt.
    """
    fig.clear()
    fig.patch.set_facecolor(theme.CANVAS)
    ax = fig.add_subplot(111)
    ax.set_facecolor(theme.SURFACE)

    for spine in ax.spines.values():
        spine.set_edgecolor(theme.BORDER_STRONG)
        spine.set_linewidth(0.9)

    n_rows, n_cols = matrix.shape
    nnz = matrix.nnz
    marker_color = theme.nonzero_color(is_transpose=is_transpose)
    info = evaluate_visualization_status(matrix, fig, max_points=max_points, ax=ax)

    if info["regime"] == "disabled":
        ax.set_title(
            f"{title} [{n_rows:,} × {n_cols:,}] — Disabled",
            color=theme.TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            info["notice"],
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=theme.WARNING,
            fontsize=10,
            fontweight="bold",
            wrap=True,
            bbox={
                "boxstyle": "square,pad=0.8",
                "facecolor": theme.WARNING_SOFT,
                "edgecolor": theme.WARNING,
                "linewidth": 1.2,
            },
        )
        _add_legend(fig)
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
        info["annotated_points"] = 0
        return info

    rows, cols, values = _extract_nonzero_coordinates(matrix)
    annotated_points = 0

    if info["regime"] == "exact_grid":
        cell_w_pt, cell_h_pt = info["estimated_cell_pt"]
        marker_side = min(cell_w_pt, cell_h_pt) * 0.88
        marker_area = marker_side ** 2

        total_cells = n_rows * n_cols
        grid_positions = np.arange(total_cells, dtype=np.int64)
        grid_rows = grid_positions // n_cols
        grid_cols = grid_positions % n_cols

        ax.scatter(
            grid_cols,
            grid_rows,
            color=theme.ZERO_CELL,
            marker="s",
            s=marker_area,
            edgecolors=theme.SURFACE,
            linewidths=0.5,
            zorder=2,
        )

        if nnz > 0:
            ax.scatter(
                cols,
                rows,
                color=marker_color,
                marker="s",
                s=marker_area,
                edgecolors=theme.SURFACE,
                linewidths=0.5,
                zorder=3,
            )

        # Optional numeric annotations only for very small matrices (<= 10x10).
        if (
            n_rows <= MAX_ANNOTATED_DIM
            and n_cols <= MAX_ANNOTATED_DIM
            and total_cells <= max_annotations
            and nnz > 0
        ):
            for r, c, val in zip(rows, cols, values):
                ax.text(
                    int(c),
                    int(r),
                    f"{float(val):g}",
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=9,
                    fontweight="bold",
                    zorder=4,
                )
            annotated_points = nnz

        if n_cols <= 15:
            ax.set_xticks(range(n_cols))
        if n_rows <= 15:
            ax.set_yticks(range(n_rows))
        ax.set_aspect("equal", adjustable="box")
        bottom_margin = 0.09
    else:
        # Enlarged Markers regime: plot all actual NNZ with >= 14 pt^2 marker area.
        marker_area = max(MIN_ENLARGED_MARKER_AREA, 18.0)
        if nnz > 0:
            ax.scatter(
                cols,
                rows,
                color=marker_color,
                marker="s",
                s=marker_area,
                edgecolors="none",
                alpha=0.92,
                zorder=3,
            )

        fig.text(
            0.5,
            0.095,
            info["notice"],
            ha="center",
            va="center",
            color=theme.WARNING,
            fontsize=8.8,
            fontweight="bold",
            bbox={
                "boxstyle": "square,pad=0.35",
                "facecolor": theme.WARNING_SOFT,
                "edgecolor": theme.WARNING,
                "linewidth": 0.9,
            },
        )
        bottom_margin = 0.145

    _draw_highlights(ax, n_rows, n_cols, highlight_cells, highlight_row)

    ax.set_xlim(-0.5, max(n_cols - 0.5, 0.5))
    ax.set_ylim(max(n_rows - 0.5, 0.5), -0.5)
    ax.set_xlabel("Column (j)", color=theme.TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("Row (i)", color=theme.TEXT_SECONDARY, fontsize=9)
    ax.tick_params(colors=theme.TEXT_SECONDARY, labelsize=8.5)
    ax.set_title(
        f"{title} [{n_rows:,} × {n_cols:,}] — {info['status']}",
        color=theme.TEXT_PRIMARY,
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )

    _add_legend(fig)
    fig.tight_layout(rect=(0.02, bottom_margin, 1.0, 1.0))

    info["annotated_points"] = annotated_points
    return info
