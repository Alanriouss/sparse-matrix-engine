
"""Draw a bounded Nonzero Map directly from CSR arrays."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


DEFAULT_MAX_POINTS = 5000
DEFAULT_MAX_ANNOTATIONS = 100

ZERO_COLOR = "#E8EFF0"
NONZERO_COLOR = "#087F83"
HIGHLIGHT_COLOR = "#0D47A1"


def draw_heatmap(
    fig: Figure,
    matrix,
    title="",
    highlight_cells=(),
    highlight_row=None,
    max_points=DEFAULT_MAX_POINTS,
    max_annotations=DEFAULT_MAX_ANNOTATIONS,
):
    """Draw a bounded binary Nonzero Map from CSR arrays.

    Small matrices show both zero and nonzero cells.
    Large matrices show only nonzero positions.

    max_annotations is retained for compatibility with existing GUI calls.
    """
    fig.clear()
    ax = fig.add_subplot(111)

    n_rows, n_cols = matrix.shape
    nnz = matrix.nnz

    if nnz > max_points:
        ax.set_title(f"{title} (visualization disabled)")
        ax.set_xlabel("Column (j)")
        ax.set_ylabel("Row (i)")
        ax.text(
            0.5,
            0.5,
            f"Visualization disabled: NNZ exceeds {max_points:,}.\n"
            f"Actual NNZ = {nnz:,}; plotted = 0.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        fig.tight_layout()

        return {
            "status": "Disabled",
            "plotted_points": 0,
            "annotated_points": 0,
            "total_nnz": nnz,
        }

    # Recover row positions directly from CSR arrays.
    positions = np.arange(nnz, dtype=np.int64)
    rows = (
        np.searchsorted(matrix.row_ptr, positions, side="right") - 1
    )
    cols = matrix.col_idx

    total_cells = n_rows * n_cols

    # Adjust marker size according to matrix dimensions.
    if n_rows > 0 and n_cols > 0:
        cell_width = fig.get_figwidth() * 72 / n_cols
        cell_height = fig.get_figheight() * 72 / n_rows

        marker_side = min(22, cell_width, cell_height) * 0.88
        marker_size = marker_side ** 2
    else:
        marker_size = 55

    # For small matrices, draw the complete grid.
    # The grid is bounded by max_points to avoid dense visualization
    # of large matrices.
    if total_cells <= max_points and total_cells > 0:
        grid_positions = np.arange(total_cells, dtype=np.int64)

        grid_rows = grid_positions // n_cols
        grid_cols = grid_positions % n_cols

        ax.scatter(
            grid_cols,
            grid_rows,
            color=ZERO_COLOR,
            marker="s",
            s=marker_size,
	    edgecolors="white",
            linewidths=0.5,
        )

    # Draw nonzero positions using one consistent color.
    if nnz > 0:
        ax.scatter(
            cols,
            rows,
            color=NONZERO_COLOR,
            marker="s",
            s=marker_size,
	    edgecolors="white",
            linewidths=0.5,
        )

    # Highlight selected cells.
    for row, col in highlight_cells:
        if 0 <= row < n_rows and 0 <= col < n_cols:
            ax.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor=HIGHLIGHT_COLOR,
                    linewidth=2,
                )
            )

    # Highlight a selected row.
    if highlight_row is not None and 0 <= highlight_row < n_rows:
        ax.add_patch(
            Rectangle(
                (-0.5, highlight_row - 0.5),
                n_cols,
                1,
                fill=False,
                edgecolor=HIGHLIGHT_COLOR,
                linewidth=2,
            )
        )

    ax.set_xlim(-0.5, max(n_cols - 0.5, 0.5))
    ax.set_ylim(max(n_rows - 0.5, 0.5), -0.5)

    ax.set_xlabel("Column (j)")
    ax.set_ylabel("Row (i)")
    ax.set_title(f"{title} [{n_rows} x {n_cols}]")
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()

    return {
        "status": "Complete",
        "plotted_points": nnz,
        "annotated_points": 0,
        "total_nnz": nnz,
    }
