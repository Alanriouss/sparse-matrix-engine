
"""Draw a sparse matrix directly from CSR data."""

import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def draw_heatmap(
    fig: Figure,
    matrix,
    title="",
    highlight_cells=(),
    highlight_row=None,
    max_points=5000,
):
    """Draw nonzero entries without converting CSR to a dense matrix."""

    fig.clf()
    ax = fig.add_subplot(111)

    n_rows, n_cols = matrix.shape
    nnz = matrix.nnz

    # Avoid plotting too many points for large matrices.
    if nnz > max_points:
        ax.set_title(f"{title} (visualization disabled: {nnz} nonzeros)")
        ax.set_xlabel("Column (j)")
        ax.set_ylabel("Row (i)")
        ax.text(
            0.5, 0.5,
            f"Too many nonzero entries to display.\nNNZ = {nnz}",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        fig.tight_layout()
        return ax

    rows = []
    cols = []
    values = []

    # Read nonzero entries directly from CSR arrays.
    for i in range(n_rows):
        start = matrix.row_ptr[i]
        end = matrix.row_ptr[i + 1]

        for k in range(start, end):
            rows.append(i)
            cols.append(int(matrix.col_idx[k]))
            values.append(float(matrix.values[k]))

    if values:
        max_abs = max(abs(v) for v in values)
        has_negative = any(v < 0 for v in values)

        if has_negative:
            cmap = matplotlib.colormaps["coolwarm"]
            vmin, vmax = -max_abs, max_abs
        else:
            cmap = matplotlib.colormaps["YlOrRd"]
            vmin, vmax = 0, max_abs

        scatter = ax.scatter(
            cols,
            rows,
            c=values,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            marker="s",
            s=100,
        )

        for x, y, value in zip(cols, rows, values):
            ax.text(
                x, y, f"{value:g}",
                ha="center",
                va="center",
                fontsize=9,
            )

        fig.colorbar(scatter, ax=ax, label="Value")

    # Highlight selected cells.
    for r, c in highlight_cells:
        if 0 <= r < n_rows and 0 <= c < n_cols:
            ax.add_patch(
                Rectangle(
                    (c - 0.5, r - 0.5),
                    1, 1,
                    fill=False,
                    edgecolor="#0d47a1",
                    linewidth=2,
                )
            )

    # Highlight selected row.
    if highlight_row is not None and 0 <= highlight_row < n_rows:
        ax.add_patch(
            Rectangle(
                (-0.5, highlight_row - 0.5),
                n_cols, 1,
                fill=False,
                edgecolor="#0d47a1",
                linewidth=2,
            )
        )

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xlabel("Column (j)")
    ax.set_ylabel("Row (i)")
    ax.set_title(f"{title} [{n_rows} x {n_cols}]")

    fig.tight_layout()
    return ax
