"""Vẽ heatmap cho ma trận thưa bằng Matplotlib (không phụ thuộc tkinter)."""

from __future__ import annotations

import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def draw_heatmap(fig: Figure, dense, title="", highlight_cells=(), highlight_row=None):
    """Xoá `fig` và vẽ heatmap của ma trận dense (list of list).

    - Ô bằng 0 (ô không lưu trong CSR) tô xám nhạt.
    - Ô khác 0 tô theo giá trị và ghi số trực tiếp lên ô.
    - `highlight_cells` / `highlight_row` được viền xanh đậm để thấy operation tác động vào đâu.
    """
    import numpy as np  # NumPy nằm trong requirements.txt của dự án

    fig.clf()
    ax = fig.add_subplot(111)

    a = np.array(dense, dtype=float)
    n_rows, n_cols = a.shape
    masked = np.ma.masked_where(a == 0, a)

    has_negative = bool((a < 0).any())
    nonzero_abs = np.abs(a[a != 0])
    vmax = float(nonzero_abs.max()) if nonzero_abs.size else 1.0
    if has_negative:
        cmap = matplotlib.colormaps["coolwarm"].copy()
        vmin = -vmax
    else:
        cmap = matplotlib.colormaps["YlOrRd"].copy()
        vmin = 0.0
    cmap.set_bad("#eceff1")

    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")

    # ghi giá trị lên các ô khác 0
    for r in range(n_rows):
        for c in range(n_cols):
            if a[r, c] != 0:
                dark = abs(a[r, c]) > 0.6 * vmax
                ax.text(c, r, f"{a[r, c]:g}", ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white" if dark else "black")

    # lưới ô
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xticks([x - 0.5 for x in range(n_cols + 1)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(n_rows + 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("cột (j)")
    ax.set_ylabel("hàng (i)")
    ax.set_title(f"{title}   [{n_rows} x {n_cols}]" if title else f"[{n_rows} x {n_cols}]",
                 fontsize=11)

    # highlight
    for (r, c) in highlight_cells:
        if 0 <= r < n_rows and 0 <= c < n_cols:
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                   edgecolor="#0d47a1", linewidth=3.5))
    if highlight_row is not None and 0 <= highlight_row < n_rows:
        ax.add_patch(Rectangle((-0.5, highlight_row - 0.5), n_cols, 1, fill=False,
                               edgecolor="#0d47a1", linewidth=3.5))

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="giá trị")
    fig.tight_layout()
    return ax
