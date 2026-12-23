"""Vẽ ba biểu đồ của báo cáo benchmark từ số đo đã có.

Chạy từ thư mục gốc repo, sau khi đã chạy run_benchmarks.py:

    python3 benchmarks/plot_results.py

File này CHỈ vẽ, không đo lại. Mọi con số lấy thẳng từ benchmarks/results/results.json,
nên biểu đồ luôn khớp với số đo. Chữ trong hình là tiếng Anh để dùng lại được trên slide.

    memory.png       CSR và Dense chiếm bao nhiêu byte, khi ma trận lớn dần
    time.png         thời gian tăng thế nào khi số phần tử tăng 10 lần
    dense_wins.png   ca mật độ 60%, nơi Dense thắng CSR
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # vẽ thẳng ra file ảnh, không mở cửa sổ
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = ROOT / "benchmarks" / "results" / "results.json"
FIGURE_DIR = ROOT / "reports" / "figures"

# Mỗi phương pháp giữ một màu trong cả ba hình.
CSR_COLOR = "#257de0"
DENSE_COLOR = "#f47230"
CONVERSION_COLOR = "#6a4ce2"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"

MB = 1_000_000
MIB = 1024 * 1024

plt.rcParams.update({
    "font.size": 11, "text.color": TEXT, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})


def format_bytes(size):
    """168008 thành "168 KB". Dùng hệ 1000, giống bảng trong báo cáo."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if size >= scale:
            return f"{size / scale:.3g} {unit}"
    return f"{size} B"


def save(figure, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("Đã vẽ", FIGURE_DIR / name)


def plot_memory(rows):
    """Mỗi ca hai chấm: CSR và Dense. Khoảng cách giữa hai chấm là phần chênh lệch."""
    cases = [("dense_preferred", "1,000 × 1,000\n60% full"),
             ("uniform_10k", "1,000 × 1,000\n1% full"),
             ("uniform_100k", "10,000 × 10,000\n0.1% full"),
             ("uniform_1M", "100,000 × 100,000\n0.01% full")]
    figure, axes = plt.subplots(figsize=(8, 4))

    for y, (name, _) in enumerate(reversed(cases)):
        csr, dense = rows[name]["csr_bytes"], rows[name]["dense_theoretical_bytes"]
        axes.plot([csr, dense], [y, y], color=GRID, linewidth=3, zorder=1)
        for size, color, label in ((csr, CSR_COLOR, "CSR"), (dense, DENSE_COLOR, "Dense (8 × rows × cols)")):
            axes.scatter(size, y, s=90, color=color, zorder=2, label=label if y == 0 else None)
            on_left = size == min(csr, dense)
            axes.annotate(format_bytes(size), (size, y), xytext=(-9 if on_left else 9, 0),
                          textcoords="offset points", va="center", ha="right" if on_left else "left")

    # Trục log: mỗi vạch gấp 10 lần vạch trước. Trục thường thì chấm 168 KB dính sát số 0.
    axes.set_xscale("log")
    axes.set_xlim(2e4, 2e12)
    axes.set_xticks([1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11],
                    ["100 KB", "1 MB", "10 MB", "100 MB", "1 GB", "10 GB", "100 GB"])
    axes.minorticks_off()
    axes.set_yticks(range(len(cases)), [label for _, label in reversed(cases)])
    axes.set_ylim(-0.6, len(cases) - 0.4)
    axes.grid(axis="x", color=GRID)
    axes.set_xlabel("Matrix storage (log scale)")
    axes.set_title("The emptier the matrix, the more CSR saves", loc="left", weight="bold", pad=30)
    axes.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2, frameon=False)
    save(figure, "memory.png")


def plot_time(rows):
    """Hai đường thẳng trên trục log-log, độ dốc 1, nghĩa là phần tử tăng 10 thì thời gian tăng 10."""
    figure, axes = plt.subplots(figsize=(8, 4.2))
    points = [rows["uniform_10k"], rows["uniform_100k"], rows["uniform_1M"]]
    nnz = [row["actual_nnz"] for row in points]

    for key, color, label, above in (("t_conv_median_s", CONVERSION_COLOR, "COO to CSR", True),
                                     ("t_matvec_median_s", CSR_COLOR, "matvec", False)):
        ms = [row[key] * 1000 for row in points]
        axes.plot(nnz, ms, color=color, linewidth=2, marker="o", markersize=8, label=label)
        for x, y in zip(nnz, ms):
            axes.annotate(f"{y:.3g} ms", (x, y), xytext=(0, 11 if above else -19),
                          textcoords="offset points", ha="center")

    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(6e3, 1.7e6)
    axes.set_ylim(0.8, 1000)
    axes.set_xticks(nnz, ["10,000", "100,000", "1,000,000"])
    axes.set_yticks([1, 10, 100, 1000], ["1 ms", "10 ms", "100 ms", "1,000 ms"])
    axes.minorticks_off()
    axes.grid(color=GRID)
    axes.set_xlabel("Non-zero elements (log scale)")
    axes.set_title("10 times more elements takes about 10 times longer", loc="left", weight="bold", pad=30)
    axes.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2, frameon=False)
    save(figure, "time.png")


def plot_dense_wins(rows):
    """Ba chỉ số có ba đơn vị khác nhau, nên là ba hình nhỏ, mỗi hình một trục riêng."""
    row = rows["dense_preferred"]
    panels = [
        ("Matrix storage", "MB", row["csr_bytes"] / MB, row["dense_nbytes"] / MB),
        ("Peak process RSS", "MiB", row["csr_rss_peak_bytes"] / MIB, row["dense_rss_peak_bytes"] / MIB),
        ("matvec time", "ms", row["t_matvec_median_s"] * 1000, row["t_dense_matvec_median_s"] * 1000),
    ]
    figure, all_axes = plt.subplots(1, 3, figsize=(8, 3.4))

    for axes, (title, unit, csr, dense) in zip(all_axes, panels):
        axes.bar(["CSR", "Dense"], [csr, dense], width=0.45, color=[CSR_COLOR, DENSE_COLOR])
        for x, value in enumerate((csr, dense)):
            text = f"{value:.1f}" if value >= 1 else f"{value:.3f}"
            axes.annotate(f"{text} {unit}", (x, value), xytext=(0, 5),
                          textcoords="offset points", ha="center")
        axes.set_title(title, fontsize=11, color=MUTED)
        axes.set_ylim(0, csr * 1.15)
        axes.set_yticks([])                 # cột nào cũng ghi sẵn số nên không cần trục
        axes.spines["left"].set_visible(False)
        axes.tick_params(axis="x", length=0)

    figure.suptitle("At 60% full, Dense wins on all three (1,000 × 1,000)",
                    x=0.02, ha="left", weight="bold", fontsize=12)
    figure.tight_layout()
    save(figure, "dense_wins.png")


def main():
    if not RESULT_PATH.exists():
        raise SystemExit("Chưa có số đo. Chạy trước: python3 benchmarks/run_benchmarks.py")
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    rows = {row["case"]: row for row in result["rows"]}  # tra theo tên ca cho dễ
    if "uniform_1M" not in rows:
        raise SystemExit("Thiếu ca lớn. Chạy lại run_benchmarks.py, không kèm --quick")

    plot_memory(rows)
    plot_time(rows)
    plot_dense_wins(rows)


if __name__ == "__main__":
    main()
