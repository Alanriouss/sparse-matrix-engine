"""Chương trình điều phối: chạy tất cả ca benchmark, ghi CSV + JSON."""
import argparse     # giúp chương trình Python đọc được các giá trị bạn gõ kèm ngay lúc chạy lệnh trên Terminal/Command
import csv
import json
import platform     # hỏi tên hệ điều hành và phiên bản Python của máy
import subprocess   # cho phép chương trình này chạy một chương trình khác - hay đi đôi với argparse
import sys
import tempfile
from pathlib import Path
import numpy as np
from gen_matrix import generate_coo

SEED = 42
REPEAT = 5
HERE = Path(__file__).resolve().parent

# Mỗi ca: (tên, phân bố, n (vuông n x n), nnz, có đo Dense thật không?)
CASES_SMALL = [
    ("uniform_10k", "uniform", 1_000, 10_000, True),
    ("powerlaw_10k", "powerlaw", 1_000, 10_000, True),
    # Ca Dense-preferred: mật độ 60% -> Dense phải thắng.
    ("dense_preferred", "uniform", 1_000, 600_000, True),
]
CASES_LARGE = [
    ("uniform_100k", "uniform", 10_000, 100_000, False),
    ("powerlaw_100k", "powerlaw", 10_000, 100_000, False),
    ("uniform_1M", "uniform", 100_000, 1_000_000, False),
    ("powerlaw_1M", "powerlaw", 100_000, 1_000_000, False),
]


def run_case(name, kind, n, nnz, dense_compare, tmp_dir):
    # 2 sinh ma trận thử
    coo = generate_coo(kind, n, n, nnz, SEED)

    # 3 ghi ra file tạm
    path = Path(tmp_dir) / f"{name}.npy"
    np.save(path, coo)          # lưu ra đĩa để tiến trình con nạp lại
    del coo                     # giải phóng RAM của tiến trình điều phối

    # 4 tính toán
    proc = subprocess.run(
        [sys.executable, str(HERE / "measure_case.py"), str(path), str(n),
         str(REPEAT), "1" if dense_compare else "0"],
        capture_output=True, text=True, check=True,
    )

    # 5 dán nhãn kết quả
    row = json.loads(proc.stdout)
    row.update({"case": name, "kind": kind, "n_rows": n, "n_cols": n, "seed": SEED})
    return row


def main():
    # Việc 1: chọn danh sách đơn rồi làm lần lượt từng đơn
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="chỉ chạy ca nhỏ")
    args = ap.parse_args()

    cases = CASES_SMALL if args.quick else CASES_SMALL + CASES_LARGE
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            print(f"đang chạy {case[0]} ...", flush=True)
            rows.append(run_case(*case, tmp))

    # Việc 2: ghi sổ (JSON và CSV)
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    meta = {"python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.platform(), "seed": SEED, "repeat": REPEAT}
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2), encoding="utf-8")

    cols = sorted({k for r in rows for k in r})
    first = ["case", "kind", "n_rows", "n_cols", "nnz"]
    cols = first + [c for c in cols if c not in first]
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # Việc 3: dán bảng tóm tắt ra màn hình
    print(f"\n{'ca':16s} {'nnz':>9s} {'conv(s)':>8s} {'matvec(s)':>9s} "
          f"{'peakRSS':>8s} {'CSR MB':>7s} {'Dense MB':>10s}")
    for r in rows:
        print(f"{r['case']:16s} {r['nnz']:9d} {r['t_conv_s']:8.3f} {r['t_matvec_s']:9.4f} "
              f"{r['rss_peak_mb']:8.1f} {r['csr_bytes']/1e6:7.2f} {r['dense_theoretical_bytes']/1e6:10.1f}")
    print(f"\nĐã ghi {out_dir/'results.csv'} và results.json")


if __name__ == "__main__":
    main()