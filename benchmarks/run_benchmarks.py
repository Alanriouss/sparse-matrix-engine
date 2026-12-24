"""Chương trình điều phối: chạy tất cả ca benchmark, ghi CSV + JSON.

PHẠM VI ĐO THỜI GIAN: dữ liệu COO đã nằm sẵn trong RAM (mảng NumPy).
  - t_conv   = thời gian from_coo (COO -> CSR)
  - t_matvec = thời gian matvec SAU khi đã chuyển đổi
  Không tính thời gian sinh dữ liệu và đọc file. Chuyển đổi và matvec được báo cáo RIÊNG, không cộng.
Mỗi ca: CSR đo trong một tiến trình, Dense (chỉ ca nhỏ) đo trong tiến trình khác.
Trước khi so thời gian, kết quả CSR phải khớp đáp án.
"""

import argparse     # giúp chương trình Python đọc được các giá trị bạn gõ kèm ngay lúc chạy lệnh trên Terminal/Command
import csv
import json
import platform     # hỏi tên hệ điều hành và phiên bản Python của máy
import subprocess   # cho phép chương trình này chạy một chương trình khác - hay đi đôi với argparse
import sys
import tempfile
from pathlib import Path
import numpy as np
from gen_matrix import generate_coo, make_x

SEED = 42
REPEAT = 5
MIB = 1024 * 1024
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

"""----------------------------------------------------------------------------------------------------------"""

def per_nnz(total_bytes, nnz):
    """Chia cho nnz; nnz = 0 thì trả None (sẽ ghi N/A), không chia cho 0."""
    return None if nnz == 0 else total_bytes / nnz


def run_mode(mode, coo_path, n, tmp_dir, name):
    """Chạy measure_case.py ở MỘT tiến trình riêng. Trả về (kết quả JSON, vector y)."""
    y_path = Path(tmp_dir) / f"{name}_{mode}_y.npy"
    proc = subprocess.run(
        [sys.executable, str(HERE / "measure_case.py"), mode, str(coo_path),
         str(n), str(REPEAT), str(y_path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout), np.load(y_path)


def reference_matvec(coo, n):
    """Đáp án chuẩn y = A @ x tính thẳng từ COO (không qua CSR, không qua Dense)."""
    rows = coo[:, 0].astype(np.int64)
    cols = coo[:, 1].astype(np.int64)
    return np.bincount(rows, weights=coo[:, 2] * make_x(n)[cols], minlength=n)


def run_case(name, kind, n, target_nnz, dense_compare, tmp_dir):
    # 1. Sinh ma trận thử, ghi ra file tạm, tính đáp án chuẩn
    coo = generate_coo(kind, n, n, target_nnz, SEED)
    path = Path(tmp_dir) / f"{name}.npy"
    np.save(path, coo)                # lưu ra đĩa để tiến trình con nạp lại
    y_ref = reference_matvec(coo, n)  # đáp án chuẩn, tính thẳng từ COO
    del coo                           # giải phóng RAM của tiến trình điều phối

    row = {"case": name, "kind": kind, "n_rows": n, "n_cols": n, "seed": SEED,
           "target_nnz": target_nnz}

    # 2. Đo CSR (tiến trình riêng), kiểm tra đúng sai TRƯỚC khi nói chuyện tốc độ
    csr, y_csr = run_mode("csr", path, n, tmp_dir, name)
    row.update(csr)
    nnz = row["actual_nnz"]
    if not np.allclose(y_csr, y_ref, rtol=1e-9, atol=1e-12):
        raise RuntimeError(f"{name}: CSR matvec KHÁC đáp án chuẩn")
    row["csr_correct"] = True

    # 3. Đo Dense thật (tiến trình riêng, chỉ ca nhỏ) rồi so với CSR
    if dense_compare:
        dense, y_dense = run_mode("dense", path, n, tmp_dir, name)
        row.update(dense)
        if not np.allclose(y_csr, y_dense, rtol=1e-9, atol=1e-12):
            raise RuntimeError(f"{name}: CSR và Dense cho kết quả KHÁC nhau")
        row["csr_dense_match"] = True
        row["max_abs_diff"] = float(np.abs(y_csr - y_dense).max())
    else:
        row["dense_rss_peak_bytes"] = None   # quá lớn để đo thật: KHÔNG thay bằng số lý thuyết

    # 4. Dán nhãn: nnz có khớp mục tiêu không, và ba chỉ số Memory/NNZ
    row["nnz_match"] = (nnz == target_nnz)
    row["dense_theoretical_bytes"] = 8 * n * n    # chỉ để tham khảo, KHÔNG phải RSS của Dense
    row["csr_array_bytes_per_nnz"] = per_nnz(row["csr_bytes"], nnz)
    row["csr_rss_peak_bytes_per_nnz"] = per_nnz(row["csr_rss_peak_bytes"], nnz)
    row["csr_rss_delta_bytes_per_nnz"] = per_nnz(
        row["csr_rss_peak_bytes"] - row["csr_rss_base_bytes"], nnz)
    return row


"""----------------------------------------------------------------------------------------------------------"""

def fmt(value, spec):
    return "N/A" if value is None else format(value, spec)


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

    # Việc 2: ghi sổ (JSON và CSV). RSS lưu bằng BYTE, thời gian bằng GIÂY.
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    meta = {"python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.platform(), "seed": SEED, "repeat": REPEAT,
            "rss_unit": "bytes", "time_unit": "seconds"}
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2), encoding="utf-8")

    first = ["case", "kind", "n_rows", "n_cols", "seed", "target_nnz", "actual_nnz", "nnz_match"]
    cols = first + [c for c in sorted({k for r in rows for k in r}) if c not in first]
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="N/A")
        w.writeheader()
        w.writerows({k: ("N/A" if v is None else v) for k, v in r.items()} for r in rows)

    # Việc 3: bảng tóm tắt ra màn hình. RSS đổi sang MiB CHỈ ở đây, để hiển thị.
    print(f"\n{'ca':16s} {'nnz':>9s} {'conv med [min-max] (s)':>26s} {'matvec med (s)':>15s} "
          f"{'CSR RSS':>8s} {'Dense RSS':>10s} {'B/nnz csr':>9s} {'B/nnz rssΔ':>10s}")
    for r in rows:
        conv = f"{r['t_conv_median_s']:.4f} [{r['t_conv_min_s']:.4f}-{r['t_conv_max_s']:.4f}]"
        dense_rss = r.get("dense_rss_peak_bytes")
        print(f"{r['case']:16s} {r['actual_nnz']:9d} {conv:>26s} {r['t_matvec_median_s']:15.4f} "
              f"{r['csr_rss_peak_bytes']/MIB:8.1f} "
              f"{fmt(None if dense_rss is None else dense_rss/MIB, '10.1f'):>10s} "
              f"{fmt(r['csr_array_bytes_per_nnz'], '9.1f'):>9s} "
              f"{fmt(r['csr_rss_delta_bytes_per_nnz'], '10.1f'):>10s}")
    print(f"\nĐã ghi {out_dir/'results.csv'} và results.json")


if __name__ == "__main__":
    main()