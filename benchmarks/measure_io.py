"""Đo RAM và thời gian của phần đọc/ghi file, với 100.000 x 100.000 và 1.000.000 phần tử.

Chạy từ thư mục gốc repo:
    python3 benchmarks/measure_io.py

Mỗi công đoạn chạy trong một tiến trình Python riêng.
Lý do: hệ điều hành chỉ cho biết mức RAM cao nhất mà tiến trình từng chạm tới, và số đó không bao giờ giảm. Đo hai công đoạn trong cùng
một tiến trình thì công đoạn nhẹ sẽ mang nhầm số của công đoạn nặng.

Vì vậy file này đóng hai vai:
    không có tham số        vai điều phối: gọi từng công đoạn, gom số, in bảng (hàm main)
    có tên một công đoạn    vai thợ: làm đúng công đoạn đó rồi in kết quả   (hàm work)
"""
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from gen_matrix import generate_coo
from measure_case import peak_rss_bytes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # để import được src/

SIZE = 100_000          # số hàng, cũng là số cột
NNZ = 1_000_000
SEED = 42               # cùng seed thì lần nào cũng ra cùng ma trận
REPEAT = 5
MIB = 1024 * 1024
RAM_BUDGET_MIB = 1024   # ngân sách 1 GiB của nhóm, ghi trong docs/week2.md

CSV_PATH = ROOT / "data" / "generated" / "large_100k_1M.csv"
NPZ_PATH = CSV_PATH.with_suffix(".npz")
RESULT_PATH = ROOT / "benchmarks" / "results" / "io_memory.json"


# ---------- Các công đoạn ----------
# import nằm trong hàm để mỗi tiến trình chỉ nạp đúng thứ nó dùng, số RAM mới sạch.

def make_csv():
    """Chuẩn bị: sinh ma trận ngẫu nhiên rồi ghi ra CSV."""
    coo = generate_coo("uniform", SIZE, SIZE, NNZ, SEED)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    # %.17g: 17 chữ số có nghĩa là đủ để đọc lại ra đúng từng bit của số thực 64 bit.
    np.savetxt(CSV_PATH, coo, fmt=["%d", "%d", "%.17g"], delimiter=",",
               header=f"{SIZE},{SIZE}", comments="")


def csv_to_coo():
    """Chỉ đọc CSV."""
    from src.io.reader import read_coo

    read_coo(CSV_PATH)


def csv_to_npz():
    """Cả quy trình: đọc CSV, dựng CSR, cất xuống đĩa."""
    from src.core import CSRMatrix
    from src.io.csr_store import save_csr
    from src.io.reader import read_coo

    coo = read_coo(CSV_PATH)
    save_csr(NPZ_PATH, CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries))


def npz_to_csr():
    """Mở lại ma trận đã cất, không đụng tới CSV."""
    from src.io.csr_store import load_csr

    load_csr(NPZ_PATH)


def check():
    """Ma trận mở từ .npz có giống hệt ma trận dựng từ CSV không? Kèm các số đo dung lượng."""
    from src.core import CSRMatrix
    from src.io.csr_store import load_csr
    from src.io.reader import read_coo

    coo = read_coo(CSV_PATH)
    loaded = load_csr(NPZ_PATH)
    index_bytes = loaded.row_ptr.nbytes + loaded.col_idx.nbytes
    return {
        "round_trip_ok": loaded == CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries),
        "nnz": loaded.nnz,
        "index_bytes": index_bytes,
        "csr_bytes": index_bytes + loaded.values.nbytes,
        "npz_file_bytes": NPZ_PATH.stat().st_size,
        "csv_file_bytes": CSV_PATH.stat().st_size,
    }


MEASURED = (csv_to_coo, csv_to_npz, npz_to_csr)
STAGES = {stage.__name__: stage for stage in (make_csv, *MEASURED, check)}


# ---------- Vai thợ ----------

def work(name):
    """Làm một công đoạn rồi in đúng một dòng JSON cho vai điều phối đọc."""
    start = time.perf_counter()
    facts = STAGES[name]() or {}
    seconds = time.perf_counter() - start
    print(json.dumps({**facts, "seconds": seconds, "peak_rss_bytes": peak_rss_bytes()}))


# ---------- Vai điều phối ----------

def run(stage):
    """Chạy một công đoạn trong tiến trình Python mới, trả về các số nó in ra."""
    process = subprocess.run([sys.executable, __file__, stage.__name__],
                             stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(process.stdout)


def main():
    print("Đang tạo file CSV ...", flush=True)
    run(make_csv)

    print(f"\n| Công đoạn | Đỉnh RSS cao nhất trong {REPEAT} lần (MiB) | Thấp nhất (MiB) | Thời gian trung vị (s) |")
    print("|---|---|---|---|")
    runs = {}
    for stage in MEASURED:
        results = runs[stage.__name__] = [run(stage) for _ in range(REPEAT)]
        peaks = [result["peak_rss_bytes"] / MIB for result in results]
        seconds = statistics.median(result["seconds"] for result in results)
        print(f"| {stage.__name__} | {max(peaks):.1f} | {min(peaks):.1f} | {seconds:.3f} |", flush=True)

    facts = run(check)
    if not facts["round_trip_ok"]:
        raise SystemExit("SAI: ma trận mở từ .npz khác ma trận dựng từ CSV")
    print("\nMở lại từ .npz: giống hệt ma trận dựng từ CSV")
    print(f"nnz: {facts['nnz']:,}")
    print(f"Phần chỉ mục (row_ptr, col_idx): {facts['index_bytes']:,} byte")
    print(f"Cả ba mảng CSR: {facts['csr_bytes']:,} byte")
    print(f"File .npz: {facts['npz_file_bytes']:,} byte, file CSV: {facts['csv_file_bytes']:,} byte")

    worst = max(result["peak_rss_bytes"] for results in runs.values() for result in results) / MIB
    verdict = "ĐẠT" if worst <= RAM_BUDGET_MIB else "VƯỢT"
    print(f"Đỉnh cao nhất {worst:.1f} MiB / ngân sách {RAM_BUDGET_MIB} MiB: {verdict}")

    environment = {"python": platform.python_version(), "numpy": np.__version__,
                   "machine": platform.platform(), "seed": SEED}
    print("Môi trường:", environment)
    RESULT_PATH.parent.mkdir(exist_ok=True)
    RESULT_PATH.write_text(json.dumps({"environment": environment, "facts": facts, "runs": runs}, indent=2),
                           encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        work(sys.argv[1])
