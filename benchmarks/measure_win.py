# benchmarks/measure_win.py
# Đo Peak Working Set (tương đương Peak RSS) trên Windows.
# Chạy từ thư mục gốc repo, mỗi workload một lần gọi:
#   python -m benchmarks.measure_win w1
#   python -m benchmarks.measure_win w2
import ctypes, platform, sys
from ctypes import wintypes

from src.io.reader import read_coo

class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in
        ("peak", "ws", "qpp", "qp", "qpnp", "qnp", "pf", "ppf")]

def peak_mib():
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    p = PMC()
    p.cb = ctypes.sizeof(p)
    if not query(current(), ctypes.byref(p), p.cb):
        raise ctypes.WinError()
    print(f"peak commit={p.ppf / 1024**2:.1f} MiB")
    return p.peak / 1024**2

mode = sys.argv[1] if len(sys.argv) == 2 else ""
if mode not in ("w1", "w2"):
    raise SystemExit("usage: python -m benchmarks.measure_win w1|w2")

coo = read_coo("data/generated/large_100k_1M.csv")
if mode == "w1":
    from src.core import CSRMatrix
    a = CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)
    peak = peak_mib()
    print(f"W1 peak={peak:.1f} MiB nnz={a.nnz} "
          f"csr={a.row_ptr.nbytes + a.col_idx.nbytes + a.values.nbytes} bytes")
else:
    peak = peak_mib()
    print(f"W2 peak={peak:.1f} MiB entries={len(coo.entries)}")

import numpy  # import sau khi đo để W2 không bị tính thêm NumPy
print(platform.platform(), platform.python_version(), numpy.__version__)