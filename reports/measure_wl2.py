# measure_wl2.py  —  Workload 2: chỉ CSV -> COO
import sys
from src.io.reader import read_coo

path = sys.argv[1]
coo  = read_coo(path)
print(f"OK  n_rows={coo.n_rows}  nnz={len(coo.entries)}")
