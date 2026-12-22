# measure_wl1.py  —  Workload 1: CSV -> COO -> CSR
import sys
from src.io.reader import read_coo
from src.core import CSRMatrix

path = sys.argv[1]          # nhận đường dẫn CSV từ dòng lệnh
coo  = read_coo(path)
csr  = CSRMatrix.from_coo(
    coo.n_rows,
    coo.n_cols,
    coo.entries
)
print(f"OK  shape={csr.shape}  nnz={csr.nnz}")
