# Sparse Matrix Computation Engine

A Python-based Sparse Matrix Computation Engine using Compressed Sparse Row (CSR) representation.

## Quick Start

```bash
pip install -r requirements.txt
python -m src.gui.app                     # Launch Tkinter GUI workbench
python3 -m pytest tests/                  # Run full test suite
python3 benchmarks/run_benchmarks.py --quick   # Quick benchmark (small cases, writes to benchmarks/results/)
python3 benchmarks/run_benchmarks.py           # Full benchmark (10k / 100k / 1M NNZ + dense-preferred)
python3 benchmarks/measure_io.py               # 100k x 100k / 1M NNZ CSV & NPZ I/O Peak RSS measurement
```

> Official published benchmark results and charts (macOS 26.7.3 arm64, Python 3.13.5, NumPy 2.5.4, seed 42, repeat 5) are stored in `reports/benchmark_results.csv`, `reports/benchmark_report.md`, `reports/baseline_ram.md`, and `reports/figures/`.

## Capabilities

- **Input & Persistence:** CSV/COO loading (`read_coo()` → `CSRMatrix.from_coo()`), COO text input, Demo Scenarios, and direct CSR NPZ Open/Save (`load_csr()` / `save_csr()`).
- **Core Operations:** `get(i, j)` ($O(\log k_i)$), `row_sum(i)` ($O(k_i)$), `matvec(x)` ($O(m + \text{nnz})$ CSR kernel; $O(n + m + \text{nnz})$ including `O(n)` vector validation), and `transpose()` ($O(m + n + \text{nnz})$) directly on CSR arrays (no densify, `float64` overflow protection).
- **GUI Workspace (3 Tabs):** **Nonzero Pattern** (direct CSR arrays: Exact Grid / Enlarged Markers / Disabled), **CSR Inspector + Row Tracer**, and scrollable **Dense vs CSR** storage/RSS/timing comparison, plus independent reference verification (`MATCH`/`MISMATCH` for $m \cdot n \le 40{,}000$; `N/A — Matrix too large` otherwise).
- **Testing:** `386` automated tests (`python3 -m pytest tests/`) covering Core invariants, COO→CSR conversion, operations, CSV/NPZ I/O, and headless GUI workflows.

## Technology Stack

- Python 3.11+
- NumPy
- Tkinter
- Matplotlib
- pytest

## Project Structure

- `src/`: application source code (`core/`, `io/`, `gui/`)
- `tests/`: correctness, edge-case, I/O, and headless GUI tests
- `demo_cases/`: 5 presentation demo CSV files and `DEMO_GUIDE.md`
- `benchmarks/`: performance and memory experiments
- `data/`: sample and generated datasets
- `reports/`: technical documentation and benchmark reports
- `docs/`: project documentation and contracts
