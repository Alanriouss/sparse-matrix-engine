# Sparse Matrix Computation Engine

A Python-based Sparse Matrix Computation Engine using Compressed Sparse Row (CSR) representation.

## Quick Start

```bash
pip install -r requirements.txt
python -m src.gui.app
python3 -m pytest tests/
```

## Capabilities

- **Input & Persistence:** CSV/COO loading (`read_coo()` → `CSRMatrix.from_coo()`), COO text input, Demo Scenarios, and direct CSR NPZ Open/Save (`load_csr()` / `save_csr()`).
- **Core Operations:** `get(i, j)`, `row_sum(i)`, `matvec(x)`, and `transpose()`.
- **GUI Workspace (3 Tabs):** **Nonzero Pattern**, **CSR Inspector + Row Tracer**, and **Dense vs CSR** theoretical storage comparison.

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
