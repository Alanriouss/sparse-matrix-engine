# Sparse Matrix Workbench — GUI

Tkinter desktop workbench for the **Sparse Matrix Computation Engine**. The application connects directly to the real COO reader (`src.io.reader.read_coo`), CSR NPZ persistence (`src.io.csr_store.load_csr` / `save_csr`), and immutable CSR backend (`src.core.CSRMatrix`) to demonstrate sparse matrix structure, operations, and theoretical storage efficiency.

## Run

Run from the repository root:

```bash
python -m src.gui.app
```

## Dependencies

- Python 3.11+ with `tkinter` / `ttk` (on Ubuntu/Debian, install `python3-tk` if missing)
- `numpy`
- `matplotlib` (`FigureCanvasTkAgg`)
- `pytest` (for running headless GUI tests)

Install Python packages with:

```bash
pip install -r requirements.txt
```

## Layout Overview

The GUI uses a **two-zone workbench layout**:

- **Header:** application title, active matrix badge (`Input A` or `Result Aᵀ`), current source path, and the **Demo Scenario** selector.
- **Left Controls Pane:** inline load-error banner, **File & Data Input** actions (**Mở CSV...**, **Mở CSR...**, **Lưu CSR...**) with inline I/O feedback and collapsible COO text input, 4 CSR operation buttons with dynamic parameter fields, Run / Reset actions, and a compact **Result Box** showing operation output, execution time (`time.perf_counter()`), independent reference verification (`MATCH` / `MISMATCH` / `N/A — Matrix too large`), or errors.
- **Right Main Workspace:** 4-metric **KPI Strip** (Dimensions, NNZ, Density, CSR Array Storage) above three workspace tabs:
  1. **Nonzero Pattern**
  2. **CSR Inspector**
  3. **Dense vs CSR**
- **Status Bar:** concise runtime feedback at the bottom of the window.

## Supported Input Formats & File Workflow

The **ĐẦU VÀO & LƯU TỆP** section provides three file actions plus Demo Scenarios and COO text input:

1. **Open CSV (`Mở CSV...`):** loads a 0-based `.csv` file via `read_coo()` → `CSRMatrix.from_coo()`:
   ```csv
   n_rows,n_cols
   row,col,value
   ```
2. **Open CSR (`Mở CSR...`):** loads a saved `.npz` CSR file directly via `src.io.csr_store.load_csr()` without passing through COO or Dense conversion.
3. **Save CSR (`Lưu CSR...`):** saves the currently displayed `CSRMatrix` (`matrix_state.displayed_matrix`) directly to `.npz` via `src.io.csr_store.save_csr()`:
   - Before `transpose()`, this saves `Input A`.
   - After `transpose()`, this saves `Result Aᵀ`.
   - Scalar and vector results (`get()`, `row_sum()`, `matvec()`) do not replace `displayed_matrix`, so Save still writes `Input A`.
   - Saving does not mutate `MatrixState`, clear highlights, or switch tabs.
4. **Demo Scenario selector:** loads the prepared CSV files from `demo_cases/` through `read_coo()` (no hardcoded matrices).
5. **COO text input:** expandable text box that writes input to a temporary CSV file and passes it through `read_coo()` → `CSRMatrix.from_coo()`.

## Operations

- **`get(i, j)`:** binary search in row `i` (`O(log k_i)`), returns `0.0` for valid unstored positions, and highlights cell `(i, j)`.
- **`row_sum(i)`:** sums nonzero values in row `i` (`O(k_i)`) and highlights row `i`.
- **`matvec(x)`:** computes `y = A × x` directly on CSR — CSR computational kernel is `O(m + nnz)`, while the complete public `CSRMatrix.matvec(x)` call is `O(n + m + nnz)` due to `O(n)` input vector validation and `float64` copying in `check_vector_1d()`; accepts values separated by commas, spaces, or semicolons and displays a bounded preview with total length.
- **`transpose()`:** constructs a new CSR matrix `Aᵀ` (`O(m + n + nnz)`) without overwriting `Input A`.

**Reset** clears operation parameters, highlights, and the latest operation result while keeping `Input A` loaded.

## Workspace Tabs

1. **Nonzero Pattern (`src/gui/heatmap.py`):** renders directly from `row_ptr` and `col_idx` (never calls `to_dense()`), with a 4-item legend distinguishing Zero, `Input A` nonzero, `Result Aᵀ` nonzero, and `get`/`row_sum` highlights across three regimes:
   - **Exact Grid (`Complete`):** `nnz <= 5,000`, `n_rows * n_cols <= 5,000`, and estimated cell size `>= 3.0 pt` (numeric cell annotations only for matrices `<= 10×10`).
   - **Enlarged Markers (`Complete — Enlarged Markers`):** `nnz <= 5,000` when the full zero grid would be unreadable (large sparse or extreme aspect ratio); plots all actual nonzero coordinates with enlarged markers and an explicit notice.
   - **Disabled (`Disabled`):** `nnz > 5,000`; plots `0` points and states the reason clearly while all CSR operations, CSR Inspector, and Storage remain usable.
2. **CSR Inspector + Row Tracer:** displays exact `dtype` and `len` for `row_ptr`, `col_idx`, and `values` with selected-index-aware bounded previews for large arrays. Row Tracer inspects any valid row `i` (`[row_ptr[i] : row_ptr[i+1])`), handles empty rows, and highlights the traced row on the Nonzero Pattern.
3. **Dense vs CSR Storage & Runtime Evidence:**
   - Hosted inside a vertically scrollable container with dynamic `wraplength` on window resize so all storage cards and Runtime Evidence remain accessible at the minimum `1024×700` window size.
   - Compares **CSR Array Storage** (`row_ptr.nbytes + col_idx.nbytes + values.nbytes`) against **Dense Theoretical Storage** (`8 * n_rows * n_cols`, `float64`, zero dense allocation), showing concise primary labels (e.g., `74.5 GiB`) with exact byte counts underneath, memory saved/additional storage, compression ratio, and a shared linear or `log10` bar scale.
   - **Small-Matrix Dense vs CSR `matvec` Timing (`m × n <= 40,000`):** after verifying numerical agreement (`rtol=1e-9, atol=1e-12`) on the same matrix and vector, measures warm-up + 5-run median wall-clock time **for `matvec(x)` only** (not `get`, `row_sum`, `transpose`, or total application runtime), comparing the project's custom Python CSR loop vs. NumPy's optimized C/BLAS `D @ x`. For larger matrices (`m × n > 40,000`), displays `N/A — Matrix too large` and never allocates a Dense matrix.
   - **Process RSS Display:** when supported by the OS (`resource.getrusage` on macOS/Linux), displays the GUI process **Peak Process RSS** (and **Current Process RSS** on Linux via `/proc/self/statm`), explicitly labelled as *peak since application launch; not memory attributable exclusively to the currently loaded matrix*. On unsupported platforms (such as Windows, where `resource` is unavailable), displays an explicit unavailable notice. Isolated per-workload RSS measurements live in `reports/baseline_ram.md` and `reports/benchmark_report.md`.

## Reference Correctness Verification

- Every completed operation (`get`, `row_sum`, `matvec`, `transpose`) on a small matrix (`m × n <= 40,000`) is independently checked against a locally built `float64` dense array (without importing `tests/reference_dense.py` and without replacing the CSR result).
- Displays `MATCH` or `MISMATCH` with `max_abs_diff` under `rtol=1e-9, atol=1e-12`.
- Matrices with `m × n > 40,000` display `N/A — Matrix too large` without densifying. Unsupported operations never return `MATCH`.

## Data, State, and Limitations

- The application starts with no matrix loaded (`input_matrix = None`).
- `Input A` and `Result Aᵀ` are kept separate via `MatrixState`: after `transpose()`, the workspace displays `Result Aᵀ`, a notice reminds the user that subsequent operations still execute on the original `Input A`.
- **Heuristic input safeguards:** before loading, the GUI enforces configurable pre-load size limits (`256 MiB` CSV, `512 MiB` uncompressed `.npz` ZIP entries, `5M` COO text chars) and catches `MemoryError` / `OverflowError`. These are heuristic input safeguards (not a hard guarantee that total process RAM stays below 1 GiB).
- A failed CSV/COO or CSR NPZ load shows an inline error banner (with wrapped heading and detail text), restores the Header Demo Scenario selector to the last valid scenario, and preserves the previous valid matrix and result. Loading via CSV browse, NPZ, or COO text resets the Demo Scenario selector to its placeholder.
- A failed operation clears any previous result, restores `Input A`, and displays the error in the Result Box.
- **Responsive layout (`minsize 1024×700`):** Controls Pane and Tab 3 (`Dense vs CSR`) scroll vertically with dynamic text wrapping; KPI strip, tab bar status label, and Matplotlib Y-axis margin (`Row (i)`) are tuned for zero horizontal clipping at both `1024×700` and `1280×800`.
- **Storage & RSS distinction:** CSR Array Storage, Dense Theoretical Storage, Current Process RSS, and Peak Process RSS are always reported separately.
- **Platform & verification note:** colored buttons use `ttk.Button` on the `clam` theme (with a dark-text fallback if `clam` is unavailable) to avoid macOS Aqua white-on-white contrast issues. Automated headless tests (`tests/test_gui_*.py`) pass alongside an automated Xvfb live GUI acceptance run on Fedora Linux (`Tk 9.0.4`, `Matplotlib 3.11.2`, 10 scenarios at `1024×700` and `1280×800`, 0 Tk exceptions). Direct manual desktop verification on the Niri Wayland compositor and macOS Aqua remains separate and is not claimed from Xvfb or headless runs.

## Demo Cases (`demo_cases/`)

| File | Purpose |
|---|---|
| `01_basic_2x3.csv` | Small `2×3` matrix (`3` NNZ) for exact grid, annotations, Row Tracer, and small-matrix CSR overhead |
| `02_dense_like_50x50.csv` | Fully populated `50×50` matrix (`2,500` NNZ) showing when Dense storage is smaller than CSR |
| `03_large_sparse_100k_1200.csv` | Large sparse `100,000×100,000` matrix (`1,200` NNZ) showing Enlarged Markers and massive CSR compression |
| `04_visualization_limit_5001.csv` | `10,000×10,000` matrix (`5,001` NNZ) demonstrating the `Disabled` visualization limit while operations still work |
| `05_invalid_coo.csv` | Malformed CSV input demonstrating load-error handling while preserving the previously loaded matrix |

## Main Files

| File | Responsibility |
|---|---|
| `app.py` | Two-zone Tkinter workbench, CSV/COO/NPZ loading & CSR saving, 4 CSR operations, Result Box, CSR Inspector + Row Tracer, Dense vs CSR Storage |
| `state.py` | UI-independent `MatrixState` (`input_matrix`, `operation_result`, `displayed_matrix`) |
| `heatmap.py` | Direct-CSR Nonzero Pattern visualization (Exact Grid / Enlarged Markers / Disabled) |
| `theme.py` | Centralized B+ color tokens and typography constants |
