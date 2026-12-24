# GUI Workbench — TV1

Tkinter GUI for the Sparse Matrix Computation Engine. The application uses the real IO parser and CSR Core; it does not use `MockCSR` or a mock computation backend in its execution path.

## Run

Run these commands from the repository root:

```bash
python -m src.gui.app
```

Install project dependencies first if needed:

```bash
pip install -r requirements.txt
```

Python must include Tkinter. On Ubuntu/Debian, install `python3-tk` if it is missing.

## Input formats

### CSV file

Use **Browse CSV...** to select a `.csv` file. The file picker intentionally filters CSV only, matching `src.io.reader.read_coo()`.

```csv
n_rows,n_cols
row,col,value
```

Indices are 0-based. Each entry line contains exactly `row,col,value`.

### COO text editor

Paste the same CSV/COO text format into the editor and choose **Load COO text**. The GUI writes the text to a temporary CSV file and passes it through the same official `read_coo()` → `CSRMatrix.from_coo()` pipeline; it does not implement a second parser.

Example format (paste only when you want to load this matrix):

```text
2,3
0,1,3
1,0,2
1,2,4
```

## Operations

- `get`: enter row `i` and column `j`.
- `row_sum`: enter row `i`.
- `matvec`: enter vector `x`; separate values with commas, spaces, or semicolons.
- `transpose`: creates a new CSR matrix `Aᵀ`; the original `input_matrix` remains unchanged.

`Reset` clears parameters and the latest operation result while preserving the loaded input matrix.

## State and error behavior

- The GUI starts with no matrix loaded.
- A new input replaces the current matrix only after parsing and CSR construction both succeed.
- A failed load leaves the previous matrix, result, and visualization intact.
- Starting a new operation clears the previous operation result.
- Only a successful operation is stored in `operation_result`.
- After `get`, `row_sum`, and `matvec`, the Nonzero Map shows the input matrix. After `transpose`, it shows `Aᵀ` while preserving the input matrix.
- A failed operation clears the result and restores the input matrix view.

## Nonzero Map and output limits

The map traverses `row_ptr`, `col_idx`, and `values` directly; it never calls `to_dense()`.

- Maximum plotted points: 5,000.
- `Complete`: the full matrix grid and all nonzero positions are displayed.
- `Partial`: all nonzero positions are displayed, but zero positions are omitted to keep visualization bounded.
- `Disabled`: NNZ exceeds the plotting limit; no points are plotted, and the actual NNZ is shown.

The Nonzero Map uses two colors to distinguish zero and nonzero positions. It does not display numerical annotations inside cells.

CSR arrays and Matvec results use first/last previews with the total element count. The underlying arrays and operation results are never truncated.

## Visible Evidence

For the matrix currently shown on the Nonzero Map, the GUI displays dimensions, NNZ, density, CSR array storage (`nbytes`), Dense theoretical storage (`float64`), visualization status, plotted/annotated counts, and bounded previews of all three CSR arrays. Operation execution time is measured with `time.perf_counter()`.

Peak process RSS is not fabricated by the GUI. It is labelled as unavailable until a measured value is supplied by the benchmark/profiling workflow (TV4).

The GUI does not implement a separate Verification UI and does not import `tests/reference_dense.py`; independent correctness testing remains in the test suite under TV2's ownership.

## Main files

| File | Responsibility |
|---|---|
| `app.py` | Tkinter controls, real CSV/COO input pipeline, CSR operations, result/evidence display |
| `state.py` | UI-independent `input_matrix` / `operation_result` transitions |
| `heatmap.py` | Bounded Nonzero Map rendered directly from CSR arrays |
