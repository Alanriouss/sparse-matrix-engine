# Final Polish & Verification Report — Sparse Matrix Computation Engine (A13)

- **Branch:** `final-rc`
- **Base Commit Inspected:** `d48e070` (`chore: finalize GUI fixes and synchronize DSA documentation`)
- **Date:** 2026-12-26
- **Scope:** Targeted final polish, Catalog demo alignment, RAM budget clarification, GUI smoke verification, benchmark consistency check, and clean release archive packaging (no architectural rewrite, no Core/I/O logic changes, no commit/push performed).

---

## A. Change Summary

| Item | File | Change | Reason |
|---|---|---|---|
| **P1 — Catalog Demo Alignment** | `demo_cases/DEMO_GUIDE.md` | Aligned Case 01 `matvec` vector from `[3, 6, 8]` to the official Catalog vector `[5, 6, 7]` (keeping expected result `[18, 38]`). | Match lecturer's official Catalog example (`A = [[0, 3, 0], [2, 0, 4]]`, `x = [5, 6, 7]`, `Ax = [18, 38]`) consistently across `DEMO_GUIDE.md`, `docs/week2.md`, `src/io/README.md`, and `tests/test_csr_store.py`. |
| **P1 — RAM Budget Semantics** | `reports/baseline_ram.md` | Clarified that `RAM_BUDGET_MIB = 1024` (1 GiB) is a benchmark acceptance threshold (`worst <= 1024 MiB`), not preallocated memory or an OS-enforced cap (`setrlimit`/cgroups); updated `431.3 MiB / 1024 MiB ≈ 42.1%`; explicitly separated Declared RAM Budget, CSR Array Storage, Intermediate Overhead, and Actual Peak RSS. | Prevent misinterpretation of the 1 GiB budget as reserved RAM or OS-enforced memory limit; preserve all original macOS measurements unchanged. |
| **P2 — GUI Timing Scope** | `src/gui/README.md` | Explicitly noted that GUI Dense vs CSR timing on Tab 3 measures **`matvec(x)` only** (not `get`, `row_sum`, `transpose`, or total application runtime). | Ensure users and reviewers do not overgeneralize small-matrix `matvec` timing to all operations. |
| **P3 — Release Archive** | `dist/sparse-matrix-engine-final-rc.zip` *(gitignored)* | Created clean release ZIP containing all 79 tracked project files plus `reports/FINAL_POLISH_VERIFICATION.md` (80 files total, ~398 KiB), excluding `.venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`, `.DS_Store`, `_briefing_tmp/`, `benchmarks/results/`, and local-only design drafts. | Provide clean, extractable submission archive without modifying or deleting working repository files. |
| **Final Report** | `reports/FINAL_POLISH_VERIFICATION.md` | Created this final verification report. | Document final stabilization evidence and remaining limitations before commit/merge. |

---

## B. Requirement Verification

| Requirement Area | Status | Evidence & Notes |
|---|---|---|
| **Core Operations** (`get`, `row_sum`, `matvec`, `transpose`) | **PASS** | Verified directly on CSR arrays (`src/core/csr.py`, no densification, `float64` overflow checks, read-only arrays); covered by full pytest suite (`386 passed`). |
| **COO Validation & Conversion** | **PASS** | Unsorted 0-based COO, stable sort, input-order duplicate summation, zero-sum removal, explicit zero removal, invalid dimension/`bool`/`NaN`/`±inf`/overflow rejection verified (`src/core/conversion.py`, `src/io/reader.py`). |
| **Large-Scale I/O** (`100k × 100k`, `1M NNZ`) | **PASS** | `src/io/csr_store.py` (`save_csr`/`load_csr`, atomic write, `allow_pickle=False`) + `benchmarks/measure_io.py`; round-trip & 19 negative validation tests pass in `tests/test_csr_store.py`; macOS 100k×1M evidence recorded in `reports/baseline_ram.md`. |
| **RAM Budget (`1 GiB`)** | **PASS WITH LIMITATION** | Measured peak RSS on official macOS run is `431.3 MiB` (`~42.1%` of `1,024 MiB`) for `csv_to_npz`, `192.8 MiB` for `csv_to_coo`, and `81.5 MiB` for `npz_to_csr`. Limitation: checked as a benchmark acceptance threshold (`benchmarks/measure_io.py#L142-L143`), not enforced as an OS-level cap (`setrlimit`/cgroups). |
| **Benchmark Evidence** | **PASS** | Official macOS dataset (`reports/benchmark_results.csv`) matches `reports/benchmark_report.md` and `reports/baseline_ram.md` across all 7 workloads (uniform & power-law at 10k/100k/1M NNZ + dense-preferred 60%). |
| **GUI** | **PASS WITH LIMITATION** | Headless GUI tests (`tests/test_gui_*.py`) and live Xvfb smoke verification (`1280×800`, Fedora Linux, Tk 9.0) all pass (`LIVE_XVFB_GUI_SMOKE: ALL_PASS`). Limitation: manual interactive desktop verification on live Niri Wayland compositor and macOS Aqua was not independently executed in this sandbox. |
| **Demo (Official Catalog `2×3`)** | **PASS** | Verified through `read_coo()` → `CSRMatrix.from_coo()` → `matvec([5, 6, 7])` on both `demo_cases/01_basic_2x3.csv` and `data/sample/demo_2x3.csv`: `row_ptr=[0, 1, 3]`, `col_idx=[1, 0, 2]`, `values=[3.0, 2.0, 4.0]`, `Ax=[18.0, 38.0]`. |
| **Packaging (Clean Release ZIP)** | **PASS** | Built `dist/sparse-matrix-engine-final-rc.zip` (80 files, ~398 KiB), verified zero excluded artifacts (`.venv`, `.git`, caches, `_briefing_tmp`), verified clean extraction to `/tmp` and `386 passed` inside extracted archive. |

---

## C. Test Results

- **Environment:** Python `3.15.3`, NumPy `2.5.5`, Matplotlib `3.11.2`, pytest `9.2.0`, Tk `9.0` (Fedora Linux 45, `x86_64`).
- **Full Regression Suite:** **`386 passed, 0 failed, 0 skipped`** (`4.38s`).
- **Commands Executed:**
  1. `MPLCONFIGDIR=/tmp/mpl_audit .venv/bin/python -m pytest tests/ -q` → `386 passed in 4.38s`
  2. Official Catalog demo verification script (`read_coo` → `CSRMatrix.from_coo` → `matvec([5, 6, 7])`) on `demo_cases/01_basic_2x3.csv` and `data/sample/demo_2x3.csv` → `OK` (`[18.0, 38.0]`)
  3. Live Xvfb GUI smoke script (`xvfb-run -a -s "-screen 0 1280x800x24"`) covering valid CSV, `get`, `row_sum`, `matvec([5, 6, 7])`, `transpose`, CSR Inspector, Dense vs CSR, invalid COO state preservation, manual COO empty matrix (`3×4`, `0 NNZ`), and `100k × 100k` large sparse safety (`N/A — Matrix too large`, `74.5 GiB` theoretical Dense without allocation) → `LIVE_XVFB_GUI_SMOKE: ALL_PASS`
  4. Release archive extraction & pytest verification in `/tmp/verify_release_extract` → verified clean extraction and passing tests.
- **GUI Verification Method:** Automated headless unit/integration tests (`tests/test_gui_*.py`) + automated live Tkinter/Matplotlib execution under Xvfb (`DISPLAY` virtual framebuffer). Manual desktop interaction on Niri/macOS was not performed in this sandbox.

---

## D. RAM Evidence

- **Declared RAM Budget:** `1,024 MiB` (`1 GiB`, defined as `MIB = 1024 * 1024`, `RAM_BUDGET_MIB = 1024` in `benchmarks/measure_io.py#L34-L35`).
- **Peak RSS (Existing Official macOS Measurements — `reports/baseline_ram.md`, 2026-12-23, macOS 26.7.3 arm64, Python 3.13.5, NumPy 2.5.4, 100,000 × 100,000, 1,000,000 NNZ, seed 42, 5 isolated subprocess runs per stage):**
  - `csv_to_coo`: **`192.8 MiB`** (~`18.8%` of `1,024 MiB`, median `0.745 s`)
  - `csv_to_npz` (CSV → COO → CSR → NPZ): **`431.3 MiB`** (**`~42.1%`** of `1,024 MiB`, median `1.720 s`)
  - `npz_to_csr` (`load_csr`): **`81.5 MiB`** (~`8.0%` of `1,024 MiB`, median `0.013 s`)
- **Comparison with CSR Array Storage:** `16,800,008 B` (`16.02 MiB`; index overhead `row_ptr + col_idx = 8,800,008 B ≈ 8.39 MiB`), vs Dense theoretical storage `80,000,000,000 B` (`74.51 GiB`).
- **Measurement Scope:** Process-level peak resident set size via `resource.getrusage(RUSAGE_SELF).ru_maxrss` (`benchmarks/measure_case.py::peak_rss_bytes`) in isolated subprocesses; maximum across all runs compared against `RAM_BUDGET_MIB`.
- **Enforcement Mechanism:** Checked as a **benchmark acceptance threshold** (`worst <= RAM_BUDGET_MIB`), **not** enforced as an OS-level hard limit (`setrlimit`/cgroups) and **not** preallocated memory.

---

## E. Benchmark Evidence

All 7 benchmark workloads below are taken from the **existing official macOS dataset** (`reports/benchmark_results.csv`, `reports/benchmark_report.md`, `reports/benchmark_design.md`; macOS 26.7.3 arm64, Python 3.13.5, NumPy 2.5.4, seed 42, repeat 5) and were **verified for internal consistency** against the raw CSV during this pass (not re-executed on Linux to avoid mixing platform provenance):

| Workload | Distribution | Shape | NNZ | Density | CSR Storage | Dense Theoretical | Conv Median (ms) | CSR `matvec` (ms) | Dense `matvec` (ms) | CSR Peak RSS (MiB) | Source |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `uniform_10k` | uniform | 1,000×1,000 | 10,000 | 1% | 168,008 B | 8,000,000 B | 2.93 | 1.96 | 0.052 | 36.3 | Existing official macOS report (verified vs CSV) |
| `powerlaw_10k` | power-law | 1,000×1,000 | 10,000 | 1% | 168,008 B | 8,000,000 B | 2.82 | 1.95 | 0.062 | 36.0 | Existing official macOS report (verified vs CSV) |
| `dense_preferred` | uniform | 1,000×1,000 | 600,000 | 60% | 9,608,008 B | 8,000,000 B | 209.93 | 103.55 | 0.036 | 184.6 | Existing official macOS report (verified vs CSV) |
| `uniform_100k` | uniform | 10,000×10,000 | 100,000 | 0.1% | 1,680,008 B | 800,000,000 B | 32.00 | 19.45 | N/A | 61.0 | Existing official macOS report (verified vs CSV) |
| `powerlaw_100k` | power-law | 10,000×10,000 | 100,000 | 0.1% | 1,680,008 B | 800,000,000 B | 30.73 | 19.40 | N/A | 59.3 | Existing official macOS report (verified vs CSV) |
| `uniform_1M` | uniform | 100,000×100,000 | 1,000,000 | 0.01% | 16,800,008 B | 80,000,000,000 B | 361.21 | 194.01 | N/A | 296.6 | Existing official macOS report (verified vs CSV) |
| `powerlaw_1M` | power-law | 100,000×100,000 | 1,000,000 | 0.01% | 16,800,008 B | 80,000,000,000 B | 357.74 | 193.58 | N/A | 282.7 | Existing official macOS report (verified vs CSV) |

---

## F. Remaining Limitations

1. **Manual Desktop GUI Verification:** Live interactive testing on a physical Niri Wayland desktop (scaling/tiling) and macOS Aqua (`ttk.Button` `clam` appearance) remains a manual user sign-off step outside the Xvfb sandbox.
2. **RAM Budget Enforcement:** The `1 GiB` RAM budget is verified as a benchmark acceptance threshold (`431.3 MiB <= 1,024 MiB`), not enforced via OS-level memory caps (`setrlimit`/cgroups).
3. **Cross-Platform RSS Semantics:** Process RSS is collected via `resource.getrusage` (macOS/Linux only; unavailable on Windows). On Linux, `ru_maxrss` and `/proc/self/statm` can differ slightly due to kernel RSS accounting.
4. **Python-Loop `matvec` vs NumPy BLAS:** Because `CSRMatrix.matvec()` uses an explicit Python loop (~0.2 µs/NNZ), NumPy C/BLAS Dense `D @ x` is faster in wall-clock time on small matrices even at 1% density; CSR's primary advantage at scale is memory feasibility (`16.8 MB` vs `80 GB`) and $O(m + \text{nnz})$ scaling.
5. **Final Course Technical Report (~20 pages):** Component reports (`algo_analysis.md`, `io_design.md`, `baseline_ram.md`, `benchmark_design.md`, `benchmark_report.md`) are ready, while the consolidated ~20-page submission document is still to be compiled separately.

---

## G. Release Artifact

- **Output Path:** `dist/sparse-matrix-engine-final-rc.zip` *(gitignored via `dist/` in `.gitignore`)*
- **Archive Contents:** 80 files (~398 KiB compressed; all 79 tracked project files across `src/`, `tests/`, `benchmarks/`, `reports/` including `benchmark_results.csv` and `figures/*.png`, `demo_cases/`, `data/sample/`, `docs/`, `MATRIX_CONVENTIONS.md`, `README.md`, `requirements.txt`, `conftest.py`, `.gitignore` + `reports/FINAL_POLISH_VERIFICATION.md`).
- **Excluded Local Artifacts:** `.venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`, `.DS_Store`, `_briefing_tmp/`, `benchmarks/results/`, `demo.html`, `design_previews/`, `docs/GUI_DESIGN_SPEC_DRAFT.md`, `docs/gui/`, `docs/PROJECT_CONTEXT.md`, `AGENTS.md`, `dist/`.
