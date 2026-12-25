"""Headless unit and integration tests for Step 4: Dense vs CSR Storage comparison."""

from __future__ import annotations

import pytest

from src.core import CSRMatrix
from src.gui.app import (
    DEMO_DIR,
    STORAGE_DISCLAIMER,
    compute_storage_comparison,
    format_bytes,
    load_csr_from_csv,
)
from tests.test_gui_csr_inspector import _DummyWidget, _make_headless_app


class _NoDenseStorageProxy:
    """Proxy delegating CSR metadata while failing immediately if to_dense() is called."""

    def __init__(self, matrix: CSRMatrix):
        self._m = matrix

    @property
    def n_rows(self):
        return self._m.n_rows

    @property
    def n_cols(self):
        return self._m.n_cols

    @property
    def nnz(self):
        return self._m.nnz

    @property
    def row_ptr(self):
        return self._m.row_ptr

    @property
    def col_idx(self):
        return self._m.col_idx

    @property
    def values(self):
        return self._m.values

    def to_dense(self, *args, **kwargs):
        raise AssertionError("to_dense() must never be called for storage comparison")


class _HugeSyntheticCSR:
    """Minimal read-only stand-in for huge dimensions (10M x 10M) without allocating dense."""

    class _FakeArr:
        def __init__(self, nbytes: int):
            self.nbytes = nbytes

    n_rows = 10_000_000
    n_cols = 10_000_000
    nnz = 1_000
    row_ptr = _FakeArr(8 * (10_000_000 + 1))
    col_idx = _FakeArr(8 * 1_000)
    values = _FakeArr(8 * 1_000)


def test_format_bytes_positive_negative_and_tib():
    assert format_bytes(72) == "72 B"
    assert format_bytes(-24) == "-24 B"
    assert format_bytes(-20_408) == "-20,408 B (~-19.9 KiB)"
    assert "GiB" in format_bytes(80_000_000_000)
    assert "TiB" in format_bytes(2 * (1024 ** 4))


def test_storage_small_matrix_negative_saved_and_transpose_difference():
    # Case 01 (2x3, nnz=3): CSR = 72 B, Dense = 48 B -> memory_saved = -24 B
    m = CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    comp_a = compute_storage_comparison(m)

    assert comp_a["csr_bytes"] == 72
    assert comp_a["dense_bytes"] == 48
    assert comp_a["memory_saved_bytes"] == -24
    assert comp_a["outcome"] == "additional"
    assert comp_a["compression_ratio"] == pytest.approx(48 / 72)
    assert comp_a["scale_mode"] == "linear"
    assert comp_a["disclaimer"] == STORAGE_DISCLAIMER

    # Result A^T (3x2, nnz=3): row_ptr grows from 3 -> 4 int64s -> CSR = 80 B, Dense still 48 B
    m_t = m.transpose()
    comp_t = compute_storage_comparison(m_t)
    assert comp_t["row_ptr_bytes"] == 32
    assert comp_t["csr_bytes"] == 80
    assert comp_t["dense_bytes"] == 48
    assert comp_t["memory_saved_bytes"] == -32
    assert comp_t["compression_ratio"] == pytest.approx(48 / 80)


def test_storage_equal_memory_saved_zero():
    # Constructible under real CSR contract: 3x4 with nnz=4 ->
    # row_ptr (4*8=32) + col_idx (4*8=32) + values (4*8=32) = 96 B; dense = 8*3*4 = 96 B.
    m = CSRMatrix.from_coo(3, 4, [(0, 0, 1.0), (0, 3, 2.0), (1, 1, 3.0), (2, 2, 4.0)])
    comp = compute_storage_comparison(m)

    assert comp["csr_bytes"] == 96
    assert comp["dense_bytes"] == 96
    assert comp["memory_saved_bytes"] == 0
    assert comp["outcome"] == "equal"
    assert comp["compression_ratio"] == pytest.approx(1.0)
    assert comp["scale_mode"] == "linear"
    assert comp["csr_bar_ratio"] == pytest.approx(1.0)
    assert comp["dense_bar_ratio"] == pytest.approx(1.0)


def test_storage_dense_like_50x50_negative_saved():
    path = DEMO_DIR / "02_dense_like_50x50.csv"
    m = (
        load_csr_from_csv(path)
        if path.exists()
        else CSRMatrix.from_coo(
            50, 50, [(r, c, 1.0) for r in range(50) for c in range(50)]
        )
    )
    comp = compute_storage_comparison(m)
    assert comp["csr_bytes"] == 40_408
    assert comp["dense_bytes"] == 20_000
    assert comp["memory_saved_bytes"] == -20_408
    assert comp["outcome"] == "additional"
    assert comp["compression_ratio"] == pytest.approx(20_000 / 40_408)
    assert comp["scale_mode"] == "linear"


def test_storage_large_sparse_positive_saved_and_log10_scale():
    path = DEMO_DIR / "03_large_sparse_100k_1200.csv"
    m = (
        load_csr_from_csv(path)
        if path.exists()
        else CSRMatrix.from_coo(
            100_000, 100_000, [(i * 80, (i * 73) % 100_000, 1.5) for i in range(1200)]
        )
    )
    proxy = _NoDenseStorageProxy(m)
    comp = compute_storage_comparison(proxy)

    assert comp["csr_bytes"] == 819_208
    assert comp["dense_bytes"] == 80_000_000_000
    assert comp["memory_saved_bytes"] == 80_000_000_000 - 819_208
    assert comp["outcome"] == "saved"
    assert comp["compression_ratio"] == pytest.approx(80_000_000_000 / 819_208)
    assert comp["scale_mode"] == "log10"
    assert 0.0 < comp["csr_bar_ratio"] < comp["dense_bar_ratio"] <= 1.0


def test_storage_huge_dimensions_no_int_overflow_or_dense_allocation():
    comp = compute_storage_comparison(_HugeSyntheticCSR())
    assert isinstance(comp["dense_bytes"], int)
    assert comp["dense_bytes"] == 8 * 10_000_000 * 10_000_000
    assert comp["memory_saved_bytes"] > 0
    assert "TiB" in comp["dense_label"]
    assert comp["scale_mode"] == "log10"


def test_storage_empty_rows_and_all_zero_matrix():
    # Explicit zero entries cancel/drop in CSRMatrix.from_coo -> nnz=0, row_ptr still stored.
    m_zero = CSRMatrix.from_coo(3, 3, [(0, 0, 0.0), (1, 1, 5.0), (1, 1, -5.0)])
    assert m_zero.nnz == 0
    comp = compute_storage_comparison(m_zero)
    assert comp["row_ptr_bytes"] == 32  # 4 * 8
    assert comp["col_idx_bytes"] == 0
    assert comp["values_bytes"] == 0
    assert comp["csr_bytes"] == 32
    assert comp["dense_bytes"] == 72  # 8 * 3 * 3
    assert comp["memory_saved_bytes"] == 40
    assert comp["outcome"] == "saved"
    assert comp["compression_ratio"] == pytest.approx(72 / 32)


def test_storage_tab_updates_with_displayed_matrix_and_preserves_row_tracer():
    app = _make_headless_app()
    # Attach lightweight storage tab stubs to the headless harness.
    app.tab_buttons["storage"] = (_DummyWidget(), _DummyWidget(), _DummyWidget())
    app.storage_view = _DummyWidget()
    app.tab_views = {
        "pattern": app.pattern_view,
        "csr": app.csr_view,
        "storage": app.storage_view,
    }
    app.storage_empty_label = _DummyWidget()
    app.storage_id_bar = _DummyWidget()
    app.storage_identity_label = _DummyWidget()
    app.storage_scale_label = _DummyWidget()
    app.st_csr_val = _DummyWidget()
    app.st_csr_breakdown = _DummyWidget()
    app.st_dense_val = _DummyWidget()
    app.st_dense_formula = _DummyWidget()
    app.st_delta_heading = _DummyWidget()
    app.st_delta_val = _DummyWidget()
    app.st_ratio_val = _DummyWidget()
    app.st_explanation_label = _DummyWidget()
    app._storage_bar_state = {"csr_ratio": 0.0, "dense_ratio": 0.0, "csr_color": ""}
    app._draw_storage_bars = lambda: None
    app._refresh_csr_inspector = lambda: None

    # 1. Load Case 01 (2x3) -> Storage reflects Input A (72 B vs 48 B)
    m1 = CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")
    assert "Input A (2 × 3)" in app.storage_identity_label.last["text"]
    assert app.st_csr_val.last["text"] == "72 B"
    assert app.st_dense_val.last["text"] == "48 B"

    # 2. Switch to Tab 3 while Row Tracer is active -> Row Tracer preserved
    app._trace_row(1)
    app._switch_tab("storage")
    assert app._active_tab == "storage"
    assert app._traced_row == 1

    # 3. Transpose -> Storage switches to Result A^T (3x2, 80 B vs 48 B)
    app._select_op("transpose")
    app._run_operation()
    assert "Result Aᵀ (3 × 2)" in app.storage_identity_label.last["text"]
    assert app.st_csr_val.last["text"] == "80 B"
    assert app.st_dense_val.last["text"] == "48 B"

    # 4. Failed operation after transpose -> Storage reverts to Input A (72 B)
    app._select_op("get")
    app.i_var.set("99")
    app.j_var.set("0")
    app._run_operation()
    assert "Input A (2 × 3)" in app.storage_identity_label.last["text"]
    assert app.st_csr_val.last["text"] == "72 B"

    # 5. Transpose then Reset -> Storage returns to Input A (72 B)
    app._select_op("transpose")
    app._run_operation()
    assert app.st_csr_val.last["text"] == "80 B"
    app._reset()
    assert "Input A (2 × 3)" in app.storage_identity_label.last["text"]
    assert app.st_csr_val.last["text"] == "72 B"
