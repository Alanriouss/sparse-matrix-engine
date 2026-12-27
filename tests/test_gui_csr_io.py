"""Headless GUI integration tests for Open CSR (.npz) and Save CSR (.npz)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core import CSRMatrix
from src.gui import app as gui_app_module
from src.gui import theme
from src.gui.app import DEMO_DIR, load_csr_from_csv
from src.io.csr_store import load_csr, save_csr
from tests.test_gui_csr_inspector import _make_headless_app


def _case01_matrix() -> CSRMatrix:
    csv_path = DEMO_DIR / "01_basic_2x3.csv"
    if csv_path.exists():
        return load_csr_from_csv(csv_path)
    return CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])


def _headless_app():
    app = _make_headless_app()
    app._refresh_csr_inspector = lambda: None
    return app


# 1. Load valid NPZ (directly via load_csr, never read_coo / from_coo)
def test_gui_load_valid_npz_direct(tmp_path: Path, monkeypatch):
    expected = CSRMatrix.from_coo(
        3, 4, [(0, 0, 1.5), (0, 3, -2.0), (2, 1, 5.0)]
    )
    npz_path = tmp_path / "sample.npz"
    save_csr(npz_path, expected)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("NPZ load must not use read_coo() or CSRMatrix.from_coo()")

    monkeypatch.setattr(gui_app_module, "read_coo", _forbid)
    monkeypatch.setattr(CSRMatrix, "from_coo", classmethod(_forbid))
    monkeypatch.setattr(
        gui_app_module.filedialog, "askopenfilename", lambda **_kw: str(npz_path)
    )

    app = _headless_app()
    app._browse_csr()

    assert app.matrix_state.input_matrix == expected
    assert app.matrix_state.operation_result is None
    assert app.matrix_state.displayed_matrix == expected
    assert app._is_transpose_displayed() is False
    assert "Input A (3×4)" in app.id_badge.last["text"]
    assert app.kpi_values["dimensions"].last["text"] == "3 × 4"
    assert app.kpi_values["nnz"].last["text"] == "3"
    assert app.save_csr_btn.last["state"] == "normal"


# 2. Load NPZ after a previous transpose
def test_gui_load_npz_after_transpose_resets_result(tmp_path: Path):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")

    app._select_op("transpose")
    app._run_operation()
    assert app._is_transpose_displayed() is True
    assert app.matrix_state.displayed_matrix.shape == (3, 2)

    m2 = CSRMatrix.from_coo(4, 2, [(0, 1, 7.0), (3, 0, -3.5)])
    npz_path = tmp_path / "next_matrix.npz"
    save_csr(npz_path, m2)

    app._load_csr_from_npz(npz_path)

    assert app.matrix_state.input_matrix == m2
    assert app.matrix_state.operation_result is None
    assert app.matrix_state.displayed_matrix == m2
    assert app._is_transpose_displayed() is False
    assert "Input A (4×2)" in app.id_badge.last["text"]
    assert app.kpi_values["dimensions"].last["text"] == "4 × 2"
    assert app.kpi_values["nnz"].last["text"] == "2"
    assert "Input A (4 × 2)" in app.storage_identity_label.last["text"]


# 3. Failed NPZ loading preserves valid state
def test_gui_load_corrupted_npz_preserves_valid_state(tmp_path: Path):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")
    app._select_op("transpose")
    app._run_operation()
    prev_result = app.matrix_state.operation_result
    assert isinstance(prev_result, CSRMatrix)

    bad_npz = tmp_path / "corrupted.npz"
    bad_npz.write_bytes(b"not a valid npz archive")

    app._load_csr_from_npz(bad_npz)

    assert app.matrix_state.input_matrix is m1
    assert app.matrix_state.operation_result is prev_result
    assert app.matrix_state.displayed_matrix is prev_result
    assert "ValueError" in app.load_error_msg.last["text"]
    assert "Lỗi nạp tệp" in app.status_var.get()


# 4. Save Input A
def test_gui_save_input_a(tmp_path: Path, monkeypatch):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")

    out_path = tmp_path / "saved_a.npz"
    monkeypatch.setattr(
        gui_app_module.filedialog, "asksaveasfilename", lambda **_kw: str(out_path)
    )

    app._browse_save_csr()

    assert out_path.is_file()
    assert load_csr(out_path) == m1
    assert "Đã lưu Input A thành công" in app.io_feedback_label.last["text"]
    assert app.io_feedback_label.last["fg"] == theme.SUCCESS
    assert app.matrix_state.input_matrix is m1
    assert app.matrix_state.operation_result is None


# 5. Save Result A^T
def test_gui_save_result_transpose(tmp_path: Path, monkeypatch):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")

    app._select_op("transpose")
    app._run_operation()
    assert app._is_transpose_displayed() is True

    out_path = tmp_path / "saved_at.npz"
    captured_kwargs = {}

    def _fake_save_dialog(**kw):
        captured_kwargs.update(kw)
        return str(out_path)

    monkeypatch.setattr(gui_app_module.filedialog, "asksaveasfilename", _fake_save_dialog)

    app._browse_save_csr()

    assert captured_kwargs.get("defaultextension") == ".npz"
    assert captured_kwargs.get("initialfile") == "result_AT.npz"
    assert out_path.is_file()

    reloaded = load_csr(out_path)
    assert reloaded.shape == (3, 2)
    assert reloaded == m1.transpose()
    assert app.matrix_state.input_matrix is m1
    assert app.matrix_state.input_matrix.shape == (2, 3)
    assert "Đã lưu Result Aᵀ thành công" in app.io_feedback_label.last["text"]
    assert app.io_feedback_label.last["fg"] == theme.SUCCESS


# 6. Save after scalar/vector operations still saves Input A
def test_gui_save_after_scalar_and_vector_ops_saves_input_a(tmp_path: Path, monkeypatch):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")

    saved_objects = []
    real_save = save_csr

    def _spy_save(path, matrix):
        saved_objects.append(matrix)
        return real_save(path, matrix)

    monkeypatch.setattr(gui_app_module, "save_csr", _spy_save)

    # After get(0, 1) -> scalar
    app._select_op("get")
    app.i_var.set("0")
    app.j_var.set("1")
    app._run_operation()
    p_get = tmp_path / "after_get.npz"
    assert app._save_displayed_csr(p_get) is True
    assert load_csr(p_get) == m1
    assert "Input A" in app.io_feedback_label.last["text"]

    # After row_sum(1) -> scalar
    app._select_op("row_sum")
    app.i_var.set("1")
    app._run_operation()
    p_row = tmp_path / "after_row_sum.npz"
    assert app._save_displayed_csr(p_row) is True
    assert load_csr(p_row) == m1
    assert "Input A" in app.io_feedback_label.last["text"]

    # After matvec([1, 2, 3]) -> numpy vector
    app._select_op("matvec")
    app.x_var.set("1, 2, 3")
    app._run_operation()
    assert isinstance(app.matrix_state.operation_result, np.ndarray)
    p_mv = tmp_path / "after_matvec.npz"
    assert app._save_displayed_csr(p_mv) is True
    assert load_csr(p_mv) == m1
    assert "Input A" in app.io_feedback_label.last["text"]

    assert len(saved_objects) == 3
    assert all(isinstance(obj, CSRMatrix) and obj is m1 for obj in saved_objects)


# 7. Dialog cancellation
def test_gui_dialog_cancellation_is_noop(tmp_path: Path, monkeypatch):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")
    status_before = app.status_var.get()

    monkeypatch.setattr(gui_app_module.filedialog, "askopenfilename", lambda **_kw: "")
    monkeypatch.setattr(gui_app_module.filedialog, "asksaveasfilename", lambda **_kw: "")

    app._browse_csr()
    assert app.matrix_state.input_matrix is m1
    assert app.load_error_msg.last == {}
    assert app.status_var.get() == status_before

    app._browse_save_csr()
    assert list(tmp_path.iterdir()) == []
    assert app.io_feedback_label.last.get("text", "") == ""
    assert app.status_var.get() == status_before


# 8. Save error preserves MatrixState, highlights, and active tab
def test_gui_save_error_preserves_state_highlights_and_tab(tmp_path: Path):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")

    app._select_op("get")
    app.i_var.set("0")
    app.j_var.set("1")
    app._run_operation()
    app._trace_row(1)
    app._switch_tab("csr")

    prev_result = app.matrix_state.operation_result
    invalid_dest = tmp_path / "missing_dir" / "out.npz"

    ok = app._save_displayed_csr(invalid_dest)

    assert ok is False
    assert app.io_feedback_label.last["fg"] == theme.ERROR
    assert "Lỗi lưu Input A" in app.io_feedback_label.last["text"]
    assert "Lỗi lưu Input A" in app.status_var.get()
    assert app.matrix_state.input_matrix is m1
    assert app.matrix_state.operation_result == prev_result
    assert app._highlight_cells == ((0, 1),)
    assert app._traced_row == 1
    assert app._active_tab == "csr"


# 9. No Dense conversion during GUI save or load
def test_gui_persistence_never_calls_to_dense(tmp_path: Path, monkeypatch):
    def _forbid_dense(self):
        raise AssertionError("to_dense() must not be called by GUI persistence")

    monkeypatch.setattr(CSRMatrix, "to_dense", _forbid_dense)

    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")

    npz_path = tmp_path / "no_dense.npz"
    assert app._save_displayed_csr(npz_path) is True
    app._load_csr_from_npz(npz_path)
    assert app.matrix_state.input_matrix == m1


# 10. B2: Oversized / MemoryError / OverflowError loads preserve previous MatrixState
@pytest.mark.parametrize("exc_cls", [MemoryError, OverflowError])
def test_gui_load_memory_and_overflow_errors_preserve_state(tmp_path: Path, monkeypatch, exc_cls):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")

    csv_path = tmp_path / "huge.csv"
    csv_path.write_text("2,3\n0,1,3\n", encoding="utf-8")

    def _raise_exc(*_args, **_kwargs):
        raise exc_cls("simulated resource limit")

    monkeypatch.setattr(gui_app_module, "load_csr_from_csv", _raise_exc)
    app._load_from_path(csv_path, display_source=str(csv_path))

    assert app.matrix_state.input_matrix is m1
    assert app.matrix_state.displayed_matrix is m1
    assert exc_cls.__name__ in app.load_error_msg.last["text"]

    # Same protection for NPZ loader
    npz_path = tmp_path / "huge.npz"
    save_csr(npz_path, m1)
    monkeypatch.setattr(gui_app_module, "load_csr", _raise_exc)
    app._load_csr_from_npz(npz_path)

    assert app.matrix_state.input_matrix is m1
    assert exc_cls.__name__ in app.load_error_msg.last["text"]


def test_gui_oversized_csv_and_npz_uncompressed_rejected_before_loading(tmp_path: Path, monkeypatch):
    app = _headless_app()
    m1 = _case01_matrix()
    app._accept_loaded_matrix(m1, "demo_cases/01_basic_2x3.csv")

    csv_path = tmp_path / "too_big.csv"
    csv_path.write_text("2,3\n0,1,3\n", encoding="utf-8")
    monkeypatch.setattr(gui_app_module, "MAX_CSV_FILE_BYTES", 5)

    app._load_from_path(csv_path, display_source=str(csv_path))
    assert app.matrix_state.input_matrix is m1
    assert "Tệp CSV quá lớn" in app.load_error_msg.last["text"]

    npz_path = tmp_path / "too_big.npz"
    save_csr(npz_path, m1)
    monkeypatch.setattr(gui_app_module, "MAX_NPZ_UNCOMPRESSED_BYTES", 10)

    app._load_csr_from_npz(npz_path)
    assert app.matrix_state.input_matrix is m1
    assert "giải nén" in app.load_error_msg.last["text"]
