"""Headless unit tests for GUI helper functions and MatrixState integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core import CSRMatrix
from src.gui import theme
from src.gui.app import (
    DEMO_DIR,
    SparseMatrixApp,
    compute_matrix_metrics,
    discover_demo_scenarios,
    format_array_preview,
    format_bytes,
    format_density,
    load_csr_from_coo_text,
    load_csr_from_csv,
    parse_int_param,
    parse_vector_text,
)
from src.gui.state import MatrixState
from tests.test_gui_csr_inspector import _make_headless_app


def test_format_array_preview_bounded():
    small = np.array([1, 2, 3], dtype=np.int64)
    assert format_array_preview(small) == "[1, 2, 3]"

    large = np.arange(100_000, dtype=np.int64)
    preview = format_array_preview(large, head=3, tail=2)
    assert preview == "[0, 1, 2, ..., 99998, 99999]"


def test_compute_matrix_metrics_exact_storage():
    m = CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    metrics = compute_matrix_metrics(m)
    assert metrics["dimensions"] == "2 × 3"
    assert metrics["nnz"] == "3"
    assert metrics["density"] == "50.00%"
    assert metrics["csr_bytes"] == m.row_ptr.nbytes + m.col_idx.nbytes + m.values.nbytes
    assert metrics["csr_bytes"] == 72
    assert metrics["csr_storage_label"] == "72 B"
    assert "KiB" in format_bytes(819_208)
    assert format_density(1200, 100_000, 100_000) == "0.000012%"


def test_parse_int_param_and_vector_text():
    assert parse_int_param(" 2 ", "Hàng i") == 2
    with pytest.raises(ValueError):
        parse_int_param("", "Hàng i")
    with pytest.raises(ValueError):
        parse_int_param("1.5", "Hàng i")
    with pytest.raises(ValueError):
        parse_int_param("1_0", "Hàng i")

    assert parse_vector_text("1, 2; 3  4.5") == [1.0, 2.0, 3.0, 4.5]
    with pytest.raises(ValueError):
        parse_vector_text("   ")
    with pytest.raises(ValueError):
        parse_vector_text("1, nan, 3")
    with pytest.raises(ValueError):
        parse_vector_text("1, inf")


def test_load_csr_from_coo_text_pipeline():
    matrix = load_csr_from_coo_text("2,3\n0,1,3\n1,0,2\n1,2,4\n")
    assert isinstance(matrix, CSRMatrix)
    assert matrix.shape == (2, 3)
    assert matrix.nnz == 3
    assert matrix.get(0, 1) == 3.0
    assert matrix.row_sum(1) == 6.0

    with pytest.raises(ValueError):
        load_csr_from_coo_text("   ")
    with pytest.raises(ValueError):
        load_csr_from_coo_text("2,3\n0,1\n")


def test_discover_demo_scenarios_graceful_missing(tmp_path: Path):
    assert discover_demo_scenarios(tmp_path / "does_not_exist") == []

    # Partial directory with only 1 expected file.
    (tmp_path / "01_basic_2x3.csv").write_text("2,3\n0,1,3\n", encoding="utf-8")
    found = discover_demo_scenarios(tmp_path)
    assert len(found) == 1
    assert found[0][1].name == "01_basic_2x3.csv"


def test_demo_cases_pipeline_and_invalid_preservation():
    scenarios = discover_demo_scenarios(DEMO_DIR)
    if not scenarios:
        pytest.skip("demo_cases/ not present in workspace")

    state = MatrixState()
    # Load valid Case 01
    m1 = load_csr_from_csv(DEMO_DIR / "01_basic_2x3.csv")
    state.load_success(m1)
    assert state.displayed_matrix == m1

    # Attempt invalid Case 05 -> must raise and keep previous MatrixState intact
    with pytest.raises(ValueError):
        load_csr_from_csv(DEMO_DIR / "05_invalid_coo.csv")
    assert state.input_matrix == m1
    assert state.displayed_matrix == m1


def test_matrix_state_transpose_and_failed_op_transitions():
    state = MatrixState()
    m = CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    state.load_success(m)

    # Transpose stores A^T in operation_result without overwriting input_matrix.
    state.begin_operation()
    m_t = state.input_matrix.transpose()
    state.complete_operation(m_t)
    assert isinstance(state.operation_result, CSRMatrix)
    assert state.displayed_matrix.shape == (3, 2)
    assert state.input_matrix.shape == (2, 3)

    # Failed operation after transpose clears A^T and restores Input A.
    state.begin_operation()
    with pytest.raises(IndexError):
        state.input_matrix.get(99, 0)
    assert state.operation_result is None
    assert state.displayed_matrix == m

    # Reset after transpose restores Input A while keeping input_matrix.
    state.begin_operation()
    state.complete_operation(state.input_matrix.transpose())
    state.reset()
    assert state.operation_result is None
    assert state.displayed_matrix == m
    assert state.input_matrix == m


def test_app_does_not_define_legacy_state_shadow_properties():
    assert not hasattr(SparseMatrixApp, "input_matrix")
    assert not hasattr(SparseMatrixApp, "operation_result")


def test_gui_matvec_success_via_run_operation():
    app = _make_headless_app()
    app._refresh_csr_inspector = lambda: None

    csv_path = DEMO_DIR / "01_basic_2x3.csv"
    m = (
        load_csr_from_csv(csv_path)
        if csv_path.exists()
        else CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    )
    app._accept_loaded_matrix(m, "demo_cases/01_basic_2x3.csv")

    app._select_op("matvec")
    assert app._selected_op == "matvec"
    app.x_var.set("1, 2, 3")
    app._run_operation()

    assert isinstance(app.matrix_state.operation_result, np.ndarray)
    assert np.allclose(app.matrix_state.operation_result, [6.0, 14.0])
    assert app.matrix_state.input_matrix is m
    assert app.matrix_state.displayed_matrix is m
    assert app.result_tag_label.last["text"] == "matvec(x)"
    assert app.result_container.last["bg"] == theme.SUCCESS_SOFT
    assert "[6, 14]" in app.result_text.text_content
    assert "Tổng số phần tử kết quả: 2" in app.result_text.text_content
    assert app._highlight_cells == ()
    assert app._highlight_row is None


def test_gui_matvec_invalid_dimension_recovers_cleanly():
    app = _make_headless_app()
    app._refresh_csr_inspector = lambda: None

    csv_path = DEMO_DIR / "01_basic_2x3.csv"
    m = (
        load_csr_from_csv(csv_path)
        if csv_path.exists()
        else CSRMatrix.from_coo(2, 3, [(0, 1, 3.0), (1, 0, 2.0), (1, 2, 4.0)])
    )
    app._accept_loaded_matrix(m, "demo_cases/01_basic_2x3.csv")

    # First run a valid matvec so there is an existing successful result.
    app._select_op("matvec")
    app.x_var.set("1, 2, 3")
    app._run_operation()
    assert app.matrix_state.operation_result is not None

    # Now supply a vector with wrong length (2 != n_cols=3).
    app.x_var.set("1, 2")
    app._run_operation()

    assert app.matrix_state.operation_result is None
    assert app.matrix_state.input_matrix is m
    assert app.matrix_state.displayed_matrix is m
    assert app.result_container.last["bg"] == theme.ERROR_SOFT
    assert "matvec() — Lỗi" in app.result_tag_label.last["text"]
    assert "ValueError" in app.result_text.text_content
    assert "[6, 14]" not in app.result_text.text_content

    # GUI remains usable after the error.
    app.x_var.set("1, 2, 3")
    app._run_operation()
    assert np.allclose(app.matrix_state.operation_result, [6.0, 14.0])
    assert app.result_container.last["bg"] == theme.SUCCESS_SOFT
