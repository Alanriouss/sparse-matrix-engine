"""Kiểm tra mock backend của GUI bằng ma trận mẫu chung của nhóm.

Chạy: pytest tests/test_gui_mock_backend.py
(Chỉ kiểm tra logic GUI/mock, không thay thế test của CSR Core do TV2 phụ trách.)
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "gui"))

from mock_backend import MockCSR, parse_vector, run_operation  # noqa: E402


@pytest.fixture
def m():
    return MockCSR.sample()


def test_sample_shape(m):
    assert m.shape == (3, 4)
    assert m.row_ptr == [0, 1, 1, 3]
    assert m.col_idx == [2, 0, 3]
    assert m.values == [5, 2, 7]


def test_get(m):
    assert m.get(2, 3) == 7
    assert m.get(0, 0) == 0


def test_row_sum_including_empty_row(m):
    assert m.row_sum(0) == 5
    assert m.row_sum(1) == 0


def test_matvec(m):
    assert m.matvec([1, 2, 3, 4]) == [15, 0, 30]


def test_transpose(m):
    t = m.transpose()
    assert t.shape == (4, 3)
    assert t.to_dense() == [[0, 0, 2], [0, 0, 0], [5, 0, 0], [0, 0, 7]]
    assert t.row_ptr == [0, 1, 1, 2, 3]


def test_errors_follow_team_convention(m):
    with pytest.raises(IndexError):
        m.get(3, 0)
    with pytest.raises(IndexError):
        m.row_sum(-1)
    with pytest.raises(ValueError):
        m.matvec([1, 2, 3])


def test_run_operation_text(m):
    assert run_operation(m, "get", "2", "3").text == "get(2, 3) = 7"
    assert run_operation(m, "row_sum", "1").text == "row_sum(1) = 0"
    assert "[15, 0, 30]" in run_operation(m, "matvec", x_text="1, 2, 3, 4").text


def test_parse_errors():
    with pytest.raises(ValueError):
        parse_vector("1, abc")
    with pytest.raises(ValueError):
        run_operation(MockCSR.sample(), "get", "", "1")
