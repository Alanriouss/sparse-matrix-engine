"""Tests for src/io/reader.py (TV3). Run from repo root:  pytest tests/test_reader.py -v"""
import math
import os
import sys
import time
import tracemalloc

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.io.reader import (  # noqa: E402
    COOFormatError,
    COOIndexError,
    parse_coo,
    parse_coo_arrays,
    read_coo,
    read_coo_arrays,
    validate_entries,
    write_coo,
)

SAMPLE = os.path.join(ROOT, "data", "sample")
INVALID = os.path.join(ROOT, "data", "invalid")


# ---------------------------------------------------------------- valid files
def test_shared_sample_matrix():
    n_rows, n_cols, entries = read_coo(os.path.join(SAMPLE, "sample_matrix.csv"))
    assert (n_rows, n_cols) == (3, 4)
    assert entries == [(0, 2, 5), (2, 0, 2), (2, 3, 7)]


def test_types_are_int_int_float():
    _, _, entries = read_coo(os.path.join(SAMPLE, "sample_matrix.csv"))
    for r, c, v in entries:
        assert type(r) is int and type(c) is int and type(v) is float


def test_topic_example_2x3():
    n_rows, n_cols, entries = read_coo(os.path.join(SAMPLE, "sample_topic_2x3.csv"))
    assert (n_rows, n_cols) == (2, 3)
    assert entries == [(0, 1, 3), (1, 0, 2), (1, 2, 4)]


def test_duplicates_order_and_zero_sums_are_preserved():
    """Parser must NOT merge duplicates / drop zero sums (that is from_coo's job)."""
    _, _, entries = read_coo(os.path.join(SAMPLE, "sample_unsorted_duplicates.csv"))
    assert entries == [(2, 0, -1.5), (0, 1, 3), (2, 2, 1), (0, 1, 4), (1, 1, 2.5), (2, 2, -1)]


def test_empty_matrix():
    assert read_coo(os.path.join(SAMPLE, "sample_empty.csv")) == (3, 3, [])


def test_single_negative_entry():
    assert read_coo(os.path.join(SAMPLE, "sample_single.csv")) == (4, 5, [(3, 4, -2.25)])


def test_header_without_nnz_and_whitespace_separator():
    assert read_coo(os.path.join(SAMPLE, "sample_no_nnz_header.csv")) == (2, 2, [(0, 0, 1), (1, 1, 1)])


def test_explicit_zero_value_is_kept():
    assert parse_coo(["2,2,1", "0,0,0"]).entries == [(0, 0, 0.0)]


def test_zero_dimension_matrices():
    assert parse_coo(["0,0,0"]) == (0, 0, [])
    assert parse_coo(["0,5"]) == (0, 5, [])


def test_utf8_bom_and_crlf_and_blank_lines():
    lines = ["\ufeff# comment\r\n", "\r\n", "2,2,1\r\n", "  1 , 0 , 7.5 \r\n"]
    assert parse_coo(lines) == (2, 2, [(1, 0, 7.5)])


def test_scientific_notation_value():
    assert parse_coo(["1,1,1", "0,0,1.5e3"]).entries == [(0, 0, 1500.0)]


def test_tuple_unpacking_and_fields():
    data = parse_coo(["2,3,0"])
    n_rows, n_cols, entries = data
    assert (data.n_rows, data.n_cols, data.entries) == (n_rows, n_cols, entries) == (2, 3, [])


# ------------------------------------------------------------- invalid: format
@pytest.mark.parametrize(
    "name",
    [
        "bad_missing_header.csv",
        "bad_header_fields.csv",
        "bad_row_fields.csv",
        "bad_non_integer_index.csv",
        "bad_non_numeric_value.csv",
        "bad_empty_field.csv",
        "bad_nnz_mismatch.csv",
        "bad_negative_dims.csv",
    ],
)
def test_malformed_files_raise_value_error(name):
    with pytest.raises(ValueError):
        read_coo(os.path.join(INVALID, name))


@pytest.mark.parametrize("name", ["oob_row.csv", "oob_col.csv", "oob_negative.csv"])
def test_out_of_range_raises_index_error(name):
    with pytest.raises(IndexError):
        read_coo(os.path.join(INVALID, name))


@pytest.mark.parametrize(
    "name", ["nonfinite_nan.csv", "nonfinite_inf.csv", "nonfinite_neg_inf.csv", "nonfinite_overflow.csv"]
)
def test_non_finite_values_rejected(name):
    with pytest.raises(COOFormatError, match="finite"):
        read_coo(os.path.join(INVALID, name))


@pytest.mark.parametrize("tok", ["NaN", "Infinity", "-Infinity", "INF"])
def test_non_finite_spellings(tok):
    with pytest.raises(COOFormatError):
        parse_coo(["1,1,1", f"0,0,{tok}"])


@pytest.mark.parametrize("bad", ["1_0", "1e3", "2.0", "+", "", "٣"])
def test_index_must_be_plain_integer(bad):
    with pytest.raises(COOFormatError):
        parse_coo(["20,20,1", f"{bad},0,1"])


def test_error_message_has_file_and_line_number():
    with pytest.raises(COOIndexError, match=r"oob_row\.csv:2"):
        read_coo(os.path.join(INVALID, "oob_row.csv"))


def test_error_classes_follow_team_convention():
    assert issubclass(COOFormatError, ValueError)
    assert issubclass(COOIndexError, IndexError)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        read_coo(os.path.join(SAMPLE, "does_not_exist.csv"))


def test_binary_file_rejected(tmp_path):
    p = tmp_path / "bin.csv"
    p.write_bytes(b"\xff\xfe\x00\x01\x80")
    with pytest.raises(COOFormatError):
        read_coo(p)


@pytest.mark.parametrize("tok", ["٣", "１２", "1٣"])
def test_value_must_be_ascii(tok):
    with pytest.raises(COOFormatError):
        parse_coo(["2,2,1", f"0,0,{tok}"])


def test_underflow_value_is_kept_as_explicit_zero():
    assert parse_coo(["2,2,1", "0,0,1e-400"]).entries == [(0, 0, 0.0)]


def test_validate_entries_rejects_bool():
    with pytest.raises(ValueError):
        validate_entries(2, 2, [(0, 0, True)])
    with pytest.raises(ValueError):
        validate_entries(2, 2, [(True, 0, 1.0)])


def test_validate_entries_accepts_numpy_integers():
    np = pytest.importorskip("numpy")
    validate_entries(3, 4, [(np.int64(0), np.int32(2), np.float64(5.0))])
    with pytest.raises(IndexError):
        validate_entries(3, 4, [(np.int64(3), 0, 1.0)])


# ----------------------------------------------------- validate / write helpers
def test_validate_entries_ok_and_errors():
    validate_entries(3, 4, [(0, 2, 5), (2, 3, 7.0)])
    with pytest.raises(IndexError):
        validate_entries(3, 4, [(3, 0, 1)])
    with pytest.raises(ValueError):
        validate_entries(3, 4, [(0, 0, math.nan)])
    with pytest.raises(ValueError):
        validate_entries(3, 4, [(0.5, 0, 1)])
    with pytest.raises(ValueError):
        validate_entries(-1, 4, [])


def test_write_then_read_roundtrip(tmp_path):
    entries = [(0, 2, 5.0), (2, 0, 2.0), (2, 3, 0.1), (1, 1, -1e-300)]
    p = tmp_path / "m.csv"
    write_coo(p, 3, 4, entries)
    assert read_coo(p) == (3, 4, entries)


# ------------------------------------------------------------------ big input
def test_one_million_entries_reasonable_time(tmp_path):
    """Requirement: >= 1e5 rows and 1e6 nonzeros must load from disk."""
    n_rows, n_cols, nnz = 100_000, 100_000, 1_000_000
    p = tmp_path / "big.csv"
    with open(p, "w") as f:
        f.write(f"{n_rows},{n_cols},{nnz}\n")
        f.writelines(f"{k % n_rows},{(k * 7919) % n_cols},{(k % 9) + 1}.5\n" for k in range(nnz))
    t0 = time.perf_counter()
    r, c, entries = read_coo(p)
    elapsed = time.perf_counter() - t0
    assert (r, c, len(entries)) == (n_rows, n_cols, nnz)
    k = nnz - 1
    assert entries[-1] == (k % n_rows, (k * 7919) % n_cols, float((k % 9) + 1.5))
    assert elapsed < 30  # generous bound; typically a few seconds


# ------------------------------------------------- fixes: huge ints / early nnz stop
def test_huge_integer_gives_located_format_error():
    """Python 3.11+ int() rejects > 4300 digits with a bare ValueError; we must wrap it."""
    with pytest.raises(COOFormatError, match=r"<memory>:2.*too large"):
        parse_coo(["3,3,1", "9" * 5000 + ",0,1"])
    with pytest.raises(COOFormatError, match="too large"):
        parse_coo(["9" * 5000 + ",3"])


def test_surplus_entries_stop_parsing_early():
    consumed = []

    def lines():
        yield "3,3,1"
        for k in range(1_000_000):
            consumed.append(k)
            yield "0,0,1"

    with pytest.raises(COOFormatError, match=r"nnz=1 .*more entries"):
        parse_coo(lines())
    assert len(consumed) <= 2  # stopped at the first surplus line, not after 1e6 lines


def test_nnz_fewer_than_declared_still_rejected():
    with pytest.raises(COOFormatError, match="nnz=3"):
        parse_coo(["3,3,3", "0,0,1"])


# ------------------------------------------------------------ read_coo_arrays
VALID_FILES = [
    "sample_matrix.csv", "sample_topic_2x3.csv", "sample_unsorted_duplicates.csv",
    "sample_empty.csv", "sample_single.csv", "sample_no_nnz_header.csv",
]


@pytest.mark.parametrize("name", VALID_FILES)
def test_arrays_match_list_reader(name):
    np = pytest.importorskip("numpy")
    path = os.path.join(SAMPLE, name)
    n_rows, n_cols, entries = read_coo(path)
    a = read_coo_arrays(path)
    assert (a.n_rows, a.n_cols) == (n_rows, n_cols)
    assert list(zip(a.rows.tolist(), a.cols.tolist(), a.values.tolist())) == entries


def test_arrays_dtypes_and_unpacking():
    np = pytest.importorskip("numpy")
    n_rows, n_cols, rows, cols, vals = read_coo_arrays(os.path.join(SAMPLE, "sample_matrix.csv"))
    assert (n_rows, n_cols) == (3, 4)
    assert rows.dtype == np.int64 and cols.dtype == np.int64 and vals.dtype == np.float64
    assert rows.tolist() == [0, 2, 2] and cols.tolist() == [2, 0, 3] and vals.tolist() == [5, 2, 7]


def test_arrays_empty_matrix_has_typed_empty_arrays():
    np = pytest.importorskip("numpy")
    a = read_coo_arrays(os.path.join(SAMPLE, "sample_empty.csv"))
    assert a.rows.size == a.cols.size == a.values.size == 0
    assert a.rows.dtype == np.int64 and a.values.dtype == np.float64


def test_arrays_preserve_duplicates_and_order():
    pytest.importorskip("numpy")
    a = parse_coo_arrays(["2,2,3", "1,1,2", "0,0,1", "1,1,-2"])
    assert a.rows.tolist() == [1, 0, 1] and a.values.tolist() == [2.0, 1.0, -2.0]


@pytest.mark.parametrize(
    "name",
    [
        "bad_missing_header.csv", "bad_header_fields.csv", "bad_row_fields.csv",
        "bad_non_integer_index.csv", "bad_non_numeric_value.csv", "bad_empty_field.csv",
        "bad_nnz_mismatch.csv", "bad_negative_dims.csv",
        "nonfinite_nan.csv", "nonfinite_inf.csv", "nonfinite_neg_inf.csv", "nonfinite_overflow.csv",
    ],
)
def test_arrays_reader_rejects_same_invalid_files(name):
    pytest.importorskip("numpy")
    with pytest.raises(COOFormatError):
        read_coo_arrays(os.path.join(INVALID, name))


@pytest.mark.parametrize("name", ["oob_row.csv", "oob_col.csv", "oob_negative.csv"])
def test_arrays_reader_out_of_range(name):
    pytest.importorskip("numpy")
    with pytest.raises(COOIndexError):
        read_coo_arrays(os.path.join(INVALID, name))


def test_arrays_missing_file_and_oversized_dims(tmp_path):
    pytest.importorskip("numpy")
    with pytest.raises(FileNotFoundError):
        read_coo_arrays(os.path.join(SAMPLE, "does_not_exist.csv"))
    with pytest.raises(COOFormatError, match="int64"):
        parse_coo_arrays([f"{2**63},3,0"])


def test_arrays_one_million_entries_memory_and_time(tmp_path):
    """Requirement: >= 1e5 rows / 1e6 nonzeros within a RAM budget (here: < 60 MB retained)."""
    np = pytest.importorskip("numpy")
    n_rows, n_cols, nnz = 100_000, 100_000, 1_000_000
    p = tmp_path / "big.csv"
    with open(p, "w") as f:
        f.write(f"{n_rows},{n_cols},{nnz}\n")
        f.writelines(f"{k % n_rows},{(k * 7919) % n_cols},{(k % 9) + 1}.5\n" for k in range(nnz))
    tracemalloc.start()
    t0 = time.perf_counter()
    a = read_coo_arrays(p)
    elapsed = time.perf_counter() - t0
    retained, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert a.rows.size == nnz and a.rows[-1] == (nnz - 1) % n_rows
    assert a.values[-1] == float(((nnz - 1) % 9) + 1.5)
    assert retained < 60 * 1024 * 1024  # list-of-tuples needs ~150 MB for the same data
    assert elapsed < 60  # generous (tracemalloc slows parsing several times)
