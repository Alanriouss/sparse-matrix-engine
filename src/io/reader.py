"""File reader and COO parser for the Sparse Matrix Computation Engine.

Input file format (``.csv`` / ``.txt``)
---------------------------------------
Lines starting with ``#`` and blank lines are ignored.

The first data line is the header::

    n_rows,n_cols[,nnz]

Every following data line is one coordinate triple (0-based indices)::

    row,col,value

* Fields may be separated by commas OR by whitespace/tabs (not mixed in a line).
* ``nnz`` in the header is optional; if present it must equal the number of
  triples in the file.
* ``row`` and ``col`` must be plain integers, ``value`` any finite real number.

Design rules (see Week 1 conventions)
-------------------------------------
* The parser only READS and VALIDATES. It preserves every entry exactly as
  read (order, duplicate coordinates, explicit zeros). Merging duplicates and
  dropping zero sums is the job of ``from_coo()`` (TV4).
* Index out of range  -> ``COOIndexError``  (subclass of ``IndexError``)
* Bad format / NaN / inf / wrong dimensions -> ``COOFormatError`` (subclass of ``ValueError``)
* ``value`` is returned as ``float`` (float64), ``row``/``col`` as ``int``.
* A value that underflows (e.g. ``1e-400``) is read as ``0.0``; it is kept as an
  explicit zero entry and removed later by ``from_coo()``.
* Inline comments (``0,1,2 # note``) are NOT supported: only whole-line comments.
* Parsing is a single streaming pass, O(nnz) time. If the header declares ``nnz``
  the parser stops at the first surplus line instead of reading the whole file.

Two readers share the same parsing/validation code:

* ``read_coo``         -> ``entries`` as a Python list of ``(row, col, value)`` tuples
                          (simple, ~150 bytes per entry).
* ``read_coo_arrays``  -> NumPy ``int64`` / ``int64`` / ``float64`` arrays
                          (~24 bytes per entry; use this for >= 1e6 nonzeros).

Usage::

    from src.io.reader import read_coo, read_coo_arrays
    n_rows, n_cols, entries = read_coo("data/sample/sample_matrix.csv")
    n_rows, n_cols, rows, cols, vals = read_coo_arrays("data/sample/sample_matrix.csv")
"""
from __future__ import annotations

import math
import numbers
import os
import sys
from array import array
from typing import Any, Iterable, Iterator, List, NamedTuple, Sequence, Tuple, Union

Entry = Tuple[int, int, float]
PathLike = Union[str, "os.PathLike[str]"]


class COOFormatError(ValueError):
    """File content is malformed or contains an invalid value / dimension."""


class COOIndexError(IndexError):
    """A coordinate lies outside the declared matrix dimensions."""


class COOData(NamedTuple):
    """Result of parsing. Can be unpacked: ``n_rows, n_cols, entries = ...``"""

    n_rows: int
    n_cols: int
    entries: List[Entry]


class COOArrays(NamedTuple):
    """Array form of the parse result (NumPy). Can be unpacked into 5 fields."""

    n_rows: int
    n_cols: int
    rows: Any  # numpy.ndarray, dtype int64
    cols: Any  # numpy.ndarray, dtype int64
    values: Any  # numpy.ndarray, dtype float64


_INT64_MAX = 2**63 - 1


# --------------------------------------------------------------------------
# token helpers
# --------------------------------------------------------------------------
def _loc(source: str, lineno: int) -> str:
    return f"{source}:{lineno}"


def _split(line: str) -> List[str]:
    """Split a data line by commas or by whitespace; empty CSV fields are kept
    (so ``1,,2`` is detected as an error instead of silently skipped)."""
    if "," in line:
        return [tok.strip() for tok in line.split(",")]
    return line.split()


def _to_int(tok: str, what: str, where: str) -> int:
    body = tok[1:] if tok[:1] in "+-" else tok
    # isascii/isdigit: reject "2.5", "1e3", "1_0", unicode digits, empty strings
    if not (body and body.isascii() and body.isdigit()):
        raise COOFormatError(f"{where}: {what} must be an integer, got {tok!r}")
    try:
        return int(tok)
    except ValueError:  # Python 3.11+: > 4300 digits raises a bare ValueError
        raise COOFormatError(f"{where}: {what} is too large ({len(body)} digits)") from None


def _to_float(tok: str, where: str) -> float:
    # isascii: reject unicode digits ("٣", "１２") exactly like the index fields do
    if not tok or "_" in tok or not tok.isascii():
        raise COOFormatError(f"{where}: value must be a number, got {tok!r}")
    try:
        val = float(tok)
    except ValueError:
        raise COOFormatError(f"{where}: value must be a number, got {tok!r}") from None
    if not math.isfinite(val):  # NaN, inf, -inf (also overflow such as 1e999)
        raise COOFormatError(f"{where}: value must be finite, got {tok!r}")
    return val


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def _scan(lines: Iterable[str], source: str) -> Iterator[Tuple[int, ...]]:
    """Single-pass parser shared by every reader.

    Yields the header ``(n_rows, n_cols)`` first, then one ``(row, col, value)``
    per data line. All validation (format, range, finiteness, nnz) happens here,
    so the list reader and the array reader can never disagree.
    """
    n_rows = n_cols = -1
    declared_nnz = None
    count = 0
    have_header = False

    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip().lstrip("\ufeff")  # tolerate UTF-8 BOM
        if not line or line.startswith("#"):
            continue
        where = _loc(source, lineno)
        parts = _split(line)

        if not have_header:
            if len(parts) not in (2, 3):
                raise COOFormatError(
                    f"{where}: header must be 'n_rows,n_cols[,nnz]', got {line!r}"
                )
            n_rows = _to_int(parts[0], "n_rows", where)
            n_cols = _to_int(parts[1], "n_cols", where)
            if n_rows < 0 or n_cols < 0:
                raise COOFormatError(
                    f"{where}: matrix dimensions must be >= 0, got {n_rows}x{n_cols}"
                )
            if len(parts) == 3:
                declared_nnz = _to_int(parts[2], "nnz", where)
                if declared_nnz < 0:
                    raise COOFormatError(f"{where}: nnz must be >= 0, got {declared_nnz}")
            have_header = True
            yield (n_rows, n_cols)
            continue

        if declared_nnz is not None and count >= declared_nnz:
            # stop at the first surplus line; do not read the rest of a huge file
            raise COOFormatError(
                f"{where}: header declares nnz={declared_nnz} but the file has more entries"
            )
        if len(parts) != 3:
            raise COOFormatError(
                f"{where}: expected 'row,col,value' (3 fields), got {len(parts)}: {line!r}"
            )
        r = _to_int(parts[0], "row", where)
        c = _to_int(parts[1], "col", where)
        if not (0 <= r < n_rows) or not (0 <= c < n_cols):
            raise COOIndexError(
                f"{where}: index ({r}, {c}) out of range for {n_rows}x{n_cols} matrix"
            )
        v = _to_float(parts[2], where)
        count += 1
        yield (r, c, v)

    if not have_header:
        raise COOFormatError(f"{source}: missing header line 'n_rows,n_cols[,nnz]'")
    if declared_nnz is not None and declared_nnz != count:
        raise COOFormatError(
            f"{source}: header declares nnz={declared_nnz} but file has {count} entries"
        )


def parse_coo(lines: Iterable[str], source: str = "<memory>") -> COOData:
    """Parse an iterable of text lines (see module docstring for the format)."""
    it = _scan(lines, source)
    n_rows, n_cols = next(it)
    return COOData(n_rows, n_cols, list(it))


def parse_coo_arrays(lines: Iterable[str], source: str = "<memory>") -> COOArrays:
    """Like :func:`parse_coo` but returns NumPy arrays (int64, int64, float64).

    Entries are appended to compact ``array.array`` buffers (8 bytes per number),
    then exposed to NumPy without a copy, so peak memory is ~24 bytes per entry
    instead of ~150 bytes for a list of tuples.
    """
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        raise ImportError("read_coo_arrays needs NumPy: pip install numpy") from None

    it = _scan(lines, source)
    n_rows, n_cols = next(it)
    if n_rows > _INT64_MAX or n_cols > _INT64_MAX:
        raise COOFormatError(f"{source}: dimensions {n_rows}x{n_cols} exceed int64")
    rs, cs, vs = array("q"), array("q"), array("d")
    for r, c, v in it:
        rs.append(r)
        cs.append(c)
        vs.append(v)

    def wrap(buf: array, dtype) -> Any:
        return np.frombuffer(buf, dtype=dtype) if len(buf) else np.empty(0, dtype=dtype)

    return COOArrays(n_rows, n_cols, wrap(rs, np.int64), wrap(cs, np.int64), wrap(vs, np.float64))


def read_coo(path: PathLike) -> COOData:
    """Read a COO file from disk. Streams line by line (no full-file load)."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return parse_coo(f, source=os.fspath(path))
    except FileNotFoundError:
        raise FileNotFoundError(f"input file not found: {os.fspath(path)}") from None
    except UnicodeDecodeError as e:
        raise COOFormatError(f"{os.fspath(path)}: not a valid UTF-8 text file ({e.reason})") from None


def read_coo_arrays(path: PathLike) -> COOArrays:
    """Read a COO file from disk into NumPy arrays (memory-efficient variant)."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return parse_coo_arrays(f, source=os.fspath(path))
    except FileNotFoundError:
        raise FileNotFoundError(f"input file not found: {os.fspath(path)}") from None
    except UnicodeDecodeError as e:
        raise COOFormatError(f"{os.fspath(path)}: not a valid UTF-8 text file ({e.reason})") from None


def validate_entries(n_rows: int, n_cols: int, entries: Sequence[Entry]) -> None:
    """Validate already-built entries (e.g. typed into the GUI editor).

    Same rules as the file parser: dimensions >= 0, indices in range
    (``COOIndexError``), values finite numbers (``COOFormatError``).
    """
    if n_rows < 0 or n_cols < 0:
        raise COOFormatError(f"matrix dimensions must be >= 0, got {n_rows}x{n_cols}")
    for k, entry in enumerate(entries):
        if len(entry) != 3:
            raise COOFormatError(f"entry #{k}: expected (row, col, value), got {entry!r}")
        r, c, v = entry
        # numbers.Integral accepts int and NumPy integers (np.int64...); bool is rejected
        if (
            isinstance(r, bool) or isinstance(c, bool)
            or not isinstance(r, numbers.Integral) or not isinstance(c, numbers.Integral)
        ):
            raise COOFormatError(f"entry #{k}: row/col must be int, got ({r!r}, {c!r})")
        if not (0 <= r < n_rows) or not (0 <= c < n_cols):
            raise COOIndexError(f"entry #{k}: index ({r}, {c}) out of range for {n_rows}x{n_cols} matrix")
        if isinstance(v, bool):  # bool is an int subclass; True/False are not matrix values
            raise COOFormatError(f"entry #{k}: value must be a number, got {v!r}")
        try:
            finite = math.isfinite(v)
        except TypeError:
            raise COOFormatError(f"entry #{k}: value must be a number, got {v!r}") from None
        if not finite:
            raise COOFormatError(f"entry #{k}: value must be finite, got {v!r}")


def write_coo(path: PathLike, n_rows: int, n_cols: int, entries: Sequence[Entry]) -> None:
    """Write a matrix in the format accepted by :func:`read_coo`."""
    validate_entries(n_rows, n_cols, entries)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{n_rows},{n_cols},{len(entries)}\n")
        for r, c, v in entries:
            f.write(f"{r},{c},{float(v):.17g}\n")


# --------------------------------------------------------------------------
# tiny CLI:  python -m src.io.reader data/sample/sample_matrix.csv
# --------------------------------------------------------------------------
def _main(argv: Sequence[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m src.io.reader <matrix_file>", file=sys.stderr)
        return 2
    try:
        n_rows, n_cols, entries = read_coo(argv[1])
    except (ValueError, IndexError, OSError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"n_rows  = {n_rows}")
    print(f"n_cols  = {n_cols}")
    print(f"nnz     = {len(entries)}")
    print(f"entries = {entries[:10]}{' ...' if len(entries) > 10 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
