# Sparse Matrix Computation Engine — Chat Handoff / Working Context

> **Purpose:** Paste this file into a new ChatGPT conversation as the project context. The new chat should continue the code-review and learning workflow without making the user repeat decisions or project details.
>
> **Last updated:** 17 December 2026  
> **Current focus:** Review TV4's `src/core/conversion.py` (COO → CSR), explain the implementation carefully, then continue stabilization.

---

## 1. How to work with the user

The user is a second-year Data Science student working on a 5-person DSA course project. They want to understand the code and be able to explain it, not merely receive a patch.

### Response and teaching preferences
- Explain in **Vietnamese**, retaining important English technical terms such as `COO`, `CSR`, `invariant`, `duplicate coordinates`, `stable sort`, `prefix sum`, `time complexity`, `validation`, and `sparse`.
- Explain the **purpose first**, then walk through the code's execution flow step by step.
- For every important function, explain:
  1. What problem it solves.
  2. What input it receives and what output it returns.
  3. What each important code block/line does.
  4. Why that step is needed.
  5. Which project convention or invariant it enforces.
  6. A small concrete example, including intermediate values where useful.
  7. Edge cases and possible bugs.
  8. Time and space complexity, but only after understanding the implementation.
- Prefer guiding questions and checking the user's understanding over immediately giving a complete replacement implementation.
- Do not over-explain unrelated modules.
- Do not automatically rewrite code. The user is currently reviewing and learning; code changes should be discussed before implementation.
- Be explicit about what is verified from source versus what is inferred.
- Avoid treating a helper implementation from another member as a fault merely because it is implemented locally rather than left as a placeholder/mock. Review it if it affects correctness or the module's contract, but keep ownership boundaries clear.
- The user prefers focusing on implementation and functions first; tests should be reviewed/run after the code review and fixes, unless a test is necessary to prove a specific bug.

### Review scope preference
When reviewing a member's file:
- Focus primarily on the work assigned to that member.
- If the file contains helper functions or implementations that overlap with another member's responsibilities, do not automatically classify that as a problem.
- A locally implemented helper is acceptable if the file needs it to function and it does not break architecture/API boundaries.
- Mention cross-member concerns only when they affect contracts, correctness, integration, or duplicated/conflicting implementations.
- Separate findings into severity:
  - **P0:** blocks core operation / severe data corruption.
  - **P1:** correctness or contract violation that should be fixed before integration.
  - **P2:** maintainability, clarity, documentation, or minor edge case.
  - **Note:** not necessarily a defect; design/ownership observation.

---

## 2. Project goal and scope

The project is a **Sparse Matrix Computation Engine** demonstrating data structures, algorithms, complexity, memory efficiency, and experimental comparisons.

The GUI is demonstrative only. The core value is the sparse representation and operations, not a recommender system or a large application.

### Core operations
- `get(i, j)`: retrieve one matrix element.
- `row_sum(i)`: sum values in one row.
- `matvec(x)`: matrix-vector multiplication.
- `transpose()`: return the transposed matrix as a new CSR matrix.
- Convert COO input to CSR representation.

### Technology
- Python 3.11+
- NumPy
- Tkinter GUI
- Matplotlib
- pytest and/or unittest
- No SciPy sparse implementation in the core.

### Sparse representations
- COO input: list/sequence of `(row, col, value)` entries.
- CSR storage: three arrays:
  - `values`
  - `col_idx`
  - `row_ptr`

---

## 3. Team responsibilities

| Member | Responsibility |
|---|---|
| TV1 – Mai Hoàng Gia Bảo | GUI & Visualization, integration |
| TV2 – Nguyễn Trần Phước Lộc | Testing & Benchmark |
| TV3 – Trần Như Phú | Input Integration & Dataset, parser, demos |
| TV4 – anhdaden | CSR Core & Algorithm Documentation, COO → CSR, CSR, `get`, `row_sum` |
| TV5 – user | Matrix Operations & Technical Lead, `matvec`, `transpose`, integration, complexity review |

### Ownership boundaries relevant to conversion
- **TV3's input/parser responsibility:** read or receive external input (CSV, text, user-provided data), parse it into COO entries, and preserve the source entries. Parsing should not silently sort, merge duplicates, or remove explicit zeros unless the agreed parser API explicitly says otherwise.
- **TV4's conversion responsibility:** validate COO data for conversion, canonicalize coordinates, merge duplicates, remove zero aggregates, and construct CSR arrays.
- A function called `coo_parse()` that parses raw external input into COO tuples is generally TV3's responsibility.
- A helper such as `_parse_entries()` inside `conversion.py` may still belong to TV4 if it validates/normalizes entries for conversion. Classify by actual behavior, not function name alone.
- If TV4 implemented a helper that could also have been provided by TV3, do not flag that merely as ownership violation. Ask whether the helper duplicates parsing behavior or creates inconsistent contracts.

---

## 4. Core data contract — `MATRIX_CONVENTIONS.md`

Treat this document as the desired project contract. If code or tests disagree with it, identify the discrepancy. Do not silently change the contract to fit an implementation bug. A genuine design change should be discussed and agreed by the team.

### 4.1 Dimensions
- `n_rows >= 1`
- `n_cols >= 1`
- Dimensions must be integer-like values accepted by the contract.
- A zero-row or zero-column matrix is invalid.
- An **empty matrix** is still valid if dimensions are positive and there are no nonzero entries.

Example: a `4 × 5` matrix with no entries is valid:
```python
row_ptr = [0, 0, 0, 0, 0]
col_idx = []
values = []
```

### 4.2 Indexing
- Zero-based indexing.
- Valid row index: `0 <= i < n_rows`.
- Valid column index: `0 <= j < n_cols`.
- `get()` and `row_sum()` require actual integer indices; `bool` and floats such as `1.0` are rejected.
- Invalid access indices raise `IndexError`.

### 4.3 COO input
Each COO entry has exactly three fields:
```python
(row, col, value)
```
- COO entries may be unsorted.
- Duplicate coordinates are allowed in the input.
- Explicit zero values are allowed in the input.
- Row/column indices must represent valid integer coordinates.
- Values must be finite numeric values.
- Input order matters for the order in which duplicate values are accumulated.
- TV3 parser should generally preserve raw COO entry order and duplicates; TV4 conversion handles canonicalization.

### 4.4 Duplicate coordinates and zeros
During COO → CSR conversion:
1. Sort/group entries by row and column.
2. Preserve the original relative order of entries with the same coordinate (stable ordering) if the contract requires duplicate summation in input order.
3. Sum duplicate values.
4. Remove a coordinate if its aggregate value is exactly zero.
5. Reject non-finite values and reject overflow that makes an aggregate non-finite.

Example:
```python
coo = [
    (0, 1, 2.0),
    (1, 0, 4.0),
    (0, 1, 3.0),
    (2, 2, 0.0),
]
```
After duplicate aggregation and zero removal:
```python
[
    (0, 1, 5.0),
    (1, 0, 4.0),
]
```
The explicit zero at `(2, 2)` is removed.

### 4.5 CSR invariants
For an `m × n` matrix:
- `len(row_ptr) == m + 1`
- `row_ptr[0] == 0`
- `row_ptr[-1] == nnz`
- `row_ptr` is nondecreasing.
- `len(values) == len(col_idx) == nnz`
- Every column index is in `[0, n)`.
- Within each row, column indices are **strictly increasing**.
- Stored values are finite and nonzero.
- Empty rows are represented by equal adjacent pointers in `row_ptr`.

Example:
```python
A = [
    [0, 0, 5, 0],
    [0, 0, 0, 0],
    [2, 0, 0, 7],
]
row_ptr = [0, 1, 1, 3]
col_idx = [2, 0, 3]
values = [5.0, 2.0, 7.0]
```
Notice that `col_idx` is sorted within each row, not globally across all rows.

### 4.6 Operations
- `get(i, j)` returns the value at a coordinate, or `0` if no stored entry exists.
- `row_sum(i)` sums the stored values in row `i`.
- `matvec(x)` requires `len(x) == n_cols` and returns a vector of length `n_rows`.
- `transpose()` returns a **new CSR matrix** with shape `(n_cols, n_rows)`.
- Core operations must not convert the sparse matrix into a dense matrix.
- Dense conversion is allowed only for small display/reference/testing use, not as the core algorithm.

### 4.7 Exception contract
| Situation | Expected exception |
|---|---|
| Invalid dimensions | `ValueError` |
| Malformed COO entry (not exactly 3 fields) | `ValueError` |
| COO row/column is fractional or non-finite | `ValueError` |
| COO coordinate is an integer but out of bounds | `IndexError` |
| Invalid/non-finite value | `ValueError` |
| Duplicate sum overflows to infinity | `ValueError` |
| Invalid CSR invariant | `ValueError` |
| Wrong `matvec` vector length | `ValueError` |
| Invalid matrix access index | `IndexError` |

Important distinction:
- `1.0` is mathematically integral but may be rejected as a non-integer type depending on the exact API contract.
- The conventions previously established distinguish COO conversion from CSR access:
  - `get()` / `row_sum()` require actual integer indices; `1.0` is rejected with `IndexError`.
  - COO conversion may accept integral floats such as `2.0` if `_to_index()` is designed to accept integer-valued numeric input. Verify the current conventions/code carefully before stating this as a requirement. The key agreed exception distinction is fractional/non-finite COO index → `ValueError`, integer coordinate out of bounds → `IndexError`.
- Boolean values must not accidentally pass as integers (`bool` is a subclass of `int` in Python).

### 4.8 Numeric storage and memory
- `values`: `float64`
- `col_idx`: `int64`
- `row_ptr`: `int64`
- Theoretical CSR array memory (assuming these dtypes):
  `16 * nnz + 8 * (n_rows + 1)` bytes.
- Dense float64 memory:
  `8 * n_rows * n_cols` bytes.
- Distinguish array payload memory from Python object overhead, temporary arrays, and actual runtime memory.

---

## 5. Important execution flow: raw input → COO → CSR → operations

The new chat should teach this flow clearly and repeatedly use it to orient code review.

```text
External input (CSV / text / GUI / Python data)
        |
        v
TV3 parser / input integration
        |
        v
COO entries: [(row, col, value), ...]
  - may be unsorted
  - duplicates allowed
  - explicit zeros allowed
  - original entry order preserved
        |
        v
TV4 conversion validation
  - validate dimensions
  - validate entry shape
  - validate row/col types and bounds
  - validate finite numeric values
        |
        v
Canonicalize COO entries
  - sort/group by row then column
  - preserve duplicate order when required
  - aggregate duplicates
  - reject non-finite aggregate
  - remove zero aggregates
        |
        v
Build CSR arrays
  - values
  - col_idx
  - row_ptr
        |
        v
CSR object / invariants
        |
        +------> get(i, j)
        +------> row_sum(i)
        +------> matvec(x)      [TV5]
        +------> transpose()   [TV5]
        |
        v
TV2 tests / benchmarks; TV1 GUI and visualization
```

### Key conceptual explanation
COO is convenient for input because each entry explicitly states its row and column. CSR is efficient for row-oriented operations because `row_ptr` tells us where each row's entries begin and end in the flat `values` and `col_idx` arrays.

For row `i`:
```python
start = row_ptr[i]
end = row_ptr[i + 1]
```
Its nonzero entries are:
```python
values[start:end]
col_idx[start:end]
```
If `row_ptr[i] == row_ptr[i + 1]`, row `i` is empty.

### CSR construction intuition
For an `m × n` matrix:
- `row_ptr` has `m + 1` elements.
- Each row occupies a contiguous segment in `values` and `col_idx`.
- `row_ptr[i]` is the start offset for row `i`.
- `row_ptr[i+1]` is the end offset for row `i`.
- The final pointer equals `nnz`.

A useful small example for explaining prefix sums:
Suppose the number of retained nonzeros in rows is:
```python
row_counts = [2, 0, 3, 1]
```
Then:
```python
row_ptr = [0, 2, 2, 5, 6]
```
This is the prefix-sum/cumulative-count idea. The actual conversion code may construct `row_ptr` using a different but equivalent method; explain the exact implementation rather than assuming this approach.

---

## 6. Stabilization workflow and current branch state

The user has chosen to stabilize the current Week 1 code rather than start another team-wide revision cycle.

### Agreed workflow
1. Create a stabilization branch.
2. Create a backup/snapshot commit.
3. Review in dependency order.
4. Classify findings P0/P1/P2.
5. Fix directly on the stabilization branch, not silently on members' feature branches.
6. Use separate commits per issue.
7. Review tests after code stabilization.
8. Update Change Log and Technical Decision Log.
9. Brief team, merge, and freeze baseline.

### Dependency review order
1. Conventions/API contracts.
2. TV3 input/COO.
3. TV4 CSR core and conversion.
4. TV5 operations.
5. TV2 tests.
6. TV1 GUI.

### User's Git snapshot (reported previously)
```text
## week1-stabilization
c2997e8 (HEAD -> week1-stabilization)
chore: snapshot pre-stabilization state
```
Working tree was reported clean at that point. This is historical context; ask for current `git status` only if the next action requires knowing the live repository state. Do not assume the current local checkout is accessible.

---

## 7. Current conversation progress

### Already discussed
- The user asked to explain `MATRIX_CONVENTIONS.md` before reviewing code.
- The previous chat walked through the conventions in Vietnamese:
  - dimensions and empty matrices,
  - zero-based indexing,
  - COO input behavior,
  - duplicate handling,
  - zero removal,
  - CSR arrays and invariants,
  - operation contracts,
  - exception behavior,
  - sparse-only core requirement.
- The user then asked whether `coo_parse()` belongs to TV3.
- Agreed interpretation:
  - A parser that reads external input and turns it into COO tuples belongs to TV3.
  - Conversion-specific `_parse_entries()` can belong to TV4 if it validates/normalizes COO input for conversion.
  - Determine responsibility by actual behavior, not name.
- The user then asked for a review of `conversion.py`, explicitly requesting:
  - Focus mainly on TV4's assigned work.
  - If code includes another member's function/helper implemented directly rather than a placeholder/mock, it can be ignored as an ownership issue.
  - Do not flag a useful local implementation merely because it overlaps with another member's area.

### Most recent file retrieval
The Library contains multiple project archives. The most recently listed archive is:
- `sparse-matrix-engine.zip`
- Library path `/sparse-matrix-engine.zip`
- file ID `file_00000000c84882099318c9a0921d72ae`
- size 227,627 bytes.

It was successfully materialized to:
```text
/mnt/data/sparse-matrix-engine.zip
```
The last chat stopped immediately after materialization. **The archive has not yet been extracted or `conversion.py` re-opened in that chat turn.** Therefore, do not claim the actual `conversion.py` review has been completed.

There are other similarly named archives in the Library. Prefer the 227 KB archive above unless the user provides a newer ZIP or asks to review a different version. Check timestamps/content if uncertain.

### Prior unverified observations from an older review
A previous assistant had suggested:
- Possible exception mismatch in `conversion.py`: `_to_index()` may raise `IndexError` for fractional/non-finite COO indices, whereas conventions expect `ValueError`; integer out-of-bounds coordinate should remain `IndexError`.
- Possible conflict in `tests/test_cases.md`.
- Possible direct CSR constructor boolean-coercion issue.
- Possible NumPy read-only array mutability issue.
These are **not yet verified against the latest 227 KB archive**. Re-open the current source before repeating any of them as findings.

---

## 8. Immediate next task: review `src/core/conversion.py`

### First actions for the new chat
1. Confirm the current source archive exists at `/mnt/data/sparse-matrix-engine.zip`. If not, locate the Library file using Files tools and materialize it.
2. Inspect ZIP contents:
   ```bash
   unzip -l /mnt/data/sparse-matrix-engine.zip
   ```
3. Extract/read:
   ```bash
   unzip -p /mnt/data/sparse-matrix-engine.zip <archive-root>/src/core/conversion.py
   ```
   Determine the actual archive root first; do not guess its prefix.
4. Also inspect `MATRIX_CONVENTIONS.md` from the same archive if there is any version discrepancy.
5. Read nearby imports and called helpers only as needed:
   - `src/core/_validation.py`
   - `src/core/csr.py`
   - any local helper modules imported by `conversion.py`.
6. Do not run or review the full test suite yet unless a specific behavior needs a minimal confirmation. The user prefers code/function understanding first and tests later.

### Scope of TV4 conversion review
Focus on the actual conversion behavior:
- Entry parsing/shape validation (`_parse_entries()` or equivalent).
- COO coordinate conversion (`_to_index()` or equivalent).
- Numeric value conversion and finite checks.
- Bounds validation.
- Sorting strategy and whether it is stable.
- Duplicate coordinate grouping and summation order.
- Handling explicit zero entries.
- Handling duplicates that sum to zero.
- Handling duplicate sum overflow/non-finite aggregate.
- Building `row_ptr`, `col_idx`, and `values`.
- Dtypes and returned array shapes.
- Empty matrix and empty-row behavior.
- Whether the result satisfies CSR invariants.
- Complexity and memory use based on the actual algorithm.

### What not to over-focus on
- TV3's CSV/file parser details unless they affect the COO contract.
- TV5's `matvec` and `transpose`.
- TV2 test design/benchmarking at this stage.
- TV1 GUI.
- Ownership objections about locally implemented helpers, if those helpers are needed and correct.

### Expected review output
For each function:
1. **Role in the pipeline** — where it sits between raw COO and CSR.
2. **Input/output** — types and semantics.
3. **Line-by-line execution flow** — explain intermediate state.
4. **Concrete walkthrough** — use a small COO example with unsorted entries, duplicates, an empty row, and an explicit zero.
5. **Contract mapping** — say which convention each part satisfies.
6. **Findings** — only verified issues, with severity and exact function/line reference if possible.
7. **Complexity** — derive from implementation, not generic textbook assumptions.
8. **Learning checkpoint** — ask one targeted question only when it helps check the user's understanding.

Do not immediately rewrite the module. First explain what it currently does and identify verified issues. Then discuss the smallest appropriate fixes.

---

## 9. Useful concrete walkthrough example

Use this example when teaching conversion:
```python
n_rows = 4
n_cols = 5

coo = [
    (2, 3, 7.0),
    (0, 1, 2.0),
    (2, 3, -2.0),
    (0, 4, 0.0),
    (3, 0, 5.0),
    (0, 1, 4.0),
]
```

Interpretation:
- Input is unsorted.
- `(2, 3)` appears twice and should aggregate to `5.0`.
- `(0, 4)` is an explicit zero and should not be stored.
- `(0, 1)` appears twice and should aggregate to `6.0`.
- Row 1 is empty.

Canonical retained coordinates:
```python
[
    (0, 1, 6.0),
    (2, 3, 5.0),
    (3, 0, 5.0),
]
```

Expected CSR:
```python
row_ptr = [0, 1, 1, 2, 3]
col_idx = [1, 3, 0]
values  = [6.0, 5.0, 5.0]
```
This demonstrates:
- sorting by row and column,
- duplicate aggregation,
- explicit-zero removal,
- empty row representation,
- `row_ptr` as row boundary offsets,
- column indices sorted within each row.

Another duplicate cancellation case:
```python
coo = [(0, 2, 3.0), (0, 2, -3.0)]
```
The aggregate is zero, so no entry remains for that coordinate.

---

## 10. Operations the user owns (later review)

TV5 implements `matvec(x)` and `transpose()` on the canonical CSR class. The user previously wanted to review TV4's CSR core first because their two operations depend on it.

### `matvec(x)` conceptual flow
For each row `i`:
```python
start = row_ptr[i]
end = row_ptr[i + 1]
result[i] = sum(values[p] * x[col_idx[p]] for p in range(start, end))
```
- Does not densify.
- Each stored nonzero is processed once, plus per-row overhead.
- Core traversal complexity is `O(n_rows + nnz)`.
- Validate vector length equals `n_cols`.
- Be careful about vector type, dimensionality, finite values, and output dtype according to API contract.

### `transpose()` conceptual flow
A common efficient CSR transpose uses:
1. Count entries per original column (these become rows in the transpose).
2. Prefix sum counts into transposed `row_ptr`.
3. Scatter original entries into the correct transposed positions.
4. Construct a new CSR with shape `(n_cols, n_rows)`.

Expected complexity for counting/prefix/scatter:
- Time: `O(n_rows + n_cols + nnz)`.
- Auxiliary storage generally `O(n_cols)` beyond output arrays.
- Output arrays themselves require `O(nnz + n_cols)`.

Do not assume the implementation uses this exact algorithm until source is inspected.

---

## 11. Project experimental scope

Benchmarks should be realistic and demonstrate DSA concepts:
- Uniform row occupancy.
- Power-law/skewed row occupancy.
- Approximate scales: 10K, 100K, 1M NNZ where hardware permits.
- Compare:
  - Linear vs binary search for `get`.
  - COO vs CSR matvec.
  - Sparse vs dense storage/performance/conversion.
- TV2 owns benchmark methodology.
- User's priority is correctness and clear algorithm explanation before performance claims.

---

## 12. General guidance for the next assistant

- Continue from the immediate task: **inspect and explain the current `conversion.py` from the materialized archive**.
- Do not restart the entire project explanation unless the user asks.
- Do not ask the user to repeat team roles, project conventions, or the review preference described above.
- Do not assume the older code-review findings are correct; verify against the latest archive.
- Do not edit source files unless the user explicitly asks.
- Keep the review educational: explain how data changes at every stage, especially how `row_ptr` is built.
- At the end of the conversion review, summarize verified findings and ask whether to proceed to the next module or fix a particular issue.
