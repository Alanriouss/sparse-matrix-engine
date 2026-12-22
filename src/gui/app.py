"""Tkinter workbench for the real Sparse Matrix Computation Engine."""

from __future__ import annotations

import math
import tempfile
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.core import CSRMatrix
from src.gui.heatmap import draw_heatmap
from src.gui.state import MatrixState
from src.io.reader import read_coo


OPERATIONS = ("get", "row_sum", "matvec", "transpose")
PARAMS_FOR_OP = {
    "get": ("i", "j"),
    "row_sum": ("i",),
    "matvec": ("x",),
    "transpose": (),
}
OP_HINT = {
    "get": "Get A[i, j]. A valid but unstored position returns 0.",
    "row_sum": "Calculate the sum of row i.",
    "matvec": "Calculate A × x. Vector length must equal the number of columns.",
    "transpose": "Create a new CSR matrix Aᵀ; the input matrix A stays unchanged.",
}

MAX_PLOT_POINTS = 5000
MAX_ANNOTATIONS = 100
PREVIEW_HEAD = 3
PREVIEW_TAIL = 3


def format_array_preview(array, head=PREVIEW_HEAD, tail=PREVIEW_TAIL):
    """Format only the first/last few values; never stringify the full array."""
    length = len(array)
    if length <= head + tail:
        indices = list(range(length))
        show_gap = False
    else:
        indices = list(range(head)) + list(range(length - tail, length))
        show_gap = True

    def format_value(value):
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float):
            return f"{value:g}"
        return str(value)

    values = [format_value(array[index]) for index in indices]
    if show_gap:
        values.insert(head, "...")
    return "[" + ", ".join(values) + "]"


class SparseMatrixApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sparse Matrix Computation Engine — GUI Workbench")
        self.geometry("1280x820")
        self.minsize(1080, 700)

        self.state = MatrixState()
        self.file_var = tk.StringVar(value="No matrix loaded")
        self.op_var = tk.StringVar(value="get")
        self.i_var = tk.StringVar()
        self.j_var = tk.StringVar()
        self.x_var = tk.StringVar()
        self.hint_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Load a CSV file or enter COO data to begin.")

        self._build_layout()
        self._on_op_change()
        self._clear_display()

    @property
    def input_matrix(self):
        return self.state.input_matrix

    @property
    def operation_result(self):
        return self.state.operation_result

    def _build_layout(self):
        self.columnconfigure(0, weight=0, minsize=420)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=10)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=1)

        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=2)

        self._build_inputs(left)
        self._build_operation(left)
        self._build_result(left)
        self._build_map(right)
        self._build_evidence(right)

        ttk.Label(
            self,
            textvariable=self.status_var,
            relief="sunken",
            anchor="w",
            padding=(8, 4),
        ).grid(row=1, column=0, columnspan=2, sticky="ew")

    def _build_inputs(self, parent):
        box = ttk.LabelFrame(parent, text="1. Inputs", padding=8)
        box.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        box.columnconfigure(0, weight=1)

        ttk.Label(box, text="CSV file (0-based COO format)").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Entry(box, textvariable=self.file_var, state="readonly").grid(
            row=1, column=0, sticky="ew", pady=(3, 5)
        )
        ttk.Button(box, text="Browse CSV...", command=self._browse_file).grid(
            row=2, column=0, sticky="w"
        )

        ttk.Separator(box).grid(row=3, column=0, sticky="ew", pady=8)
        ttk.Label(
            box,
            text="COO text editor — header: n_rows,n_cols; then row,col,value per line",
            wraplength=380,
        ).grid(row=4, column=0, sticky="w")
        self.coo_text = tk.Text(box, height=7, width=45, wrap="none", font=("Courier", 9))
        self.coo_text.grid(row=5, column=0, sticky="ew", pady=(4, 5))
        ttk.Button(
            box,
            text="Load COO text",
            command=self._load_coo_text,
        ).grid(row=6, column=0, sticky="w")

    def _build_operation(self, parent):
        box = ttk.LabelFrame(parent, text="2. Operation", padding=8)
        box.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        box.columnconfigure(1, weight=1)

        ttk.Combobox(
            box,
            textvariable=self.op_var,
            values=OPERATIONS,
            state="readonly",
            width=18,
        ).grid(row=0, column=0, columnspan=2, sticky="w")
        self.op_var.trace_add("write", lambda *_args: self._on_op_change())
        ttk.Label(box, textvariable=self.hint_var, wraplength=380).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(5, 7)
        )

        self.param_rows = {}
        for row, (key, label, variable) in enumerate((
            ("i", "Row i:", self.i_var),
            ("j", "Column j:", self.j_var),
            ("x", "Vector x:", self.x_var),
        ), start=2):
            lbl = ttk.Label(box, text=label)
            entry = ttk.Entry(box, textvariable=variable)
            entry.bind("<Return>", lambda _event: self._run())
            lbl.grid(row=row, column=0, sticky="w", pady=2)
            entry.grid(row=row, column=1, sticky="ew", pady=2)
            self.param_rows[key] = (lbl, entry)

        buttons = ttk.Frame(box)
        buttons.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        ttk.Button(buttons, text="Run", command=self._run).pack(side="left")
        ttk.Button(buttons, text="Reset", command=self._reset).pack(side="left", padx=6)

    def _build_result(self, parent):
        box = ttk.LabelFrame(parent, text="3. Operation Result", padding=8)
        box.grid(row=2, column=0, sticky="nsew")
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.result_text = tk.Text(
            box, height=12, width=46, wrap="word", font=("Courier", 9), state="disabled"
        )
        self.result_text.grid(row=0, column=0, sticky="nsew")
        self.result_text.tag_configure("ok", foreground="#1b5e20")
        self.result_text.tag_configure("error", foreground="#b71c1c")

    def _build_map(self, parent):
        box = ttk.LabelFrame(parent, text="4. Nonzero Map", padding=6)
        box.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.figure = Figure(figsize=(7, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=box)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

    def _build_evidence(self, parent):
        box = ttk.LabelFrame(parent, text="5. Visible Evidence", padding=8)
        box.grid(row=1, column=0, sticky="nsew")
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.evidence_text = tk.Text(
            box, height=13, wrap="none", font=("Courier", 9), state="disabled"
        )
        self.evidence_text.grid(row=0, column=0, sticky="nsew")

    def _on_op_change(self):
        op = self.op_var.get()
        if op not in PARAMS_FOR_OP:
            return
        self.hint_var.set(OP_HINT[op])
        needed = PARAMS_FOR_OP[op]
        for key, (label, entry) in self.param_rows.items():
            if key in needed:
                label.grid()
                entry.grid()
            else:
                label.grid_remove()
                entry.grid_remove()

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Select a sparse matrix CSV",
            filetypes=(("CSV files", "*.csv"),),
        )
        if not path:
            return
        try:
            matrix = self._read_csv_matrix(path)
        except UnicodeDecodeError as exc:
            self._show_load_error(exc)
            return
        except (OSError, ValueError, IndexError) as exc:
            self._show_load_error(exc)
            return
        self._accept_loaded_matrix(matrix, path)

    @staticmethod
    def _read_csv_matrix(path):
        coo = read_coo(path)
        return CSRMatrix.from_coo(coo.n_rows, coo.n_cols, coo.entries)

    def _load_coo_text(self):
        content = self.coo_text.get("1.0", "end-1c").strip()
        if not content:
            self._show_load_error(ValueError("Enter COO data before loading."))
            return

        try:
            # Reuse the official CSV parser and the same COO -> CSR pipeline;
            # the GUI does not implement a second parser.
            with tempfile.TemporaryDirectory(prefix="sparse_matrix_gui_") as temp_dir:
                temp_path = Path(temp_dir) / "coo_input.csv"
                temp_path.write_text(content + "\n", encoding="utf-8")
                matrix = self._read_csv_matrix(temp_path)
        except UnicodeDecodeError as exc:
            self._show_load_error(exc)
            return
        except (OSError, ValueError, IndexError) as exc:
            self._show_load_error(exc)
            return

        self._accept_loaded_matrix(matrix, "COO text input")

    def _accept_loaded_matrix(self, matrix, source):
        self.state.load_success(matrix)
        self.i_var.set("")
        self.j_var.set("")
        self.x_var.set("")
        self.file_var.set(source)
        self._write_result("Matrix loaded successfully.", "ok")
        self._show_matrix(self.state.input_matrix, "Input matrix A")
        self._set_status("Matrix loaded. Previous operation result and highlights were cleared.")

    def _show_load_error(self, error):
        # Keep the previous matrix, result and visualization intact on load failure.
        self._set_status(f"Load failed: {type(error).__name__}: {error}")

    def _run(self):
        matrix = self.state.input_matrix
        if matrix is None:
            self._write_result("Load a CSV file or valid COO text before running an operation.", "error")
            self._set_status("No input matrix is loaded.")
            return

        op = self.op_var.get()
        self.state.begin_operation()
        self._write_result("Running...", "ok")
        self._set_status(f"Running {op}...")
        started = time.perf_counter()
        highlight_cells = ()
        highlight_row = None

        try:
            if op == "get":
                i = int(self.i_var.get())
                j = int(self.j_var.get())
                result = matrix.get(i, j)
                output = f"A[{i}, {j}] = {result:g}"
                highlight_cells = ((i, j),)
            elif op == "row_sum":
                i = int(self.i_var.get())
                result = matrix.row_sum(i)
                output = f"Sum of row {i} = {result:g}"
                highlight_row = i
            elif op == "matvec":
                vector = self._parse_vector(self.x_var.get())
                result = matrix.matvec(vector)
                output = f"A × x = {format_array_preview(result)}\nTotal result elements: {len(result):,}"
            elif op == "transpose":
                result = matrix.transpose()
                output = (
                    "Transpose Aᵀ completed.\n"
                    f"Shape: {result.shape}\n"
                    f"NNZ: {result.nnz:,}\n"
                    "CSR arrays are previewed in Visible Evidence."
                )
            else:
                raise ValueError(f"Unsupported operation: {op}")

            elapsed = time.perf_counter() - started
            self.state.complete_operation(result)
            displayed = self.state.displayed_matrix
            title = "Transpose matrix Aᵀ" if op == "transpose" else "Input matrix A"
            self._show_matrix(
                displayed,
                title,
                highlight_cells=highlight_cells,
                highlight_row=highlight_row,
                operation_time=elapsed,
                operation_name=op,
            )
            self._write_result(f"{output}\nExecution time: {elapsed:.6f} s", "ok")
            self._set_status(f"Operation {op} completed in {elapsed:.6f} s.")

        except (ValueError, IndexError, TypeError) as exc:
            elapsed = time.perf_counter() - started
            # begin_operation() already cleared the old result; failed results
            # are never stored and the original input is shown again.
            self.state.begin_operation()
            self._show_matrix(
                self.state.input_matrix,
                "Input matrix A",
                operation_time=elapsed,
                operation_name=op,
            )
            self._write_result(f"{type(exc).__name__}: {exc}\nOperation failed after {elapsed:.6f} s.", "error")
            self._set_status(f"Operation {op} failed: {exc}")

    @staticmethod
    def _parse_vector(text):
        normalized = text.replace(",", " ").replace(";", " ")
        parts = normalized.split()
        if not parts:
            raise ValueError("Please enter vector x.")
        vector = [float(value) for value in parts]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Vector values must be finite numbers.")
        return vector

    def _reset(self):
        self.op_var.set("get")
        self.i_var.set("")
        self.j_var.set("")
        self.x_var.set("")
        self.state.reset()
        self._on_op_change()
        self._write_result("", "ok")
        if self.state.input_matrix is None:
            self._clear_display()
            self._set_status("Reset completed. Load a matrix to begin.")
        else:
            self._show_matrix(self.state.input_matrix, "Input matrix A")
            self._set_status("Reset completed. Input matrix A was preserved.")

    def _show_matrix(
        self,
        matrix,
        title,
        highlight_cells=(),
        highlight_row=None,
        operation_time=None,
        operation_name=None,
    ):
        map_info = draw_heatmap(
            self.figure,
            matrix,
            title=title,
            highlight_cells=highlight_cells,
            highlight_row=highlight_row,
            max_points=MAX_PLOT_POINTS,
            max_annotations=MAX_ANNOTATIONS,
        )
        self.canvas.draw_idle()

        n_rows, n_cols = matrix.shape
        total_cells = n_rows * n_cols
        density = matrix.nnz / total_cells * 100 if total_cells else 0.0
        csr_bytes = matrix.row_ptr.nbytes + matrix.col_idx.nbytes + matrix.values.nbytes
        dense_bytes = 8 * n_rows * n_cols

        lines = [
            f"Displayed matrix: {title}",
            f"Dimensions: {n_rows} x {n_cols}",
            f"NNZ: {matrix.nnz:,}",
            f"Density: {density:.6f}%",
            f"CSR array storage: {csr_bytes:,} bytes",
            f"Dense theoretical storage (float64): {dense_bytes:,} bytes",
            (
                f"Nonzero Map: {map_info['status']} | "
                f"plotted {map_info['plotted_points']:,}/{matrix.nnz:,} points | "
                f"annotated {map_info['annotated_points']:,}"
            ),
            "CSR array preview (first/last values):",
            f"row_ptr ({len(matrix.row_ptr):,} elements): {format_array_preview(matrix.row_ptr)}",
            f"col_idx ({len(matrix.col_idx):,} elements): {format_array_preview(matrix.col_idx)}",
            f"values ({len(matrix.values):,} elements): {format_array_preview(matrix.values)}",
            "Peak process RSS: not supplied (awaiting TV4 measurement).",
        ]
        if operation_name is not None and operation_time is not None:
            lines.append(f"Last operation time ({operation_name}): {operation_time:.6f} s")
        self._write_evidence("\n".join(lines))

    def _clear_display(self):
        self.figure.clear()
        self.canvas.draw_idle()
        self._write_evidence("No matrix loaded.\nLoad a CSV file or enter COO text.")

    def _write_result(self, content, tag):
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", content, tag)
        self.result_text.configure(state="disabled")

    def _write_evidence(self, content):
        self.evidence_text.configure(state="normal")
        self.evidence_text.delete("1.0", "end")
        self.evidence_text.insert("1.0", content)
        self.evidence_text.configure(state="disabled")

    def _set_status(self, content):
        self.status_var.set(content)


def main():
    SparseMatrixApp().mainloop()


if __name__ == "__main__":
    main()
