
"""Sparse Matrix Computation Engine - GUI (Week 2)."""

from __future__ import annotations

import math
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# Cho phép chạy trực tiếp: python src/gui/app.py
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.io.reader import read_coo
from src.core import CSRMatrix
from src.gui.heatmap import draw_heatmap


OPERATIONS = ("get", "row_sum", "matvec", "transpose")

PARAMS_FOR_OP = {
    "get": ("i", "j"),
    "row_sum": ("i",),
    "matvec": ("x",),
    "transpose": (),
}

OP_HINT = {
    "get": "Lấy phần tử A[i][j] (0 nếu không được lưu).",
    "row_sum": "Tính tổng các phần tử của hàng i.",
    "matvec": "Nhân ma trận với vector x (độ dài = số cột).",
    "transpose": "Tạo ma trận chuyển vị Aᵀ.",
}

MAX_PLOT_POINTS = 5000


class SparseMatrixApp(tk.Tk):

    def __init__(self):
        super().__init__()

        self.title("Sparse Matrix Computation Engine - Week 2")
        self.geometry("1020x640")
        self.minsize(900, 580)

        # Trạng thái dữ liệu
        self.input_matrix = None
        self.operation_result = None

        self.file_var = tk.StringVar(value="Chưa chọn file")
        self.op_var = tk.StringVar(value="get")
        self.i_var = tk.StringVar()
        self.j_var = tk.StringVar()
        self.x_var = tk.StringVar()
        self.hint_var = tk.StringVar()
        self.status_var = tk.StringVar()

        self._build_layout()
        self._on_op_change()

        self._set_status("Vui lòng chọn file CSV để bắt đầu.")

    # ----------------------------------------------------------
    # Giao diện
    # ----------------------------------------------------------

    def _build_layout(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=10)
        left.grid(row=0, column=0, sticky="ns")

        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        self._build_file_section(left)
        self._build_operation_section(left)
        self._build_params_section(left)
        self._build_result_section(left)
        self._build_heatmap_section(right)

        ttk.Label(
            self,
            textvariable=self.status_var,
            relief="sunken",
            anchor="w",
            padding=(8, 3),
        ).grid(row=1, column=0, columnspan=2, sticky="ew")

    def _build_file_section(self, parent):
        box = ttk.LabelFrame(parent, text="1. Matrix file", padding=8)
        box.pack(fill="x", pady=(0, 8))

        ttk.Entry(
            box,
            textvariable=self.file_var,
            state="readonly",
            width=42,
        ).grid(row=0, column=0, sticky="ew")

        ttk.Button(
            box,
            text="Browse...",
            command=self._browse_file,
        ).grid(row=1, column=0, sticky="w", pady=(6, 0))

        box.columnconfigure(0, weight=1)

    def _build_operation_section(self, parent):
        box = ttk.LabelFrame(parent, text="2. Operation", padding=8)
        box.pack(fill="x", pady=(0, 8))

        combo = ttk.Combobox(
            box,
            textvariable=self.op_var,
            values=OPERATIONS,
            state="readonly",
            width=20,
        )
        combo.pack(anchor="w")
        combo.bind(
            "<<ComboboxSelected>>",
            lambda _event: self._on_op_change(),
        )

        ttk.Label(
            box,
            textvariable=self.hint_var,
            foreground="#555",
            wraplength=330,
            justify="left",
        ).pack(anchor="w", pady=(6, 0))

    def _build_params_section(self, parent):
        box = ttk.LabelFrame(parent, text="3. Tham số", padding=8)
        box.pack(fill="x", pady=(0, 8))

        self.param_rows = {}

        for row, (key, label, var) in enumerate((
            ("i", "i (hàng):", self.i_var),
            ("j", "j (cột):", self.j_var),
            ("x", "x (vector):", self.x_var),
        )):
            lbl = ttk.Label(box, text=label)
            ent = ttk.Entry(box, textvariable=var, width=26)

            ent.bind("<Return>", lambda _event: self._run())

            lbl.grid(row=row, column=0, sticky="w", pady=2)
            ent.grid(
                row=row,
                column=1,
                sticky="ew",
                pady=2,
                padx=(6, 0),
            )

            self.param_rows[key] = (lbl, ent)

        self.no_param_label = ttk.Label(
            box,
            text="Operation này không cần tham số.",
        )
        self.no_param_label.grid(
            row=3,
            column=0,
            columnspan=2,
            sticky="w",
        )

        box.columnconfigure(1, weight=1)

        btns = ttk.Frame(box)
        btns.grid(
            row=4,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(8, 0),
        )

        ttk.Button(
            btns,
            text="Run",
            command=self._run,
        ).pack(side="left")

        ttk.Button(
            btns,
            text="Reset",
            command=self._reset,
        ).pack(side="left", padx=6)

    def _build_result_section(self, parent):
        box = ttk.LabelFrame(parent, text="4. Kết quả", padding=8)
        box.pack(fill="both", expand=True)

        self.result_text = tk.Text(
            box,
            height=9,
            width=44,
            wrap="word",
            font=("Courier", 10),
            state="disabled",
        )
        self.result_text.pack(fill="both", expand=True)

        self.result_text.tag_configure(
            "ok",
            foreground="#1b5e20",
        )
        self.result_text.tag_configure(
            "error",
            foreground="#b71c1c",
        )

    def _build_heatmap_section(self, parent):
        self.figure = Figure(figsize=(5.6, 4.4), dpi=100)

        self.canvas = FigureCanvasTkAgg(
            self.figure,
            master=parent,
        )
        self.canvas.get_tk_widget().grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        self.info_label = ttk.Label(
            parent,
            justify="left",
            font=("Courier", 9),
        )
        self.info_label.grid(
            row=1,
            column=0,
            sticky="w",
            pady=(6, 0),
        )

    # ----------------------------------------------------------
    # Tham số operation
    # ----------------------------------------------------------

    def _on_op_change(self):
        op = self.op_var.get()

        self.hint_var.set(OP_HINT[op])
        needed = PARAMS_FOR_OP[op]

        for key, (lbl, ent) in self.param_rows.items():
            if key in needed:
                lbl.grid()
                ent.grid()
            else:
                lbl.grid_remove()
                ent.grid_remove()

        if needed:
            self.no_param_label.grid_remove()
        else:
            self.no_param_label.grid()

    # ----------------------------------------------------------
    # Đọc file CSV
    # ----------------------------------------------------------

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Chọn file ma trận",
            filetypes=[
                ("CSV files", "*.csv"),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        try:
            coo = read_coo(path)

            matrix = CSRMatrix.from_coo(
                coo.n_rows,
                coo.n_cols,
                coo.entries,
            )

        except (ValueError, IndexError, OSError) as exc:
            messagebox.showerror("Load error", str(exc))
            self._set_status("Không thể đọc file.")
            return

        # Chỉ cập nhật khi đọc và tạo CSR thành công
        self.input_matrix = matrix
        self.operation_result = None

        self.file_var.set(path)
        self._write_result("", "ok")

        self._show_matrix(matrix, title="Input matrix A")
        self._set_status("Matrix loaded successfully.")

    # ----------------------------------------------------------
    # Chạy operation
    # ----------------------------------------------------------

    def _run(self):
        if self.input_matrix is None:
            self._write_result(
                "Please load a CSV matrix first.",
                "error",
            )
            self._set_status("Chưa có ma trận đầu vào.")
            return

        op = self.op_var.get()
        matrix = self.input_matrix

        # Xóa kết quả cũ trước khi chạy phép toán mới
        self.operation_result = None
        self._write_result("", "ok")
        self._show_matrix(matrix, title="Input matrix A")

        try:
            if op == "get":
                i = int(self.i_var.get())
                j = int(self.j_var.get())

                result = matrix.get(i, j)

                self._write_result(
                    f"A[{i}][{j}] = {result}",
                    "ok",
                )

                self._show_matrix(
                    matrix,
                    title="Input matrix A",
                    highlight_cells=[(i, j)],
                )

            elif op == "row_sum":
                i = int(self.i_var.get())

                result = matrix.row_sum(i)

                self._write_result(
                    f"Sum of row {i} = {result}",
                    "ok",
                )

                self._show_matrix(
                    matrix,
                    title="Input matrix A",
                    highlight_row=i,
                )

            elif op == "matvec":
                x = self._parse_vector(self.x_var.get())

                result = matrix.matvec(x)

                self._write_result(
                    f"A × x = {result.tolist()}",
                    "ok",
                )

            elif op == "transpose":
                result = matrix.transpose()

                self.operation_result = result

                self._write_result(
                    f"Transpose Aᵀ\n"
                    f"Shape: {result.shape}\n"
                    f"NNZ: {result.nnz}\n"
                    f"row_ptr: {result.row_ptr}\n"
                    f"col_idx: {result.col_idx}\n"
                    f"values: {result.values}",
                    "ok",
                )

                self._show_matrix(
                    result,
                    title="Transpose matrix Aᵀ",
                )

            self._set_status(f"Operation {op} completed.")

        except (ValueError, IndexError, TypeError) as exc:
            self.operation_result = None
            self._write_result(
                f"{type(exc).__name__}: {exc}",
                "error",
            )
            self._show_matrix(matrix, title="Input matrix A")
            self._set_status(f"Error while running {op}.")

    @staticmethod
    def _parse_vector(text):
        parts = text.replace(",", " ").split()

        if not parts:
            raise ValueError("Please enter vector x.")

        vector = [float(value) for value in parts]

        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Vector values must be finite numbers.")

        return vector

    # ----------------------------------------------------------
    # Reset
    # ----------------------------------------------------------

    def _reset(self):
        self.op_var.set("get")
        self.i_var.set("")
        self.j_var.set("")
        self.x_var.set("")

        self.operation_result = None

        self._on_op_change()
        self._write_result("", "ok")

        if self.input_matrix is not None:
            self._show_matrix(
                self.input_matrix,
                title="Input matrix A",
            )
            self._set_status("Reset completed. Input matrix kept.")
        else:
            self._clear_display()
            self._set_status("Reset completed. Please load a CSV.")

    # ----------------------------------------------------------
    # Hiển thị
    # ----------------------------------------------------------

    def _write_result(self, text, tag):
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", text, tag)
        self.result_text.configure(state="disabled")

    def _show_matrix(
        self,
        matrix,
        title="",
        highlight_cells=(),
        highlight_row=None,
    ):
        draw_heatmap(
            self.figure,
            matrix,
            title=title,
            highlight_cells=highlight_cells,
            highlight_row=highlight_row,
            max_points=MAX_PLOT_POINTS,
        )

        self.canvas.draw_idle()

        n_rows, n_cols = matrix.shape
        total_cells = n_rows * n_cols

        density = (
            matrix.nnz / total_cells * 100
            if total_cells > 0
            else 0
        )

        storage_bytes = (
            matrix.row_ptr.nbytes
            + matrix.col_idx.nbytes
            + matrix.values.nbytes
        )

        if matrix.nnz > MAX_PLOT_POINTS:
            plot_status = "Disabled"
            plotted_points = 0
        else:
            plot_status = "Complete"
            plotted_points = matrix.nnz

        self.info_label.configure(
            text=(
                f"Shape = {matrix.shape}   NNZ = {matrix.nnz}\n"
                f"Density = {density:.4f}%\n"
                f"CSR storage = {storage_bytes:,} bytes\n"
                f"Visualization = {plot_status} "
                f"({plotted_points}/{matrix.nnz} points)\n"
                f"row_ptr = {matrix.row_ptr}\n"
                f"col_idx = {matrix.col_idx}\n"
                f"values = {matrix.values}"
            )
        )

    def _clear_display(self):
        self.figure.clear()
        self.canvas.draw_idle()
        self.info_label.configure(text="No matrix loaded.")

    def _set_status(self, text):
        self.status_var.set(text)


def main():
    SparseMatrixApp().mainloop()


if __name__ == "__main__":
    main()
