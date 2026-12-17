"""GUI prototype - Sparse Matrix Computation Engine (Week 1).

Chạy:
    python src/gui/app.py

Prototype này CHƯA kết nối CSR Core thật: dữ liệu và phép toán lấy từ
`mock_backend.py` (ma trận mẫu của nhóm). Khu vực chọn file hiện chỉ ghi
nhận đường dẫn; việc đọc file là phần của TV3 (Week 2).
"""

from __future__ import annotations

import os
import sys
import tkinter as tk
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# Cho phép chạy trực tiếp: python src/gui/app.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from heatmap import draw_heatmap  # noqa: E402
from mock_backend import (  # noqa: E402
    OPERATIONS,
    SAMPLE_X,
    MockCSR,
    fmt_list,
    run_operation,
)

# Tham số cần nhập cho từng operation
PARAMS_FOR_OP = {
    "get": ("i", "j"),
    "row_sum": ("i",),
    "matvec": ("x",),
    "transpose": (),
}
OP_HINT = {
    "get": "Lấy phần tử A[i][j] (0 nếu không được lưu).",
    "row_sum": "Tổng các phần tử của hàng i.",
    "matvec": "Nhân ma trận với vector x (độ dài = số cột).",
    "transpose": "Ma trận chuyển vị Aᵀ (không cần tham số).",
}


class SparseMatrixApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sparse Matrix Computation Engine - GUI Prototype (Week 1)")
        self.geometry("1020x640")
        self.minsize(900, 580)

        # ---- trạng thái ----
        self.matrix = MockCSR.sample()
        self.file_var = tk.StringVar(value="(chưa chọn file - đang dùng ma trận mẫu)")
        self.op_var = tk.StringVar(value=OPERATIONS[0])
        self.i_var = tk.StringVar(value="2")
        self.j_var = tk.StringVar(value="3")
        self.x_var = tk.StringVar(value=", ".join(f"{v:g}" for v in SAMPLE_X))
        self.hint_var = tk.StringVar()
        self.status_var = tk.StringVar()

        self._build_layout()
        self._on_op_change()
        self._show_matrix(self.matrix, title="Ma trận mẫu A")
        self._set_status(
            "Prototype: dữ liệu mock, chưa kết nối CSR Core. "
            "Chọn operation rồi bấm Run."
        )

    # ------------------------------------------------------------------
    # Dựng giao diện
    # ------------------------------------------------------------------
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

        ttk.Label(self, textvariable=self.status_var, relief="sunken",
                  anchor="w", padding=(8, 3)).grid(row=1, column=0, columnspan=2,
                                                   sticky="ew")

    def _build_file_section(self, parent):
        box = ttk.LabelFrame(parent, text="1. Matrix file", padding=8)
        box.pack(fill="x", pady=(0, 8))
        ttk.Entry(box, textvariable=self.file_var, state="readonly",
                  width=42).grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(box, text="Browse...", command=self._browse_file).grid(
            row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Button(box, text="Dùng ma trận mẫu", command=self._use_sample).grid(
            row=1, column=1, sticky="e", pady=(6, 0))
        box.columnconfigure(0, weight=1)

    def _build_operation_section(self, parent):
        box = ttk.LabelFrame(parent, text="2. Operation", padding=8)
        box.pack(fill="x", pady=(0, 8))
        combo = ttk.Combobox(box, textvariable=self.op_var, values=OPERATIONS,
                             state="readonly", width=20)
        combo.pack(anchor="w")
        combo.bind("<<ComboboxSelected>>", lambda _e: self._on_op_change())
        ttk.Label(box, textvariable=self.hint_var, foreground="#555",
                  wraplength=330, justify="left").pack(anchor="w", pady=(6, 0))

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
            ent.bind("<Return>", lambda _e: self._run())
            lbl.grid(row=row, column=0, sticky="w", pady=2)
            ent.grid(row=row, column=1, sticky="ew", pady=2, padx=(6, 0))
            self.param_rows[key] = (lbl, ent)
        self.no_param_label = ttk.Label(box, text="Operation này không cần tham số.")
        self.no_param_label.grid(row=3, column=0, columnspan=2, sticky="w")
        box.columnconfigure(1, weight=1)

        btns = ttk.Frame(box)
        btns.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Button(btns, text="Run", command=self._run).pack(side="left")
        ttk.Button(btns, text="Reset", command=self._reset).pack(side="left", padx=6)

    def _build_result_section(self, parent):
        box = ttk.LabelFrame(parent, text="4. Kết quả", padding=8)
        box.pack(fill="both", expand=True)
        self.result_text = tk.Text(box, height=9, width=44, wrap="word",
                                   font=("Courier", 10), state="disabled")
        self.result_text.pack(fill="both", expand=True)
        self.result_text.tag_configure("ok", foreground="#1b5e20")
        self.result_text.tag_configure("error", foreground="#b71c1c")

    def _build_heatmap_section(self, parent):
        self.figure = Figure(figsize=(5.6, 4.4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.info_label = ttk.Label(parent, justify="left", font=("Courier", 9))
        self.info_label.grid(row=1, column=0, sticky="w", pady=(6, 0))

    # ------------------------------------------------------------------
    # Sự kiện
    # ------------------------------------------------------------------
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

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Chọn file ma trận",
            filetypes=[("Matrix files", "*.csv *.txt *.mtx"), ("All files", "*.*")],
        )
        if not path:
            return
        self.file_var.set(path)
        self._set_status(
            "Đã chọn file. Week 1: chưa đọc file (parser của TV3) - "
            "vẫn hiển thị ma trận mẫu."
        )

    def _use_sample(self):
        self.file_var.set("(chưa chọn file - đang dùng ma trận mẫu)")
        self.matrix = MockCSR.sample()
        self._show_matrix(self.matrix, title="Ma trận mẫu A")
        self._set_status("Đang dùng ma trận mẫu 3 x 4 của nhóm.")

    def _run(self):
        op = self.op_var.get()
        try:
            result = run_operation(self.matrix, op, self.i_var.get(),
                                   self.j_var.get(), self.x_var.get())
        except (IndexError, ValueError) as exc:
            self._write_result(f"{type(exc).__name__}: {exc}", "error")
            self._set_status(f"Lỗi khi chạy {op}.")
            return
        self._write_result(result.text, "ok")
        self._show_matrix(result.matrix, title=result.title,
                          highlight_cells=result.highlight_cells,
                          highlight_row=result.highlight_row)
        self._set_status(f"Đã chạy {op} (dữ liệu mock).")

    def _reset(self):
        self.op_var.set(OPERATIONS[0])
        self.i_var.set("2")
        self.j_var.set("3")
        self.x_var.set(", ".join(f"{v:g}" for v in SAMPLE_X))
        self._on_op_change()
        self._write_result("", "ok")
        self._use_sample()

    # ------------------------------------------------------------------
    # Hiển thị
    # ------------------------------------------------------------------
    def _write_result(self, text, tag):
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", text, tag)
        self.result_text.configure(state="disabled")

    def _show_matrix(self, m, title="", highlight_cells=(), highlight_row=None):
        draw_heatmap(self.figure, m.to_dense(), title=title,
                     highlight_cells=highlight_cells, highlight_row=highlight_row)
        self.canvas.draw_idle()
        self.info_label.configure(
            text=(f"shape = {m.shape}   nnz = {m.nnz}\n"
                  f"row_ptr = {m.row_ptr}\n"
                  f"col_idx = {m.col_idx}\n"
                  f"values  = {fmt_list(m.values)}")
        )

    def _set_status(self, text):
        self.status_var.set(text)


def main():
    SparseMatrixApp().mainloop()


if __name__ == "__main__":
    main()
