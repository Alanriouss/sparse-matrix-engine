
"""Tạo Ma Trận Thử Cho Benchmark"""
import numpy as np

"""----------------------------------------------------------------------------------------------------------"""

""" 
GHi CHÚ CHO LOGIC CỦA FILE NÀY
Một ma trận thưa chỉ là danh sách vị trí các ô khác 0, mỗi ô có một hàng và một cột.
Để đo hiệu năng, ta cần ma trận thử, nhưng không có dữ liệu thật nên phải tự bịa ra. 
Bịa một ô nghĩa là chọn hàng, chọn cột, chọn giá trị. 
"_" phía trước ví dụ _pick_rows nghĩa là kí hiệu nội bộ chỉ dùng trong file này = hàm phụ
"""

"""----------------------------------------------------------------------------------------------------------"""

""" Hàm _pick_rows: quyết định mỗi phần tử khác 0 nằm ở hàng nào! -> khâu chọn lựa """
def _pick_rows(rng, kind, n_rows, m):
    """
    rng = máy sinh số ngẫu nhiên - cho nó con số khởi tạo như 42(seed) thì lần nào cũng ra cùng 1 kết quả
    kind = loại phân bố
    n_rows = số hàng của ma trận
    m = muốn chọn bao nhiêu hàng
    """


    # uniform = khách chọn quầy ngẫu nhiên (ngẫu nhiên)
    if kind == "uniform":
        # rút ra m số nguyên ngẫu nhiên từ 0 đến n_rows - 1, mỗi số có cơ hội như nhau, rồi trả về
        return rng.integers(0, n_rows, m)


    # powerlaw = quầy đặc biệt vì có thanh toán tự động nhanh và những quầy còn lại lẻ tẻ ít người thanh toán (đặc biệt thiên lệch 1 quầy cụ thể)
    if kind == "powerlaw":
        # Hàng thứ k (đếm từ 1) có xác suất tỉ lệ 1/k: vài hàng rất đông, còn lại thưa, nhiều hàng rỗng.
        p = 1.0 / np.arange(1, n_rows + 1)
        # chuẩn hóa để tổng xác suất = 1
        p /= p.sum()
        # chọn m hàng, nhưng lần này hàng nào được chọn theo xác suất p, không còn đều nhau.
        return rng.choice(n_rows, size=m, p=p)

    raise ValueError(f"kind phải là 'uniform' or 'powerlaw', nhận được {kind!r}")

"""----------------------------------------------------------------------------------------------------------"""

""" Hàm generate_coo là "nhà máy làm ra ma trận thử """
def generate_coo(kind, n_rows, n_cols, nnz, seed):
    """
    1. Kiểm tra đơn hàng: không thể đặt nhiều phần tử hơn số ô của ma trận.
    2. Chọn đủ nnz ô khác nhau. Phải khác nhau, vì nếu hai phần tử trùng ô thì khi gộp lại nnz thực tế sẽ ít hơn bạn đặt.
    Cách làm: đổi mỗi ô (r, c) thành một số duy nhất key = r·n_cols + c (ví dụ ma trận 4×5, ô (3, 2) ra 17), rồi dùng np.unique loại số trùng.
    3. Xáo trộn: np.unique trả về dãy đã xếp thứ tự, mà COO thật thì chưa xếp, nên phải xáo lại.
    4. Đổi key ngược lại thành hàng và cột: 17 // 5 = 3, 17 % 5 = 2.
    5. Sinh giá trị khác 0 và ghép ba cột thành mảng kết quả.
    """


    if nnz > n_rows * n_cols:
        raise ValueError("nnz lớn hơn số ô của ma trận")
    rng = np.random.default_rng(seed)

    # Mỗi ô (r, c) được gộp thành MỘT số duy nhất: key = r * n_cols + c.
    # np.unique vừa loại key trùng vừa cho ta kiểm soát số ô khác 0.
    keys = np.empty(0, dtype=np.int64)

    # rút cho tới khi đủ sẽ dừng
    while keys.size < nnz:
        thieu = nnz - keys.size
        # Rút dư 50% vì một số ô sẽ trùng và bị loại. Số 1.5 không ảnh hưởng kết quả đúng hay sai:
        # thiếu thì vòng while rút tiếp, nó chỉ giúp ít phải lặp lại. + 10 để ma trận rất nhỏ cũng có dư.
        m = int(thieu * 1.5) + 10
        r = _pick_rows(rng, kind, n_rows, m).astype(np.int64)   # hàng
        c = rng.integers(0, n_cols, m)  # cột
        keys = np.unique(np.concatenate([keys, r * n_cols + c])) # giá trị tương ứng (r,c) -> key

    keys = rng.permutation(keys)[:nnz]       # xáo trộn rồi cắt đúng nnz
    rows = keys // n_cols                    # tách key ngược lại thành hàng...
    cols = keys % n_cols                     # ...và cột
    vals = rng.uniform(0.5, 1.5, nnz)        # giá trị khác 0, không bị triệt tiêu

    return np.column_stack([rows, cols, vals])  # shape (nnz, 3)


""" Hàm make_x: vector x dùng chung cho CSR, Dense và phép kiểm tra đúng sai (cùng seed thì cùng x) """
def make_x(n, seed=42):
    return np.random.default_rng(seed).uniform(0.5, 1.5, n)

"""----------------------------------------------------------------------------------------------------------"""

""" Khối Kiểm Tra """
if __name__ == "__main__":
    # Tự kiểm tra nhanh: hai phân bố phải KHÁC nhau rõ rệt.
    for kind in ("uniform", "powerlaw"):
        coo = generate_coo(kind, 1000, 1000, 10_000, seed=42)
        dem_moi_hang = np.bincount(coo[:, 0].astype(np.int64), minlength=1000)
        print(f"{kind:9s} nnz={len(coo)}  hang_dong_nhat={dem_moi_hang.max()}"
              f"  so_hang_rong={(dem_moi_hang == 0).sum()}")
