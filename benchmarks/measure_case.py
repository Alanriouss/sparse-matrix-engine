"""
File core đo 6 chỉ số benchmark
1. Ghi RAM nền (khởi động, chưa có dữ liệu)
2. Nạp ma trận thử từ đĩa (file .npy do gen_matrix.py tạo)
3. Khởi động thử (số đo đầu không bị chậm giả)
4. Đo thời gian from_coo, lặp 5 lần lấy median      → chỉ số 1
5. Đo thời gian matvec, lặp 5 lần lấy median        → chỉ số 2
6. Đọc đỉnh RAM (peak RSS), tính byte CSR, byte/nnz → chỉ số 3, 4, 5, 6
7. In ra 1 dòng JSON
"""

"""----------------------------------------------------------------------------------------------------------"""

"""
Đo 1 ca benchmark trong một tiến trình python riêng 
Đỉnh RAM là con số lớn nhất mà cả tiến trình từng chạm tới, và nó không bao giờ giảm.
Nếu chạy ca 1M xong rồi chạy ca 10k trong cùng tiến trình thì số RAM của ca 10k vẫn mang đỉnh của ca 1M. 
Tiến trình mới thì số đo sạch.
"""
import json
import platform
import resource
import statistics
import sys
import time
from pathlib import Path
import numpy as np

# Thêm thư mục gốc repo vào đường dẫn để import được `src.core`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core import CSRMatrix  # noqa: E402
MIB = 1024 * 1024

""" Hàm peak_rss_mb đo RAM đã dùng của máy -> SPACE"""
def peak_rss_mb():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss    # đo từng dùng RAM tối đa bao nhiêu
    return raw / MIB if platform.system() == "Darwin" else raw / 1024   # đơn vị MiB


""" Hàm median_time đo tốc độ -> TIME"""
def median_time(fn, repeat):
    times, result = [], None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result      # đơn vị giây (s) + dùng median thay cho average để giảm sai số khi máy bị nhiễu


"""----------------------------------------------------------------------------------------------------------"""

def main():
    # 1. Nhận đơn hàng để đo
    path, n, repeat = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    dense_compare = sys.argv[4] == "1"

    # 2. Ghi RAM nền rồi mới nạp dữ liệu
    rss_base = peak_rss_mb()   # RAM nền: Python + NumPy + import, chưa có dữ liệu
    coo = np.load(path)        # dữ liệu đã sinh sẵn (nằm trong peak RSS, như pipeline thật)
    x = np.ones(n)             # vector đầu vào cho matvec

    # 3. Khởi động: chạy thử trên ma trận nhỏ để các lần đo thật không bị "lạnh".
    CSRMatrix.from_coo(2, 2, [(0, 0, 1.0)]).matvec(np.ones(2))

    # 4. Hai lần bấm giờ
    t_conv, A = median_time(lambda: CSRMatrix.from_coo(n, n, coo), repeat)  # chỉ số 1
    t_matvec, _ = median_time(lambda: A.matvec(x), repeat)                  # chỉ số 2

    # 5. Đọc đỉnh RAM
    rss_peak = peak_rss_mb()

    # 6. Gói kết quả: 6 chỉ số thành số cụ thể
    out = {
        "nnz": int(A.nnz),          # số phần tử khác 0 sau khi chuyển (đã gộp trùng)
        "t_conv_s": t_conv,         # chỉ số 1
        "t_matvec_s": t_matvec,     # chỉ số 2
        "rss_base_mb": rss_base,    # chỉ số 3, đỉnh RAM
        "rss_peak_mb": rss_peak,    # chỉ số 4: tổng byte ba mảng của CSR
        "csr_bytes": int(A.row_ptr.nbytes + A.col_idx.nbytes + A.values.nbytes),    # chỉ số 5: (đỉnh − nền) × MIB ÷ nnz
        "dense_theoretical_bytes": 8 * n * n,   # chỉ số 6: 8·n·n, chỉ là phép tính
    }
    out["bytes_per_nnz"] = (rss_peak - rss_base) * MIB / out["nnz"]

    # 7. So với Dense thật (chỉ ca nhỏ)
    if dense_compare:
        D = A.to_dense()
        out["t_dense_matvec_s"], _ = median_time(lambda: D @ x, repeat)

    print(json.dumps(out))

if __name__ == "__main__":
    main()