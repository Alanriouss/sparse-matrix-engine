"""
File core đo 1 ca benchmark bằng 1 phương pháp (csr hoặc dense) trong một tiến trình riêng.
Cách gọi: python benchmarks/measure_case.py MODE FILE.npy N REPEAT Y_OUT.npy
1. Ghi RAM nền (khởi động, chưa có dữ liệu)
2. Nạp ma trận thử từ đĩa (file .npy do gen_matrix.py tạo)
3. Khởi động thử, rồi đo thời gian lặp REPEAT lần: median, min, max
   - csr:   from_coo (chuyển đổi) và matvec
   - dense: dựng Dense từ COO và matvec (D @ x)
4. Đọc đỉnh RAM (peak RSS, đơn vị BYTE) của riêng phương pháp này
5. Lưu vector y ra file, in ra đúng 1 dòng JSON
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
from gen_matrix import make_x

# Thêm thư mục gốc repo vào đường dẫn để import được `src.core`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


""" Hàm peak_rss_bytes đo đỉnh RAM của tiến trình -> SPACE"""
def peak_rss_bytes():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss    # đo từng dùng RAM tối đa bao nhiêu
    return raw if platform.system() == "Darwin" else raw * 1024  # đơn vị BYTE: macOS trả byte, Linux trả KB


""" Hàm time_stats đo tốc độ -> TIME"""
def time_stats(prefix, fn, repeat):
    times, result = [], None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    stats = {
        f"{prefix}_median_s": statistics.median(times),   # số chính: median chịu được lần đo bị nhiễu
        f"{prefix}_min_s": min(times),                    # lần nhanh nhất
        f"{prefix}_max_s": max(times),                    # lần chậm nhất
    }
    return stats, result    # đơn vị giây (s); result là kết quả của lần chạy cuối


""" Hàm measure_csr đo chuyển đổi COO -> CSR và matvec của CSR """
def measure_csr(coo, n, x, repeat):
    from src.core import CSRMatrix   # import ở đây để tiến trình Dense không nạp Core

    # Khởi động: chạy thử trên ma trận nhỏ để các lần đo thật không bị "lạnh".
    CSRMatrix.from_coo(2, 2, [(0, 0, 1.0)]).matvec(np.ones(2))

    # Hai lần bấm giờ: chuyển đổi trước, rồi matvec trên ma trận A vừa chuyển.
    out, A = time_stats("t_conv", lambda: CSRMatrix.from_coo(n, n, coo), repeat)
    stats, y = time_stats("t_matvec", lambda: A.matvec(x), repeat)
    out.update(stats)

    out["actual_nnz"] = int(A.nnz)   # nnz THỰC TẾ sau khi chuyển (đã gộp trùng), khác target_nnz
    out["csr_bytes"] = int(A.row_ptr.nbytes + A.col_idx.nbytes + A.values.nbytes)
    return out, y


""" Hàm build_dense dựng ma trận Dense thẳng từ COO (không đi qua CSR) """
def build_dense(coo, n):
    rows = coo[:, 0].astype(np.int64)
    cols = coo[:, 1].astype(np.int64)
    D = np.zeros((n, n))
    np.add.at(D, (rows, cols), coo[:, 2])   # cộng giá trị vào đúng ô (hàng, cột); ô trùng thì cộng dồn
    return D


""" Hàm measure_dense đo dựng Dense và matvec của Dense (D @ x) """
def measure_dense(coo, n, x, repeat):
    build_dense(np.array([[0.0, 0.0, 1.0]]), 2) @ np.ones(2)   # khởi động trên ma trận nhỏ

    out, D = time_stats("t_dense_build", lambda: build_dense(coo, n), repeat)
    stats, y = time_stats("t_dense_matvec", lambda: D @ x, repeat)
    out.update(stats)

    out["dense_nbytes"] = int(D.nbytes)   # byte thật của mảng Dense (không phải số lý thuyết)
    return out, y

"""----------------------------------------------------------------------------------------------------------"""

def main():
    # 1. Nhận đơn hàng để đo: MODE là "csr" hoặc "dense"
    mode, path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    repeat, y_path = int(sys.argv[4]), sys.argv[5]

    # 2. Ghi RAM nền rồi mới nạp dữ liệu
    rss_base = peak_rss_bytes()   # RAM nền: Python + NumPy, chưa có dữ liệu
    coo = np.load(path)           # dữ liệu đã sinh sẵn (nằm trong peak RSS, như pipeline thật)
    x = make_x(n)                 # vector đầu vào, cùng x cho CSR và Dense

    # 3. Đo bằng ĐÚNG MỘT phương pháp trong tiến trình này
    if mode == "csr":
        out, y = measure_csr(coo, n, x, repeat)
    elif mode == "dense":
        out, y = measure_dense(coo, n, x, repeat)
    else:
        raise SystemExit(f"mode phải là 'csr' hoặc 'dense', nhận được {mode!r}")

    # 4. Đọc đỉnh RAM ngay sau khi đo xong, rồi trả kết quả
    out[f"{mode}_rss_base_bytes"] = rss_base
    out[f"{mode}_rss_peak_bytes"] = peak_rss_bytes()
    np.save(y_path, y)            # vector y để quản đốc kiểm tra đúng sai
    print(json.dumps(out))        # đúng 1 dòng JSON trên màn hình

if __name__ == "__main__":
    main()