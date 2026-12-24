"""Cất CSRMatrix xuống đĩa rồi mở lại, dùng một file .npz.

Vì sao cần: dựng CSR từ CSV phải đọc chữ, sắp xếp, gộp trùng. Làm một lần, cất ba mảng đã
xong xuôi lại, thì lần sau chỉ việc mở ra dùng.

.npz là gì: một file zip, bên trong mỗi mảng NumPy là một file nhỏ. Mở bằng phần mềm giải nén
cũng xem được:

    matrix.npz
      format_version   "csr-npz-1"
      n_rows, n_cols   kích thước ma trận
      nnz              số phần tử khác 0
      row_ptr          mốc bắt đầu của từng hàng
      col_idx          cột của từng phần tử
      values           giá trị của từng phần tử

Lý do chọn .npz và các phương án khác: reports/io_design.md
"""
import io
from pathlib import Path

import numpy as np

from src.core import CSRMatrix

# Đổi cách lưu thì đổi số này. Nhờ vậy bản code mới gặp file cũ sẽ báo rõ, không đọc sai.
FORMAT_VERSION = "csr-npz-1"

SIZE_NAMES = ("n_rows", "n_cols", "nnz")
ARRAY_DTYPES = {"row_ptr": np.int64, "col_idx": np.int64, "values": np.float64}


def save_csr(path, matrix):
    """Ghi matrix ra file ở path.

    Hoặc ghi xong trọn vẹn, hoặc file cũ còn nguyên. Không bao giờ để lại file dở dang.
    """
    if not isinstance(matrix, CSRMatrix):
        raise TypeError(f"matrix must be a CSRMatrix, got {type(matrix).__name__}")

    # Ghi thẳng vào path mà đĩa đầy hay chương trình bị tắt ngang thì mất luôn bản cũ. Nên ghi
    # vào file tạm nằm cạnh đó, xong hết mới đổi tên. Đổi tên là một thao tác duy nhất.
    tmp_path = Path(f"{path}.tmp")
    try:
        with open(tmp_path, "wb") as file:
            np.savez(
                file,
                format_version=FORMAT_VERSION,
                n_rows=matrix.n_rows,
                n_cols=matrix.n_cols,
                nnz=matrix.nnz,
                row_ptr=matrix.row_ptr,
                col_idx=matrix.col_idx,
                values=matrix.values,
            )
        tmp_path.replace(path)
    finally:
        # Chạy cả khi có lỗi. Nếu đã đổi tên xong thì file tạm không còn, missing_ok bỏ qua.
        tmp_path.unlink(missing_ok=True)


def load_csr(path):
    """Mở file do save_csr ghi, trả về CSRMatrix.

    OSError      không đọc được file: không tồn tại, không có quyền, là thư mục
    ValueError   đọc được nhưng nội dung hỏng hoặc sai định dạng
    """
    # Bước 1: lấy hết byte của file vào RAM. Chỉ bước này đụng tới đĩa.
    raw = Path(path).read_bytes()

    # Bước 2: gỡ gói, soát từng mục.
    fields = _unpack(raw, path)
    del raw  # trả lại chỗ trước khi bước 3 chép thêm một bản
    _check_fields(fields)

    # Bước 3: dựng lại ma trận. Constructor tự soát đủ 7 điều kiện của CSR, nên một file có
    # row_ptr đi lùi hay cột lộn xộn sẽ bị chặn ở đây. Không phải viết lại các phép soát đó.
    matrix = CSRMatrix(int(fields["n_rows"]), int(fields["n_cols"]),
                       fields["row_ptr"], fields["col_idx"], fields["values"])
    if matrix.nnz != fields["nnz"]:
        raise ValueError(f"file says nnz = {fields['nnz']}, but it stores {matrix.nnz} values")
    return matrix


def _unpack(raw, path):
    """Đổi các byte của file .npz thành dict {tên: mảng}."""
    try:
        # BytesIO cho np.load đọc byte trong RAM y như đọc file.
        # allow_pickle=False: pickle có thể chứa code tự chạy, không mở nó từ file lạ.
        with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
            return {name: npz[name] for name in npz.files}
    except Exception as error:
        # Bắt mọi loại lỗi là có chủ ý: zip hỏng kiểu gì thì NumPy ném lỗi kiểu nấy, hơn năm
        # loại. Đĩa đã đọc xong ở bước 1, nên lỗi ở đây chỉ có thể do nội dung file.
        raise ValueError(f"{path} is not a valid .npz file") from error


def _check_fields(fields):
    """Soát file có đủ mục, đúng phiên bản và đúng kiểu dữ liệu."""
    missing = {"format_version", *SIZE_NAMES, *ARRAY_DTYPES} - fields.keys()
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")

    version = fields["format_version"]
    if (
        version.shape != ()
        or version.dtype.kind != "U"
        or version.item() != FORMAT_VERSION
    ):
        raise ValueError(
            "format_version must be a Unicode scalar "
            f"equal to {FORMAT_VERSION!r}"
        )
    for name in SIZE_NAMES:
        value = fields[name]
        if value.shape != () or value.dtype != np.dtype(np.int64):
            raise ValueError(f"{name} must be a scalar int64")
    for name, dtype in ARRAY_DTYPES.items():
        # Sai kiểu thì báo, không tự đổi giùm: đổi âm thầm có thể làm tròn mất số.
        if fields[name].dtype != dtype:
            raise ValueError(f"{name} must have dtype {np.dtype(dtype)}, got {fields[name].dtype}")
