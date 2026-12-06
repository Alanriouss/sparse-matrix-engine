"""Cấu hình pytest cho cả repo. Không xoá file này.

File nằm ở gốc repo nên pytest coi gốc repo là nơi bắt đầu import. Nhờ vậy các
test viết được `from src.core.csr import CSRMatrix`. Thiếu file này, lệnh
`pytest` chạy từ gốc repo sẽ báo ModuleNotFoundError: No module named 'src'.

Luôn chạy test từ thư mục gốc repo:  python -m pytest -v
"""
