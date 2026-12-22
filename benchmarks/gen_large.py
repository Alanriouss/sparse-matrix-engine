# data/generated/gen_large.py
# Sinh file CSV 100k hàng x 1M NNZ.
# Chạy: python data/generated/gen_large.py
# File đầu ra bị gitignore, KHÔNG commit lên Git.

import random, pathlib, sys

SEED     = 42
N_ROWS   = 100_000
N_COLS   = 100_000
NNZ      = 1_000_000
OUT_PATH = pathlib.Path("data/generated/large_100k_1M.csv")

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

rng = random.Random(SEED)
print(f"Sinh {NNZ:,} entries ({N_ROWS}x{N_COLS}) seed={SEED} ...")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write(f"{N_ROWS},{N_COLS}\n")   # header
    for k in rng.sample(range(N_ROWS * N_COLS), NNZ):   # không trùng tọa độ
        r, c = divmod(k, N_COLS)
        v = rng.uniform(-1e6, 1e6)
        f.write(f"{r},{c},{v:.6f}\n")

print(f"Done -> {OUT_PATH}  ({OUT_PATH.stat().st_size / 1024**2:.1f} MiB)")
