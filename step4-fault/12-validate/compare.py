"""Bit-identical check: AMD's matmul design vs mine, same inputs.

Mine runs with an all-zero fault record (enable = 0), so it must reproduce
AMD's output bit for bit.
"""
import hashlib
import shutil
from pathlib import Path

import numpy as np
import aie.iron as iron
from ml_dtypes import bfloat16

import amd_mm
import my_mm

CACHE = Path.home() / ".npu" / "cache"
M = K = N = 512
KW = dict(M=M, K=K, N=N, m=32, k=32, n=32, dtype_in_str="bf16", dtype_out_str="f32")


def clear_cache():
    for p in CACHE.glob("*"):
        shutil.rmtree(p, ignore_errors=True)


def run(design, A_np, B_np, with_fault=False):
    clear_cache()  # kernel sources aren't in the cache key: force a real build
    A_t = iron.tensor(A_np.reshape(-1), dtype=bfloat16, device="npu")
    B_t = iron.tensor(B_np.reshape(-1), dtype=bfloat16, device="npu")
    C_t = iron.zeros(M * N, dtype=np.float32, device="npu")
    args = (A_t, B_t, C_t)
    if with_fault:  # zeroed record: enable = 0
        args += (iron.zeros(my_mm.FAULT_WORDS, dtype=np.int32, device="npu"),)
    design(*args, **KW)
    keys = sorted(p.name for p in CACHE.iterdir())
    return C_t.numpy().reshape(M, N).copy(), keys


rng = np.random.default_rng(1726250518)  # same seed as single_core.py
A_np = (rng.random((M, K)) * 4.0).astype(bfloat16)
B_np = (rng.random((K, N)) * 4.0).astype(bfloat16)

c_amd, keys_amd = run(amd_mm.single_core, A_np, B_np)
c_my, keys_my = run(my_mm.single_core, A_np, B_np, with_fault=True)

print("cache key AMD :", keys_amd)
print("cache key mine:", keys_my)
if set(keys_amd) & set(keys_my):
    print("WARNING: same cache key -> both runs may have used one binary")

bits_amd, bits_my = c_amd.view(np.uint32), c_my.view(np.uint32)
print("sha256 AMD :", hashlib.sha256(bits_amd.tobytes()).hexdigest()[:16])
print("sha256 mine:", hashlib.sha256(bits_my.tobytes()).hexdigest()[:16])
diff = int(np.count_nonzero(bits_amd != bits_my))
print(f"differing elements: {diff} / {M * N}")

ref = A_np.astype(np.float32) @ B_np.astype(np.float32)
print(f"max |mine - numpy|: {np.max(np.abs(c_my - ref)):.4g}")
print("BIT-IDENTICAL" if diff == 0 else "NOT IDENTICAL")