"""Timing: cost of the fault-injection hooks.

Benchmarks (4 warmup + 50 timed runs each, AMD's run_iters):
  1. AMD original design            (baseline)
  2. my design, enable = 0          (hooks present, no flip)
  3. my design, enable = 1          (one C flip per run)

Usage:  python3 time_fault.py
"""
import numpy as np
import aie.iron as iron
from aie.utils.benchmark import print_benchmark, run_iters
from ml_dtypes import bfloat16

import amd_mm
import my_mm

M = K = N = 512
KW = dict(M=M, K=K, N=N, m=32, k=32, n=32, dtype_in_str="bf16", dtype_out_str="f32")
WARMUP, ITERS = 4, 50

rng = np.random.default_rng(1726250518)
A_np = (rng.random((M, K)) * 4.0).astype(bfloat16)
B_np = (rng.random((K, N)) * 4.0).astype(bfloat16)
A_t = iron.tensor(A_np.reshape(-1), dtype=bfloat16, device="npu")
B_t = iron.tensor(B_np.reshape(-1), dtype=bfloat16, device="npu")
C_t = iron.zeros(M * N, dtype=np.float32, device="npu")


def record(values):
    return iron.tensor(np.array(values, dtype=np.int32), dtype=np.int32, device="npu")


cases = [
    ("AMD original", amd_mm.single_core, (A_t, B_t, C_t)),
    ("mine, enable=0", my_mm.single_core, (A_t, B_t, C_t, record([0, 0, 0, 0, 0, 0]))),
    ("mine, enable=1 (c, call 15, elem 0, bit 30)", my_mm.single_core,
     (A_t, B_t, C_t, record([1, 2, 15, 0, 30, 0]))),
]

for label, design, args in cases:
    bench = run_iters(design, *args, warmup=WARMUP, iters=ITERS, **KW)
    print(f"\n{label}  ({ITERS} runs after {WARMUP} warmup)")
    print_benchmark(bench)