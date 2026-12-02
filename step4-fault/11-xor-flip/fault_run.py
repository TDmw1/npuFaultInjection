"""Step 11: run my_mm clean vs. with one injected bit flip, and show the damage.

Both runs use the SAME compiled binary; only the fault record (runtime data)
differs. Clear the cache once after editing my_mm.cc (npuclean), not between runs.

Example (flip bit 30 of C element 0 on call 15 = last K-step of the first tile):
    python3 fault_run.py --site c --call 15 --element 0 --bit 30
"""
import argparse

import numpy as np
import aie.iron as iron
from ml_dtypes import bfloat16

import my_mm

M = K = N = 512
m = k = n = 32
KW = dict(M=M, K=K, N=N, m=m, k=k, n=n, dtype_in_str="bf16", dtype_out_str="f32")
SITES = {"a": 0, "b": 1, "c": 2}
N_CALLS = (M // m) * (N // n) * (K // k)  # 4096


def run(A_np, B_np, record):
    A_t = iron.tensor(A_np.reshape(-1), dtype=bfloat16, device="npu")
    B_t = iron.tensor(B_np.reshape(-1), dtype=bfloat16, device="npu")
    C_t = iron.zeros(M * N, dtype=np.float32, device="npu")
    F_t = iron.tensor(np.array(record, dtype=np.int32), dtype=np.int32, device="npu")
    my_mm.single_core(A_t, B_t, C_t, F_t, **KW)
    return C_t.numpy().reshape(M, N).copy()


p = argparse.ArgumentParser()
p.add_argument("--site", choices=SITES, required=True, help="a, b = input; c = result")
p.add_argument("--call", type=int, required=True, help=f"0..{N_CALLS - 1}")
p.add_argument("--element", type=int, required=True, help="index in that call's tile buffer")
p.add_argument("--bit", type=int, required=True, help="0-15 for a/b (bf16), 0-31 for c (f32)")
args = p.parse_args()

tile_elems = m * n if args.site == "c" else (m * k if args.site == "a" else k * n)
max_bit = 31 if args.site == "c" else 15
assert 0 <= args.call < N_CALLS, f"call must be 0..{N_CALLS - 1}"
assert 0 <= args.element < tile_elems, f"element must be 0..{tile_elems - 1}"
assert 0 <= args.bit <= max_bit, f"bit must be 0..{max_bit}"

rng = np.random.default_rng(1726250518)  # same inputs as every earlier run
A_np = (rng.random((M, K)) * 4.0).astype(bfloat16)
B_np = (rng.random((K, N)) * 4.0).astype(bfloat16)

clean = run(A_np, B_np, [0, 0, 0, 0, 0, 0])
faulty = run(A_np, B_np, [1, SITES[args.site], args.call, args.element, args.bit, 0])

diff = clean.view(np.uint32) != faulty.view(np.uint32)
rows, cols = np.nonzero(diff)
print(f"fault: site={args.site} call={args.call} element={args.element} bit={args.bit}")
print(f"differing output elements: {len(rows)} / {M * N}")
if len(rows):
    print(f"  rows: {len(set(rows))} distinct, {rows.min()}..{rows.max()}")
    print(f"  cols: {len(set(cols))} distinct, {cols.min()}..{cols.max()}")
    for r, c in list(zip(rows, cols))[:5]:
        print(f"  C[{r},{c}]: clean {clean[r, c]:.6g} -> faulty {faulty[r, c]:.6g}")