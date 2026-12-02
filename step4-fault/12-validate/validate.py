"""Step 12: validate NPU fault injection against a NumPy model of the same flip.

For each fault (site, call, element, bit):
  - NPU: run my_mm with the fault record, same binary as the clean run.
  - Model: apply the identical bit flip in NumPy.
      site c (result, last K-step): expected = clean NPU output with that bit
        flipped -> must match BIT FOR BIT.
      site a / b (input): recompute the one affected output tile in float32
        with that single A or B value flipped -> the set of changed positions
        must match exactly; values must match within the clean-run tolerance;
        NaN/Inf must match NaN/Inf.

Mappings (measured in probes 1 and 2, derived from dims_to_stream):
  call    -> tile = call // KT, kstep = call % KT, tiles row-major (NT per row)
  element -> position inside the tile buffer, stored as mmul-shaped blocks:
             A: 4x8 blocks, B: 8x4 blocks, C: 4x4 blocks, each block row-major,
             blocks row-major within the tile.

Usage:  npuclean   (once, if my_mm.cc changed)
        python3 validate.py
"""
import numpy as np
import aie.iron as iron
from ml_dtypes import bfloat16

import my_mm

M = K = N = 512
m = k = n = 32
r, s, t = 4, 8, 4                      # bf16 mmul shape on aie2
MT, KT, NT = M // m, K // k, N // n    # 16 x 16 tiles, 16 K-steps each
KW = dict(M=M, K=K, N=N, m=m, k=k, n=n, dtype_in_str="bf16", dtype_out_str="f32")
SITES = {"a": 0, "b": 1, "c": 2}
ATOL = 0.01                            # clean NPU vs NumPy max error was 0.0022


# ---------- mappings ----------
def call_to_tile(call):
    tile, kstep = divmod(call, KT)
    tile_row, tile_col = divmod(tile, NT)
    return tile_row, tile_col, kstep


def blocked_pos(e, blk_rows, blk_cols, blocks_per_row):
    """Index in a blocked tile buffer -> (row, col) inside the tile."""
    blk, within = divmod(e, blk_rows * blk_cols)
    br, bc = divmod(blk, blocks_per_row)
    ir, ic = divmod(within, blk_cols)
    return br * blk_rows + ir, bc * blk_cols + ic


def a_pos(e): return blocked_pos(e, r, s, k // s)   # A tile m x k, 4x8 blocks
def b_pos(e): return blocked_pos(e, s, t, n // t)   # B tile k x n, 8x4 blocks
def c_pos(e): return blocked_pos(e, r, t, n // t)   # C tile m x n, 4x4 blocks


# ---------- bit flips ----------
def flip_bf16(x, bit):
    return np.array([x], dtype=bfloat16).view(np.uint16)[0] ^ np.uint16(1 << bit)


def flip_f32_bits(bits_u32, bit):
    return bits_u32 ^ np.uint32(1 << bit)


# ---------- NPU ----------
def run_npu(A_np, B_np, record):
    A_t = iron.tensor(A_np.reshape(-1), dtype=bfloat16, device="npu")
    B_t = iron.tensor(B_np.reshape(-1), dtype=bfloat16, device="npu")
    C_t = iron.zeros(M * N, dtype=np.float32, device="npu")
    F_t = iron.tensor(np.array(record, dtype=np.int32), dtype=np.int32, device="npu")
    my_mm.single_core(A_t, B_t, C_t, F_t, **KW)
    return C_t.numpy().reshape(M, N).copy()


def changed(x, y):
    """Positions where x and y differ (NaN == NaN counts as unchanged)."""
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    return ~same


def values_match(npu, model):
    both_nan = np.isnan(npu) & np.isnan(model)
    both_inf = np.isinf(npu) & np.isinf(model) & (np.sign(npu) == np.sign(model))
    close = np.abs(npu.astype(np.float64) - model.astype(np.float64)) <= ATOL
    return bool(np.all(both_nan | both_inf | close))


# ---------- one validation case ----------
def check(site, call, element, bit, A_np, B_np, A32, B32, clean_npu):
    tr, tc, ks = call_to_tile(call)
    rows = slice(tr * m, tr * m + m)
    cols = slice(tc * n, tc * n + n)
    kcols = slice(ks * k, ks * k + k)

    faulty_npu = run_npu(A_np, B_np, [1, SITES[site], call, element, bit, 0])
    npu_mask = clean_npu.view(np.uint32) != faulty_npu.view(np.uint32)

    if site == "c":
        i, j = c_pos(element)
        R, C = tr * m + i, tc * n + j
        expected_bits = clean_npu.view(np.uint32).copy()
        expected_bits[R, C] = flip_f32_bits(expected_bits[R, C], bit)
        ok = np.array_equal(expected_bits, faulty_npu.view(np.uint32))
        where = f"C[{R},{C}]"
        detail = "bit-exact" if ok else "bits differ"
        return ok, where, int(npu_mask.sum()), 1, detail

    # input sites: recompute the affected output tile with one value flipped
    A_rows, B_cols = A32[rows, :].copy(), B32[:, cols].copy()
    if site == "a":
        i, j = a_pos(element)
        orig = A_np[tr * m + i, ks * k + j]
        A_rows[i, ks * k + j] = np.float32(flip_bf16(orig, bit).view(bfloat16))
        where = f"A[{tr * m + i},{ks * k + j}]"
    else:
        i, j = b_pos(element)
        orig = B_np[ks * k + i, tc * n + j]
        B_cols[ks * k + i, j] = np.float32(flip_bf16(orig, bit).view(bfloat16))
        where = f"B[{ks * k + i},{tc * n + j}]"

    with np.errstate(all="ignore"):
        clean_tile = A32[rows, :] @ B32[:, cols]
        model_tile = A_rows @ B_cols
    model_mask = np.zeros((M, N), dtype=bool)
    model_mask[rows, cols] = changed(clean_tile, model_tile)

    same_positions = np.array_equal(npu_mask, model_mask)
    same_values = values_match(faulty_npu[rows, cols], model_tile)
    ok = same_positions and same_values
    detail = ("positions+values match" if ok else
              f"positions {'ok' if same_positions else 'DIFFER'}, "
              f"values {'ok' if same_values else 'DIFFER'}")
    return ok, where, int(npu_mask.sum()), int(model_mask.sum()), detail


# ---------- main ----------
rng = np.random.default_rng(1726250518)       # same inputs as every earlier run
A_np = (rng.random((M, K)) * 4.0).astype(bfloat16)
B_np = (rng.random((K, N)) * 4.0).astype(bfloat16)
A32, B32 = A_np.astype(np.float32), B_np.astype(np.float32)

clean_npu = run_npu(A_np, B_np, [0, 0, 0, 0, 0, 0])

# bits to test per site: sign, top exponent, low exponent, mantissa
BITS = {"a": [15, 14, 7, 3], "b": [15, 14, 7, 3], "c": [31, 30, 23, 10]}
pick = np.random.default_rng(12)               # fixed seed: repeatable cases
cases = []
for site in ("a", "b", "c"):
    for bit in BITS[site]:
        if site == "c":   # result site: last K-step so the flip is the final value
            call = int(pick.integers(0, MT * NT)) * KT + (KT - 1)
        else:
            call = int(pick.integers(0, MT * NT * KT))
        element = int(pick.integers(0, 1024))
        cases.append((site, call, element, bit))

print(f"{'site':4} {'call':>5} {'elem':>5} {'bit':>3}  {'flipped':16} {'npu':>4} {'model':>5}  result")
n_pass = 0
for site, call, element, bit in cases:
    ok, where, n_npu, n_model, detail = check(
        site, call, element, bit, A_np, B_np, A32, B32, clean_npu)
    n_pass += ok
    print(f"{site:4} {call:5d} {element:5d} {bit:3d}  {where:16} {n_npu:4d} {n_model:5d}  "
          f"{'PASS' if ok else 'FAIL'}  ({detail})")

print(f"\n{n_pass}/{len(cases)} faults match the NumPy model")
print("VALIDATED" if n_pass == len(cases) else "NOT VALIDATED")