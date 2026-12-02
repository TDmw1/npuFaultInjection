"""Step 13: damage map — sweep every bit position at each fault site.

For each site (A, B input; C result) and each bit position, flip that bit at
3 fixed locations and record the damage vs. the clean run (same binary).
Writes damage_map.csv. Plot with plot_damage_map.py.

Usage:  python3 damage_map.py
"""
import csv
import time

import numpy as np
import aie.iron as iron
from ml_dtypes import bfloat16

import my_mm

M = K = N = 512
m = k = n = 32
r, s, t = 4, 8, 4
MT, KT, NT = M // m, K // k, N // n
KW = dict(M=M, K=K, N=N, m=m, k=k, n=n, dtype_in_str="bf16", dtype_out_str="f32")
SITES = {"a": 0, "b": 1, "c": 2}
N_LOCS = 3


def field(site, bit):
    if site == "c":   # f32: 31 sign, 30-23 exponent, 22-0 mantissa
        return "sign" if bit == 31 else ("exponent" if bit >= 23 else "mantissa")
    return "sign" if bit == 15 else ("exponent" if bit >= 7 else "mantissa")  # bf16


def blocked_pos(e, blk_rows, blk_cols, blocks_per_row):
    blk, within = divmod(e, blk_rows * blk_cols)
    br, bc = divmod(blk, blocks_per_row)
    ir, ic = divmod(within, blk_cols)
    return br * blk_rows + ir, bc * blk_cols + ic


def flipped_position(site, call, element):
    """Matrix position of the value being flipped (A, B, or C coordinates)."""
    tile, ks = divmod(call, KT)
    tr, tc = divmod(tile, NT)
    if site == "a":
        i, j = blocked_pos(element, r, s, k // s)
        return tr * m + i, ks * k + j
    if site == "b":
        i, j = blocked_pos(element, s, t, n // t)
        return ks * k + i, tc * n + j
    i, j = blocked_pos(element, r, t, n // t)
    return tr * m + i, tc * n + j


def run_npu(A_np, B_np, record):
    A_t = iron.tensor(A_np.reshape(-1), dtype=bfloat16, device="npu")
    B_t = iron.tensor(B_np.reshape(-1), dtype=bfloat16, device="npu")
    C_t = iron.zeros(M * N, dtype=np.float32, device="npu")
    F_t = iron.tensor(np.array(record, dtype=np.int32), dtype=np.int32, device="npu")
    my_mm.single_core(A_t, B_t, C_t, F_t, **KW)
    return C_t.numpy().reshape(M, N).copy()


rng = np.random.default_rng(1726250518)       # same inputs as every earlier run
A_np = (rng.random((M, K)) * 4.0).astype(bfloat16)
B_np = (rng.random((K, N)) * 4.0).astype(bfloat16)
A_bits, B_bits = A_np.view(np.uint16), B_np.view(np.uint16)

clean = run_npu(A_np, B_np, [0, 0, 0, 0, 0, 0])
clean_bits = clean.view(np.uint32)

# 3 fixed locations per site (C on a last K-step so the flip is the final value)
pick = np.random.default_rng(13)
locs = {}
for site in SITES:
    locs[site] = []
    for _ in range(N_LOCS):
        if site == "c":
            call = int(pick.integers(0, MT * NT)) * KT + (KT - 1)
        else:
            call = int(pick.integers(0, MT * NT * KT))
        locs[site].append((call, int(pick.integers(0, 1024))))

rows = []
total = sum(N_LOCS * (32 if s_ == "c" else 16) for s_ in SITES)
done, t0 = 0, time.perf_counter()
for site in SITES:
    for bit in range(32 if site == "c" else 16):
        for call, element in locs[site]:
            R, C = flipped_position(site, call, element)
            src = {"a": A_bits, "b": B_bits, "c": clean_bits}[site]
            orig_bit = int((int(src[R, C]) >> bit) & 1)

            t_run = time.perf_counter()
            faulty = run_npu(A_np, B_np, [1, SITES[site], call, element, bit, 0])
            run_ms = (time.perf_counter() - t_run) * 1000.0
            changed = clean_bits != faulty.view(np.uint32)
            n_changed = int(changed.sum())
            n_nan = int(np.isnan(faulty[changed]).sum())
            n_inf = int(np.isinf(faulty[changed]).sum())
            if n_changed:
                with np.errstate(all="ignore"):
                    d = np.abs(faulty[changed].astype(np.float64) - clean[changed])
                    rel = d / np.abs(clean[changed].astype(np.float64))
                max_abs = float(np.nanmax(d)) if np.isfinite(d).any() else float("inf")
                max_rel = float(np.nanmax(rel)) if np.isfinite(rel).any() else float("inf")
                if n_nan or n_inf:
                    max_abs = max_rel = float("inf")
            else:
                max_abs = max_rel = 0.0

            rows.append(dict(site=site, call=call, element=element, flipped=f"[{R},{C}]",
                             bit=bit, field=field(site, bit), orig_bit=orig_bit,
                             changed=n_changed, nan=n_nan, inf=n_inf,
                             max_abs=max_abs, max_rel=max_rel, run_ms=round(run_ms, 3)))
            done += 1
            if done % 12 == 0 or done == total:
                elapsed = time.perf_counter() - t0
                avg_ms = sum(x["run_ms"] for x in rows) / len(rows)
                print(f"{done}/{total} runs  {elapsed:7.3f} s elapsed  "
                      f"avg {avg_ms:.2f} ms/run  last {run_ms:.2f} ms")

with open("damage_map.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote damage_map.csv")

# summary: per site and field
print(f"\n{'site':4} {'field':9} {'flips':>5} {'no change':>9} {'nan/inf':>7} "
      f"{'median max_rel':>14} {'outputs hit':>11}")
for site in SITES:
    for fld in ("sign", "exponent", "mantissa"):
        sel = [x for x in rows if x["site"] == site and x["field"] == fld]
        rel = np.array([x["max_rel"] for x in sel])
        finite = rel[np.isfinite(rel)]
        print(f"{site:4} {fld:9} {len(sel):5d} {sum(x['changed'] == 0 for x in sel):9d} "
              f"{sum(x['nan'] + x['inf'] > 0 for x in sel):7d} "
              f"{(np.median(finite) if finite.size else float('inf')):14.3g} "
              f"{max(x['changed'] for x in sel):11d}")