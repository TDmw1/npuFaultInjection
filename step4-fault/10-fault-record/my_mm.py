#
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Modified from AMD's single_core.py:
#   - compiles my_mm.cc via ExternalFunction instead of kernels.mm
#   - adds a fault record (FAULT_WORDS int32s) passed in as runtime data
"""Single-core matrix multiply with a runtime fault record."""

import argparse
from pathlib import Path

import aie
import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorTiler2D
from aie.iron import (
    CompileTime,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
    str_to_dtype,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction, Kernel
from aie.utils.benchmark import run_iters
from aie.utils.hostruntime.argparse import (
    add_benchmark_args,
    add_compile_args,
    add_trace_arg,
    device_from_args,
)
from aie.utils.hostruntime.cli import run_design_cli
from aie.utils.trace import TraceConfig
from aie.utils.verify import assert_close_with_benchmark

_HERE = Path(__file__).resolve().parent
_KERNEL_SRC = _HERE / "my_mm.cc"
_AIE2_INC = Path(aie.__file__).resolve().parents[2] / "include" / "aie_kernels" / "aie2"
_MAC_DIMS = {
    ("bf16", "f32"): (4, 8, 4),
    ("bf16", "bf16"): (4, 8, 4),
    ("i16", "i16"): (4, 4, 4),
    ("i16", "i32"): (4, 4, 4),
}
FAULT_WORDS = 6  # enable, site, call, element, bit, counter


@iron.jit
def single_core(
    A: In,
    B: In,
    C: Out,
    F: In,
    *,
    M: CompileTime[int],
    K: CompileTime[int],
    N: CompileTime[int],
    m: CompileTime[int],
    k: CompileTime[int],
    n: CompileTime[int],
    dtype_in_str: CompileTime[str],
    dtype_out_str: CompileTime[str],
    b_col_maj: CompileTime[int] = 0,
    emulate_bf16_mmul_with_bfp16: CompileTime[bool] = False,
    use_chess: CompileTime[bool] = False,
    trace_config: CompileTime[TraceConfig | None] = None,
):
    dtype_in = str_to_dtype(dtype_in_str)
    dtype_out = str_to_dtype(dtype_out_str)

    assert M % m == 0
    assert K % k == 0
    assert N % n == 0
    assert np.issubdtype(dtype_in, np.integer) == np.issubdtype(
        dtype_out, np.integer
    ), "input and output dtypes must both be integral or both be float"
    assert (
        np.dtype(dtype_out).itemsize >= np.dtype(dtype_in).itemsize
    ), "output dtype must be equal or larger to input dtype"

    # --- kernel: my_mm.cc, built the same way kernels.mm builds AMD's mm.cc ---
    fault_ty = np.ndarray[(FAULT_WORDS,), np.dtype[np.int32]]
    flags = [
        f"-DDIM_M={m}",
        f"-DDIM_K={k}",
        f"-DDIM_N={n}",
        f"-D{dtype_in_str}_{dtype_out_str}_ONLY",
    ]
    if b_col_maj:
        flags.append("-DB_COL_MAJ")
    matmul_kernel = ExternalFunction(
        f"matmul_{dtype_in_str}_{dtype_out_str}_fi",
        object_file_name=f"my_mm_{dtype_in_str}_{dtype_out_str}.o",
        source_file=str(_KERNEL_SRC),
        arg_types=[
            np.ndarray[(m * k,), np.dtype[dtype_in]],
            np.ndarray[(k * n,), np.dtype[dtype_in]],
            np.ndarray[(m * n,), np.dtype[dtype_out]],
            fault_ty,
        ],
        include_dirs=[str(_HERE), str(_AIE2_INC)],
        compile_flags=flags,
    )
    zero_kernel = Kernel(
        f"zero_{dtype_out_str}",
        matmul_kernel.object_file_name,
        [np.ndarray[(m * n,), np.dtype[dtype_out]]],
    )
    r, s, t = _MAC_DIMS[(dtype_in_str, dtype_out_str)]
    assert m % r == 0
    assert k % s == 0
    assert n % t == 0

    M_div_m = M // m
    K_div_k = K // k
    N_div_n = N // n
    tiles = M_div_m * N_div_n

    A_ty = np.ndarray[(M * K,), np.dtype[dtype_in]]
    B_ty = np.ndarray[(K * N,), np.dtype[dtype_in]]
    C_ty = np.ndarray[(M * N,), np.dtype[dtype_out]]
    a_ty = np.ndarray[(m, k), np.dtype[dtype_in]]
    b_ty = np.ndarray[(k, n), np.dtype[dtype_in]]
    c_ty = np.ndarray[(m, n), np.dtype[dtype_out]]

    inA = ObjectFifo(a_ty, name="inA")
    a_dims = [(m // r, r * k), (k // s, s), (r, k), (s, 1)]
    memA = inA.cons().forward(name="memA", dims_to_stream=a_dims)

    inB = ObjectFifo(b_ty, name="inB")
    if b_col_maj:
        b_dims = [(n // t, t * k), (k // s, s), (t, k), (s, 1)]
    else:
        b_dims = [(k // s, s * n), (n // t, t), (s, n), (t, 1)]
    memB = inB.cons().forward(name="memB", dims_to_stream=b_dims)

    memC = ObjectFifo(c_ty, name="memC")
    c_dims = [(m // r, r * n), (r, t), (n // t, r * t), (t, 1)]
    outC = memC.cons().forward(name="outC", dims_to_stream=c_dims)

    # --- fault record: host -> helper core (DMA) -> matmul core (shared memory) ---
    # The matmul core's 2 DMA input channels are used by A and B, so the record
    # can't arrive by DMA there. A helper Worker on the neighboring tile receives
    # it and copies it into a fifo the matmul core reads through shared memory.
    of_fault = ObjectFifo(fault_ty, name="fault")      # shim -> helper (DMA)
    of_fault_mm = ObjectFifo(fault_ty, name="fault_mm")  # helper -> matmul (shared mem)

    def helper_fn(of_in, of_out):
        rec_in = of_in.acquire(1)
        rec_out = of_out.acquire(1)
        for i in range_(FAULT_WORDS):
            rec_out[i] = rec_in[i]
        of_in.release(1)
        of_out.release(1)

    helper = Worker(
        helper_fn,
        [of_fault.cons(), of_fault_mm.prod()],
        tile=Tile(0, 3),
    )

    def core_fn(of_a, of_b, of_c, of_f, zero, matmul):
        fr = of_f.acquire(1)
        for _ in range_(tiles) if tiles > 1 else range(1):
            elem_out = of_c.acquire(1)
            zero(elem_out)
            for _ in range_(K_div_k) if K_div_k > 1 else range(1):
                elem_in_a = of_a.acquire(1)
                elem_in_b = of_b.acquire(1)
                matmul(elem_in_a, elem_in_b, elem_out, fr)
                of_a.release(1)
                of_b.release(1)
            of_c.release(1)
        of_f.release(1)

    worker = Worker(
        core_fn,
        [
            memA.cons(),
            memB.cons(),
            memC.prod(),
            of_fault_mm.cons(),
            zero_kernel,
            matmul_kernel,
        ],
        stack_size=0xD00,
        trace=1 if trace_config else 0,
        tile=Tile(0, 2),
    )

    rows_per_block = 4

    A_tiles = TensorTiler2D.group_tiler(
        (M, K), (m, k), (1, K_div_k), pattern_repeat=N_div_n, prune_step=False
    )
    if b_col_maj:
        b_tap = TensorTiler2D.group_tiler(
            (N, K), (n, k), (N_div_n, K_div_k), prune_step=False
        )[0]
    else:
        b_tap = TensorTiler2D.group_tiler(
            (K, N),
            (k, n),
            (K_div_k, N_div_n),
            tile_group_col_major=True,
            prune_step=False,
        )[0]
    C_tiles = TensorTiler2D.group_tiler(
        (M, N), (m, n), (rows_per_block // 2, N_div_n), prune_step=False
    )
    c_index = 0

    def sequence(A, B, C, F, inA_h, inB_h, outC_h, f_h):
        tg_fault = TaskGroup()
        f_h.fill(F, group=tg_fault)  # fault record first: the core acquires it before any tile
        tgs = []
        nonlocal c_index
        for tile_row_block in range(iron.ceildiv(M_div_m, rows_per_block)):
            for pingpong in [0, 1]:
                row_base = (
                    tile_row_block * rows_per_block + pingpong * rows_per_block // 2
                )
                num_tile_rows = min([rows_per_block // 2, M_div_m - row_base])
                if num_tile_rows <= 0:
                    break
                tgs.append(TaskGroup())
                for tile_row in range(num_tile_rows):
                    tile_offset = (row_base + tile_row) % len(A_tiles)
                    inA_h.fill(A, tap=A_tiles[tile_offset], group=tgs[-1])
                    inB_h.fill(B, tap=b_tap, group=tgs[-1])
                outC_h.drain(C, tap=C_tiles[c_index], group=tgs[-1], wait=True)
                c_index += 1
                if tile_row_block > 0 or (tile_row_block == 0 and pingpong > 0):
                    tgs[-2].finish()
                    del tgs[-2]
        tgs[-1].finish()
        del tgs[-1]
        tg_fault.finish()

    rt = Runtime(
        sequence,
        [
            A_ty,
            B_ty,
            C_ty,
            fault_ty,
            inA.prod(),
            inB.prod(),
            outC.cons(),
            of_fault.prod(),
        ],
    )
    prog = Program(iron.get_current_device(), rt, workers=[worker, helper])
    if trace_config:
        prog.enable_trace(trace_config.trace_size, workers=[worker])

    return prog.resolve_program()


def _make_argparser():
    p = argparse.ArgumentParser(prog="AIE Matrix Multiplication (Single Core, fault record)")
    add_compile_args(p, short_dev=None)
    p.add_argument("-M", type=int, default=512)
    p.add_argument("-K", type=int, default=512)
    p.add_argument("-N", type=int, default=512)
    p.add_argument("-m", type=int, default=32)
    p.add_argument("-k", type=int, default=32)
    p.add_argument("-n", type=int, default=32)
    p.add_argument("--dtype_in", type=str, choices=["bf16", "i8", "i16"], default="bf16")
    p.add_argument(
        "--dtype_out",
        type=str,
        choices=["bf16", "i8", "i16", "f32", "i32"],
        default="f32",
    )
    p.add_argument("--b-col-maj", type=int, choices=[0, 1], default=0)
    p.add_argument(
        "--emulate-bf16-mmul-with-bfp16", type=int, choices=[0, 1], default=0
    )
    p.add_argument("--use-chess", type=int, choices=[0, 1], default=0)
    add_trace_arg(p, with_short=False)
    add_benchmark_args(p)
    return p


def _numpy_reference(A_np, B_np, b_col_maj, dtype_out):
    B_logical = B_np.T if b_col_maj else B_np
    if np.issubdtype(A_np.dtype, np.integer):
        return (A_np.astype(np.int64) @ B_logical.astype(np.int64)).astype(dtype_out)
    return (A_np.astype(np.float32) @ B_logical.astype(np.float32)).astype(dtype_out)


def _trace_config(opts):
    return TraceConfig(trace_size=opts.trace_size) if opts.trace_size > 0 else None


def _run_and_verify(opts):
    dtype_in = str_to_dtype(opts.dtype_in)
    dtype_out = str_to_dtype(opts.dtype_out)

    rng = np.random.default_rng(1726250518)
    if np.issubdtype(dtype_in, np.integer):
        info = np.iinfo(dtype_in)
        A_np = rng.integers(
            info.min // 4, info.max // 4, size=(opts.M, opts.K), dtype=dtype_in
        )
        B_shape = (opts.N, opts.K) if opts.b_col_maj else (opts.K, opts.N)
        B_np = rng.integers(info.min // 4, info.max // 4, size=B_shape, dtype=dtype_in)
    else:
        A_np = (rng.random((opts.M, opts.K)) * 4.0).astype(dtype_in)
        B_shape = (opts.N, opts.K) if opts.b_col_maj else (opts.K, opts.N)
        B_np = (rng.random(B_shape) * 4.0).astype(dtype_in)
    A_t = iron.tensor(A_np.reshape(-1), dtype=dtype_in, device="npu")
    B_t = iron.tensor(B_np.reshape(-1), dtype=dtype_in, device="npu")
    C_t = iron.zeros(opts.M * opts.N, dtype=dtype_out, device="npu")
    F_t = iron.zeros(FAULT_WORDS, dtype=np.int32, device="npu")  # enable = 0

    bench = run_iters(
        single_core,
        A_t,
        B_t,
        C_t,
        F_t,
        M=opts.M,
        K=opts.K,
        N=opts.N,
        m=opts.m,
        k=opts.k,
        n=opts.n,
        dtype_in_str=opts.dtype_in,
        dtype_out_str=opts.dtype_out,
        b_col_maj=opts.b_col_maj,
        emulate_bf16_mmul_with_bfp16=bool(opts.emulate_bf16_mmul_with_bfp16),
        use_chess=bool(opts.use_chess),
        trace_config=_trace_config(opts),
        warmup=opts.warmup,
        iters=opts.iters,
    )

    expected = _numpy_reference(A_np, B_np, opts.b_col_maj, dtype_out)
    actual = C_t.numpy().reshape(opts.M, opts.N)

    assert_close_with_benchmark(
        actual,
        expected,
        bench=bench,
        ops=2.0 * opts.M * opts.K * opts.N,
        fail_msg="output does not match A @ B",
    )


def _compile_kwargs(opts):
    return dict(
        M=opts.M,
        K=opts.K,
        N=opts.N,
        m=opts.m,
        k=opts.k,
        n=opts.n,
        dtype_in_str=opts.dtype_in,
        dtype_out_str=opts.dtype_out,
        b_col_maj=opts.b_col_maj,
        emulate_bf16_mmul_with_bfp16=bool(opts.emulate_bf16_mmul_with_bfp16),
        use_chess=bool(opts.use_chess),
        trace_config=_trace_config(opts),
    )


def main():
    opts = _make_argparser().parse_args()
    run_design_cli(
        single_core,
        opts,
        compile_kwargs=_compile_kwargs,
        run_and_verify=_run_and_verify,
        device=lambda o: device_from_args(o, n_cols=2),
    )


if __name__ == "__main__":
    main()