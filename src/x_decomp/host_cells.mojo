# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the cluster family's CPU host bindings.
"""THE CLUSTER FAMILY'S HOST THREAD SPLIT AND SIMD SPELLINGS (lane
cluster-cpu, 2026-09-28). HOST ONLY: no `std.gpu`, no `max.gpu`.

`host_cells(body, n, cost)` runs `body(t)` for every t in [0, n) in
contiguous tasks (`core/host_predict_threads.mojo`'s policy:
MOJOLEARN_CPU_THREADS, else one task per physical core). The tasks go
through `core/host_parallel.mojo::host_parallelize` (every task in the
caller's floating-point environment, DEVIATION 5900; enabled by lane
perf-host-grain, 2026-11-06, before which they ran in order on the calling
thread). The split, and so every index's
arithmetic, is the same either way. A caller hands it
only bodies whose indices are independent: index t writes only its own
output cells and reads nothing another index writes in the same call. Each
index's arithmetic is the serial walk's, statement for statement, so the
bits are the same at every thread count. THIS IS NOT A NUMERIC ROW.

`ftz_v` and `mul_add_v` are `checks/numerics.mojo`'s `ftz` and
`identical_mul_add` lane by lane, spelled as vector operations: `ftz_v`
is the same bit test and select (a subnormal becomes its signed zero,
everything else is returned unchanged; nothing under FAST), and
`mul_add_v` is one rounding per lane (`fma`) under IDENTICAL, the naive
chain under FAST; `mul_v` is `identical_mul` (the host's pinned product,
`llvm.arithmetic.fence` of the product, never fused into a neighbor). So a SIMD lane computes exactly the scalar statement it
replaces; vectors run ACROSS independent outputs, never along a fold."""
from std.math import fma
from std.memory import bitcast
from std.sys import llvm_intrinsic

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

# Lane w16-rest (2026-12-12): this file's own grain HOST_CELLS_GRAIN (2^15 operations per
# task) is gone; the split takes THE ONE GRAIN RULE (core/host_predict_threads.mojo HOST_MIN_TASK_WORK, 2^19, from the
# measured dispatch of 0.3 to 1.5 ms per split). At 2^15 every k-sized Harmony update (a 600-cell fit's E / O folds,
# its 20 block updates per clustering iteration) still split onto the pool, about 4,000 splits per fit, and a
# Harmony fit of 600 x 8 took 230 to 600 s on the CPU box (native check parity_b_xcluster, box job cpc1-0090). The
# task count moves no bit (every index is independent: module note).


def host_cells[F: def(Int) -> None](ref body: F, n: Int, cost: Int):
    """`body(t)` for every t in [0, n): contiguous tasks over the pool, or
    the plain loop on the calling thread when the work is below the one
    grain (`host_predict_task_count_work`) or one task is asked for. `cost`
    is the rough operation count of one index. One grain test per call."""
    if n <= 0:
        return
    var c = cost if cost > 1 else 1
    var tasks = host_predict_task_count_work(n, n * c)
    if tasks <= 1:
        for t in range(n):
            body(t)
        return
    var chunk = host_predict_chunk(n, tasks)
    tasks = (n + chunk - 1) // chunk

    def task(ci: Int) {imm body, imm chunk, imm n}:
        var lo = ci * chunk
        var hi = min(lo + chunk, n)
        for t in range(lo, hi):
            body(t)

    # lane perf-host-grain (2026-11-06): core/host_parallel.mojo is on main,
    # so the tasks go over the pool as the module docstring planned. The
    # split is the one the in-order loop ran, every index is independent and
    # every task runs in the caller's floating-point environment, so no bit
    # moves; the one grain above already kept small calls on this thread.
    host_parallelize(task, tasks)


@always_inline
def ftz_v[w: Int](x: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`ftz`, lane by lane, as one vector select."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        var b = bitcast[DType.uint32, w](x)
        var e = b & SIMD[DType.uint32, w](0x7F800000)
        var m = b & SIMD[DType.uint32, w](0x007FFFFF)
        var sub = e.eq(SIMD[DType.uint32, w](0)) & m.ne(SIMD[DType.uint32, w](0))
        var z = bitcast[DType.float32, w](b & SIMD[DType.uint32, w](0x80000000))
        return sub.select(z, x)
    return x


@always_inline
def mul_add_v[w: Int](
    a: SIMD[DType.float32, w], b: SIMD[DType.float32, w], c: SIMD[DType.float32, w]
) -> SIMD[DType.float32, w]:
    """`identical_mul_add`, lane by lane."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        return fma(a, b, c)
    return a * b + c


@always_inline
def mul_v[w: Int](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`identical_mul` (the host spelling of `pinned_mul_f32`), lane by lane."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        return llvm_intrinsic["llvm.arithmetic.fence", SIMD[DType.float32, w], has_side_effect=False](a * b)
    return a * b
