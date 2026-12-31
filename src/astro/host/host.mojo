# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family on the host column (lane nf-orbit, 2026-12-01). HOST ONLY: no DeviceContext, no kernel. Every
operation is astro/device.mojo's launch with the threads replaced by host tasks: contiguous chunks of items across the
host pool (core/host_parallel.mojo `host_parallelize`, the task count from `host_predict_task_count_work`), each item
the same body (astro/items.mojo `astro_item[WHICH]`), reading the caller's inputs in place and writing the caller's
outputs in place. The task count decides WHICH THREAD computes an item, never what it computes: no item reads
another's words, so the split moves no bit.
"""
from std.math import ceildiv

from core.host_parallel import host_parallelize
from core.fn_f5_shared import f5_lent
from core.host_predict_threads import host_predict_task_count_work
from astro.math import FPtr, IPtr
from astro.plan import (
    ASTRO_OPERATIONS, W_N, W_NIN, W_NOUT, W_NSCR, W_CNT, W_LEN, W_OP, OW_T, astro_is_propagate,
    ASTRO_OP_KEPLER_PROPAGATE, ASTRO_OP_PROPAGATE_RK23, ASTRO_CONSTANTS, ASTRO_CONSTANTS_SLOT, OW_GIVEN, astro_constant_count,
)
from astro.items import astro_item
from astro.orbit_ivs import orbit_ivs_ints, orbit_ivs_row


@always_inline
def _f(addr: Int) -> FPtr:
    return FPtr(unsafe_from_address=addr)


@always_inline
def _i(addr: Int) -> IPtr:
    return IPtr(unsafe_from_address=addr)


def _cost(op: Int, p: List[Int]) -> Int:
    """Scalar operations of one item, for the task count's grain floor (an estimate: it moves no bit)."""
    if astro_is_propagate(op):
        return 2000 * max(p[OW_T], 1)
    if op == ASTRO_OP_KEPLER_PROPAGATE:
        return 400 * max(p[OW_T], 1)
    return 200


def _run_host[WHICH: Int](a: List[Int], p: List[Int], f: List[Float64]) raises:
    var n = p[W_N]
    var nin = p[W_NIN]
    var nout = p[W_NOUT]
    var ints = W_LEN
    comptime if WHICH >= ASTRO_OP_PROPAGATE_RK23:  # and the force's rows and the bodies' pivots
        ints += orbit_ivs_ints(WHICH, p)
    var iwords = List[Int32](length=ints, fill=Int32(0))
    for k in range(W_LEN):  # small-loop(W_LEN words of the call)
        iwords[k] = Int32(p[k])
    comptime if WHICH >= ASTRO_OP_PROPAGATE_RK23:
        orbit_ivs_row(iwords, f)
    var fwords = List[Float32](length=len(f), fill=Float32(0))
    for k in range(len(f)):  # small-loop(the call's float words)
        fwords[k] = Float32(f[k])
    # the scratch slot (a propagation's solver states), this call's own; unused slots point at one dummy word
    var scratch = List[Float32](length=max(n * p[W_NSCR], 1), fill=Float32(0))
    var dummy = List[Float32](length=1, fill=Float32(0))
    var addr = List[Int](length=9, fill=Int(dummy.unsafe_ptr()))
    for s in range(nin + nout):  # small-loop(at most ASTRO_SLOTS slots)
        addr[s] = a[s]
    if p[W_NSCR] > 0:
        addr[nin + nout] = Int(scratch.unsafe_ptr())
    # the constants given body by body (astro/plan.mojo), one array after another
    var constants = List[Float32]()
    if p[OW_GIVEN] != 0:
        var which = nin + nout
        for k in range(ASTRO_CONSTANTS):  # small-loop(the constants)
            var count = astro_constant_count(p, k)
            if count > 0:
                constants.extend(f5_lent[DType.float32](a[which], count))
                which += 1
        addr[ASTRO_CONSTANTS_SLOT] = Int(constants.unsafe_ptr())
    var a0 = addr[0]
    var a1 = addr[1]
    var a2 = addr[2]
    var a3 = addr[3]
    var a4 = addr[4]
    var a5 = addr[5]
    var a6 = addr[6]
    var a7 = addr[7]
    var a8 = addr[8]
    var ia = Int(iwords.unsafe_ptr())
    var fa = Int(fwords.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * _cost(WHICH, p))
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm a0, imm a1, imm a2, imm a3, imm a4, imm a5, imm a6, imm a7, imm a8, imm ia, imm fa, imm n, imm chunk}:
        for i in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's chunk of items)
            astro_item[WHICH](_f(a0), _f(a1), _f(a2), _f(a3), _f(a4), _f(a5), _f(a6), _f(a7), _f(a8), _i(ia),
                              _f(fa), i)

    host_parallelize(task, tasks)
    # read in place by the tasks above
    _ = len(scratch)
    _ = len(constants)
    _ = len(dummy)
    _ = len(iwords)
    _ = len(fwords)


def astro_run_host(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation `op` (1..ASTRO_OPERATIONS - 1, checked by the table) on the host column."""
    comptime for w in range(1, ASTRO_OPERATIONS):
        if op == w:
            _run_host[w](a, p, f)
            return
    raise Error("astro native ABI: unknown operation " + String(op))
