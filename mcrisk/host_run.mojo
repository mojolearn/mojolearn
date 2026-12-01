# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the Monte Carlo pricing and risk family (lane nf-montecarlo, 2026-12-01): every unit (option,
path, scenario, sample) is independent, so the units are split into contiguous ranges across the host cores
(`host_parallelize`, the caller's floating-point environment on every task) and each task runs the same unit bodies the
device kernels run (mcrisk/kernels.mojo). The reductions run the same levels and passes as the device column, each
level split across the cores. The words do not depend on the split."""
from std.sys.info import num_physical_cores
from std.sys.compile import is_defined
from std.memory import bitcast
from core.host_parallel import host_parallelize
from mcrisk.arith import FPtr, IPtr, UPtr
from mcrisk.dispatch import mc_word, mc_real, mc_f32, mc_fptr, mc_iptr
from mcrisk.units import bs_unit, iv_unit
from mcrisk.reduce import (
    tree_rows_next, tree_region_b, tree_level_unit, select_chunks, select_init_unit, select_hist_unit,
    select_merge_unit, select_pick_unit, MC_SELECT_BINS,
)

#: Units per task below which a split is not worth a task (cost reasoning: one unit is at least a few hundred float32
#: operations; a task costs a pool wake-up).
comptime _MIN_UNITS_PER_TASK = 16

#: The host sabotage build (-D MOJOLEARN_HOST_SABOTAGE=1, the CPU gate's negative control): the first output word of
#: every operation has its lowest bit flipped. Compiled out of every other build.
comptime MCRISK_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


@always_inline
def mc_sabotage(p: FPtr, at: Int):
    comptime if MCRISK_HOST_SABOTAGE:
        p[at] = bitcast[DType.float32](bitcast[DType.uint32](p[at]) ^ UInt32(1))


def mc_tasks(units: Int) -> Int:
    var cores = num_physical_cores()
    var t = (units + _MIN_UNITS_PER_TASK - 1) // _MIN_UNITS_PER_TASK
    var cap = 4 * cores if cores > 0 else 1
    if t > cap:
        t = cap
    return t if t > 1 else 1


# ---------------------------------------------------------------- the reductions
def mc_tree_host(src: FPtr, rows: Int, cols: Int, scratch: FPtr) -> Int:
    """mcrisk/device_run.mojo `mc_tree_device`, level for level, each level's units split across the cores."""
    var r = rows
    var b_at = tree_region_b(rows, cols)
    var from_at = -1  # -1: the level reads `src`
    var at = 0
    while True:  # driver-loop: over the tree's levels, ceil(log2 rows) of them (at least one)
        var units = tree_rows_next(r) * cols
        var to = 0 if from_at != 0 else b_at
        var tasks = mc_tasks(units)
        var chunk = (units + tasks - 1) // tasks
        var rr = r
        var reads_src = from_at < 0
        var sb = 0 if reads_src else from_at

        def level(t: Int) {imm}:
            for u in range(t * chunk, min((t + 1) * chunk, units)):  # the task's units of this level
                if reads_src:
                    tree_level_unit(src, 0, scratch, to, rr, cols, u)
                else:
                    tree_level_unit(scratch, sb, scratch, to, rr, cols, u)

        host_parallelize(level, tasks)
        at = to
        from_at = to
        r = tree_rows_next(r)
        if r <= 1:
            break
    return at


def mc_select_host(x: FPtr, rows: Int, cols: Int, k: Int, state: UPtr, less: IPtr, kk: IPtr):
    """mcrisk/device_run.mojo `mc_select_device`, pass for pass."""
    var chunks = select_chunks(rows)
    var hist_list = List[Int32](length=cols * chunks * MC_SELECT_BINS, fill=Int32(0))
    var total_list = List[Int32](length=cols * MC_SELECT_BINS, fill=Int32(0))
    var hist = hist_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var total = total_list.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for c in range(cols):  # small-loop(columns: the selection state, two words each)
        select_init_unit(state, less, kk, k, c)
    for p in range(4):  # driver-loop: over the selection's four 8-bit passes, most significant first
        var shift = 24 - 8 * p
        var hu = cols * chunks
        var ht = mc_tasks(hu)
        var hc = (hu + ht - 1) // ht

        def hist_task(t: Int) {imm}:
            for u in range(t * hc, min((t + 1) * hc, hu)):  # the task's (column, chunk) units
                select_hist_unit(x, rows, cols, state, hist, shift, u)

        host_parallelize(hist_task, ht)
        var mu = cols * MC_SELECT_BINS
        var mt = mc_tasks(mu)
        var mcn = (mu + mt - 1) // mt

        def merge_task(t: Int) {imm}:
            for u in range(t * mcn, min((t + 1) * mcn, mu)):  # the task's (column, bin) units
                select_merge_unit(hist, rows, total, u)

        host_parallelize(merge_task, mt)
        for c in range(cols):  # small-loop(columns: one 256-bin pick each)
            select_pick_unit(total, state, less, kk, shift, c)
    _ = hist_list^
    _ = total_list^


# ---------------------------------------------------------------- black_scholes and the Greeks
def mcrisk_bs_host(aa: Int, pp: Int) raises:
    var n = mc_word(pp, 0)
    var what = mc_word(pp, 1)
    var s = mc_fptr(mc_word(aa, 0))
    var k = mc_fptr(mc_word(aa, 1))
    var t_ = mc_fptr(mc_word(aa, 2))
    var r = mc_fptr(mc_word(aa, 3))
    var sig = mc_fptr(mc_word(aa, 4))
    var q = mc_fptr(mc_word(aa, 5))
    var cp = mc_fptr(mc_word(aa, 6))
    var dst = mc_fptr(mc_word(aa, 7))
    var ss = mc_word(pp, 2)
    var sk = mc_word(pp, 3)
    var st = mc_word(pp, 4)
    var sr = mc_word(pp, 5)
    var ssig = mc_word(pp, 6)
    var sq = mc_word(pp, 7)
    var scp = mc_word(pp, 8)
    var tasks = mc_tasks(n)
    var chunk = (n + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for u in range(t * chunk, min((t + 1) * chunk, n)):  # the task's options
            bs_unit(s, k, t_, r, sig, q, cp, dst, what, ss, sk, st, sr, ssig, sq, scp, u)

    host_parallelize(task, tasks)
    mc_sabotage(dst, 0)


# ---------------------------------------------------------------- implied_volatility
def mcrisk_iv_host(aa: Int, pp: Int, ff: Int) raises:
    var n = mc_word(pp, 0)
    var maxiter = mc_word(pp, 1)
    var tol = mc_f32(ff, 0)
    var price = mc_fptr(mc_word(aa, 0))
    var s = mc_fptr(mc_word(aa, 1))
    var k = mc_fptr(mc_word(aa, 2))
    var t_ = mc_fptr(mc_word(aa, 3))
    var r = mc_fptr(mc_word(aa, 4))
    var q = mc_fptr(mc_word(aa, 5))
    var cp = mc_fptr(mc_word(aa, 6))
    var dst = mc_fptr(mc_word(aa, 7))
    var status = mc_iptr(mc_word(aa, 8))
    var sp = mc_word(pp, 2)
    var ss = mc_word(pp, 3)
    var sk = mc_word(pp, 4)
    var st = mc_word(pp, 5)
    var sr = mc_word(pp, 6)
    var sq = mc_word(pp, 7)
    var scp = mc_word(pp, 8)
    var tasks = mc_tasks(n)
    var chunk = (n + tasks - 1) // tasks

    def task(t: Int) {imm}:
        for u in range(t * chunk, min((t + 1) * chunk, n)):  # the task's options
            iv_unit(price, s, k, t_, r, q, cp, dst, status, tol, maxiter, sp, ss, sk, st, sr, sq, scp, u)

    host_parallelize(task, tasks)
    mc_sabotage(dst, 0)
