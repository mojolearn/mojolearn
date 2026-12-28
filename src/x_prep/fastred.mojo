# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST-tier device folds (lane prep-apple, 2026-09-28). FAST ONLY: the
IDENTICAL binding never compiles a call to these (x_prep/device.mojo gates
them on GLOBAL_NUMERIC_MODE), and the host always runs the units.

The units `col_stats` and `pt_fold` fold a column in row order on ONE
thread. In FAST the bits may change, so the device folds each column with a
threadgroup instead: every thread sums a strided share of the rows, then a
fixed tree combines the shares (a pairwise sum, never less accurate than the
row-order one). The quality rule is checked by bench/x_prep_quality.py
(paired against scikit-learn, 5 seeds x 2 datasets).
"""
from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from x_prep.common import FP, IP, p, is_nan
from x_prep.prims import add, sub, mul, div
from x_prep.transform import PT_STATE, pt_finish, log1pf
from x_prep.prims import logf

# TOMBSTONE: MOJOLEARN_AFCL_P01 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 9995c7281f.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_P01.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_P01: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch

# TOMBSTONE: MOJOLEARN_AFCL_P13 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 16da6ce3e2.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_P13.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_P13: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch

comptime TGR = 256


def col_stats_fast_kernel(f: FP, X: Int32, n: Int32, d: Int32, O: Int32):
    """`col_stats_unit`'s outputs for column block_idx.x: count, mean, var
    (population), min, max, maxabs over the non-NaN entries (zeros when
    empty), each thread over rows tid, tid + TGR, ... then the tree."""
    var c = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nn = Int(n)
    var dd = Int(d)
    var sh_s = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_c = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_lo = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_hi = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_ma = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var inf = Float32(3.4028235e38)
    var cnt = Float32(0)
    var s = Float32(0)
    var lo = inf
    var hi = -inf
    var ma = Float32(0)
    for i in range(tid, nn, TGR):
        var v = f[unsafe_offset=Int(X) + i * dd + c]
        if is_nan(v):
            continue
        cnt += 1
        # TOMBSTONE: MOJOLEARN_AFCL_P01 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 9995c7281f.
        # Restore: git apply experiments/removed/MOJOLEARN_AFCL_P01.patch
        # DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_P01: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
        s = add(s, v)
        lo = min(lo, v)
        hi = max(hi, v)
        ma = max(ma, abs(v))
    sh_s[unsafe_offset=tid] = s
    sh_c[unsafe_offset=tid] = cnt
    sh_lo[unsafe_offset=tid] = lo
    sh_hi[unsafe_offset=tid] = hi
    sh_ma[unsafe_offset=tid] = ma
    barrier()
    var w = TGR // 2
    while w >= 1:
        if tid < w:
            sh_s[unsafe_offset=tid] = add(sh_s[unsafe_offset=tid], sh_s[unsafe_offset=tid + w])
            sh_c[unsafe_offset=tid] = sh_c[unsafe_offset=tid] + sh_c[unsafe_offset=tid + w]
            sh_lo[unsafe_offset=tid] = min(sh_lo[unsafe_offset=tid], sh_lo[unsafe_offset=tid + w])
            sh_hi[unsafe_offset=tid] = max(sh_hi[unsafe_offset=tid], sh_hi[unsafe_offset=tid + w])
            sh_ma[unsafe_offset=tid] = max(sh_ma[unsafe_offset=tid], sh_ma[unsafe_offset=tid + w])
        barrier()
        w //= 2
    var total = sh_c[unsafe_offset=0]
    var mean = Float32(0)
    if total > 0:
        mean = div(sh_s[unsafe_offset=0], total)
    barrier()
    var ss = Float32(0)
    if total > 0:
        for i in range(tid, nn, TGR):
            var v = f[unsafe_offset=Int(X) + i * dd + c]
            if is_nan(v):
                continue
            var e = sub(v, mean)
            ss = add(ss, mul(e, e))
    sh_s[unsafe_offset=tid] = ss
    barrier()
    var w2 = TGR // 2
    while w2 >= 1:
        if tid < w2:
            sh_s[unsafe_offset=tid] = add(sh_s[unsafe_offset=tid], sh_s[unsafe_offset=tid + w2])
        barrier()
        w2 //= 2
    if tid == 0:
        var O_ = Int(O)
        if total > 0:
            f[unsafe_offset=O_ + c] = total
            f[unsafe_offset=O_ + dd + c] = mean
            f[unsafe_offset=O_ + 2 * dd + c] = div(sh_s[unsafe_offset=0], total)
            f[unsafe_offset=O_ + 3 * dd + c] = sh_lo[unsafe_offset=0]
            f[unsafe_offset=O_ + 4 * dd + c] = sh_hi[unsafe_offset=0]
            f[unsafe_offset=O_ + 5 * dd + c] = sh_ma[unsafe_offset=0]
        else:
            for r in range(6):
                f[unsafe_offset=O_ + r * dd + c] = Float32(0)


def pt_fold_fast_kernel(f: FP, q: IP):
    """`pt_fold_unit` for column block_idx.x (q: the stage's device params):
    the first pass (count, sum T, and at K = 0 sum J) and the squared
    deviations by the tree, then `pt_finish` on thread 0."""
    var c = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var X = p(q, 0)
    var nn = p(q, 1)
    var dd = p(q, 2)
    var method = p(q, 3)
    var T = p(q, 4)
    var K = p(q, 5)
    var S = p(q, 6) + c * PT_STATE
    if f[unsafe_offset=S + 7] != Float32(0):
        return
    var first = K == 0
    var sh_s = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_c = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_j = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var cnt = Float32(0)
    var sm = Float32(0)
    var sj = Float32(0)
    for i in range(tid, nn, TGR):
        # TOMBSTONE: MOJOLEARN_PT_FOLD_NOX (DROP: moot under COLBATCH, docs/apple-fast/notes/ptimpute.md@d1c4050591; ptimpute-pt-nox-* no recorded gain)
        # deleted 2026-10-09 on lane/owed-deletions-D2; code recoverable at b639a2bd2.
        # Restore: git apply experiments/removed/MOJOLEARN_PT_FOLD_NOX.patch
        var x = f[unsafe_offset=X + i * dd + c]
        if is_nan(x):
            continue
        cnt += 1
        sm = add(sm, f[unsafe_offset=T + c * nn + i])
        if first:
            if method == 1:
                sj = add(sj, logf(x))
            elif x >= Float32(0):
                sj = add(sj, log1pf(x))
            else:
                sj = sub(sj, log1pf(sub(Float32(0), x)))
    sh_s[unsafe_offset=tid] = sm
    sh_c[unsafe_offset=tid] = cnt
    sh_j[unsafe_offset=tid] = sj
    barrier()
    var w = TGR // 2
    while w >= 1:
        if tid < w:
            sh_s[unsafe_offset=tid] = add(sh_s[unsafe_offset=tid], sh_s[unsafe_offset=tid + w])
            sh_c[unsafe_offset=tid] = sh_c[unsafe_offset=tid] + sh_c[unsafe_offset=tid + w]
            sh_j[unsafe_offset=tid] = add(sh_j[unsafe_offset=tid], sh_j[unsafe_offset=tid + w])
        barrier()
        w //= 2
    var total = sh_c[unsafe_offset=0]
    var mean = Float32(0)
    if total > 0:
        mean = div(sh_s[unsafe_offset=0], total)
    var sjt = sh_j[unsafe_offset=0] if first else f[unsafe_offset=S + 8]
    barrier()
    var ss = Float32(0)
    if total > 0:
        for i in range(tid, nn, TGR):
            var tv = f[unsafe_offset=T + c * nn + i]
            if is_nan(tv):
                continue
            var e = sub(f[unsafe_offset=T + c * nn + i], mean)
            ss = add(ss, mul(e, e))
    sh_s[unsafe_offset=tid] = ss
    barrier()
    var w2 = TGR // 2
    while w2 >= 1:
        if tid < w2:
            sh_s[unsafe_offset=tid] = add(sh_s[unsafe_offset=tid], sh_s[unsafe_offset=tid + w2])
        barrier()
        w2 //= 2
    if tid == 0:
        if first:
            f[unsafe_offset=S + 8] = sjt
        pt_finish(c, f, q, Int(total), sjt, sh_s[unsafe_offset=0])


def class_stats_fast_kernel(f: FP, q: IP):
    """`class_stats_unit` for t = block_idx.x = k*d + c: the class-k rows of
    column c summed by the tree (count, sum, then the squared deviations)."""
    var t = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var X = p(q, 0)
    var nn = p(q, 1)
    var dd = p(q, 2)
    var Y = p(q, 3)
    var k = t // dd
    var c = t % dd
    var sh_s = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_c = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var cnt = Float32(0)
    var s = Float32(0)
    for i in range(tid, nn, TGR):
        if Int(f[unsafe_offset=Y + i]) != k:
            continue
        # TOMBSTONE: MOJOLEARN_AFCL_P13 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 16da6ce3e2.
        # Restore: git apply experiments/removed/MOJOLEARN_AFCL_P13.patch
        # DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_P13: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
        s = add(s, f[unsafe_offset=X + i * dd + c])
        cnt += 1
    sh_s[unsafe_offset=tid] = s
    sh_c[unsafe_offset=tid] = cnt
    barrier()
    var w = TGR // 2
    while w >= 1:
        if tid < w:
            sh_s[unsafe_offset=tid] = add(sh_s[unsafe_offset=tid], sh_s[unsafe_offset=tid + w])
            sh_c[unsafe_offset=tid] = sh_c[unsafe_offset=tid] + sh_c[unsafe_offset=tid + w]
        barrier()
        w //= 2
    var total = sh_c[unsafe_offset=0]
    var sum_ = sh_s[unsafe_offset=0]
    var mean = Float32(0)
    if total > 0:
        mean = div(sum_, total)
    barrier()
    var ss = Float32(0)
    if total > 0 and p(q, 7) >= 0:
        for i in range(tid, nn, TGR):
            if Int(f[unsafe_offset=Y + i]) != k:
                continue
            var e = sub(f[unsafe_offset=X + i * dd + c], mean)
            ss = add(ss, mul(e, e))
    sh_s[unsafe_offset=tid] = ss
    barrier()
    var w2 = TGR // 2
    while w2 >= 1:
        if tid < w2:
            sh_s[unsafe_offset=tid] = add(sh_s[unsafe_offset=tid], sh_s[unsafe_offset=tid + w2])
        barrier()
        w2 //= 2
    if tid == 0:
        var var_ = Float32(0)
        if total > 0:
            var_ = div(sh_s[unsafe_offset=0], total)
        if c == 0 and p(q, 5) >= 0:
            f[unsafe_offset=p(q, 5) + k] = total
        if p(q, 6) >= 0:
            f[unsafe_offset=p(q, 6) + t] = mean
        if p(q, 7) >= 0:
            f[unsafe_offset=p(q, 7) + t] = var_
        if p(q, 8) >= 0:
            f[unsafe_offset=p(q, 8) + t] = sum_


def ii_mean_fast_kernel(f: FP, q: IP):
    """`ii_mean_unit` for column a = block_idx.x by the tree."""
    var a = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    if f[unsafe_offset=p(q, 7)] != Float32(0):
        return
    var X = p(q, 0)
    var nn = p(q, 1)
    var dd = p(q, 2)
    var M = p(q, 3)
    var j = p(q, 4)
    var sh_s = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var sh_c = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var cnt = Float32(0)
    var s = Float32(0)
    for i in range(tid, nn, TGR):
        if f[unsafe_offset=M + i * dd + j] != Float32(0):
            continue
        s = add(s, f[unsafe_offset=X + i * dd + a])
        cnt += 1
    sh_s[unsafe_offset=tid] = s
    sh_c[unsafe_offset=tid] = cnt
    barrier()
    var w = TGR // 2
    while w >= 1:
        if tid < w:
            sh_s[unsafe_offset=tid] = add(sh_s[unsafe_offset=tid], sh_s[unsafe_offset=tid + w])
            sh_c[unsafe_offset=tid] = sh_c[unsafe_offset=tid] + sh_c[unsafe_offset=tid + w]
        barrier()
        w //= 2
    if tid == 0:
        var total = sh_c[unsafe_offset=0]
        f[unsafe_offset=p(q, 5) + a] = div(sh_s[unsafe_offset=0], total) if total > 0 else Float32(0)
        if a == 0:
            f[unsafe_offset=p(q, 6)] = total


def ii_gram_fast_kernel(f: FP, q: IP):
    """`ii_gram_unit` for t = block_idx.x = a*d + b by the tree."""
    var t = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    if f[unsafe_offset=p(q, 7)] != Float32(0):
        return
    var X = p(q, 0)
    var nn = p(q, 1)
    var dd = p(q, 2)
    var M = p(q, 3)
    var j = p(q, 4)
    var a = t // dd
    var b = t % dd
    var ma = f[unsafe_offset=p(q, 5) + a]
    var mb = f[unsafe_offset=p(q, 5) + b]
    var sh_s = stack_allocation[TGR, Float32, address_space = AddressSpace.SHARED]()
    var s = Float32(0)
    for i in range(tid, nn, TGR):
        if f[unsafe_offset=M + i * dd + j] != Float32(0):
            continue
        s = add(s, mul(sub(f[unsafe_offset=X + i * dd + a], ma), sub(f[unsafe_offset=X + i * dd + b], mb)))
    sh_s[unsafe_offset=tid] = s
    barrier()
    var w = TGR // 2
    while w >= 1:
        if tid < w:
            sh_s[unsafe_offset=tid] = add(sh_s[unsafe_offset=tid], sh_s[unsafe_offset=tid + w])
        barrier()
        w //= 2
    if tid == 0:
        f[unsafe_offset=p(q, 6) + t] = sh_s[unsafe_offset=0]


#: the op words of the stages folded here (x_prep/units.mojo's, as x_prep/device.mojo names them)
comptime _OP_COL_STATS = 1
comptime _OP_CLASS_STATS = 16
comptime _OP_II_MEAN = 53
comptime _OP_II_GRAM = 54
comptime _OP_PT_FOLD = 106


@always_inline
def fast_fold_stage(ctx: DeviceContext, f: FP, q: IP, hq: IP, op: Int, total: Int) raises -> Bool:
    """The stage of `op` folded by a threadgroup a column, and True; False for a stage this file does not fold (out of
    x_prep/device.mojo's stage loop, audit w956a: the same tests in the same order and the same launches). f, q: the arena and
    the stage's words on the device; hq: those words on the host. Once a stage of a `fast` program."""
    if op == _OP_COL_STATS:
        ctx.enqueue_function[col_stats_fast_kernel](f, hq[unsafe_offset=0], hq[unsafe_offset=1], hq[unsafe_offset=2], hq[unsafe_offset=3], grid_dim=total, block_dim=TGR)
        return True
    if op == _OP_PT_FOLD:
        ctx.enqueue_function[pt_fold_fast_kernel](f, q, grid_dim=total, block_dim=TGR)
        return True
    if op == _OP_CLASS_STATS and hq[unsafe_offset=9] == 0:
        ctx.enqueue_function[class_stats_fast_kernel](f, q, grid_dim=total, block_dim=TGR)
        return True
    if op == _OP_II_MEAN:
        ctx.enqueue_function[ii_mean_fast_kernel](f, q, grid_dim=total, block_dim=TGR)
        return True
    if op == _OP_II_GRAM:
        ctx.enqueue_function[ii_gram_fast_kernel](f, q, grid_dim=total, block_dim=TGR)
        return True
    return False
