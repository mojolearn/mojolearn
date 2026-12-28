# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Row-parallel Lasso CD with a 32-thread group per row, FAST on Apple
(lane/apple-fast-gap-clus3, 2026-10-03). Switch: `DECOMP_FAST_LASSO_GRP`,
on in FAST on Apple (its `_OFF` rollback was deleted 2026-11-15, docs/TOMBSTONES.md); taken by
x_decomp/device.mojo `DevExec.lasso_rows`. IDENTICAL compiles none of this.

Cause: `lasso_rows_kernel` is a thread per row (`cells.lasso_row`): at
MiniBatchDictionaryLearning's batch (256 rows) the whole launch is 2 blocks
of the M3 Ultra's 80 cores, and every coordinate update of every sweep is a
k-long read-modify-write of the row's H strip in DEVICE memory (rows 4k
bytes apart), serial in one thread; the fit runs it once a step, up to
3,910 steps on Istella.

Here a row is a 32-thread block: G (k x k), the row's w, q and H = G w live
in threadgroup memory, every thread computes the same coordinate update
(uniform control flow, so the barriers are uniform) and thread l applies
it to H[l], H[l + 32], ... `cells.lasso_row`'s sequence otherwise
(coordinates ascending, the -w_j G[:, j] and + w_new G[:, j] steps, the
same stop rule), so the iterates are its words. k <= LG_MAXK, else the old
kernel.
"""
from core.classical_fast_nvamd import CF_DECOMP_FAST_LASSO_GRP
from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, ftz, identical_mul_add
from x_decomp.cells import F32Ptr, div0, mul, sub

# TOMBSTONE: MOJOLEARN_DECOMP_FAST_LASSO_GRP_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 08bb175b23.
# Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_LASSO_GRP_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_DECOMP_FAST_LASSO_GRP` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime DECOMP_FAST_LASSO_GRP = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_DECOMP_FAST_LASSO_GRP
# FAST + Apple default since the M3 A/B clus3-mbdl-lassogrp-istella (n=1):
# mb-dict-learning istella 6827 -> 3185 ms (-53%), sparsity .08636 and
# reconstruction error .6483 identical
comptime LG_TPB = 32
comptime LG_MAXK = 64


def lasso_grp_kernel(
    g: F32Ptr, q: F32Ptr, w: F32Ptr, its: F32Ptr, n: Int32, k: Int32, alpha: Float32,
    max_iter: Int32, tol: Float32, positive: Int32,
):
    var i = Int(block_idx.x)
    var l = Int(thread_idx.x)
    var K = Int(k)
    var sG = stack_allocation[LG_MAXK * LG_MAXK, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sH = stack_allocation[LG_MAXK, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sW = stack_allocation[LG_MAXK, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sQ = stack_allocation[LG_MAXK, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    if i >= Int(n):
        return
    var base = i * K
    for t in range(l, K * K, LG_TPB):
        sG[unsafe_offset=t] = g[unsafe_offset=t]
    for t in range(l, K, LG_TPB):
        sW[unsafe_offset=t] = w[unsafe_offset=base + t]
        sQ[unsafe_offset=t] = q[unsafe_offset=base + t]
    barrier()
    for j in range(l, K, LG_TPB):
        var acc = Float32(0)
        for c in range(K):
            acc = ftz(identical_mul_add(ftz(sG[unsafe_offset=j * K + c]), ftz(sW[unsafe_offset=c]), acc))
        sH[unsafe_offset=j] = acc
    barrier()
    var pos = positive != 0
    var it = 0
    for _ in range(Int(max_iter)):
        it += 1
        var w_max = Float32(0)
        var d_w_max = Float32(0)
        for j in range(K):
            var gjj = ftz(sG[unsafe_offset=j * K + j])
            if gjj == Float32(0):
                continue
            var w_j = ftz(sW[unsafe_offset=j])
            if w_j != Float32(0):
                for t in range(l, K, LG_TPB):
                    sH[unsafe_offset=t] = ftz(identical_mul_add(-w_j, ftz(sG[unsafe_offset=t * K + j]), ftz(sH[unsafe_offset=t])))
                barrier()
            var tmp = sub(sQ[unsafe_offset=j], sH[unsafe_offset=j])
            var nw = Float32(0)
            if pos:
                if tmp > Float32(0):
                    var m = sub(tmp, alpha)
                    nw = div0(m, gjj) if m > Float32(0) else Float32(0)
            else:
                var m = sub(abs(tmp), alpha)
                if m > Float32(0):
                    nw = div0(m if tmp > Float32(0) else -m, gjj)
            barrier()   # every thread has read sH[j] before it changes
            if l == 0:
                sW[unsafe_offset=j] = nw
            if nw != Float32(0):
                for t in range(l, K, LG_TPB):
                    sH[unsafe_offset=t] = ftz(identical_mul_add(nw, ftz(sG[unsafe_offset=t * K + j]), ftz(sH[unsafe_offset=t])))
            barrier()
            var dw = abs(sub(nw, w_j))
            if dw > d_w_max:
                d_w_max = dw
            if abs(nw) > w_max:
                w_max = abs(nw)
        if w_max == Float32(0) or d_w_max <= mul(tol, w_max):
            break
    for t in range(l, K, LG_TPB):
        w[unsafe_offset=base + t] = sW[unsafe_offset=t]
    if l == 0:
        its[unsafe_offset=i] = Float32(it)
