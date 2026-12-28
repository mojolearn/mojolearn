# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""OneClassSVM's SMO on the GPU over the grid (cpu-gpu-cleanup
c-xneighbors): libsvm's one-class solve, `ocsvm_smo_item` of
x_neighbors/items.mojo, with every per-sample scan and update spread over
ceil(n / OCSVM_TPB) blocks. The host column (x_neighbors/ocsvm_host.mojo)
runs the item.

One SMO iteration is three launches on the lane's stream:
  * sel_i: commits the previous step's alpha_i, alpha_j (each by the thread
    that owns the sample), then each block's maximum of (-g_t, t) over
    alpha_t < C_t into a partial;
  * sel_j: every block folds the sel_i partials to (gmax, gi), then its
    minimum of (obj_j, -j) (carrying g_j) and maximum of (g_j, j) over
    alpha_j > 0 into partials;
  * step: every block folds all partials (the same values in every block),
    takes the stopping test and the two-variable step (`ocsvm_pair`, pure,
    from the carried gradients), and updates its own gradient entries;
    thread 0 of block 0 records the step for the next sel_i.
The scans are maxima / minima of (value, index) under a total order with
the LAST index on an equal value and NaN never taken: libsvm's `>=` / `<=`
scans ascending. Any reduction order returns the item's index and value,
so the device's alpha, iteration count and gradients are the item's bits.
rho is the blocked fold `ocsvm_rho_part_item`, then the fixed pairwise
tree `ocsvm_rho_level_item` (one launch per level), the item's `ocsvm_rho`.

State (int32 `st`): it, stop, go, the pending (i, j); float32 `sf` the
pending (alpha_i, alpha_j). Each launch reads only the slots the launch
before it wrote. The host reads `st` once per OCSVM_CHUNK iterations, the
convergence check."""
from max.gpu import block_idx, thread_idx
from std.memory import bitcast, stack_allocation
from std.sys import llvm_intrinsic
from std.sys.info import is_apple_gpu
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from x_neighbors.items import (
    FP, IP, _add, _sub, xn_fold_blocks, ocsvm_g0, ocsvm_obj, ocsvm_pair, ocsvm_g_step,
    ocsvm_rho_part_item, ocsvm_rho_level_item, ocsvm_rho_level_items, ocsvm_rho_levels_done,
)
from x_neighbors.device_ops import xn_ctx, _grid, _tid, _buf, _buf_i, _down, _down_i, BLOCK, kernel_kernel
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
from x_neighbors.ocsvm_init import (
    XN_OCSVM_DEV_INIT, oci_chunks, oci_part_item, oci_scan_item, oci_alpha_item, oci_nu_hi, oci_nu_lo,
    XN_UNIT_DEV, unit_ff_item,
)

comptime OCSVM_TPB = 256
#: SMO iterations enqueued between two reads of the stop flag
comptime OCSVM_CHUNK = 64

# _OC_FA and OCSVM_CLS2_RES (lane/apple-fast-gap-cls2's FAST + Apple switches, with their notes and tombstone) moved
# unchanged to the leaf x_neighbors/ocsvm_words.mojo (lane untangle2-map, 2026-12-09); imported back here, so every
# importer of them from this module keeps them
from x_neighbors.ocsvm_words import _OC_FA, OCSVM_CLS2_RES
# lane/fam2-neighbors (2026-10-04), IDENTICAL on every vendor. The three
# switches above change no bit (same Q words, same maxima under the same
# total order), so IDENTICAL takes them too:
#   MOJOLEARN_IDN_OCSVM_RES (the IDENTICAL path, no rollback): the
#     Gram stays on the device (no n x n download and upload around the
#     solve); the binding registers `x_neighbors_ocsvm_resident_idn`.
#   MOJOLEARN_IDN_OCSVM_2L (the IDENTICAL path, no rollback): two
#     launches per SMO iteration, not three.
#   MOJOLEARN_IDN_OCSVM_CHUNK256 (a never-measured opt-in candidate: 256
#     iterations between two stop-flag reads) is deleted; IDENTICAL reads
#     the flag every 64.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 75ea427c34.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.
from checks.mode_policy import KERNEL_FORM_IDENTICAL as _OC_IDN
# TOMBSTONE: MOJOLEARN_IDN_OCSVM_RES_OFF (old path, no A/B row) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 9b4369322e.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OCSVM_RES_OFF.patch; record in docs/TOMBSTONES.md.
comptime OCSVM_IDN_RES = _OC_IDN
comptime OCSVM_X_ON = OCSVM_CLS2_RES or OCSVM_IDN_RES
# TOMBSTONE: MOJOLEARN_IDN_OCSVM_2L_OFF (old path, no A/B row) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 8930967ba7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OCSVM_2L_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_XN_FAST_CLS2_OCSVM_2L_OFF (old path, EXP:357 KEEP FAST+Apple default) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at b69e215f3d.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_CLS2_OCSVM_2L_OFF.patch; record in docs/TOMBSTONES.md.
comptime OCSVM_CLS2_2L = _OC_FA or _OC_IDN
# TOMBSTONE: MOJOLEARN_IDN_OCSVM_CHUNK256 (unmeasured opt-in IDENTICAL arm) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 9cf7afdb28.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OCSVM_CHUNK256.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_XN_FAST_CLS2_OCSVM_CHUNK256_OFF (old path, EXP:358 KEEP FAST+Apple default) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 0dffcf5903.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_CLS2_OCSVM_CHUNK256_OFF.patch; record in docs/TOMBSTONES.md.
comptime OCSVM_CLS2_CHUNK256 = _OC_FA
comptime OCSVM_CHUNK_RUN = 256 if OCSVM_CLS2_CHUNK256 else OCSVM_CHUNK

comptime S_IT = 0
comptime S_STOP = 1
comptime S_GO = 2
comptime S_PI = 3
comptime S_PJ = 4
comptime S_LEN = 8


@always_inline
def _xn_barrier():
    comptime if is_apple_gpu():
        # orders device memory too (x_linear/team.mojo `team_barrier`)
        llvm_intrinsic["llvm.air.wg.barrier", NoneType](Int32(3), Int32(1))
    else:
        barrier()


@always_inline
def _takes_max(v1: Float32, i1: Int32, v2: Float32, i2: Int32) -> Bool:
    """(v2, i2) beats (v1, i1) in the lexicographic maximum; -1 is empty."""
    if i2 < 0:
        return False
    if i1 < 0:
        return True
    return v2 > v1 or (v2 == v1 and i2 > i1)


@always_inline
def _takes_min(v1: Float32, i1: Int32, v2: Float32, i2: Int32) -> Bool:
    """(v2, -i2) beats (v1, -i1) in the lexicographic minimum; -1 is empty."""
    if i2 < 0:
        return False
    if i1 < 0:
        return True
    return v2 < v1 or (v2 == v1 and i2 > i1)


@always_inline
def _ninf() -> Float32:
    return bitcast[DType.float32](UInt32(0xFF800000))


@always_inline
def _pinf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


def ocsvm_g0_kernel(q: FP, alpha: FP, g: FP, st: IP, sf: FP, n_: Int64):
    """The initial gradient, one thread per sample; the state reset."""
    var n = Int(n_)
    var t = Int(block_idx.x) * OCSVM_TPB + Int(thread_idx.x)
    if t < n:
        g.unsafe_store(t, ocsvm_g0(q, alpha, n, t))
    if t == 0:
        st.unsafe_store(S_IT, Int32(0))
        st.unsafe_store(S_STOP, Int32(0))
        st.unsafe_store(S_GO, Int32(0))
        st.unsafe_store(S_PI, Int32(-1))
        st.unsafe_store(S_PJ, Int32(-1))
        sf.unsafe_store(0, Float32(0))
        sf.unsafe_store(1, Float32(0))


def ocsvm_commit_kernel(alpha: FP, st: IP, sf: FP, n_: Int64):
    """The pending step's alpha_i, alpha_j into alpha (idempotent)."""
    var t = Int(block_idx.x) * OCSVM_TPB + Int(thread_idx.x)
    if t < Int(n_):
        if t == Int(st.unsafe_load(S_PI)):
            alpha.unsafe_store(t, sf.unsafe_load(0))
        elif t == Int(st.unsafe_load(S_PJ)):
            alpha.unsafe_store(t, sf.unsafe_load(1))


def ocsvm_sel_i_kernel(
    cv: FP, alpha: FP, g: FP, st: IP, sf: FP, p1v: FP, p1i: IP, n_: Int64, max_iter_: Int64,
):
    var n = Int(n_)
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var t = b * OCSVM_TPB + tid
    if t < n:
        if t == Int(st.unsafe_load(S_PI)):
            alpha.unsafe_store(t, sf.unsafe_load(0))
        elif t == Int(st.unsafe_load(S_PJ)):
            alpha.unsafe_store(t, sf.unsafe_load(1))
    var go = st.unsafe_load(S_STOP) == Int32(0) and Int(st.unsafe_load(S_IT)) < Int(max_iter_)
    if b == 0 and tid == 0:
        st.unsafe_store(S_GO, Int32(1) if go else Int32(0))
    if not go:
        return
    var rv = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var bv = _ninf()
    var bi = Int32(-1)
    if t < n and alpha.unsafe_load(t) < cv.unsafe_load(t):
        var ng = -g.unsafe_load(t)
        if ng >= _ninf():
            bv = ng
            bi = Int32(t)
    rv[unsafe_offset=tid] = bv
    ri[unsafe_offset=tid] = bi
    _xn_barrier()
    var w = OCSVM_TPB // 2
    while w > 0:
        if tid < w:
            if _takes_max(rv[unsafe_offset=tid], ri[unsafe_offset=tid], rv[unsafe_offset=tid + w], ri[unsafe_offset=tid + w]):
                rv[unsafe_offset=tid] = rv[unsafe_offset=tid + w]
                ri[unsafe_offset=tid] = ri[unsafe_offset=tid + w]
        _xn_barrier()
        w //= 2
    if tid == 0:
        p1v.unsafe_store(b, rv[unsafe_offset=0])
        p1i.unsafe_store(b, ri[unsafe_offset=0])


def ocsvm_sel_j_kernel(
    q: FP, alpha: FP, g: FP, st: IP, p1v: FP, p1i: IP,
    p2v: FP, p2i: IP, p2g: FP, p3v: FP, p3i: IP, n_: Int64, nb_: Int64,
):
    if st.unsafe_load(S_GO) == Int32(0):
        return
    var n = Int(n_)
    var nb = Int(nb_)
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var t = b * OCSVM_TPB + tid
    var rv = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var rg = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var rv2 = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri2 = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    # ---- (gmax, gi): the sel_i partials folded --------------------------
    var bv = _ninf()
    var bi = Int32(-1)
    var k = tid
    while k < nb:
        if _takes_max(bv, bi, p1v.unsafe_load(k), p1i.unsafe_load(k)):
            bv = p1v.unsafe_load(k)
            bi = p1i.unsafe_load(k)
        k += OCSVM_TPB
    rv[unsafe_offset=tid] = bv
    ri[unsafe_offset=tid] = bi
    _xn_barrier()
    var w = OCSVM_TPB // 2
    while w > 0:
        if tid < w:
            if _takes_max(rv[unsafe_offset=tid], ri[unsafe_offset=tid], rv[unsafe_offset=tid + w], ri[unsafe_offset=tid + w]):
                rv[unsafe_offset=tid] = rv[unsafe_offset=tid + w]
                ri[unsafe_offset=tid] = ri[unsafe_offset=tid + w]
        _xn_barrier()
        w //= 2
    var gmax = rv[unsafe_offset=0]
    var gi = Int(ri[unsafe_offset=0])
    _xn_barrier()
    # ---- this block's (obj_j, -j) minimum and (g_j, j) maximum ----------
    var ov = _pinf()
    var oi = Int32(-1)
    var og = Float32(0)
    var mv = _ninf()
    var mi = Int32(-1)
    if gi >= 0 and t < n and alpha.unsafe_load(t) > Float32(0):
        var gjv = g.unsafe_load(t)
        if gjv >= _ninf():
            mv = gjv
            mi = Int32(t)
        if _add(gmax, gjv) > Float32(0):
            var obj = ocsvm_obj(gmax, gjv, q.unsafe_load(gi * n + gi), q.unsafe_load(t * n + t), q.unsafe_load(gi * n + t))
            if obj <= _pinf():
                ov = obj
                oi = Int32(t)
                og = gjv
    rv[unsafe_offset=tid] = ov
    ri[unsafe_offset=tid] = oi
    rg[unsafe_offset=tid] = og
    rv2[unsafe_offset=tid] = mv
    ri2[unsafe_offset=tid] = mi
    _xn_barrier()
    w = OCSVM_TPB // 2
    while w > 0:
        if tid < w:
            if _takes_min(rv[unsafe_offset=tid], ri[unsafe_offset=tid], rv[unsafe_offset=tid + w], ri[unsafe_offset=tid + w]):
                rv[unsafe_offset=tid] = rv[unsafe_offset=tid + w]
                ri[unsafe_offset=tid] = ri[unsafe_offset=tid + w]
                rg[unsafe_offset=tid] = rg[unsafe_offset=tid + w]
            if _takes_max(rv2[unsafe_offset=tid], ri2[unsafe_offset=tid], rv2[unsafe_offset=tid + w], ri2[unsafe_offset=tid + w]):
                rv2[unsafe_offset=tid] = rv2[unsafe_offset=tid + w]
                ri2[unsafe_offset=tid] = ri2[unsafe_offset=tid + w]
        _xn_barrier()
        w //= 2
    if tid == 0:
        p2v.unsafe_store(b, rv[unsafe_offset=0])
        p2i.unsafe_store(b, ri[unsafe_offset=0])
        p2g.unsafe_store(b, rg[unsafe_offset=0])
        p3v.unsafe_store(b, rv2[unsafe_offset=0])
        p3i.unsafe_store(b, ri2[unsafe_offset=0])


def ocsvm_step_kernel(
    q: FP, cv: FP, alpha: FP, g: FP, st: IP, sf: FP, p1v: FP, p1i: IP,
    p2v: FP, p2i: IP, p2g: FP, p3v: FP, p3i: IP, n_: Int64, nb_: Int64, eps: Float32,
):
    if st.unsafe_load(S_GO) == Int32(0):
        return
    var n = Int(n_)
    var nb = Int(nb_)
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var t = b * OCSVM_TPB + tid
    var rv = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var rg = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var rv2 = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri2 = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var rv3 = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri3 = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    # ---- every partial folded: (gmax, gi), (obj, gj, g_j), (gmax2, j) ----
    var av = _ninf()
    var ai_ = Int32(-1)
    var ov = _pinf()
    var oi = Int32(-1)
    var og = Float32(0)
    var mv = _ninf()
    var mi = Int32(-1)
    var k = tid
    while k < nb:
        if _takes_max(av, ai_, p1v.unsafe_load(k), p1i.unsafe_load(k)):
            av = p1v.unsafe_load(k)
            ai_ = p1i.unsafe_load(k)
        if _takes_min(ov, oi, p2v.unsafe_load(k), p2i.unsafe_load(k)):
            ov = p2v.unsafe_load(k)
            oi = p2i.unsafe_load(k)
            og = p2g.unsafe_load(k)
        if _takes_max(mv, mi, p3v.unsafe_load(k), p3i.unsafe_load(k)):
            mv = p3v.unsafe_load(k)
            mi = p3i.unsafe_load(k)
        k += OCSVM_TPB
    rv[unsafe_offset=tid] = av
    ri[unsafe_offset=tid] = ai_
    rv2[unsafe_offset=tid] = ov
    ri2[unsafe_offset=tid] = oi
    rg[unsafe_offset=tid] = og
    rv3[unsafe_offset=tid] = mv
    ri3[unsafe_offset=tid] = mi
    _xn_barrier()
    var w = OCSVM_TPB // 2
    while w > 0:
        if tid < w:
            if _takes_max(rv[unsafe_offset=tid], ri[unsafe_offset=tid], rv[unsafe_offset=tid + w], ri[unsafe_offset=tid + w]):
                rv[unsafe_offset=tid] = rv[unsafe_offset=tid + w]
                ri[unsafe_offset=tid] = ri[unsafe_offset=tid + w]
            if _takes_min(rv2[unsafe_offset=tid], ri2[unsafe_offset=tid], rv2[unsafe_offset=tid + w], ri2[unsafe_offset=tid + w]):
                rv2[unsafe_offset=tid] = rv2[unsafe_offset=tid + w]
                ri2[unsafe_offset=tid] = ri2[unsafe_offset=tid + w]
                rg[unsafe_offset=tid] = rg[unsafe_offset=tid + w]
            if _takes_max(rv3[unsafe_offset=tid], ri3[unsafe_offset=tid], rv3[unsafe_offset=tid + w], ri3[unsafe_offset=tid + w]):
                rv3[unsafe_offset=tid] = rv3[unsafe_offset=tid + w]
                ri3[unsafe_offset=tid] = ri3[unsafe_offset=tid + w]
        _xn_barrier()
        w //= 2
    var gmax = rv[unsafe_offset=0]
    var gi = Int(ri[unsafe_offset=0])
    var gj = Int(ri2[unsafe_offset=0])
    var g_j = rg[unsafe_offset=0]
    var gmax2 = _ninf()
    if Int(ri3[unsafe_offset=0]) >= 0:
        gmax2 = rv3[unsafe_offset=0]
    # ---- the stopping test (the item's), the same in every block ---------
    if gi < 0 or gj < 0 or _add(gmax, gmax2) < eps:
        if b == 0 and tid == 0:
            st.unsafe_store(S_STOP, Int32(1))
        return
    # ---- the step from the carried gradients; alpha is not written here --
    var old_ai = alpha.unsafe_load(gi)
    var old_aj = alpha.unsafe_load(gj)
    var a = ocsvm_pair(q, cv, n, gi, gj, old_ai, old_aj, -gmax, g_j)
    var dai = _sub(a[0], old_ai)
    var daj = _sub(a[1], old_aj)
    if t < n:
        ocsvm_g_step(q, g, n, gi, gj, dai, daj, t)
    if b == 0 and tid == 0:
        st.unsafe_store(S_IT, st.unsafe_load(S_IT) + Int32(1))
        st.unsafe_store(S_PI, Int32(gi))
        st.unsafe_store(S_PJ, Int32(gj))
        sf.unsafe_store(0, a[0])
        sf.unsafe_store(1, a[1])


def ocsvm_sel_j2_kernel(
    q: FP, alpha: FP, g: FP, st: IP, sf: FP, p1v: FP, p1i: IP,
    p2v: FP, p2i: IP, p2g: FP, p3v: FP, p3i: IP, n_: Int64, nb_: Int64, max_iter_: Int64,
):
    """OCSVM_CLS2_2L: `ocsvm_sel_j_kernel` that also does sel_i's other two
    jobs: commits the pending (alpha_i, alpha_j) of its own samples and
    decides `go` (block 0 records it for the step)."""
    var n = Int(n_)
    var nb = Int(nb_)
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var t = b * OCSVM_TPB + tid
    if t < n:
        if t == Int(st.unsafe_load(S_PI)):
            alpha.unsafe_store(t, sf.unsafe_load(0))
        elif t == Int(st.unsafe_load(S_PJ)):
            alpha.unsafe_store(t, sf.unsafe_load(1))
    var go = st.unsafe_load(S_STOP) == Int32(0) and Int(st.unsafe_load(S_IT)) < Int(max_iter_)
    if b == 0 and tid == 0:
        st.unsafe_store(S_GO, Int32(1) if go else Int32(0))
    if not go:
        return
    var rv = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var rg = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var rv2 = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri2 = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var bv = _ninf()
    var bi = Int32(-1)
    var k = tid
    while k < nb:
        if _takes_max(bv, bi, p1v.unsafe_load(k), p1i.unsafe_load(k)):
            bv = p1v.unsafe_load(k)
            bi = p1i.unsafe_load(k)
        k += OCSVM_TPB
    rv[unsafe_offset=tid] = bv
    ri[unsafe_offset=tid] = bi
    _xn_barrier()
    var w = OCSVM_TPB // 2
    while w > 0:
        if tid < w:
            if _takes_max(rv[unsafe_offset=tid], ri[unsafe_offset=tid], rv[unsafe_offset=tid + w], ri[unsafe_offset=tid + w]):
                rv[unsafe_offset=tid] = rv[unsafe_offset=tid + w]
                ri[unsafe_offset=tid] = ri[unsafe_offset=tid + w]
        _xn_barrier()
        w //= 2
    var gmax = rv[unsafe_offset=0]
    var gi = Int(ri[unsafe_offset=0])
    _xn_barrier()
    var ov = _pinf()
    var oi = Int32(-1)
    var og = Float32(0)
    var mv = _ninf()
    var mi = Int32(-1)
    if gi >= 0 and t < n and alpha.unsafe_load(t) > Float32(0):
        var gjv = g.unsafe_load(t)
        if gjv >= _ninf():
            mv = gjv
            mi = Int32(t)
        if _add(gmax, gjv) > Float32(0):
            var obj = ocsvm_obj(gmax, gjv, q.unsafe_load(gi * n + gi), q.unsafe_load(t * n + t), q.unsafe_load(gi * n + t))
            if obj <= _pinf():
                ov = obj
                oi = Int32(t)
                og = gjv
    rv[unsafe_offset=tid] = ov
    ri[unsafe_offset=tid] = oi
    rg[unsafe_offset=tid] = og
    rv2[unsafe_offset=tid] = mv
    ri2[unsafe_offset=tid] = mi
    _xn_barrier()
    w = OCSVM_TPB // 2
    while w > 0:
        if tid < w:
            if _takes_min(rv[unsafe_offset=tid], ri[unsafe_offset=tid], rv[unsafe_offset=tid + w], ri[unsafe_offset=tid + w]):
                rv[unsafe_offset=tid] = rv[unsafe_offset=tid + w]
                ri[unsafe_offset=tid] = ri[unsafe_offset=tid + w]
                rg[unsafe_offset=tid] = rg[unsafe_offset=tid + w]
            if _takes_max(rv2[unsafe_offset=tid], ri2[unsafe_offset=tid], rv2[unsafe_offset=tid + w], ri2[unsafe_offset=tid + w]):
                rv2[unsafe_offset=tid] = rv2[unsafe_offset=tid + w]
                ri2[unsafe_offset=tid] = ri2[unsafe_offset=tid + w]
        _xn_barrier()
        w //= 2
    if tid == 0:
        p2v.unsafe_store(b, rv[unsafe_offset=0])
        p2i.unsafe_store(b, ri[unsafe_offset=0])
        p2g.unsafe_store(b, rg[unsafe_offset=0])
        p3v.unsafe_store(b, rv2[unsafe_offset=0])
        p3i.unsafe_store(b, ri2[unsafe_offset=0])


def ocsvm_step2_kernel(
    q: FP, cv: FP, alpha: FP, g: FP, st: IP, sf: FP, p1v: FP, p1i: IP,
    p2v: FP, p2i: IP, p2g: FP, p3v: FP, p3i: IP, n_: Int64, nb_: Int64, eps: Float32,
    n1v: FP, n1i: IP,
):
    """OCSVM_CLS2_2L: `ocsvm_step_kernel`, then this block's sel_i partial of
    the NEXT iteration into (n1v, n1i) (the other ping-pong buffer, never
    the one this launch folds): its samples' gradients are updated by their
    own threads here and their alphas are alpha with the step's pair."""
    if st.unsafe_load(S_GO) == Int32(0):
        return
    var n = Int(n_)
    var nb = Int(nb_)
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var t = b * OCSVM_TPB + tid
    var rv = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var rg = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var rv2 = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri2 = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var rv3 = stack_allocation[OCSVM_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ri3 = stack_allocation[OCSVM_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var av = _ninf()
    var ai_ = Int32(-1)
    var ov = _pinf()
    var oi = Int32(-1)
    var og = Float32(0)
    var mv = _ninf()
    var mi = Int32(-1)
    var k = tid
    while k < nb:
        if _takes_max(av, ai_, p1v.unsafe_load(k), p1i.unsafe_load(k)):
            av = p1v.unsafe_load(k)
            ai_ = p1i.unsafe_load(k)
        if _takes_min(ov, oi, p2v.unsafe_load(k), p2i.unsafe_load(k)):
            ov = p2v.unsafe_load(k)
            oi = p2i.unsafe_load(k)
            og = p2g.unsafe_load(k)
        if _takes_max(mv, mi, p3v.unsafe_load(k), p3i.unsafe_load(k)):
            mv = p3v.unsafe_load(k)
            mi = p3i.unsafe_load(k)
        k += OCSVM_TPB
    rv[unsafe_offset=tid] = av
    ri[unsafe_offset=tid] = ai_
    rv2[unsafe_offset=tid] = ov
    ri2[unsafe_offset=tid] = oi
    rg[unsafe_offset=tid] = og
    rv3[unsafe_offset=tid] = mv
    ri3[unsafe_offset=tid] = mi
    _xn_barrier()
    var w = OCSVM_TPB // 2
    while w > 0:
        if tid < w:
            if _takes_max(rv[unsafe_offset=tid], ri[unsafe_offset=tid], rv[unsafe_offset=tid + w], ri[unsafe_offset=tid + w]):
                rv[unsafe_offset=tid] = rv[unsafe_offset=tid + w]
                ri[unsafe_offset=tid] = ri[unsafe_offset=tid + w]
            if _takes_min(rv2[unsafe_offset=tid], ri2[unsafe_offset=tid], rv2[unsafe_offset=tid + w], ri2[unsafe_offset=tid + w]):
                rv2[unsafe_offset=tid] = rv2[unsafe_offset=tid + w]
                ri2[unsafe_offset=tid] = ri2[unsafe_offset=tid + w]
                rg[unsafe_offset=tid] = rg[unsafe_offset=tid + w]
            if _takes_max(rv3[unsafe_offset=tid], ri3[unsafe_offset=tid], rv3[unsafe_offset=tid + w], ri3[unsafe_offset=tid + w]):
                rv3[unsafe_offset=tid] = rv3[unsafe_offset=tid + w]
                ri3[unsafe_offset=tid] = ri3[unsafe_offset=tid + w]
        _xn_barrier()
        w //= 2
    var gmax = rv[unsafe_offset=0]
    var gi = Int(ri[unsafe_offset=0])
    var gj = Int(ri2[unsafe_offset=0])
    var g_j = rg[unsafe_offset=0]
    var gmax2 = _ninf()
    if Int(ri3[unsafe_offset=0]) >= 0:
        gmax2 = rv3[unsafe_offset=0]
    if gi < 0 or gj < 0 or _add(gmax, gmax2) < eps:
        if b == 0 and tid == 0:
            st.unsafe_store(S_STOP, Int32(1))
        return
    var old_ai = alpha.unsafe_load(gi)
    var old_aj = alpha.unsafe_load(gj)
    var a = ocsvm_pair(q, cv, n, gi, gj, old_ai, old_aj, -gmax, g_j)
    var dai = _sub(a[0], old_ai)
    var daj = _sub(a[1], old_aj)
    if t < n:
        ocsvm_g_step(q, g, n, gi, gj, dai, daj, t)
    if b == 0 and tid == 0:
        st.unsafe_store(S_IT, st.unsafe_load(S_IT) + Int32(1))
        st.unsafe_store(S_PI, Int32(gi))
        st.unsafe_store(S_PJ, Int32(gj))
        sf.unsafe_store(0, a[0])
        sf.unsafe_store(1, a[1])
    # ---- the next iteration's sel_i partial (`ocsvm_sel_i_kernel`'s scan) --
    var bv = _ninf()
    var bi = Int32(-1)
    if t < n:
        var at: Float32
        if t == gi:
            at = a[0]
        elif t == gj:
            at = a[1]
        else:
            at = alpha.unsafe_load(t)
        if at < cv.unsafe_load(t):
            var ng = -g.unsafe_load(t)
            if ng >= _ninf():
                bv = ng
                bi = Int32(t)
    _xn_barrier()
    rv[unsafe_offset=tid] = bv
    ri[unsafe_offset=tid] = bi
    _xn_barrier()
    w = OCSVM_TPB // 2
    while w > 0:
        if tid < w:
            if _takes_max(rv[unsafe_offset=tid], ri[unsafe_offset=tid], rv[unsafe_offset=tid + w], ri[unsafe_offset=tid + w]):
                rv[unsafe_offset=tid] = rv[unsafe_offset=tid + w]
                ri[unsafe_offset=tid] = ri[unsafe_offset=tid + w]
        _xn_barrier()
        w //= 2
    if tid == 0:
        n1v.unsafe_store(b, rv[unsafe_offset=0])
        n1i.unsafe_store(b, ri[unsafe_offset=0])


def ocsvm_rho_part_kernel(g: FP, alpha: FP, cv: FP, pf: FP, pc: IP, n_: Int64):
    var t = _tid()
    if t < xn_fold_blocks(Int(n_)):
        ocsvm_rho_part_item(t, g, alpha, cv, pf, pc, Int(n_))


def ocsvm_rho_level_kernel(pf: FP, pc: IP, info: FP, nb_: Int64, stride_: Int64):
    """One level of the rho partials' pairwise tree, one thread per item
    (`ocsvm_rho_level_item`); was one thread walking all n / 2048 partials
    (lane serial-cleanup, 2026-10-07)."""
    var t = _tid()
    if t < ocsvm_rho_level_items(Int(nb_), Int(stride_)):
        ocsvm_rho_level_item(t, pf, pc, info, Int(nb_), Int(stride_))


def op_ocsvm(q: Int, cv: Int, alpha: Int, info: Int, iters: Int, n: Int, eps: Float32, max_iter: Int) raises:
    var ctx = xn_ctx()
    var d_q = _buf(ctx, q, n * n, True)
    _ocsvm_solve(ctx, d_q, cv, alpha, info, iters, n, eps, max_iter)
    _ = d_q^
    _ = ctx^


def op_ocsvm_x(
    x: Int, cv: Int, alpha: Int, info: Int, iters: Int, n: Int, d: Int, kind: Int, gamma: Float32,
    coef0: Float32, degree: Int, eps: Float32, max_iter: Int,
) raises:
    """OCSVM_CLS2_RES: `op_ocsvm` over the Gram of the n x d rows at `x`
    formed on the device by the kernel the Python side would have run
    (`kernel_kernel`): the same words, never downloaded."""
    comptime if not OCSVM_X_ON:
        raise Error("x_neighbors: op_ocsvm_x is off in this build (neither FAST + Apple nor IDENTICAL)")
    else:
        var ctx = xn_ctx()
        var d_x = _buf(ctx, x, n * d, True)
        var d_q = _buf(ctx, 0, n * n, False)
        # x and y are the same rows: one pointer passed twice (not two
        # mutable borrows of one buffer)
        var px = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[kernel_kernel](
            px, px, d_q.unsafe_ptr(), Int64(n), Int64(n), Int64(d), Int64(kind),
            gamma, coef0, Int64(degree),
            grid_dim=_grid(n * n), block_dim=(BLOCK if n * n > 1 else 1),
        )
        _ocsvm_solve(ctx, d_q, cv, alpha, info, iters, n, eps, max_iter)
        _ = d_q^
        _ = d_x^
        _ = ctx^


def oci_part_kernel(cv: FP, ph: FP, pl: FP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < oci_chunks(n):
        oci_part_item(t, cv, ph, pl, n)


def oci_scan_kernel(ph: FP, pl: FP, oh: FP, ol: FP, n_: Int64, nu_hi: Float32, nu_lo: Float32):
    var n = Int(n_)
    var t = _tid()
    if t < oci_chunks(n) + 1:
        oci_scan_item(t, ph, pl, oh, ol, n, nu_hi, nu_lo)


def oci_alpha_kernel(cv: FP, oh: FP, ol: FP, alpha: FP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < n:
        oci_alpha_item(t, cv, oh, ol, alpha, n)


def op_ocsvm_alpha_init(cv: Int, alpha: Int, n: Int, nu_hi: Float32, nu_lo: Float32) raises:
    """libsvm's solve_one_class start on the device (x_neighbors/ocsvm_init.mojo):
    three launches, alpha (n float32) downloaded."""
    if n <= 0:
        return
    var ctx = xn_ctx()
    var nc = oci_chunks(n)
    var d_cv = _buf(ctx, cv, n, True)
    var d_alpha = _buf(ctx, 0, n, False)
    var d_ph = _buf(ctx, 0, nc, False)
    var d_pl = _buf(ctx, 0, nc, False)
    var d_oh = _buf(ctx, 0, nc + 1, False)
    var d_ol = _buf(ctx, 0, nc + 1, False)
    ctx.enqueue_function[oci_part_kernel](
        d_cv.unsafe_ptr(), d_ph.unsafe_ptr(), d_pl.unsafe_ptr(), Int64(n),
        grid_dim=_grid(nc), block_dim=(BLOCK if nc > 1 else 1),
    )
    ctx.enqueue_function[oci_scan_kernel](
        d_ph.unsafe_ptr(), d_pl.unsafe_ptr(), d_oh.unsafe_ptr(), d_ol.unsafe_ptr(), Int64(n), nu_hi, nu_lo,
        grid_dim=_grid(nc + 1), block_dim=BLOCK,
    )
    ctx.enqueue_function[oci_alpha_kernel](
        d_cv.unsafe_ptr(), d_oh.unsafe_ptr(), d_ol.unsafe_ptr(), d_alpha.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_alpha, alpha, n)
    ctx.synchronize()
    _ = d_cv^
    _ = d_alpha^
    _ = d_ph^
    _ = d_pl^
    _ = d_oh^
    _ = d_ol^
    _ = ctx^


def unit_ff_kernel(v: FP, oh: FP, ol: FP, res: FP, info: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < n:
        unit_ff_item(t, v, oh, ol, res, info, n)


def op_unit_ff(v: Int, res: Int, info: Int, n: Int) raises:
    """res = v / sum(v) on the device (x_neighbors/ocsvm_init.mojo XN_UNIT_DEV);
    info (int32 x 2): any negative value, a zero sum."""
    var pinfo = IP(unsafe_from_address=info)
    pinfo.unsafe_store(0, Int32(0))
    pinfo.unsafe_store(1, Int32(0))
    if n <= 0:
        pinfo.unsafe_store(1, Int32(1))
        return
    var ctx = xn_ctx()
    var nc = oci_chunks(n)
    var d_v = _buf(ctx, v, n, True)
    var d_res = _buf(ctx, 0, n, False)
    var d_info = _buf_i(ctx, info, 2, True)
    var d_ph = _buf(ctx, 0, nc, False)
    var d_pl = _buf(ctx, 0, nc, False)
    var d_oh = _buf(ctx, 0, nc + 1, False)
    var d_ol = _buf(ctx, 0, nc + 1, False)
    ctx.enqueue_function[oci_part_kernel](
        d_v.unsafe_ptr(), d_ph.unsafe_ptr(), d_pl.unsafe_ptr(), Int64(n),
        grid_dim=_grid(nc), block_dim=(BLOCK if nc > 1 else 1),
    )
    ctx.enqueue_function[oci_scan_kernel](
        d_ph.unsafe_ptr(), d_pl.unsafe_ptr(), d_oh.unsafe_ptr(), d_ol.unsafe_ptr(), Int64(n),
        Float32(1), Float32(0),
        grid_dim=_grid(nc + 1), block_dim=BLOCK,
    )
    ctx.enqueue_function[unit_ff_kernel](
        d_v.unsafe_ptr(), d_oh.unsafe_ptr(), d_ol.unsafe_ptr(), d_res.unsafe_ptr(), d_info.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, n)
    _down_i(ctx, d_info, info, 2)
    ctx.synchronize()
    _ = d_v^
    _ = d_res^
    _ = d_info^
    _ = d_ph^
    _ = d_pl^
    _ = d_oh^
    _ = d_ol^
    _ = ctx^


def _ocsvm_solve(
    ctx: DeviceContext, mut d_q: DeviceBuffer[DType.float32], cv: Int, alpha: Int, info: Int, iters: Int,
    n: Int, eps: Float32, max_iter: Int,
) raises:
    """`op_ocsvm`'s solve over the device Gram `d_q`."""
    var nb = (n + OCSVM_TPB - 1) // OCSVM_TPB if n > 0 else 1
    var nf = xn_fold_blocks(n)
    var d_cv = _buf(ctx, cv, n, True)
    var d_alpha = _buf(ctx, alpha, n, True)
    var d_g = _buf(ctx, 0, n, False)
    var d_info = _buf(ctx, info, 1, False)
    var d_st = _buf_i(ctx, 0, S_LEN, False)
    var d_sf = _buf(ctx, 0, 2, False)
    var d_p1v = _buf(ctx, 0, nb, False)
    var d_p1i = _buf_i(ctx, 0, nb, False)
    var d_p2v = _buf(ctx, 0, nb, False)
    var d_p2i = _buf_i(ctx, 0, nb, False)
    var d_p2g = _buf(ctx, 0, nb, False)
    var d_p3v = _buf(ctx, 0, nb, False)
    var d_p3i = _buf_i(ctx, 0, nb, False)
    var d_pf = _buf(ctx, 0, 3 * nf, False)
    var d_pc = _buf_i(ctx, 0, nf, False)
    ctx.enqueue_function[ocsvm_g0_kernel](
        d_q.unsafe_ptr(), d_alpha.unsafe_ptr(), d_g.unsafe_ptr(), d_st.unsafe_ptr(), d_sf.unsafe_ptr(), Int64(n),
        grid_dim=nb, block_dim=OCSVM_TPB,
    )
    var h_st = List[Int32](length=S_LEN, fill=Int32(0))
    comptime if OCSVM_CLS2_2L:
        # the ping-pong partner of (p1v, p1i)
        var d_q1v = _buf(ctx, 0, nb, False)
        var d_q1i = _buf_i(ctx, 0, nb, False)
        ctx.enqueue_function[ocsvm_sel_i_kernel](
            d_cv.unsafe_ptr(), d_alpha.unsafe_ptr(), d_g.unsafe_ptr(), d_st.unsafe_ptr(), d_sf.unsafe_ptr(),
            d_p1v.unsafe_ptr(), d_p1i.unsafe_ptr(), Int64(n), Int64(max_iter),
            grid_dim=nb, block_dim=OCSVM_TPB,
        )
        var pa_v = d_p1v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pa_i = d_p1i.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pb_v = d_q1v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pb_i = d_q1i.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var par = 0
        while True:
            for _c in range(OCSVM_CHUNK_RUN):
                var cv_ = pa_v if par == 0 else pb_v
                var ci_ = pa_i if par == 0 else pb_i
                var nv_ = pb_v if par == 0 else pa_v
                var ni_ = pb_i if par == 0 else pa_i
                ctx.enqueue_function[ocsvm_sel_j2_kernel](
                    d_q.unsafe_ptr(), d_alpha.unsafe_ptr(), d_g.unsafe_ptr(), d_st.unsafe_ptr(), d_sf.unsafe_ptr(),
                    cv_, ci_, d_p2v.unsafe_ptr(), d_p2i.unsafe_ptr(), d_p2g.unsafe_ptr(),
                    d_p3v.unsafe_ptr(), d_p3i.unsafe_ptr(), Int64(n), Int64(nb), Int64(max_iter),
                    grid_dim=nb, block_dim=OCSVM_TPB,
                )
                ctx.enqueue_function[ocsvm_step2_kernel](
                    d_q.unsafe_ptr(), d_cv.unsafe_ptr(), d_alpha.unsafe_ptr(), d_g.unsafe_ptr(), d_st.unsafe_ptr(),
                    d_sf.unsafe_ptr(), cv_, ci_, d_p2v.unsafe_ptr(), d_p2i.unsafe_ptr(),
                    d_p2g.unsafe_ptr(), d_p3v.unsafe_ptr(), d_p3i.unsafe_ptr(), Int64(n), Int64(nb), eps,
                    nv_, ni_, grid_dim=nb, block_dim=OCSVM_TPB,
                )
                par = 1 - par
            ctx.enqueue_copy(dst_ptr=h_st.unsafe_ptr(), src_buf=d_st)
            ctx.synchronize()
            if h_st[S_STOP] != Int32(0) or Int(h_st[S_IT]) >= max_iter:
                break
        _ = d_q1v^
        _ = d_q1i^
    while not OCSVM_CLS2_2L:
        for _c in range(OCSVM_CHUNK_RUN):
            ctx.enqueue_function[ocsvm_sel_i_kernel](
                d_cv.unsafe_ptr(), d_alpha.unsafe_ptr(), d_g.unsafe_ptr(), d_st.unsafe_ptr(), d_sf.unsafe_ptr(),
                d_p1v.unsafe_ptr(), d_p1i.unsafe_ptr(), Int64(n), Int64(max_iter),
                grid_dim=nb, block_dim=OCSVM_TPB,
            )
            ctx.enqueue_function[ocsvm_sel_j_kernel](
                d_q.unsafe_ptr(), d_alpha.unsafe_ptr(), d_g.unsafe_ptr(), d_st.unsafe_ptr(),
                d_p1v.unsafe_ptr(), d_p1i.unsafe_ptr(), d_p2v.unsafe_ptr(), d_p2i.unsafe_ptr(), d_p2g.unsafe_ptr(),
                d_p3v.unsafe_ptr(), d_p3i.unsafe_ptr(), Int64(n), Int64(nb),
                grid_dim=nb, block_dim=OCSVM_TPB,
            )
            ctx.enqueue_function[ocsvm_step_kernel](
                d_q.unsafe_ptr(), d_cv.unsafe_ptr(), d_alpha.unsafe_ptr(), d_g.unsafe_ptr(), d_st.unsafe_ptr(),
                d_sf.unsafe_ptr(), d_p1v.unsafe_ptr(), d_p1i.unsafe_ptr(), d_p2v.unsafe_ptr(), d_p2i.unsafe_ptr(),
                d_p2g.unsafe_ptr(), d_p3v.unsafe_ptr(), d_p3i.unsafe_ptr(), Int64(n), Int64(nb), eps,
                grid_dim=nb, block_dim=OCSVM_TPB,
            )
        # the convergence check: the stop flag and the iteration count
        ctx.enqueue_copy(dst_ptr=h_st.unsafe_ptr(), src_buf=d_st)
        ctx.synchronize()
        if h_st[S_STOP] != Int32(0) or Int(h_st[S_IT]) >= max_iter:
            break
    ctx.enqueue_function[ocsvm_commit_kernel](
        d_alpha.unsafe_ptr(), d_st.unsafe_ptr(), d_sf.unsafe_ptr(), Int64(n),
        grid_dim=nb, block_dim=OCSVM_TPB,
    )
    ctx.enqueue_function[ocsvm_rho_part_kernel](
        d_g.unsafe_ptr(), d_alpha.unsafe_ptr(), d_cv.unsafe_ptr(), d_pf.unsafe_ptr(), d_pc.unsafe_ptr(), Int64(n),
        grid_dim=_grid(nf), block_dim=(BLOCK if nf > 1 else 1),
    )
    # The partials fold in a fixed pairwise tree, one launch per level over
    # that level's items (log2(nf) launches, each parallel); the last
    # level's item 0 writes rho. The host's ocsvm_rho runs the same items.
    var stride = 1
    while True:
        var items = ocsvm_rho_level_items(nf, stride)
        ctx.enqueue_function[ocsvm_rho_level_kernel](
            d_pf.unsafe_ptr(), d_pc.unsafe_ptr(), d_info.unsafe_ptr(), Int64(nf), Int64(stride),
            grid_dim=_grid(items), block_dim=(BLOCK if items > 1 else 1),
        )
        if ocsvm_rho_levels_done(nf, stride):
            break
        stride *= 2
    _down(ctx, d_alpha, alpha, n)
    _down(ctx, d_info, info, 1)
    ctx.synchronize()
    IP(unsafe_from_address=iters).unsafe_store(0, h_st[S_IT])
    _ = d_cv^
    _ = d_alpha^
    _ = d_g^
    _ = d_info^
    _ = d_st^
    _ = d_sf^
    _ = d_p1v^
    _ = d_p1i^
    _ = d_p2v^
    _ = d_p2i^
    _ = d_p2g^
    _ = d_p3v^
    _ = d_p3i^
    _ = d_pf^
    _ = d_pc^
    _ = h_st^
