# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fast-only routes of the coordinate descent, cut from solver/impl/cd.mojo, which imports this module only inside
compile-time branches that are False in every identical build. Two routes, each a whole routine:

1. `cd_fast_grid_fit` (Apple; `cd_fit_traced`'s `comptime if CD_FAST_GRAM` branch): the grid kernels of the Gram path
   (the column sums and means of [X ; y], the centered Gram by tile pairs and chunks, its reduction), one readback,
   and the sweeps over the p-sized words. CD_FAST_GRAM, its reasoning and its TOMBSTONE lines are in
   solver/impl/cd.mojo.
2. `cd_fast_covariance_route` (every other `fast` build; its `comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL`
   branch): whether the fit takes the covariance form (`cd_fast_covariance_fit`), and the fit. Several devices always
   take it; one device takes it only under the experiment define below.

What both share with the identical routes (the stopping rule, the duality gap, the soft-threshold's floor and guard, the
draws, the Gram route rule) is imported from leaves (cd_stop.mojo, cd_selection.mojo, cd_gram_rule.mojo), never from
cd.mojo, so an edit here reaches no identical build."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.sys.compile import is_defined

from checks.numerics import identical_mul64
from core.device_plan import DevicePlan
from gemm.gemm import fast_gram_output_rows, gemm_nt, gemv_n
from solver.impl.cd_gram_rule import CD_PRECOMPUTE_FALSE, CD_PRECOMPUTE_GIVEN, cd_idn_gram_shape
from solver.impl.cd_selection import cd_fill_random_order, cd_random_coordinate, cd_seed_word
from solver.impl.cd_stop import (
    CD_IDN_GRAM_EPOCHS, CD_IDN_GRAM_POLL, CD_SQUARED_GUARD, cd_gap_gram, cd_gap_value, cd_l1_floor, cd_label_norm2,
    cd_sweep_candidate,
)
from solver.impl.linalg.axpy import axpy_device_alpha

#: -D MOJOLEARN_CD_FAST_GRAM_SWEEPS (default off; A/B pending, docs/apple-fast/EXPERIMENTS.md): a `fast` fit on ONE
#: device takes the covariance form where the identical fit takes its Gram sweeps (`cd_idn_gram_shape`, the one rule:
#: precompute=True and a given Gram matrix at every width, 'auto' where the Gram costs no more work than the rows'
#: sweeps, False never) in place of the row sweeps, whose every coordinate reads a column and the residual. A given
#: matrix is then read in place of X^T X, on several devices too. Off, every fit takes the route it took before.
comptime CD_FAST_GRAM_SWEEPS = is_defined["MOJOLEARN_CD_FAST_GRAM_SWEEPS"]()

comptime CD_GG_TPB = 256
comptime CD_GG_CH = 8192
comptime CD_GG_TS = 32
comptime CD_GG_RB = 32


@always_inline
def _cd_gg_pair(pr: Int, nt: Int) -> Tuple[Int, Int]:
    """The pr-th upper tile pair (tj <= tk), row-major."""
    var q = pr
    var tj = 0
    while q >= nt - tj:
        q -= nt - tj
        tj += 1
    return (tj, tj + q)


@always_inline
def _cd_gg_cell(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n: Int,
    p: Int,
    i: Int,
    c: Int,
    rowmajor: Bool,
) -> Float32:
    """[X ; y] at (row i, column c): X column-major (c * n + i) or row-major
    (i * p + c); column p is y."""
    if c < p:
        if rowmajor:
            return x[unsafe_offset=i * p + c]
        return x[unsafe_offset=c * n + i]
    return y[unsafe_offset=i]


def cd_grid_sums_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    part_s: MutPointer[Float32, MutAnyOrigin],
    p_in: Int32,
    n_in: Int32,
    rowmajor_in: Int32,
):
    """Chunk block_idx.x: the column sums of [X ; y] over its rows, a thread
    per column (MOJOLEARN_CD_FAST_ROWMAJOR's means)."""
    var p = Int(p_in)
    var m = p + 1
    var n = Int(n_in)
    var rowmajor = rowmajor_in != 0
    var ch = Int(block_idx.x)
    var lo = ch * CD_GG_CH
    var cnt = n - lo
    if cnt > CD_GG_CH:
        cnt = CD_GG_CH
    var c = Int(thread_idx.x)
    while c < m:
        var acc = Float32(0)
        for r in range(cnt):
            acc += _cd_gg_cell(x, y, n, p, lo + r, c, rowmajor)
        part_s[unsafe_offset=ch * m + c] = acc
        c += CD_GG_TPB


def cd_grid_means_kernel(
    part_s: MutPointer[Float32, MutAnyOrigin],
    mu: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    nch_in: Int32,
    n_in: Int32,
):
    """Thread c: the mean of column c of [X ; y] from the chunk sums."""
    var m = Int(m_in)
    var c = Int(block_idx.x) * CD_GG_TPB + Int(thread_idx.x)
    if c < m:
        var s = Float32(0)
        for ch in range(Int(nch_in)):
            s += part_s[unsafe_offset=ch * m + c]
        mu[unsafe_offset=c] = s / Float32(Int(n_in))


def cd_grid_gram_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    mu: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    p_in: Int32,
    n_in: Int32,
    rowmajor_in: Int32,
    npairs_in: Int32,
    nt_in: Int32,
):
    """Block b: tile pair b % npairs of chunk b // npairs of
    ([X ; y] - mu)^T ([X ; y] - mu) over the chunk's rows; 4 cells a thread.
    `mu` is zero where the columns are centered already."""
    var p = Int(p_in)
    var m = p + 1
    var n = Int(n_in)
    var rowmajor = rowmajor_in != 0
    var npairs = Int(npairs_in)
    var b = Int(block_idx.x)
    var pr = b % npairs
    var ch = b // npairs
    var tjk = _cd_gg_pair(pr, Int(nt_in))
    var j0 = tjk[0] * CD_GG_TS
    var k0 = tjk[1] * CD_GG_TS
    var lo = ch * CD_GG_CH
    var cnt = n - lo
    if cnt > CD_GG_CH:
        cnt = CD_GG_CH
    var tid = Int(thread_idx.x)
    var sa = stack_allocation[
        CD_GG_RB * CD_GG_TS, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var sb = stack_allocation[
        CD_GG_RB * CD_GG_TS, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    var r = tid // 8
    var c0 = (tid % 8) * 4
    var acc = SIMD[DType.float32, 4](0)
    var rb = 0
    while rb < cnt:
        comptime for u in range((CD_GG_RB * CD_GG_TS) // CD_GG_TPB):
            var e = tid + u * CD_GG_TPB
            # row-major X: neighbouring threads read neighbouring columns of
            # one row; column-major X: neighbouring rows of one column
            var rr = e // CD_GG_TS if rowmajor else e % CD_GG_RB
            var cc = e % CD_GG_TS if rowmajor else e // CD_GG_RB
            var row = rb + rr
            var va = Float32(0)
            var vb = Float32(0)
            if row < cnt:
                var i = lo + row
                var ja = j0 + cc
                var kb = k0 + cc
                if ja < m:
                    va = _cd_gg_cell(x, y, n, p, i, ja, rowmajor) - mu[unsafe_offset=ja]
                if kb < m:
                    vb = _cd_gg_cell(x, y, n, p, i, kb, rowmajor) - mu[unsafe_offset=kb]
            sa[unsafe_offset=rr * CD_GG_TS + cc] = va
            sb[unsafe_offset=rr * CD_GG_TS + cc] = vb
        barrier()
        comptime for rr in range(CD_GG_RB):
            var a = sa[unsafe_offset=rr * CD_GG_TS + r]
            var bv = (sb.unsafe_offset(rr * CD_GG_TS).unsafe_offset(c0)).unsafe_load[width=4]()
            acc += a * bv
        barrier()
        rb += CD_GG_RB
    var o = b * (CD_GG_TS * CD_GG_TS) + r * CD_GG_TS + c0
    comptime for e in range(4):
        part[unsafe_offset=o + e] = acc[e]


def cd_grid_gram_red_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    gram: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    nch_in: Int32,
    npairs_in: Int32,
    nt_in: Int32,
):
    """Thread (pair, cell): the Gram cell summed over the chunks, both
    triangles of the m x m result."""
    var m = Int(m_in)
    var npairs = Int(npairs_in)
    comptime TT = CD_GG_TS * CD_GG_TS
    var t = Int(block_idx.x) * CD_GG_TPB + Int(thread_idx.x)
    if t < npairs * TT:
        var pr = t // TT
        var cell = t - pr * TT
        var tjk = _cd_gg_pair(pr, Int(nt_in))
        var j = tjk[0] * CD_GG_TS + cell // CD_GG_TS
        var k = tjk[1] * CD_GG_TS + cell % CD_GG_TS
        if j < m and k < m:
            var s = Float32(0)
            for ch in range(Int(nch_in)):
                s += part[unsafe_offset=(ch * npairs + pr) * TT + cell]
            gram[unsafe_offset=j * m + k] = s
            gram[unsafe_offset=k * m + j] = s


def cd_fast_grid_fit(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut labels: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32],
    fit_intercept: Bool,
    epochs: Int,
    l1_alpha: Float32,
    l2_alpha: Float32,
    tol: Float32,
    positive: Bool,
    warm: Bool,
    shuffle: Bool,
    seed: Int,
    row_major: Bool,
    mut order: List[Int],
) raises -> Tuple[Int, Float64, Float64]:
    """The fit on the grid Gram (cut from `cd_fit_traced`, statement for statement): returns (n_iter, the last duality
    gap, the intercept of a row-major design's fit, 0 for a column-major one, whose caller centered the columns).
    `order` holds n_cols entries, the cyclic order at entry; a random fit draws each epoch's visits into it."""
    var n_iter = 0
    var gap = 0.0
    var rm_intercept = 0.0
    var p = n_cols
    var p1 = p + 1
    var gsum = List[Float64](capacity=p1 * p1)
    for _ in range(p1 * p1):
        gsum.append(0.0)
    var gmu = List[Float64](capacity=p1)
    # lane/apple-fast-linear: the product on the grid (the banner in
    # solver/impl/cd.mojo); row_major also takes the means from the chunks
    # and centers the tiles at them
    var nch = (n_rows + CD_GG_CH - 1) // CD_GG_CH
    var nt = (p1 + CD_GG_TS - 1) // CD_GG_TS
    var npairs = nt * (nt + 1) // 2
    var rm = Int32(1) if row_major else Int32(0)
    var dps = ctx.enqueue_create_buffer[DType.float32](nch * p1)
    var dmu = ctx.enqueue_create_buffer[DType.float32](p1)
    var dpg = ctx.enqueue_create_buffer[DType.float32](
        nch * npairs * CD_GG_TS * CD_GG_TS
    )
    var dgram = ctx.enqueue_create_buffer[DType.float32](p1 * p1)
    var hgram = ctx.enqueue_create_host_buffer[DType.float32](p1 * p1)
    var hmu = ctx.enqueue_create_host_buffer[DType.float32](p1)
    if row_major and fit_intercept:
        ctx.enqueue_function[cd_grid_sums_kernel](
            x.unsafe_ptr(), labels.unsafe_ptr(), dps.unsafe_ptr(),
            Int32(p), Int32(n_rows), rm,
            grid_dim=(nch, 1, 1), block_dim=(CD_GG_TPB, 1, 1),
        )
        ctx.enqueue_function[cd_grid_means_kernel](
            dps.unsafe_ptr(), dmu.unsafe_ptr(), Int32(p1), Int32(nch),
            Int32(n_rows),
            grid_dim=((p1 + CD_GG_TPB - 1) // CD_GG_TPB, 1, 1),
            block_dim=(CD_GG_TPB, 1, 1),
        )
    else:
        # the columns are centered already (pre_process_data),
        # or there is no intercept to center for
        ctx.enqueue_memset(dmu, Float32(0.0))
    ctx.enqueue_function[cd_grid_gram_kernel](
        x.unsafe_ptr(), labels.unsafe_ptr(), dmu.unsafe_ptr(),
        dpg.unsafe_ptr(), Int32(p), Int32(n_rows), rm, Int32(npairs),
        Int32(nt),
        grid_dim=(nch * npairs, 1, 1), block_dim=(CD_GG_TPB, 1, 1),
    )
    ctx.enqueue_function[cd_grid_gram_red_kernel](
        dpg.unsafe_ptr(), dgram.unsafe_ptr(), Int32(p1), Int32(nch),
        Int32(npairs), Int32(nt),
        grid_dim=(
            (npairs * CD_GG_TS * CD_GG_TS + CD_GG_TPB - 1) // CD_GG_TPB, 1, 1
        ),
        block_dim=(CD_GG_TPB, 1, 1),
    )
    ctx.enqueue_copy(dst_buf=hgram, src_buf=dgram)
    ctx.enqueue_copy(dst_buf=hmu, src_buf=dmu)
    ctx.synchronize()
    for q in range(p1 * p1):
        gsum[q] = Float64(hgram.unsafe_ptr().unsafe_load(q))
    for q in range(p1):
        gmu.append(Float64(hmu.unsafe_ptr().unsafe_load(q)))
    _ = dps^
    _ = dmu^
    _ = dpg^
    _ = dgram^
    _ = hgram^
    _ = hmu^
    var G = List[Float64](capacity=p * p)
    var c = List[Float64](capacity=p)
    for a in range(p):
        for b in range(p):
            G.append(gsum[a * p1 + b])
        c.append(gsum[a * p1 + p])
    var w = List[Float64](capacity=p)
    var sq = List[Float64](capacity=p)
    for j in range(p):
        w.append(0.0)
        sq.append(G[j * p + j] + Float64(l2_alpha))
    var l1 = Float64(l1_alpha)
    # lane w643: the negative branch's floor (-l1, or below every finite float64 under positive), once per fit
    var l1_lo = -1.7976931348623157e308 if positive else -l1
    var tol64 = Float64(tol)
    # scikit-learn's stopping rule (lane w520-s1a): c stays X^T r = q - G w; q0 = X^T y and ||y||^2 are the
    # Gram's last column and corner (the centered [X | y] moments), so a check reads no row
    var q0 = c.copy()
    var yy_g = gsum[p * p1 + p]
    if warm:
        # lane w659 (warm_start=True): w starts at the caller's coefficients (one download of p words) and
        # c = X^T y - G w, the invariant the sweeps keep (c = X^T r), set once by the sweep's own update
        # statement per nonzero coefficient; a cold fit keeps w = 0, c = q0
        var hw0 = ctx.enqueue_create_host_buffer[DType.float32](p)
        ctx.enqueue_copy(dst_ptr=hw0.unsafe_ptr(), src_buf=coef)
        ctx.synchronize()
        for j in range(p):
            w[j] = Float64(hw0.unsafe_ptr().unsafe_load(j))
        for j in range(p):
            if w[j] != 0.0:
                for k in range(p):
                    c[k] -= G[k * p + j] * w[j]
        _ = hw0^
    # lane w659a: scikit-learn 1.9.1 enet_coordinate_descent_gram checks the start's gap before its first
    # sweep (`if 0 <= gap <= tol: return ..., 0`); a warm fit only: a converged start runs no sweep
    var sweep_cap = epochs
    if warm:
        var wq0 = 0.0
        var wc0 = 0.0
        for j in range(p):
            wq0 = wq0 + identical_mul64(w[j], q0[j])
            wc0 = wc0 + identical_mul64(w[j], c[j])
        gap = cd_gap_value(c, w, yy_g - wq0 - wc0, yy_g - wq0, l1, Float64(l2_alpha), positive)
        if gap >= 0.0 and gap <= identical_mul64(tol64, yy_g):
            sweep_cap = 0
    while n_iter < sweep_cap:
        var coef_max = 0.0
        var diff_max = 0.0
        if shuffle:
            # lane w689 (selection='random'): this epoch's p draws into the order list, once per epoch of a
            # random fit (the device's draw, solver/impl/cd_selection.mojo)
            cd_fill_random_order(order, seed, 0, n_iter, p)
        for jj in range(p):
            var j = order[jj]
            var old = w[j]
            var rho = c[j] + G[j * p + j] * old
            var r = 0.0
            if rho > l1:
                r = rho - l1
            elif rho < l1_lo:
                r = rho + l1
            if sq[j] > Float64(CD_SQUARED_GUARD):
                r = r / sq[j]
            else:
                r = 0.0
            var dw = r - old
            if dw != 0.0:
                for k in range(p):
                    c[k] -= G[k * p + j] * dw
            w[j] = r
            if abs(dw) > diff_max:
                diff_max = abs(dw)
            if abs(r) > coef_max:
                coef_max = abs(r)
        n_iter += 1
        if coef_max == 0.0 or (diff_max / coef_max) <= tol64 or n_iter == epochs:
            # a candidate sweep (scikit-learn's): the gap of r = y - X w from the Gram words, float64
            var wq = 0.0
            var wc = 0.0
            for j in range(p):
                wq = wq + identical_mul64(w[j], q0[j])  # pinned product, then the add (row 9)
                wc = wc + identical_mul64(w[j], c[j])
            gap = cd_gap_value(c, w, yy_g - wq - wc, yy_g - wq, l1, Float64(l2_alpha), positive)
            if gap < identical_mul64(tol64, yy_g):
                break
    var hw = ctx.enqueue_create_host_buffer[DType.float32](p)
    for j in range(p):
        hw.unsafe_ptr().unsafe_store(j, Float32(w[j]))
    ctx.enqueue_copy(dst_buf=coef, src_buf=hw)
    ctx.synchronize()
    _ = hw^
    if row_major and fit_intercept and len(gmu) == p1:
        # postProcessData's intercept, mu_labels - mu_input . coef,
        # from the means the Gram pass read back
        var bb = gmu[p]
        for j in range(p):
            bb -= gmu[j] * w[j]
        rm_intercept = bb
    _ = gmu^
    return (n_iter, gap, rm_intercept)


# ===========================================================================
# fast-kernels2 (2026-12-07): THE COVARIANCE FORM
# ===========================================================================
#
# A `fast` library given more than one device (MOJOLEARN_SOLVER_DEVICE_COUNT
# > 1, the plan cd_fit_traced reads once per fit) runs the covariance form
# of the same cyclic algorithm: G = X^T X by `fast_gram_output_rows` (whole
# output-row blocks, one per device, the build's one-device fast `gemm_nt`
# per owner, blocks back to the root; on one device the root's own product),
# q = X^T y by `gemv_n` on the root, then the Gram sweeps on the root device
# below. The update is cd_update_coef's (solver/impl/cd.mojo:
# SoftThreshold(x_j . (residual + old x_j), l1_alpha) / squared[j], the same
# guard, the same strict-`<` maxima and stopping test) with x_j . residual
# carried as q, exactly CD_IDN_GRAM's algorithm without its pinned rounding
# (plain multiply-add, no ftz), and with no column cap: thread t owns q[k] for
# k = t, t + TPB, ... and reads row j of the symmetric G (coalesced).
comptime CD_FAST_MG_TPB = 256


def cd_fast_gram_sweep_kernel[RANDOM: Bool](
    g: MutPointer[Float32, MutAnyOrigin],
    q: MutPointer[Float32, MutAnyOrigin],
    coef: MutPointer[Float32, MutAnyOrigin],
    squared: MutPointer[Float32, MutAnyOrigin],
    state: MutPointer[Float32, MutAnyOrigin],
    p_in: Int32,
    epochs_in: Int32,
    l1_alpha: Float32,
    l1_floor: Float32,
    tol: Float32,
    seed_in: Int32,
):
    """Up to `epochs_in` Gram sweeps in ONE block (any n_cols). `state` as
    cd_idn_gram_sweep_kernel's: [0] 1 once converged, [1] epochs run (UInt32
    bits), [2] coef_max, [3] diff_max of the last epoch. A launch that starts
    converged returns at entry (every thread reads the same word); barriers
    stay unconditional inside the block. RANDOM (lane w689, selection='random'): the coordinate of each visit is
    drawn as cd_idn_gram_sweep_kernel's RANDOM instantiation draws it (the same epoch count, the same draw); the
    cyclic instantiation never reads `seed_in`."""
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var p = Int(p_in)
    if state.unsafe_load(0) != Float32(0.0):
        return
    var ep0 = 0
    comptime if RANDOM:
        ep0 = Int(bitcast[DType.uint32](state.unsafe_load(1)))
    # sh: 0 delta, 1 coef_max, 2 diff_max, 3 done
    var sh = stack_allocation[
        4, Scalar[DType.float32], address_space = AddressSpace.SHARED
    ]()
    if tid == 0:
        sh[unsafe_offset = 0] = Float32(0.0)
        sh[unsafe_offset = 1] = Float32(0.0)
        sh[unsafe_offset = 2] = Float32(0.0)
        sh[unsafe_offset = 3] = state.unsafe_load(0)
    barrier()
    var e = 0
    while e < Int(epochs_in):
        var live = sh[unsafe_offset = 3] == Float32(0.0)
        barrier()
        if live and tid == 0:
            sh[unsafe_offset = 1] = Float32(0.0)
            sh[unsafe_offset = 2] = Float32(0.0)
        barrier()
        for jj in range(p):
            var j = jj
            comptime if RANDOM:
                j = cd_random_coordinate(Int(seed_in) & 0xFFFFFFFF, 0, ep0 + e, jj, p)
            # q[j]'s owner updates coordinate j (it wrote q[j] last)
            if live and tid == j % nt:
                var old = coef.unsafe_load(j)
                var c = q.unsafe_load(j) + g.unsafe_load(j * p + j) * old
                var r: Float32
                if c > l1_alpha:
                    r = c - l1_alpha
                elif c < l1_floor:
                    r = c + l1_alpha
                else:
                    r = Float32(0.0)
                var sq = squared.unsafe_load(j)
                if sq > CD_SQUARED_GUARD:
                    r = r / sq
                else:
                    r = Float32(0.0)
                var diff = abs(old - r)
                if sh[unsafe_offset = 2] < diff:
                    sh[unsafe_offset = 2] = diff
                var absv = abs(r)
                if sh[unsafe_offset = 1] < absv:
                    sh[unsafe_offset = 1] = absv
                coef.unsafe_store(j, r)
                sh[unsafe_offset = 0] = old - r
            barrier()
            var delta = sh[unsafe_offset = 0]
            if live and delta != Float32(0.0):
                # G is symmetric: row j is column j, read contiguously
                var k = tid
                while k < p:
                    q.unsafe_store(k, q.unsafe_load(k) + delta * g.unsafe_load(j * p + k))
                    k += nt
            barrier()
        if live and tid == 0:
            var cmax = sh[unsafe_offset = 1]
            var dmax = sh[unsafe_offset = 2]
            state.unsafe_store(
                1, bitcast[DType.float32](bitcast[DType.uint32](state.unsafe_load(1)) + UInt32(1))
            )
            state.unsafe_store(2, cmax)
            state.unsafe_store(3, dmax)
            # a CANDIDATE stop (lane w520-s1a): the host computes the duality gap and resets state[0] to go on
            if cd_sweep_candidate(cmax, dmax, tol):
                sh[unsafe_offset = 3] = Float32(1.0)
                state.unsafe_store(0, Float32(1.0))
        barrier()
        e += 1


def cd_fast_covariance_fit(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut labels: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32],
    mut squared: DeviceBuffer[DType.float32],
    epochs: Int,
    l1_alpha: Float32,
    tol: Float32,
    l2_alpha: Float32,
    positive: Bool = False,
    warm: Bool = False,
    shuffle: Bool = False,
    seed: Int = 0,
    given_gram: Optional[List[Float32]] = None,
) raises -> Tuple[Int, Float64]:
    """The covariance form above; returns the epochs run and the duality gap of
    the last check (scikit-learn's stopping rule, `cd_sweep_candidate` /
    `cd_gap_gram`; lane w520-s1a). `x` is the
    column-major n_rows x n_cols design (already centered when the fit has
    an intercept), i.e. a row-major n_cols x n_rows `xt`; `squared` holds
    colnorm + l2_alpha; `coef` starts at zero (residual = labels), or under `warm` (lane w659, warm_start=True) at
    the caller's coefficients, and then q starts at X^T y - G w (one product of the Gram with w and one axpy of -1,
    once per fit; the sweep kernel is not touched).

    `shuffle` (lane w689, selection='random'): the sweep kernel's RANDOM instantiation, seeded by `seed`'s low 32
    bits, chosen once per launch from the one Bool of the fit.

    `given_gram` (scikit-learn's precompute given as an array, checked by the caller): its n_cols x n_cols words are G,
    in place of the product, and its diagonal + l2_alpha is written over `squared` (scikit-learn 1.9.1
    enet_coordinate_descent_gram divides by Q[ii, ii], never by X's column norms)."""
    var p = n_cols
    var gram = ctx.enqueue_create_buffer[DType.float32](p * p)
    var gq = ctx.enqueue_create_buffer[DType.float32](p)
    var gst = ctx.enqueue_create_buffer[DType.float32](4)
    var h_gst = ctx.enqueue_create_host_buffer[DType.float32](4)
    if given_gram:
        ref words = given_gram.value()
        var diagonal = List[Float32](capacity=p)
        for j in range(p):  # small-loop(the columns: one word each of the caller's matrix)
            diagonal.append(words[j * p + j] + l2_alpha)
        ctx.enqueue_copy(dst_buf=gram, src_ptr=words.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=squared, src_ptr=diagonal.unsafe_ptr())
        ctx.synchronize()
        _ = len(diagonal)  # read through its address by the copy above
    elif not fast_gram_output_rows(plan, ctx, gram, x, p, n_rows):
        # one device, or one column (m < 2): the root's own product
        var x_b = x.create_sub_buffer[DType.float32](0, p * n_rows)
        gemm_nt(ctx, gram, x, x_b, p, p, n_rows)
        _ = x_b^
    gemv_n(ctx, gq, x, labels, p, n_rows)
    ctx.enqueue_memset(gst, Float32(0.0))
    # scikit-learn's stopping rule (lane w520-s1a): q0 = X^T y kept beside the kernel's q (= X^T r), ||y||^2 once
    var gq0 = ctx.enqueue_create_buffer[DType.float32](p)
    ctx.enqueue_copy(dst_buf=gq0, src_buf=gq)
    if warm:
        # lane w659: q = X^T y - G w for the starting coefficients (G symmetric: the row-major product is G w)
        var gw = ctx.enqueue_create_buffer[DType.float32](p)
        var minus_one = ctx.enqueue_create_buffer[DType.float32](1)
        ctx.enqueue_memset(minus_one, Float32(-1.0))
        gemv_n(ctx, gw, gram, coef, p, p)
        axpy_device_alpha(ctx, gq, gw, 0, minus_one, 0, p)
        ctx.synchronize()
        _ = gw^
        _ = minus_one^
    var yy = cd_label_norm2(ctx, labels, n_rows)
    var tol_s = identical_mul64(Float64(tol), yy)
    var gap = 0.0
    var gap_at = -1
    var n_iter = 0
    var queued = 0
    var l1_floor = cd_l1_floor(l1_alpha, positive)  # lane w643: once per fit
    var seed_word = cd_seed_word(seed)  # lane w689: once per fit (read by the RANDOM instantiation only)
    # one device (reached by a fit under CD_FAST_GRAM_SWEEPS only): past a block's columns an epoch costs p coordinates
    # over p // CD_FAST_MG_TPB cells a thread, so the epochs a launch holds fall as the square of the columns, as the
    # identical Gram sweeps' do (`cd_fit_traced`). Several devices keep CD_IDN_GRAM_EPOCHS at every width. No result moves
    var per_launch = CD_IDN_GRAM_EPOCHS
    if plan.single() and p > CD_FAST_MG_TPB:
        per_launch = max(1, CD_IDN_GRAM_EPOCHS * CD_FAST_MG_TPB * CD_FAST_MG_TPB // (p * p))
    # lane w659a: scikit-learn 1.9.1 enet_coordinate_descent_gram checks the start's gap before its first sweep
    # (`if 0 <= gap <= tol: return ..., 0`); a warm fit only: a converged start runs no sweep
    var sweep_cap = epochs
    if warm:
        gap = cd_gap_gram(ctx, gq, gq0, coef, p, yy, l1_alpha, l2_alpha, positive)
        gap_at = n_iter
        if gap >= 0.0 and gap <= tol_s:
            sweep_cap = 0
    while n_iter < sweep_cap:
        var launches = 0
        while launches < CD_IDN_GRAM_POLL and queued < epochs:  # driver-loop: over launches of per_launch epochs; the device freezes at convergence
            var e_here = min(epochs - queued, per_launch)
            if shuffle:
                # lane w689 (selection='random'): the drawing instantiation; one Bool per launch of
                # per_launch epochs, the fit's own word
                ctx.enqueue_function[cd_fast_gram_sweep_kernel[True]](
                    gram.unsafe_ptr(), gq.unsafe_ptr(), coef.unsafe_ptr(),
                    squared.unsafe_ptr(), gst.unsafe_ptr(), Int32(p),
                    Int32(e_here), l1_alpha, l1_floor, tol, seed_word,
                    grid_dim=(1, 1, 1), block_dim=(CD_FAST_MG_TPB, 1, 1),
                )
            else:
                ctx.enqueue_function[cd_fast_gram_sweep_kernel[False]](
                    gram.unsafe_ptr(), gq.unsafe_ptr(), coef.unsafe_ptr(),
                    squared.unsafe_ptr(), gst.unsafe_ptr(), Int32(p),
                    Int32(e_here), l1_alpha, l1_floor, tol, seed_word,
                    grid_dim=(1, 1, 1), block_dim=(CD_FAST_MG_TPB, 1, 1),
                )
            queued += e_here
            launches += 1
        ctx.enqueue_copy(dst_ptr=h_gst.unsafe_ptr(), src_buf=gst)
        ctx.synchronize()
        n_iter = Int(bitcast[DType.uint32](h_gst.unsafe_ptr().unsafe_load(1)))
        if h_gst.unsafe_ptr().unsafe_load(0) != Float32(0.0):
            # a candidate sweep: the gap decides; not converged, clear the flag and go on from it
            gap = cd_gap_gram(ctx, gq, gq0, coef, p, yy, l1_alpha, l2_alpha, positive)
            gap_at = n_iter
            if gap < tol_s:
                break
            h_gst.unsafe_ptr().unsafe_store(0, Float32(0.0))
            ctx.enqueue_copy(dst_buf=gst, src_ptr=h_gst.unsafe_ptr())
            queued = n_iter
            continue
        n_iter = queued
    if gap_at != n_iter:
        gap = cd_gap_gram(ctx, gq, gq0, coef, p, yy, l1_alpha, l2_alpha, positive)  # the last sweep's gap (scikit-learn's)
    ctx.synchronize()
    _ = gram^
    _ = gq^
    _ = gq0^
    _ = gst^
    _ = h_gst^
    return (n_iter, gap)


def cd_fast_covariance_route(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_cols: Int,
    mut labels: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32],
    mut squared: DeviceBuffer[DType.float32],
    epochs: Int,
    l1_alpha: Float32,
    tol: Float32,
    l2_alpha: Float32,
    positive: Bool,
    warm: Bool,
    shuffle: Bool,
    seed: Int,
    precompute: Int,
    route: Int,
    given_gram: Optional[List[Float32]],
    rows_only: Bool,
) raises -> Tuple[Bool, Int, Float64]:
    """Whether this `fast` fit takes the covariance form, and then its (epochs run, last duality gap); (False, 0, 0)
    leaves the fit to the caller's row sweeps with nothing touched. One call per fit.

    On several devices it is the only route: a fit it cannot serve is refused in words. On one device it is taken under
    CD_FAST_GRAM_SWEEPS only, for the fits the identical route rule gives the Gram sweeps. `precompute` is the
    caller's word and `route` the word the fit goes by (a given matrix put aside is 'auto' there); `rows_only`: the fit
    wants what only the row sweeps carry (the residual, the stage trace) or hands a row-major design."""
    var use_given = False
    if plan.single():
        comptime if CD_FAST_GRAM_SWEEPS:
            if rows_only or not cd_idn_gram_shape(n_rows, n_cols, route):
                return (False, 0, Float64(0.0))
        else:
            return (False, 0, Float64(0.0))
    else:
        if rows_only:
            raise Error(
                "parallel solver: the fast multi-device coordinate descent"
                " runs the covariance form, which carries no residual, no"
                " stage trace and no row-major design; one device serves"
                " those"
            )
        if precompute == CD_PRECOMPUTE_FALSE:
            # lane w643a: scikit-learn's precompute=False forbids the Gram matrix, and the covariance form is one
            raise Error(
                "NotImplementedError: parallel solver: the fast multi-device coordinate descent runs the"
                " covariance (Gram) form, which precompute=False forbids; pass precompute='auto' or True, or fit"
                " on one device"
            )
    comptime if CD_FAST_GRAM_SWEEPS:
        use_given = route == CD_PRECOMPUTE_GIVEN  # on any number of devices: the caller's matrix, no product
    if use_given:
        var on_given = cd_fast_covariance_fit(
            plan, ctx, x, n_rows, n_cols, labels, coef, squared, epochs,
            l1_alpha, tol, l2_alpha, positive, warm, shuffle, seed, given_gram,
        )
        return (True, on_given[0], on_given[1])
    var fit = cd_fast_covariance_fit(
        plan, ctx, x, n_rows, n_cols, labels, coef, squared, epochs,
        l1_alpha, tol, l2_alpha, positive, warm, shuffle, seed,
    )
    return (True, fit[0], fit[1])
