# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What every route of the coordinate descent reads: the soft-threshold's two constants, scikit-learn's stopping rule
(the candidate sweep and the duality gap) and how many sweeps a Gram launch holds. Cut unchanged from
solver/impl/cd.mojo, which imports it, so that the fast-only routes (solver/impl/cd_fast.mojo) read the same bodies
without importing the module that launches them."""
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from checks.numerics import ftz
from checks.numerics import identical_div  # lane w520-s1a: the candidate test's quotient (cd_sweep_candidate)
from checks.numerics import identical_mul64  # lane w520-s1a: the duality gap's pinned float64 products
from gemm.checks.gemm_identical import identical_gemm_into, identical_gemm_workspace_max_floats
from gemm.contract import OP_NT

#: `cd.cuh:62`'s guard, `math_t(1e-5)`.
comptime CD_SQUARED_GUARD = Float32(1.0e-5)

#: sweeps one Gram launch holds at most (up to a block's columns)
comptime CD_IDN_GRAM_EPOCHS = 16
#: launches queued between host reads of the Gram state (lane
#: n2-cd-qn-glm-loops): at most CD_IDN_GRAM_POLL - 1 empty launches after
#: convergence, each returning at entry
comptime CD_IDN_GRAM_POLL = 4


# ===========================================================================
# positive=True (lane w643, 2026-12-23; scikit-learn 1.9.1 `_cd_fast.pyx`
# `enet_coordinate_descent`: `if positive and tmp < 0: w[j] = 0.0`)
# ===========================================================================
# Every soft-threshold of the solver is `c > l1 ? c - l1 : (c < floor ? c + l1 : 0)` with `floor` a kernel argument
# (`l1_floor`), computed once per fit by `cd_l1_floor`: -l1_alpha for the default fit (the very word the old
# `c < -l1_alpha` compared with: an exact negation, so no bit of a default fit moves) and CD_POSITIVE_FLOOR under
# positive=True, below every finite dot, so the negative branch is never taken and a dot below l1 (negative ones
# included) gives 0, scikit-learn's positive update. No branch, load or call is added inside any loop: the compare
# reads another register. The duality gap's dual norm under positive is the signed largest XtA word
# (`cd_gap_value`'s `positive`). Bits change only for a fit that sets positive=True.
comptime CD_POSITIVE_FLOOR = Float32(-3.4028234663852886e38)


@always_inline
def cd_l1_floor(l1_alpha: Float32, positive: Bool) -> Float32:
    """The negative branch's threshold of the soft-threshold: -l1_alpha, or CD_POSITIVE_FLOOR under positive=True."""
    return CD_POSITIVE_FLOOR if positive else -l1_alpha


# ===========================================================================
# SCIKIT-LEARN'S STOPPING RULE (lane w520-s1a, 2026-12-21; replaces cuML's
# `coefMax < tol || diffMax / coefMax < tol`, cd.cuh:236)
# ===========================================================================
# sklearn/linear_model/_cd_fast.pyx `enet_coordinate_descent`: after a sweep,
# when the largest coefficient is zero, or the largest coefficient change is at
# most tol times the largest coefficient, or the sweep is the last, the duality
# gap is computed and the fit stops only when gap < tol * ||y||^2 (y centered).
# `cd_sweep_candidate` is the first test, one body for every kernel and the
# host loops; the gap is computed only at those candidate sweeps (the X^T r
# product is paid as often as scikit-learn pays it) by `cd_gap_rows`
# (solver/impl/cd.mojo, the row sweeps: X^T r, r.r, r.y through the profile
# GEMM) or `cd_gap_gram` (the Gram sweeps, where q holds X^T r already), both
# folding the same words in float64 on the host in ascending order
# (`cd_gap_value`), so every column gets the same gap. The last gap computed is
# the fit's dual_gap_ (times n_rows).


@always_inline
def cd_sweep_candidate(cmax: Float32, dmax: Float32, tol: Float32) -> Bool:
    """scikit-learn's `w_max == 0.0 or d_w_max / w_max <= d_w_tol`: a quotient compared with tol, no product (nothing
    to contract), the quotient through `identical_div` as the identical host code spells it (lane w524)."""
    return cmax == Float32(0.0) or identical_div(dmax, cmax) <= tol


def cd_gap_value(
    xtr: List[Float64], w: List[Float64], rr: Float64, ry: Float64, l1: Float64, l2: Float64,
    positive: Bool = False,
) -> Float64:
    """scikit-learn's duality gap (`_cd_fast.pyx` `enet_coordinate_descent`, the
    dense branch) from X^T r, the coefficients, r.r and r.y, in float64, ascending:
    XtA = X^T r - l2 w, dual_norm = max |XtA| (with `positive`, max XtA: scikit-learn's
    `max(n_features, &XtA[0])` under positive=True); const = l1 / dual_norm when
    dual_norm > l1 (then gap = (r.r + const^2 r.r) / 2) else 1 (gap = r.r); then
    gap += l1 |w|_1 - const r.y + l2 (1 + const^2) |w|^2 / 2."""
    # every product is `identical_mul64` (the pinned, never-fused float64 product, IDENTITY_PATHS row 9) followed by a
    # plain add, in this fixed order (lane w520-s1a): the gap decides the stop, so x86-64 and Arm hosts and the GPU
    # columns' host tails get the same bits
    # lane w643: `positive` is decided once per call, outside the loop over the features: the default loop is the
    # old loop, statement for statement (dual starts at 0.0 there; scikit-learn's signed max over XtA starts at the
    # first word, so the positive loop starts below every finite word and a gap whose every XtA word is negative keeps
    # const = 1)
    var dual = 0.0
    var wl1 = 0.0
    var w2 = 0.0
    if positive:
        dual = -1.7976931348623157e308  # the most negative finite float64: any XtA word is above it
        for j in range(len(w)):
            var a = xtr[j] - identical_mul64(l2, w[j])
            if a > dual:
                dual = a
            wl1 = wl1 + abs(w[j])
            w2 = w2 + identical_mul64(w[j], w[j])
    else:
        for j in range(len(w)):
            var a = xtr[j] - identical_mul64(l2, w[j])
            if abs(a) > dual:
                dual = abs(a)
            wl1 = wl1 + abs(w[j])
            w2 = w2 + identical_mul64(w[j], w[j])
    var scale = 1.0  # scikit-learn's `const`
    var gap = rr
    var scale2 = 1.0
    if dual > l1:
        scale = l1 / dual
        scale2 = identical_mul64(scale, scale)
        gap = identical_mul64(0.5, rr + identical_mul64(rr, scale2))
    var t1 = identical_mul64(l1, wl1)
    var t2 = identical_mul64(scale, ry)
    var t3 = identical_mul64(identical_mul64(identical_mul64(0.5, l2), 1.0 + scale2), w2)
    gap = ((gap + t1) - t2) + t3
    return gap


def cd_host_words(ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], count: Int) raises -> List[Float64]:
    """`count` device float32 words as host float64 values (one copy, synchronized)."""
    var h = ctx.enqueue_create_host_buffer[DType.float32](max(count, 1))
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=buf.create_sub_buffer[DType.float32](0, max(count, 1)))
    ctx.synchronize()
    var out = List[Float64](capacity=count)
    for i in range(count):
        out.append(Float64(h.unsafe_ptr().unsafe_load(i)))
    _ = h^
    return out^


def cd_queue_words(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], count: Int, mut h: HostBuffer[DType.float32], at: Int,
) raises:
    """Queues the copy of `count` words into `h` from word `at`: the caller waits once for all it queued."""
    ctx.enqueue_copy(
        dst_ptr=h.unsafe_ptr().unsafe_offset(at), src_buf=buf.create_sub_buffer[DType.float32](0, count)
    )


def cd_queued_words(mut h: HostBuffer[DType.float32], at: Int, count: Int) -> List[Float64]:
    """`cd_queue_words`' words after the caller's wait, as float64 values."""
    var out = List[Float64](capacity=count)
    for i in range(count):
        out.append(Float64(h.unsafe_ptr().unsafe_load(at + i)))
    return out^


def cd_label_norm2(ctx: DeviceContext, mut labels: DeviceBuffer[DType.float32], n_rows: Int) raises -> Float64:
    """||y||^2 of the (centered) labels through the profile GEMM (one 1 x 1 x n cell, the oracle's `_col_dot`)."""
    var s = ctx.enqueue_create_buffer[DType.float32](1)
    var gws = ctx.enqueue_create_buffer[DType.float32](max(identical_gemm_workspace_max_floats(1, 1, n_rows), 1))
    var lb = labels.create_sub_buffer[DType.float32](0, n_rows)
    identical_gemm_into(ctx, s, labels, lb, gws, 1, 1, n_rows, OP_NT)
    var v = cd_host_words(ctx, s, 1)
    _ = lb^
    _ = gws^
    _ = s^
    return v[0]


def cd_gap_gram(
    ctx: DeviceContext, mut q_now: DeviceBuffer[DType.float32], mut q0: DeviceBuffer[DType.float32],
    mut coef: DeviceBuffer[DType.float32], n_cols: Int, yy: Float64, l1: Float32, l2: Float32,
    positive: Bool = False,
) raises -> Float64:
    """The Gram sweeps' duality gap: `q_now` holds X^T r (q - G w, the sweep kernels' words), `q0` X^T y: with
    w.Gw = w.(q0 - q_now), r.r = ||y||^2 - w.q0 - w.q_now and r.y = ||y||^2 - w.q0 (float64, ascending; the q0 words
    flushed as the kernels read them), then `cd_gap_value`."""
    # one staging buffer and one wait for the three runs (a check read them one after another, each with its own)
    var h = ctx.enqueue_create_host_buffer[DType.float32](3 * n_cols)
    cd_queue_words(ctx, q_now, n_cols, h, 0)
    cd_queue_words(ctx, q0, n_cols, h, n_cols)
    cd_queue_words(ctx, coef, n_cols, h, 2 * n_cols)
    ctx.synchronize()
    var vq = cd_queued_words(h, 0, n_cols)
    var v0 = cd_queued_words(h, n_cols, n_cols)
    var vw = cd_queued_words(h, 2 * n_cols, n_cols)
    _ = h^
    var wq = 0.0
    var wc = 0.0
    for j in range(n_cols):
        wq = wq + identical_mul64(vw[j], Float64(ftz(Float32(v0[j]))))  # pinned product, then the add (row 9)
        wc = wc + identical_mul64(vw[j], vq[j])
    return cd_gap_value(vq, vw, yy - wq - wc, yy - wq, Float64(l1), Float64(l2), positive)
