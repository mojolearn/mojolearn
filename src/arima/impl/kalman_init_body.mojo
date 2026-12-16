# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Kalman filter's per-series initialization, one body for the device kernels
(arima/impl/batched_kalman.mojo `init_batched_kalman_matrices_kernel`, `kalman_init_state_kernel`) and the host column
(arima/host/arima_oracle.mojo, which restated both until lane one-body, 2026-12-02). No GPU import: the CPU bindings
import this file."""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul_add
from arima.impl.linalg.batched.matrix import LYAP_R2_MAX, kron_minus_identity, lu_inverse

#: the diffuse prior's variance on the first n_diff diagonal cells of P0
comptime KAPPA = Float32(1e6)


@always_inline
def param_to_poly(is_ar: Bool, param0: Float32, idx: Int, lags: Int) -> Float32:
    """`_param_to_poly<isAr>(param, lags, idx)` with `param[idx - 1]` already
    loaded as `param0` (the caller loads it; a pointer read is not arithmetic):
    `0` past the lags, `1` at index 0, else `-param` (AR) or `param` (MA)."""
    if idx > lags:
        return Float32(0.0)
    elif idx != 0:
        return -param0 if is_ar else param0
    return Float32(1.0)


@always_inline
def reduced_polynomial(is_ar: Bool, coef0: Float32, coef1: Float32) -> Float32:
    """`reduced_polynomial<isAr>`'s last line: `isAr ? -coef0 * coef1 : coef0
    * coef1`, one rounding."""
    var prod = ftz(coef0 * coef1)
    return -prod if is_ar else prod


@always_inline
def reduced_poly_indices(idx: Int, s: Int) -> Tuple[Int, Int]:
    """`idx1 = s ? idx / s : 0; idx0 = idx - s * idx1` (`:187-188`)."""
    var idx1 = idx // s if s != 0 else 0
    var idx0 = idx - s * idx1
    return (idx0, idx1)


@always_inline
def init_kalman_matrices_body(
    bid: Int,
    d_ar: MutPointer[Float32, MutAnyOrigin],
    d_ma: MutPointer[Float32, MutAnyOrigin],
    d_sar: MutPointer[Float32, MutAnyOrigin],
    d_sma: MutPointer[Float32, MutAnyOrigin],
    d_Z_b: MutPointer[Float32, MutAnyOrigin],
    d_R_b: MutPointer[Float32, MutAnyOrigin],
    d_T_b: MutPointer[Float32, MutAnyOrigin],
    d_guards: MutPointer[UInt8, MutAnyOrigin],
    p: Int, d: Int, q: Int, P: Int, D: Int, Q: Int, s: Int,
):
    """Series `bid`'s Z, R and T (their `thrust::for_each` lambda, `:1166-1244`, after the three memsets, done here
    per series) and its guard bits. The one body of `init_batched_kalman_matrices_kernel` and the host column
    (arima/host/arima_oracle.mojo; lane one-body, 2026-12-02)."""
    var n_diff = d + s * D
    var n_phi = p + s * P
    var n_theta = q + s * Q
    var r = n_phi if n_phi > n_theta + 1 else n_theta + 1
    var rd = n_diff + r
    var zb = bid * rd
    var tb = bid * rd * rd
    for i in range(rd):
        d_Z_b.unsafe_store(zb + i, Float32(0.0))
        d_R_b.unsafe_store(zb + i, Float32(0.0))
    for i in range(rd * rd):
        d_T_b.unsafe_store(tb + i, Float32(0.0))

    # Z = [ 1 | 0 . . 0 1 0 . . 0 1 | 1 0 . . 0 ]
    for i in range(d):
        d_Z_b.unsafe_store(zb + i, Float32(1.0))
    for i in range(1, D + 1):
        d_Z_b.unsafe_store(zb + d + i * s - 1, Float32(1.0))
    d_Z_b.unsafe_store(zb + n_diff, Float32(1.0))

    # R = [ 0 .. 0 | 1 theta_1 .. theta_{r-1} ]
    d_R_b.unsafe_store(zb + n_diff, Float32(1.0))
    for i in range(n_theta):
        var ix = reduced_poly_indices(i + 1, s)
        var c0 = param_to_poly(False, d_ma.unsafe_load(bid * q + ix[0] - 1) if (ix[0] != 0 and ix[0] <= q) else Float32(0.0), ix[0], q)
        var c1 = param_to_poly(False, d_sma.unsafe_load(bid * Q + ix[1] - 1) if (ix[1] != 0 and ix[1] <= Q) else Float32(0.0), ix[1], Q)
        d_R_b.unsafe_store(zb + n_diff + i + 1, reduced_polynomial(False, c0, c1))

    # T: 1. differencing component
    for i in range(d):
        for j in range(i, d):
            d_T_b.unsafe_store(tb + j * rd + i, Float32(1.0))
    for id_ in range(d):
        d_T_b.unsafe_store(tb + n_diff * rd + id_, Float32(1.0))
        for iD in range(1, D + 1):
            d_T_b.unsafe_store(tb + (d + s * iD - 1) * rd + id_, Float32(1.0))
    # 2. seasonal differencing component
    for iD in range(D):
        var offset = d + iD * s
        for i in range(s - 1):
            d_T_b.unsafe_store(tb + (offset + i) * rd + offset + i + 1, Float32(1.0))
        d_T_b.unsafe_store(tb + (offset + s - 1) * rd + offset, Float32(1.0))
        d_T_b.unsafe_store(tb + n_diff * rd + offset, Float32(1.0))
    if D == 2:
        d_T_b.unsafe_store(tb + (n_diff - 1) * rd + d, Float32(1.0))
    # 3. auto-regressive component
    for i in range(n_phi):
        var ix = reduced_poly_indices(i + 1, s)
        var c0 = param_to_poly(True, d_ar.unsafe_load(bid * p + ix[0] - 1) if (ix[0] != 0 and ix[0] <= p) else Float32(0.0), ix[0], p)
        var c1 = param_to_poly(True, d_sar.unsafe_load(bid * P + ix[1] - 1) if (ix[1] != 0 and ix[1] <= P) else Float32(0.0), ix[1], P)
        d_T_b.unsafe_store(tb + n_diff * (rd + 1) + i, reduced_polynomial(True, c0, c1))
    for i in range(r - 1):
        d_T_b.unsafe_store(tb + (n_diff + i + 1) * rd + n_diff + i, Float32(1.0))

    # If rd=2 and phi_2=-1, I-TxT is singular (:1243-1244)
    var guard_bits = UInt8(0)
    if rd == 2 and p == 2:
        var t1 = ftz(d_T_b.unsafe_load(tb + 1))
        if abs(ftz(t1 + Float32(1.0))) < Float32(0.01):
            d_T_b.unsafe_store(tb + 1, Float32(-0.99))
            guard_bits |= UInt8(1)  # DECISION STAGE: the unit-root rewrite fired
    d_guards.unsafe_store(bid, guard_bits)


@always_inline
def kalman_init_state_body(
    bid: Int,
    d_R: MutPointer[Float32, MutAnyOrigin],
    d_T: MutPointer[Float32, MutAnyOrigin],
    d_sigma2: MutPointer[Float32, MutAnyOrigin],
    d_mu: MutPointer[Float32, MutAnyOrigin],
    d_RQ: MutPointer[Float32, MutAnyOrigin],
    d_RQR: MutPointer[Float32, MutAnyOrigin],
    d_P: MutPointer[Float32, MutAnyOrigin],
    d_alpha: MutPointer[Float32, MutAnyOrigin],
    d_ImAA: MutPointer[Float32, MutAnyOrigin],
    d_ImAA_inv: MutPointer[Float32, MutAnyOrigin],
    d_piv: MutPointer[Int32, MutAnyOrigin],
    d_vecq: MutPointer[Float32, MutAnyOrigin],
    d_ImT: MutPointer[Float32, MutAnyOrigin],
    d_ImT_inv: MutPointer[Float32, MutAnyOrigin],
    d_info: MutPointer[Int32, MutAnyOrigin],
    d_guards: MutPointer[UInt8, MutAnyOrigin],
    rd: Int,
    r: Int,
    n_diff: Int,
    intercept: Bool,
):
    """Series `bid`'s RQ, RQR, P0 and alpha0 (`_batched_kalman_filter` :976-1109) and its info word. The one body of
    `kalman_init_state_kernel` and the host column (arima/host/arima_oracle.mojo; lane one-body, 2026-12-02)."""
    var rd2 = rd * rd
    var r2 = r * r
    var vb = bid * rd
    var mb = bid * rd2
    var info = Int32(0)

    # RQ = R * sigma2 (:981-987); RQR = RQ * R' (:990)
    var sigma2 = ftz(d_sigma2.unsafe_load(bid))
    for i in range(rd):
        d_RQ.unsafe_store(vb + i, ftz(ftz(d_R.unsafe_load(vb + i)) * sigma2))
    for j in range(rd):
        var rj = ftz(d_R.unsafe_load(vb + j))
        for i in range(rd):
            d_RQR.unsafe_store(mb + i + j * rd, ftz(ftz(d_RQ.unsafe_load(vb + i)) * rj))

    # P0 (:993-1035)
    for i in range(rd2):
        d_P.unsafe_store(mb + i, Float32(0.0))
    for i in range(n_diff):
        d_P.unsafe_store(mb + (rd + 1) * i, KAPPA)
    # the stationary block: X solves Ts X Ts' - X + RQRs = 0 where Ts, RQRs
    # are the r x r blocks at offset n_diff (b_2dcopy folded into the read)
    var kb = bid * r2 * r2
    kron_minus_identity(d_T, mb, rd, n_diff, r, d_ImAA, kb)
    var inf1 = lu_inverse(d_ImAA, kb, d_ImAA_inv, kb, r2, d_piv, bid * LYAP_R2_MAX)
    if inf1 != 0:
        info = inf1
    else:
        var qb = bid * r2
        for j in range(r):
            for i in range(r):
                d_vecq.unsafe_store(qb + i + j * r, ftz(d_RQR.unsafe_load(mb + (i + n_diff) + (j + n_diff) * rd)))
        # X = inv * vec(Q), then b_2dcopy(Ps, P, 0, 0, r, r, n_diff, n_diff)
        # X = inv * vec(Q). NOT in place: matvec_serial(out == v) would let
        # row i+1 read row i's RESULT (their b_gemm writes a distinct
        # buffer); the product goes to a local first, matvec_serial's exact
        # spelling (ftz loads, ascending fma), then to P.
        var xloc = Array[Float32, LYAP_R2_MAX](fill=Float32(0.0))
        for i in range(r2):
            var acc = Float32(0.0)
            for k in range(r2):
                var av = ftz(d_ImAA_inv.unsafe_load(kb + i + k * r2))
                var xv = ftz(d_vecq.unsafe_load(qb + k))
                acc = ftz(identical_mul_add(av, xv, acc))
            xloc[i] = acc
        for j in range(r):
            for i in range(r):
                d_P.unsafe_store(mb + (i + n_diff) + (j + n_diff) * rd, xloc[i + j * r])

    # alpha0 (:1043-1109)
    if intercept:
        var ib = bid * r2
        for j in range(r):
            for i in range(r):
                var delta = Float32(1.0) if i == j else Float32(0.0)
                var tij = ftz(d_T.unsafe_load(mb + (i + n_diff) + (j + n_diff) * rd))
                d_ImT.unsafe_store(ib + i + j * r, ftz(delta - tij))
        if r == 1:
            var v = d_ImT.unsafe_load(ib)
            if abs(v) < Float32(1e-3):
                # raft::signPrim: signbit(x) ? -1 : +1
                var neg = (bitcast[DType.uint32](v) >> 31) != 0
                d_ImT.unsafe_store(ib, Float32(-1e-3) if neg else Float32(1e-3))
                # DECISION STAGE: the intercept nudge fired (bit 1) and WHICH
                # SIGN it chose (bit 2). Nothing else can record either --
                # `ImT` is overwritten in place by its own LU below, so by the
                # time any stage is read the evidence is gone.
                #
                # The sign is its own decision and not a detail of the first.
                # `raft::signPrim`'s double specialization is `signbit(x)`, so
                # `v = -0.0` takes the NEGATIVE branch while `v = +0.0` takes
                # the positive one: two bit-identical-looking zeros choose
                # `-1e-3` against `+1e-3` and the intercept ends up with the
                # opposite sign. That is an IDENTITY_PATHS row-10 signed-zero
                # hazard sitting directly on a model parameter, and bit 2 is
                # the only thing that would show it.
                var bits = UInt8(2)
                if neg:
                    bits |= UInt8(4)
                d_guards.unsafe_store(bid, d_guards.unsafe_load(bid) | bits)
        var inf2 = lu_inverse(d_ImT, ib, d_ImT_inv, ib, r, d_piv, bid * LYAP_R2_MAX)
        if inf2 != 0 and info == 0:
            info = inf2
        var mu = ftz(d_mu.unsafe_load(bid))
        for i in range(n_diff):
            d_alpha.unsafe_store(vb + i, Float32(0.0))
        if inf2 == 0:
            for i in range(r):
                d_alpha.unsafe_store(vb + i + n_diff, ftz(ftz(d_ImT_inv.unsafe_load(ib + i)) * mu))
        else:
            for i in range(r):
                d_alpha.unsafe_store(vb + i + n_diff, Float32(0.0))
    else:
        for i in range(rd):
            d_alpha.unsafe_store(vb + i, Float32(0.0))
    d_info.unsafe_store(bid, info)
