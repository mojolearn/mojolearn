# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the gp CPU host binding and into the host side of the GPU binding; product, not only a check.
"""The host arithmetic of Gaussian process CLASSIFICATION, shared by the
GPU path (`gaussian_process/classifier.mojo`) and the CPU host oracle
(`gaussian_process/host/gpc_oracle.mojo`). GPU-free: it imports only the
`checks/numerics.mojo` seams, so both binaries compile the same source for
every step that is not a kernel matrix, a factorization, a solve or a
matrix-vector product.

THE REFERENCE. scikit-learn 1.9.0 `sklearn/gaussian_process/_gpc.py`, the
Laplace approximation of Rasmussen and Williams (GPML) Algorithms 3.1 and
3.2 with the logistic likelihood:

    _gpc.py:443-499  _posterior_mode (Algorithm 3.1), the Newton loop
      :467        pi = expit(f)
      :468        W = pi * (1 - pi)
      :470-472    W_sr = sqrt(W); B = I + W_sr K W_sr
      :473        L = cholesky(B, lower=True)
      :475        b = W f + (y - pi)
      :477        a = b - W_sr cho_solve(L, W_sr K b)
      :479        f = K a
      :483-487    lml = -0.5 a.f - sum log1p(exp(-(2y - 1) f)) - sum log diag L
      :491-493    stop when lml - previous < 1e-10, else keep lml
    _gpc.py:434-441  latent_mean_and_variance (Algorithm 3.2 lines 4-6)
    _gpc.py:320-329  predict_proba: the logistic sigmoid integrated against
                     the latent Gaussian through five error functions
                     (LAMBDAS and COEFS, _gpc.py:30-33)

DEVIATION 2830, THE STOP RULE. The reference's iteration count is data
dependent, and DEVIATION 1766 named that as the reason classification was
not implemented. The count is deterministic across devices when the value
the test reads is itself identical, and here it is: `lml` is a float32
built from identical seams, a pinned Cholesky and the pinned gemm, so every
column reads the same bits and takes the same branch. The rule is the
reference's rule at float32: stop when `ftz(lml - previous)` is below the
float32 nearest 1e-10 (bits `0x2EDBE6FF`), a strict `<`, so a NaN
difference does not stop the loop (the reference's `nan < 1e-10` is False
too); at most `max_iter_predict` iterations; `previous` starts at float32
negative infinity. The reported likelihood is the reference's: the last
value kept before the stop (so the one BEFORE the iteration that failed to
improve), while `pi`, `W_sr` and `L` come from the last iteration run.
`n_iter_` reports how many ran, so the count is on the identity card.

DEVIATION 2831, THE PINNED FLOAT32 ORDERS. The reference is float64 NumPy;
this lane is float32 with every order written down:
  - `B_ij = ftz((W_sr_i * W_sr_j) * K_ij)`, the diagonal `ftz(1 + that)`.
    The reference spells `(W_sr_i * K_ij) * W_sr_j` (`_gpc.py:471-472`);
    multiplying the two weights first makes `B` symmetric BY BITS whenever
    `K` is, which the Cholesky door checks.
  - `W_sr K b` is `W_sr_i * (K b)_i`, with `K b` the pinned gemm at `OP_TN`
    (`K` is symmetric by bits, DEVIATION 1758's argument).
  - `log1p(exp(z))` is `identical_softplus`, which returns `z` above 20. In
    float32 that is the same number: `log1p(exp(z)) - z < 2.1e-9` there,
    below half the float32 spacing at 20.
  - `sum log diag L` is `0.5 * logdet`, the factor's own log-determinant
    (DEVIATION 1757), never a second fold.
  - `lml = ftz(ftz(t1 - t2) - t3)`, the reference's left-to-right order;
    `a.f`, the softplus sum and the latent variance fold are serial
    ascending chains through `identical_mul_add`.

DEVIATION 2832, THE PROBABILITY IS FLOAT64 ON THE HOST. `COEFS` reach 3517 in
magnitude and cancel to a probability, so a float32 expansion would lose
about 1e-4 absolute. The five-term expansion therefore runs in float64 from
the float32 latent mean and variance (exact widenings), in the reference's
spelling (`sqrt(pi / alpha) * erf(gamma * sqrt(alpha / (alpha + lambda^2)))
/ (2 sqrt(var * 2 pi))`, the five terms summed ascending, then
`0.5 * sum(COEFS)` added), with every constant pinned by its float64 bits.
The erf is the product's one float64 erf (core/special_d64.mojo `sd_erf`,
fdlibm's, the public `special.erf` body; lane w530-t1, 2026-12-20: it was
this file's own Maclaurin series and continued fraction `gpc_erf64`, error
8.9e-14 against CPython's `math.erf`, and its soft-binary64 twin in
gaussian_process/gpc_proba64.mojo; both are deleted, bits change on every
column together). A latent variance that is not
positive (zero in the limit of a training point with an exact fit) takes
the variance-to-zero limit of the same expression, `0.5 * erf(gamma)`, where
the reference divides zero by zero.
"""

from std.math import fma, sqrt
from std.memory import bitcast, unsafe_memcpy

from core.host_parallel import host_parallelize

from checks.numerics import (
    ftz,
    identical_exp64,
    identical_mul,
    identical_mul_add,
    identical_sigmoid,
    identical_softplus,
    identical_sqrt,
    pinned_mul_f64,
)
from core.host_predict_threads import (
    host_predict_chunk,
    host_predict_task_count_work,
)
from gaussian_process.gpc_proba64 import gpc_ovr_combine_row, gpc_ovo_class_count, gpc_ovo_code_row
from core.d64_words import dw, dv
from core.special_d64 import sd_erf  # lane w530-t1: the one float64 erf (gpc_erf64 deleted)
from gaussian_process.gp_var_seg import GP_IDN_VAR_SEG, gp_var_seg_sumsq_host, gp_var_sumsq_part
from gaussian_process.gpc_items import (
    gpc_weight_item, gpc_rhs_item, gpc_scale_item, gpc_a_item, gpc_residual_item, gpc_lml_part_item, gpc_lml_fin,
    gpc_fold_blocks,
)


@always_inline
def _lp(l: List[Float32]) -> MutPointer[Float32, MutAnyOrigin]:
    return MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(l.unsafe_ptr()))

#: DEVIATION 2832: `_gpc.py:30-33` LAMBDAS and COEFS, by their float64 bits.
comptime GPC_LAMBDA0_BITS: UInt64 = 0x3FDA3D70A3D70A3D
comptime GPC_LAMBDA1_BITS: UInt64 = 0x3FD999999999999A
comptime GPC_LAMBDA2_BITS: UInt64 = 0x3FD7AE147AE147AE
comptime GPC_LAMBDA3_BITS: UInt64 = 0x3FDC28F5C28F5C29
comptime GPC_LAMBDA4_BITS: UInt64 = 0x3FD8F5C28F5C28F6
comptime GPC_COEF0_BITS: UInt64 = 0xC09CFB49210A3BC3
comptime GPC_COEF1_BITS: UInt64 = 0x40AB79CC416651C4
comptime GPC_COEF2_BITS: UInt64 = 0x406BA96415285B3E
comptime GPC_COEF3_BITS: UInt64 = 0x406003F190EC4BEE
comptime GPC_COEF4_BITS: UInt64 = 0xC09F69FA1685A876
#: `0.5 * COEFS.sum()` as NumPy computes it (ascending), 0.49999999500016656.
comptime GPC_HALF_COEF_SUM_BITS: UInt64 = 0x3FDFFFFFFAA1A800
comptime GPC_PI64_BITS: UInt64 = 0x400921FB54442D18


@fieldwise_init
struct GPCWeights(Movable):
    var pi: List[Float32]
    var w: List[Float32]
    var wsr: List[Float32]


# ===========================================================================
# THE NEWTON STEP'S HOST ARITHMETIC (_gpc.py:467-493)
# ===========================================================================


def gpc_weights(f: List[Float32]) -> GPCWeights:
    """`pi = expit(f)`, `W = pi (1 - pi)`, `W_sr = sqrt(W)`."""
    var n = len(f)
    var pi = List[Float32](length=n, fill=Float32(0))
    var w = List[Float32](length=n, fill=Float32(0))
    var wsr = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        gpc_weight_item(i, _lp(f), _lp(pi), _lp(w), _lp(wsr))
    return GPCWeights(pi^, w^, wsr^)


def gpc_b_matrix(k: List[Float32], wsr: List[Float32], n: Int) -> List[Float32]:
    """`B = I + W_sr K W_sr`, row-major, the weights multiplied first
    (DEVIATION 2831)."""
    var b = List[Float32](capacity=n * n)
    for i in range(n):
        for j in range(n):
            var ww = ftz(identical_mul(ftz(wsr[i]), ftz(wsr[j])))
            var cell = ftz(identical_mul(ww, ftz(k[i * n + j])))
            if i == j:
                cell = ftz(Float32(1.0) + cell)
            b.append(cell)
    return b^


def gpc_newton_rhs(
    w: List[Float32], f: List[Float32], y: List[Float32], pi: List[Float32]
) -> List[Float32]:
    """`b = W f + (y - pi)`."""
    var n = len(f)
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        gpc_rhs_item(i, _lp(w), _lp(f), _lp(y), _lp(pi), _lp(out))
    return out^


def gpc_scale(wsr: List[Float32], v: List[Float32]) -> List[Float32]:
    """`W_sr_i * v_i`."""
    var n = len(v)
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        gpc_scale_item(i, _lp(wsr), _lp(v), _lp(out))
    return out^


def gpc_a_vector(
    b: List[Float32], wsr: List[Float32], x: List[Float32]
) -> List[Float32]:
    """`a = b - W_sr x`, where `x = cho_solve(L, W_sr K b)`."""
    var n = len(b)
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        gpc_a_item(i, _lp(b), _lp(wsr), _lp(x), _lp(out))
    return out^


def gpc_lml(
    a: List[Float32], f: List[Float32], y: List[Float32], logdet_b: Float32
) -> Float32:
    """`-0.5 a.f - sum log1p(exp(-(2y - 1) f)) - sum log diag L`
    (`_gpc.py:483-487`) in DEVIATION 2831's order; the two folds in
    GPC_FOLD-row blocks (gaussian_process/gpc_items.mojo), the device's."""
    var n = len(a)
    var nb = gpc_fold_blocks(n)
    var pdot = List[Float32](length=max(nb, 1), fill=Float32(0))
    var pt2 = List[Float32](length=max(nb, 1), fill=Float32(0))
    for b in range(nb):
        gpc_lml_part_item(b, _lp(a), _lp(f), _lp(y), n, _lp(pdot), _lp(pt2))
    var lml = gpc_lml_fin(_lp(pdot), _lp(pt2), nb, logdet_b)
    _ = pdot^  # keep-alive: an address helper's argument (LASTUSE helpers)
    _ = pt2^  # keep-alive: an address helper's argument (LASTUSE helpers)
    # keep-alive: `_lp(pdot)` / `_lp(pt2)` were their last named uses, so both lists were freed before
    # gpc_lml_fin read them (LASTUSE helpers)
    _ = pdot^
    _ = pt2^
    return lml


# ===========================================================================
# PREDICTION'S HOST ARITHMETIC (_gpc.py:287-329, :434-441)
# ===========================================================================


def gpc_residual(y: List[Float32], pi: List[Float32]) -> List[Float32]:
    """`y_train_ - pi_`, the right-hand side of the latent mean."""
    var n = len(y)
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        gpc_residual_item(i, _lp(y), _lp(pi), _lp(out))
    return out^


def gpc_scale_rows(
    kcross: List[Float32], wsr: List[Float32], n_train: Int, n_star: Int
) -> List[Float32]:
    """`W_sr[:, None] * K_star` over the `n_train x n_star` cross-covariance
    (DEVIATION 1758's orientation), the right-hand sides of `solve(L, .)`."""
    var out = List[Float32](capacity=n_train * n_star)
    for i in range(n_train):
        var s = ftz(wsr[i])
        for t in range(n_star):
            out.append(ftz(identical_mul(s, ftz(kcross[i * n_star + t]))))
    return out^


def gpc_latent_var(
    v: List[Float32], n_train: Int, n_star: Int, kss: Float32
) -> List[Float32]:
    """`kernel.diag(X) - einsum("ij,ij->j", v, v)` (`_gpc.py:439`), the fold
    over `i` ascending. NOT clamped: the reference does not clamp, and a
    non-positive value reaches `gpc_pi_star`'s limit arm instead."""
    var out = List[Float32](capacity=n_star)
    var vp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(v.unsafe_ptr()))
    for t in range(n_star):
        var acc: Float32
        comptime if GP_IDN_VAR_SEG:
            # fix-kg1-kernel B13: the device segmented kernel's fold
            acc = gp_var_seg_sumsq_host(v, n_train, n_star, t)
        else:
            acc = gp_var_sumsq_part(vp, 0, n_train, n_star, t)  # the device serial kernel's body
        out.append(ftz(ftz(kss) - acc))
    return out^


def gpc_latent_var_rows(v: List[Float32], n_train: Int, n_star: Int, diag: List[Float32]) -> List[Float32]:
    """`gpc_latent_var` with a k(x, x) a row (lane w737; gaussian_process/gp_diag.mojo THE VARIANCES): made with 0 for
    it, then the row's own added with one rounding."""
    var out = gpc_latent_var(v, n_train, n_star, Float32(0.0))
    for t in range(n_star):  # one addition a row, beside the fold over the training rows
        out[t] = ftz(ftz(diag[t]) + out[t])
    return out^


def _mul64(a: Float64, b: Float64) -> Float64:
    """A float64 product no code generator may contract into a neighbor's
    add (IDENTITY_PATHS row 9's pin, `identical_mul`'s float64 twin):
    `pinned_mul_f64`. It was `fma(a, b, -0.0)`, which LLVM folds into a
    contractable product (lane/pinned-mul-contract-free, 2026-09-26)."""
    return pinned_mul_f64(a, b)


def _lambda64(k: Int) -> Float64:
    if k == 0:
        return bitcast[DType.float64](GPC_LAMBDA0_BITS)
    if k == 1:
        return bitcast[DType.float64](GPC_LAMBDA1_BITS)
    if k == 2:
        return bitcast[DType.float64](GPC_LAMBDA2_BITS)
    if k == 3:
        return bitcast[DType.float64](GPC_LAMBDA3_BITS)
    return bitcast[DType.float64](GPC_LAMBDA4_BITS)


def _coef64(k: Int) -> Float64:
    if k == 0:
        return bitcast[DType.float64](GPC_COEF0_BITS)
    if k == 1:
        return bitcast[DType.float64](GPC_COEF1_BITS)
    if k == 2:
        return bitcast[DType.float64](GPC_COEF2_BITS)
    if k == 3:
        return bitcast[DType.float64](GPC_COEF3_BITS)
    return bitcast[DType.float64](GPC_COEF4_BITS)


def gpc_pi_star(mean: Float32, variance: Float32) -> Float64:
    """The probability of class 1 at one query row, `_gpc.py:320-327`."""
    # flushed before the exact widening, gpc_proba64.mojo's rule
    var mu = Float64(ftz(mean))
    var va = Float64(ftz(variance))
    var pi64 = bitcast[DType.float64](GPC_PI64_BITS)
    var acc = Float64(0.0)
    for k in range(5):
        var lam = _lambda64(k)
        var gamma = _mul64(lam, mu)
        var integral = Float64(0.0)
        if va > Float64(0.0):
            var alpha = Float64(1.0) / _mul64(Float64(2.0), va)
            # `alpha + lam * lam` in ONE rounding: `_mul64`'s fma with -0.0
            # folds to a plain product, which the default (contract=fast)
            # build then fused into this add; the explicit fma keeps those
            # bits under any contraction mode (lane/explicit-fma-contract-proof).
            var ratio = alpha / fma(lam, lam, alpha)
            var arg = _mul64(gamma, sqrt(ratio))
            var num = _mul64(sqrt(pi64 / alpha), dv(sd_erf(dw(arg))))
            var inner = _mul64(_mul64(va, Float64(2.0)), pi64)
            var den = _mul64(Float64(2.0), sqrt(inner))
            integral = num / den
        else:
            integral = _mul64(Float64(0.5), dv(sd_erf(dw(gamma))))
        # `acc + coef * integral` in ONE rounding, the default build's fusion
        acc = fma(_coef64(k), integral, acc)
    return acc + bitcast[DType.float64](GPC_HALF_COEF_SUM_BITS)


def gpc_proba(mean: List[Float32], variance: List[Float32]) raises -> List[Float64]:
    """`pi_star` per query row (class 1); the surface builds `1 - pi_star`."""
    if len(mean) != len(variance):
        raise Error(
            "gpc_proba: the latent mean holds "
            + String(len(mean))
            + " rows and the variance "
            + String(len(variance))
        )
    var n = len(mean)
    var out = List[Float64](length=n, fill=Float64(0.0))
    # a row: five terms, each a software float64 error function (fdlibm's rational forms: some thirty software
    # operations of about forty scalar ones) with three roots and four divisions: about 1,600 operations a term (lane
    # w944a: it was priced 128 a term, which put the split at 1,638 rows; this file's own floor had been 128 rows,
    # where this weight puts it again)
    var tasks = host_predict_task_count_work(n, 8192 * n)
    var chunk = host_predict_chunk(n, tasks)
    var op = out.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    def _rows(task: Int) {imm mean, imm variance, imm n, imm chunk, imm op}:
        var lo = task * chunk
        var hi = min(lo + chunk, n)
        for t in range(lo, hi):
            op.unsafe_store(t, gpc_pi_star(mean[t], variance[t]))

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    return out^


def gpc_ovr_combine_rows(col_addrs: List[Int], out_addr: Int, codes_addr: Int, n: Int) raises:
    """The host column of `classifier.mojo::gpc_ovr_combine_host`: DEVIATION
    2833's one-vs-rest combine, `gpc_proba64.mojo::gpc_ovr_combine_row` per
    row (the device kernel's statements), the same address contract (the
    columns staged class-major first)."""
    var k = len(col_addrs)
    if n <= 0 or k <= 0:
        raise Error(
            "gpc_ovr_combine: n and k must be positive, got n="
            + String(n)
            + " k="
            + String(k)
        )
    var staged = List[UInt64](unsafe_uninit_length=n * k)
    for c in range(k):
        unsafe_memcpy(
            dest=staged.unsafe_ptr().unsafe_offset(c * n),
            src=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=col_addrs[c]),
            count=n,
        )
    var cols = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(staged.unsafe_ptr()))
    var out = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=out_addr)
    var codes = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=codes_addr)
    var tasks = host_predict_task_count_work(n, 128 * n * k)  # three software float64 operations a class
    var chunk = host_predict_chunk(n, tasks)

    def _rows(task: Int) {imm cols, imm out, imm codes, imm n, imm k, imm chunk}:
        var lo = task * chunk
        var hi = min(lo + chunk, n)
        for t in range(lo, hi):
            gpc_ovr_combine_row(cols, out, codes, t, n, k)

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = staged^


def gpc_ovo_code_rows(pairs_addr: Int, codes_addr: Int, n: Int, members: Int):
    """The host column of `classifier.mojo::gpc_ovo_codes_device` (lane w849): the same row body over the same words,
    read in place."""
    var pairs = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=pairs_addr)
    var codes = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=codes_addr)
    var k = gpc_ovo_class_count(members)
    var tasks = host_predict_task_count_work(n, 128 * n * k * k)  # two or three software float64 operations a pair
    var chunk = host_predict_chunk(n, tasks)

    def _rows(task: Int) {imm pairs, imm codes, imm n, imm k, imm chunk}:
        for t in range(task * chunk, min((task + 1) * chunk, n)):
            gpc_ovo_code_row(pairs, codes, t, n, k)

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
