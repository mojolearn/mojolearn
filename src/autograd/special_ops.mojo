# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE KERNELS OF THE SPECIAL-FUNCTION FAMILY (lane scvi-1, 2026-11-29): lgamma, digamma and their VJPs, the seeded
# standard-normal draw, and the NB / ZINB / Poisson log-likelihoods and their VJP.
#
# Codes OP_SPF_FIRST..OP_SPF_LAST (7400..7419), a range no other family uses; sequence/dispatch.mojo routes them
# at the end of its compile-time chain, so no existing opcode's dispatch changes. Every body is one thread per
# element with no order to declare (a word is a function of the words it reads), through ld / st (ftz) and the
# bodies of autograd/special_fn.mojo, so HostExec and DeviceExec write the same words. The exceptions (lane scvi-3)
# are one thread per ROW: OP_SPF_LN_MEAN (its draws summed in ascending order) and OP_SPF_CSR_ROWS (a row's stored
# values in stored order), each a fixed order inside its own thread, the same on every executor.
#
# THE DRAW (OP_SPF_RANDN). Element t of randn_like at (seed, counter) is core/philox_neural.mojo neural_normal_at
# (seed lo, seed hi, stream = counter, t, mean 0, sd 1): the neural stream's Box-Muller layout (element t reads
# block t // 2, words 2 (t % 2) and 2 (t % 2) + 1), a pure function of (seed, counter, t) on every vendor and every
# launch geometry. The seed and the counter's low half are carried in Args.i0..i5 as 16-bit words, the counter's high
# word in i9, which is the block's fourth counter word (autograd/data_ops.mojo
# dropout_args' layout).
from sequence.ops import FP, Args, ld, st, mul, add
from std.memory import bitcast
from checks.numerics import ftz, identical_sqrt, identical_div
from core.elementary_words import uelementary, uelementary_slope  # audit w1474a: OP_SPF_ELEMENTARY
from core.lse_line import lse_softmax_from_max
from core.philox_neural import neural_normal_at, neural_unit_at
from autograd.special_fn import spf_unary_value, spf_unary_vjp_value, spf_count_value, spf_count_grad, SpfCountGrad
from autograd.special_fn import spf_gamma_draw, spf_poisson_draw, spf_zi_zero
from autograd.special_fn import spf_trigamma_vjp_value  # audit w1333: OP_SPF_TRIGAMMA_VJP

comptime OP_SPF_UNARY = 7400
comptime OP_SPF_UNARY_VJP = 7401
comptime OP_SPF_RANDN = 7402
comptime OP_SPF_COUNT_FWD = 7403
comptime OP_SPF_COUNT_VJP = 7404
# lane scvi-2: the count samplers (autograd/special_fn.mojo spf_gamma_draw, spf_poisson_draw, spf_zi_zero)
comptime OP_SPF_GAMMA_DRAW = 7405
comptime OP_SPF_POISSON_DRAW = 7406
comptime OP_SPF_ZI_ZERO = 7407
# lane scvi-3: the scVI inference and sparse-input kernels (autograd/scvi_model.mojo, autograd/program_runtime.mojo
# FitExtras): the logistic-normal latent mean, a CSR row block densified, a column subset
comptime OP_SPF_LN_MEAN = 7408
comptime OP_SPF_CSR_ROWS = 7409
comptime OP_SPF_TAKE_COLS = 7413
# (7410 to 7412, 7414 and 7415 are free: they were fault arms' kernels)
# lane onnx-ops-5 (2026-11-29): the seeded Bernoulli draw (ONNX Bernoulli with a seed, session code 248)
comptime OP_SPF_BERNOULLI = 7416
# audit w1333 (2027-01-01): the VJP of the trigamma node a recorded backward of digamma makes (a third derivative
# through lgamma), in a kernel of its own, so that OP_SPF_UNARY_VJP, which every lgamma and digamma backward launches,
# does not hold the zeta body of polygamma(2, x) (its inlined size on Metal; AGENTS.md part 6)
comptime OP_SPF_TRIGAMMA_VJP = 7417
# audit w1474a (2027-01-02): log1p, expm1, arctan, arcsin and tan of a program the library wrote (session codes 320..324), and
# their VJP, in kernels of their own, so that no kernel another operation launches holds their bodies
comptime OP_SPF_ELEMENTARY = 7418
comptime OP_SPF_ELEMENTARY_VJP = 7419
comptime OP_SPF_FIRST = 7400
comptime OP_SPF_LAST = 7419


@always_inline
def spf_seed_args(seed: UInt64, counter: Int) -> Args:
    """The draw's scalar slots: i0..i3 the 64-bit seed as 16-bit words (low first), i4, i5 the counter's low 32
    bits, i9 its high word (below 2^31: the callers refuse a negative counter)."""
    var a = Args()
    a.i0 = Int(seed & UInt64(0xFFFF))
    a.i1 = Int((seed >> UInt64(16)) & UInt64(0xFFFF))
    a.i2 = Int((seed >> UInt64(32)) & UInt64(0xFFFF))
    a.i3 = Int((seed >> UInt64(48)) & UInt64(0xFFFF))
    a.i4 = counter & 0xFFFF
    a.i5 = (counter >> 16) & 0xFFFF
    a.i9 = counter >> 32
    return a


@always_inline
def _spf_randn_word(t: Int, a: Args) -> Float32:
    var seed_lo = UInt32(a.i0) | (UInt32(a.i1) << UInt32(16))
    var seed_hi = UInt32(a.i2) | (UInt32(a.i3) << UInt32(16))
    var stream = UInt32(a.i4) | (UInt32(a.i5) << UInt32(16))
    return neural_normal_at(seed_lo, seed_hi, stream, t, Float32(0), Float32(1), UInt32(a.i9))


@always_inline
def op_spf_unary(t: Int, a: Args):
    """p0 x, p1 y. i1 kind (autograd/special_fn.mojo SPF_LGAMMA, SPF_DIGAMMA). Thread t = element t."""
    st(a.p1, t, spf_unary_value(a.i1, ld(a.p0, t)))


@always_inline
def op_spf_unary_vjp(t: Int, a: Args):
    """p0 the forward input, p2 upstream, p3 destination. i1 kind. Thread t = element t."""
    st(a.p3, t, spf_unary_vjp_value(a.i1, ld(a.p2, t), ld(a.p0, t)))


@always_inline
def op_spf_trigamma_vjp(t: Int, a: Args):
    """p0 the forward input, p2 upstream, p3 destination (OP_SPF_UNARY_VJP's slots). Thread t = element t: the
    upstream times polygamma(2, x) (audit w1333)."""
    st(a.p3, t, spf_trigamma_vjp_value(ld(a.p2, t), ld(a.p0, t)))


@always_inline
def op_spf_elementary(t: Int, a: Args):
    """p0 x, p1 y. i1 the function (core/elementary_words.mojo EW_*). Thread t = element t (audit w1474a)."""
    st(a.p1, t, uelementary[DType.float32](a.i1, ld(a.p0, t)))


@always_inline
def op_spf_elementary_vjp(t: Int, a: Args):
    """p0 what the slope is a function of: the forward's input, or its value for expm1 and tan; p2 upstream, p3 destination. i1
    the function. Thread t = element t: the upstream times the slope (audit w1474a)."""
    var w = ld(a.p0, t)
    st(a.p3, t, mul(ld(a.p2, t), uelementary_slope[DType.float32](a.i1, w, w)))


@always_inline
def op_spf_randn(t: Int, a: Args):
    """p0 y. i0..i5 spf_seed_args. Thread t = element t: a standard normal word."""
    st(a.p0, t, _spf_randn_word(t, a))


@always_inline
def op_spf_count_fwd(t: Int, a: Args):
    """p0 x (counts), p1 mu, p2 theta (unread for Poisson), p3 pi logits (read for ZINB only), p4 the
    log-likelihood. i1 kind, f0 eps. Thread t = element t."""
    var kind = a.i1
    var theta = Float32(0)
    var pi = Float32(0)
    # the operands a kind does not take may be unbound: a branch, never a pointer select
    if kind != 3:
        theta = ld(a.p2, t)
    if kind == 2:
        pi = ld(a.p3, t)
    st(a.p4, t, spf_count_value(kind, ld(a.p0, t), ld(a.p1, t), theta, pi, a.f0))


@always_inline
def op_spf_count_vjp(t: Int, a: Args):
    """p0 x, p1 mu, p2 theta, p3 pi (as the forward binds them), p5 upstream; destinations p6 x (+0.0), p7 mu,
    p8 theta (NB, ZINB), p9 pi (ZINB). i1 kind, f0 eps. Thread t = element t."""
    var kind = a.i1
    var theta = Float32(0)
    var pi = Float32(0)
    if kind != 3:
        theta = ld(a.p2, t)
    if kind == 2:
        pi = ld(a.p3, t)
    var g = ld(a.p5, t)
    var d = spf_count_grad(kind, ld(a.p0, t), ld(a.p1, t), theta, pi, a.f0)
    st(a.p6, t, Float32(0))
    st(a.p7, t, mul(g, d.d_mu))
    if kind != 3:
        st(a.p8, t, mul(g, d.d_theta))
    if kind == 2:
        st(a.p9, t, mul(g, d.d_pi))


@always_inline
def _spf_stream_words(a: Args) -> SIMD[DType.uint32, 4]:
    """(seed lo, seed hi, stream lo, stream hi) of spf_seed_args' slots."""
    var seed_lo = UInt32(a.i0) | (UInt32(a.i1) << UInt32(16))
    var seed_hi = UInt32(a.i2) | (UInt32(a.i3) << UInt32(16))
    var stream = UInt32(a.i4) | (UInt32(a.i5) << UInt32(16))
    return SIMD[DType.uint32, 4](seed_lo, seed_hi, stream, UInt32(a.i9))


@always_inline
def op_spf_gamma_draw(t: Int, a: Args):
    """p0 concentration (alpha), p1 rate, p2 the draw. i0..i5 spf_seed_args. Thread t = element t."""
    var w = _spf_stream_words(a)
    st(a.p2, t, spf_gamma_draw(w[0], w[1], w[2], w[3], t, ld(a.p0, t), ld(a.p1, t)))


@always_inline
def op_spf_poisson_draw(t: Int, a: Args):
    """p0 rate, p1 the count. i0..i5 spf_seed_args. Thread t = element t."""
    var w = _spf_stream_words(a)
    st(a.p1, t, spf_poisson_draw(w[0], w[1], w[2], w[3], t, ld(a.p0, t)))


@always_inline
def op_spf_zi_zero(t: Int, a: Args):
    """p0 counts (written in place: a structural zero is +0.0), p1 zero-inflation logits. i0..i5 spf_seed_args.
    Thread t = element t."""
    var w = _spf_stream_words(a)
    if spf_zi_zero(w[0], w[1], w[2], w[3], t, ld(a.p1, t)):
        st(a.p0, t, Float32(0))


@always_inline
def op_spf_ln_mean(t: Int, a: Args):
    """THE LOGISTIC-NORMAL LATENT MEAN (lane scvi-3; scvi-tools `get_latent_representation(give_mean=True)` of a
    `latent_distribution="ln"` model: the mean over `mc_samples` draws of softmax(q_m + sqrt(q_v) eps)).
    p0 q_m (rows, K), p1 q_v (rows, K), p2 the mean (rows, K), p3 this row's draw (rows, K scratch), p4 this
    row's sqrt(q_v) (rows, K scratch). i0..i5 spf_seed_args, i6 K, i7 S (the draws), i8 the cell index of row 0.
    Thread t = row t: sqrt(q_v) once, then for each draw d ascending the K words z_k = q_m + sd eps (eps the
    neural normal at index ((i8 + t) S + d) K + k of the stream: a pure function of the cell, the draw and the
    coordinate, never of the chunking or the launch), the softmax of the row (
    core/lse_line.mojo lse_softmax_from_max, the tape's softmax body), added to the sum; then the sum times 1 / S. Every draw of
    every cell in ONE launch, the encoder's outputs read in place: no replay per draw."""
    var k_dim = a.i6
    var draws = a.i7
    var base = t * k_dim
    var w = _spf_stream_words(a)
    var top = Float32(0)
    for k in range(k_dim):  # this row's K words: the mean zeroed, the scale once
        st(a.p2, base + k, Float32(0))
        st(a.p4, base + k, ftz(identical_sqrt(ld(a.p1, base + k))))
    var cell = a.i8 + t
    for d in range(draws):  # this row's draws, ascending (the sum's one order)
        var first = (cell * draws + d) * k_dim
        for k in range(k_dim):  # the draw's K words and their maximum
            var e = neural_normal_at(w[0], w[1], w[2], first + k, Float32(0), Float32(1), w[3])
            var z = add(ld(a.p0, base + k), mul(ld(a.p4, base + k), e))
            st(a.p3, base + k, z)
            top = z if k == 0 else max(top, z)
        lse_softmax_from_max(a.p3, a.p3, base, 1, k_dim, top)
        for k in range(k_dim):  # the draw added to the row's sum
            st(a.p2, base + k, add(ld(a.p2, base + k), ld(a.p3, base + k)))
    var inv = ftz(identical_div(Float32(1), Float32(draws)))
    for k in range(k_dim):  # the sum to the mean
        st(a.p2, base + k, mul(ld(a.p2, base + k), inv))


@always_inline
def op_spf_csr_rows(t: Int, a: Args):
    """A BLOCK OF CSR ROWS AS DENSE ROWS (lane scvi-3: scVI's sparse counts, densified per minibatch on the device).
    p0 indptr (int32 words), p1 indices (int32 words), p2 data (float32), p3 the destination (count, i0), zeroed by
    the caller (one OP_FILL); p4 the row table (float32 row numbers; read when i2 != 0), p5 the order (float32
    positions; read when i3 != 0). i0 the width, i1 the first position, i4 the table's offset. Thread t =
    destination row t: position i1 + t, through the order when given, through the table (at i4 + that) when given,
    names CSR row r; every stored value of row r is added to its column in stored order (a duplicate column sums,
    as scipy's toarray). The structure was checked once at admission (core/csr_structure_check.mojo): no index is
    tested here. The operands a call does not take may be unbound: a branch, never a pointer select."""
    var j = a.i1 + t
    if a.i3 != 0:
        j = Int(a.p5.unsafe_load(j))
    var row = j
    if a.i2 != 0:
        row = Int(a.p4.unsafe_load(a.i4 + j))
    var lo = Int(bitcast[DType.int32](a.p0.unsafe_load(row)))
    var hi = Int(bitcast[DType.int32](a.p0.unsafe_load(row + 1)))
    var base = t * a.i0
    for e in range(lo, hi):  # this row's stored values, in stored order
        var c = Int(bitcast[DType.int32](a.p1.unsafe_load(e)))
        st(a.p3, base + c, add(ld(a.p3, base + c), ld(a.p2, e)))


@always_inline
def op_spf_take_cols(t: Int, a: Args):
    """A column subset (lane scvi-3: scVI's `gene_list`). p0 the source rows (i0 columns), p1 the kept columns
    (float32 column numbers, i1 of them), p2 the destination (rows, i1). Thread t = destination element t: a word
    copy (no arithmetic, the source word as it is)."""
    var r = t // a.i1
    var j = t - r * a.i1
    var c = Int(a.p1.unsafe_load(j))
    a.p2.unsafe_store(t, a.p0.unsafe_load(r * a.i0 + c))


@always_inline
def op_spf_bernoulli(t: Int, a: Args):
    """lane onnx-ops-5: element t of a Bernoulli draw at (seed, counter): 1.0 when the neural stream's uniform word
    of element t (core/philox_neural.mojo neural_unit_at, the dropout coin: an exact multiple of 2^-24 in [0, 1))
    is below the probability p[t], else 0.0 (torch.bernoulli's u < p). p = 0 never draws 1, p = 1 always does, a
    NaN p draws 0. A pure function of (seed, counter, t, p[t]) on every vendor and launch geometry. p0 the
    probabilities, p1 the draw; i0..i5 spf_seed_args."""
    var seed_lo = UInt32(a.i0) | (UInt32(a.i1) << UInt32(16))
    var seed_hi = UInt32(a.i2) | (UInt32(a.i3) << UInt32(16))
    var stream = UInt32(a.i4) | (UInt32(a.i5) << UInt32(16))
    var u = neural_unit_at(seed_lo, seed_hi, stream, t, UInt32(a.i9))
    st(a.p1, t, Float32(1.0) if u < ld(a.p0, t) else Float32(0.0))


@always_inline
def apply_special[OP: Int](t: Int, a: Args):
    comptime if OP == OP_SPF_UNARY:
        op_spf_unary(t, a)
    elif OP == OP_SPF_UNARY_VJP:
        op_spf_unary_vjp(t, a)
    elif OP == OP_SPF_RANDN:
        op_spf_randn(t, a)
    elif OP == OP_SPF_COUNT_FWD:
        op_spf_count_fwd(t, a)
    elif OP == OP_SPF_COUNT_VJP:
        op_spf_count_vjp(t, a)
    elif OP == OP_SPF_GAMMA_DRAW:
        op_spf_gamma_draw(t, a)
    elif OP == OP_SPF_POISSON_DRAW:
        op_spf_poisson_draw(t, a)
    elif OP == OP_SPF_ZI_ZERO:
        op_spf_zi_zero(t, a)
    elif OP == OP_SPF_LN_MEAN:
        op_spf_ln_mean(t, a)
    elif OP == OP_SPF_CSR_ROWS:
        op_spf_csr_rows(t, a)
    elif OP == OP_SPF_TAKE_COLS:
        op_spf_take_cols(t, a)
    # lane onnx-ops-5 (after every older code)
    elif OP == OP_SPF_BERNOULLI:
        op_spf_bernoulli(t, a)
    # audit w1333 (after every older code)
    elif OP == OP_SPF_TRIGAMMA_VJP:
        op_spf_trigamma_vjp(t, a)
    # audit w1474a (after every older code)
    elif OP == OP_SPF_ELEMENTARY:
        op_spf_elementary(t, a)
    elif OP == OP_SPF_ELEMENTARY_VJP:
        op_spf_elementary_vjp(t, a)
