# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Lane p090n-optim (2026-12-01): the element bodies of the losses `Sequential.compile(loss=...)` gained after
# lane nn-losses: torch.nn.BCELoss (on probabilities), PoissonNLLLoss (log_input and full, eps 1e-8),
# SoftMarginLoss and HingeEmbeddingLoss (margin). MultiLabelSoftMarginLoss is BCEWithLogitsLoss's element body
# (autograd/nn_losses.mojo bce_logits_term with pos_weight 1) averaged over the classes, so it has no body here.
# Each is ONE `@always_inline` body called by autograd/loss_ops.mojo's loss_term / loss_term_dp / loss_term_dy,
# which every column runs (the host loop, OP_LS_KIND_* + kind, the loss fold's leaf chain). No launch,
# allocation or Python in a body. The kinds are tested in loss_ops after every older kind.
from sequence.ops import add, sub, mul
from checks.numerics import ftz, identical_div, identical_exp, identical_log, identical_log1p, identical_sigmoid
from autograd.nn_losses import bce_softplus_neg

# Elementwise loss kinds of this lane (the kind of OP_LS_KIND_* + kind), after autograd/nn_losses.mojo's 8..10.
comptime LS_BCE = 11
comptime LS_POISSON_LOG = 12        # PoissonNLLLoss(log_input=True, full=False)
comptime LS_POISSON = 13            # log_input=False
comptime LS_POISSON_LOG_FULL = 14   # log_input=True, full=True
comptime LS_POISSON_FULL = 15       # log_input=False, full=True
comptime LS_SOFT_MARGIN = 16
comptime LS_HINGE_EMBEDDING = 17    # the kind's scalar is the margin
comptime LS2_FIRST = LS_BCE
comptime LS2_LAST = LS_HINGE_EMBEDDING

#: torch's constants: BCELoss clamps each log at -100 and its gradient's denominator at 1e-12; PoissonNLLLoss's
#: eps (log_input=False) is its default 1e-8, fixed here (compile's eps is the optimizer's).
comptime _BCE_LOG_FLOOR = Float32(-100.0)
comptime _BCE_GRAD_EPS = Float32(1e-12)
comptime _POISSON_EPS = Float32(1e-8)
comptime _HALF_LOG_2PI = Float32(0.9189385332046727)


@always_inline
def ls2_kind(kind: Int) -> Bool:
    return kind >= LS2_FIRST and kind <= LS2_LAST


@always_inline
def _floor_log(x: Float32) -> Float32:
    return x if x > _BCE_LOG_FLOOR else _BCE_LOG_FLOOR


# ---------------------------------------------------------------- BCELoss
@always_inline
def bce_term(p: Float32, y: Float32) -> Float32:
    """-(y max(log p, -100) + (1 - y) max(log(1 - p), -100)), p a probability."""
    var lp = _floor_log(ftz(identical_log(p)))
    var lq = _floor_log(ftz(identical_log1p(-p)))
    return -add(mul(y, lp), mul(sub(Float32(1), y), lq))


@always_inline
def bce_dp(p: Float32, y: Float32, g: Float32) -> Float32:
    """torch's binary_cross_entropy_backward: g (p - y) / max((1 - p) p, 1e-12)."""
    var den = mul(sub(Float32(1), p), p)
    if not (den > _BCE_GRAD_EPS):
        den = _BCE_GRAD_EPS
    return mul(g, ftz(identical_div(sub(p, y), den)))


@always_inline
def bce_dy(p: Float32, y: Float32, g: Float32) -> Float32:
    """g (max(log(1 - p), -100) - max(log p, -100))."""
    var lp = _floor_log(ftz(identical_log(p)))
    var lq = _floor_log(ftz(identical_log1p(-p)))
    return mul(g, sub(lq, lp))


# ---------------------------------------------------------------- PoissonNLLLoss
@always_inline
def _stirling(y: Float32) -> Float32:
    """full=True's term y log y - y + 0.5 log(2 pi y) for y > 1, else 0."""
    if not (y > Float32(1)):
        return Float32(0)
    var ly = ftz(identical_log(y))
    return add(sub(mul(y, ly), y), add(mul(Float32(0.5), ly), _HALF_LOG_2PI))


@always_inline
def poisson_term[KIND: Int](p: Float32, y: Float32) -> Float32:
    """log_input: exp(p) - y p; else p - y log(p + eps); full adds the Stirling term. KIND is a compile-time
    parameter (one kernel per kind: Apple's shader compiler does not finish a kernel that chooses its loss
    formula by a run-time kind, docs/MODULAR_ASKS.md)."""
    var base: Float32
    comptime if KIND == LS_POISSON_LOG or KIND == LS_POISSON_LOG_FULL:
        base = sub(ftz(identical_exp(p)), mul(y, p))
    else:
        base = sub(p, mul(y, ftz(identical_log(add(p, _POISSON_EPS)))))
    comptime if KIND == LS_POISSON_LOG_FULL or KIND == LS_POISSON_FULL:
        return add(base, _stirling(y))
    else:
        return base


@always_inline
def poisson_dp[KIND: Int](p: Float32, y: Float32, g: Float32) -> Float32:
    comptime if KIND == LS_POISSON_LOG or KIND == LS_POISSON_LOG_FULL:
        return mul(g, sub(ftz(identical_exp(p)), y))
    else:
        return mul(g, sub(Float32(1), ftz(identical_div(y, add(p, _POISSON_EPS)))))


@always_inline
def poisson_dy[KIND: Int](p: Float32, y: Float32, g: Float32) -> Float32:
    var d: Float32
    comptime if KIND == LS_POISSON_LOG or KIND == LS_POISSON_LOG_FULL:
        d = -p
    else:
        d = -ftz(identical_log(add(p, _POISSON_EPS)))
    comptime if KIND == LS_POISSON_LOG_FULL or KIND == LS_POISSON_FULL:
        if y > Float32(1):
            # d/dy of the Stirling term: log y + 0.5 / y
            d = add(d, add(ftz(identical_log(y)), ftz(identical_div(Float32(0.5), y))))
    return mul(g, d)


# ---------------------------------------------------------------- SoftMarginLoss
@always_inline
def soft_margin_term(p: Float32, y: Float32) -> Float32:
    """log(1 + exp(-y p)), the stable softplus(-y p)."""
    return bce_softplus_neg(mul(y, p))


@always_inline
def soft_margin_dp(p: Float32, y: Float32, g: Float32) -> Float32:
    """-g y sigmoid(-y p)."""
    return -mul(g, mul(y, ftz(identical_sigmoid(-mul(y, p)))))


@always_inline
def soft_margin_dy(p: Float32, y: Float32, g: Float32) -> Float32:
    return -mul(g, mul(p, ftz(identical_sigmoid(-mul(y, p)))))


# ---------------------------------------------------------------- HingeEmbeddingLoss
@always_inline
def hinge_embedding_term(p: Float32, y: Float32, margin: Float32) -> Float32:
    """torch's form: max(margin - p, 0) where y != 1, plus p where y != -1 (y is 1 or -1: one of the two)."""
    var r = Float32(0)
    if y != Float32(1):
        var m = sub(margin, p)
        if m > Float32(0):
            r = m
    if y != Float32(-1):
        r = add(r, p)
    return r


@always_inline
def hinge_embedding_dp(p: Float32, y: Float32, margin: Float32, g: Float32) -> Float32:
    """clamp_min's gradient passes at equality (torch: self >= min)."""
    var d = Float32(0)
    if y != Float32(1) and sub(margin, p) >= Float32(0):
        d = Float32(-1)
    if y != Float32(-1):
        d = add(d, Float32(1))
    return mul(g, d)


# ---------------------------------------------------------------- the dispatch loss_ops calls (after its own kinds)
# KIND is a compile-time parameter: each kind is its own kernel (autograd/loss_ops.mojo loss_term).
@always_inline
def ls2_term[KIND: Int](p: Float32, y: Float32, delta: Float32) -> Float32:
    comptime if KIND == LS_BCE:
        return bce_term(p, y)
    elif KIND == LS_SOFT_MARGIN:
        return soft_margin_term(p, y)
    elif KIND == LS_HINGE_EMBEDDING:
        return hinge_embedding_term(p, y, delta)
    else:
        return poisson_term[KIND](p, y)


@always_inline
def ls2_dp[KIND: Int](p: Float32, y: Float32, delta: Float32, g: Float32) -> Float32:
    comptime if KIND == LS_BCE:
        return bce_dp(p, y, g)
    elif KIND == LS_SOFT_MARGIN:
        return soft_margin_dp(p, y, g)
    elif KIND == LS_HINGE_EMBEDDING:
        return hinge_embedding_dp(p, y, delta, g)
    else:
        return poisson_dp[KIND](p, y, g)


@always_inline
def ls2_dy[KIND: Int](p: Float32, y: Float32, delta: Float32, g: Float32) -> Float32:
    comptime if KIND == LS_BCE:
        return bce_dy(p, y, g)
    elif KIND == LS_SOFT_MARGIN:
        return soft_margin_dy(p, y, g)
    elif KIND == LS_HINGE_EMBEDDING:
        # the target is a label (1 or -1): no gradient
        return Float32(0)
    else:
        return poisson_dy[KIND](p, y, g)
