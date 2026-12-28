# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE-TARGET LOSSES OF THE QUASI-NEWTON SOLVER, ONE ROW: each loss's value (`Lz`) and its derivative in the decision
value (`Dlz`), read by the device kernels (glm_logistic.mojo, glm_linear.mojo, glm_svm.mojo and the fused passes of
glm_base.mojo) and by the CPU column (glm/host/qn_oracle.mojo, which held a second copy of all twelve). The references,
the rounding of each step and DEVIATION 708 and 714 are in those files' notes. A leaf: no device import, no state."""
from checks.numerics import ftz, identical_exp, identical_log, identical_mul_add
from glm.impl.linear_model.qn import (
    QN_LOSS_ABS, QN_LOSS_LOGISTIC, QN_LOSS_SQUARED, QN_LOSS_SVC_L1, QN_LOSS_SVC_L2, QN_LOSS_SVR_L1, QNLossWords,
)


@always_inline
def logistic_lz(y: Float32, z: Float32) -> Float32:
    """`Lz::operator()(y, z)`: `-log_sigmoid((2y - 1) z)`."""
    var ytil = ftz(identical_mul_add(Float32(2.0), y, Float32(-1.0)))
    var x = ftz(ytil * z)
    # log_sigmoid
    var e = ftz(identical_exp(x if x < Float32(0.0) else -x))
    var temp = ftz(identical_log(ftz(Float32(1.0) + e)))
    var ls = ftz(x - temp) if x < Float32(0.0) else -temp
    return -ls


@always_inline
def logistic_dlz(y: Float32, z: Float32) -> Float32:
    """`Dlz::operator()(y, z)`."""
    var ez = ftz(identical_exp(z if z < Float32(0.0) else -z))
    var numerator = ez if z < Float32(0.0) else Float32(1.0)
    var q = ftz(numerator / ftz(Float32(1.0) + ez))
    return ftz(q - y)


@always_inline
def squared_lz(y: Float32, z: Float32) -> Float32:
    """`SquaredLoss::Lz`: `diff * diff * 0.5`."""
    var diff = ftz(z - y)
    return ftz(ftz(diff * diff) * Float32(0.5))


@always_inline
def squared_dlz(y: Float32, z: Float32) -> Float32:
    """`SquaredLoss::Dlz`: `z - y`."""
    return ftz(z - y)


@always_inline
def abs_lz(y: Float32, z: Float32) -> Float32:
    """`AbsLoss::Lz`: `|z - y|`."""
    return abs(ftz(z - y))


@always_inline
def abs_dlz(y: Float32, z: Float32) -> Float32:
    """`AbsLoss::Dlz`: `z > y ? 1 : (z < y ? -1 : 0)`."""
    if z > y:
        return Float32(1.0)
    if z < y:
        return Float32(-1.0)
    return Float32(0.0)


@always_inline
def _s_of(y: Float32) -> Float32:
    """`T s = 2 * y - 1`."""
    return ftz(identical_mul_add(Float32(2.0), y, Float32(-1.0)))


@always_inline
def _hinge(s: Float32, z: Float32) -> Float32:
    """`raft::max<T>(0, 1 - s * z)`, value-first."""
    var v = ftz(identical_mul_add(-s, z, Float32(1.0)))
    return max(v, Float32(0.0))


@always_inline
def rounded_loss(v: Float32, words: QNLossWords) -> Float32:
    """`v` >= 0 (a hinge's or a dead zone's excess), or with a smoothing width its rounded form
    (glm/impl/linear_model/qn.mojo QN_SMOOTH_STAGES): v^2 / (2 width) up to the width, then v less half of it."""
    if words[1] == Float32(0.0):
        return v
    var u = ftz(v * words[1])
    if u < Float32(1.0):
        return ftz(Float32(0.5) * ftz(v * u))
    return ftz(v - words[2])


@always_inline
def rounded_slope(v: Float32, words: QNLossWords) -> Float32:
    """The derivative of `rounded_loss` at a smoothing width: v / width, at most 1."""
    var u = ftz(v * words[1])
    return u if u < Float32(1.0) else Float32(1.0)


@always_inline
def svc_l1_lz(y: Float32, z: Float32, words: QNLossWords) -> Float32:
    return rounded_loss(_hinge(_s_of(y), z), words)


@always_inline
def svc_l1_dlz(y: Float32, z: Float32) -> Float32:
    var s = _s_of(y)
    if ftz(s * z) <= Float32(1.0):
        return -s
    return Float32(0.0)


@always_inline
def svc_l1_dlz(y: Float32, z: Float32, words: QNLossWords) -> Float32:
    """`svc_l1_dlz`, or at a smoothing width the rounded hinge's derivative."""
    if words[1] == Float32(0.0):
        return svc_l1_dlz(y, z)
    var s = _s_of(y)
    return ftz(-s * rounded_slope(_hinge(s, z), words))


@always_inline
def svc_l2_lz(y: Float32, z: Float32) -> Float32:
    var t = _hinge(_s_of(y), z)
    return ftz(t * t)


@always_inline
def svc_l2_dlz(y: Float32, z: Float32) -> Float32:
    """DEVIATION 714: `2 (z - s)`, the derivative of `lz`; theirs is `z - s`."""
    var s = _s_of(y)
    if ftz(s * z) <= Float32(1.0):
        return ftz(Float32(2.0) * ftz(z - s))
    return Float32(0.0)


@always_inline
def _svr_dead_zone(t: Float32, eps: Float32) -> Float32:
    """`t > eps ? t - eps : (t < -eps ? -t - eps : 0)`: the epsilon-
    insensitive magnitude, `SVRL1Loss::Lz` and `SVRL2Loss::Lz`'s `s`."""
    if t > eps:
        return ftz(t - eps)
    if t < -eps:
        return ftz(-t - eps)
    return Float32(0.0)


@always_inline
def svr_l1_lz(y: Float32, z: Float32, eps: Float32) -> Float32:
    return _svr_dead_zone(ftz(y - z), eps)


@always_inline
def svr_l1_dlz(y: Float32, z: Float32, eps: Float32) -> Float32:
    var t = ftz(y - z)
    if t > eps:
        return Float32(-1.0)
    if t < -eps:
        return Float32(1.0)
    return Float32(0.0)


@always_inline
def svr_l1_lz(y: Float32, z: Float32, words: QNLossWords) -> Float32:
    return rounded_loss(_svr_dead_zone(ftz(y - z), words[0]), words)


@always_inline
def svr_l1_dlz(y: Float32, z: Float32, words: QNLossWords) -> Float32:
    """`svr_l1_dlz`, or at a smoothing width the rounded loss's derivative."""
    var sign = svr_l1_dlz(y, z, words[0])
    if words[1] == Float32(0.0):
        return sign
    return ftz(sign * rounded_slope(_svr_dead_zone(ftz(y - z), words[0]), words))


@always_inline
def svr_l2_lz(y: Float32, z: Float32, eps: Float32) -> Float32:
    var s = _svr_dead_zone(ftz(y - z), eps)
    return ftz(s * s)


@always_inline
def svr_l2_dlz(y: Float32, z: Float32, eps: Float32) -> Float32:
    """`-2 * (t > eps ? t - eps : (t < -eps ? (t + eps) : 0))`."""
    var t = ftz(y - z)
    var inner = Float32(0.0)
    if t > eps:
        inner = ftz(t - eps)
    elif t < -eps:
        inner = ftz(t + eps)
    return ftz(Float32(-2.0) * inner)


@always_inline
def qn_row_loss(
    loss: Int, yi: Float32, zi: Float32, loss_words: QNLossWords,
    mut lt: Float32, mut dz: Float32,
):
    """The per-row `lz`, `dlz` pair of a one-target loss."""
    if loss == QN_LOSS_LOGISTIC:
        lt = logistic_lz(yi, zi)
        dz = logistic_dlz(yi, zi)
    elif loss == QN_LOSS_SQUARED:
        lt = squared_lz(yi, zi)
        dz = squared_dlz(yi, zi)
    elif loss == QN_LOSS_ABS:
        lt = abs_lz(yi, zi)
        dz = abs_dlz(yi, zi)
    elif loss == QN_LOSS_SVC_L1:
        lt = svc_l1_lz(yi, zi, loss_words)
        dz = svc_l1_dlz(yi, zi, loss_words)
    elif loss == QN_LOSS_SVC_L2:
        lt = svc_l2_lz(yi, zi)
        dz = svc_l2_dlz(yi, zi)
    elif loss == QN_LOSS_SVR_L1:
        lt = svr_l1_lz(yi, zi, loss_words)
        dz = svr_l1_dlz(yi, zi, loss_words)
    else:
        lt = svr_l2_lz(yi, zi, loss_words[0])
        dz = svr_l2_dlz(yi, zi, loss_words[0])


@always_inline
def qn_row_lz(loss: Int, yi: Float32, zi: Float32, loss_words: QNLossWords) -> Float32:
    """The per-row loss value alone (the batch candidates need no dZ)."""
    if loss == QN_LOSS_LOGISTIC:
        return logistic_lz(yi, zi)
    if loss == QN_LOSS_SQUARED:
        return squared_lz(yi, zi)
    if loss == QN_LOSS_ABS:
        return abs_lz(yi, zi)
    if loss == QN_LOSS_SVC_L1:
        return svc_l1_lz(yi, zi, loss_words)
    if loss == QN_LOSS_SVC_L2:
        return svc_l2_lz(yi, zi)
    if loss == QN_LOSS_SVR_L1:
        return svr_l1_lz(yi, zi, loss_words)
    return svr_l2_lz(yi, zi, loss_words[0])
