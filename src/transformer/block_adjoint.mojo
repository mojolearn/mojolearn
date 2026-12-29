# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The backward of the decoder block's options (transformer/block_options.mojo), one body each, read by the device's
kernels (autograd/kernels/transformer_options.mojo) and the host's walk
(transformer/checks/transformer_backward_options.mojo): the words of both columns are these statements'.

Each is the derivative of statements the forward has (transformer/checks/transformer_oracle.mojo, the DEVIATION numbers of
transformer/block_options.mojo):

  norm "rmsnorm_offset"   y = (1 + w) h: the RMSNorm's own backward with the weight 1 + w; d(1 + w) / dw = 1.
  norm "layernorm"        sequence/layernorm.mojo `op_ln_bwd_x`, `op_ln_bwd_w`, the LayerNorm layer's own, over the
                          forward's mean and `rsqrt(sumsq / d + eps)`.
  mlp gelu, geglu         autograd/import_ops.mojo's GELU derivative, `Session.gelu`'s own.
  a bias                  y = x W' + b: the bias has the column sums of y's gradient, a product with a row of ones.
  qk_norm                 the RMSNorm's own backward, one row a head, `head_dim` wide.
  rope_dim < head_dim     the rotated columns the transposed rotation, the others their gradient as it is.
  attn_softcap            s = cap tanh(s0 / cap): ds0 = ds (1 - tanh^2), tanh read back as s / cap.
"""

from autograd.import_ops import IMP_GELU_ERF, IMP_GELU_TANH, imp_unary_vjp_value
from checks.numerics import ftz, identical_div, identical_mul, identical_rsqrt


@always_inline
def offset_weight(w: Float32) -> Float32:
    """Gemma's norm weight, 1 + w (DEVIATION 2938)."""
    return ftz(Float32(1.0) + ftz(w))


@always_inline
def norm_rstd(sumsq: Float32, dm: Int, eps: Float32) -> Float32:
    """A norm row's reciprocal root from its recorded sum of squares, the forward's own statements."""
    var mean = ftz(identical_div(ftz(sumsq), Float32(dm)))
    return ftz(identical_rsqrt(ftz(mean + eps)))


@always_inline
def gelu_adjoint[TANH: Bool](g: Float32, x: Float32) -> Float32:
    """g times the slope of GELU at x: the erf form, or (`TANH`) the tanh form."""
    comptime if TANH:
        return imp_unary_vjp_value(IMP_GELU_TANH, ftz(g), ftz(x), Float32(0.0), Float32(0.0), Float32(0.0))
    return imp_unary_vjp_value(IMP_GELU_ERF, ftz(g), ftz(x), Float32(0.0), Float32(0.0), Float32(0.0))


@always_inline
def rope_adjoint(d: Float32, partner: Float32, cos_v: Float32, sin_v: Float32) -> Float32:
    """One word of the transposed rotation: `partner` is +d[j + half] for a column of the lower half and -d[j - half]
    for one of the upper (two products and one add that is not fused, as the forward's)."""
    var a = ftz(identical_mul(ftz(d), ftz(cos_v)))
    var b = ftz(identical_mul(partner, ftz(sin_v)))
    return ftz(ftz(a) + ftz(b))


@always_inline
def softcap_adjoint(g: Float32, s: Float32, cap: Float32) -> Float32:
    """The gradient of a score before its cap from `g`, the capped score's, and `s`, the capped score."""
    var th = ftz(identical_div(ftz(s), cap))
    var slope = ftz(Float32(1.0) - ftz(identical_mul(th, th)))
    return ftz(identical_mul(ftz(g), slope))
