# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ACTIVATION OF A MIXTURE-OF-EXPERTS BLOCK (hidden_act), once for its five hidden products (sequence/moe.mojo's
item and moe_tiled_fast / moe_reg_fast / moe_mma_fast / moe_grouped's kernels) and the gradient's gate.

Every product has two entries of one body: `ANY` False is 'silu', the fused form as it was (no branch, no word more in
its loop, no word more among its kernel's arguments: lane w1051), under OP_MOE_HIDDEN / OP_MOEB_DGU; `ANY` True reads
the activation's code from the launch's arguments, under OP_MOEB_HIDDEN_ACT / OP_MOEB_DGU_ACT. A launch picks the code
once (sequence/moe_act_launch.mojo): which activation a block has is known when it runs. What a build compiles: an
identical one the products once, in the shared GEMM, and the small epilogue twice (sequence/moe_grouped.mojo); a fast
one the fused kernels its target launches, twice.

A KERNEL HOLDS THE FORMULAS ONCE. AGENTS.md part 6 names a kernel that picks its float formula by a run-time code as a
risk of Apple's shader compiler, so each kernel of the ANY form has `moe_act[True]` at one site: the grouped epilogue and
the tiled product call it once, the register and matrix-unit products and the one-launch arm in a loop over a thread's
cells; the gate's gradient (OP_MOEB_DGU_ACT) has it once beside `moe_act_vjp`, once, and the tape's GELU gradients, once.
The form is that of autograd/import_ops.mojo's unary kernels (31 kinds at one site, launched one by one on every GPU
column by checks/native_tests/unary_kind_kernels.mojo).

The codes, their spellings and a block's options word: sequence/moe_act_words.mojo. A LEAF: no state."""
from checks.numerics import (
    ftz, identical_div, identical_erf, identical_exp, identical_gelu_erf, identical_gelu_tanh, identical_leaky_relu,
    identical_leaky_relu_vjp, identical_mish, identical_mish_vjp, identical_sigmoid, identical_silu, identical_tanh,
)
from sequence.moe_act_words import (
    MOE_ACT_GELU, MOE_ACT_GELU_10, MOE_ACT_GELU_TANH, MOE_ACT_LAPLACE, MOE_ACT_LEAKY_RELU, MOE_ACT_LINEAR, MOE_ACT_MISH,
    MOE_ACT_QUICK_GELU, MOE_ACT_RELU2, MOE_ACT_RELU6, MOE_ACT_SIGMOID, MOE_ACT_TANH,
)
from sequence.ops import add, mul, sub

comptime _LEAKY_SLOPE = Float32(0.01)
comptime _QUICK = Float32(1.702)
#: 'laplace' (Hugging Face's LaplaceActivation, from MEGA, arXiv 2209.10655): mu, sigma sqrt(2), and the greatest slope,
#: 1 / (sqrt(pi) sigma sqrt(2)), each the float32 nearest to the product of the published decimals
comptime _LAPLACE_MU = Float32(0.707107)
comptime _LAPLACE_SCALE = Float32(0.282095 * 1.4142135623730951)
comptime _LAPLACE_PEAK = Float32(0.5641895835477563 / (0.282095 * 1.4142135623730951))


@always_inline
def _laplace_z(x: Float32) -> Float32:
    return ftz(identical_div(sub(x, _LAPLACE_MU), _LAPLACE_SCALE))


@always_inline
def moe_act[ANY: Bool](g: Float32, code: Int) -> Float32:
    """hidden_act at the gate word g; `code` is read only when ANY."""
    comptime if not ANY:
        return ftz(identical_silu(g))
    else:
        if code == MOE_ACT_GELU:
            return ftz(identical_gelu_erf(g))
        if code == MOE_ACT_GELU_TANH:
            return ftz(identical_gelu_tanh(g))
        if code == MOE_ACT_SIGMOID:
            return ftz(identical_sigmoid(g))
        if code == MOE_ACT_TANH:
            return ftz(identical_tanh(g))
        if code == MOE_ACT_MISH:
            return identical_mish(g)
        if code == MOE_ACT_QUICK_GELU:
            return mul(g, ftz(identical_sigmoid(mul(_QUICK, g))))
        if code == MOE_ACT_LEAKY_RELU:
            return identical_leaky_relu(g, _LEAKY_SLOPE)
        if code == MOE_ACT_LAPLACE:
            return mul(Float32(0.5), add(Float32(1), ftz(identical_erf(_laplace_z(g)))))
        if code == MOE_ACT_GELU_10:
            var y = ftz(identical_gelu_erf(g))
            # (never below -10: the erf form's least value is -0.17)
            return Float32(10) if y > Float32(10) else y
        if code == MOE_ACT_LINEAR or g != g:
            return g
        # relu, relu6
        if not (g > Float32(0)):
            return Float32(0)
        if code == MOE_ACT_RELU6 and g > Float32(6):
            return Float32(6)
        if code == MOE_ACT_RELU2:
            return mul(g, g)
        return g


@always_inline
def moe_act_vjp(g: Float32, x: Float32, code: Int) -> Float32:
    """The upstream word g times hidden_act's slope at the gate word x, for the codes whose slope is not GELU's
    (autograd/kernels/moe.mojo takes those two from autograd/import_ops.mojo's one body)."""
    if code == MOE_ACT_SIGMOID:
        var s = ftz(identical_sigmoid(x))
        return mul(mul(g, s), sub(Float32(1), s))
    if code == MOE_ACT_TANH:
        var y = ftz(identical_tanh(x))
        return mul(g, sub(Float32(1), mul(y, y)))
    if code == MOE_ACT_MISH:
        return identical_mish_vjp(g, x)
    if code == MOE_ACT_QUICK_GELU:
        var u = mul(_QUICK, x)
        var s = ftz(identical_sigmoid(u))
        return mul(g, mul(s, add(Float32(1), mul(u, sub(Float32(1), s)))))
    if code == MOE_ACT_LEAKY_RELU:
        return identical_leaky_relu_vjp(g, x, _LEAKY_SLOPE)
    if code == MOE_ACT_LINEAR:
        return g
    if code == MOE_ACT_LAPLACE:
        var z = _laplace_z(x)
        return mul(g, mul(_LAPLACE_PEAK, ftz(identical_exp(-mul(z, z)))))
    if code == MOE_ACT_RELU2:
        # 2 relu(x), 0 at 0 (a NaN stays one)
        return Float32(0) if x <= Float32(0) else mul(g, add(x, x))
    # relu, relu6: zero at each bound, PyTorch's rule
    if not (x > Float32(0)) or (code == MOE_ACT_RELU6 and x >= Float32(6)):
        return Float32(0)
    return g
