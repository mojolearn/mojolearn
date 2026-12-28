# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ACTIVATION OF A MIXTURE-OF-EXPERTS BLOCK (hidden_act), once for its five hidden products (sequence/moe.mojo's
item and moe_tiled / moe_reg / moe_mma / moe_grouped's kernels) and the gradient's gate.

Every product is compiled twice from one body: `ANY` False is 'silu', the fused form as it was (no branch, no word
more in its loop), under OP_MOE_HIDDEN / OP_MOEB_DGU; `ANY` True reads the activation's code from the launch's
arguments, under OP_MOEB_HIDDEN_ACT / OP_MOEB_DGU_ACT. A launch picks the code once (sequence/moe_act_launch.mojo).

The codes are MoEBlock's `hidden_act` spellings (core/schema/nn_graph_layers.json) in Hugging Face's ACT2FN meaning.
A block's options travel in ONE word beside its sizes: norm_topk_prob + 2 * code (`moe_options`)."""
from checks.numerics import (
    ftz, identical_gelu_erf, identical_gelu_tanh, identical_leaky_relu, identical_leaky_relu_vjp, identical_mish,
    identical_mish_vjp, identical_sigmoid, identical_silu, identical_tanh,
)
from sequence.ops import add, mul, sub

comptime MOE_ACT_SILU = 0
comptime MOE_ACT_SWISH = 1         # silu's other name: the fused body
comptime MOE_ACT_GELU = 2          # the erf form
comptime MOE_ACT_GELU_TANH = 3     # 'gelu_pytorch_tanh'
comptime MOE_ACT_RELU = 4
comptime MOE_ACT_RELU6 = 5
comptime MOE_ACT_LEAKY_RELU = 6    # slope 0.01
comptime MOE_ACT_SIGMOID = 7
comptime MOE_ACT_TANH = 8
comptime MOE_ACT_MISH = 9
comptime MOE_ACT_LINEAR = 10
comptime MOE_ACT_QUICK_GELU = 11   # x * sigmoid(1.702 x)
comptime MOE_ACT_LAST = 11

comptime _LEAKY_SLOPE = Float32(0.01)
comptime _QUICK = Float32(1.702)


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
        if code == MOE_ACT_LINEAR or g != g:
            return g
        # relu, relu6
        if not (g > Float32(0)):
            return Float32(0)
        if code == MOE_ACT_RELU6 and g > Float32(6):
            return Float32(6)
        return g


def moe_act_code(name: String) -> Int:
    """The code of a `hidden_act` spelling for Sequential's moe layer (MoEBlock's are its schema's), -1 for none."""
    var names: List[String] = ["silu", "swish", "gelu", "gelu_pytorch_tanh", "relu", "relu6", "leaky_relu", "sigmoid",
                               "tanh", "mish", "linear", "quick_gelu"]
    for i in range(len(names)):  # small-loop(the activation names, once a layer added)
        if names[i] == name:
            return i
    return -1


def moe_options(word: Int) raises -> Tuple[Int, Int]:
    """(norm_topk_prob as 0 or 1, the activation's code) of a block's options word; 'swish' is silu's code."""
    if word < 0 or (word >> 1) > MOE_ACT_LAST:
        raise Error("moe: unknown options word " + String(word))
    var code = word >> 1
    return (word & 1, MOE_ACT_SILU if code == MOE_ACT_SWISH else code)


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
    # relu, relu6: zero at each bound, PyTorch's rule
    if not (x > Float32(0)) or (code == MOE_ACT_RELU6 and x >= Float32(6)):
        return Float32(0)
    return g
