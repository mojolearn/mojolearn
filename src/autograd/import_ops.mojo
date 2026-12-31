# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE IMPORT ELEMENTWISE FAMILY (lane ag-import-kernels, docs/plans/
# MODEL_IMPORT.md section 3.3): the element bodies an imported ONNX or
# torch.export graph needs beyond the tape's own (erf, gelu, softplus, silu,
# leaky relu, elu, hard sigmoid / swish, mish, clip, abs, floor, ceil, round, sin,
# cos, sign, reciprocal, logical not, pow; the broadcasting binary kinds pow,
# minimum, maximum, prelu, where, the comparisons and logical and / or; argmax's
# position words; constant pad; lane ag-import-lm-ops: the nonzero test of
# any / all, cumsum's blocked scan and the flat ids of a multi-tensor index).
# Shared by HostExec and DeviceExec through
# sequence/dispatch.mojo, so the host column and every GPU run the same
# bodies.
#
# Codes OP_IMP_FIRST..OP_IMP_LAST (4600..4619) are this family;
# sequence/dispatch.mojo routes and fences them. 4600..4610 are used (4610:
# THE CHAIN, below), 4611..4613 are reserved for this family; 4614..4619 are
# autograd/kept_ops.mojo's (routed before this family's own).
#
# Every body is one thread per output word with no order to declare: a word
# is a function of the words it reads, through ld / st (ftz) and the
# identical_* numerics of checks/numerics.mojo, as autograd/ops.mojo's unary
# body does. floor, ceil, round (half to even), abs, sign, the comparisons,
# where, minimum and maximum are exact. The only sums are a broadcast
# operand's gradient, which the tape calls fold with OP_RN_REDUCE_PART and
# the blocked fold (autograd/import_api.mojo), order (F) of
# autograd/rankn_fold_ops.mojo.
#
# THE SCAN ORDER (cumsum, OP_IMP_SCAN_TOTALS / OP_IMP_SCAN_FINAL, lane
# ag-import-lm-ops). A scan along an axis of length L is cut into leaves of
# IMP_SCAN_LEAF = 64 consecutive positions in scan order (the reversed order
# for a reverse scan). Within a leaf the terms are added in ascending scan
# order, left to right, one add at a time (add: ftz). The words of an
# output at scan position j are:
#   L <= 64:  ((v0 + v1) + v2) ... + vj
#   L > 64:   Q[b - 1] + (((v[64b] + v[64b + 1]) ... + vj)), b = j // 64,
#             where T[b] is leaf b's total (its 64 terms in the same order)
#             and Q is the inclusive scan of T by this same rule
#             (recursively, one level per factor of 64); leaf 0 adds no Q.
# An exclusive scan's word at j is the inclusive word at j - 1 (0 at j = 0).
# Every word is one thread's sum of at most 64 terms plus one add, so no
# sequential chain runs along the axis; the order is the same on every
# executor and every launch geometry. The gradient is the scan of the
# upstream in the other direction, same exclusive flag, same rule.
#
# THE FLAT IDS DESCRIPTOR (OP_IMP_FLAT_IDS, a multi-tensor index): word 0
# nk (the broadcast index shape's rank), word 1 the index tensor's base
# offset, then nk records of IMP_IDS_REC = 2 words [extent, stride] (stride
# 0 on an axis the index tensor broadcasts over). Index values are float
# words holding integers; a negative one counts from the end of its axis.
# A NaN, a fraction or an index outside its axis makes the id -1, which the
# embedding's id check refuses before any row is read.
#
# THE BINARY DESCRIPTOR (int32 bit patterns in tape storage, read with
# rn_word, never ld; bound to Args.p11):
#   word 0  nk: axis records (outermost first), the output's rank
#   word 1  0 (reserved)
#   words 2, 3, 4  base offsets of operands a, b and c in their buffers
#   then nk records of IMP_BIN_REC = 5 words, one an axis:
#     [extent, output stride, a stride, b stride, c stride]
#   (a stride is 0 on an axis the operand broadcasts over).
# A linear index decodes over the records innermost (last record) first: a
# per-thread loop over at most 8 records (the tensor rank): shape metadata,
# no data, and no host loop.
#
# THE PAD DESCRIPTOR: word 0 nd, word 1 the source's base offset, then nd
# records of IMP_PAD_REC = 4 words. Forward: [output extent, pad before,
# source extent, source stride]. VJP: [source extent, pad before, output
# row-major stride, output extent]. A negative pad crops.
#
# THE CHAIN (OP_IMP_CHAIN_FWD, lane w1176; the design and the cost per element: ~/mojolearn-evidence/w1176/fusion.md).
# A run of elementwise operations, each reading the one before it, in ONE launch: the steps are a table in the launch's
# own argument slots (no buffer is uploaded for it), read by every thread:
#   p0 the output; p1 the first step's operand (the register's first word); p2 .. p7 the operands the steps of two
#   operands read beside the register, each buffer bound once;
#   i0 the number of steps S (1 .. CHAIN_KERNEL_STEPS); i1, i2 the output's matrix view (rows, cols);
#   i3 .. i8 one STEP WORD a step: bits 0-1 the family (CHAIN_TAPE: a map of autograd/ops.mojo `_unary`; CHAIN_IMPORT: a
#   map of `imp_unary_value`; CHAIN_PAIR: `_bin_value`(register, operand); CHAIN_PAIR_REVERSED: `_bin_value`(operand,
#   register)), bits 2-7 the kind those bodies take, bits 8-10 the operand's slot (0: the register itself, x op x; 1 .. 7:
#   p1 .. p7), bits 11-12 where the operand's word lies (CHAIN_AT_*), bits 13-14 which pair of floats is the step's;
#   f0 .. f7 four pairs of floats (a map's two parameters).
#   Bit 15 (lane w1199, CHAIN_PAIR_IMPORT): the pair is this family's own (`imp_binary_value`(register, operand) or
#   (operand, register): pow of two tensors, minimum, maximum, the comparisons, logical and / or), whose unfused launch
#   (`op_imp_bin_fwd`) stores st(imp_binary_value(kind, ld a, ld b)) with a and b read at the output word's place in
#   each operand: for an operand of the output's shape, a row, a column or one word that place is `_chain_at`'s.
#   A step word is below 2^16: the device carries an integer slot as 32 bits (autograd/fold_kernels.mojo `_pk_ii`).
# THE WORDS ARE THE UNFUSED OPERATIONS' WORDS. The unfused step s is one launch of `op_ag_unary_fwd`, `op_imp_unary_fwd`
# or `op_ag_bin_fwd`: st(y, t, g_s(ld(x, t), ...)), that is y[t] = F(g_s(F(x[t]), ...)) with F = ftz, and the next step
# loads F(y[t]) = F(F(g_s(..))) = F(g_s(..)) (F sends a subnormal to its signed zero and returns every other word
# unchanged, so F(F(v)) = F(v)). The chain keeps r = F(g_s(r, ...)) in a register: the word the next step would load,
# without the store and the load. g_s IS the unfused body's scalar function (`_unary`, `imp_unary_value`, `_bin_value`:
# called, not copied; AGENTS.md "One body per operation"), on the same operand words: a second operand is read through
# `ld` at the index `_x_at` / `_y_at` compute for its shape (t; the row's word t % cols; the column's word t // cols; the
# one word), and an operand that is the register's own value (x op x) is the register (the unfused launch loads the one
# buffer twice: the same word). Every product is `mul` (the pinned product, which no following add contracts with:
# checks/numerics.mojo `identical_mul`), every sum `add`, every quotient `div`: no step is merged with its neighbour, so
# no fused multiply-add appears and no operation is reassociated. The last word is stored through `st`: F(r) = r.
# The four-element form (`op_imp_chain_fwd4`; autograd/ops.mojo FOUR ELEMENTS A THREAD) runs the same function a lane.
# The loop over the steps is ONE loop with one body (AGENTS.md part 6: a chain of like steps is a loop in a Metal
# kernel, its body the inlined function), and the kinds are run-time words as they are in the three unfused bodies.
#
# Metal rules (autograd/ops.mojo _ld_right): an operand bound once for two
# roles is read through a branch on a flag, never through a pointer select;
# every function a body reaches is @always_inline.
from std.math import floor, ceil
from std.memory import bitcast
from sequence.ops import Args, FP, ld, st, add, sub, mul
from autograd.ops import div
from autograd.rankn import rn_word
# lane w1176 (THE CHAIN): the tape's own scalar functions and its four-element load and store
from autograd.ops import _unary, _bin_value, ld4, st4, F4, AG_VEC
# lane w653 (T4): the float64 words of THE SCAN WORDS (below `_scan_src`)
from core.d64_words import dadd, dmul, dcanon, D64_ONE
from checks.numerics import (
    ftz, identical_clamp, identical_cos, identical_erf, identical_exp, identical_fmax,
    identical_gelu_erf, identical_gelu_tanh, identical_log, identical_sigmoid,
    identical_silu, identical_sin, identical_softplus,
)
# lane w1194's shared derivatives (ONE BODY with autograd/kept_ops.mojo's backward: the tanh gelu's and silu's input
# gradient as functions of the forward's own word; the same words as this file's text of them was: the proof is
# ~/mojolearn-evidence/w1194/backward_reuse.md)
from checks.numerics import identical_gelu_tanh_inner, identical_gelu_tanh_vjp_from, identical_silu_vjp_from
# nn-activations begin: the activation bodies live in checks/numerics.mojo (one body each, lane nn-activations)
from checks.numerics import (
    identical_leaky_relu, identical_leaky_relu_vjp, identical_prelu_weight_vjp, identical_elu, identical_elu_vjp,
    identical_hardsigmoid, identical_hardsigmoid_vjp, identical_hardswish, identical_hardswish_vjp,
    identical_mish, identical_mish_vjp,
)
# nn-activations end
# nn-extra begin: the bodies of unary kinds 23 .. 31 (autograd/nn_extra_bodies.mojo, lane post090-neural-1)
from autograd.nn_extra_bodies import (
    identical_hardtanh, identical_hardtanh_vjp, identical_selu, identical_selu_vjp, identical_celu,
    identical_celu_vjp, identical_softsign, identical_softsign_vjp, identical_tanhshrink,
    identical_tanhshrink_vjp, identical_logsigmoid, identical_logsigmoid_vjp, identical_hardshrink,
    identical_softshrink, identical_shrink_vjp, identical_threshold, identical_threshold_vjp,
)
# audit w550-a1b: the scalar cells (moved there unchanged from this file)
from core.elementwise_cells import identical_round_even, identical_abs, identical_signed_pow, unit_word
from core.sort_key_words import order_key_raw as _order_key  # the total order identical_fmax selects by
# nn-extra end

#: expand's custom tag (autograd/import_api.mojo `imp_expand`), here for the tape, which cannot import that file: an
#: in-place write asks which nodes are expansions (autograd/tape.mojo `Tape._expansion`)
comptime IMP_TAG_EXPAND = 194
comptime OP_IMP_UNARY_FWD = 4600
comptime OP_IMP_UNARY_VJP = 4601
comptime OP_IMP_BIN_FWD = 4602
comptime OP_IMP_BIN_VJP = 4603
comptime OP_IMP_ARGMAX = 4604
comptime OP_IMP_PAD = 4605
comptime OP_IMP_PAD_VJP = 4606
comptime OP_IMP_SCAN_TOTALS = 4607
comptime OP_IMP_SCAN_FINAL = 4608
comptime OP_IMP_FLAT_IDS = 4609
comptime OP_IMP_CHAIN_FWD = 4610  # lane w1176: THE CHAIN (the file's note)
comptime OP_IMP_FIRST = 4600
comptime OP_IMP_LAST = 4619

# THE CHAIN's step word (the file's note)
comptime CHAIN_KERNEL_STEPS = 6
comptime CHAIN_KERNEL_FLOAT_PAIRS = 4
comptime CHAIN_KERNEL_SLOTS = 7  # p1 .. p7
comptime CHAIN_TAPE = 0
comptime CHAIN_IMPORT = 1
comptime CHAIN_PAIR = 2
comptime CHAIN_PAIR_REVERSED = 3
comptime CHAIN_AT_SAME = 0    # the operand has the output's shape: word t
comptime CHAIN_AT_ROW = 1     # a (1, cols) row: word t % cols
comptime CHAIN_AT_COLUMN = 2  # a (rows, 1) column: word t // cols
comptime CHAIN_AT_ONE = 3     # one word
#: bit 15 of a pair's step word (lane w1199): the pair is one of this family's (pow of two tensors, minimum, maximum, a
#: comparison, logical and / or: `imp_binary_value`, bits 2-7 its IMP_* kind), not one of the tape's four
comptime CHAIN_PAIR_IMPORT = 1 << 15

# Unary kinds (Args.i1 of OP_IMP_UNARY_*; f0, f1 their parameters).
comptime IMP_ERF = 1
comptime IMP_GELU_ERF = 2
comptime IMP_GELU_TANH = 3
comptime IMP_SOFTPLUS = 4
comptime IMP_SILU = 5
comptime IMP_LEAKY_RELU = 6      # f0 alpha
comptime IMP_ELU = 7             # f0 alpha
comptime IMP_HARD_SIGMOID = 8    # f0 alpha, f1 beta
comptime IMP_HARD_SWISH = 9      # f0 alpha, f1 beta (1/6 and 1/2)
comptime IMP_CLIP = 10           # f0 low, f1 high
comptime IMP_ABS = 11
comptime IMP_FLOOR = 12
comptime IMP_CEIL = 13
comptime IMP_ROUND = 14          # half to even
comptime IMP_SIN = 15
comptime IMP_COS = 16
comptime IMP_SIGN = 17
comptime IMP_RECIPROCAL = 18
comptime IMP_NOT = 19            # 1 where x == 0, else 0
comptime IMP_POW_SCALAR = 20     # f0 the exponent
comptime IMP_BOOL = 21           # 1 where x != 0 (NaN included), else 0
# nn-activations begin
comptime IMP_MISH = 22           # x tanh(softplus(x)) (lane nn-activations)
# nn-activations end
# nn-extra begin (lane post090-neural-1, 2026-12-01): the rest of PyTorch's elementwise activations. They are
# tested after every kind of before (imp_unary_value / imp_unary_vjp_value: one `kind > IMP_MISH` compare on the
# fall-through of the older chains, nothing on a kind that returns earlier).
comptime IMP_HARDTANH = 23       # f0 min_val, f1 max_val; the gradient is zero AT the bounds (CLIP passes it there)
comptime IMP_SELU = 24
comptime IMP_CELU = 25           # f0 alpha (not zero)
comptime IMP_SOFTSIGN = 26
comptime IMP_TANHSHRINK = 27
comptime IMP_LOGSIGMOID = 28
comptime IMP_HARDSHRINK = 29     # f0 lambd
comptime IMP_SOFTSHRINK = 30     # f0 lambd
comptime IMP_THRESHOLD = 31      # f0 threshold, f1 value
comptime IMP_UNARY_LAST = 31
# nn-extra end

# Binary kinds (Args.i1 of OP_IMP_BIN_*).
comptime IMP_POW = 1
comptime IMP_MINIMUM = 2
comptime IMP_MAXIMUM = 3
comptime IMP_WHERE = 4           # c != 0 ? a : b (c the condition)
comptime IMP_EQ = 5
comptime IMP_GT = 6
comptime IMP_LT = 7
comptime IMP_GE = 8
comptime IMP_LE = 9
comptime IMP_NE = 10
comptime IMP_AND = 11
comptime IMP_OR = 12
# nn-activations begin
comptime IMP_PRELU = 13          # a >= 0 ? a : b a, b the learned slope (broadcast; lane nn-activations)
comptime IMP_BINARY_LAST = 13
# nn-activations end

# argmax output forms (Args.i1 of OP_IMP_ARGMAX)
comptime IMP_ARGMAX_INT32 = 0    # int32 words in float storage
comptime IMP_ARGMAX_FLOAT = 1    # the position as a float32 value

comptime IMP_BIN_HEAD = 5
comptime IMP_BIN_REC = 5
comptime IMP_PAD_HEAD = 2
comptime IMP_PAD_REC = 4
comptime IMP_IDS_HEAD = 2
comptime IMP_IDS_REC = 2
# the scan's leaf length (THE SCAN ORDER above); fixed, so cumsum's words
# never depend on the fold lane's settings
comptime IMP_SCAN_LEAF = 64

# derivative constants, float32 roundings of the closed forms
comptime IMP_TWO_OVER_SQRT_PI = Float32(1.1283791670955126)
comptime IMP_INV_SQRT2 = Float32(0.7071067811865476)
comptime IMP_INV_SQRT_2PI = Float32(0.3989422804014327)
# (IMP_GELU_K, IMP_GELU_C, IMP_GELU_C3, the tanh gelu derivative's constants, went with this file's own text of that
# derivative: it is checks/numerics.mojo `identical_gelu_tanh_vjp_from` now, with the forward's own words; nothing else
# read them)


def unary_has_gradient(kind: Int) -> Bool:
    """False for the piecewise-constant kinds (floor, ceil, round, sign,
    not, bool): their gradient is zero."""
    return not (kind == IMP_FLOOR or kind == IMP_CEIL or kind == IMP_ROUND or kind == IMP_SIGN or kind == IMP_NOT
                or kind == IMP_BOOL)


def binary_has_gradient(kind: Int) -> Bool:
    """False for the comparisons and logical kinds (0/1 results)."""
    return kind == IMP_POW or kind == IMP_MINIMUM or kind == IMP_MAXIMUM or kind == IMP_WHERE or kind == IMP_PRELU


# ---------------------------------------------------------------- scalar helpers
# (audit w550-a1b: round-half-even, abs, the signed power and the 0 / 1 word are core/elementwise_cells.mojo's
# identical_round_even, identical_abs, identical_signed_pow and unit_word, moved there unchanged)


@always_inline
def _fmin(x: Float32, y: Float32) -> Float32:
    """The total-order minimum: a NaN operand gives the canonical NaN, -0 is
    below +0, the result does not depend on the operand order."""
    if x != x or y != y:
        return bitcast[DType.float32](UInt32(0x7FC00000))
    var a = ftz(x)
    var b = ftz(y)
    if _order_key(b) < _order_key(a):
        return b
    return a


@always_inline
def _extra_unary_value(kind: Int, x: Float32, f0: Float32, f1: Float32) -> Float32:
    """The forward word of unary kinds 23 .. 31 (lane post090-neural-1): autograd/nn_extra_bodies.mojo's."""
    if kind == IMP_HARDTANH:
        return identical_hardtanh(x, f0, f1)
    if kind == IMP_SELU:
        return identical_selu(x)
    if kind == IMP_CELU:
        return identical_celu(x, f0)
    if kind == IMP_SOFTSIGN:
        return identical_softsign(x)
    if kind == IMP_TANHSHRINK:
        return identical_tanhshrink(x)
    if kind == IMP_LOGSIGMOID:
        return identical_logsigmoid(x)
    if kind == IMP_HARDSHRINK:
        return identical_hardshrink(x, f0)
    if kind == IMP_SOFTSHRINK:
        return identical_softshrink(x, f0)
    # IMP_THRESHOLD
    return identical_threshold(x, f0, f1)


@always_inline
def _extra_unary_vjp_value(kind: Int, g: Float32, x: Float32, f0: Float32, f1: Float32) -> Float32:
    """The VJP word of unary kinds 23 .. 31: g the upstream word, x the forward input."""
    if kind == IMP_HARDTANH:
        return identical_hardtanh_vjp(g, x, f0, f1)
    if kind == IMP_SELU:
        return identical_selu_vjp(g, x)
    if kind == IMP_CELU:
        return identical_celu_vjp(g, x, f0)
    if kind == IMP_SOFTSIGN:
        return identical_softsign_vjp(g, x)
    if kind == IMP_TANHSHRINK:
        return identical_tanhshrink_vjp(g, x)
    if kind == IMP_LOGSIGMOID:
        return identical_logsigmoid_vjp(g, x)
    if kind == IMP_HARDSHRINK or kind == IMP_SOFTSHRINK:
        return identical_shrink_vjp(g, x, f0)
    # IMP_THRESHOLD
    return identical_threshold_vjp(g, x, f0)


@always_inline
def imp_unary_value(kind: Int, x: Float32, f0: Float32, f1: Float32) -> Float32:
    """The forward word of unary kind `kind` at input word x."""
    if kind == IMP_ERF:
        return ftz(identical_erf(x))
    if kind == IMP_GELU_ERF:
        return ftz(identical_gelu_erf(x))
    if kind == IMP_GELU_TANH:
        return ftz(identical_gelu_tanh(x))
    if kind == IMP_SOFTPLUS:
        return ftz(identical_softplus(x))
    if kind == IMP_SILU:
        return ftz(identical_silu(x))
    # nn-activations: leaky relu, elu, hard sigmoid / swish and mish are checks/numerics.mojo's bodies
    if kind == IMP_LEAKY_RELU:
        return identical_leaky_relu(x, f0)
    if kind == IMP_ELU:
        return identical_elu(x, f0)
    if kind == IMP_HARD_SIGMOID:
        return identical_hardsigmoid(x, f0, f1)
    if kind == IMP_HARD_SWISH:
        return identical_hardswish(x, f0, f1)
    if kind == IMP_MISH:
        return identical_mish(x)
    if kind == IMP_CLIP:
        return ftz(identical_clamp(x, f0, f1))
    if kind == IMP_ABS:
        return identical_abs(x)
    if (kind == IMP_FLOOR or kind == IMP_CEIL or kind == IMP_ROUND) and x != x:
        # a NaN passes through as its own word, never a library's NaN
        return x
    if kind == IMP_FLOOR:
        return floor(x)
    if kind == IMP_CEIL:
        return ceil(x)
    if kind == IMP_ROUND:
        return identical_round_even(x)
    if kind == IMP_SIN:
        return ftz(identical_sin(x))
    if kind == IMP_COS:
        return ftz(identical_cos(x))
    if kind == IMP_SIGN:
        if x != x:
            return x
        if x > Float32(0):
            return Float32(1)
        if x < Float32(0):
            return Float32(-1)
        return Float32(0)
    if kind == IMP_RECIPROCAL:
        return div(Float32(1), x)
    if kind == IMP_NOT:
        return unit_word(x == Float32(0))
    if kind == IMP_BOOL:
        return unit_word(x != Float32(0))
    # nn-extra: kinds 23 .. 31, after every kind of before
    if kind > IMP_MISH:
        return _extra_unary_value(kind, x, f0, f1)
    # IMP_POW_SCALAR
    return identical_signed_pow(x,f0)


@always_inline
def imp_unary_vjp_value(kind: Int, g: Float32, x: Float32, y: Float32, f0: Float32, f1: Float32) -> Float32:
    """The VJP word of unary kind `kind`: g the upstream word, x the forward
    input, y the forward output."""
    if kind == IMP_ERF:
        var e = ftz(identical_exp(-mul(x, x)))
        return mul(g, mul(IMP_TWO_OVER_SQRT_PI, e))
    if kind == IMP_GELU_ERF:
        var cdf = mul(Float32(0.5), add(Float32(1), ftz(identical_erf(mul(x, IMP_INV_SQRT2)))))
        var pdf = mul(IMP_INV_SQRT_2PI, ftz(identical_exp(mul(Float32(-0.5), mul(x, x)))))
        return mul(g, add(cdf, mul(x, pdf)))
    if kind == IMP_GELU_TANH:
        return identical_gelu_tanh_vjp_from(g, x, ftz(identical_gelu_tanh_inner(x)))
    if kind == IMP_SOFTPLUS:
        return mul(g, ftz(identical_sigmoid(x)))
    if kind == IMP_SILU:
        var s = ftz(identical_sigmoid(x))
        return identical_silu_vjp_from(g, x, s)
    if kind == IMP_LEAKY_RELU:
        return identical_leaky_relu_vjp(g, x, f0)
    if kind == IMP_ELU:
        return identical_elu_vjp(g, x, f0)
    if kind == IMP_HARD_SIGMOID:
        return identical_hardsigmoid_vjp(g, x, f0, f1)
    if kind == IMP_HARD_SWISH:
        return identical_hardswish_vjp(g, x, f0, f1)
    if kind == IMP_MISH:
        return identical_mish_vjp(g, x)
    if kind == IMP_CLIP:
        if x >= f0 and x <= f1:
            return g
        return Float32(0)
    if kind == IMP_ABS:
        if x > Float32(0):
            return g
        if x < Float32(0):
            return -g
        return Float32(0)
    if kind == IMP_SIN:
        return mul(g, ftz(identical_cos(x)))
    if kind == IMP_COS:
        return -mul(g, ftz(identical_sin(x)))
    if kind == IMP_RECIPROCAL:
        return -mul(g, mul(y, y))
    if kind == IMP_POW_SCALAR:
        if f0 == Float32(0):
            return Float32(0)
        return mul(g, mul(f0, identical_signed_pow(x,sub(f0, Float32(1)))))
    # nn-extra: kinds 23 .. 31, after every kind of before
    if kind > IMP_MISH:
        return _extra_unary_vjp_value(kind, g, x, f0, f1)
    # floor, ceil, round, sign, not, bool: piecewise constant
    return Float32(0)


@always_inline
def imp_binary_value(kind: Int, x: Float32, y: Float32) -> Float32:
    """The forward word of binary kind `kind` (every kind but WHERE)."""
    if kind == IMP_POW:
        return identical_signed_pow(x,y)
    if kind == IMP_MINIMUM:
        return _fmin(x, y)
    if kind == IMP_MAXIMUM:
        return ftz(identical_fmax(x, y))
    if kind == IMP_EQ:
        return unit_word(x == y)
    if kind == IMP_GT:
        return unit_word(x > y)
    if kind == IMP_LT:
        return unit_word(x < y)
    if kind == IMP_GE:
        return unit_word(x >= y)
    if kind == IMP_LE:
        return unit_word(x <= y)
    if kind == IMP_NE:
        return unit_word(x != y)
    if kind == IMP_PRELU:
        return identical_leaky_relu(x, y)
    if kind == IMP_AND:
        return unit_word(x != Float32(0) and y != Float32(0))
    # IMP_OR
    return unit_word(x != Float32(0) or y != Float32(0))


@always_inline
def imp_binary_vjp_value(kind: Int, e: Int, g: Float32, x: Float32, y: Float32, z: Float32, c: Float32) -> Float32:
    """The VJP term of operand e (0: a, 1: b) at one output word: g the
    upstream word, x and y the operands, z the forward output, c the
    condition (WHERE)."""
    if kind == IMP_POW:
        if e == 0:
            if y == Float32(0):
                return Float32(0)
            return mul(g, mul(y, identical_signed_pow(x,sub(y, Float32(1)))))
        if x == Float32(0) and y >= Float32(0):
            return Float32(0)
        return mul(g, mul(z, ftz(identical_log(x))))
    if kind == IMP_MINIMUM or kind == IMP_MAXIMUM:
        # the selected operand takes the gradient, a tie splits it in two
        var mine = x if e == 0 else y
        var other = y if e == 0 else x
        if mine == other:
            return mul(g, Float32(0.5))
        var wins = mine != mine
        if not wins and other == other:
            if kind == IMP_MAXIMUM:
                wins = mine > other
            else:
                wins = mine < other
        if wins:
            return g
        return Float32(0)
    if kind == IMP_PRELU:
        # nn-activations: a the input, b the slope
        if e == 0:
            return identical_leaky_relu_vjp(g, x, y)
        return identical_prelu_weight_vjp(g, x)
    if kind == IMP_WHERE:
        var take_a = c != Float32(0)
        if (e == 0 and take_a) or (e == 1 and not take_a):
            return g
        return Float32(0)
    return Float32(0)


# ---------------------------------------------------------------- operand reads
@always_inline
def _rec(p: FP, k: Int, col: Int) -> Int:
    return rn_word(p, IMP_BIN_HEAD + k * IMP_BIN_REC + col)


@always_inline
def _decode(p: FP, count: Int, index: Int) -> Tuple[Int, Int, Int]:
    """(a, b, c) offsets of output word `index` decoded over records
    0 .. count - 1 (innermost last), columns 2, 3, 4, plus the base offsets."""
    var rem = index
    var oa = rn_word(p, 2)
    var ob = rn_word(p, 3)
    var oc = rn_word(p, 4)
    var k = count - 1
    while k >= 0:  # small-loop(count <= 8: tensor rank, shape metadata)
        var ext = _rec(p, k, 0)
        var c = rem % ext
        rem = rem // ext
        oa += c * _rec(p, k, 2)
        ob += c * _rec(p, k, 3)
        oc += c * _rec(p, k, 4)
        k -= 1
    return (oa, ob, oc)


@always_inline
def _ld_b(a: Args, i: Int) -> Float32:
    # i9 = 1: operand b is operand a's buffer (p1 unbound). A branch, never
    # a pointer select (autograd/ops.mojo _ld_right).
    if a.i9 == 1:
        return ld(a.p0, i)
    return ld(a.p1, i)


@always_inline
def _cond(a: Args, i: Int) -> Bool:
    # Whether the condition's word is nonzero. i10 = 1: the condition is
    # operand a's buffer; i11 = 1: operand b's (p2 unbound in both).
    # Branches, never a pointer select. The word's bits are tested, never
    # through ld: a mask of int32 words (Session.ids) holds 1 as a subnormal
    # float32 pattern, which ftz made false. i2 the bits that count: all 32
    # for int32 words (-2^31 is nonzero), all but the sign for floats (-0.0
    # is zero).
    var w: Float32
    if a.i10 == 1:
        w = a.p0.unsafe_load(i)
    elif a.i11 == 1:
        if a.i9 == 1:
            w = a.p0.unsafe_load(i)
        else:
            w = a.p1.unsafe_load(i)
    else:
        w = a.p2.unsafe_load(i)
    return (bitcast[DType.uint32](w) & UInt32(a.i2)) != UInt32(0)


# ---------------------------------------------------------------- bodies
@always_inline
def op_imp_unary_fwd(t: Int, a: Args):
    """p1[t] = kind(p0[t]). p0 x, p1 y; i1 kind, f0 / f1 its parameters.
    Thread t = element t."""
    st(a.p1, t, imp_unary_value(a.i1, ld(a.p0, t), a.f0, a.f1))


@always_inline
def op_imp_unary_vjp(t: Int, a: Args):
    """p3[t] = the VJP at element t. p0 the forward input, p1 the forward
    output, p2 upstream, p3 destination; i1 kind, f0 / f1."""
    st(a.p3, t, imp_unary_vjp_value(a.i1, ld(a.p2, t), ld(a.p0, t), ld(a.p1, t), a.f0, a.f1))


@always_inline
def op_imp_bin_fwd(t: Int, a: Args):
    """p3[t] = a op b (WHERE: c != 0 ? a : b) at output word t with NumPy
    broadcasting. p0 a, p1 b (unbound when i9 = 1), p2 c (WHERE only;
    unbound when i10 or i11 = 1), p3 output, p11 the binary descriptor;
    i1 kind. WHERE moves the picked word unchanged (int32 words included)."""
    var nk = rn_word(a.p11, 0)
    var d = _decode(a.p11, nk, t)
    if a.i1 == IMP_WHERE:
        # branch and load the selected operand only
        if _cond(a, d[2]):
            a.p3.unsafe_store(t, a.p0.unsafe_load(d[0]))
        elif a.i9 == 1:
            a.p3.unsafe_store(t, a.p0.unsafe_load(d[1]))
        else:
            a.p3.unsafe_store(t, a.p1.unsafe_load(d[1]))
    else:
        st(a.p3, t, imp_binary_value(a.i1, ld(a.p0, d[0]), _ld_b(a, d[1])))


@always_inline
def op_imp_bin_vjp(t: Int, a: Args):
    """The VJP term of operand i8 (0: a, 1: b) at output word t, written to
    p4[t]: the operand's gradient word when it has the output's shape, else
    a scratch word the broadcast fold reduces. op_imp_bin_fwd's slots and
    descriptor plus p3 the forward output, p5 upstream, p4 destination."""
    var nk = rn_word(a.p11, 0)
    var d = _decode(a.p11, nk, t)
    var kind = a.i1
    var x = ld(a.p0, d[0])
    var y = _ld_b(a, d[1])
    var c = Float32(0)
    if kind == IMP_WHERE and _cond(a, d[2]):
        c = Float32(1)
    st(a.p4, t, imp_binary_vjp_value(kind, a.i8, ld(a.p5, t), x, y, ld(a.p3, t), c))


@always_inline
def op_imp_argmax(t: Int, a: Args):
    """Output word t of argmax from the max fold's position words (p0, int32
    patterns, autograd/rankn_fold.mojo rankn_max_argmax): i1 =
    IMP_ARGMAX_INT32 copies the pattern (raw, never through st: ftz would
    zero a small integer's pattern), IMP_ARGMAX_FLOAT writes the position
    as a float32 value. p1 output."""
    var bits = a.p0.unsafe_load(t)
    if a.i1 == IMP_ARGMAX_INT32:
        a.p1.unsafe_store(t, bits)
    else:
        st(a.p1, t, Float32(Int(bitcast[DType.int32](bits))))


@always_inline
def op_imp_pad(t: Int, a: Args):
    """Output word t of a constant pad: the source word at the output's
    coordinates less the leading pads, or f0 where a coordinate falls
    outside the source, each word unchanged (int32 words included). p0
    source, p1 output, p11 the pad descriptor."""
    var nd = rn_word(a.p11, 0)
    var src = rn_word(a.p11, 1)
    var rem = t
    var inside = True
    var k = nd - 1
    while k >= 0:  # small-loop(nd <= 8: tensor rank, shape metadata)
        var at = IMP_PAD_HEAD + k * IMP_PAD_REC
        var ext = rn_word(a.p11, at)
        var c = rem % ext
        rem = rem // ext
        var s = c - rn_word(a.p11, at + 1)
        if s < 0 or s >= rn_word(a.p11, at + 2):
            inside = False
        else:
            src += s * rn_word(a.p11, at + 3)
        k -= 1
    if inside:
        a.p1.unsafe_store(t, a.p0.unsafe_load(src))
    else:
        a.p1.unsafe_store(t, a.f0)


@always_inline
def op_imp_pad_vjp(t: Int, a: Args):
    """Source word t's gradient: the upstream word at its padded position
    (zero for a word a negative pad cropped away). p0 upstream, p1
    destination, p11 the pad VJP descriptor."""
    var nd = rn_word(a.p11, 0)
    var rem = t
    var dst = 0
    var inside = True
    var k = nd - 1
    while k >= 0:  # small-loop(nd <= 8: tensor rank, shape metadata)
        var at = IMP_PAD_HEAD + k * IMP_PAD_REC
        var ext = rn_word(a.p11, at)
        var c = rem % ext
        rem = rem // ext
        var o = c + rn_word(a.p11, at + 1)
        if o < 0 or o >= rn_word(a.p11, at + 3):
            inside = False
        else:
            dst += o * rn_word(a.p11, at + 2)
        k -= 1
    if inside:
        st(a.p1, t, ld(a.p0, dst))
    else:
        st(a.p1, t, Float32(0))


@always_inline
def _scan_src(o: Int, j: Int, q: Int, L: Int, I: Int, rev: Int) -> Int:
    """The source word of scan position j (scan order) of outer o, inner q."""
    var r = j
    if rev == 1:
        r = L - 1 - j
    return (o * L + r) * I + q


# THE SCAN WORDS (lane w653, task T4 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md: numpy's cumsum / cumprod
# dtypes). THE SCAN ORDER above, and the plain-array cumprod's log-step product (autograd/array_cum_entry.mojo
# `cumprod_step_word`), are written ONCE over a word kind K fixed at compile time (AGENTS.md "One body per
# operation": no copy of the scan per dtype); the kind decides only how one word is loaded, stored, added and
# multiplied, never the order:
#   SCAN_KIND_F32  float32 words (D float32): sequence/ops.mojo's flushed load, store, add and multiply, the words the
#                  Session's cumsum has always computed (its `op_imp_scan_*` below are this kind, unchanged).
#   SCAN_KIND_F64  float64 bits held in UInt64 words (D uint64; the Apple GPU has no float64 type): core/d64_words.mojo
#                  `dadd` / `dmul` (IEEE round to nearest even, subnormals kept, the multiply never fused), every
#                  stored word canonical (`dcanon`: one NaN word on every column).
#   SCAN_KIND_INT  64-bit integer words (D uint64): modular add and multiply, numpy's wrap-around of int64 and uint64
#                  (two's complement: the signed and the unsigned sums are the same bits). Integer adds and products
#                  are associative and exact modulo 2**64, so the fixed order gives numpy's own values here.
# Care: K and D are compile-time parameters: the float32 instance compiles to the statements it had (a load through
# ftz, an add through ftz, a store through ftz); nothing is added inside a leaf's loop for any kind.
comptime SCAN_KIND_F32 = 0
comptime SCAN_KIND_F64 = 1
comptime SCAN_KIND_INT = 2


@always_inline
def scan_ld[D: DType, K: Int](p: MutPointer[Scalar[D], MutUntrackedOrigin], i: Int) -> Scalar[D]:
    """Word i of p as the kind reads it (float32: flushed, sequence/ops.mojo `ld`)."""
    comptime if K == SCAN_KIND_F32:
        return rebind[Scalar[D]](ftz(rebind[Float32](p.unsafe_load(i))))
    else:
        return p.unsafe_load(i)


@always_inline
def scan_st[D: DType, K: Int](p: MutPointer[Scalar[D], MutUntrackedOrigin], i: Int, v: Scalar[D]):
    """Word i of p written as the kind publishes it (float32 flushed, float64 canonical, integers as they are)."""
    comptime if K == SCAN_KIND_F32:
        p.unsafe_store(i, rebind[Scalar[D]](ftz(rebind[Float32](v))))
    elif K == SCAN_KIND_F64:
        p.unsafe_store(i, rebind[Scalar[D]](dcanon(rebind[UInt64](v))))
    else:
        p.unsafe_store(i, v)


@always_inline
def scan_add[D: DType, K: Int](x: Scalar[D], y: Scalar[D]) -> Scalar[D]:
    """x + y in the kind's arithmetic (float32 flushed, float64 IEEE, integers modulo 2**64)."""
    comptime if K == SCAN_KIND_F32:
        return rebind[Scalar[D]](add(rebind[Float32](x), rebind[Float32](y)))
    elif K == SCAN_KIND_F64:
        return rebind[Scalar[D]](dadd(rebind[UInt64](x), rebind[UInt64](y)))
    else:
        return x + y


@always_inline
def scan_mul[D: DType, K: Int](x: Scalar[D], y: Scalar[D]) -> Scalar[D]:
    """x * y in the kind's arithmetic (float32 sequence/ops.mojo `mul`, float64 `dmul`, integers modulo 2**64)."""
    comptime if K == SCAN_KIND_F32:
        return rebind[Scalar[D]](mul(rebind[Float32](x), rebind[Float32](y)))
    elif K == SCAN_KIND_F64:
        return rebind[Scalar[D]](dmul(rebind[UInt64](x), rebind[UInt64](y)))
    else:
        return x * y


@always_inline
def scan_one[D: DType, K: Int]() -> Scalar[D]:
    """The kind's 1 (the cumprod's word before the start of a line)."""
    comptime if K == SCAN_KIND_F32:
        return rebind[Scalar[D]](Float32(1.0))
    elif K == SCAN_KIND_F64:
        return rebind[Scalar[D]](D64_ONE)
    else:
        return Scalar[D](1)


@always_inline
def _leaf_sum_w[D: DType, K: Int](p: MutPointer[Scalar[D], MutUntrackedOrigin], o: Int, lo: Int, hi: Int, q: Int,
                                  L: Int, I: Int, rev: Int) -> Scalar[D]:
    """Scan positions lo .. hi (inclusive, one leaf) added in ascending scan
    order, left to right."""
    var s = scan_ld[D, K](p, _scan_src(o, lo, q, L, I, rev))
    var j = lo + 1
    while j <= hi:  # small-loop(at most IMP_SCAN_LEAF - 1 = 63 terms: one leaf of the declared scan order)
        s = scan_add[D, K](s, scan_ld[D, K](p, _scan_src(o, j, q, L, I, rev)))
        j += 1
    return s


@always_inline
def imp_scan_totals_w[D: DType, K: Int](t: Int, src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                        dst: MutPointer[Scalar[D], MutUntrackedOrigin], L: Int, I: Int, rev: Int):
    """Leaf totals of a scan: dst[t] = the sum of leaf b of outer o, inner q
    (t = (o * nb + b) * I + q, nb = ceil(L / 64)), in scan order. src the
    source (outer, L, inner), rev 1 for a reverse scan."""
    var nb = (L + IMP_SCAN_LEAF - 1) // IMP_SCAN_LEAF
    var q = t % I
    var rest = t // I
    var b = rest % nb
    var o = rest // nb
    var lo = b * IMP_SCAN_LEAF
    var hi = min(lo + IMP_SCAN_LEAF, L) - 1
    scan_st[D, K](dst, t, _leaf_sum_w[D, K](src, o, lo, hi, q, L, I, rev))


@always_inline
def imp_scan_final_w[D: DType, K: Int](t: Int, src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                       dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                                       totals: MutPointer[Scalar[D], MutUntrackedOrigin], L: Int, I: Int, rev: Int,
                                       excl: Int, has_q: Int):
    """Output word t = (o * L + r) * I + q of a scan (THE SCAN ORDER): src the
    source, dst the output, totals Q, the inclusive scan of the leaf totals
    (outer, nb, inner; unread when has_q = 0, a single leaf); rev 1 for a
    reverse scan, excl 1 for an exclusive one."""
    var q = t % I
    var rest = t // I
    var r = rest % L
    var o = rest // L
    var j = r
    if rev == 1:
        j = L - 1 - r
    if excl == 1:
        j -= 1
    if j < 0:
        scan_st[D, K](dst, t, Scalar[D](0))
        return
    var b = j // IMP_SCAN_LEAF
    var s = _leaf_sum_w[D, K](src, o, b * IMP_SCAN_LEAF, j, q, L, I, rev)
    if has_q == 1 and b > 0:
        var nb = (L + IMP_SCAN_LEAF - 1) // IMP_SCAN_LEAF
        s = scan_add[D, K](scan_ld[D, K](totals, (o * nb + b - 1) * I + q), s)
    scan_st[D, K](dst, t, s)


@always_inline
def op_imp_scan_totals(t: Int, a: Args):
    """Leaf totals of a scan (the Session's float32 words, `imp_scan_totals_w`): p0 the source (outer, L, inner),
    p1 the totals, i1 L, i2 I, i3 1 for a reverse scan."""
    imp_scan_totals_w[DType.float32, SCAN_KIND_F32](t, a.p0, a.p1, a.i1, a.i2, a.i3)


@always_inline
def op_imp_scan_final(t: Int, a: Args):
    """Output word t of a scan (the Session's float32 words, `imp_scan_final_w`): p0 the source, p1 the output, p2 Q
    (unbound when i5 = 0); i1 L, i2 I, i3 1 for a reverse scan, i4 1 for an exclusive one."""
    imp_scan_final_w[DType.float32, SCAN_KIND_F32](t, a.p0, a.p1, a.p2, a.i1, a.i2, a.i3, a.i4, a.i5)


@always_inline
def op_imp_flat_ids(t: Int, a: Args):
    """Flat id t of a multi-tensor index (THE FLAT IDS DESCRIPTOR): the
    index tensor p0's word at broadcast position t, wrapped to [0, i1) and
    times i2, written (i3 = 1) or added to the id already at p1[t] (i3 = 0)
    as an int32 word; -1 where the index or the earlier id is invalid."""
    var nk = rn_word(a.p11, 0)
    var off = rn_word(a.p11, 1)
    var rem = t
    var k = nk - 1
    while k >= 0:  # small-loop(nk <= 8: tensor rank, shape metadata)
        var at = IMP_IDS_HEAD + k * IMP_IDS_REC
        var ext = rn_word(a.p11, at)
        var c = rem % ext
        rem = rem // ext
        off += c * rn_word(a.p11, at + 1)
        k -= 1
    var v = ld(a.p0, off)
    var dim = a.i1
    var ok = v == v and floor(v) == v and v > Float32(-2147483648.0) and v < Float32(2147483648.0)
    var iv = 0
    if ok:
        iv = Int(v)
        if iv < 0:
            iv += dim
        ok = iv >= 0 and iv < dim
    var prev = 0
    if a.i3 == 0:
        prev = Int(bitcast[DType.int32](a.p1.unsafe_load(t)))
        if prev < 0:
            ok = False
    var w = Int32(-1)
    if ok:
        w = Int32(prev + iv * a.i2)
    # raw, never through st: ftz would zero a small integer's pattern
    a.p1.unsafe_store(t, bitcast[DType.float32](w))


# ---------------------------------------------------------------- the chain (lane w1176; the file's note, THE CHAIN)
@always_inline
def chain_step_word(family: Int, kind: Int, slot: Int, place: Int, pair: Int) -> Int:
    """A step's word (the file's note): what the host writes into i3 .. i8, once a launch."""
    return family | (kind << 2) | (slot << 8) | (place << 11) | (pair << 13)


@always_inline
def _chain_word(a: Args, s: Int) -> Int:
    """Step s's word. A branch a slot (the slots are fields, not an array), the same branch on every thread."""
    if s == 0:
        return a.i3
    if s == 1:
        return a.i4
    if s == 2:
        return a.i5
    if s == 3:
        return a.i6
    if s == 4:
        return a.i7
    return a.i8


@always_inline
def chain_word_set(mut a: Args, step: Int, word: Int):
    """Step `step`'s word written into the launch's words (`_chain_word` reads it). On the host, once a launch. Lifted
    here from autograd/chain_api.mojo by lane w1218: the session's chain and a Sequential's group of elementwise layers
    (autograd/model.mojo) both write a chain's words, and a model's units reach this file, not that one."""
    if step == 0:
        a.i3 = word
    elif step == 1:
        a.i4 = word
    elif step == 2:
        a.i5 = word
    elif step == 3:
        a.i6 = word
    elif step == 4:
        a.i7 = word
    else:
        a.i8 = word


@always_inline
def _chain_f0(a: Args, pair: Int) -> Float32:
    if pair == 0:
        return a.f0
    if pair == 1:
        return a.f2
    if pair == 2:
        return a.f4
    return a.f6


@always_inline
def _chain_f1(a: Args, pair: Int) -> Float32:
    if pair == 0:
        return a.f1
    if pair == 1:
        return a.f3
    if pair == 2:
        return a.f5
    return a.f7


@always_inline
def _chain_ld(a: Args, slot: Int, i: Int) -> Float32:
    """`ld` of word i of the operand bound to slot 1 .. 7 (p1 .. p7): a branch a slot, never a pointer select
    (autograd/ops.mojo `_ld_right`)."""
    if slot == 1:
        return ld(a.p1, i)
    if slot == 2:
        return ld(a.p2, i)
    if slot == 3:
        return ld(a.p3, i)
    if slot == 4:
        return ld(a.p4, i)
    if slot == 5:
        return ld(a.p5, i)
    if slot == 6:
        return ld(a.p6, i)
    return ld(a.p7, i)


@always_inline
def _chain_ld4(a: Args, slot: Int, t0: Int) -> F4:
    """`ld4` of words t0 .. t0 + 3 of the operand bound to slot 1 .. 7, as `_chain_ld`."""
    if slot == 1:
        return ld4(a.p1, t0)
    if slot == 2:
        return ld4(a.p2, t0)
    if slot == 3:
        return ld4(a.p3, t0)
    if slot == 4:
        return ld4(a.p4, t0)
    if slot == 5:
        return ld4(a.p5, t0)
    if slot == 6:
        return ld4(a.p6, t0)
    return ld4(a.p7, t0)


@always_inline
def _chain_at(a: Args, place: Int, t: Int) -> Int:
    """Where output word t's operand word lies (`place`: CHAIN_AT_*): autograd/ops.mojo `_x_at` / `_y_at`'s index for an
    operand of the output's shape, a (1, cols) row, a (rows, 1) column and one word; i2 the output's cols."""
    if place == CHAIN_AT_SAME:
        return t
    if place == CHAIN_AT_ROW:
        return t % a.i2
    if place == CHAIN_AT_COLUMN:
        return t // a.i2
    return 0


@always_inline
def chain_value(a: Args, w: Int, r: Float32, o: Float32) -> Float32:
    """The unfused body's scalar function of step word `w`, at the register's word `r` and, for a step of two operands,
    the operand's word `o`: `_unary`, `imp_unary_value` or `_bin_value`, each called with the kind and the parameters
    its own launch would carry. The one function of both forms of the chain."""
    var family = w & 3
    var kind = (w >> 2) & 63
    if family == CHAIN_TAPE:
        return _unary(kind, r, _chain_f0(a, (w >> 13) & 3))
    if family == CHAIN_IMPORT:
        return imp_unary_value(kind, r, _chain_f0(a, (w >> 13) & 3), _chain_f1(a, (w >> 13) & 3))
    if family == CHAIN_PAIR:
        if (w & CHAIN_PAIR_IMPORT) != 0:
            return imp_binary_value(kind, r, o)
        return _bin_value(kind, r, o)
    if (w & CHAIN_PAIR_IMPORT) != 0:
        return imp_binary_value(kind, o, r)
    return _bin_value(kind, o, r)


@always_inline
def chain_word(a: Args, t: Int) -> Float32:
    """THE CHAIN's word at output word t (the file's note): step S-1( .. step 0(p1[t]) .. ), each step's word flushed as
    its own launch's store and the next one's load flush it; the answer is flushed already (the word its store holds).
    The one loop of the chain's launch and of a fold that takes the chain's words as its terms (autograd/chain_ops.mojo
    OP_CHN_FOLD_PART, lane w1199)."""
    var r = ld(a.p1, t)
    for s in range(a.i0):
        var w = _chain_word(a, s)
        var o = r
        var slot = (w >> 8) & 7
        if (w & 2) != 0 and slot != 0:  # (a step of two operands whose other operand is not the register itself)
            o = _chain_ld(a, slot, _chain_at(a, (w >> 11) & 3, t))
        r = ftz(chain_value(a, w, r, o))
    return r


@always_inline
def op_imp_chain_fwd(t: Int, a: Args):
    """THE CHAIN at output word t (the file's note): p0[t] = `chain_word`. Thread t = element t."""
    st(a.p0, t, chain_word(a, t))


@always_inline
def op_imp_chain_fwd4(t0: Int, a: Args):
    """`op_imp_chain_fwd` for output words t0 .. t0 + 3 (autograd/ops.mojo FOUR ELEMENTS A THREAD): 16-byte loads of the
    first operand and of every operand of the output's shape, one 16-byte store, the scalar function a lane; an operand
    at another shape keeps its scalar loads."""
    var r = ld4(a.p1, t0)
    for s in range(a.i0):
        var w = _chain_word(a, s)
        var o = r
        var slot = (w >> 8) & 7
        if (w & 2) != 0 and slot != 0:
            var place = (w >> 11) & 3
            if place == CHAIN_AT_SAME:
                o = _chain_ld4(a, slot, t0)
            else:
                comptime for k in range(AG_VEC):
                    o[k] = _chain_ld(a, slot, _chain_at(a, place, t0 + k))
        var y = F4(0)
        comptime for k in range(AG_VEC):
            y[k] = ftz(chain_value(a, w, r[k], o[k]))
        r = y
    st4(a.p0, t0, r)


@always_inline
def apply_import[OP: Int](t: Int, a: Args):
    """The OP_IMP_FIRST..OP_IMP_LAST family (sequence/dispatch.mojo)."""
    comptime if OP == OP_IMP_CHAIN_FWD:
        op_imp_chain_fwd(t, a)
    elif OP == OP_IMP_UNARY_FWD:
        op_imp_unary_fwd(t, a)
    elif OP == OP_IMP_UNARY_VJP:
        op_imp_unary_vjp(t, a)
    elif OP == OP_IMP_BIN_FWD:
        op_imp_bin_fwd(t, a)
    elif OP == OP_IMP_BIN_VJP:
        op_imp_bin_vjp(t, a)
    elif OP == OP_IMP_ARGMAX:
        op_imp_argmax(t, a)
    elif OP == OP_IMP_PAD:
        op_imp_pad(t, a)
    elif OP == OP_IMP_PAD_VJP:
        op_imp_pad_vjp(t, a)
    elif OP == OP_IMP_SCAN_TOTALS:
        op_imp_scan_totals(t, a)
    elif OP == OP_IMP_SCAN_FINAL:
        op_imp_scan_final(t, a)
    elif OP == OP_IMP_FLAT_IDS:
        op_imp_flat_ids(t, a)
