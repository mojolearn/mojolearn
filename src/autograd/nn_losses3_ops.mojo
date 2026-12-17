# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE ELEMENT BODY OF `Sequential.compile(ignore_index=...)`'S LABEL REMAP (lane p090n-loss2, 2026-12-01).
#
# A cross_entropy or nll fit sorts its labels into classes (core/label_encode.mojo, `np.unique`). When one of the
# labels equals ignore_index (PyTorch's default -100), that label is no class: its rows train nothing. The fit
# drops its class once (autograd/nn_losses3.mojo nn_ignore_class_drop): the class codes are remapped in ONE launch
# over the N codes, here, before any batch: the ignored class k becomes -1 (OP_ONE_HOT then writes a zero row for
# it), every class above k moves down one. One `@always_inline` body, shared by HostExec and DeviceExec through
# sequence/dispatch.mojo, so the host column and every GPU write the same words. Codes OP_NNL3_FIRST..OP_NNL3_LAST
# (7700..7709). Nothing here is reached by a fit whose labels hold no ignore_index. 7701 and 7702 are the masked
# mean's two one-word steps (a batch with no kept target: PyTorch's NaN loss and zero gradients).
#
# The codes are int32 bit patterns in float32 words (op_one_hot's form): read and written raw, never through
# sequence/ops.mojo ld / st, whose flush-to-zero would erase the small codes (they are subnormal as floats).
from std.memory import bitcast
from sequence.ops import Args

comptime OP_NNL3_IGNORE_REMAP = 7700
comptime OP_NNL3_FIRST = 7700
comptime OP_NNL3_LAST = 7709

# The loss words and codes (autograd/nn_losses3.mojo describes them), here so compile's binding reads them without
# the tape.
#: compile's loss words behind their mark in the fit's float words: [NN_LOSS_MARK, ignore_index, p, token_mask];
#: token_mask (lane p090n-sambafix) is 1 when compile was GIVEN ignore_index with loss="token_cross_entropy" (the fit
#: then trains the masked form of the fused LM head, autograd/lm_head_ignore.mojo), else 0
comptime NN_LOSS_MARK = 0x4E4E4C53
comptime NN_LOSS_WORDS = 4
comptime NN_IGNORE_INDEX_DEFAULT = -100
comptime NN_MARGIN_P_DEFAULT = 1

#: the loss code of multi_margin (autograd/model.mojo LOSS_*), past the elementwise codes that end at LOSS_LAST
comptime LOSS_MULTI_MARGIN = 17
#: the masked forms of cross_entropy and nll: internal codes a fit sets once, after check_fit, when its labels held
#: ignore_index; never a compile name, never stored
comptime LOSS_CE_IGNORE = 64
comptime LOSS_NLL_IGNORE = 65


def nn_loss_admit(ignore_index: Float64, p: Float64) raises:
    """The refusals of compile's loss words; compile and the fit's setup call it."""
    if not (ignore_index > -9007199254740992.0 and ignore_index < 9007199254740992.0
            and Float64(Int(ignore_index)) == ignore_index):
        raise Error("ValueError: ignore_index must be an integer")
    if p != 1.0 and p != 2.0:
        raise Error("ValueError: multi_margin's p must be 1 or 2")


@always_inline
def nnl3_remap_code(code: Int, ignored: Int) -> Int:
    """One class code after the ignored class `ignored` is dropped: -1 for that class, one less above it, the
    same below it."""
    if code == ignored:
        return -1
    if code > ignored:
        return code - 1
    return code


@always_inline
def op_nnl3_ignore_remap(t: Int, a: Args):
    """p0 the N class codes (int32 bits in float32 words), remapped in place; i0 the ignored class."""
    var code = Int(bitcast[DType.int32](a.p0.unsafe_load(t)))
    a.p0.unsafe_store(t, bitcast[DType.float32](Int32(nnl3_remap_code(code, a.i0))))


#: the masked mean's two one-word steps (autograd/nn_losses3.mojo `nn_mean_over_kept`): the denominator a mean
#: divides by (the kept count, 1 when it is 0), and the loss word made the one quiet NaN when the count is 0
comptime OP_NNL3_KEPT_SAFE = 7701
comptime OP_NNL3_KEPT_NAN = 7702
#: the one quiet NaN word (core/nan_canon.mojo NAN_CANON_BITS), written as a constant: never a computed 0 / 0
comptime _NNL3_NAN_BITS: UInt32 = 0x7FC00000


@always_inline
def op_nnl3_kept_safe(t: Int, a: Args):
    """p0 the kept count (one word, a sum of target weights), p1 the denominator (one word): the count, or +1.0
    when it is 0 (no target kept), so the gradient upstream / denominator is finite and the zero target rows give
    +0.0 gradients (PyTorch's values). One thread; a compare and a store."""
    var count = a.p0.unsafe_load(0)
    a.p1.unsafe_store(0, count if count != Float32(0.0) else Float32(1.0))


@always_inline
def op_nnl3_kept_nan(t: Int, a: Args):
    """p0 the kept count (one word), p1 the loss (one word): the loss becomes the one quiet NaN word when the count
    is 0 (PyTorch's mean over no element), written as a constant on every vendor. One thread."""
    if a.p0.unsafe_load(0) == Float32(0.0):
        a.p1.unsafe_store(0, bitcast[DType.float32](_NNL3_NAN_BITS))


#: lane w451a-audit: kept targets whose class weights are all 0 (PyTorch's NaN loss and NaN gradients)
comptime OP_NNL3_ZERO_WEIGHT_NAN = 7703


@always_inline
def op_nnl3_zero_weight_nan(t: Int, a: Args):
    """p0 the weighted mean's denominator (one word: the kept targets' weight sum), p1 the one-hot of the KEPT targets
    (N x C: 1.0 at a kept row's target, 0.0 elsewhere and on every ignored row), p2 the mark M (N x C): the one quiet
    NaN word at a kept target when the weight sum is 0, else +0.0. Added to the loss target T, it makes PyTorch's
    values when targets are kept but their weights sum to 0 (aten nll_loss: -w[t] / total_weight = 0 / 0 at each kept
    target): the loss NaN and a NaN gradient at each kept target (`nll_dp` reads it: y != 0), which log_softmax's
    backward spreads over the row, while an ignored row keeps its zero gradient. A weight sum other than 0 writes
    +0.0 everywhere: T + 0 is T. One thread an element; a constant, never a computed NaN."""
    var nan_here = a.p0.unsafe_load(0) == Float32(0.0) and a.p1.unsafe_load(t) != Float32(0.0)
    a.p2.unsafe_store(t, bitcast[DType.float32](_NNL3_NAN_BITS) if nan_here else Float32(0.0))


@always_inline
def apply_nn_losses3[OP: Int](t: Int, a: Args):
    comptime if OP == OP_NNL3_IGNORE_REMAP:
        op_nnl3_ignore_remap(t, a)
    elif OP == OP_NNL3_KEPT_SAFE:
        op_nnl3_kept_safe(t, a)
    elif OP == OP_NNL3_KEPT_NAN:
        op_nnl3_kept_nan(t, a)
    elif OP == OP_NNL3_ZERO_WEIGHT_NAN:
        op_nnl3_zero_weight_nan(t, a)
