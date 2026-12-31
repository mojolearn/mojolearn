# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BACKWARD OF THE IMPORT FAMILY'S TAGS AND OF THE SETS THAT SHARE THEIR RANGE: `ImportRules` (out of
autograd/import_api.mojo, the statements unchanged, lane w1119, 2026-12-30). import_api.mojo holds the tape calls (an elementwise
kind, where, expand, pad, cumsum, index) that recurrent layers, normalizations, clipping and convolutions make; while this set
stood beside them, each of those compiled the Fourier, the scatter, the attention and the count likelihoods' backwards. What
runs a backward imports this module; what makes a call imports import_api.mojo.

The tags and their saved words: autograd/import_api.mojo's note. 192 .. 197 are its own; 198 .. 201 and 207
autograd/nn_scatter.mojo's (NnScatterRules, `nn_scatter_nd_vjp`), 202 .. 203 autograd/nn_qkv_rules.mojo's, 204 .. 205
autograd/special_api.mojo's, 206 autograd/spectral_api.mojo's; every other tag is RankNRules'.

CARE: one chain of compares a node, in the order it had. State: none. Unsafe memory operations: none."""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from autograd.tape import BackwardRules, READS_KEPT_INDEX
from autograd.rankn_api import RankNRules
# nn-blocks-scatter begin: scatter_add and the segment reductions' tags (198..201), known to every backward
from autograd.nn_scatter import NnScatterRules
# nn-blocks-scatter end
# lane onnx-ops-5: ScatterND's VJP (tag 207)
from autograd.nn_scatter import NN_SCATTER_ND_TAG, nn_scatter_nd_vjp
# nn-blocks-qkv begin: Session.attention's masked softmax tags (202, 203), known to every backward
from autograd.nn_qkv_rules import QkvRules
# nn-blocks-qkv end
# scvi-1 begin: lgamma / digamma and the count log-likelihoods' tags (204, 205), known to every backward
from autograd.special_api import SpecialRules
# scvi-1 end
# fft-2 begin: the spectral family's tag (206, autograd/spectral_api.mojo SpectralRules), placed after SpecialRules
from autograd.spectral_api import SpectralRules
# fft-2 end
from autograd.import_api import (
    IMP_TAG_FIRST, IMP_TAG_LAST, IMP_TAG_UNARY, IMP_TAG_BINARY, IMP_TAG_ARGMAX, IMP_TAG_PAD, IMP_TAG_CUMSUM,
    _binary_vjp, _fold_into, _scan_into,
)
from autograd.import_ops import (
    OP_IMP_UNARY_VJP, OP_IMP_PAD_VJP, IMP_WHERE, IMP_TAG_EXPAND, IMP_RECIPROCAL, IMP_POW, IMP_PRELU,
    unary_has_gradient, binary_has_gradient,
)
from autograd.chain_rule import CHAIN_BACKWARD, CHAIN_TAG, chain_backward  # lane w1199: a recorded chain's rule (a leaf)
from autograd.kept_ops import KEEP_INTERMEDIATE, launch_kept_vjp


@fieldwise_init
struct ImportRules(BackwardRules, ImplicitlyCopyable, Movable):
    """RankNRules plus the import family's tags (192..207)."""

    def supports(self, tag: Int) -> Bool:
        if tag >= IMP_TAG_FIRST and tag <= IMP_TAG_LAST:
            # nn-blocks: the two owns tests come after every import tag's compare
            return (tag == IMP_TAG_UNARY or tag == IMP_TAG_BINARY or tag == IMP_TAG_EXPAND
                    or tag == IMP_TAG_ARGMAX or tag == IMP_TAG_PAD or tag == IMP_TAG_CUMSUM
                    or NnScatterRules.owns(tag) or QkvRules.owns(tag)
                    or SpecialRules.owns(tag)  # scvi-1: after every older tag's test
                    or SpectralRules.owns(tag)  # fft-2: the spectral family (206), after every older tag
                    or tag == NN_SCATTER_ND_TAG)  # lane onnx-ops-5: ScatterND (207), after every older tag
        # lane w1199: a recorded chain of elementwise steps (autograd/chain_api.mojo THE BACKWARD), in a build made with
        # the experiment's define alone; there, one compare a node outside the import range, here and in the four below
        comptime if CHAIN_BACKWARD:
            if tag == CHAIN_TAG:
                return True
        return RankNRules().supports(tag)

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag >= IMP_TAG_FIRST and tag <= IMP_TAG_LAST:
            # the VJP bodies and the fold write every destination word; the
            # kinds without a gradient, argmax and where's condition write
            # none, so those destinations are zero-filled
            if tag == IMP_TAG_UNARY:
                return not unary_has_gradient(saved.i1)
            if tag == IMP_TAG_BINARY:
                return edge == 2 or not binary_has_gradient(saved.i1)
            # nn-blocks (198..203): NnScatterRules and QkvRules write every destination word, so False here is
            # their answer too; their zeroed_destination stays False to keep this true
            return tag == IMP_TAG_ARGMAX
        comptime if CHAIN_BACKWARD:
            if tag == CHAIN_TAG:
                # every word of a wanted operand's destination is written; the others are left alone and never read
                return False
        return RankNRules().zeroed_destination(tag, saved, edge)

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag >= IMP_TAG_FIRST and tag <= IMP_TAG_LAST:
            # nn-blocks (198..203): NnScatterRules' and QkvRules' writes_total is False too
            return False
        comptime if CHAIN_BACKWARD:
            if tag == CHAIN_TAG:
                return False
        return RankNRules().writes_total(tag, saved, edge)

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # lane w1009 (`BackwardRules.reads`: the version counter). Of the import family's own tags, `apply` below hands
        # no operand and no output to the rules of expand (the upstream folded), pad (the upstream's inner words) and
        # cumsum (the upstream scanned the other way, in the forward's own scratch), and argmax has no gradient: none of
        # the values, as PyTorch's expand, pad and cumsum save nothing. Every other tag is the rank-N rules'.
        #
        # THE ELEMENTWISE KINDS (audit of lane w1009), kind by kind from the formulas the VJP launches evaluate
        # (autograd/import_ops.mojo `imp_unary_vjp_value`, `_extra_unary_vjp_value`, `imp_binary_vjp_value`; the launch
        # loads every operand's word, and the word of the gradient is a function of the ones named here alone):
        #   a unary kind       its INPUT (erf, the gelus, softplus, silu, the relus and shrinks, clip, abs, sin, cos, the
        #                      scalar power, mish and kinds 23 .. 31 are formulas of x); the reciprocal its RESULT
        #                      (-g y y); floor, ceil, round, sign, not and bool have no gradient: nothing
        #   a power            into the base: the base and the exponent; into the exponent: both and the RESULT
        #                      (g z log x)
        #   minimum, maximum   both operands (which one won), into either
        #   prelu              into the input: the input and the slope; into the slope: the input
        #   where              the CONDITION alone (operand 2), into either branch; the condition takes no gradient
        #   a comparison, and, or: no gradient: nothing
        # The operands of a binary kind are read through the buffers the forward kept (saved.p0 .. p2: each operand's
        # own words, or the words it is a view of, whose version moves with it).
        if tag == IMP_TAG_UNARY:
            if not unary_has_gradient(saved.i1):
                return False
            if saved.i1 == IMP_RECIPROCAL:
                return k < 0
            return k == 0
        if tag == IMP_TAG_BINARY:
            var kind = saved.i1
            if edge > 1 or not binary_has_gradient(kind):
                return False
            if kind == IMP_WHERE:
                return k == 2
            if kind == IMP_POW:
                return (k == 0 or k == 1) if edge == 0 else (k < 0 or k == 0 or k == 1)
            if kind == IMP_PRELU:
                return (k == 0 or k == 1) if edge == 0 else k == 0
            return k == 0 or k == 1  # (minimum, maximum)
        if tag >= IMP_TAG_FIRST and tag <= IMP_TAG_LAST:
            if tag == IMP_TAG_EXPAND or tag == IMP_TAG_ARGMAX or tag == IMP_TAG_PAD or tag == IMP_TAG_CUMSUM:
                return False
            # the blocks' rule sets, tested as `apply` tests them (198 .. 207)
            if NnScatterRules.owns(tag):
                return NnScatterRules().reads(tag, saved, edge, k)
            if QkvRules.owns(tag):
                return QkvRules().reads(tag, saved, edge, k)
            if SpecialRules.owns(tag):
                return SpecialRules().reads(tag, saved, edge, k)
            if SpectralRules.owns(tag):
                return SpectralRules().reads(tag, saved, edge, k)
            # ScatterND (207): `nn_scatter_nd_vjp` is handed the upstream and the row ids and runs the forward kept
            # (tape storage), no input and no result: no value. The indices the row ids were made from are saved for
            # their version (saved.p9: lane w1051)
            return k == READS_KEPT_INDEX and tag == NN_SCATTER_ND_TAG
        comptime if CHAIN_BACKWARD:
            if tag == CHAIN_TAG:
                # the backward runs the forward's steps again from the operands' words and loads the stored output:
                # every operand and the result, for every operand's gradient (the trait's default, said here)
                return True
        return RankNRules().reads(tag, saved, edge, k)

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == IMP_TAG_UNARY:
            if not unary_has_gradient(saved.i1):
                return
            var a = Args()
            a.p0 = inputs[0]
            a.p1 = output
            a.p2 = upstream
            a.p3 = gradients[0]
            a.i1 = saved.i1
            a.f0 = saved.f0
            a.f1 = saved.f1
            # lane w1194, an experiment (default off): the forward kept the word this launch would compute again
            comptime if KEEP_INTERMEDIATE:
                if saved.i2 == 1:
                    a.p1 = saved.p0
                    launch_kept_vjp(ex, a, saved.i1, saved.i0)
                    return
            ex.launch[OP_IMP_UNARY_VJP](a, saved.i0)
        elif tag == IMP_TAG_BINARY:
            if not binary_has_gradient(saved.i1):
                return
            _binary_vjp(ex, saved, output, upstream, gradients)
        elif tag == IMP_TAG_EXPAND:
            _fold_into(ex, upstream, gradients[0], saved.p11, saved.p7, saved.i10, saved.i11)
        elif tag == IMP_TAG_ARGMAX:
            return
        elif tag == IMP_TAG_PAD:
            var a = Args()
            a.p0 = upstream
            a.p1 = gradients[0]
            a.p11 = saved.p11
            ex.launch[OP_IMP_PAD_VJP](a, saved.i0)
        elif tag == IMP_TAG_CUMSUM:
            # the upstream scanned the other way, same exclusive flag; the
            # forward's scratch is free again (backward runs after it)
            _scan_into(ex, upstream, gradients[0], saved.p10, saved.i1, saved.i2, saved.i3,
                       1 - saved.i4, saved.i5)
        elif tag >= IMP_TAG_FIRST and tag <= IMP_TAG_LAST:
            # the range's former "unknown tag" path, which no import tag reaches: lane nn-blocks' tags
            # nn-blocks-scatter begin
            if NnScatterRules.owns(tag):
                NnScatterRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
                return
            # nn-blocks-scatter end
            # nn-blocks-qkv begin
            if QkvRules.owns(tag):
                QkvRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
                return
            # nn-blocks-qkv end
            # scvi-1 begin: lgamma / digamma and the count log-likelihoods (tags 204, 205)
            if SpecialRules.owns(tag):
                SpecialRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
                return
            # scvi-1 end
            # fft-2 begin: the tape transforms and AFNO2D's spectral MLP (tag 206)
            if SpectralRules.owns(tag):
                SpectralRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
                return
            # fft-2 end
            # lane onnx-ops-5: ScatterND reductions none and add (tag 207), after every older tag
            if tag == NN_SCATTER_ND_TAG:
                nn_scatter_nd_vjp(ex, saved, upstream, gradients)
                return
            raise Error("import rules: unknown tag")
        else:
            comptime if CHAIN_BACKWARD:
                if tag == CHAIN_TAG:
                    chain_backward(ex, saved, output, upstream, gradients)
                    return
            RankNRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
