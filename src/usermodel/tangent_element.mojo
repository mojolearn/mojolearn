# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ELEMENT OF A SAVED PROGRAM'S TANGENT (lane S11, 2027-01-01): `um_forward_element`'s twin for the forward-mode sweep
(usermodel/eval.mojo `um_tangent`), for a caller that runs one large evaluation a thread an element (usermodel/stages.mojo). A
tangent reads the same elements its value does, so the stages of the value are the stages of the tangent: inside one, every
instruction reads this thread's own elements of the ones before.

ONE BODY PER OPERATION: an element's derivative is usermodel/eval.mojo's own cell (`um_binary_tangent`, `um_unary_slope`) and a sum's
its two folds (`_reduce_one`, `_dot_one`). A product's tangent is the fold of da b and then that of a db, added, as `um_tangent` has
it; a sum cut in runs adds the two in every run, and the runs' sums are then summed in runs (`um_sum_terms`' rule), so how it is cut
depends on the number of its terms alone: one order on every column.

W is the plan's word, as in usermodel/eval.mojo: float32 (stiff/), or 64-bit words over a widened plan (continuation/).

A file of its own, not lines of eval.mojo, so that the libraries which evaluate a program and take no such tangent are not rebuilt.
No launch, no allocation, no state."""
from core.width_words import unum
from usermodel.arith import uadd, umul, word_int
from usermodel.eval import _dot_one, _reduce_one, um_binary_tangent, um_header, um_ref, um_unary_slope
from usermodel.words import (
    UH_INST, UI_A, UI_B, UI_C, UI_DST, UI_F, UI_K, UI_OP, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UI_WORDS, UO_DETACH, UO_REDUCE,
    um_is_binary, um_is_unary,
)


@always_inline
def um_tangent_terms[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                                               tan: MutPointer[Scalar[W], MutAnyOrigin], s: Int, e: Int, first: Int,
                                               count: Int) -> Scalar[W]:
    """Terms first .. first + count - 1 of the tangent of the sum that is element e of instruction s (a UO_REDUCE or a UO_MATMUL).
    `scr`: the values of a finished evaluation; `tan`: the tangents made so far."""
    var w = plan.unsafe_offset(um_header[W](plan, UH_INST)).unsafe_offset(s * UI_WORDS)
    var ra = word_int(w[unsafe_offset=UI_A])
    var sar = word_int(w[unsafe_offset=UI_SAR])
    var sac = word_int(w[unsafe_offset=UI_SAC])
    if word_int(w[unsafe_offset=UI_OP]) == UO_REDUCE:
        if ra < 0:  # (a constant has no tangent)
            return unum[W, 0.0]()
        return _reduce_one[W](tan.unsafe_offset(ra), e * sar + first * sac, sac, count)
    var rb = word_int(w[unsafe_offset=UI_B])
    var cols = word_int(w[unsafe_offset=UI_C])
    var i = e // cols
    var j = e - i * cols
    var sbr = word_int(w[unsafe_offset=UI_SBR])
    var at_a = i * sar + first * sac
    var at_b = j * word_int(w[unsafe_offset=UI_SBC]) + first * sbr
    var acc = unum[W, 0.0]()
    if ra >= 0:
        acc = _dot_one[W](tan.unsafe_offset(ra), at_a, sac, um_ref[W](plan, scr, rb), at_b, sbr, count)
    if rb >= 0:
        acc = uadd(acc, _dot_one[W](um_ref[W](plan, scr, ra), at_a, sac, tan.unsafe_offset(rb), at_b, sbr, count))
    return acc


@always_inline
def um_tangent_element[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                                                 tan: MutPointer[Scalar[W], MutAnyOrigin], s: Int, e: Int):
    """The tangent of element e of what instruction s writes, into `tan`."""
    var w = plan.unsafe_offset(um_header[W](plan, UH_INST)).unsafe_offset(s * UI_WORDS)
    var op = word_int(w[unsafe_offset=UI_OP])
    var rd = word_int(w[unsafe_offset=UI_DST])
    if not um_is_binary(op) and not um_is_unary(op):  # UO_REDUCE, UO_MATMUL
        tan[unsafe_offset=rd + e] = um_tangent_terms[W](plan, scr, tan, s, e, 0, word_int(w[unsafe_offset=UI_K]))
        return
    var ra = word_int(w[unsafe_offset=UI_A])
    var a = um_ref[W](plan, scr, ra)
    var ta = tan.unsafe_offset(max(ra, 0))  # read only where ra >= 0: a constant has no tangent
    var cols = word_int(w[unsafe_offset=UI_C])
    var i = e // cols
    var j = e - i * cols
    var ia = i * word_int(w[unsafe_offset=UI_SAR]) + j * word_int(w[unsafe_offset=UI_SAC])
    var y = scr.unsafe_offset(rd)
    if um_is_binary(op):
        var rb = word_int(w[unsafe_offset=UI_B])
        var b = um_ref[W](plan, scr, rb)
        var tb = tan.unsafe_offset(max(rb, 0))  # likewise
        var ib = i * word_int(w[unsafe_offset=UI_SBR]) + j * word_int(w[unsafe_offset=UI_SBC])
        tan[unsafe_offset=rd + e] = um_binary_tangent[W](op, a[unsafe_offset=ia], b[unsafe_offset=ib], y, e, ta, ia, ra >= 0, tb, ib, rb >= 0)
    elif ra >= 0 and op != UO_DETACH:
        tan[unsafe_offset=rd + e] = umul(ta[unsafe_offset=ia],
                                         um_unary_slope(op, a[unsafe_offset=ia], y[unsafe_offset=e], w[unsafe_offset=UI_F]))
    else:
        tan[unsafe_offset=rd + e] = unum[W, 0.0]()
