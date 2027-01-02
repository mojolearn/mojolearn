# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of a user model (lane nf-usermodels, 2026-12-01): the evaluation of a lowered plan
(usermodel/words.mojo) forward for its value, and backward (reverse mode) for the gradient of a scalar output with
respect to the inputs. Every family that runs a user model calls these functions: one chain per device thread or
host task (bayes), one problem per thread or task (optimize), one particle per thread or task (seqmc). No launch, no
allocation, no Python: the plan words and a scratch area of 2 S float32 words (values, then adjoints) that the caller
owns for this one evaluation.

THE WORD of an evaluation, W, is a compile-time parameter (lane w763). DType.float32, the parameter's default, runs the
float32 plan of usermodel/lower.mojo as it always did. DType.uint64, which a caller names in brackets, runs the plan
`um_widen_plan` makes of it, the same instructions over binary64 in 64-bit words (the quadrature functions and
solve_bvp: optimize/quad_cells.mojo, optimize/bvp_cells.mojo). One body: W picks the cells of usermodel/arith.mojo at
compile time. The forward, the tangent and the reverse sweeps take either word (the reverse ones since
optimize/elementwise_body.mojo asks a float64 root's gradient). A generic function names W in every call that takes pointers.

THE DERIVATIVES (y the result word, x / a / b the operands, dy the result's adjoint), each a fixed sequence of seam
operations:
    add        da += dy, db += dy               sub     da += dy, db += -dy
    mul        da += dy b, db += dy a           div     da += dy / b, db += -((dy y) / b)
    pow        da += dy (b a^(b - 1)), db += dy (y log a)
    min, max   the operand the forward picked (PINNED in usermodel/words.mojo) takes dy, the other nothing
    a ** F     dx += dy (F x^(F - 1))           scale   dx += dy F
    exp        dx += dy y                       log     dx += dy (1 / x)
    sqrt       dx += dy (0.5 / y)               sigmoid dx += dy (y (1 - y))
    tanh       dx += dy (1 - y y)               softplus dx += dy sigmoid(x)
    abs        dx += dy s, s = 1 (x > 0), -1 (x < 0), 0 (x == 0 or NaN)
    sin        dx += dy cos x                   cos     dx += dy (-sin x)
    1 / x      dx += dy (-(y y))                relu    dx += dy when x > 0
    erf        dx += dy ((2 / sqrt(pi)) exp(-(x x)))
    copy       dx += dy                         detach  nothing
    a comparison, the halves of a choice, log1p, expm1, arctan, arcsin, tan: usermodel/elementary.mojo (lane w1474)
    reduce     every summed word += dy_t
    matmul     dA(i, k) += dy(i, j) B(k, j), dB(k, j) += dy(i, j) A(i, k), in ascending (i, j, k)
The instructions run backward in reverse program order; within one instruction the elements run in ascending
row-major order. Module state: none.
"""
from core.width_words import uabs, ueq, uexp, uge, ugt, ule, ulog, ult, uneg, unum
from usermodel.arith import (
    UF32P, word_int, uadd, usub, umul, udiv, usqrt, usigm, usofp,
    utanh, usin, ucos, uerf, upow, ufold4, utwo_over_sqrt_pi,
)
from usermodel.elementary import more_binary, more_chosen, more_curve, more_slope, more_unary
from usermodel.words import (
    UH_SLOTS, UH_NINST, UH_NIN, uh_in_size, uh_in_slot, UH_INST, UH_CONST, UH_NCONST, UH_OUT, UH_OUTN, UI_OP, UI_DST,
    UI_A, UI_B, UI_R, UI_C, UI_K, UI_SAR, UI_SAC, UI_SBR, UI_SBC, UI_F, UI_WORDS, UO_ADD, UO_SUB, UO_MUL, UO_DIV, UO_POW,
    UO_MIN, UO_MAX, UO_POWF, UO_SCALE, UO_EXP, UO_LOG, UO_SQRT, UO_SIGMOID, UO_TANH, UO_SOFTPLUS, UO_ABS, UO_SIN,
    UO_COS, UO_RECIP, UO_RELU, UO_ERF, UO_COPY, UO_DETACH, UO_REDUCE, UO_MATMUL, UO_PICK, um_is_binary, um_is_unary,
)


@always_inline
def um_header[W: DType = DType.float32](plan:MutPointer[Scalar[W], MutAnyOrigin], w: Int) -> Int:
    """Header word `w` of a plan (an integer)."""
    return word_int(plan[unsafe_offset=w])


@always_inline
def um_scratch_words(plan: UF32P) -> Int:
    """The float32 words one evaluation's scratch holds: S values and S adjoints."""
    return 2 * um_header(plan, UH_SLOTS)


@always_inline
def um_ref[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                     scr: MutPointer[Scalar[W], MutAnyOrigin], r: Int) -> MutPointer[Scalar[W], MutAnyOrigin]:
    """The first word of reference r: scratch value word r, or constant word -r - 1. Two returns of pointer
    arithmetic: no conditional expression between two pointers, and no pointer rebuilt from an Int (in a kernel that
    is an inttoptr into the generic address space, which Metal's AIR does not have: every Apple-GPU evaluation read
    the wrong words; lane tfix3-a, x_linear/team.mojo `Team` has the same rule)."""
    if r >= 0:
        return scr.unsafe_offset(r)
    return plan.unsafe_offset(um_header[W](plan, UH_CONST) + (-r - 1))


@always_inline
def um_ref_at[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                        scr: MutPointer[Scalar[W], MutAnyOrigin], r: Int,
                                        consts: Int) -> MutPointer[Scalar[W], MutAnyOrigin]:
    """`um_ref` for a sweep that read the plan's UH_CONST word once, `consts` (lane w1351). A sweep resolves two or three
    references an instruction; `um_ref` reads the header word again for each constant one, and the compiler cannot keep
    it across the instructions' stores (the scratch and the plan are pointers of one type). The header is written by no
    instruction: an instruction stores into scratch words, and the constants lie behind the instructions. The same two
    returns of pointer arithmetic (`um_ref`'s rule)."""
    if r >= 0:
        return scr.unsafe_offset(r)
    return plan.unsafe_offset(consts + (-r - 1))


@always_inline
def um_binary[W: DType](op: Int, a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    if op == UO_ADD:
        return uadd(a, b)
    if op == UO_SUB:
        return usub(a, b)
    if op == UO_MUL:
        return umul(a, b)
    if op == UO_DIV:
        return udiv(a, b)
    if op == UO_POW:
        return upow(a, b)
    if op == UO_MIN:
        return a if ule(a, b) else b
    if op > UO_MATMUL:  # (lane w1474: a comparison or half a choice)
        return more_binary(op, a, b)
    return a if uge(a, b) else b


@always_inline
def um_unary[W: DType](op: Int, x: Scalar[W], f: Scalar[W]) -> Scalar[W]:
    if op == UO_POWF:
        return upow(x, f)
    if op == UO_SCALE:
        return umul(x, f)
    if op == UO_EXP:
        return uexp(x)
    if op == UO_LOG:
        return ulog(x)
    if op == UO_SQRT:
        return usqrt(x)
    if op == UO_SIGMOID:
        return usigm(x)
    if op == UO_TANH:
        return utanh(x)
    if op == UO_SOFTPLUS:
        return usofp(x)
    if op == UO_ABS:
        return uabs(x)
    if op == UO_SIN:
        return usin(x)
    if op == UO_COS:
        return ucos(x)
    if op == UO_RECIP:
        return udiv(unum[W, 1.0](), x)
    if op == UO_RELU:
        return x if ugt(x, unum[W, 0.0]()) else unum[W, 0.0]()
    if op == UO_ERF:
        return uerf(x)
    if op > UO_DETACH:  # (lane w1474)
        return more_unary(op, x)
    return x  # UO_COPY, UO_DETACH


@always_inline
def _erf_slope[W: DType](x: Scalar[W]) -> Scalar[W]:
    """(2 / sqrt(pi)) exp(-(x x))."""
    return umul(utwo_over_sqrt_pi[W](), uexp(uneg(umul(x, x))))


@always_inline
def um_unary_slope[W: DType](op: Int, x: Scalar[W], y: Scalar[W], f: Scalar[W]) -> Scalar[W]:
    """dy/dx of a unary operation at x (y its value): the module docstring's table."""
    if op == UO_POWF:
        return umul(f, upow(x, usub(f, unum[W, 1.0]())))
    if op == UO_SCALE:
        return f
    if op == UO_EXP:
        return y
    if op == UO_LOG:
        return udiv(unum[W, 1.0](), x)
    if op == UO_SQRT:
        return udiv(unum[W, 0.5](), y)
    if op == UO_SIGMOID:
        return umul(y, usub(unum[W, 1.0](), y))
    if op == UO_TANH:
        return usub(unum[W, 1.0](), umul(y, y))
    if op == UO_SOFTPLUS:
        return usigm(x)
    if op == UO_ABS:
        if ugt(x, unum[W, 0.0]()):
            return unum[W, 1.0]()
        if ult(x, unum[W, 0.0]()):
            return unum[W, -1.0]()
        return unum[W, 0.0]()
    if op == UO_SIN:
        return ucos(x)
    if op == UO_COS:
        return uneg(usin(x))
    if op == UO_RECIP:
        return uneg(umul(y, y))
    if op == UO_RELU:
        return unum[W, 1.0]() if ugt(x, unum[W, 0.0]()) else unum[W, 0.0]()
    if op == UO_ERF:
        return _erf_slope(x)
    if op > UO_DETACH:  # (lane w1474)
        return more_slope(op, x, y)
    return unum[W, 1.0]()  # UO_COPY


@always_inline
def _reduce_one[W: DType = DType.float32](a: MutPointer[Scalar[W], MutAnyOrigin], base: Int, stride: Int,
                                          k_count: Int) -> Scalar[W]:
    """sum over k < K of a[base + k stride] in the stated fold order (partial k mod 4 takes word k, ascending; then
    `ufold4`).
    THE PARTIALS TAKE TURNS (lane w1382; lane w1351's T3): `q0` is always the partial whose turn it is. A word is added
    to it and the four change places, so the loop holds one addition and no choice. Before, each word's partial was
    chosen by its index: k mod 4 worked out and up to three compares for every summed word, in every kernel thread and
    host task that evaluates a user's program. After K words `q0` is partial K mod 4, so the four are put back in
    their places once a sum, by K mod 4, before the fold. The same words go to the same partials in the same order, and
    the fold reads the same four: no bit changes."""
    var q0 = unum[W, 0.0]()
    var q1 = unum[W, 0.0]()
    var q2 = unum[W, 0.0]()
    var q3 = unum[W, 0.0]()
    for k in range(k_count):  # the summed words, ascending (partial k mod 4: the one whose turn it is)
        var t = uadd(q0, a[unsafe_offset=base + k * stride])
        q0 = q1
        q1 = q2
        q2 = q3
        q3 = t
    return _fold_turned[W](q0, q1, q2, q3, k_count)


@always_inline
def _fold_turned[W: DType](q0: Scalar[W], q1: Scalar[W], q2: Scalar[W], q3: Scalar[W], k_count: Int) -> Scalar[W]:
    """`ufold4` of the four partials of a sum of `k_count` terms that took turns (`_reduce_one`): `q0` is partial
    k_count mod 4 and the others follow it, so partial j is q[(j - k_count) mod 4]. One remainder and at most three
    compares a SUM (never a term); the one fold."""
    var turned = k_count - (k_count // 4) * 4
    var p0 = q0
    var p1 = q1
    var p2 = q2
    var p3 = q3
    if turned == 1:
        p0 = q3
        p1 = q0
        p2 = q1
        p3 = q2
    elif turned == 2:
        p0 = q2
        p1 = q3
        p2 = q0
        p3 = q1
    elif turned == 3:
        p0 = q1
        p1 = q2
        p2 = q3
        p3 = q0
    return ufold4(p0, p1, p2, p3)


@always_inline
def _dot_one[W: DType = DType.float32](a: MutPointer[Scalar[W], MutAnyOrigin], abase: Int, astride: Int,
                                       b: MutPointer[Scalar[W], MutAnyOrigin], bbase: Int, bstride: Int,
                                       k_count: Int) -> Scalar[W]:
    """sum over k < K of a[abase + k astride] * b[bbase + k bstride] (each product rounded, the stated fold order). The
    partials take turns, as `_reduce_one`'s (lane w1382): one multiplication and one addition a term, no choice."""
    var q0 = unum[W, 0.0]()
    var q1 = unum[W, 0.0]()
    var q2 = unum[W, 0.0]()
    var q3 = unum[W, 0.0]()
    for k in range(k_count):  # the products, ascending (partial k mod 4: the one whose turn it is)
        var t = uadd(q0, umul(a[unsafe_offset=abase + k * astride], b[unsafe_offset=bbase + k * bstride]))
        q0 = q1
        q1 = q2
        q2 = q3
        q3 = t
    return _fold_turned[W](q0, q1, q2, q3, k_count)


@always_inline
def um_forward[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                         scr: MutPointer[Scalar[W], MutAnyOrigin]):
    """Every instruction of the plan in program order (the inputs are already in their scratch words)."""
    um_forward_span[W](plan, scr, 0, um_header[W](plan, UH_NINST))


@always_inline
def um_forward_span[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                              scr: MutPointer[Scalar[W], MutAnyOrigin], first: Int, count: Int):
    """`um_forward` over the instructions first .. first + count - 1 (lane w749b: the whole evaluation is the span of
    every instruction). The plan's two header words it is placed by are read here, once a span (lane w1351: UH_CONST was
    read again a constant reference)."""
    um_forward_placed[W](plan, scr, first, count, um_header[W](plan, UH_INST), um_header[W](plan, UH_CONST))


@always_inline
def um_forward_placed[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                                scr: MutPointer[Scalar[W], MutAnyOrigin], first: Int, count: Int,
                                                at: Int, consts: Int):
    """`um_forward_span`'s body for a caller that read the plan's UH_INST word (`at`) and its UH_CONST word (`consts`)
    once itself: usermodel/point.mojo runs one instruction of a per-point plan at a time, and a span of one read both
    again for each (audit w1374: lane w1351's word a sweep was a word more an instruction there). One body."""
    for s in range(first, first + count):  # the instructions, in order (sequential by nature: each reads earlier ones)
        var w = plan.unsafe_offset(at).unsafe_offset(s * UI_WORDS)
        var op = word_int(w[unsafe_offset=UI_OP])
        var dst = um_ref_at[W](plan, scr, word_int(w[unsafe_offset=UI_DST]), consts)
        var a = um_ref_at[W](plan, scr, word_int(w[unsafe_offset=UI_A]), consts)
        var rows = word_int(w[unsafe_offset=UI_R])
        var cols = word_int(w[unsafe_offset=UI_C])
        var kk = word_int(w[unsafe_offset=UI_K])
        var sar = word_int(w[unsafe_offset=UI_SAR])
        var sac = word_int(w[unsafe_offset=UI_SAC])
        var sbr = word_int(w[unsafe_offset=UI_SBR])
        var sbc = word_int(w[unsafe_offset=UI_SBC])
        var f = w[unsafe_offset=UI_F]
        if um_is_binary(op):
            var b = um_ref_at[W](plan, scr, word_int(w[unsafe_offset=UI_B]), consts)
            for i in range(rows):  # the result's rows
                for j in range(cols):  # the result's columns
                    dst[unsafe_offset=i * cols + j] = um_binary(op, a[unsafe_offset=i * sar + j * sac], b[unsafe_offset=i * sbr + j * sbc])
        elif um_is_unary(op):
            for i in range(rows):  # the result's rows
                for j in range(cols):  # the result's columns
                    dst[unsafe_offset=i * cols + j] = um_unary(op, a[unsafe_offset=i * sar + j * sac], f)
        elif op == UO_REDUCE:
            for t in range(rows):  # the result's words
                dst[unsafe_offset=t] = _reduce_one[W](a, t * sar, sac, kk)
        else:  # UO_MATMUL
            var b = um_ref_at[W](plan, scr, word_int(w[unsafe_offset=UI_B]), consts)
            for i in range(rows):  # the result's rows
                for j in range(cols):  # the result's columns
                    dst[unsafe_offset=i * cols + j] = _dot_one[W](a, i * sar, sac, b, j * sbc, sbr, kk)


@always_inline
def um_forward_element[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                                 scr: MutPointer[Scalar[W], MutAnyOrigin], s: Int, e: Int):
    """Element e of the UI_R x UI_C words instruction s writes (row-major), from values every earlier instruction has
    written (lane w864: a program whose input is a whole line or array is run a thread an element, where `um_forward` would
    walk it all in one thread; optimize/lsq_whole.mojo, a launch an instruction). The words of `um_forward_span`: the same
    cells, each sum in the same order."""
    var w = plan.unsafe_offset(um_header[W](plan, UH_INST)).unsafe_offset(s * UI_WORDS)
    var op = word_int(w[unsafe_offset=UI_OP])
    var dst = um_ref[W](plan, scr, word_int(w[unsafe_offset=UI_DST]))
    if not um_is_binary(op) and not um_is_unary(op):  # UO_REDUCE, UO_MATMUL
        dst[unsafe_offset=e] = um_sum_terms[W](plan, scr, s, e, 0, word_int(w[unsafe_offset=UI_K]))
        return
    var a = um_ref[W](plan, scr, word_int(w[unsafe_offset=UI_A]))
    var cols = word_int(w[unsafe_offset=UI_C])
    var i = e // cols
    var j = e - i * cols
    var x = a[unsafe_offset=i * word_int(w[unsafe_offset=UI_SAR]) + j * word_int(w[unsafe_offset=UI_SAC])]
    if um_is_binary(op):
        var b = um_ref[W](plan, scr, word_int(w[unsafe_offset=UI_B]))
        dst[unsafe_offset=e] = um_binary(op, x, b[unsafe_offset=i * word_int(w[unsafe_offset=UI_SBR]) + j * word_int(w[unsafe_offset=UI_SBC])])
    else:
        dst[unsafe_offset=e] = um_unary(op, x, w[unsafe_offset=UI_F])


@always_inline
def um_sum_terms[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                           scr: MutPointer[Scalar[W], MutAnyOrigin], s: Int, e: Int, first: Int,
                                           count: Int) -> Scalar[W]:
    """Terms first .. first + count - 1 of the sum that is element e of instruction s, a UO_REDUCE or a UO_MATMUL, in the
    fold order of a sum of its own (lane w865: a long sum is cut in runs, a thread a run: optimize/program_cells.mojo)."""
    var w = plan.unsafe_offset(um_header[W](plan, UH_INST)).unsafe_offset(s * UI_WORDS)
    var a = um_ref[W](plan, scr, word_int(w[unsafe_offset=UI_A]))
    var sar = word_int(w[unsafe_offset=UI_SAR])
    var sac = word_int(w[unsafe_offset=UI_SAC])
    if word_int(w[unsafe_offset=UI_OP]) == UO_REDUCE:  # (its result is UI_R x 1)
        return _reduce_one[W](a, e * sar + first * sac, sac, count)
    var b = um_ref[W](plan, scr, word_int(w[unsafe_offset=UI_B]))
    var cols = word_int(w[unsafe_offset=UI_C])
    var i = e // cols
    var j = e - i * cols
    var sbr = word_int(w[unsafe_offset=UI_SBR])
    return _dot_one[W](a, i * sar + first * sac, sac, b, j * word_int(w[unsafe_offset=UI_SBC]) + first * sbr, sbr, count)


# (`_adj`, the adjoint of one scratch reference, read the plan's UH_SLOTS word at every call; lane w1351 removed it: the
# two reverse sweeps read the word once and place each adjoint by pointer arithmetic on `adj`, the adjoints' first word.
# The adjoint of scratch reference r is adj + r, r >= 0; a constant, r < 0, has none and the sweeps test r first.)


@always_inline
def um_backward[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                          scr: MutPointer[Scalar[W], MutAnyOrigin]):
    """The adjoints of every scratch value from the output's (set by the caller), in reverse program order."""
    var n_inst = um_header[W](plan, UH_NINST)
    var at = um_header[W](plan, UH_INST)
    # (lane w1351: the two header words every reference and every adjoint of the sweep is placed by, read once; `um_ref`
    # read UH_CONST again a constant reference and `_adj` UH_SLOTS again an adjoint, two or three times an instruction.
    # The sweep stores into adjoints, scratch words behind the values, never into the plan: `um_ref_at`)
    var consts = um_header[W](plan, UH_CONST)
    var adj = scr.unsafe_offset(um_header[W](plan, UH_SLOTS))
    var s = n_inst - 1
    while s >= 0:  # the instructions in reverse order
        var w = plan.unsafe_offset(at).unsafe_offset(s * UI_WORDS)
        s -= 1
        var op = word_int(w[unsafe_offset=UI_OP])
        if op == UO_DETACH:
            continue
        var rd = word_int(w[unsafe_offset=UI_DST])
        var ra = word_int(w[unsafe_offset=UI_A])
        var rb = word_int(w[unsafe_offset=UI_B])
        var dst = um_ref_at[W](plan, scr, rd, consts)
        var dy_p = adj.unsafe_offset(rd)
        var a = um_ref_at[W](plan, scr, ra, consts)
        var has_da = ra >= 0  # a constant operand has no adjoint
        var da = adj.unsafe_offset(ra)  # read and written only when has_da
        var rows = word_int(w[unsafe_offset=UI_R])
        var cols = word_int(w[unsafe_offset=UI_C])
        var kk = word_int(w[unsafe_offset=UI_K])
        var sar = word_int(w[unsafe_offset=UI_SAR])
        var sac = word_int(w[unsafe_offset=UI_SAC])
        var sbr = word_int(w[unsafe_offset=UI_SBR])
        var sbc = word_int(w[unsafe_offset=UI_SBC])
        var f = w[unsafe_offset=UI_F]
        if um_is_binary(op):
            var b = um_ref_at[W](plan, scr, rb, consts)
            var has_db = rb >= 0
            var db = adj.unsafe_offset(rb)  # read and written only when has_db
            for i in range(rows):  # the result's rows, ascending
                for j in range(cols):  # the result's columns, ascending
                    var dy = dy_p[unsafe_offset=i * cols + j]
                    var ia = i * sar + j * sac
                    var ib = i * sbr + j * sbc
                    var av = a[unsafe_offset=ia]
                    var bv = b[unsafe_offset=ib]
                    var ga: Scalar[W]
                    var gb: Scalar[W]
                    if op == UO_ADD:
                        ga = dy
                        gb = dy
                    elif op == UO_SUB:
                        ga = dy
                        gb = uneg(dy)
                    elif op == UO_MUL:
                        ga = umul(dy, bv)
                        gb = umul(dy, av)
                    elif op == UO_DIV:
                        ga = udiv(dy, bv)
                        gb = uneg(udiv(umul(dy, dst[unsafe_offset=i * cols + j]), bv))
                    elif op == UO_POW:
                        ga = umul(dy, umul(bv, upow(av, usub(bv, unum[W, 1.0]()))))
                        gb = umul(dy, umul(dst[unsafe_offset=i * cols + j], ulog(av)))
                    elif op > UO_MATMUL:  # (lane w1474: what a choice hands on; a comparison nothing)
                        ga = unum[W, 0.0]()
                        gb = dy if op >= UO_PICK and more_chosen(op, av) else ga
                    else:  # UO_MIN, UO_MAX: the forward's pick (usermodel/words.mojo)
                        var take_a = ule(av, bv) if op == UO_MIN else uge(av, bv)
                        ga = dy if take_a else unum[W, 0.0]()
                        gb = unum[W, 0.0]() if take_a else dy
                    if has_da:
                        da[unsafe_offset=ia] = uadd(da[unsafe_offset=ia], ga)
                    if has_db:
                        db[unsafe_offset=ib] = uadd(db[unsafe_offset=ib], gb)
        elif um_is_unary(op):
            if not has_da:
                continue
            for i in range(rows):  # the result's rows, ascending
                for j in range(cols):  # the result's columns, ascending
                    var ia = i * sar + j * sac
                    var slope = um_unary_slope(op, a[unsafe_offset=ia], dst[unsafe_offset=i * cols + j], f)
                    da[unsafe_offset=ia] = uadd(da[unsafe_offset=ia], umul(dy_p[unsafe_offset=i * cols + j], slope))
        elif op == UO_REDUCE:
            if not has_da:
                continue
            for t in range(rows):  # the result's words, ascending
                var dy = dy_p[unsafe_offset=t]
                for k in range(kk):  # the summed words, ascending
                    var ia = t * sar + k * sac
                    da[unsafe_offset=ia] = uadd(da[unsafe_offset=ia], dy)
        else:  # UO_MATMUL
            var b = um_ref_at[W](plan, scr, rb, consts)
            var has_db = rb >= 0
            var db = adj.unsafe_offset(rb)  # read and written only when has_db
            for i in range(rows):  # the result's rows, ascending
                for j in range(cols):  # the result's columns, ascending
                    var dy = dy_p[unsafe_offset=i * cols + j]
                    for k in range(kk):  # the inner dimension, ascending
                        var ia = i * sar + k * sac
                        var ib = k * sbr + j * sbc
                        if has_da:
                            da[unsafe_offset=ia] = uadd(da[unsafe_offset=ia], umul(dy, b[unsafe_offset=ib]))
                        if has_db:
                            db[unsafe_offset=ib] = uadd(db[unsafe_offset=ib], umul(dy, a[unsafe_offset=ia]))


@always_inline
def um_load_inputs[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                             scr: MutPointer[Scalar[W], MutAnyOrigin],
                                             x: MutPointer[Scalar[W], MutAnyOrigin]):
    """The unknowns x (UH_D words, the inputs in program order) into their scratch words."""
    var n_in = um_header[W](plan, UH_NIN)
    var at = 0
    for k in range(n_in):  # the program's inputs
        var n = um_header[W](plan, uh_in_size(k))
        var slot = um_header[W](plan, uh_in_slot(k))
        for e in range(n):  # the input's words
            scr[unsafe_offset=slot + e] = x[unsafe_offset=at + e]
        at += n


@always_inline
def um_load_three[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                                            a: MutPointer[Scalar[W], MutAnyOrigin], na: Int, b: MutPointer[Scalar[W], MutAnyOrigin],
                                            nb: Int, c: MutPointer[Scalar[W], MutAnyOrigin]):
    """The unknowns out of three places, one behind another: na words of `a`, nb of `b`, the others of `c` (lane w1325). A word is
    chosen, never a pointer (`um_ref`'s rule)."""
    var at = 0
    for k in range(um_header[W](plan, UH_NIN)):  # the program's inputs
        var slot = um_header[W](plan, uh_in_slot(k))
        for e in range(um_header[W](plan, uh_in_size(k))):  # the input's words
            var v: Scalar[W]
            if at < na:
                v = a[unsafe_offset=at]
            elif at < na + nb:
                v = b[unsafe_offset=at - na]
            else:
                v = c[unsafe_offset=at - na - nb]
            scr[unsafe_offset=slot + e] = v
            at += 1


@always_inline
def um_value[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                       scr: MutPointer[Scalar[W], MutAnyOrigin],
                                       x: MutPointer[Scalar[W], MutAnyOrigin]) -> Scalar[W]:
    """The scalar output at x (word 0 of the output)."""
    um_load_inputs[W](plan, scr, x)
    um_forward[W](plan, scr)
    return um_ref[W](plan, scr, um_header[W](plan, UH_OUT))[unsafe_offset=0]


@always_inline
def um_outputs[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                                         x: MutPointer[Scalar[W], MutAnyOrigin], y: MutPointer[Scalar[W], MutAnyOrigin]):
    """Every output word at x into y (UH_OUTN words: a vector-valued program, a filter's new state)."""
    um_load_inputs[W](plan, scr, x)
    um_forward[W](plan, scr)
    var o = um_ref[W](plan, scr, um_header[W](plan, UH_OUT))
    for e in range(um_header[W](plan, UH_OUTN)):  # the output's words
        y[unsafe_offset=e] = o[unsafe_offset=e]


@always_inline
def um_value_grad[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                            scr: MutPointer[Scalar[W], MutAnyOrigin],
                                            x: MutPointer[Scalar[W], MutAnyOrigin],
                                            g: MutPointer[Scalar[W], MutAnyOrigin]) -> Scalar[W]:
    """The scalar output at x, and its gradient with respect to the unknowns into g (UH_D words)."""
    var v = um_value[W](plan, scr, x)
    um_read_inputs[W](plan, um_swept_back[W](plan, scr, 0), g)
    return v


# THE REVERSE SWEEP OF AN EVALUATION THAT STANDS IN ITS SCRATCH (lane w1325): what every family that seeds a sweep itself calls.
# `um_swept_back` is the sweep from one output word; a caller with a cotangent of its own takes the zeroed adjoints of
# `um_adjoints_zeroed`, adds its seeds at the output's words and calls `um_backward`.


@always_inline
def um_adjoints_zeroed[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                                 scr: MutPointer[Scalar[W], MutAnyOrigin]) -> MutPointer[Scalar[W], MutAnyOrigin]:
    """The S adjoints behind the S values of `scr`, each set to zero."""
    var slots = um_header[W](plan, UH_SLOTS)
    var adj = scr.unsafe_offset(slots)
    for e in range(slots):  # every adjoint starts at zero
        adj[unsafe_offset=e] = unum[W, 0.0]()
    return adj


@always_inline
def um_swept_back[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                            scr: MutPointer[Scalar[W], MutAnyOrigin], e: Int) -> MutPointer[Scalar[W], MutAnyOrigin]:
    """The adjoints of output word e at the point `scr` was evaluated at (S words; `um_read_inputs` gathers the inputs'). An output
    that is a constant has none: all zero."""
    var adj = um_adjoints_zeroed[W](plan, scr)
    var answer = um_header[W](plan, UH_OUT)
    if answer >= 0:
        adj[unsafe_offset=answer + e] = unum[W, 1.0]()
        um_backward[W](plan, scr)
    return adj


@always_inline
def um_read_inputs[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                             values: MutPointer[Scalar[W], MutAnyOrigin],
                                             x: MutPointer[Scalar[W], MutAnyOrigin]):
    """The inputs' words of `values` (S words: adjoints, or a sweep's) gathered in program order into x (UH_D
    words)."""
    var n_in = um_header[W](plan, UH_NIN)
    var at = 0
    for k in range(n_in):  # the program's inputs
        var n = um_header[W](plan, uh_in_size(k))
        var slot = um_header[W](plan, uh_in_slot(k))
        for e in range(n):  # the input's words
            x[unsafe_offset=at + e] = values[unsafe_offset=slot + e]
        at += n


@always_inline
def _tan_ref[W: DType = DType.float32](tan: MutPointer[Scalar[W], MutAnyOrigin],
                                       r: Int) -> MutPointer[Scalar[W], MutAnyOrigin]:
    """The tangent words of scratch reference r (r >= 0; a constant, r < 0, has none and its callers test r first)."""
    return tan.unsafe_offset(r)


@always_inline
def um_binary_tangent[W: DType = DType.float32](op: Int, av: Scalar[W], bv: Scalar[W],
                                                y: MutPointer[Scalar[W], MutAnyOrigin], e: Int,
                                                ta: MutPointer[Scalar[W], MutAnyOrigin], ia: Int, has_a: Bool,
                                                tb: MutPointer[Scalar[W], MutAnyOrigin], ib: Int,
                                                has_b: Bool) -> Scalar[W]:
    """ONE ELEMENT of a binary instruction's tangent (the cell of `um_tangent`, and of the per-point sweep of
    usermodel/point.mojo, lane w749b: one body, so a fault in it moves both). av, bv the operands' values; y[e] the
    result's value, read only by the quotient's and the power's second terms; ta[ia], tb[ib] the operands' tangents,
    read only when the operand has one (has_a, has_b: a constant has none). The same reads and seam operations, in
    the same order, as the loop body this was."""
    var acc = unum[W, 0.0]()
    if op > UO_POW:  # (one compare for the operations below, which paid two)
        if op > UO_MATMUL:  # (lane w1474: a choice's operand; a comparison has no tangent)
            return tb[unsafe_offset=ib] if has_b and op >= UO_PICK and more_chosen(op, av) else acc
        # UO_MIN, UO_MAX: the forward's pick (usermodel/words.mojo)
        var take_a = ule(av, bv) if op == UO_MIN else uge(av, bv)
        if take_a:
            acc = ta[unsafe_offset=ia] if has_a else unum[W, 0.0]()
        else:
            acc = tb[unsafe_offset=ib] if has_b else unum[W, 0.0]()
        return acc
    if has_a:
        var da = ta[unsafe_offset=ia]
        if op == UO_MUL:
            acc = umul(da, bv)
        elif op == UO_DIV:
            acc = udiv(da, bv)
        elif op == UO_POW:
            acc = umul(da, umul(bv, upow(av, usub(bv, unum[W, 1.0]()))))
        else:  # UO_ADD, UO_SUB
            acc = da
    if has_b:
        var db = tb[unsafe_offset=ib]
        if op == UO_ADD:
            acc = uadd(acc, db)
        elif op == UO_SUB:
            acc = usub(acc, db)
        elif op == UO_MUL:
            acc = uadd(acc, umul(db, av))
        elif op == UO_DIV:
            acc = usub(acc, udiv(umul(db, y[unsafe_offset=e]), bv))
        else:  # UO_POW
            acc = uadd(acc, umul(db, umul(y[unsafe_offset=e], ulog(av))))
    return acc


@always_inline
def um_tangent[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                         scr: MutPointer[Scalar[W], MutAnyOrigin],
                                         tan: MutPointer[Scalar[W], MutAnyOrigin]):
    """THE FORWARD-MODE SWEEP (lane w730: the Jacobian's columns of a vector-valued program): the derivative of every
    scratch value along one direction of the unknowns. `scr` holds the values of a finished `um_forward`; `tan` S
    words of the caller's own, the inputs' tangents already in their scratch words (`um_jacobian_column` seeds them).
    One sweep costs about one forward evaluation whatever the output's length (the reverse sweep costs one per
    output word), so a Jacobian of m residuals in n unknowns takes n sweeps. The derivatives are the module
    docstring's table read forward: each partial the same seam operations as `um_backward`'s, two operands' terms
    added a first then b, sums in the value's own fold order. Columns are independent: several sweeps over one `scr`
    may run at once, each with its own `tan`."""
    um_tangent_span[W](plan, scr, tan, 0, um_header[W](plan, UH_NINST))


@always_inline
def um_tangent_span[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                              scr: MutPointer[Scalar[W], MutAnyOrigin],
                                              tan: MutPointer[Scalar[W], MutAnyOrigin], first: Int, count: Int):
    """`um_tangent` over the instructions first .. first + count - 1 (lane w749b: the whole sweep is the span of
    every instruction). The plan's two header words are read here, once a span (the sweep stores into `tan` alone)."""
    um_tangent_placed[W](plan, scr, tan, first, count, um_header[W](plan, UH_INST), um_header[W](plan, UH_CONST))


@always_inline
def um_tangent_placed[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                                scr: MutPointer[Scalar[W], MutAnyOrigin],
                                                tan: MutPointer[Scalar[W], MutAnyOrigin], first: Int, count: Int,
                                                at: Int, consts: Int):
    """`um_tangent_span`'s body for a caller that read the plan's UH_INST and UH_CONST words once itself, as
    `um_forward_placed` (usermodel/point.mojo, an instruction at a time). One body."""
    for s in range(first, first + count):  # the instructions, in order (sequential by nature: each reads earlier ones)
        var w = plan.unsafe_offset(at).unsafe_offset(s * UI_WORDS)
        var op = word_int(w[unsafe_offset=UI_OP])
        var rd = word_int(w[unsafe_offset=UI_DST])
        var ra = word_int(w[unsafe_offset=UI_A])
        var rb = word_int(w[unsafe_offset=UI_B])
        var y = um_ref_at[W](plan, scr, rd, consts)
        var dt = _tan_ref[W](tan, rd)
        var a = um_ref_at[W](plan, scr, ra, consts)
        var has_a = ra >= 0  # a constant operand has no tangent
        var ta = _tan_ref[W](tan, ra)  # read only when has_a
        var rows = word_int(w[unsafe_offset=UI_R])
        var cols = word_int(w[unsafe_offset=UI_C])
        var kk = word_int(w[unsafe_offset=UI_K])
        var sar = word_int(w[unsafe_offset=UI_SAR])
        var sac = word_int(w[unsafe_offset=UI_SAC])
        var sbr = word_int(w[unsafe_offset=UI_SBR])
        var sbc = word_int(w[unsafe_offset=UI_SBC])
        var f = w[unsafe_offset=UI_F]
        if um_is_binary(op):
            var b = um_ref_at[W](plan, scr, rb, consts)
            var has_b = rb >= 0
            var tb = _tan_ref[W](tan, rb)  # read only when has_b
            for i in range(rows):  # the result's rows
                for j in range(cols):  # the result's columns
                    var ia = i * sar + j * sac
                    var ib = i * sbr + j * sbc
                    dt[unsafe_offset=i * cols + j] = um_binary_tangent[W](op, a[unsafe_offset=ia], b[unsafe_offset=ib], y, i * cols + j, ta, ia, has_a, tb, ib,
                                                            has_b)
        elif um_is_unary(op):
            for i in range(rows):  # the result's rows
                for j in range(cols):  # the result's columns
                    var e = i * cols + j
                    var ia = i * sar + j * sac
                    if has_a and op != UO_DETACH:
                        dt[unsafe_offset=e] = umul(ta[unsafe_offset=ia], um_unary_slope(op, a[unsafe_offset=ia], y[unsafe_offset=e], f))
                    else:
                        dt[unsafe_offset=e] = unum[W, 0.0]()
        elif op == UO_REDUCE:
            for t in range(rows):  # the result's words
                dt[unsafe_offset=t] = _reduce_one[W](ta, t * sar, sac, kk) if has_a else unum[W, 0.0]()
        else:  # UO_MATMUL
            var b = um_ref_at[W](plan, scr, rb, consts)
            var has_b = rb >= 0
            var tb = _tan_ref[W](tan, rb)  # read only when has_b
            for i in range(rows):  # the result's rows
                for j in range(cols):  # the result's columns
                    var acc = unum[W, 0.0]()
                    if has_a:
                        acc = _dot_one[W](ta, i * sar, sac, b, j * sbc, sbr, kk)
                    if has_b:
                        acc = uadd(acc, _dot_one[W](a, i * sar, sac, tb, j * sbc, sbr, kk))
                    dt[unsafe_offset=i * cols + j] = acc


def um_jacobian_column[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                                 scr: MutPointer[Scalar[W], MutAnyOrigin],
                                                 tan: MutPointer[Scalar[W], MutAnyOrigin], k: Int,
                                                 dst: MutPointer[Scalar[W], MutAnyOrigin]):
    """d output / d x_k at the point `scr` was evaluated at (`um_outputs`): UH_OUTN words into dst. `tan` holds S
    words of this column's own; scr is only read."""
    var n_in = um_header[W](plan, UH_NIN)
    var at = 0
    for t in range(n_in):  # the program's inputs
        var n = um_header[W](plan, uh_in_size(t))
        var slot = um_header[W](plan, uh_in_slot(t))
        for e in range(n):  # the input's words: the k-th unknown's tangent is 1, every other 0
            tan[unsafe_offset=slot + e] = unum[W, 1.0]() if at + e == k else unum[W, 0.0]()
        at += n
    um_tangent[W](plan, scr, tan)
    var o = um_header[W](plan, UH_OUT)
    for e in range(um_header[W](plan, UH_OUTN)):  # the output's words
        dst[unsafe_offset=e] = tan[unsafe_offset=o + e] if o >= 0 else unum[W, 0.0]()


@always_inline
def um_jacobian_product(plan: UF32P, scr: UF32P, tan: UF32P, v: UF32P, dst: UF32P):
    """dst = (d output / d x) v at the point `scr` was evaluated at (`um_outputs`): UH_OUTN words, by one forward sweep
    along v (UH_D words). `tan` holds S words of the caller's own; scr is only read (lane w750: Newton-Krylov)."""
    um_load_inputs(plan, tan, v)  # the direction's words in the inputs' places
    um_tangent(plan, scr, tan)
    var o = um_header(plan, UH_OUT)
    for e in range(um_header(plan, UH_OUTN)):  # the output's words
        dst[unsafe_offset=e] = tan[unsafe_offset=o + e] if o >= 0 else Float32(0.0)


# ---------------------------------------------------------------- the Hessian's products (lane w730a)


@always_inline
def um_unary_curve[W: DType](op: Int, x: Scalar[W], y: Scalar[W], f: Scalar[W]) -> Scalar[W]:
    """d2y/dx2 of a unary operation at x (y its value): the derivative of `um_unary_slope`'s row.
        a ** F     (F (F - 1)) x^(F - 2)        exp     y                      log       -((1 / x)(1 / x))
        sqrt       -(0.5 (0.5 / y)) / x          sigmoid  (y (1 - y)) (1 - 2 y)  tanh      -2 y (1 - y y)
        softplus   s (1 - s), s = sigmoid(x)     sin      -y                     cos       -y
        1 / x      2 (y (y y))                   erf      -2 x slope             the rest  0"""
    if op == UO_POWF:
        var c = umul(f, usub(f, unum[W, 1.0]()))
        # a first power or a constant is straight everywhere, x = 0 included (where x^(F - 2) is infinite)
        return unum[W, 0.0]() if ueq(c, unum[W, 0.0]()) else umul(c, upow(x, usub(f, unum[W, 2.0]())))
    if op == UO_EXP:
        return y
    if op == UO_LOG:
        var r = udiv(unum[W, 1.0](), x)
        return uneg(umul(r, r))
    if op == UO_SQRT:
        return uneg(udiv(umul(unum[W, 0.5](), udiv(unum[W, 0.5](), y)), x))
    if op == UO_SIGMOID:
        return umul(umul(y, usub(unum[W, 1.0](), y)), usub(unum[W, 1.0](), umul(unum[W, 2.0](), y)))
    if op == UO_TANH:
        return umul(umul(unum[W, -2.0](), y), usub(unum[W, 1.0](), umul(y, y)))
    if op == UO_SOFTPLUS:
        var s = usigm(x)
        return umul(s, usub(unum[W, 1.0](), s))
    if op == UO_SIN or op == UO_COS:
        return uneg(y)
    if op == UO_RECIP:
        return umul(unum[W, 2.0](), umul(y, umul(y, y)))
    if op == UO_ERF:
        return umul(umul(unum[W, -2.0](), x), _erf_slope(x))  # (not `um_unary_slope`: one formula, not the table again)
    if op > UO_DETACH:  # (lane w1474)
        return more_curve(op, x, y)
    return unum[W, 0.0]()  # UO_SCALE, UO_ABS, UO_RELU, UO_COPY


@always_inline
def um_backward_tangent[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                                  scr: MutPointer[Scalar[W], MutAnyOrigin],
                                                  tan: MutPointer[Scalar[W], MutAnyOrigin],
                                                  dadj: MutPointer[Scalar[W], MutAnyOrigin]):
    """`um_backward` differentiated along one direction of the unknowns (forward over reverse): the tangents of every
    adjoint into `dadj` (S words, zero before the call). `scr` holds the values and the adjoints of a finished
    `um_value_grad`, `tan` the values' tangents of a finished `um_tangent`; both are only read."""
    var n_inst = um_header[W](plan, UH_NINST)
    var at = um_header[W](plan, UH_INST)
    # (lane w1351: the two header words read once a sweep, as `um_backward`; this sweep stores into `dadj` alone)
    var consts = um_header[W](plan, UH_CONST)
    var adj = scr.unsafe_offset(um_header[W](plan, UH_SLOTS))
    var s = n_inst - 1
    while s >= 0:  # the instructions in reverse order, as um_backward
        var w = plan.unsafe_offset(at).unsafe_offset(s * UI_WORDS)
        s -= 1
        var op = word_int(w[unsafe_offset=UI_OP])
        if op == UO_DETACH:
            continue
        var rd = word_int(w[unsafe_offset=UI_DST])
        var ra = word_int(w[unsafe_offset=UI_A])
        var rb = word_int(w[unsafe_offset=UI_B])
        var y = um_ref_at[W](plan, scr, rd, consts)
        var ty = _tan_ref[W](tan, rd)
        var dy_p = adj.unsafe_offset(rd)
        var ddy_p = _tan_ref[W](dadj, rd)
        var a = um_ref_at[W](plan, scr, ra, consts)
        var has_a = ra >= 0  # a constant operand has neither an adjoint nor a tangent
        var ta = _tan_ref[W](tan, ra)    # read only when has_a
        var da = _tan_ref[W](dadj, ra)   # read and written only when has_a
        var rows = word_int(w[unsafe_offset=UI_R])
        var cols = word_int(w[unsafe_offset=UI_C])
        var kk = word_int(w[unsafe_offset=UI_K])
        var sar = word_int(w[unsafe_offset=UI_SAR])
        var sac = word_int(w[unsafe_offset=UI_SAC])
        var sbr = word_int(w[unsafe_offset=UI_SBR])
        var sbc = word_int(w[unsafe_offset=UI_SBC])
        var f = w[unsafe_offset=UI_F]
        if um_is_binary(op):
            var b = um_ref_at[W](plan, scr, rb, consts)
            var has_b = rb >= 0
            var tb = _tan_ref[W](tan, rb)   # read only when has_b
            var db = _tan_ref[W](dadj, rb)  # read and written only when has_b
            for i in range(rows):  # the result's rows, ascending
                for j in range(cols):  # the result's columns, ascending
                    var e = i * cols + j
                    var ia = i * sar + j * sac
                    var ib = i * sbr + j * sbc
                    var av = a[unsafe_offset=ia]
                    var bv = b[unsafe_offset=ib]
                    var dy = dy_p[unsafe_offset=e]
                    var ddy = ddy_p[unsafe_offset=e]
                    var tav = ta[unsafe_offset=ia] if has_a else unum[W, 0.0]()
                    var tbv = tb[unsafe_offset=ib] if has_b else unum[W, 0.0]()
                    var ga = unum[W, 0.0]()
                    var gb = unum[W, 0.0]()
                    if op == UO_ADD:
                        ga = ddy
                        gb = ddy
                    elif op == UO_SUB:
                        ga = ddy
                        gb = uneg(ddy)
                    elif op == UO_MUL:
                        ga = uadd(umul(ddy, bv), umul(dy, tbv))
                        gb = uadd(umul(ddy, av), umul(dy, tav))
                    elif op == UO_DIV:
                        # the reverse sweep's da = dy / b and db = -(dy y) / b, each differentiated
                        var first = udiv(dy, bv)
                        ga = udiv(usub(ddy, umul(first, tbv)), bv)
                        var second = uneg(udiv(umul(dy, y[unsafe_offset=e]), bv))
                        gb = uneg(udiv(uadd(uadd(umul(ddy, y[unsafe_offset=e]), umul(dy, ty[unsafe_offset=e])), umul(second, tbv)), bv))
                    elif op == UO_POW:
                        # da = dy (b a^(b - 1)), db = dy (y log a); a constant exponent's log a (a <= 0) is not formed
                        var low = upow(av, usub(bv, unum[W, 1.0]()))
                        ga = umul(ddy, umul(bv, low))
                        var c = umul(bv, usub(bv, unum[W, 1.0]()))
                        if has_a and not ueq(c, unum[W, 0.0]()):
                            ga = uadd(ga, umul(dy, umul(c, umul(upow(av, usub(bv, unum[W, 2.0]())), tav))))
                        if has_b:
                            var lg = ulog(av)
                            ga = uadd(ga, umul(dy, umul(low, umul(uadd(unum[W, 1.0](), umul(bv, lg)), tbv))))
                            gb = uadd(umul(ddy, umul(y[unsafe_offset=e], lg)),
                                      umul(dy, uadd(umul(ty[unsafe_offset=e], lg), umul(y[unsafe_offset=e], udiv(tav, av)))))
                    elif op > UO_MATMUL:  # (lane w1474: as `um_backward`)
                        if op >= UO_PICK and more_chosen(op, av):
                            gb = ddy
                    else:  # UO_MIN, UO_MAX: the forward's pick (usermodel/words.mojo)
                        var take_a = ule(av, bv) if op == UO_MIN else uge(av, bv)
                        ga = ddy if take_a else unum[W, 0.0]()
                        gb = unum[W, 0.0]() if take_a else ddy
                    if has_a:
                        da[unsafe_offset=ia] = uadd(da[unsafe_offset=ia], ga)
                    if has_b:
                        db[unsafe_offset=ib] = uadd(db[unsafe_offset=ib], gb)
        elif um_is_unary(op):
            if not has_a:
                continue
            for i in range(rows):  # the result's rows, ascending
                for j in range(cols):  # the result's columns, ascending
                    var e = i * cols + j
                    var ia = i * sar + j * sac
                    var slope = um_unary_slope(op, a[unsafe_offset=ia], y[unsafe_offset=e], f)
                    var curve = um_unary_curve(op, a[unsafe_offset=ia], y[unsafe_offset=e], f)
                    da[unsafe_offset=ia] = uadd(da[unsafe_offset=ia], uadd(umul(ddy_p[unsafe_offset=e], slope), umul(dy_p[unsafe_offset=e], umul(curve, ta[unsafe_offset=ia]))))
        elif op == UO_REDUCE:
            if not has_a:
                continue
            for t in range(rows):  # the result's words, ascending
                var ddy = ddy_p[unsafe_offset=t]
                for k in range(kk):  # the summed words, ascending
                    var ia = t * sar + k * sac
                    da[unsafe_offset=ia] = uadd(da[unsafe_offset=ia], ddy)
        else:  # UO_MATMUL
            var b = um_ref_at[W](plan, scr, rb, consts)
            var has_b = rb >= 0
            var tb = _tan_ref[W](tan, rb)   # read only when has_b
            var db = _tan_ref[W](dadj, rb)  # read and written only when has_b
            for i in range(rows):  # the result's rows, ascending
                for j in range(cols):  # the result's columns, ascending
                    var dy = dy_p[unsafe_offset=i * cols + j]
                    var ddy = ddy_p[unsafe_offset=i * cols + j]
                    for k in range(kk):  # the inner dimension, ascending
                        var ia = i * sar + k * sac
                        var ib = k * sbr + j * sbc
                        if has_a:
                            var g = umul(ddy, b[unsafe_offset=ib])
                            if has_b:
                                g = uadd(g, umul(dy, tb[unsafe_offset=ib]))
                            da[unsafe_offset=ia] = uadd(da[unsafe_offset=ia], g)
                        if has_b:
                            var g = umul(ddy, a[unsafe_offset=ia])
                            if has_a:
                                g = uadd(g, umul(dy, ta[unsafe_offset=ia]))
                            db[unsafe_offset=ib] = uadd(db[unsafe_offset=ib], g)


@always_inline
def um_hessian_product[W: DType = DType.float32](plan: MutPointer[Scalar[W], MutAnyOrigin],
                                                 scr: MutPointer[Scalar[W], MutAnyOrigin],
                                                 work: MutPointer[Scalar[W], MutAnyOrigin],
                                                 v: MutPointer[Scalar[W], MutAnyOrigin],
                                                 hv: MutPointer[Scalar[W], MutAnyOrigin]):
    """hv = (the Hessian of the scalar output) v at the point of the last `um_value_grad` over `scr` (its values and
    adjoints, only read): one forward sweep of the values' tangents, one of the adjoints' (Pearlmutter's product), so
    about two evaluations of the gradient and exact but for rounding. `work`: 2 S words of the caller's."""
    var slots = um_header[W](plan, UH_SLOTS)
    var dadj = work.unsafe_offset(slots)
    var n_in = um_header[W](plan, UH_NIN)
    var at = 0
    for t in range(n_in):  # the program's inputs: the direction's words
        var n = um_header[W](plan, uh_in_size(t))
        var slot = um_header[W](plan, uh_in_slot(t))
        for e in range(n):  # the input's words
            work[unsafe_offset=slot + e] = v[unsafe_offset=at + e]
        at += n
    for e in range(slots):  # every adjoint's tangent starts at zero (the output's stays: its adjoint is the 1)
        dadj[unsafe_offset=e] = unum[W, 0.0]()
    if um_header[W](plan, UH_OUT) >= 0:
        um_tangent[W](plan, scr, work)
        um_backward_tangent[W](plan, scr, work, dadj)
    um_read_inputs[W](plan, dadj, hv)


@always_inline
def um_plan_words(plan: UF32P) -> Int:
    """The plan's whole word count: header, instructions and constants (the words a device column uploads)."""
    return um_header(plan, UH_CONST) + um_header(plan, UH_NCONST)
