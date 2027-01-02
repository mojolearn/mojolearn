# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A VECTOR-VALUED USER MODEL, ONE OUTPUT WORD AT A TIME (lane w749b, 2026-12-23; AGENTS.md part 2 "a GPU request is
never silently served on the CPU"): the form of a plan (usermodel/words.mojo) in which ONE thread or host task
evaluates ONE word of the output, and that word's derivative along each unknown, from a scratch of its own. It is
what scipy.optimize's least_squares and curve_fit need of their residual program: the residuals are one per data
point, so the points are the independent units (optimize/lsq_point.mojo, optimize/lsq_device.mojo), where
usermodel/eval.mojo's `um_outputs` and `um_jacobian_column` walk every point in one thread.

WHEN A PLAN HAS THIS FORM (`um_point_plan`, on the host, once per call). With m the output's word count (UH_OUTN)
and D the unknowns' (UH_D), every instruction's value is one of two kinds:

  a POINT value   m words, word e belonging to output word e. A thread computes its own word only (one scratch word).
                  A value is a point value when it reads a point value, or when it holds more words than the unknowns
                  do (it is then data-shaped, and must hold exactly m).
  a WHOLE value   at most D words, read from the unknowns, the constants and other whole values only. Every thread
                  computes all of it (it is no larger than the unknowns: a transformed parameter vector, a scalar).

and the plan is refused this form (the caller keeps the one-thread evaluator and says where that ran) when
  * a value holds more than D words and not exactly m (it is data-shaped but not one word a residual);
  * a point value reads another point value at any word but its own (a transpose, a broadcast across points);
  * a sum (UO_REDUCE) or a matrix product (UO_MATMUL) reads a point value (it couples the residuals);
  * a whole value would read a point value (one word of the data chosen for every residual).
A sum or a product over a constant or the unknowns is a point value like any other: output word e reads row e of
the constant (a design matrix times the parameters is the usual one). With m = 1 every value is a whole value.

THE POINT PLAN is the plan's own words (header, inputs, instructions, constants: usermodel/words.mojo) with
  * every scratch reference moved to the COMPACT scratch of one thread: the inputs, then each instruction's value in
    program order, a whole value its words and a point value one word (UH_SLOTS is that count, T);
  * a point instruction's operation word raised by UP_POINT, and the strides of its point operands set to 0 (the
    thread's one word of that operand);
  * UP_OUT_POINT (the header's output-rows word): 1 when the output is a point value (the thread's word is its word
    0), 0 when it is a whole value or a constant (the thread's word is word e).
The constants are not moved: a thread reads row e of a constant through the instruction's own strides.

THE ARITHMETIC is usermodel/eval.mojo's, one body: a whole instruction is `um_forward_placed` / `um_tangent_placed` of
that one instruction; a point instruction calls the same element cells (`um_binary`, `um_unary`, `um_unary_slope`,
`um_binary_tangent`, the fold of `_reduce_one` and `_dot_one`) for its one word. So a point plan's word e and its
derivatives are bit for bit `um_outputs`' word e and `um_jacobian_column`'s, and a fault in a cell moves both.

The cells are over the word W of an evaluation (usermodel/eval.mojo THE WORD); `um_widen_plan` makes the point plan of binary64 words
of a point plan as it does of a plan: the words stay at their places.

No launch, no allocation, no Python in the cells: the caller owns the point plan's words and 2 T scratch words a
thread (values, then tangents).
"""
from core.width_words import unum
from usermodel.arith import word_int, int_word, uadd, umul
from usermodel.reach import um_operand_reach, um_value_at
from usermodel.eval import (
    um_header, um_ref, um_ref_at, um_binary, um_unary, um_unary_slope, um_binary_tangent, um_forward_placed,
    um_tangent_placed, _reduce_one, _dot_one,
)
from usermodel.words import (
    UH_SLOTS, UH_NINST, UH_NIN, uh_in_size, uh_in_slot, UH_INST, UH_CONST, UH_D, UH_OUT, UH_OUTN, UH_OUT_ROWS, UH_OUT_COLS,
    UI_OP, UI_DST, UI_A, UI_B, UI_R, UI_C, UI_K, UI_SAR, UI_SAC, UI_SBR, UI_SBC, UI_F, UI_WORDS, UO_DETACH, UO_REDUCE,
    UO_MATMUL, um_is_binary, um_is_unary,
)

#: added to a POINT instruction's operation word (every operation code is below it: usermodel/words.mojo UO_*)
comptime UP_POINT = 64
#: the point plan's header words that the whole-plan header gives to the output's shape
comptime UP_OUT_POINT = UH_OUT_ROWS  # 1: the output is a point value; 0: a whole value or a constant
comptime UP_M = UH_OUT_COLS          # m, the output's word count (UH_OUTN, kept beside the flag)

#: a value's kind in `um_point_plan`
comptime _KIND_WHOLE = 0  # an input or a whole value: every word in the thread's scratch
comptime _KIND_POINT = 1


struct UmPointPlan(Movable):
    """What `um_point_plan` answers: `ok` and the point plan's `words` (T = `scratch` compact value words a thread),
    or not `ok` and `why` in plain words (the words are then empty)."""

    var ok: Bool
    var why: String
    var words: List[Float32]
    var scratch: Int

    def __init__(out self):
        self.ok = False
        self.why = String("")
        self.words = List[Float32]()
        self.scratch = 0

    def take(mut self) -> List[Float32]:
        """The point plan's words, moved out by a swap with an empty list (this value stays destructible)."""
        var words = List[Float32]()
        swap(words, self.words)
        return words^


def _refuse(why: String) -> UmPointPlan:
    var p = UmPointPlan()
    p.why = why
    return p^


def um_point_plan(plan: List[Float32]) -> UmPointPlan:
    """The point plan of `plan` (module note), or why it has none. Host, once per call: one copy of the plan's words
    and three short lists over its values."""
    var m = word_int(plan[UH_OUTN])
    var d = word_int(plan[UH_D])
    var n_in = word_int(plan[UH_NIN])
    var n_inst = word_int(plan[UH_NINST])
    var at = word_int(plan[UH_INST])
    var refs = List[Int]()      # each value's first scratch word in the plan
    var kinds = List[Int]()     # _KIND_*
    var compact = List[Int]()   # its first word in a thread's compact scratch
    var sizes = List[Int]()     # its words in the plan, and whether a thread has them all (usermodel/reach.mojo)
    var whole = List[Bool]()
    var total = 0
    var words = plan.copy()
    for k in range(n_in):  # small-loop(over the program's inputs)
        refs.append(word_int(plan[uh_in_slot(k)]))
        sizes.append(word_int(plan[uh_in_size(k)]))
        whole.append(True)
        kinds.append(_KIND_WHOLE)
        compact.append(total)
        words[uh_in_slot(k)] = int_word(total)
        total += word_int(plan[uh_in_size(k)])
    for s in range(n_inst):  # small-loop(over the program's instructions, once per call)
        var w = at + s * UI_WORDS
        var op = word_int(plan[w + UI_OP])
        var rows = word_int(plan[w + UI_R])
        var cols = word_int(plan[w + UI_C])
        var size = rows if op == UO_REDUCE else rows * cols
        var two = um_is_binary(op) or op == UO_MATMUL
        var ia = -1
        var ib = -1
        var ra = word_int(plan[w + UI_A])
        var rb = word_int(plan[w + UI_B]) if two else -1
        if ra >= 0:
            ia = um_value_at(refs, sizes, whole, ra, um_operand_reach(plan, w, False))
            if ia < 0:
                return _refuse(String("an instruction reads inside a value"))
            words[w + UI_A] = int_word(compact[ia] + ra - refs[ia])  # (a slice of a whole value: its own first word)
        if rb >= 0:
            ib = um_value_at(refs, sizes, whole, rb, um_operand_reach(plan, w, True))
            if ib < 0:
                return _refuse(String("an instruction reads inside a value"))
            words[w + UI_B] = int_word(compact[ib] + rb - refs[ib])
        var a_point = ia >= 0 and kinds[ia] == _KIND_POINT
        var b_point = ib >= 0 and kinds[ib] == _KIND_POINT
        var point = m > 1 and (a_point or b_point or size > d)
        if not point and size > d:
            return _refuse(String("the program's one output word is computed from a value of ") + String(size)
                           + String(" words"))
        if point:
            if size != m:
                return _refuse(String("a value of ") + String(size) + String(" words is neither one word a residual (")
                               + String(m) + String(") nor within the unknowns' count (") + String(d) + String(")"))
            if (a_point or b_point) and not (um_is_binary(op) or um_is_unary(op)):
                return _refuse(String("a sum or a matrix product reads a value across the residuals"))
            # a point operand is read at the residual's own word only: element (i, j) at word i * cols + j
            if a_point and not ((rows == 1 or word_int(plan[w + UI_SAR]) == cols)
                                and (cols == 1 or word_int(plan[w + UI_SAC]) == 1)):
                return _refuse(String("a residual reads another residual's word of a value (a transpose or a "
                                      + "broadcast across the residuals)"))
            if b_point and not ((rows == 1 or word_int(plan[w + UI_SBR]) == cols)
                                and (cols == 1 or word_int(plan[w + UI_SBC]) == 1)):
                return _refuse(String("a residual reads another residual's word of a value (a transpose or a "
                                      + "broadcast across the residuals)"))
            if a_point:
                words[w + UI_SAR] = int_word(0)
                words[w + UI_SAC] = int_word(0)
            if b_point:
                words[w + UI_SBR] = int_word(0)
                words[w + UI_SBC] = int_word(0)
            words[w + UI_OP] = int_word(op + UP_POINT)
        refs.append(word_int(plan[w + UI_DST]))
        sizes.append(size)
        whole.append(not point)
        kinds.append(_KIND_POINT if point else _KIND_WHOLE)
        compact.append(total)
        words[w + UI_DST] = int_word(total)
        total += 1 if point else size
    var out_ref = word_int(plan[UH_OUT])
    var out_point = 0
    if out_ref >= 0:
        var io = um_value_at(refs, sizes, whole, out_ref, m)
        if io < 0:
            return _refuse(String("the output is read inside a value"))
        words[UH_OUT] = int_word(compact[io] + out_ref - refs[io])
        out_point = 1 if kinds[io] == _KIND_POINT else 0
    words[UH_SLOTS] = int_word(max(total, 1))
    words[UP_OUT_POINT] = int_word(out_point)
    words[UP_M] = int_word(m)
    var p = UmPointPlan()
    p.ok = True
    p.scratch = max(total, 1)
    p.words = words^
    return p^


@always_inline
def um_point_load[W: DType, //](pp: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                                x: MutPointer[Scalar[W], MutAnyOrigin]):
    """The unknowns x (UH_D words) into a thread's compact scratch (the inputs come first, in program order)."""
    for e in range(um_header[W](pp, UH_D)):  # the unknowns' words
        scr[unsafe_offset=e] = x[unsafe_offset=e]


@always_inline
def um_point_forward[W: DType, //](pp: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin], e: Int) -> Scalar[W]:
    """Output word e of the point plan `pp` at the unknowns already in `scr` (`um_point_load`): every whole value in
    full and word e of every point value, in program order; the thread's T value words are left for
    `um_point_tangent`. The header words the references are placed by are read once (audit w1374; `um_ref_at`)."""
    var n_inst = um_header[W](pp, UH_NINST)
    var at = um_header[W](pp, UH_INST)
    var consts = um_header[W](pp, UH_CONST)
    for s in range(n_inst):  # the program's instructions, in order (sequential by nature: each reads earlier ones)
        var w = pp.unsafe_offset(at).unsafe_offset(s * UI_WORDS)
        var code = word_int(w[unsafe_offset=UI_OP])
        if code < UP_POINT:
            um_forward_placed[W](pp, scr, s, 1, at, consts)
            continue
        var op = code - UP_POINT
        var dst = scr.unsafe_offset(word_int(w[unsafe_offset=UI_DST]))
        var a = um_ref_at[W](pp, scr, word_int(w[unsafe_offset=UI_A]), consts)
        var cols = word_int(w[unsafe_offset=UI_C])
        var kk = word_int(w[unsafe_offset=UI_K])
        var sar = word_int(w[unsafe_offset=UI_SAR])
        var sac = word_int(w[unsafe_offset=UI_SAC])
        if op == UO_REDUCE:  # its result is a vector of words: no row and column of e (and no division by cols)
            dst[unsafe_offset=0] = _reduce_one[W](a, e * sar, sac, kk)
            continue
        var i = e // cols
        var j = e - i * cols
        if um_is_binary(op):
            var b = um_ref_at[W](pp, scr, word_int(w[unsafe_offset=UI_B]), consts)
            dst[unsafe_offset=0] = um_binary(op, a[unsafe_offset=i * sar + j * sac], b[unsafe_offset=i * word_int(w[unsafe_offset=UI_SBR]) + j * word_int(w[unsafe_offset=UI_SBC])])
        elif um_is_unary(op):
            dst[unsafe_offset=0] = um_unary(op, a[unsafe_offset=i * sar + j * sac], w[unsafe_offset=UI_F])
        else:  # UO_MATMUL
            var b = um_ref_at[W](pp, scr, word_int(w[unsafe_offset=UI_B]), consts)
            dst[unsafe_offset=0] = _dot_one[W](a, i * sar, sac, b, j * word_int(w[unsafe_offset=UI_SBC]), word_int(w[unsafe_offset=UI_SBR]), kk)
    return um_point_word(pp, scr, e)


@always_inline
def um_point_word[W: DType, //](pp: MutPointer[Scalar[W], MutAnyOrigin], vals: MutPointer[Scalar[W], MutAnyOrigin], e: Int) -> Scalar[W]:
    """Word e of the output among a thread's values (or tangents, which have the values' layout): a point value's one
    word, else word e of the whole value or the constant."""
    var o = um_header[W](pp, UH_OUT)
    if um_header[W](pp, UP_OUT_POINT) != 0:
        return vals[unsafe_offset=o]
    return um_ref[W](pp, vals, o)[unsafe_offset=e]


@always_inline
def um_point_tangent[W: DType, //](pp: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                                   tan: MutPointer[Scalar[W], MutAnyOrigin], e: Int, k: Int) -> Scalar[W]:
    """d (output word e) / d x_k at the point `um_point_forward` left in `scr`; `tan` the thread's T tangent words.
    One forward-mode sweep: the k-th unknown's tangent 1, every other 0, then each instruction's tangent by
    usermodel/eval.mojo's cells (a whole value's by `um_tangent_placed`)."""
    for t in range(um_header[W](pp, UH_D)):  # the unknowns' tangents
        tan[unsafe_offset=t] = unum[W, 1.0]() if t == k else unum[W, 0.0]()
    var n_inst = um_header[W](pp, UH_NINST)
    var at = um_header[W](pp, UH_INST)
    var consts = um_header[W](pp, UH_CONST)  # (once a sweep, as `um_point_forward`)
    for s in range(n_inst):  # the program's instructions, in order (sequential by nature: each reads earlier ones)
        var w = pp.unsafe_offset(at).unsafe_offset(s * UI_WORDS)
        var code = word_int(w[unsafe_offset=UI_OP])
        if code < UP_POINT:
            um_tangent_placed[W](pp, scr, tan, s, 1, at, consts)
            continue
        var op = code - UP_POINT
        var rd = word_int(w[unsafe_offset=UI_DST])
        var ra = word_int(w[unsafe_offset=UI_A])
        var y = scr.unsafe_offset(rd)
        var a = um_ref_at[W](pp, scr, ra, consts)
        var has_a = ra >= 0  # a constant operand has no tangent
        var ta = tan.unsafe_offset(ra)    # read only when has_a
        var cols = word_int(w[unsafe_offset=UI_C])
        var kk = word_int(w[unsafe_offset=UI_K])
        var sar = word_int(w[unsafe_offset=UI_SAR])
        var sac = word_int(w[unsafe_offset=UI_SAC])
        if op == UO_REDUCE:  # its result is a vector of words: no row and column of e (and no division by cols)
            tan[unsafe_offset=rd] = _reduce_one[W](ta, e * sar, sac, kk) if has_a else unum[W, 0.0]()
            continue
        var i = e // cols
        var j = e - i * cols
        if um_is_binary(op):
            var rb = word_int(w[unsafe_offset=UI_B])
            var b = um_ref_at[W](pp, scr, rb, consts)
            var ia = i * sar + j * sac
            var ib = i * word_int(w[unsafe_offset=UI_SBR]) + j * word_int(w[unsafe_offset=UI_SBC])
            tan[unsafe_offset=rd] = um_binary_tangent[W](op, a[unsafe_offset=ia], b[unsafe_offset=ib], y, 0, ta, ia, has_a, tan.unsafe_offset(rb), ib, rb >= 0)
        elif um_is_unary(op):
            var ia = i * sar + j * sac
            if has_a and op != UO_DETACH:
                tan[unsafe_offset=rd] = umul(ta[unsafe_offset=ia], um_unary_slope(op, a[unsafe_offset=ia], y[unsafe_offset=0], w[unsafe_offset=UI_F]))
            else:
                tan[unsafe_offset=rd] = unum[W, 0.0]()
        else:  # UO_MATMUL
            var rb = word_int(w[unsafe_offset=UI_B])
            var b = um_ref_at[W](pp, scr, rb, consts)
            var sbr = word_int(w[unsafe_offset=UI_SBR])
            var sbc = word_int(w[unsafe_offset=UI_SBC])
            var acc = unum[W, 0.0]()
            if has_a:
                acc = _dot_one[W](ta, i * sar, sac, b, j * sbc, sbr, kk)
            if rb >= 0:
                acc = uadd(acc, _dot_one[W](a, i * sar, sac, tan.unsafe_offset(rb), j * sbc, sbr, kk))
            tan[unsafe_offset=rd] = acc
    if um_header[W](pp, UH_OUT) < 0:
        return unum[W, 0.0]()  # a constant output has no derivative
    return um_point_word(pp, tan, e)
