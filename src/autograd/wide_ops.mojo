# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL BODIES OF THE FLOAT64 WIDTH OF A RULE'S ELEMENTWISE OPERATIONS (lane w1026, 2026-12-29;
~/mojolearn-evidence/w915a/needs.txt item 4; docs/plans/OPEN_WORK_0.9.2.md E0). One `@always_inline` body per code,
shared by HostExec and DeviceExec through sequence/dispatch.mojo, so the host column and every GPU run the same words.
Codes OP_WIDE_FIRST .. OP_WIDE_LAST (7810 .. 7829), OP_WIDE_MATMUL (7849), and since lane w1478 OP_WIDE_MORE_FIRST ..
OP_WIDE_MORE_LAST (7880 .. 7889: the sine, the cosine and the hyperbolic tangent). The driver and what a WIDE VALUE is are
autograd/wide.mojo.

A WIDE VALUE is a float64 a number held in the session's own float32 words, two a number: word 2 i its low 32 bits, word
2 i + 1 its high ones, which is how the bytes of a float64 array lie in memory, so a function's float64 answer IS a wide
value where it lies. The arithmetic is core/d64_words.mojo's (the binary64 unit on the host, NVIDIA and AMD, the same
correctly rounded words by integers on an Apple GPU: one result on every column), and every word written is canonical
(`dcanon`).

THE KERNELS (one thread a number, t; `count` numbers):
  p0, p1, p2 the operands   p5 the answer   i0, i1, i2: 1 for an operand of `count` numbers, 0 for one of ONE number,
  read by every thread (a constant)   i3, i4: a constant's two words, or i3 the comparison (0 eq, 1 gt, 2 lt, 3 ge, 4 le,
  5 ne, the session's own kinds)   i6 1: the second operand is the first's buffer (p1 unbound)   i7 1, 2: the third is
  the first's, the second's (p2 unbound)
  i5 1: the operands BROADCAST (`wide_at`): p11 holds, as int32 words, the number of axes, the answer's extents, then
  each operand's strides along them, 0 along an axis it is repeated on (autograd/wide.mojo makes it; at most eight axes)
Each thread reads at most three numbers and writes one; its one loop is over the axes, where the operands broadcast.

A wide word is never read by `ld` nor written by `st` (they flush a float32 that is subnormal, and half of a float64 often
looks like one): `wide_ld` and `wide_st` read and write bits (autograd/rankn.mojo `rn_word`,
autograd/session_ops_extra_ops.mojo `_sox_st_i`). State: none. Unsafe memory operations: `wide_move`'s two loads and two
stores of a word as it is (lane w1456: the statement of sequence/ops.mojo `op_copy`, the kernels' own way to move a word
without reading it as a number); none else of its own."""
from sequence.ops import FP, Args, ld, st
from autograd.rankn import rn_word
from autograd.ops import AG_FOLD_LEAF  # (lane w1457: the float32 folds' leaf length and fan-in, the float64 sum's too)
from autograd.session_ops_extra_ops import _sox_st_i
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, dadd, dsub, dmul, ddiv, dpow, dexp, dlog, dsqrt, dabs, dneg, dfloor, dcanon, disnan,
    dlt, dle, dgt, dge, deq, dfrom_f32, dto_f32,
)
from usermodel.arith import ucos, usin, utanh  # lane w1478: a float64 program's own sine, cosine and hyperbolic tangent

comptime OP_WIDE_FIRST = 7810
comptime OP_WIDE_LAST = 7829
comptime OP_WIDE_WIDEN = 7810    # a float32 number as the float64 of the same value (exact)
comptime OP_WIDE_NARROW = 7811   # the float32 nearest to a wide value: the one rounding of a wide chain
comptime OP_WIDE_CONST = 7812
comptime OP_WIDE_ADD = 7813
comptime OP_WIDE_SUB = 7814
comptime OP_WIDE_MUL = 7815
comptime OP_WIDE_DIV = 7816
comptime OP_WIDE_POW = 7817
comptime OP_WIDE_COMPARE = 7818
comptime OP_WIDE_EXP = 7819
comptime OP_WIDE_LOG = 7820
comptime OP_WIDE_SQRT = 7821
comptime OP_WIDE_ABS = 7822
comptime OP_WIDE_SIGN = 7823
comptime OP_WIDE_FLOOR = 7824
comptime OP_WIDE_WHERE = 7825
# lane w1453 (2027-01-02; ~/mojolearn-evidence/w1453/design.md section 2): THE ACCUMULATION OF TWO ADJOINTS THAT ARE WIDE
# VALUES. p1[t] += p0[t] as float64 numbers, the argument places of the tape's float32 accumulation (autograd/ops.mojo
# `op_ag_accumulate`: p0 the contribution, p1 the gradient), one thread a NUMBER. The tape launches it where a node marked
# wide takes a second contribution (autograd/tape.mojo `_accumulate_wide`); nothing else does.
comptime OP_WIDE_ACCUMULATE = 7826
# lane w1456 (2027-01-03; ~/mojolearn-evidence/w1456/design.md section 4): THE WIDE VALUES A RULE'S PROGRAM MOVES AND ADDS
# ALONG AN AXIS, for a derivative rule whose whole program is float64 (the gradient of a float64 call). The driver and what
# each is for: autograd/wide.mojo `_wide_layout`. A number is MOVED bit for bit (`wide_move`: no arithmetic, no canonical
# NaN, the two words as they are); a sum's terms are added in the fixed order of the note below (lane w1457), the same on
# every column.
#   OP_WIDE_TAKE   p0 the source, p5 the answer, p11 int32 words [axes, the answer's extents, a stride an axis, the
#                  offset]: number t of the answer is the source's number offset + sum of (t's coordinate k) stride k
#   OP_WIDE_JOIN   p0 then p1 (i6 1: p1 is p0's buffer, unbound) along one axis: i3 and i4 are how many numbers of each
#                  stand in one block of the answer
#   OP_WIDE_SUM    p0 the source, p5 the answer: i3 terms a sum, i4 numbers apart (the numbers behind the summed axis)
# lane w1457 (2027-01-03; the brief's item 0): THE SUM IS THE FLOAT32 SUMS' FOLD (autograd/ops.mojo GEOMETRY AFTER, v2),
# no longer one thread's chain over the whole axis. One launch of OP_WIDE_SUM is one LEVEL: the `terms` numbers along the
# summed axis are cut into runs of AG_FOLD_LEAF = 64 consecutive ones, and a thread adds ONE run ascending from +0.0 (the
# last run the shorter); the answer holds ceil(terms / 64) numbers along that axis. The driver (autograd/wide.mojo
# `_wide_layout`) launches levels until one number is left: leaf blocks in index order, each added in index order,
# then groups of 64 partials in group order: the order is a function of the extent alone, the same on the host column
# and every GPU, and no chain is longer than 64 terms. At most 64 terms is one launch, as the float32 fold's.
# BITS CHANGE against lane w1456's chain (first to last in one thread): a sum of more than 64 terms is added in the
# tree's order, and a sum starts from +0.0 (so the sum of -0.0 alone is +0.0, as the float32 sums answer).
comptime OP_WIDE_TAKE = 7827
comptime OP_WIDE_JOIN = 7828
comptime OP_WIDE_SUM = 7829
# lane w1478 (2027-01-02): THE SINE, THE COSINE AND THE HYPERBOLIC TANGENT OF WIDE VALUES, which a statement of a float64
# call holds (autograd/function_rule_state.mojo THE FLOAT64 WIDTH: before, such a statement had no rule in float64). The
# first range is full (7830 is another family's), so these stand in a second one, OP_WIDE_MORE_FIRST .. OP_WIDE_MORE_LAST
# (7880 .. 7889), which sequence/dispatch.mojo hands to `apply_wide` as it hands the first. One thread a number, p0 the
# operand, p5 the answer. THE FUNCTIONS ARE THE ONES A FLOAT64 PROGRAM'S EVALUATOR COMPUTES (usermodel/arith.mojo `usin`,
# `ucos`, `utanh` over the 64-bit word: core/special_elem_d64.mojo `sx_sincos`, core/tails64.mojo `tanh64` with its
# integer twin): no second body, the same words on every column, so a formula written again in float64 reads the
# numbers the function itself read. A code a compile-time parameter: no kernel chooses a formula at run time.
comptime OP_WIDE_MORE_FIRST = 7880
comptime OP_WIDE_MORE_LAST = 7889
comptime OP_WIDE_SIN = 7880
comptime OP_WIDE_COS = 7881
comptime OP_WIDE_TANH = 7882
# lane w1463 (audits w1457a, w1463a): THE MATRIX PRODUCT'S LAUNCH, a code of its own (the range above is full; 7849 stands
# alone in sequence/dispatch.mojo): a kernel does not choose between two float formulas by a run-time word (AGENTS.md part
# 6, Apple's shader compiler), and a sum's thread tests nothing for it.
#   OP_WIDE_MATMUL p0 the left operand (stacks x i1 rows, i3 terms), p1 the right one (stacks, i3 terms, i4 columns) (i6 1:
#                  the left's buffer, p1 unbound), p5 the answer (stacks x rows, ceil(terms / 64), columns): OP_WIDE_SUM's
#                  first level whose term k is the product left[row, k] right[stack, k, column]; what is left of the sum
#                  along the runs is OP_WIDE_SUM's own levels
comptime OP_WIDE_MATMUL = 7849

comptime _LOW_WORD = 4294967296  # 2^32
comptime _SIGN_WORD = 2147483648  # 2^31


@always_inline
def wide_signed(word: Int) -> Int:
    """32 bits given as 0 .. 2^32 - 1, as the int32 of the same bits."""
    if word >= _SIGN_WORD:
        return word - _LOW_WORD
    return word


@always_inline
def wide_ld(p: FP, i: Int) -> D64:
    """Wide value i of p: the float64 whose low 32 bits are word 2 i and whose high ones are word 2 i + 1."""
    var low = UInt64(rn_word(p, 2 * i) & (_LOW_WORD - 1))
    var high = UInt64(rn_word(p, 2 * i + 1) & (_LOW_WORD - 1))
    return (high << UInt64(32)) | low


@always_inline
def wide_st(p: FP, i: Int, v: D64):
    """Wide value i of p holds the float64 v, canonical."""
    var word = dcanon(v)
    _sox_st_i(p, 2 * i, wide_signed(Int(word & UInt64(_LOW_WORD - 1))))
    _sox_st_i(p, 2 * i + 1, wide_signed(Int(word >> UInt64(32))))


@always_inline
def wide_move(dst: FP, at: Int, src: FP, i: Int):
    """Number `at` of dst is number i of src, bit for bit: its two words loaded and stored as they are (sequence/ops.mojo
    `op_copy`'s statement, twice; never `ld` / `st`, which flush), so a copy changes no word, a NaN's included."""
    dst.unsafe_store(2 * at, src.unsafe_load(2 * i))
    dst.unsafe_store(2 * at + 1, src.unsafe_load(2 * i + 1))


@always_inline
def wide_taken(t: Int, a: Args) -> Int:
    """Which number of the source stands at place t of a taken answer (OP_WIDE_TAKE's descriptor, p11)."""
    var axes = rn_word(a.p11, 0)
    var rest = t
    var at = rn_word(a.p11, 1 + 2 * axes)
    for back in range(axes):  # small-loop(the tensor's axes, at most 8: the coordinate decode, the last axis first)
        var k = axes - 1 - back
        var extent = rn_word(a.p11, 1 + k)
        at += (rest % extent) * rn_word(a.p11, 1 + axes + k)
        rest = rest // extent
    return at


@always_inline
def wide_at(t: Int, a: Args, dense: Int, which: Int) -> Int:
    """Which number of operand `which` (0, 1, 2) thread t reads: its own where the operand holds as many as the answer
    (`dense` 1), the one there is (`dense` 0), or, where the operands broadcast, the one that stands at the answer's
    place t (module note, i5)."""
    if a.i5 == 0:
        return t * dense
    var axes = rn_word(a.p11, 0)
    var rest = t
    var at = 0
    for back in range(axes):  # small-loop(the tensor's axes, at most 8: the coordinate decode, the last axis first)
        var k = axes - 1 - back
        var extent = rn_word(a.p11, 1 + k)
        at += (rest % extent) * rn_word(a.p11, 1 + (which + 1) * axes + k)
        rest = rest // extent
    return at


@always_inline
def wide_second(t: Int, a: Args) -> D64:
    """The second operand's number at place t. (A branch, never a pointer select: autograd/ops.mojo `_ld_right`.)"""
    var at = wide_at(t, a, a.i1, 1)
    if a.i6 == 1:
        return wide_ld(a.p0, at)
    return wide_ld(a.p1, at)


@always_inline
def wide_third(t: Int, a: Args) -> D64:
    """The third operand's number at place t."""
    var at = wide_at(t, a, a.i2, 2)
    if a.i7 == 1:
        return wide_ld(a.p0, at)
    if a.i7 == 2:
        return wide_ld(a.p1, at)
    return wide_ld(a.p2, at)


@always_inline
def wide_truth(holds: Bool) -> D64:
    """1.0 or 0.0: what a comparison answers."""
    if holds:
        return D64_ONE
    return D64_ZERO


@always_inline
def wide_pow(x: D64, y: D64) -> D64:
    """x ** y; a negative x with a whole y is |x| ** y with the sign of an odd y, as the session's own power
    (core/elementwise_cells.mojo `identical_signed_pow`)."""
    var turned = dlt(x, D64_ZERO) and deq(dfloor(y), y)
    var base = x
    if turned:
        base = dneg(x)
    var made = dpow(base, y)  # (ONE site: an Apple kernel inlines the whole power at every one)
    if turned:
        var half = dmul(y, D64_HALF)
        if not deq(dfloor(half), half):
            return dneg(made)
    return made


@always_inline
def wide_compare(kind: Int, x: D64, y: D64) -> D64:
    """The session's comparisons (autograd/ops_api.mojo OPS_COMPARE's kinds), false for a NaN but `ne`."""
    if kind == 0:
        return wide_truth(deq(x, y))
    if kind == 1:
        return wide_truth(dgt(x, y))
    if kind == 2:
        return wide_truth(dlt(x, y))
    if kind == 3:
        return wide_truth(dge(x, y))
    if kind == 4:
        return wide_truth(dle(x, y))
    return wide_truth(not deq(x, y))


@always_inline
def wide_sign(x: D64) -> D64:
    """1, -1 or 0; a NaN itself (the session's own sign)."""
    if disnan(x):
        return x
    if dgt(x, D64_ZERO):
        return D64_ONE
    if dlt(x, D64_ZERO):
        return dneg(D64_ONE)
    return D64_ZERO


@always_inline
def apply_wide[OP: Int](t: Int, a: Args):
    comptime if OP == OP_WIDE_WIDEN:
        wide_st(a.p5, t, dfrom_f32(ld(a.p0, t)))
    elif OP == OP_WIDE_NARROW:
        st(a.p5, t, dto_f32(wide_ld(a.p0, t)))
    elif OP == OP_WIDE_CONST:
        _sox_st_i(a.p5, 2 * t, a.i3)
        _sox_st_i(a.p5, 2 * t + 1, a.i4)
    elif OP == OP_WIDE_WHERE:
        # (a where it is not 0, a NaN condition included, as the session's own where reads one)
        var chosen = wide_second(t, a)
        if deq(wide_ld(a.p0, wide_at(t, a, a.i0, 0)), D64_ZERO):
            chosen = wide_third(t, a)
        wide_st(a.p5, t, chosen)
    elif OP == OP_WIDE_ACCUMULATE:
        # (its own number read, then written, by this thread alone: the gradient first, as the float32 form adds)
        wide_st(a.p1, t, dadd(wide_ld(a.p1, t), wide_ld(a.p0, t)))
    elif OP == OP_WIDE_TAKE:
        wide_move(a.p5, t, a.p0, wide_taken(t, a))
    elif OP == OP_WIDE_JOIN:
        var period = a.i3 + a.i4
        var block = t // period
        var within = t - block * period
        if within < a.i3:
            wide_move(a.p5, t, a.p0, block * a.i3 + within)
        elif a.i6 == 1:  # (a branch, never a pointer select: `wide_second`)
            wide_move(a.p5, t, a.p0, block * a.i4 + within - a.i3)
        else:
            wide_move(a.p5, t, a.p1, block * a.i4 + within - a.i3)
    elif OP == OP_WIDE_SUM:
        # lane w1457: ONE LEVEL OF THE FOLD (the comment at OP_WIDE_SUM above). The source is (outer, terms, apart), the
        # answer (outer, groups, apart): thread t adds its group's at most AG_FOLD_LEAF terms ascending from +0.0.
        var apart = a.i4
        var terms = a.i3
        var groups = (terms + AG_FOLD_LEAF - 1) // AG_FOLD_LEAF
        var rest = t // apart
        var lo = (rest % groups) * AG_FOLD_LEAF
        var first = ((rest // groups) * terms + lo) * apart + (t - rest * apart)
        var total: D64 = D64_ZERO
        for j in range(min(AG_FOLD_LEAF, terms - lo)):  # small-loop(one leaf block or one group of partials: at most 64 terms, ascending)
            total = dadd(total, wide_ld(a.p0, first + j * apart))
        wide_st(a.p5, t, total)
    elif OP == OP_WIDE_MATMUL:
        # lane w1463 (audit w1457a): THE FOLD'S FIRST LEVEL WITH ITS TERMS MADE AS PRODUCTS (the comment at OP_WIDE_MATMUL
        # above). Thread t's term j is left[row, lo + j] * right[stack, lo + j, column], each product rounded once
        # (`dmul`: never fused with the sum), added ascending from +0.0 as every run of OP_WIDE_SUM
        var apart = a.i4
        var terms = a.i3
        var groups = (terms + AG_FOLD_LEAF - 1) // AG_FOLD_LEAF
        var rest = t // apart
        var lo = (rest % groups) * AG_FOLD_LEAF
        var row = rest // groups
        var left = row * terms + lo
        var right = ((row // a.i1) * terms + lo) * apart + (t - rest * apart)
        var total: D64 = D64_ZERO
        for j in range(min(AG_FOLD_LEAF, terms - lo)):  # small-loop(one leaf block: at most 64 products, ascending)
            var other: D64
            if a.i6 == 1:  # (a branch, never a pointer select: `wide_second`)
                other = wide_ld(a.p0, right + j * apart)
            else:
                other = wide_ld(a.p1, right + j * apart)
            total = dadd(total, dmul(wide_ld(a.p0, left + j), other))
        wide_st(a.p5, t, total)
    elif OP >= OP_WIDE_EXP and OP <= OP_WIDE_FLOOR:
        var x = wide_ld(a.p0, t)  # (one operand: as many numbers as the answer)
        comptime if OP == OP_WIDE_EXP:
            wide_st(a.p5, t, dexp(x))
        elif OP == OP_WIDE_LOG:
            wide_st(a.p5, t, dlog(x))
        elif OP == OP_WIDE_SQRT:
            wide_st(a.p5, t, dsqrt(x))
        elif OP == OP_WIDE_ABS:
            wide_st(a.p5, t, dabs(x))
        elif OP == OP_WIDE_SIGN:
            wide_st(a.p5, t, wide_sign(x))
        else:
            wide_st(a.p5, t, dfloor(x))
    elif OP >= OP_WIDE_SIN and OP <= OP_WIDE_TANH:
        # lane w1478: the second range (the comment at OP_WIDE_MORE_FIRST): one operand, as many numbers as the answer
        var x = wide_ld(a.p0, t)
        comptime if OP == OP_WIDE_SIN:
            wide_st(a.p5, t, usin[DType.uint64](x))
        elif OP == OP_WIDE_COS:
            wide_st(a.p5, t, ucos[DType.uint64](x))
        else:
            wide_st(a.p5, t, utanh[DType.uint64](x))
    elif OP >= OP_WIDE_ADD and OP <= OP_WIDE_COMPARE:
        var x = wide_ld(a.p0, wide_at(t, a, a.i0, 0))
        var y = wide_second(t, a)
        comptime if OP == OP_WIDE_ADD:
            wide_st(a.p5, t, dadd(x, y))
        elif OP == OP_WIDE_SUB:
            wide_st(a.p5, t, dsub(x, y))
        elif OP == OP_WIDE_MUL:
            wide_st(a.p5, t, dmul(x, y))
        elif OP == OP_WIDE_DIV:
            wide_st(a.p5, t, ddiv(x, y))
        elif OP == OP_WIDE_POW:
            wide_st(a.p5, t, wide_pow(x, y))
        else:
            wide_st(a.p5, t, wide_compare(a.i3, x, y))
