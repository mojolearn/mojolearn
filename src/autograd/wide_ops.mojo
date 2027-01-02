# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL BODIES OF THE FLOAT64 WIDTH OF A RULE'S ELEMENTWISE OPERATIONS (lane w1026, 2026-12-29;
~/mojolearn-evidence/w915a/needs.txt item 4; docs/plans/OPEN_WORK_0.9.2.md E0). One `@always_inline` body per code,
shared by HostExec and DeviceExec through sequence/dispatch.mojo, so the host column and every GPU run the same words.
Codes OP_WIDE_FIRST .. OP_WIDE_LAST (7810 .. 7829). The driver and what a WIDE VALUE is are autograd/wide.mojo.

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
autograd/session_ops_extra_ops.mojo `_sox_st_i`). State: none. Unsafe memory operations: none of its own."""
from sequence.ops import FP, Args, ld, st
from autograd.rankn import rn_word
from autograd.session_ops_extra_ops import _sox_st_i
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, dadd, dsub, dmul, ddiv, dpow, dexp, dlog, dsqrt, dabs, dneg, dfloor, dcanon, disnan,
    dlt, dle, dgt, dge, deq, dfrom_f32, dto_f32,
)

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
