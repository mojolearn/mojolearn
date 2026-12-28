# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL BODIES OF A TABLE OF DISTANCES' BACKWARD (lane w1026, 2026-12-29; ~/mojolearn-evidence/w918a/needs.txt item 2).
One `@always_inline` body per code, shared by HostExec and DeviceExec through sequence/dispatch.mojo, so the host column
and every GPU run the same words. Codes OP_PAJ_FIRST .. OP_PAJ_LAST (7790 .. 7809). The driver, the operands and the
derivation of each slope are autograd/pair_adjoint.mojo; the rule that asks for them is autograd/function_rules_metrics.mojo
`_apart_table`.

A TABLE holds one distance for each row i of x (m rows) and each row j of y (n rows), of d coordinates. With G the
gradient of the table, the gradient of coordinate f of row i is

    dx[i, f] = sum over j of G[i, j] s(x[i, f], y[j, f]; the pair's own number P[i, j]),

s the slope of the distance in its first point. EVERY DISTANCE HERE IS SYMMETRIC, D(x, y) = D(y, x), so the gradient of
y is the same sum with the points exchanged, G and P read by columns (`i2`, `i3`). So one body a metric serves both
sides, and nothing holds a number a pair AND a coordinate: the memory of a backward is the table's, m n.

THE ROW KERNELS (one thread a row and a coordinate, t = i d + f; `count` = rows d):
  p0 the own rows (rows, d)   p1 the other rows (i1, d)   p2 G   p3 P   p4 w (d)   p5 the answer (rows, d)
  i0 d   i1 the other side's rows   i2, i3: pair (i, j) is word i i2 + j i3 of G and P   i4 1: w is given
  i5 1: minkowski's p is below 1   f0 minkowski's p - 1   i6 (both families) 1: the other rows are the own ones' buffer
THE PAIR KERNELS (one thread a pair, t = i n + j; `count` = m n):
  p0 x (m, d)   p1 y (n, d)   p2 G   p4 w (d)   p5 the answer   i0 d   i1 n   i4 1: w is given   i5 1: the pair's number is
  taken of y's row (jensenshannon's mean)

THE ORDER OF EVERY SUM: ascending (j in a row kernel, f in a pair kernel) from +0, one rounding a term (`add`), the same
on every column. A thread folds the other side's rows (a row kernel) or the coordinates (a pair kernel), a count the
shapes give: no loop here runs to a value read from the data.
WORK: a row launch is rows d threads of i1 terms each, m n d terms in all: the work of the table's own forward, which
folds d terms in each of m n threads.

The words are the session's own (sequence/ops.mojo `ld`, `st`, `add`, `sub`, `mul`; autograd/ops.mojo `div`;
core/elementwise_cells.mojo `identical_abs`, `identical_signed_pow`; checks/numerics.mojo `identical_log`): each term is
what the session's operations made of the same numbers when the rule was a program of them, so only the order of the sums
differs from it. State: none. Unsafe memory operations: none (every read and write is `ld` or `st`)."""
from sequence.ops import Args, ld, st, add, sub, mul
from autograd.ops import div
from checks.numerics import ftz, identical_log
from core.elementwise_cells import identical_abs, identical_signed_pow

comptime OP_PAJ_FIRST = 7790
comptime OP_PAJ_LAST = 7809
# a side's gradient, one code a metric (never a run-time switch inside a fold)
comptime OP_PAJ_CITYBLOCK = 7790
comptime OP_PAJ_CHEBYSHEV = 7791
comptime OP_PAJ_MINKOWSKI = 7792
comptime OP_PAJ_CANBERRA = 7793
comptime OP_PAJ_BRAYCURTIS = 7794
comptime OP_PAJ_JENSENSHANNON = 7795
comptime OP_PAJ_CHI2 = 7796
# the terms of the weights' gradient, in the layout of a side's
comptime OP_PAJ_W_CITYBLOCK = 7797
comptime OP_PAJ_W_MINKOWSKI = 7798
comptime OP_PAJ_W_CANBERRA = 7799
comptime OP_PAJ_W_BRAYCURTIS = 7800
# one number a pair
comptime OP_PAJ_PAIR_GREATEST = 7801
comptime OP_PAJ_PAIR_WIDTH = 7802
comptime OP_PAJ_PAIR_MEAN = 7803


@always_inline
def paj_signed(t: Float32, v: Float32) -> Float32:
    """v where t is above 0, -v where it is below, +0 where it is 0, and a NaN t itself: v times the sign of t, with no
    product."""
    if t != t:
        return t
    if t > Float32(0):
        return v
    if t < Float32(0):
        return -v
    return Float32(0)


@always_inline
def paj_other(a: Args, i: Int) -> Float32:
    """Word i of the other rows: of p1, or of p0 where the rows are a table's with themselves (i6 1, p1 unbound: one buffer
    is never bound twice, and a branch reads it, never a pointer select: autograd/ops.mojo `_ld_right`)."""
    if a.i6 == 1:
        return ld(a.p0, i)
    return ld(a.p1, i)


@always_inline
def paj_counts(a: Args, w: Float32) -> Bool:
    """Coordinate of weight w counts for chebyshev's greatest: every one without weights, else those above 0."""
    return a.i4 == 0 or w > Float32(0)


@always_inline
def paj_term[OP: Int](x: Float32, z: Float32, g: Float32, q: Float32, w: Float32, a: Args) -> Float32:
    """One term of a row kernel's sum: x the own coordinate, z the other row's, g and q the pair's words of G and P, w the
    coordinate's weight (read by chebyshev alone). autograd/pair_adjoint.mojo THE SLOPES derives each."""
    var t = sub(x, z)
    comptime if OP == OP_PAJ_CITYBLOCK:
        return paj_signed(t, g)
    elif OP == OP_PAJ_W_CITYBLOCK:
        return mul(g, identical_abs(t))
    elif OP == OP_PAJ_CHEBYSHEV:
        # q the pair's greatest |T| among the coordinates that count (-1 where none does), g the table's gradient over how
        # many tie for it
        if paj_counts(a, w) and identical_abs(t) == q:
            return paj_signed(t, g)
        return Float32(0)
    elif OP == OP_PAJ_MINKOWSKI or OP == OP_PAJ_W_MINKOWSKI:
        # q the distance (1 where it is 0: two equal points, whose every sign is 0: the gradient there is 0)
        var size = identical_abs(t)
        if a.i5 != 0 and size == Float32(0):
            size = Float32(1)  # (the sign is 0 there: the power's infinity at 0 below p = 1 is never met)
        var ratio = div(size, q)
        var raised = identical_signed_pow(ratio, a.f0)
        comptime if OP == OP_PAJ_W_MINKOWSKI:
            return mul(g, mul(ratio, raised))
        else:
            return mul(paj_signed(t, g), raised)
    elif OP == OP_PAJ_CANBERRA or OP == OP_PAJ_W_CANBERRA:
        var both = add(identical_abs(x), identical_abs(z))
        if both == Float32(0):
            both = Float32(1)
        var term = div(identical_abs(t), both)
        comptime if OP == OP_PAJ_W_CANBERRA:
            return mul(g, term)
        else:
            return mul(div(g, both), sub(paj_signed(t, Float32(1)), paj_signed(x, term)))
    elif OP == OP_PAJ_BRAYCURTIS:
        # g the table's gradient over the pair's sum of |x + y|, q the distance
        return mul(g, sub(paj_signed(t, Float32(1)), paj_signed(add(x, z), q)))
    elif OP == OP_PAJ_W_BRAYCURTIS:
        return mul(g, sub(identical_abs(t), mul(q, identical_abs(add(x, z)))))
    elif OP == OP_PAJ_JENSENSHANNON:
        # x and z the rows over their sums, q the pair's mean of the own row's logarithms
        var middle = mul(add(x, z), Float32(0.5))
        return mul(g, sub(ftz(identical_log(div(x, middle))), q))
    else:
        # OP_PAJ_CHI2: (x - y)^2 / (x + y): r (2 - r), r = (x - y) / (x + y); 1 where both are 0
        var both = add(x, z)
        if both == Float32(0):
            return g
        var ratio = div(t, both)
        return mul(g, mul(ratio, sub(Float32(2), ratio)))


@always_inline
def paj_row[OP: Int](t: Int, a: Args):
    """Cell (i, f) of a side's gradient (or of the weights' terms): the sum over the other side's rows (module note)."""
    var d = a.i0
    var i = t // d
    var f = t - i * d
    var x = ld(a.p0, t)
    var w = Float32(1)
    comptime if OP == OP_PAJ_CHEBYSHEV:
        if a.i4 != 0:
            w = ld(a.p4, f)
    var first = i * a.i2
    var acc = Float32(0)
    for j in range(a.i1):  # the other side's rows, ascending: a count of the shapes
        var z = paj_other(a, j * d + f)
        var k = first + j * a.i3
        comptime if OP == OP_PAJ_CHEBYSHEV:
            # (the pair's two words lie together: the greatest, then the share)
            acc = add(acc, paj_term[OP](x, z, ld(a.p3, 2 * k + 1), ld(a.p3, 2 * k), w, a))
        elif (OP == OP_PAJ_MINKOWSKI or OP == OP_PAJ_W_MINKOWSKI or OP == OP_PAJ_BRAYCURTIS or OP == OP_PAJ_W_BRAYCURTIS
              or OP == OP_PAJ_JENSENSHANNON):
            acc = add(acc, paj_term[OP](x, z, ld(a.p2, k), ld(a.p3, k), w, a))
        else:
            acc = add(acc, paj_term[OP](x, z, ld(a.p2, k), Float32(0), w, a))
    st(a.p5, t, acc)


@always_inline
def paj_pair_greatest(t: Int, a: Args):
    """Words 2 t and 2 t + 1 of the answer: the greatest |x - y| of pair t among the coordinates that count (-1 where none
    does), and the pair's word of G over the number of coordinates that tie for it (0 where none counts or is a number):
    chebyshev's share, a tie's gradient in equal parts."""
    var d = a.i0
    var i = t // a.i1
    var j = t - i * a.i1
    var top = Float32(-1)
    var count = 0
    for f in range(d):  # the coordinates, ascending: a count of the shapes
        var size = identical_abs(sub(ld(a.p0, i * d + f), paj_other(a, j * d + f)))
        if a.i4 != 0:
            if not paj_counts(a, ld(a.p4, f)):
                size = Float32(-2)  # (never the greatest: every weight 0 leaves -1 and no share)
        if size > top:
            top = size
            count = 1
        elif size == top:
            count += 1
    var share = Float32(0)
    if count > 0:
        share = div(ld(a.p2, t), Float32(count))
    st(a.p5, 2 * t, top)
    st(a.p5, 2 * t + 1, share)


@always_inline
def paj_pair_width(t: Int, a: Args):
    """Word t of the answer: the (weighted) sum of |x + y| over the coordinates of pair t, braycurtis' divisor."""
    var d = a.i0
    var i = t // a.i1
    var j = t - i * a.i1
    var acc = Float32(0)
    for f in range(d):  # the coordinates, ascending: a count of the shapes
        var wide = identical_abs(add(ld(a.p0, i * d + f), paj_other(a, j * d + f)))
        if a.i4 != 0:
            wide = mul(wide, ld(a.p4, f))
        acc = add(acc, wide)
    st(a.p5, t, acc)


@always_inline
def paj_pair_mean(t: Int, a: Args):
    """Word t of the answer: sum over the coordinates of p log(p / m), m = (p + q) / 2, p the own row of pair t (x's, or
    y's for i5 = 1) and q the other: the mean of jensenshannon's logarithms under the own row."""
    var d = a.i0
    var i = t // a.i1
    var j = t - i * a.i1
    var acc = Float32(0)
    for f in range(d):  # the coordinates, ascending: a count of the shapes
        var x = ld(a.p0, i * d + f)
        var z = paj_other(a, j * d + f)
        var middle = mul(add(x, z), Float32(0.5))
        var own = x
        if a.i5 != 0:
            own = z
        acc = add(acc, mul(own, ftz(identical_log(div(own, middle)))))
    st(a.p5, t, acc)


@always_inline
def apply_pair_adjoint[OP: Int](t: Int, a: Args):
    comptime if OP == OP_PAJ_PAIR_GREATEST:
        paj_pair_greatest(t, a)
    elif OP == OP_PAJ_PAIR_WIDTH:
        paj_pair_width(t, a)
    elif OP == OP_PAJ_PAIR_MEAN:
        paj_pair_mean(t, a)
    elif OP >= OP_PAJ_CITYBLOCK and OP <= OP_PAJ_W_BRAYCURTIS:
        paj_row[OP](t, a)
