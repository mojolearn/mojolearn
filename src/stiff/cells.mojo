# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS OF A SPREAD INTEGRATION'S VECTORS, SYSTEMS AND NORMS (lane S11): one item each (stiff/column.mojo `StiffCell`), the one body of
both columns. The steps' own cells are stiff/step_cells.mojo's. A vector of `m` = B n numbers holds B states of n components one after
another; k vectors side by side are k states' worth.

ARITHMETIC: the pinned float32 operations of core/pinned_scalar.mojo, in one order written here; the iteration matrix' numbers and the two ends
of a factorization's solve are float64 words. Where a sum runs over many items (a norm) it is cut in runs of STIFF_RUN, each
ascending, and the runs' sums are added ascending: the cut depends on n alone, so every column adds in one order.

No launch, no allocation, no state."""
from core.d64_words import D64, dfrom_f32, dmul, dneg, dsub
from operators.cells import operator_program_cell
from operators.steps import ST_MEET, ST_STAGE, ST_TERMS
from core.pinned_scalar import pk_a, pk_abs, pk_fma, pk_m, pk_max, pk_q, pk_s
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell
from usermodel.eval import um_ref
from usermodel.stages import UM_RUN
from usermodel.tangent_element import um_tangent_element, um_tangent_terms

#: the terms of a norm that one item adds
comptime STIFF_RUN = 1024


@always_inline
def stiff_runs(n: Int) -> Int:
    return (n + STIFF_RUN - 1) // STIFF_RUN


# ---------------------------------------------------------------- vectors


struct Zero(StiffCell):
    """a = 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = Float32(0)


struct Copied(StiffCell):
    """a = s0 b (s0 1 or -1: exact)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = b[unsafe_offset=u]
        a[unsafe_offset=u] = v if g.s0 > Float32(0) else -v


struct Stretched(StiffCell):
    """a = s0 b."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_m(g.s0, b[unsafe_offset=u])


struct Added(StiffCell):
    """a = b + c."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_a(b[unsafe_offset=u], c[unsafe_offset=u])


struct Moved(StiffCell):
    """a = b + s0 c."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_fma(g.s0, c[unsafe_offset=u], b[unsafe_offset=u])


struct Combined(StiffCell):
    """a = sum_k c[k] b[row k], k < i0 ascending, the rows `n` words apart."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var acc = Float32(0)
        for k in range(g.i0):
            acc = pk_fma(c[unsafe_offset=k], b[unsafe_offset=k * g.n + u], acc)
        a[unsafe_offset=u] = acc


struct Times(StiffCell):
    """a = b c, or with i0 a = b / c, c one vector of `n` numbers that every vector of b has."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var s = c[unsafe_offset=u % g.n]
        a[unsafe_offset=u] = pk_q(b[unsafe_offset=u], s) if g.i0 != 0 else pk_m(b[unsafe_offset=u], s)


struct Scaled(StiffCell):
    """a = atol + rtol |y|, y the larger of |b| and, with i0, |c|; d the n absolute tolerances, s0 rtol."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var y = pk_abs(b[unsafe_offset=u])
        if g.i0 != 0:
            y = pk_max(y, pk_abs(c[unsafe_offset=u]))
        a[unsafe_offset=u] = pk_fma(y, g.s0, d[unsafe_offset=u % g.n])


struct NormPart(StiffCell):
    """Run u mod i0 of state u / i0: the sum of (s0 b / c)^2 over its at most STIFF_RUN components of n, into a. c: the scale of the states, m =
    i1 numbers, which a longer b (a method's stages) has again and again."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var state = u // g.i0
        var first = (u - state * g.i0) * STIFF_RUN
        var at = state * g.n
        var acc = Float32(0)
        for i in range(first, min(first + STIFF_RUN, g.n)):
            var v = pk_q(pk_m(g.s0, b[unsafe_offset=at + i]), c[unsafe_offset=(at + i) % g.i1])
            acc = pk_fma(v, v, acc)
        a[unsafe_offset=u] = acc


struct NormFold(StiffCell):
    """State u's sum of its i0 runs at b, into a."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var acc = Float32(0)
        for k in range(g.i0):
            acc = pk_a(acc, b[unsafe_offset=u * g.i0 + k])
        a[unsafe_offset=u] = acc


# ---------------------------------------------------------------- a saved program over k states (stiff/program.mojo)


struct LoadPoint(StiffCell):
    """The time and the state of evaluation u / (1 + n) into its first words, `i0` an evaluation: c the times, one for every i1 evaluations;
    b the states, i2 of them, which a later evaluation has again."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // (1 + g.n)
        var i = u - v * (1 + g.n)
        a[unsafe_offset=v * g.i0 + i] = c[unsafe_offset=v // g.i1] if i == 0 else b[unsafe_offset=(v % g.i2) * g.n + i - 1]


struct LoadShared(StiffCell):
    """The n numbers b into words i1 .. of every evaluation."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var i = u - v * g.n
        a[unsafe_offset=v * g.i0 + g.i1 + i] = b[unsafe_offset=i]


struct LoadEach(StiffCell):
    """Vector v of b, n numbers, into words i1 .. of evaluation v."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        a[unsafe_offset=v * g.i0 + g.i1 + u - v * g.n] = b[unsafe_offset=u]


struct LoadSeed(StiffCell):
    """The tangent of evaluation v in args' n numbers, words i1 ..: 1 for number v / i3 - i2 (i3 states a derivative), else 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var j = u - v * g.n
        a[unsafe_offset=v * g.i0 + g.i1 + j] = Float32(1) if v // g.i3 - g.i2 == j else Float32(0)


struct StartSlopes(StiffCell):
    """The derivatives of the i0 starts behind them, a derivative after a derivative, each i0 vectors of n numbers: in y0's own numbers the
    identity (i1 not 0), else 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        a[unsafe_offset=u] = Float32(1) if g.i1 != 0 and u - v * g.n == v // g.i0 else Float32(0)


struct LoadGroup(StiffCell):
    """The tangent of evaluation v: 1 for the components of group i2 + v / i3 (p: each component's group), into words i1 .."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var i = u - v * g.n
        var own = Int(p[unsafe_offset=i]) == g.i2 + v // g.i3
        a[unsafe_offset=v * g.i0 + g.i1 + i] = Float32(1) if own else Float32(0)


struct ProgramPart[KIND: Int, TANGENT: Bool](StiffCell):
    """Unit u mod n of one launch (usermodel/stages.mojo) of evaluation v = u / n: a where the launch writes, i1 words an evaluation; b the
    evaluations' values, or for ST_MEET the sums of the launch before, i2 words an evaluation; d the plan; i3 the first instruction, i4 how many
    (or the runs of a sum), i5 a sum's terms. TANGENT: c the tangents, i0 words an evaluation, whose values are those of point v mod i6."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var i = u - v * g.n
        comptime if Self.TANGENT and Self.KIND != ST_MEET:
            var values = b.unsafe_offset((v % g.i6) * g.i2)
            var tangents = c.unsafe_offset(v * g.i0)
            comptime if Self.KIND == ST_STAGE:
                for s in range(g.i3, g.i3 + g.i4):  # the stage's instructions: each reads this item's own elements of the ones before
                    um_tangent_element(d, values, tangents, s, i)
            else:
                var x = i // g.i4
                var first = (i - x * g.i4) * UM_RUN
                a[unsafe_offset=v * g.i1 + i] = um_tangent_terms(d, values, tangents, g.i3, x, first, min(UM_RUN, g.i5 - first))
        else:
            operator_program_cell[Self.KIND](a.unsafe_offset(v * g.i1), b.unsafe_offset(v * g.i2), d, g.i3, g.i4, g.i5, i)


struct Answer[ADD: Bool](StiffCell):
    """a = s0 times numbers i2 .. i2 + n - 1 of each evaluation's answer, or with ADD a = s1 a + s0 times them: b the evaluations, d the plan, i1
    the answer's reference (a constant one stands in the plan)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var x = um_ref(d, b.unsafe_offset(v * g.i0), g.i1)[unsafe_offset=g.i2 + u - v * g.n]
        comptime if Self.ADD:
            a[unsafe_offset=u] = pk_fma(g.s0, x, pk_m(g.s1, a[unsafe_offset=u]))
        else:
            a[unsafe_offset=u] = pk_m(g.s0, x)


struct AnswerTangent[ADD: Bool](StiffCell):
    """`Answer` of the tangents c: a constant answer's are 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var x = Float32(0)
        if g.i1 >= 0:
            var v = u // g.n
            x = c[unsafe_offset=v * g.i0 + g.i1 + u - v * g.n]
        comptime if Self.ADD:
            a[unsafe_offset=u] = pk_fma(g.s0, x, pk_m(g.s1, a[unsafe_offset=u]))
        else:
            a[unsafe_offset=u] = pk_m(g.s0, x)


struct TangentsGained(StiffCell):
    """Number u = s n + i of a gains s0 times the sum over the i3 derivatives j, ascending, of number i2 + i of the answer's tangent of evaluation
    j i4 + s: c the tangents, i0 words an evaluation, i1 the answer's reference (a constant answer's are 0). i4: the states."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        if g.i1 < 0:
            return
        var s = u // g.n
        var at = g.i1 + g.i2 + u - s * g.n
        var acc = Float32(0)
        for j in range(g.i3):
            acc = pk_a(acc, c[unsafe_offset=(j * g.i4 + s) * g.i0 + at])
        a[unsafe_offset=u] = pk_fma(g.s0, acc, a[unsafe_offset=u])


# ---------------------------------------------------------------- the Jacobian in its places, and the iteration matrix


struct JacobianLinear(StiffCell):
    """Entry e = u mod n of state u / n: s0 times the linear part's number there, b."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_m(g.s0, b[unsafe_offset=u % g.n])


struct JacobianGathered(StiffCell):
    """Entry e = u mod n of state s = u / n gains s0 times the program's own derivative: in row p[e] of the tangent of q[e]'s group (-1: the
    program does not reach the entry), where that is one of the i3 groups from i2 on. c the tangents, i0 words each, a state after a state (i4 of them)
    within a group; i1 the answer's reference."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var s = u // g.n
        var x = u - s * g.n
        var group = Int(q[unsafe_offset=x]) - g.i2
        if group < 0 or group >= g.i3 or g.i1 < 0:
            return
        var found = c[unsafe_offset=(group * g.i4 + s) * g.i0 + g.i1 + Int(p[unsafe_offset=x])]
        a[unsafe_offset=u] = pk_fma(g.s0, found, a[unsafe_offset=u])


struct MatrixNumber(StiffCell):
    """Entry u of the iteration matrix as a float64 word: with e = p[u], the entry of the states' Jacobians b (n of them a state) and e mod n
    that of M, c: for q[u] 0 or 3, s0 M - s1 J; for 1, s2 M; for 2, -s2 M (the two off-diagonal blocks of a complex system). i0 not 0: J counts
    in the algebraic variables' columns alone, whose entries are kind 3 (stiff/start.mojo THE SYSTEM OF A START)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var at = Int(p[unsafe_offset=u])
        var mass = dfrom_f32(c[unsafe_offset=at % g.n])
        var kind = Int(q[unsafe_offset=u])
        var made: D64
        if kind == 0 or kind == 3:
            made = dmul(dfrom_f32(g.s0), mass)
            if kind == 3 or g.i0 == 0:
                made = dsub(made, dmul(dfrom_f32(g.s1), dfrom_f32(b[unsafe_offset=at])))
        else:
            made = dmul(dfrom_f32(g.s2), mass)
            if kind == 2:
                made = dneg(made)
        w[unsafe_offset=u] = made


struct Diagonals(StiffCell):
    """The diagonals of M and J at a and a + i0 (m = i0 of them each): p the place of each of the n rows' diagonal entry (-1: none), b the i2
    points' Jacobians (i1 entries each; state s has that of point s mod i2), c M's entries."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var s = u // g.n
        var at = Int(p[unsafe_offset=u - s * g.n])
        a[unsafe_offset=u] = c[unsafe_offset=at] if at >= 0 else Float32(0)
        a[unsafe_offset=g.i0 + u] = b[unsafe_offset=(s % g.i2) * g.i1 + at] if at >= 0 else Float32(0)


struct SystemRow(StiffCell):
    """Row u of the scaled iteration matrix times a vector: (s0 M x - s1 J x + its other half) / the scale e (n numbers), b = M x, c = J x. i0 > 0: a
    complex system as the real one of twice the order, [[P, s2 M], [-s2 M, P]], i0 the first half's length."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = pk_fma(g.s0, b[unsafe_offset=u], -pk_m(g.s1, c[unsafe_offset=u]))
        if g.i0 > 0:
            if u < g.i0:
                v = pk_fma(g.s2, b[unsafe_offset=u + g.i0], v)
            else:
                v = pk_fma(-g.s2, b[unsafe_offset=u - g.i0], v)
        a[unsafe_offset=u] = pk_q(v, e[unsafe_offset=u % g.n])


struct DiagonalSolve(StiffCell):
    """The inverse of that matrix' diagonal (c: M's and, i1 numbers on, J's) times b: with i0 that of the 2 x 2 block [[x, z], [-z, x]], x = s0 M -
    s1 J, z = s2 M. A diagonal of 0 leaves the number as it is. (The scale cancels.) i2 > 0: J counts at the algebraic variables alone (e: 1
    there, i2 of them)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var r = u - g.i0 if g.i0 > 0 and u >= g.i0 else u
        var mass = c[unsafe_offset=r]
        var x = pk_fma(g.s0, mass, -pk_m(g.s1, c[unsafe_offset=g.i1 + r]))
        if g.i2 > 0 and e[unsafe_offset=r % g.i2] == Float32(0):
            x = pk_m(g.s0, mass)
        var own = b[unsafe_offset=u]
        if g.i0 == 0:
            a[unsafe_offset=u] = pk_q(own, x) if x != Float32(0) else own
            return
        var z = pk_m(g.s2, mass)
        var size = pk_fma(x, x, pk_m(z, z))
        if size == Float32(0):
            a[unsafe_offset=u] = own
            return
        if u < g.i0:
            a[unsafe_offset=u] = pk_q(pk_fma(x, own, -pk_m(z, b[unsafe_offset=u + g.i0])), size)
        else:
            a[unsafe_offset=u] = pk_q(pk_fma(x, own, pk_m(z, b[unsafe_offset=u - g.i0])), size)


# ---------------------------------------------------------------- the answer


struct RowsOut(StiffCell):
    """The i0 rows of m = B n numbers at b as columns i1 .. of the answer a, (B, n, i2): SciPy's order, a row a component."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var m = g.i3
        var row = u // m
        a[unsafe_offset=(u - row * m) * g.i2 + g.i1 + row] = b[unsafe_offset=u]


struct SlopesOut(StiffCell):
    """Rows of i3 (1 + i0) vectors of n numbers, i3 states and then their derivatives in i0 numbers, all the states' a derivative, as columns i1 ..
    of i2: the states' into a, (i3, n, i2), the derivatives' into e, (i3, n, i0, i2)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var wide = (1 + g.i0) * g.i3 * g.n
        var row = u // wide
        var at = u - row * wide
        var v = at // g.n
        var k = v // g.i3
        var x = (v - k * g.i3) * g.n + at - v * g.n  # the component among all the states'
        if k == 0:
            a[unsafe_offset=x * g.i2 + g.i1 + row] = b[unsafe_offset=u]
        else:
            e[unsafe_offset=(x * g.i0 + k - 1) * g.i2 + g.i1 + row] = b[unsafe_offset=u]


struct SlopesIn(StiffCell):
    """The columns of such a pair, a (i3, n, i2) and e (i3, n, i0, i2; not read for i0 = 0), as rows b: `SlopesOut` turned round."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var wide = (1 + g.i0) * g.i3 * g.n
        var row = u // wide
        var at = u - row * wide
        var v = at // g.n
        var k = v // g.i3
        var x = (v - k * g.i3) * g.n + at - v * g.n
        b[unsafe_offset=u] = a[unsafe_offset=x * g.i2 + row] if k == 0 else e[unsafe_offset=(x * g.i0 + k - 1) * g.i2 + row]


struct StoredGained(StiffCell):
    """Number u that a matrix stores, in row p and column q (i2 not 0: a dense n x n array's, row by row), gains s0 times the sum over the i3
    vectors, ascending, of b's number in that row times c's in that column."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n if g.i2 != 0 else Int(p[unsafe_offset=u])
        var at = u - row * g.n if g.i2 != 0 else Int(q[unsafe_offset=u])
        var acc = Float32(0)
        for v in range(g.i3):
            acc = pk_fma(b[unsafe_offset=v * g.n + row], c[unsafe_offset=v * g.n + at], acc)
        a[unsafe_offset=u] = pk_fma(g.s0, acc, a[unsafe_offset=u])


struct SecantAt(StiffCell):
    """a = (c - b) / s0 at the variables where d is not 0 (n of them)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        if d[unsafe_offset=u % g.n] != Float32(0):
            a[unsafe_offset=u] = pk_q(pk_s(c[unsafe_offset=u], b[unsafe_offset=u]), g.s0)


struct Filled(StiffCell):
    """a = s0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = g.s0
