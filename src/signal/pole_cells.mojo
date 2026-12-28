# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STEPS OF scipy.signal's place_poles (lane w842, 2026-12-24) and the sequences of them that one launch takes, over
signal/design_run.mojo's run of 64-bit words: a team of threads on the device, the host's cores else, the same words on every
column. Before, the matrices were worked on by loops of the host. signal/pole_place.mojo says what the methods are and drives
the sequences; every product is pinned and every sum has one order.

  PQ_SPREAD   the singular values of B, for its rank
  PQ_SPACES   B = Q R; for each pole p the space of vectors its eigenvector may be taken from, the complement of the image of
              (A - p I)^T U1 (a pole is a unit: they are independent), and the first X, the sum of each space's vectors
  PQ_SIZE     |det X|, by elimination with the largest pivot
  PQ_UPDATES  some of the updates of one turn, in their order: a pole alone (KNV0's step) takes the vector of its space nearest
              to the normal of the other columns; two poles together (Tits and Yang's) the two best with the plane left by the
              others, from the largest singular vectors of the rank-two matrix S_i^H (u v^T - v u^T) S_j
  PQ_GAIN     X^T M^T = P X^T by elimination, then R K = -U0^T (M - A) and A - B K; then the poles A - B K has, the diagonal of
              X^-1 (A - B K) X (X^-T by the same elimination)
  PQ_EXACT    B with as many independent columns as A has rows: K = -Q R^-T (P - A) and A - B K, whose poles are its diagonal
              and its 2 x 2 blocks'

THE WORDS (`PoleWords`): X is real while it is worked on (a pair of poles has the real and the imaginary part of its vector in
two columns), so its factorizations are real; the spaces are complex. A matrix is row-major; a factored one keeps LAPACK's
reflections below its diagonal. A cell writes words no other cell of its step reads or writes, and what a sequence decides
on the way it reads between the barrier after the step that wrote it and the next step. No state, no allocation, no launch."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dge, dgt, dle, dmul, dneg, dsqrt, dsub, dw,
)
from core.sym_jacobi64 import dsym_rotation
from cholesky.trsm_cell import trsm_term_d64
from signal.design_cells import StepArgs
from signal.design_steps import DesignSteps
from signal.design_words import CW, DW, cw_abs2, cw_add, cw_conj, cw_div, cw_get, cw_mul, cw_scale, cw_set, cw_sub

comptime PO_FIRST = 128
comptime PO_COPY = 128  # i0 words to i1
comptime PO_TURN_IN = 129  # the i2 x i3 matrix at i0 turned over to i1
comptime PO_HOUSE = 130  # i0 a matrix of i1 rows and i2 columns, i3 its factors tau, i4 the column: the reflection
comptime PO_REFLECT = 131  # the same on a column behind it
comptime PO_VECTOR = 132  # Q e_{i5 + e} of a factored matrix (as PO_HOUSE; i6 its columns taken), column e of i7, which is i4 wide
comptime PO_MARK = 133  # the word i0 is 0
comptime PO_ROTATE = 134  # pair e of round i5: two columns of W (i0, i1 x i2) and of V (i3, i2 x i2) made orthogonal
comptime PO_TURNED = 135  # whether a pair of the sweep turned
comptime PO_LENGTH = 136  # the length of column e of W
comptime PO_SPACE = 137  # pole e: its space, and its columns of X
comptime PO_WITHOUT = 138  # row e of X without the columns i0 and i1
comptime PO_PIVOT = 139  # step i0 of |det X|: the pivot, its row brought up
comptime PO_BELOW = 140  # a row below it
comptime PO_ALONG = 141  # word e of S^H z
comptime PO_NEAREST = 142  # word e of S (S^H z)
comptime PO_FIT = 143  # its length: what it is multiplied by, 0 to leave the column as it is
comptime PO_PUT = 144  # row e of column i0 of X
comptime PO_SIDES = 145  # word e of S_i^H u, S_i^H v, S_j^T u, S_j^T v
comptime PO_MIDDLE = 146  # column e of the rank-two matrix, and of the unit matrix beside it
comptime PO_BEST = 147  # the largest singular value's column and the next one's, and whether they are alike
comptime PO_TALL = 148  # row e of the two poles' vectors, one above the other
comptime PO_MEET = 149  # their products with the two columns X has
comptime PO_MADE = 150  # word e of the vectors nearest to those
comptime PO_FIT_TWO = 151
comptime PO_PUT_TWO = 152
comptime PO_SYSTEM = 153  # row e of X^T beside P X^T
comptime PO_LEAD = 154  # step i0 of its elimination: the pivot row
comptime PO_LEFT = 155  # a row below it
comptime PO_BACK = 156  # right side e solved
comptime PO_GAIN = 157  # column e of the gain
comptime PO_EXACT = 158  # column e of the gain where X is the unit matrix
comptime PO_CLOSED = 159  # entry e of A - B K
comptime PO_TALL_IN = 160  # the i2 x i3 matrix at i0 as pairs at i1, turned over where it has more columns than rows
comptime PO_UNIT = 161  # row e of X^T beside the unit matrix's
comptime PO_POLE = 162  # pole e of A - B K, from its own eigenvector (X the unit matrix: from its block)

comptime PQ_FIRST = 16
comptime PQ_SPREAD = 16
comptime PQ_SPACES = 17
comptime PQ_SIZE = 18
comptime PQ_UPDATES = 19
comptime PQ_GAIN = 20
comptime PQ_EXACT = 21

#: the head's words
comptime PH_SIZE = 0  # |det X|
comptime PH_TURNED = 1
comptime PH_SCALE = 2
comptime PH_BEST = 3
comptime PH_NEXT = 4
comptime PH_COUNT = 5  # one vector or two
comptime PH_LOST = 6  # 1: a system has no solution
comptime PH_WORDS = 8

#: Jacobi's sweeps, at most (a dozen in practice)
comptime POLE_SWEEPS = 60
#: one more than the updates a turn may have (`pole_run`), and the poles whose spaces are made side by side
comptime POLE_UPDATES = 1 << 21
comptime POLE_SPACES = 64
comptime _TINY = dw(1e-16)
comptime _NOTHING = dw(1e-8)
comptime _NEARLY = dw(1e-5)
comptime _ROOT_TWO = dw(1.4142135623730951)


struct PoleWords(ImplicitlyCopyable, Movable):
    """The places of a system's arrays, of n states and p inputs."""
    var n: Int
    var p: Int
    var l: Int  # the least of the two: no rank is larger
    var a: Int
    var b: Int
    var poles: Int  # pairs
    var head: Int
    var order: Int  # the updates, two columns each
    var given: Int  # the words the driver gives end here
    var fb: Int  # B factored
    var tau: Int
    var u: Int
    var space: Int  # n matrices of n x l pairs
    var room: Int  # POLE_SPACES matrices of (n + 1) x n pairs
    var x: Int
    var work: Int
    var normal: Int  # two columns
    var side: Int  # four rows of l pairs
    var m: Int
    var v: Int
    var turned: Int
    var size: Int
    var tall: Int
    var meet: Int
    var made: Int
    var system: Int  # n x 2 n pairs
    var gain: Int
    var found: Int  # the poles A - B K has, pairs, behind the gain: the driver takes both at once
    var closed: Int
    var total: Int

    @always_inline
    def __init__(out self, n: Int, p: Int, updates: Int):
        var l = n if n < p else p
        self.n = n
        self.p = p
        self.l = l
        self.a = 0
        self.b = n * n
        self.poles = self.b + n * p
        self.head = self.poles + 2 * n
        self.order = self.head + PH_WORDS
        self.given = self.order + 2 * updates
        self.fb = self.given
        self.tau = self.fb + n * p
        self.u = self.tau + n + p
        self.space = self.u + n * n
        self.room = self.space + 2 * n * n * l
        # (a pole's work side by side with POLE_SPACES others', or B as pairs)
        self.x = self.room + 2 * max(min(n, POLE_SPACES) * n * (n + 1), n * p)
        self.work = self.x + n * n
        self.normal = self.work + n * n
        self.side = self.normal + 2 * n
        self.m = self.side + 8 * l
        self.v = self.m + 2 * l * l
        self.turned = self.v + 2 * l * l
        self.size = self.turned + l + 1
        self.tall = self.size + l
        self.meet = self.tall + 8 * n
        self.made = self.meet + 4
        self.system = self.made + 4 * n
        self.gain = self.system + 4 * n * n
        self.found = self.gain + p * n
        self.closed = self.found + 2 * n
        self.total = self.closed + n * n


def pole_two(rank: Int, reals: Int) -> Int:
    """A sequence's i2."""
    return rank | (reals << 32)


def pole_run(updates: Int, first: Int = 0, end: Int = 0) -> Int:
    """A sequence's i3, each number below POLE_UPDATES."""
    return updates | (first << 21) | (end << 42)


# ---------------------------------------------------------------- the factorization


@always_inline
def _house(w: DW, a: StepArgs):
    """Column i4's reflection, by LAPACK's sign: below the diagonal the vector, whose first word is 1; tau 0 where the column is
    already so."""
    var cols = a.i2
    var k = a.i4
    var below = D64_ZERO
    for i in range(k + 1, a.i1):
        var v = w[unsafe_offset=a.i0 + i * cols + k]
        below = dadd(below, dmul(v, v))
    if deq(below, D64_ZERO):
        w[unsafe_offset=a.i3 + k] = D64_ZERO
        return
    var alpha = w[unsafe_offset=a.i0 + k * cols + k]
    var beta = dsqrt(dadd(dmul(alpha, alpha), below))
    if dge(alpha, D64_ZERO):
        beta = dneg(beta)
    w[unsafe_offset=a.i3 + k] = ddiv(dsub(beta, alpha), beta)
    var under = dsub(alpha, beta)
    for i in range(k + 1, a.i1):
        w[unsafe_offset=a.i0 + i * cols + k] = ddiv(w[unsafe_offset=a.i0 + i * cols + k], under)
    w[unsafe_offset=a.i0 + k * cols + k] = beta


@always_inline
def _reflected(w: DW, at: Int, rows: Int, cols: Int, tau: Int, k: Int, y: Int, stride: Int):
    """Reflection k of a factored matrix on the vector at y, whose words are `stride` apart."""
    var t = w[unsafe_offset=tau + k]
    if deq(t, D64_ZERO):
        return
    var s = w[unsafe_offset=y + k * stride]
    for i in range(k + 1, rows):
        s = dadd(s, dmul(w[unsafe_offset=at + i * cols + k], w[unsafe_offset=y + i * stride]))
    s = dmul(s, t)
    w[unsafe_offset=y + k * stride] = dsub(w[unsafe_offset=y + k * stride], s)
    for i in range(k + 1, rows):
        w[unsafe_offset=y + i * stride] = dsub(w[unsafe_offset=y + i * stride], dmul(w[unsafe_offset=at + i * cols + k], s))


# ---------------------------------------------------------------- singular values


@always_inline
def _pair_of(e: Int, turn: Int, cols: Int, mut p: Int, mut q: Int) -> Bool:
    """Pair e of round `turn` of the columns, every two of them once in the rounds; False where one is none."""
    var m = cols + (cols & 1)
    var last = m - 1
    if e == 0:
        p = turn
        q = last
    else:
        p = (turn + e) % last
        q = (turn + last - e) % last
    if p > q:
        var held = p
        p = q
        q = held
    return q < cols


@always_inline
def _turn_columns(w: DW, at: Int, rows: Int, cols: Int, p: Int, q: Int, c: D64, s: D64, phase: CW):
    for i in range(rows):
        var x = cw_get(w.unsafe_offset(at), i * cols + p)
        var y = cw_mul(cw_get(w.unsafe_offset(at), i * cols + q), cw_conj(phase))
        cw_set(w.unsafe_offset(at), i * cols + p, cw_sub(cw_scale(x, c), cw_scale(y, s)))
        cw_set(w.unsafe_offset(at), i * cols + q, cw_add(cw_scale(x, s), cw_scale(y, c)))


@always_inline
def _rotate(e: Int, w: DW, a: StepArgs):
    """One-sided Jacobi: i4 the pairs' words that say one turned; the first round of a sweep (i5 0) begins them."""
    var p = 0
    var q = 0
    var turned = D64_ZERO if a.i5 == 0 else w[unsafe_offset=a.i4 + e]
    if _pair_of(e, a.i5, a.i2, p, q):
        var x = D64_ZERO
        var y = D64_ZERO
        var g = CW(D64_ZERO, D64_ZERO)
        for i in range(a.i1):
            var vp = cw_get(w.unsafe_offset(a.i0), i * a.i2 + p)
            var vq = cw_get(w.unsafe_offset(a.i0), i * a.i2 + q)
            x = dadd(x, cw_abs2(vp))
            y = dadd(y, cw_abs2(vq))
            g = cw_add(g, cw_mul(cw_conj(vp), vq))
        var size = dsqrt(cw_abs2(g))
        if dgt(size, dmul(_TINY, dsqrt(dmul(x, y)))):
            turned = D64_ONE
            var phase = CW(ddiv(g.re, size), ddiv(g.im, size))
            var turn = dsym_rotation(x, y, size)
            var c = turn[0]
            var s = turn[1]
            _turn_columns(w, a.i0, a.i1, a.i2, p, q, c, s, phase)
            if a.i3 >= 0:
                _turn_columns(w, a.i3, a.i2, a.i2, p, q, c, s, phase)
    w[unsafe_offset=a.i4 + e] = turned


@always_inline
def _orthogonal[S: DesignSteps](s: S, w: DW, l: PoleWords, m: Int, rows: Int, cols: Int, v: Int):
    """The columns of the complex rows x cols matrix at m made orthogonal, V beside them (v -1: not wanted), and their
    lengths."""
    if cols > 1:
        var pairs = (cols + 1) // 2
        var turns = cols - 1 + (cols & 1)
        for _ in range(POLE_SWEEPS):  # the sweeps
            for turn in range(turns):  # the rounds of pairs without a column in common
                s.step[PO_ROTATE](w, pairs, 24 * pairs * rows, StepArgs(m, rows, cols, v, l.turned, turn))
            s.step[PO_TURNED](w, 1, pairs, StepArgs(l.turned, pairs, l.head + PH_TURNED))
            if w[unsafe_offset=l.head + PH_TURNED] == D64_ZERO:
                break
    s.step[PO_LENGTH](w, cols, 4 * rows * cols, StepArgs(m, rows, cols, l.size))


# ---------------------------------------------------------------- the spaces


@always_inline
def _space(e: Int, w: DW, l: PoleWords, rank: Int, reals: Int, room: Int):
    """Pole e's space: the last `rank` vectors of the whole Q of (U1^H (A - p I))^T, n x (n - rank), by LAPACK's complex
    reflections; and its column of X, or for the first pole of a pair both (the second has the first one's). `room`: its
    2 n (n + 1) words."""
    if _slot(e, reals) != e:
        return
    var n = l.n
    var p = cw_get(w.unsafe_offset(l.poles), e)
    var c = n - rank
    var m = w.unsafe_offset(room)  # c pairs a row, then c factors tau
    for i in range(n):
        for k in range(c):
            var s = D64_ZERO
            for r in range(n):
                s = dadd(s, dmul(w[unsafe_offset=l.u + r * n + rank + k], w[unsafe_offset=l.a + r * n + i]))
            var own = w[unsafe_offset=l.u + i * n + rank + k]
            cw_set(m, i * c + k, CW(dsub(s, dmul(p.re, own)), dneg(dmul(p.im, own))))
    var tau = m.unsafe_offset(2 * n * c)
    for k in range(c):  # the columns
        var below = D64_ZERO
        for i in range(k + 1, n):
            below = dadd(below, cw_abs2(cw_get(m, i * c + k)))
        var alpha = cw_get(m, k * c + k)
        if deq(below, D64_ZERO) and deq(alpha.im, D64_ZERO):
            cw_set(tau, k, CW(D64_ZERO, D64_ZERO))
            continue
        var beta = dsqrt(dadd(cw_abs2(alpha), below))
        if dge(alpha.re, D64_ZERO):
            beta = dneg(beta)
        var t = CW(ddiv(dsub(beta, alpha.re), beta), ddiv(dneg(alpha.im), beta))
        cw_set(tau, k, t)
        var under = CW(dsub(alpha.re, beta), alpha.im)
        for i in range(k + 1, n):
            cw_set(m, i * c + k, cw_div(cw_get(m, i * c + k), under))
        for j in range(k + 1, c):  # R <- (I - conj(tau) v v^H) R
            var s = cw_get(m, k * c + j)
            for i in range(k + 1, n):
                s = cw_add(s, cw_mul(cw_conj(cw_get(m, i * c + k)), cw_get(m, i * c + j)))
            s = cw_mul(s, cw_conj(t))
            cw_set(m, k * c + j, cw_sub(cw_get(m, k * c + j), s))
            for i in range(k + 1, n):
                cw_set(m, i * c + j, cw_sub(cw_get(m, i * c + j), cw_mul(cw_get(m, i * c + k), s)))
    var made = w.unsafe_offset(l.space).unsafe_offset(2 * n * l.l * e)  # l pairs a row
    for col in range(rank):  # Q e_{c + col}: the reflections, the last first
        for i in range(n):
            cw_set(made, i * l.l + col, CW(D64_ONE if i == c + col else D64_ZERO, D64_ZERO))
        for k in range(c - 1, -1, -1):
            var t = cw_get(tau, k)
            if deq(t.re, D64_ZERO) and deq(t.im, D64_ZERO):
                continue
            var s = cw_get(made, k * l.l + col)
            for i in range(k + 1, n):
                s = cw_add(s, cw_mul(cw_conj(cw_get(m, i * c + k)), cw_get(made, i * l.l + col)))
            s = cw_mul(s, t)
            cw_set(made, k * l.l + col, cw_sub(cw_get(made, k * l.l + col), s))
            for i in range(k + 1, n):
                cw_set(made, i * l.l + col, cw_sub(cw_get(made, i * l.l + col), cw_mul(cw_get(m, i * c + k), s)))
    # X: the sum of the space's vectors, of length 1; of a pair the real part and the imaginary one
    var size = D64_ZERO
    for i in range(n):
        var s = CW(D64_ZERO, D64_ZERO)
        for col in range(rank):
            s = cw_add(s, cw_get(made, i * l.l + col))
        size = dadd(size, cw_abs2(s))
    size = dsqrt(size)
    for i in range(n):
        var s = CW(D64_ZERO, D64_ZERO)
        for col in range(rank):
            s = cw_add(s, cw_get(made, i * l.l + col))
        w[unsafe_offset=l.x + i * n + e] = ddiv(s.re, size)
        if e >= reals:
            w[unsafe_offset=l.x + i * n + e + 1] = ddiv(s.im, size)


# ---------------------------------------------------------------- the updates


@always_inline
def _slot(j: Int, reals: Int) -> Int:
    """The pole whose space column j takes: of a pair the first."""
    return j if j < reals else j - ((j - reals) & 1)


@always_inline
def _best(w: DW, l: PoleWords, rank: Int):
    var first = 0
    for j in range(1, rank):
        if dgt(w[unsafe_offset=l.size + j], w[unsafe_offset=l.size + first]):
            first = j
    var next = -1
    for j in range(rank):
        if j != first and (next < 0 or dgt(w[unsafe_offset=l.size + j], w[unsafe_offset=l.size + next])):
            next = j
    var both = False
    if next >= 0:
        var x = w[unsafe_offset=l.size + first]
        var y = w[unsafe_offset=l.size + next]
        both = dle(dabs(dsub(x, y)), dadd(_NOTHING, dmul(_NEARLY, dabs(y))))
    w[unsafe_offset=l.head + PH_BEST] = UInt64(first)
    w[unsafe_offset=l.head + PH_NEXT] = UInt64(max(next, 0))
    w[unsafe_offset=l.head + PH_COUNT] = UInt64(2 if both else 1)


@always_inline
def _tall(e: Int, w: DW, l: PoleWords, rank: Int, i: Int, j: Int):
    """Row e of the leading vectors taken back to the states: S_i U, and below it S_j V. A vector whose singular value is 0 is
    a unit one."""
    var second = e >= l.n
    var r = e - l.n if second else e
    var s = w.unsafe_offset(l.space).unsafe_offset(2 * l.n * l.l * (j if second else i))
    var from_ = l.v if second else l.m
    for k in range(Int(w[unsafe_offset=l.head + PH_COUNT])):
        var col = Int(w[unsafe_offset=l.head + (PH_BEST if k == 0 else PH_NEXT)])
        var size = w[unsafe_offset=l.size + col]
        var total = CW(D64_ZERO, D64_ZERO)
        for t in range(rank):
            var held = cw_get(w.unsafe_offset(from_), t * rank + col)
            if deq(size, D64_ZERO):
                held = CW(D64_ONE if t == k else D64_ZERO, D64_ZERO)
            elif not second:
                held = CW(ddiv(held.re, size), ddiv(held.im, size))
            total = cw_add(total, cw_mul(cw_get(s, r * l.l + t), held))
        cw_set(w.unsafe_offset(l.tall), 2 * e + k, total)


@always_inline
def _column_of_x(w: DW, l: PoleWords, e: Int, i: Int, j: Int, pair: Bool) -> CW:
    """Word e of what the two poles have now: of a pair the one complex vector, else column i above column j."""
    if pair:
        return CW(w[unsafe_offset=l.x + e * l.n + i], w[unsafe_offset=l.x + e * l.n + j])
    return CW(w[unsafe_offset=l.x + e * l.n + i] if e < l.n else w[unsafe_offset=l.x + (e - l.n) * l.n + j], D64_ZERO)


@always_inline
def _eigen_word(w: DW, l: PoleWords, k: Int, e: Int, reals: Int) -> CW:
    """Word k of pole e's eigenvector: column e of X, and of a pair re - i im for its first pole, re + i im for its second."""
    if e < reals:
        return CW(w[unsafe_offset=l.x + k * l.n + e], D64_ZERO)
    var first = _slot(e, reals)
    var im = w[unsafe_offset=l.x + k * l.n + first + 1]
    return CW(w[unsafe_offset=l.x + k * l.n + first], dneg(im) if e == first else im)


# ---------------------------------------------------------------- the cells


@always_inline
def pole_cell[CELL: Int](e: Int, w: DW, a: StepArgs):
    """Element e of the step CELL. The steps from PO_SPACE on read i5 n, i6 p, i7 the rank and d0 the real poles' number."""
    comptime if CELL == PO_COPY:
        w[unsafe_offset=a.i1 + e] = w[unsafe_offset=a.i0 + e]
    elif CELL == PO_TURN_IN:
        w[unsafe_offset=a.i1 + (e % a.i3) * a.i2 + e // a.i3] = w[unsafe_offset=a.i0 + e]
    elif CELL == PO_TALL_IN:
        var r = e // a.i3
        cw_set(w.unsafe_offset(a.i1), e if a.i2 >= a.i3 else (e - r * a.i3) * a.i2 + r, CW(w[unsafe_offset=a.i0 + e], D64_ZERO))
    elif CELL == PO_HOUSE:
        _house(w, a)
    elif CELL == PO_REFLECT:
        _reflected(w, a.i0, a.i1, a.i2, a.i3, a.i4, a.i0 + a.i4 + 1 + e, a.i2)
    elif CELL == PO_VECTOR:
        for i in range(a.i1):
            w[unsafe_offset=a.i7 + i * a.i4 + e] = D64_ONE if i == a.i5 + e else D64_ZERO
        for k in range(a.i6 - 1, -1, -1):  # the reflections, the last first
            _reflected(w, a.i0, a.i1, a.i2, a.i3, k, a.i7 + e, a.i4)
    elif CELL == PO_MARK:
        w[unsafe_offset=a.i0] = D64_ZERO
    elif CELL == PO_ROTATE:
        _rotate(e, w, a)
    elif CELL == PO_TURNED:
        var any = D64_ZERO
        for k in range(a.i1):
            if w[unsafe_offset=a.i0 + k] != D64_ZERO:
                any = D64_ONE
        w[unsafe_offset=a.i2] = any
    elif CELL == PO_LENGTH:
        var size = D64_ZERO
        for i in range(a.i1):
            size = dadd(size, cw_abs2(cw_get(w.unsafe_offset(a.i0), i * a.i2 + e)))
        w[unsafe_offset=a.i3 + e] = dsqrt(size)
    else:
        _state_cell[CELL](e, w, a, PoleWords(a.i5, a.i6, a.i4), a.i7, Int(a.d0))


@always_inline
def _state_cell[CELL: Int](e: Int, w: DW, a: StepArgs, l: PoleWords, rank: Int, reals: Int):
    var n = l.n
    comptime if CELL == PO_SPACE:
        _space(a.i0 + e, w, l, rank, reals, l.room + 2 * n * (n + 1) * e)
    elif CELL == PO_WITHOUT:
        var cols = n - (1 if a.i0 == a.i1 else 2)
        var at = 0
        for k in range(n):
            if k != a.i0 and k != a.i1:
                w[unsafe_offset=l.work + e * cols + at] = w[unsafe_offset=l.x + e * n + k]
                at += 1
    elif CELL == PO_PIVOT:
        var k = a.i0
        var best = k
        for i in range(k + 1, n):
            if dgt(dabs(w[unsafe_offset=l.work + i * n + k]), dabs(w[unsafe_offset=l.work + best * n + k])):
                best = i
        var pivot = w[unsafe_offset=l.work + best * n + k]
        w[unsafe_offset=l.head + PH_SIZE] = dmul(D64_ONE if k == 0 else w[unsafe_offset=l.head + PH_SIZE], dabs(pivot))
        if best != k:
            for j in range(k, n):
                var held = w[unsafe_offset=l.work + k * n + j]
                w[unsafe_offset=l.work + k * n + j] = w[unsafe_offset=l.work + best * n + j]
                w[unsafe_offset=l.work + best * n + j] = held
    elif CELL == PO_BELOW:
        var k = a.i0
        var i = k + 1 + e
        var pivot = w[unsafe_offset=l.work + k * n + k]
        if deq(pivot, D64_ZERO):
            return
        var f = ddiv(w[unsafe_offset=l.work + i * n + k], pivot)
        for j in range(k + 1, n):
            w[unsafe_offset=l.work + i * n + j] = dsub(w[unsafe_offset=l.work + i * n + j], dmul(f, w[unsafe_offset=l.work + k * n + j]))
    elif CELL == PO_ALONG:
        var s = w.unsafe_offset(l.space).unsafe_offset(2 * n * l.l * a.i0)
        var total = CW(D64_ZERO, D64_ZERO)
        for r in range(n):
            total = cw_add(total, cw_scale(cw_conj(cw_get(s, r * l.l + e)), w[unsafe_offset=l.normal + r]))
        cw_set(w.unsafe_offset(l.side), e, total)
    elif CELL == PO_NEAREST:
        var s = w.unsafe_offset(l.space).unsafe_offset(2 * n * l.l * a.i0)
        var total = CW(D64_ZERO, D64_ZERO)
        for k in range(rank):
            total = cw_add(total, cw_mul(cw_get(s, e * l.l + k), cw_get(w.unsafe_offset(l.side), k)))
        cw_set(w.unsafe_offset(l.made), e, total)
    elif CELL == PO_FIT or CELL == PO_FIT_TWO:
        # (numpy.allclose with 0: a vector of nothing is not taken)
        var rows = 2 * n if CELL == PO_FIT_TWO and a.i2 == 0 else n
        var size = D64_ZERO
        var small = True
        for r in range(rows):
            var v = cw_abs2(cw_get(w.unsafe_offset(l.made), r))
            size = dadd(size, v)
            small = small and dle(dsqrt(v), _NOTHING)
        var length = D64_ONE
        comptime if CELL == PO_FIT_TWO:
            length = D64_ONE if a.i2 != 0 else _ROOT_TWO
        w[unsafe_offset=l.head + PH_SCALE] = D64_ZERO if small else ddiv(length, dsqrt(size))
    elif CELL == PO_PUT:
        var scale = w[unsafe_offset=l.head + PH_SCALE]
        if not deq(scale, D64_ZERO):
            w[unsafe_offset=l.x + e * n + a.i0] = dmul(w[unsafe_offset=l.made + 2 * e], scale)
    elif CELL == PO_SIDES:
        # S_i^H u, S_i^H v, u^T S_j, v^T S_j: u and v the two normals, real
        var which = e // rank
        var k = e - which * rank
        var s = w.unsafe_offset(l.space).unsafe_offset(2 * n * l.l * (a.i0 if which < 2 else a.i1))
        var z = l.normal + (which & 1)
        var total = CW(D64_ZERO, D64_ZERO)
        for r in range(n):
            var v = cw_get(s, r * l.l + k)
            total = cw_add(total, cw_scale(cw_conj(v) if which < 2 else v, w[unsafe_offset=z + 2 * r]))
        cw_set(w.unsafe_offset(l.side), which * l.l + k, total)
    elif CELL == PO_MIDDLE:
        # S_i^H (u v^T - v u^T) S_j; of a pair u = sqrt 2 (q1 + i q2) and S^H (u u^H - conj(u) u^T) S: -4 i times it
        for t in range(rank):
            var v = cw_sub(cw_mul(cw_get(w.unsafe_offset(l.side), t), cw_get(w.unsafe_offset(l.side), 3 * l.l + e)),
                           cw_mul(cw_get(w.unsafe_offset(l.side), l.l + t), cw_get(w.unsafe_offset(l.side), 2 * l.l + e)))
            if a.i2 != 0:
                v = CW(dmul(dw(4.0), v.im), dneg(dmul(dw(4.0), v.re)))
            cw_set(w.unsafe_offset(l.m), t * rank + e, v)
            cw_set(w.unsafe_offset(l.v), t * rank + e, CW(D64_ONE if t == e else D64_ZERO, D64_ZERO))
    elif CELL == PO_BEST:
        _best(w, l, rank)
    elif CELL == PO_TALL:
        _tall(e, w, l, rank, a.i0, a.i1)
    elif CELL == PO_MEET:
        var total = CW(D64_ZERO, D64_ZERO)
        for r in range(n if a.i2 != 0 else 2 * n):
            total = cw_add(total, cw_mul(cw_conj(cw_get(w.unsafe_offset(l.tall), 2 * r + e)),
                                         _column_of_x(w, l, r, a.i0, a.i1, a.i2 != 0)))
        cw_set(w.unsafe_offset(l.meet), e, total)
    elif CELL == PO_MADE:
        var total = CW(D64_ZERO, D64_ZERO)
        for k in range(Int(w[unsafe_offset=l.head + PH_COUNT])):
            total = cw_add(total, cw_mul(cw_get(w.unsafe_offset(l.tall), 2 * e + k), cw_get(w.unsafe_offset(l.meet), k)))
        cw_set(w.unsafe_offset(l.made), e, total)
    elif CELL == PO_PUT_TWO:
        # nothing of the plane in them: the first leading vectors as they are
        var scale = w[unsafe_offset=l.head + PH_SCALE]
        var from_ = l.made
        var step = 2
        if deq(scale, D64_ZERO):
            scale = D64_ONE
            from_ = l.tall
            step = 4
        w[unsafe_offset=l.x + e * n + a.i0] = dmul(w[unsafe_offset=from_ + step * e], scale)
        w[unsafe_offset=l.x + e * n + a.i1] = dmul(w[unsafe_offset=from_ + step * e + 1] if a.i2 != 0 else w[unsafe_offset=from_ + step * (n + e)], scale)
    elif CELL == PO_SYSTEM:
        # row e: the eigenvector of pole e, and the pole times it
        var p = cw_get(w.unsafe_offset(l.poles), e)
        for k in range(n):
            var v = _eigen_word(w, l, k, e, reals)
            cw_set(w.unsafe_offset(l.system), e * 2 * n + k, v)
            cw_set(w.unsafe_offset(l.system), e * 2 * n + n + k, cw_mul(p, v))
        if e == 0:
            w[unsafe_offset=l.head + PH_LOST] = D64_ZERO
    elif CELL == PO_UNIT:
        # row e: the eigenvector of pole e, and row e of the unit matrix; what solves it is X^-T (PO_POLE reads it). PH_LOST
        # is left as PO_SYSTEM's elimination and PO_GAIN set it: this one takes the same pivots
        for k in range(n):
            cw_set(w.unsafe_offset(l.system), e * 2 * n + k, _eigen_word(w, l, k, e, reals))
            cw_set(w.unsafe_offset(l.system), e * 2 * n + n + k, CW(D64_ONE if k == e else D64_ZERO, D64_ZERO))
    elif CELL == PO_POLE:
        # (lane w831's repair on lane w842's column) Entry e of the diagonal of X^-1 (A - B K) X, X the eigenvectors but for
        # rounding: right to the square of what they lack, where the roots of the characteristic polynomial lost the digits of
        # a dozen states. A pair's second pole is its first one's conjugate: the driver makes it
        if e >= reals and e != _slot(e, reals):
            return
        var pole = CW(w[unsafe_offset=l.closed + e * n + e], D64_ZERO)
        if rank == n:
            # X is the unit matrix: A - B K itself, a pair its block [[c, d], [f, g]]: (c + g) / 2 and, below the axis, the
            # root of -d f - ((c - g) / 2)^2, 0 where rounding left that below 0
            if e >= reals:
                var one = w[unsafe_offset=l.closed + e * n + e]
                var two = w[unsafe_offset=l.closed + (e + 1) * n + e + 1]
                var half = dmul(D64_HALF, dsub(one, two))
                var under = dsub(dneg(dmul(w[unsafe_offset=l.closed + e * n + e + 1], w[unsafe_offset=l.closed + (e + 1) * n + e])), dmul(half, half))
                pole = CW(dmul(D64_HALF, dadd(one, two)), dneg(dsqrt(under)) if dgt(under, D64_ZERO) else D64_ZERO)
        else:
            # the sum over i of ((A - B K) x_e)_i (X^-T)_ie, each sum in the order of its index
            pole = CW(D64_ZERO, D64_ZERO)
            for i in range(n):
                var y = CW(D64_ZERO, D64_ZERO)
                for k in range(n):
                    y = cw_add(y, cw_scale(_eigen_word(w, l, k, e, reals), w[unsafe_offset=l.closed + i * n + k]))
                pole = cw_add(pole, cw_mul(y, cw_get(w.unsafe_offset(l.system), i * 2 * n + n + e)))
        cw_set(w.unsafe_offset(l.found), e, pole)
    elif CELL == PO_LEAD:
        var k = a.i0
        var best = k
        for i in range(k + 1, n):
            if dgt(cw_abs2(cw_get(w.unsafe_offset(l.system), i * 2 * n + k)), cw_abs2(cw_get(w.unsafe_offset(l.system), best * 2 * n + k))):
                best = i
        if not dgt(cw_abs2(cw_get(w.unsafe_offset(l.system), best * 2 * n + k)), D64_ZERO):
            w[unsafe_offset=l.head + PH_LOST] = D64_ONE
        if best != k:
            for j in range(k, 2 * n):
                var held = cw_get(w.unsafe_offset(l.system), k * 2 * n + j)
                cw_set(w.unsafe_offset(l.system), k * 2 * n + j, cw_get(w.unsafe_offset(l.system), best * 2 * n + j))
                cw_set(w.unsafe_offset(l.system), best * 2 * n + j, held)
    elif CELL == PO_LEFT:
        var k = a.i0
        var i = k + 1 + e
        var f = cw_div(cw_get(w.unsafe_offset(l.system), i * 2 * n + k), cw_get(w.unsafe_offset(l.system), k * 2 * n + k))
        for j in range(k + 1, 2 * n):
            cw_set(w.unsafe_offset(l.system), i * 2 * n + j, cw_sub(cw_get(w.unsafe_offset(l.system), i * 2 * n + j),
                                                       cw_mul(f, cw_get(w.unsafe_offset(l.system), k * 2 * n + j))))
    elif CELL == PO_BACK:
        for k in range(n - 1, -1, -1):  # the unknowns, the last first
            var s = cw_get(w.unsafe_offset(l.system), k * 2 * n + n + e)
            for i in range(k + 1, n):
                s = cw_sub(s, cw_mul(cw_get(w.unsafe_offset(l.system), k * 2 * n + i), cw_get(w.unsafe_offset(l.system), i * 2 * n + n + e)))
            cw_set(w.unsafe_offset(l.system), k * 2 * n + n + e, cw_div(s, cw_get(w.unsafe_offset(l.system), k * 2 * n + k)))
    elif CELL == PO_GAIN:
        # M's column e is row e of the solution turned over; K solves R K = -U0^T (M - A)
        for r in range(rank - 1, -1, -1):  # the inputs, the last first
            var s = D64_ZERO
            for i in range(n):
                s = dadd(s, dmul(w[unsafe_offset=l.u + i * n + r], dsub(w[unsafe_offset=l.a + i * n + e], w[unsafe_offset=l.system + 2 * (e * 2 * n + n + i)])))
            for k in range(r + 1, rank):
                s = trsm_term_d64(w[unsafe_offset=l.fb + r * l.p + k], w[unsafe_offset=l.gain + k * n + e], s)
            var pivot = w[unsafe_offset=l.fb + r * l.p + r]
            if deq(pivot, D64_ZERO):
                w[unsafe_offset=l.head + PH_LOST] = D64_ONE
            w[unsafe_offset=l.gain + r * n + e] = ddiv(s, pivot)
    elif CELL == PO_EXACT:
        # B^T = Q R (p x n): K = Q R^-T (A - P), P the poles on the diagonal and a pair a block [[re, -im], [im, re]]
        for r in range(n):  # the forward substitution
            var s = w[unsafe_offset=l.a + r * n + e]
            if r == e:
                s = dsub(s, w[unsafe_offset=l.poles + 2 * e])
            elif e >= reals and _slot(r, reals) == _slot(e, reals) and r >= reals:
                var im = w[unsafe_offset=l.poles + 2 * _slot(e, reals) + 1]
                s = dadd(s, im) if r < e else dsub(s, im)
            for k in range(r):
                s = trsm_term_d64(w[unsafe_offset=l.fb + k * n + r], w[unsafe_offset=l.gain + k * n + e], s)
            var pivot = w[unsafe_offset=l.fb + r * n + r]
            if deq(pivot, D64_ZERO):
                w[unsafe_offset=l.head + PH_LOST] = D64_ONE
            w[unsafe_offset=l.gain + r * n + e] = ddiv(s, pivot)
        for r in range(n, l.p):
            w[unsafe_offset=l.gain + r * n + e] = D64_ZERO
        for k in range(n - 1, -1, -1):  # Q's reflections, the last first
            _reflected(w, l.fb, l.p, n, l.tau, k, l.gain + e, n)
    else:
        comptime assert CELL == PO_CLOSED, "signal/pole_cells.mojo: no such step"
        var i = e // n
        var j = e - i * n
        var s = w[unsafe_offset=l.a + e]
        for k in range(l.p):
            s = dsub(s, dmul(w[unsafe_offset=l.b + i * l.p + k], w[unsafe_offset=l.gain + k * n + j]))
        w[unsafe_offset=l.closed + e] = s


# ---------------------------------------------------------------- the sequences


@always_inline
def _factored[S: DesignSteps](s: S, w: DW, at: Int, rows: Int, cols: Int, tau: Int):
    for k in range(min(rows, cols)):  # the columns
        s.step[PO_HOUSE](w, 1, rows, StepArgs(at, rows, cols, tau, k))
        s.step[PO_REFLECT](w, cols - k - 1, 4 * rows * (cols - k - 1), StepArgs(at, rows, cols, tau, k))


@always_inline
def _state[CELL: Int, S: DesignSteps](s: S, w: DW, l: PoleWords, rank: Int, reals: Int, units: Int, work: Int, i0: Int = 0,
                                      i1: Int = 0, i2: Int = 0, i3: Int = 0, i4: Int = 0):
    """A step over the system: i4 the updates' number (the places behind the order follow it), i5, i6, i7 and d0 as
    `pole_cell` reads them; the others the step's own."""
    s.step[CELL](w, units, work, StepArgs(i0, i1, i2, i3, i4, l.n, l.p, rank, UInt64(reals)))


@always_inline
def _solved[S: DesignSteps](s: S, w: DW, l: PoleWords, rank: Int, reals: Int, updates: Int):
    """The system's n right sides solved: elimination with the largest pivot (PH_LOST where there is none), then back."""
    var n = l.n
    for k in range(n):  # the unknowns
        _state[PO_LEAD](s, w, l, rank, reals, 1, 4 * n, k, i4=updates)
        _state[PO_LEFT](s, w, l, rank, reals, n - k - 1, 16 * n * (n - k), k, i4=updates)
    _state[PO_BACK](s, w, l, rank, reals, n, 4 * n * n * n, i4=updates)


@always_inline
def pole_sequence[SEQUENCE: Int, S: DesignSteps](s: S, w: DW, a: StepArgs):
    """i0 n, i1 p, i2 the rank and the real poles' number (`pole_two`), i3 the updates' number and, of PQ_UPDATES, the first one
    to take and the one after the last (`pole_run`)."""
    comptime LOW = POLE_UPDATES - 1
    var updates = a.i3 & LOW
    var l = PoleWords(a.i0, a.i1, updates)
    var n = l.n
    var rank = a.i2 & 0xFFFFFFFF
    var reals = a.i2 >> 32
    comptime if SEQUENCE == PQ_SPREAD:
        # the tall one of B and B^T, as pairs, where the spaces' work will be
        var rows = max(n, l.p)
        s.step[PO_TALL_IN](w, n * l.p, n * l.p, StepArgs(l.b, l.room, n, l.p))
        _orthogonal(s, w, l, l.room, rows, l.l, -1)
    elif SEQUENCE == PQ_SPACES:
        s.step[PO_COPY](w, n * l.p, n * l.p, StepArgs(l.b, l.fb))
        _factored(s, w, l.fb, n, l.p, l.tau)
        s.step[PO_VECTOR](w, n, 4 * n * n * l.l, StepArgs(l.fb, n, l.p, l.tau, n, 0, l.l, l.u))
        for first in range(0, n, POLE_SPACES):  # the poles, as many at once as the work words hold
            _state[PO_SPACE](s, w, l, rank, reals, min(POLE_SPACES, n - first), 16 * n * n * n * min(POLE_SPACES, n - first),
                             first, i4=updates)
    elif SEQUENCE == PQ_SIZE:
        s.step[PO_COPY](w, n * n, n * n, StepArgs(l.x, l.work))
        for k in range(n):  # the columns
            _state[PO_PIVOT](s, w, l, rank, reals, 1, n, k, i4=updates)
            _state[PO_BELOW](s, w, l, rank, reals, n - k - 1, 2 * n * (n - k), k, i4=updates)
    elif SEQUENCE == PQ_UPDATES:
        for t in range((a.i3 >> 21) & LOW, a.i3 >> 42):  # the updates, each after the one before it
            var i = Int(w[unsafe_offset=l.order + 2 * t])
            var j = Int(w[unsafe_offset=l.order + 2 * t + 1])
            _state[PO_WITHOUT](s, w, l, rank, reals, n, n * n, i, j, i4=updates)
            var cols = n - (1 if i == j else 2)
            _factored(s, w, l.work, n, cols, l.tau)
            if i == j:
                s.step[PO_VECTOR](w, 1, 4 * n * n, StepArgs(l.work, n, cols, l.tau, 1, n - 1, cols, l.normal))
                _state[PO_ALONG](s, w, l, rank, reals, rank, 6 * n * rank, _slot(i, reals), i4=updates)
                _state[PO_NEAREST](s, w, l, rank, reals, n, 8 * n * rank, _slot(i, reals), i4=updates)
                _state[PO_FIT](s, w, l, rank, reals, 1, n, i4=updates)
                _state[PO_PUT](s, w, l, rank, reals, n, n, i, i4=updates)
                continue
            var pair = 1 if i >= reals else 0
            var first = _slot(i, reals)
            var second = _slot(j, reals)
            s.step[PO_VECTOR](w, 2, 8 * n * n, StepArgs(l.work, n, cols, l.tau, 2, n - 2, cols, l.normal))
            _state[PO_SIDES](s, w, l, rank, reals, 4 * rank, 24 * n * rank, first, second, i4=updates)
            _state[PO_MIDDLE](s, w, l, rank, reals, rank, 14 * rank * rank, i2=pair, i4=updates)
            _orthogonal(s, w, l, l.m, rank, rank, l.v)
            _state[PO_BEST](s, w, l, rank, reals, 1, rank, i4=updates)
            var rows = n if pair != 0 else 2 * n
            _state[PO_TALL](s, w, l, rank, reals, rows, 16 * rows * rank, first, second, i4=updates)
            _state[PO_MEET](s, w, l, rank, reals, Int(w[unsafe_offset=l.head + PH_COUNT]), 16 * rows, i, j, pair, i4=updates)
            _state[PO_MADE](s, w, l, rank, reals, rows, 16 * rows, i4=updates)
            _state[PO_FIT_TWO](s, w, l, rank, reals, 1, 4 * rows, i2=pair, i4=updates)
            _state[PO_PUT_TWO](s, w, l, rank, reals, n, 2 * n, i, j, pair, i4=updates)
    elif SEQUENCE == PQ_GAIN:
        _state[PO_SYSTEM](s, w, l, rank, reals, n, 8 * n * n, i4=updates)
        _solved(s, w, l, rank, reals, updates)
        _state[PO_GAIN](s, w, l, rank, reals, n, 2 * n * n * rank, i4=updates)
        _state[PO_CLOSED](s, w, l, rank, reals, n * n, 2 * n * n * l.p, i4=updates)
        # the poles A - B K has: X^-T in the system's words, then each pole from its own vector
        _state[PO_UNIT](s, w, l, rank, reals, n, 4 * n * n, i4=updates)
        _solved(s, w, l, rank, reals, updates)
        _state[PO_POLE](s, w, l, rank, reals, n, 8 * n * n * n, i4=updates)
    else:
        comptime assert SEQUENCE == PQ_EXACT, "signal/pole_cells.mojo: no such sequence"
        s.step[PO_MARK](w, 1, 1, StepArgs(l.head + PH_LOST))
        s.step[PO_TURN_IN](w, n * l.p, n * l.p, StepArgs(l.b, l.fb, n, l.p))
        _factored(s, w, l.fb, l.p, n, l.tau)
        _state[PO_EXACT](s, w, l, rank, reals, n, 4 * n * n * l.p, i4=updates)
        _state[PO_CLOSED](s, w, l, rank, reals, n * n, 2 * n * n * l.p, i4=updates)
        _state[PO_POLE](s, w, l, rank, reals, n, 8 * n, i4=updates)
