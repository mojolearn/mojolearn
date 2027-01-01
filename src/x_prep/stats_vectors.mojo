# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE DISTRIBUTIONS OF VECTORS (lane w765b, 2026-12-23): scipy.stats `multivariate_normal`, `multivariate_t`,
`dirichlet`, `multinomial`, `dirichlet_multinomial`, `multivariate_hypergeom` and `vonmises_fisher` as functions of their parameters, in the prep
lane's program model (x_prep/common.mojo). x_prep/stats_vectors_entry.mojo stages them. Their op words are further rows of the
summary statistics' kind of the stage table (x_prep/stats_summary.mojo, x_prep/stage_split.mojo): no kind is added.

ONE BODY EACH (what these units call, and never copies): log Gamma, digamma, the normal distribution and its quantile
(core/special_d64.mojo), the inverse incomplete gamma (core/tails_d64.mojo), the binomial's and the hypergeometric's mass and
quantile (core/discrete_d64.mojo), the counter stream (core/philox.mojo).

THE FACTOR. A covariance C is factored L L' column by column, two stages a column (its pivot, then one unit a row below it); a
density solves L z = x - m by substitution, one unit a point. With allow_singular C is taken apart by Jacobi rotations and
eigenvalues up to 1e6 epsilon of the largest are 0 (SciPy's `_PSD`): the density is that of the subspace the others span, and a
point off it has none.
THE DRAWS. Draw j of sample s is a uniform of 52 bits at place j of stream (seed, s). A normal value is its quantile, a gamma
value the inverse incomplete gamma function of it, a count the binomial or hypergeometric quantile given the counts before it:
inversion throughout, so a seed gives the same values on every column.
THE NORMAL INTEGRAL (Genz 1992): conditioned variable by variable, the integral over the unit cube is taken by SH_SHIFTS
random shifts of a lattice with the roots of the primes as its generators and the baker's map; for a t distribution one
variable more scales the bounds. That lattice is a sequence, so more points go on where the last ended: the shifts' means are
compared after 1, 2, 4, 8 .. stages of points, and a box whose error is small enough takes no more. A singular covariance's
factor has pivots of 0, whose variables are sums of those before: their bounds bound those (Genz and Kwong 2000).

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, ldi, st, sti
from x_prep.stats_bins import SB_BASE, SB_N
from x_prep.stats_covariance import CVU_COUNT, run_covariance_unit
from x_prep.stats_goodness import _rotate
from x_prep.stats_measures import _dk, _get_d, _put_d
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog,
    disnan, dlt, dle, dgt, deq, dneg, dabs, dfrom_int, dfloor, dmin, dmax, dw,
)
from cholesky.trsm_cell import trsm_term_d64  # lane w886
from core.discrete_d64 import DISC_BINOM, DISC_HYPERGEOM, disc_pmf, disc_quantile
from core.philox import philox4x32_10
from core.sym_jacobi64 import dsym_rotation
from std.sys.info import is_apple_gpu
from core.special_bessel_d64 import _ik, _ik_inlined
from core.special_d64 import sd_digamma, sd_entr, sd_expm1, sd_gammaln, sd_log1p, sd_log_choose, sd_ndtr, sd_ndtri, sd_xlogy
from core.tails_d64 import d_betaincinv, d_gammaincinv

comptime SH_BASE = SB_BASE + SB_N
comptime SH_MATRIX = SH_BASE + 0
comptime SH_PIVOT = SH_BASE + 1
comptime SH_COLUMN = SH_BASE + 2
comptime SH_LOGDET = SH_BASE + 3
comptime SH_EIGEN = SH_BASE + 4
comptime SH_SQUARE = SH_BASE + 5
comptime SH_SQUARE_SINGULAR = SH_BASE + 6
comptime SH_ELLIPTIC = SH_BASE + 7
comptime SH_ELLIPTIC_ENTROPY = SH_BASE + 8
comptime SH_ELLIPTIC_DRAW = SH_BASE + 9
comptime SH_ROOTS = SH_BASE + 10
comptime SH_CUBE = SH_BASE + 11
comptime SH_CUBE_MEAN = SH_BASE + 12
comptime SH_CHECK = SH_BASE + 13
#: a row a distribution: SH_MASS + SHD_*, SH_MOMENT + SHD_*
comptime SH_MASS = SH_BASE + 14
comptime SHD_DIRICHLET = 0
comptime SHD_MULTINOMIAL = 1
comptime SHD_DIRICHLET_MULTINOMIAL = 2
comptime SHD_HYPERGEOM = 3
comptime SHD_N = 4
comptime SH_MOMENT = SH_MASS + SHD_N
comptime SH_ENTROPY_TERM = SH_MOMENT + SHD_N
comptime SH_ENTROPY = SH_ENTROPY_TERM + 1
comptime SH_GAMMA_DRAW = SH_ENTROPY_TERM + 2
comptime SH_SHARE = SH_ENTROPY_TERM + 3
comptime SH_COUNT_DRAW = SH_ENTROPY_TERM + 4
comptime SH_NORMAL = SH_ENTROPY_TERM + 5
comptime SH_OWN = SH_ENTROPY_TERM + 6
comptime SH_CUBE_SINGULAR = SH_ENTROPY_TERM + 7
comptime SH_CUBE_ADD = SH_ENTROPY_TERM + 8
comptime SH_FISHER_NORM = SH_ENTROPY_TERM + 9
comptime SH_FISHER_UNIT = SH_ENTROPY_TERM + 10
comptime SH_FISHER = SH_ENTROPY_TERM + 11
comptime SH_FISHER_HEIGHT = SH_ENTROPY_TERM + 12
comptime SH_FISHER_DRAW = SH_ENTROPY_TERM + 13
comptime SH_FISHER_SUM = SH_ENTROPY_TERM + 14
comptime SH_FISHER_FIT = SH_ENTROPY_TERM + 15
#: a covariance given by a factor: x_prep/stats_covariance.mojo's units
comptime SH_COVARIANCE = SH_ENTROPY_TERM + 16
#: the rotations of a larger matrix, n / 2 of them side by side (audit w1092b): the SHJ_* parts of one unit
comptime SH_JACOBI = SH_COVARIANCE + CVU_COUNT
comptime SH_N = 14 + 2 * SHD_N + 16 + CVU_COUNT + 1

comptime SHJ_START = 0
comptime SHJ_REACH = 1
comptime SHJ_CHECK = 2
comptime SHJ_TURN = 3
comptime SHJ_ROWS = 4
comptime SHJ_COLUMNS = 5
comptime SHJ_END = 6

#: THE MOMENTS of SH_MOMENT
comptime SHM_MEAN = 0
comptime SHM_VAR = 1
comptime SHM_COV = 2

#: the planes of a mass's refusal flags
comptime SH_FLAGS = 5

comptime SH_SHIFTS = 8
#: units a shift in one stage of the normal integral, and the most points of a unit: a stage takes 65,536 points a box
comptime SH_RUNS = 8
comptime SH_RUN = 1024
#: counts of one unit of the multinomial entropy's sum
comptime SH_COUNTS = 1024
#: rows of one unit of the unit vectors' sum
comptime SH_ROWS = 1024
#: candidates of one draw of a von Mises-Fisher distribution (each is kept with a chance above 1/2: the last one, which stands
#: if none was, is reached once in 2^512 draws)
comptime _FISHER_TRIES = 512

comptime _LOG_2PI = dw(1.8378770664093454)
comptime _LOG_PI = dw(1.1447298858494002)


@always_inline
def sh_uniform(seed: D64, s: Int, j: Int) -> D64:
    """Draw j of stream s: 52 bits k of its Philox block j, (2 k + 1) / 2^53, exact and never 0 or 1; stream 0 is the one
    the distributions of one number draw from (core/special_tails_eval.mojo `_uniform_midpoint`)."""
    var block = SIMD[DType.uint32, 4](
        UInt32(UInt64(j) & 0xFFFFFFFF), UInt32(UInt64(j) >> 32), UInt32(UInt64(s) & 0xFFFFFFFF), UInt32(UInt64(s) >> 32)
    )
    var w = philox4x32_10(block, SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32(seed >> 32)))
    var k = (UInt64(w[0]) << 20) | (UInt64(w[1]) >> 12)
    return ddiv(dfrom_int(Int(2 * k + 1)), dfrom_int(9007199254740992))


# ---------------------------------------------------------------- the matrix of a covariance


def sh_matrix_unit(t: Int, f: FP, q: IP):
    """q = [SRC, FORM, n, OUT]; t = i n + j. The n x n matrix of a number (FORM 0: it times the identity), of its diagonal (1)
    or as given (2)."""
    var n = p(q, 2)
    var i = t // n
    var j = t - i * n
    var r = D64_ZERO
    if p(q, 1) == 2:
        r = _get_d(f, p(q, 0) + 2 * t)
    elif i == j:
        r = _get_d(f, p(q, 0) + 2 * i * p(q, 1))
    _put_d(f, p(q, 3) + 2 * t, r)


@always_inline
def _row_rest(f: FP, at: Int, n: Int, i: Int, j: Int, k: Int, element: D64) -> D64:
    """`element` less the sum over u < k of L[i][u] L[j][u], each step the one of every float64 factor
    (cholesky/trsm_cell.mojo; `chol_rest_d64` over this program's word pairs)."""
    var rest = element
    for u in range(k):  # small-loop(the columns before: at most the dimension)
        rest = trsm_term_d64(_get_d(f, at + 2 * (i * n + u)), _get_d(f, at + 2 * (j * n + u)), rest)
    return rest


@always_inline
def _diagonal(f: FP, src: Int, form: Int, n: Int, i: Int) -> D64:
    """Element (i, i) of the matrix `sh_matrix_unit` makes of SRC and FORM."""
    return _get_d(f, src + 2 * (i * n + i if form == 2 else i * form))


def sh_pivot_unit(t: Int, f: FP, q: IP):
    """q = [L, n, k, SEMI]; t = 0. The pivot of column k; NaN where what is left of the diagonal is no more than its rounding
    error: the matrix is singular or not positive definite. SEMI (allow_singular): 0 where that is within 1e-10 of the
    diagonal (SciPy's tolerance), NaN below it."""
    var n = p(q, 1)
    var k = p(q, 2)
    var at = p(q, 0) + 2 * (k * n + k)
    var whole = _get_d(f, at)
    var d = _row_rest(f, p(q, 0), n, k, k, k, whole)
    if p(q, 3) != 0:
        var small = dmul(_dk[1e-10](), whole)
        var r = D64_NAN
        if dgt(d, small):
            r = dsqrt(d)
        elif dle(dneg(small), d):
            r = D64_ZERO
        _put_d(f, at, r)
        return
    var least = dmul(dmul(dfrom_int(n), _dk[2.220446049250313e-16]()), whole)
    _put_d(f, at, dsqrt(d) if dgt(d, D64_ZERO) and dgt(d, least) else D64_NAN)


def sh_column_unit(t: Int, f: FP, q: IP):
    """q = [L, n, k, SRC, FORM]; t = row k + 1 + t. The factor's element in column k of the row. Below a pivot of 0 it is 0; NaN
    where more is left there than a semidefinite matrix (SRC, FORM: `sh_matrix_unit`'s) can hold."""
    var n = p(q, 1)
    var k = p(q, 2)
    var i = k + 1 + t
    var at = p(q, 0) + 2 * (i * n + k)
    var rest = _row_rest(f, p(q, 0), n, i, k, k, _get_d(f, at))
    var pivot = _get_d(f, p(q, 0) + 2 * (k * n + k))
    if deq(pivot, D64_ZERO):
        # (its square is at most the product of the two pivots, the first within 1e-10 of its diagonal)
        var most = dmul(_dk[4e-10](), dmul(_diagonal(f, p(q, 3), p(q, 4), n, i), _diagonal(f, p(q, 3), p(q, 4), n, k)))
        _put_d(f, at, D64_ZERO if dle(dmul(rest, rest), most) else D64_NAN)
        return
    _put_d(f, at, ddiv(rest, pivot))


def sh_logdet_unit(t: Int, f: FP, q: IP):
    """q = [L, n, OUT]; t = 0. The logarithm of the determinant (NaN: not positive definite) and the rank n."""
    var n = p(q, 1)
    var s = D64_ZERO
    for i in range(n):  # the diagonal
        s = dadd(s, dlog(_get_d(f, p(q, 0) + 2 * (i * n + i))))
    _put_d(f, p(q, 2), dmul(D64_TWO, s))
    _put_d(f, p(q, 2) + 2, dfrom_int(n))


def sh_eigen_unit(t: Int, f: FP, q: IP):
    """q = [A, n, V, OUT, SCALE]; t = 0. The symmetric matrix at A taken apart in place: V its vectors by columns, SCALE each
    one's 1 / sqrt(eigenvalue), or minus the support tolerance for an eigenvalue taken for 0; OUT the pseudo-determinant's
    logarithm (NaN: an eigenvalue is below 0) and the rank."""
    var n = p(q, 1)
    var a = p(q, 0)
    var v = p(q, 2)
    for i in range(n):  # small-loop(the dimensions)
        for j in range(n):  # small-loop(the dimensions)
            _put_d(f, v + 2 * (i * n + j), D64_ONE if i == j else D64_ZERO)
            if j > i:  # (the lower triangle is read, as SciPy's)
                _put_d(f, a + 2 * (i * n + j), _get_d(f, a + 2 * (j * n + i)))
    for _ in range(40):  # small-loop(the sweeps)
        var off = D64_ZERO
        var on = D64_ZERO
        for i in range(n):  # small-loop(the dimensions)
            on = dmax(on, dabs(_get_d(f, a + 2 * (i * n + i))))
            for j in range(i + 1, n):  # small-loop(the dimensions)
                off = dmax(off, dabs(_get_d(f, a + 2 * (i * n + j))))
        if dle(off, dmul(_dk[1e-17](), on)):
            break
        for i in range(n - 1):  # small-loop(the rotations of one sweep)
            for j in range(i + 1, n):  # small-loop(the rotations of one sweep)
                _rotate(f, a, v, n, i, j)
    _eigen_answers(f, a, n, p(q, 3), p(q, 4))


@always_inline
def _eigen_answers(f: FP, a: Int, n: Int, answer: Int, scales: Int):
    """Off the rotated matrix's diagonal: each vector's scale at `scales`, the pseudo-determinant's logarithm and the rank at
    `answer` (`sh_eigen_unit`'s, for either order of the rotations)."""
    var most = D64_ZERO
    for i in range(n):  # small-loop(the dimensions)
        most = dmax(most, dabs(_get_d(f, a + 2 * (i * n + i))))
    var least = dmul(_dk[2.220446049250313e-10](), most)  # 1e6 epsilon
    var log_det = D64_ZERO
    var rank = 0
    for i in range(n):  # small-loop(the dimensions)
        var value = _get_d(f, a + 2 * (i * n + i))
        if dgt(value, least):
            rank += 1
            log_det = dadd(log_det, dlog(value))
            _put_d(f, scales + 2 * i, ddiv(D64_ONE, dsqrt(value)))
        else:
            if disnan(value) or dlt(value, dneg(least)):
                log_det = D64_NAN
            _put_d(f, scales + 2 * i, dneg(dmul(dfrom_int(1000), least)))
    _put_d(f, answer, log_det)
    _put_d(f, answer + 2, dfrom_int(rank))


@always_inline
def _round_pair(m: Int, r: Int, k: Int) -> SIMD[DType.int64, 2]:
    """Pair k of round r of a round robin of m places (m even): every two places meet once in the m - 1 rounds, and the
    m / 2 pairs of a round share no place. The smaller place first."""
    var i = r
    var j = m - 1
    if k > 0:
        i = (r + k) % (m - 1)
        j = (r - k + m - 1) % (m - 1)
    return SIMD[DType.int64, 2](Int64(min(i, j)), Int64(max(i, j)))


def sh_jacobi_unit(t: Int, f: FP, q: IP):
    """q = [PART, A, n, V, ROOM, DONE, r, SCALE, OUT]: `sh_eigen_unit`'s rotations for a matrix whose sweeps are too long for one
    unit (audit w1092b), those of one round of a round robin side by side. ROOM holds 4 n words, DONE one float64 that is 1 once
    a sweep began with nothing to turn: the parts after it return at once. PART:
      SHJ_START    t = i n + j: V the identity, A's upper triangle its lower one's (the lower triangle is read, as SciPy's);
      SHJ_REACH    t = i: row i's largest element right of the diagonal and its diagonal one, in absolute value, at ROOM;
      SHJ_CHECK    t = 0: DONE;
      SHJ_TURN     t = k: the cosine and sine that bring pair k's element to 0, at ROOM;
      SHJ_ROWS     t = k n + c: the pair's two rows of A at column c;
      SHJ_COLUMNS  t = 2 k n + c: the pair's two columns of A at row c, or (c >= n) of V at row c - n;
      SHJ_END      t = 0: the scales, the determinant and the rank.
    A pair writes its own two rows, then its own two columns, so the units of a part meet nowhere."""
    var part = p(q, 0)
    var a = p(q, 1)
    var n = p(q, 2)
    var v = p(q, 3)
    var room = p(q, 4)
    var done = p(q, 5)
    if part == SHJ_START:
        var i = t // n
        var j = t - i * n
        _put_d(f, v + 2 * t, D64_ONE if i == j else D64_ZERO)
        if j > i:
            _put_d(f, a + 2 * t, _get_d(f, a + 2 * (j * n + i)))
        if t == 0:
            _put_d(f, done, D64_ZERO)
        return
    if part == SHJ_END:
        _eigen_answers(f, a, n, p(q, 8), p(q, 7))
        return
    if not deq(_get_d(f, done), D64_ZERO):
        return
    if part == SHJ_REACH:
        var off = D64_ZERO
        for j in range(t + 1, n):  # the elements right of the diagonal
            off = dmax(off, dabs(_get_d(f, a + 2 * (t * n + j))))
        _put_d(f, room + 4 * t, off)
        _put_d(f, room + 4 * t + 2, dabs(_get_d(f, a + 2 * (t * n + t))))
        return
    if part == SHJ_CHECK:
        var off = D64_ZERO
        var on = D64_ZERO
        for i in range(n):  # the rows
            off = dmax(off, _get_d(f, room + 4 * i))
            on = dmax(on, _get_d(f, room + 4 * i + 2))
        if dle(off, dmul(_dk[1e-17](), on)):
            _put_d(f, done, D64_ONE)
        return
    var each = 1 if part == SHJ_TURN else (n if part == SHJ_ROWS else 2 * n)
    var k = t // each
    var c = t - k * each
    var pair = _round_pair(n + n % 2, p(q, 6), k)
    var i = Int(pair[0])
    var j = Int(pair[1])
    if j >= n:  # (an odd dimension: one place of the round robin is empty)
        return
    if part == SHJ_TURN:
        var x = _get_d(f, a + 2 * (i * n + j))
        var turn = SIMD[DType.uint64, 2](D64_ONE, D64_ZERO)
        if not deq(x, D64_ZERO):
            turn = dsym_rotation(_get_d(f, a + 2 * (i * n + i)), _get_d(f, a + 2 * (j * n + j)), x)
        _put_d(f, room + 4 * k, turn[0])
        _put_d(f, room + 4 * k + 2, turn[1])
        return
    var co = _get_d(f, room + 4 * k)
    var si = _get_d(f, room + 4 * k + 2)
    var one = a + 2 * (i * n + c)
    var two = a + 2 * (j * n + c)
    if part == SHJ_COLUMNS:
        # (row c of A, or row c - n of V)
        var row = (a + 2 * c * n) if c < n else (v + 2 * (c - n) * n)
        one = row + 2 * i
        two = row + 2 * j
    var x1 = _get_d(f, one)
    var x2 = _get_d(f, two)
    _put_d(f, one, D64_ZERO if part == SHJ_COLUMNS and c == j else dsub(dmul(co, x1), dmul(si, x2)))
    _put_d(f, two, D64_ZERO if part == SHJ_COLUMNS and c == i else dadd(dmul(si, x1), dmul(co, x2)))


# ---------------------------------------------------------------- multivariate_normal, multivariate_t


def sh_square_unit(t: Int, f: FP, q: IP):
    """q = [X, MEAN, L, n, ROOM, OUT]; t = point. The square of the length of L^-1 (x - m), by substitution in the point's n
    words of ROOM."""
    var n = p(q, 3)
    var z = p(q, 4) + 2 * t * n
    var s = D64_ZERO
    for i in range(n):  # the dimensions
        var r = dsub(_get_d(f, p(q, 0) + 2 * (t * n + i)), _get_d(f, p(q, 1) + 2 * i))
        for j in range(i):  # the dimensions before
            r = trsm_term_d64(_get_d(f, p(q, 2) + 2 * (i * n + j)), _get_d(f, z + 2 * j), r)
        r = ddiv(r, _get_d(f, p(q, 2) + 2 * (i * n + i)))
        _put_d(f, z + 2 * i, r)
        s = dadd(s, dmul(r, r))
    _put_d(f, p(q, 5) + 2 * t, s)


def sh_square_singular_unit(t: Int, f: FP, q: IP):
    """q = [X, MEAN, V, n, SCALE, OUT]; t = point. The same by the pseudo-inverse of `sh_eigen_unit`: infinite for a point off
    the span of the vectors kept."""
    var n = p(q, 3)
    var s = D64_ZERO
    var off = D64_ZERO
    var bound = D64_INF
    for k in range(n):  # the vectors
        var r = D64_ZERO
        for i in range(n):  # the dimensions
            var e = dsub(_get_d(f, p(q, 0) + 2 * (t * n + i)), _get_d(f, p(q, 1) + 2 * i))
            r = dadd(r, dmul(e, _get_d(f, p(q, 2) + 2 * (i * n + k))))
        var scale = _get_d(f, p(q, 4) + 2 * k)
        if dgt(scale, D64_ZERO):
            r = dmul(r, scale)
            s = dadd(s, dmul(r, r))
        else:
            bound = dneg(scale)
            off = dadd(off, dmul(r, r))
    if dgt(off, D64_ZERO) and not dlt(dsqrt(off), bound):
        s = D64_INF
    _put_d(f, p(q, 5) + 2 * t, s)


@always_inline
def _elliptic_constants(f: FP, dst: Int, logdet: D64, rank: D64, df: D64):
    """What the log density reads at every point, two words at `dst`: the normal one's constant for df 0 (or infinite), else Student's and
    the factor of its logarithm, (df + rank) / 2."""
    var both = dmul(D64_HALF, dadd(df, rank))
    var r = dadd(dmul(rank, _LOG_2PI), logdet)
    if not (deq(df, D64_ZERO) or deq(df, D64_INF)):
        r = dsub(sd_gammaln(both), sd_gammaln(dmul(D64_HALF, df)))
        r = dsub(r, dmul(dmul(D64_HALF, rank), dadd(dlog(df), _LOG_PI)))
        r = dsub(r, dmul(D64_HALF, logdet))
    _put_d(f, dst, r)
    _put_d(f, dst + 2, both)


@always_inline
def _elliptic_log(square: D64, constant: D64, both: D64, df: D64) -> D64:
    """The log density at the squared distance, by `_elliptic_constants`' two words: the normal one for df 0 (or infinite), else
    Student's."""
    if deq(square, D64_INF):
        return D64_NEG_INF
    if deq(df, D64_ZERO) or deq(df, D64_INF):
        return dneg(dmul(D64_HALF, dadd(constant, square)))
    return dsub(constant, dmul(both, dlog(dadd(D64_ONE, ddiv(square, df)))))


def sh_elliptic_unit(t: Int, f: FP, q: IP):
    """q = [SQUARES, CONSTANTS, DF, LOG, OUT]; t = point. The density, or (LOG) its logarithm; CONSTANTS: `sh_elliptic_entropy_unit`'s."""
    var r = _elliptic_log(_get_d(f, p(q, 0) + 2 * t), _get_d(f, p(q, 1)), _get_d(f, p(q, 1) + 2), _get_d(f, p(q, 2)))
    if p(q, 3) == 0:
        r = D64_ZERO if deq(r, D64_NEG_INF) else dexp(r)
    _put_d(f, p(q, 4) + 2 * t, r)


def sh_elliptic_entropy_unit(t: Int, f: FP, q: IP):
    """q = [DET, DF, OUT, DENSITY]; t = 0. The differential entropy: (r (log 2 pi + 1) + log det) / 2, or Student's; or (DENSITY 1) what
    the density reads at every point (`_elliptic_constants`: two words at OUT), formed once a call."""
    var logdet = _get_d(f, p(q, 0))
    var rank = _get_d(f, p(q, 0) + 2)
    var df = _get_d(f, p(q, 1))
    if p(q, 3) != 0:
        _elliptic_constants(f, p(q, 2), logdet, rank, df)
        return
    var r = dmul(D64_HALF, dadd(dmul(rank, dadd(_LOG_2PI, D64_ONE)), logdet))
    var many = ddiv(dmul(dfrom_int(400), rank), dadd(dlog(dmax(rank, D64_ONE)), D64_ONE))
    if dgt(df, D64_ZERO) and not dlt(df, many):
        # (from here on the functions below lose their digits against one another: the first terms in 1 / df, SciPy's rule)
        if dlt(df, D64_INF):
            var d2 = dmul(rank, rank)
            var x = ddiv(D64_ONE, df)
            var c4 = dsub(dadd(dmul(dmul(dfrom_int(-3), d2), rank), dmul(dfrom_int(8), d2)), dfrom_int(8))
            var c5 = dadd(dsub(dmul(dmul(dfrom_int(3), d2), rank), dmul(dfrom_int(10), d2)), dfrom_int(16))
            var tail = ddiv(dmul(d2, c5), dfrom_int(30))
            tail = dadd(ddiv(dmul(rank, c4), dfrom_int(24)), dmul(x, tail))
            tail = dadd(ddiv(dmul(d2, dsub(rank, D64_TWO)), dfrom_int(6)), dmul(x, tail))
            tail = dadd(ddiv(dmul(rank, dsub(D64_TWO, rank)), dfrom_int(4)), dmul(x, tail))
            r = dadd(r, dmul(x, dadd(rank, dmul(x, tail))))
    elif dgt(df, D64_ZERO):
        var half = dmul(D64_HALF, df)
        var both = dmul(D64_HALF, dadd(df, rank))
        r = dsub(sd_gammaln(half), sd_gammaln(both))
        r = dadd(r, dmul(dmul(D64_HALF, rank), dadd(dlog(df), _LOG_PI)))
        r = dadd(r, dmul(both, dsub(sd_digamma(both), sd_digamma(half))))
        r = dadd(r, dmul(D64_HALF, logdet))
    _put_d(f, p(q, 2), r)


def sh_normal_unit(t: Int, f: FP, q: IP):
    """q = [n, DF, SEED, OUT]; t = s (n + 1) + j. Normal draw j < n of sample s; the n-th word is what divides the sample: the
    root of a chi-square draw over its degrees of freedom for a t distribution, else 1."""
    var w = p(q, 0) + 1
    var s = t // w
    var j = t - s * w
    var df = _get_d(f, p(q, 1))
    var r = D64_ONE
    if j < w - 1:
        r = sd_ndtri(sh_uniform(_get_d(f, p(q, 2)), s, j))
    elif dgt(df, D64_ZERO) and dlt(df, D64_INF):
        var half = dmul(D64_HALF, df)
        r = dsqrt(ddiv(d_gammaincinv(half, sh_uniform(_get_d(f, p(q, 2)), s, j)), half))
    _put_d(f, p(q, 3) + 2 * t, r)


def sh_elliptic_draw_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, L, n, DRAWS, SCALE, OUT, VECTORS]; t = s n + i. Coordinate i of sample s: m + L z over the sample's divisor
    (`sh_normal_unit`). VECTORS 0: L the lower factor; else L holds the vectors of `sh_eigen_unit` and SCALE their scales, an
    eigenvalue taken for 0 adding nothing."""
    var n = p(q, 2)
    var s = t // n
    var i = t - s * n
    var z = p(q, 3) + 2 * s * (n + 1)
    var r = D64_ZERO
    for j in range(i + 1 if p(q, 6) == 0 else n):  # the dimensions
        var part = dmul(_get_d(f, p(q, 1) + 2 * (i * n + j)), _get_d(f, z + 2 * j))
        if p(q, 6) != 0:
            var scale = _get_d(f, p(q, 4) + 2 * j)
            if not dgt(scale, D64_ZERO):
                continue
            part = ddiv(part, scale)
        r = dadd(r, part)
    _put_d(f, p(q, 5) + 2 * t, dadd(_get_d(f, p(q, 0) + 2 * i), ddiv(r, _get_d(f, z + 2 * n))))


def sh_roots_unit(t: Int, f: FP, q: IP):
    """q = [OUT, w, SEED]; t < w = variables + 1: the fractional part of the root of the (t + 1)-th prime, the lattice's
    generator; then w shifts for each of the SH_SHIFTS lattices."""
    if t >= p(q, 1):
        var u = t - p(q, 1)
        _put_d(f, p(q, 0) + 2 * t, sh_uniform(_get_d(f, p(q, 2)), u // p(q, 1), u % p(q, 1)))
        return
    var found = 0
    var c = 1
    while found <= t:  # small-loop(the numbers up to the prime: a few thousand for the largest dimension)
        c += 1
        var prime = True
        var d = 2
        while d * d <= c:  # small-loop(trial divisors)
            if c % d == 0:
                prime = False
                break
            d += 1
        if prime:
            found += 1
    var root = dsqrt(dfrom_int(c))
    _put_d(f, p(q, 0) + 2 * t, dsub(root, dfloor(root)))


@always_inline
def _lattice(k: Int, root: D64, shift: D64) -> D64:
    """Point k (from 1) of a shifted lattice in one variable, after the baker's map, within (0, 1)."""
    var x = dadd(dmul(dfrom_int(k), root), shift)
    x = dsub(x, dfloor(x))
    x = dabs(dsub(dmul(D64_TWO, x), D64_ONE))
    return dmin(dmax(x, _dk[1e-16]()), _dk[0.9999999999999999]())


def sh_own_unit(t: Int, f: FP, q: IP):
    """q = [L, n, SRC, FORM, OUT]; t = row of a semidefinite matrix's factor. An int word: the row itself where its pivot is
    not 0; else the last variable the row's own is made of, whose bounds take the row's, or -1 for a row of 0s. What
    rounding left of a coefficient of 0 is made 0."""
    var n = p(q, 1)
    var row = p(q, 0) + 2 * t * n
    var own = t
    if not dgt(_get_d(f, row + 2 * t), D64_ZERO):
        own = -1
        var least = dmul(_dk[1e-10](), dsqrt(_diagonal(f, p(q, 2), p(q, 3), n, t)))
        for j in range(t):  # the variables before
            if dgt(dabs(_get_d(f, row + 2 * j)), least):
                own = j
            else:
                _put_d(f, row + 2 * j, D64_ZERO)
    sti(f, p(q, 4) + t, own)


@always_inline
def _bound(b: D64, wide: D64, s: D64, e: D64) -> D64:
    """(b wide - s) / e, for an infinite b that infinity, turned by a negative e."""
    if deq(dabs(b), D64_INF):
        return dneg(b) if dlt(e, D64_ZERO) else b
    return ddiv(dsub(dmul(b, wide), s), e)


@always_inline
def _cube[SINGULAR: Bool](t: Int, f: FP, q: IP):
    """q = [LOWER, UPPER, L, n, DF, ROOTS, ROOM, OUT, DONE, RUN, FIRST, OWN]; t = (c SH_SHIFTS + h) SH_RUNS + u. For the box c
    (LOWER, UPPER: n bounds less the mean each) the sum of the integrand over run u of shift h's points, RUN of them from
    FIRST + u RUN on; the unit's n words of ROOM hold the variables so far. Nothing for a box that is DONE.
    SINGULAR: a variable whose pivot is 0 is a sum of those before it (OWN, `sh_own_unit`): its bounds are bounds of the last
    of them, so the integrand stays smooth, and the integral is over the support."""
    var n = p(q, 3)
    var u = t % SH_RUNS
    var h = t // SH_RUNS % SH_SHIFTS
    var c = t // SH_RUNS // SH_SHIFTS
    if ldi(f, p(q, 8) + c) != 0:
        return
    var run = p(q, 9)
    var first = p(q, 10) + u * run + 1
    var own = p(q, 11)
    var df = _get_d(f, p(q, 4))
    var half = dmul(D64_HALF, df)
    var student = dgt(df, D64_ZERO) and dlt(df, D64_INF)
    var roots = p(q, 5)
    var shifts = roots + 2 * (h + 1) * (n + 1)
    var room = p(q, 6) + 2 * t * n
    var total = D64_ZERO
    for k in range(first, first + run):  # one run's points
        var wide = D64_ONE
        if student:
            var x = _lattice(k, _get_d(f, roots + 2 * n), _get_d(f, shifts + 2 * n))
            wide = dsqrt(ddiv(d_gammaincinv(half, x), half))
        var value = D64_ONE
        for i in range(n):  # the variables
            var a = _get_d(f, p(q, 0) + 2 * (c * n + i))
            var b = _get_d(f, p(q, 1) + 2 * (c * n + i))
            comptime if SINGULAR:
                if ldi(f, own + i) != i:
                    _put_d(f, room + 2 * i, D64_ZERO)
                    if ldi(f, own + i) < 0 and (dgt(a, D64_ZERO) or dlt(b, D64_ZERO)):  # (it is its mean)
                        value = D64_ZERO
                        break
                    continue
            var s = D64_ZERO
            for j in range(i):  # the variables before
                s = dadd(s, dmul(_get_d(f, p(q, 2) + 2 * (i * n + j)), _get_d(f, room + 2 * j)))
            var d = _get_d(f, p(q, 2) + 2 * (i * n + i))
            var from_ = _bound(a, wide, s, d)
            var upto = _bound(b, wide, s, d)
            comptime if SINGULAR:
                for r in range(i + 1, n):  # the rows that end in this variable
                    if ldi(f, own + r) != i:
                        continue
                    var before = D64_ZERO
                    for j in range(i):  # the variables before
                        before = dadd(before, dmul(_get_d(f, p(q, 2) + 2 * (r * n + j)), _get_d(f, room + 2 * j)))
                    var e = _get_d(f, p(q, 2) + 2 * (r * n + i))
                    var one = _bound(_get_d(f, p(q, 0) + 2 * (c * n + r)), wide, before, e)
                    var other = _bound(_get_d(f, p(q, 1) + 2 * (c * n + r)), wide, before, e)
                    if dgt(one, other):
                        var held = one
                        one = other
                        other = held
                    if dgt(one, from_) or disnan(one):  # (a NaN stays)
                        from_ = one
                    if dlt(other, upto) or disnan(other):
                        upto = other
            # (plain tails: the bounds are rounded quotients)
            var low = D64_ZERO if deq(from_, D64_NEG_INF) else sd_ndtr(from_)
            var high = D64_ONE if deq(upto, D64_INF) else sd_ndtr(upto)
            var inside = dsub(high, low)
            comptime if SINGULAR:
                if dlt(inside, D64_ZERO):  # (bounds that leave nothing between them)
                    inside = D64_ZERO
            value = dmul(value, inside)
            if deq(value, D64_ZERO) or i == n - 1:
                break
            var x = _lattice(k, _get_d(f, roots + 2 * i), _get_d(f, shifts + 2 * i))
            var at = dmin(dmax(dadd(low, dmul(x, inside)), _dk[1e-300]()), _dk[0.9999999999999999]())
            _put_d(f, room + 2 * i, sd_ndtri(at))
        total = dadd(total, value)
    _put_d(f, p(q, 7) + 2 * t, total)


def sh_cube_add_unit(t: Int, f: FP, q: IP):
    """q = [PARTS, SUMS, DONE, FIRST]; t = c SH_SHIFTS + h. The runs' sums (PARTS) added to shift h's over all its points so
    far, or (FIRST 0) begun with them."""
    if ldi(f, p(q, 2) + t // SH_SHIFTS) != 0:
        return
    var s = D64_ZERO if p(q, 3) == 0 else _get_d(f, p(q, 1) + 2 * t)
    for u in range(SH_RUNS):  # small-loop(the runs)
        s = dadd(s, _get_d(f, p(q, 0) + 2 * (t * SH_RUNS + u)))
    _put_d(f, p(q, 1) + 2 * t, s)


def sh_cube_mean_unit(t: Int, f: FP, q: IP):
    """q = [SUMS, OUT, SIGN, DONE, COUNT, EPS]; t = box. The mean over the box's shifts, COUNT points each, times the box's sign,
    held to [-1, 1]; and the box DONE where three standard errors of the shifts' means are within the greater of EPS[0] and
    EPS[1] times the mean (Genz's estimate, SciPy's), or where it is no number."""
    if ldi(f, p(q, 3) + t) != 0:
        return
    var count = dfrom_int(p(q, 4))
    var s = D64_ZERO
    for h in range(SH_SHIFTS):  # small-loop(the shifts)
        s = dadd(s, _get_d(f, p(q, 0) + 2 * (t * SH_SHIFTS + h)))
    var mean = ddiv(s, dmul(dfrom_int(SH_SHIFTS), count))
    var spread = D64_ZERO
    for h in range(SH_SHIFTS):  # small-loop(the shifts)
        var e = dsub(ddiv(_get_d(f, p(q, 0) + 2 * (t * SH_SHIFTS + h)), count), mean)
        spread = dadd(spread, dmul(e, e))
    var error = dmul(dfrom_int(3), dsqrt(ddiv(spread, dfrom_int(SH_SHIFTS * (SH_SHIFTS - 1)))))
    var allowed = dmax(_get_d(f, p(q, 5)), dmul(_get_d(f, p(q, 5) + 2), dabs(mean)))
    s = dmul(mean, _get_d(f, p(q, 2) + 2 * t))
    _put_d(f, p(q, 1) + 2 * t, D64_NAN if disnan(s) else dmin(dmax(s, dneg(D64_ONE)), D64_ONE))
    if disnan(s) or not dgt(error, allowed):
        sti(f, p(q, 3) + t, 1)


def sh_check_unit(t: Int, f: FP, q: IP):
    """q = [UPPER, LOWER, POINTS, MEAN, n, SIDES, SIGN, BOUNDS, DONE]; t = box. The box of point t (POINTS, its upper corner) and
    the lower corner (SIDES 1: LOWER one for all, 2: one a point, 0: none), less the mean, each side put in order: a side
    whose ends are the wrong way round changes the box's sign (SciPy's rule). DONE begins at 0."""
    sti(f, p(q, 8) + t, 0)
    var n = p(q, 4)
    var sign = D64_ONE
    for i in range(n):  # the dimensions
        var m = _get_d(f, p(q, 3) + 2 * i)
        var b = dsub(_get_d(f, p(q, 2) + 2 * (t * n + i)), m)
        var a = D64_NEG_INF
        if p(q, 5) != 0:
            a = dsub(_get_d(f, p(q, 7) + 2 * ((t * n if p(q, 5) == 2 else 0) + i)), m)
        if dlt(b, a):
            var held = a
            a = b
            b = held
            sign = dneg(sign)
        _put_d(f, p(q, 0) + 2 * (t * n + i), b)
        _put_d(f, p(q, 1) + 2 * (t * n + i), a)
    _put_d(f, p(q, 6) + 2 * t, sign)


# ---------------------------------------------------------------- vonmises_fisher (lane w769)
#
# The density at a unit vector x of n coordinates is c exp(kappa m'x), c = kappa^v / ((2 pi)^(n/2) I_v(kappa)), v = n/2 - 1.
# I_v is taken with its exponent apart (core/special_bessel_d64.mojo `_ik`), so no order and no kappa leaves float64's range.


#
# ONE SITE IN AN APPLE KERNEL (lane w953 round 5, 2026-12-27; core/special_bessel_d64.mojo's module note): the Mojo compiler's Metal
# path inlines every call, and I_v is some 416,000 instructions a site. There the two orders of the resultant are two turns at one
# site (`_ik_two`), and the fit's bracket ends and Newton's steps are turns at one site of the resultant. On every column the
# constant's I_v is the resultant's lower order, read once (`_fisher_parts`: the same call on the same operands, so the same bits,
# one evaluation fewer). Nothing is added off Apple.


@always_inline
def _ik_order[ONE_SITE: Bool](v: D64, x: D64, turn: Int) -> SIMD[DType.uint64, 4]:
    """I at the order v (turn 0) or v + 1 (turn 1), `_ik`'s four words: ONE BODY of `_ik_two`'s read (lane w961). ONE_SITE: by
    I_v's inlined function, for a loop's turns in an Apple kernel; elsewhere `turn` is a compile-time word."""
    var at = dadd(v, D64_ONE) if turn == 1 else v
    comptime if ONE_SITE:
        return _ik_inlined[True, True](at, x, False)
    else:
        return _ik[True](at, x, False)


@always_inline
def _ik_two[ONE_SITE: Bool](v: D64, x: D64) -> SIMD[DType.uint64, 4]:
    """(a, d, a', d') with I_v(x) exp(-x) = a exp(d) and I_(v+1)(x) exp(-x) = a' exp(d'): the two reads of `_ik_order`, as an
    Apple kernel takes them (ONE_SITE: two turns of a run-time loop at one site) or as every other column does (a
    compile-time loop: two calls with the turn written out). The same words (checks/native_tests/one_site_forms.mojo)."""
    var low = SIMD[DType.uint64, 4](D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO)
    var high = SIMD[DType.uint64, 4](D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO)
    comptime if ONE_SITE:
        for turn in range(2):  # small-loop(the two orders)
            var pair = _ik_order[True](v, x, turn)
            if turn == 1:
                high = pair
                break
            low = pair
    else:
        low = _ik_order[False](v, x, 0)
        high = _ik_order[False](v, x, 1)
    return SIMD[DType.uint64, 4](low[0], low[1], high[0], high[1])


@always_inline
def _fisher_parts[ONE_SITE: Bool](v: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(log(I_v(x) exp(-x)), I_(v+1)(x) / I_v(x)), x > 0: the constant's Bessel function and the resultant, which read I_v once.
    Below 1e-10 each is its series' first term, which is all of it."""
    if dlt(x, _dk[1e-10]()):
        return SIMD[DType.uint64, 2](
            dsub(dsub(dmul(v, dlog(dmul(D64_HALF, x))), sd_gammaln(dadd(v, D64_ONE))), x),
            ddiv(x, dmul(D64_TWO, dadd(v, D64_ONE))),
        )
    var two = _ik_two[ONE_SITE](v, x)
    return SIMD[DType.uint64, 2](dadd(dlog(two[0]), two[1]), dmul(ddiv(two[2], two[0]), dexp(dsub(two[3], two[1]))))


@always_inline
def _resultant[ONE_SITE: Bool](v: D64, x: D64) -> D64:
    """I_(v+1)(x) / I_v(x): the length of the mean of the distribution."""
    if dlt(x, _dk[1e-10]()):
        return ddiv(x, dmul(D64_TWO, dadd(v, D64_ONE)))
    var two = _ik_two[ONE_SITE](v, x)
    return dmul(ddiv(two[2], two[0]), dexp(dsub(two[3], two[1])))


@always_inline
def _fisher_start(r: D64, s: D64, n: Int, low: D64, high: D64) -> D64:
    """Newton's first kappa for the resultant r (s its square): r (n - r^2) / (1 - r^2), or the bracket's middle in the logarithm
    where that leaves it."""
    var kappa = ddiv(dmul(r, dsub(dfrom_int(n), s)), dsub(D64_ONE, s))
    if not (dgt(kappa, low) and dlt(kappa, high)):
        kappa = dsqrt(dmul(low, high))
    return kappa


@always_inline
def _fisher_step(a: D64, r: D64, n: Int, mut kappa: D64, mut low: D64, mut high: D64) -> Bool:
    """One of Newton's steps from kappa, whose resultant is a, towards the resultant r; True where the steps end."""
    var e = dsub(a, r)
    if deq(e, D64_ZERO):
        return True
    if dgt(e, D64_ZERO):
        high = kappa
    else:
        low = kappa
    var slope = dsub(dsub(D64_ONE, dmul(a, a)), ddiv(dmul(dfrom_int(n - 1), a), kappa))
    var next = dsub(kappa, ddiv(e, slope))
    if not (dgt(slope, D64_ZERO) and dgt(next, low) and dlt(next, high)):
        next = dsqrt(dmul(low, high))
    var step = dabs(dsub(next, kappa))
    kappa = next
    return dle(step, dmul(_dk[4.440892098500626e-16](), kappa))


@always_inline
def _fisher_turn[ONE_SITE: Bool](turn: Int, v: D64, r: D64, s: D64, n: Int, mut kappa: D64, mut low: D64, mut high: D64,
                                 mut outside: Bool) -> Bool:
    """One read of the resultant at kappa for `_fisher_kappa`, ONE BODY (lane w961; the bracket's two reads and Newton's stood a
    second time for the other columns): turn 0 the bracket's lower end (r below its resultant: `outside`), turn 1 its upper
    end and then Newton's start, every later turn one of Newton's steps. True where the turns end."""
    var a = _resultant[ONE_SITE](v, kappa)
    if turn == 0:
        if not dle(a, r):
            outside = True
            return True
        kappa = high
        return False
    if turn == 1:
        if not dle(r, a):
            outside = True
            return True
        kappa = _fisher_start(r, s, n, low, high)
        return False
    return _fisher_step(a, r, n, kappa, low, high)


@always_inline
def _fisher_kappa[ONE_SITE: Bool](v: D64, r: D64, s: D64, n: Int) -> D64:
    """`sh_fisher_fit_unit`'s kappa for the resultant r (s its square) at the order v of n coordinates; NaN outside the bracket.
    The reads are `_fisher_turn`'s: in an Apple kernel (ONE_SITE; the note above `_ik_two`) turns of one loop at one site of the
    resultant; on every other column the bracket's two with the turn written out, then Newton's loop: the same calls on the
    same operands in the same order (checks/native_tests/one_site_forms.mojo compares the two)."""
    var low = _dk[1e-8]()
    var high = _dk[1e9]()
    var kappa = low
    var outside = False
    comptime if ONE_SITE:
        for turn in range(202):  # small-loop(the bracket's two ends, then Newton's steps)
            if _fisher_turn[True](turn, v, r, s, n, kappa, low, high, outside):
                break
    else:
        if not _fisher_turn[False](0, v, r, s, n, kappa, low, high, outside):
            if not _fisher_turn[False](1, v, r, s, n, kappa, low, high, outside):
                for _ in range(200):  # small-loop(Newton's steps)
                    if _fisher_turn[False](2, v, r, s, n, kappa, low, high, outside):
                        break
    return D64_NAN if outside else kappa


@always_inline
def _fisher_order(n: Int) -> D64:
    return dsub(dmul(D64_HALF, dfrom_int(n)), D64_ONE)


def sh_fisher_norm_unit(t: Int, f: FP, q: IP):
    """q = [KAPPA, n, OUT]; t = 0. log c + kappa, and the differential entropy, kappa (1 - the resultant) less it."""
    var n = p(q, 1)
    var kappa = _get_d(f, p(q, 0))
    var v = _fisher_order(n)
    var r = dsub(dmul(v, dlog(kappa)), dmul(dmul(D64_HALF, dfrom_int(n)), _LOG_2PI))
    var parts: SIMD[DType.uint64, 2]
    comptime if is_apple_gpu():
        parts = _fisher_parts[True](v, kappa)
    else:
        parts = _fisher_parts[False](v, kappa)
    r = dsub(r, parts[0])
    _put_d(f, p(q, 2), r)
    _put_d(f, p(q, 2) + 2, dsub(dmul(kappa, dsub(D64_ONE, parts[1])), r))


def sh_fisher_unit_unit(t: Int, f: FP, q: IP):
    """q = [X, n, FLAGS, KEEP, OUT]; t = row. FLAGS[t], a float32 word: 1 where the row is no unit vector (within numpy.allclose's
    1.001e-5), else 0. KEEP: the row over its length at OUT."""
    var n = p(q, 1)
    var row = p(q, 0) + 2 * t * n
    var s = D64_ZERO
    for i in range(n):  # the coordinates
        var x = _get_d(f, row + 2 * i)
        s = dadd(s, dmul(x, x))
    s = dsqrt(s)
    st(f, p(q, 2) + t, Float32(0.0) if dle(dabs(dsub(s, D64_ONE)), _dk[1.001e-5]()) else Float32(1.0))
    if p(q, 3) != 0:
        for i in range(n):  # the coordinates
            _put_d(f, p(q, 4) + 2 * (t * n + i), ddiv(_get_d(f, row + 2 * i), s))


def sh_fisher_unit(t: Int, f: FP, q: IP):
    """q = [X, MU, n, KAPPA, NORM, LOG, OUT]; t = point. The density, or (LOG) its logarithm: kappa (m'x - 1) and the constant
    of `sh_fisher_norm_unit`."""
    var n = p(q, 2)
    var s = D64_ZERO
    for i in range(n):  # the coordinates
        s = dadd(s, dmul(_get_d(f, p(q, 1) + 2 * i), _get_d(f, p(q, 0) + 2 * (t * n + i))))
    var r = dadd(dmul(_get_d(f, p(q, 3)), dsub(s, D64_ONE)), _get_d(f, p(q, 4)))
    _put_d(f, p(q, 6) + 2 * t, r if p(q, 5) != 0 else dexp(r))


def sh_fisher_height_unit(t: Int, f: FP, q: IP):
    """q = [n, KAPPA, SEED, DRAWS]; t = sample. Word n - 1 of the sample's n words of DRAWS (its others are normal draws,
    `sh_normal_unit`): w = 1 - m'x of the draw. In three dimensions its quantile; else Wood's rejection (1994) from a beta
    draw z of m/2, m/2, m = n - 1: with b = m / (2 kappa + sqrt(4 kappa^2 + m^2)) the candidate w = 2 b z / (1 - (1 - b) z), kept
    where a uniform's logarithm is below kappa (2 b / (1 + b) - w) + m log((2 b + (1 - b) w) (1 + b) / (4 b)). His words with 1 - w
    for w lose the digits of a large kappa; these do not."""
    var n = p(q, 0)
    var kappa = _get_d(f, p(q, 1))
    var seed = _get_d(f, p(q, 2))
    var w = D64_ZERO
    if n == 3:
        w = dneg(ddiv(sd_log1p(dmul(sh_uniform(seed, t, n), sd_expm1(dmul(dneg(D64_TWO), kappa)))), kappa))
    else:
        var m = dfrom_int(n - 1)
        var half = dmul(D64_HALF, m)
        var two = dmul(D64_TWO, kappa)
        var b = ddiv(m, dadd(two, dsqrt(dadd(dmul(two, two), dmul(m, m)))))
        var rest = dsub(D64_ONE, b)
        var twice = dmul(D64_TWO, b)
        var node = ddiv(twice, dadd(D64_ONE, b))
        var scale = ddiv(dadd(D64_ONE, b), dmul(D64_TWO, twice))
        for k in range(_FISHER_TRIES):  # small-loop(the candidates: two or three)
            var z = d_betaincinv(half, half, sh_uniform(seed, t, n + 2 * k))
            w = ddiv(dmul(twice, z), dsub(D64_ONE, dmul(rest, z)))
            var level = dmul(m, dlog(dmul(dadd(twice, dmul(rest, w)), scale)))
            if dle(dlog(sh_uniform(seed, t, n + 2 * k + 1)), dadd(dmul(kappa, dsub(node, w)), level)):
                break
    _put_d(f, p(q, 3) + 2 * (t * n + n - 1), dmin(dmax(w, D64_ZERO), D64_TWO))


def sh_fisher_draw_unit(t: Int, f: FP, q: IP):
    """q = [MU, n, DRAWS, OUT]; t = sample. The unit vector (1 - w, sqrt(w (2 - w)) g / |g|) of the sample's w and normal draws g,
    turned so that (1, 0, ..) comes to MU: by the reflection that takes it there, or, for a first coordinate of MU not below
    0, by minus the one that takes it to -MU (no digits lost between two near vectors)."""
    var n = p(q, 1)
    var row = p(q, 2) + 2 * t * n
    var out_ = p(q, 3) + 2 * t * n
    var w = _get_d(f, row + 2 * (n - 1))
    var s = D64_ZERO
    for i in range(n - 1):  # the coordinates across
        var g = _get_d(f, row + 2 * i)
        s = dadd(s, dmul(g, g))
    var across = ddiv(dsqrt(dmul(w, dsub(D64_TWO, w))), dsqrt(s))
    var turned = not dlt(_get_d(f, p(q, 0)), D64_ZERO)
    var along = dsub(D64_ONE, w)
    var inner = D64_ZERO
    var square = D64_ZERO
    for i in range(n):  # the coordinates
        var x = along if i == 0 else dmul(across, _get_d(f, row + 2 * (i - 1)))
        var v = _get_d(f, p(q, 0) + 2 * i)
        if not turned:
            v = dneg(v)
        if i == 0:
            v = dadd(v, D64_ONE)
        inner = dadd(inner, dmul(v, x))
        square = dadd(square, dmul(v, v))
    var c = ddiv(dmul(D64_TWO, inner), square)
    for i in range(n):  # the coordinates
        var x = along if i == 0 else dmul(across, _get_d(f, row + 2 * (i - 1)))
        var v = _get_d(f, p(q, 0) + 2 * i)
        if not turned:
            v = dneg(v)
        if i == 0:
            v = dadd(v, D64_ONE)
        var y = dsub(x, dmul(c, v))
        _put_d(f, out_ + 2 * i, dneg(y) if turned else y)


def sh_fisher_sum_unit(t: Int, f: FP, q: IP):
    """q = [SRC, ROWS, n, OUT]; t = b n + j. The sum of column j over the rows b SH_ROWS .. (b + 1) SH_ROWS of a table of n columns."""
    var n = p(q, 2)
    var b = t // n
    var j = t - b * n
    var s = D64_ZERO
    for i in range(b * SH_ROWS, min((b + 1) * SH_ROWS, p(q, 1))):  # one block's rows
        s = dadd(s, _get_d(f, p(q, 0) + 2 * (i * n + j)))
    _put_d(f, p(q, 3) + 2 * t, s)


def sh_fisher_fit_unit(t: Int, f: FP, q: IP):
    """q = [SUM, n, COUNT, OUT]; t = 0. The mean direction of COUNT unit vectors (n words), then the kappa whose resultant is the
    length r of their mean, by Newton's rule from r (n - r^2) / (1 - r^2) inside SciPy's bracket [1e-8, 1e9], halved in the
    logarithm where a step leaves it; NaN where the bracket does not hold it. At most 200 steps (some six are taken), the last
    value standing."""
    var n = p(q, 1)
    var s = D64_ZERO
    for i in range(n):  # the coordinates
        var x = ddiv(_get_d(f, p(q, 0) + 2 * i), dfrom_int(p(q, 2)))
        s = dadd(s, dmul(x, x))
    var r = dsqrt(s)
    for i in range(n):  # the coordinates
        _put_d(f, p(q, 3) + 2 * i, ddiv(ddiv(_get_d(f, p(q, 0) + 2 * i), dfrom_int(p(q, 2))), r))
    var v = _fisher_order(n)
    var kappa: D64
    comptime if is_apple_gpu():
        kappa = _fisher_kappa[True](v, r, s, n)
    else:
        kappa = _fisher_kappa[False](v, r, s, n)
    _put_d(f, p(q, 3) + 2 * n, kappa)


# ---------------------------------------------------------------- the distributions on counts and shares


@always_inline
def _is_count(x: D64) -> Bool:
    return not dlt(x, D64_ZERO) and deq(dfloor(x), x)


@always_inline
def _mass[DIST: Int](t: Int, f: FP, q: IP):
    """The density or mass at point t under the one vector of parameters and number of trials of the call (`mass_at`), what they alone
    decide read from the words at word 11 of q, formed once a call."""
    mass_at[DIST, True](t, f, q, p(q, 4), p(q, 5), p(q, 11))


#: the part of `sh_entropy_term_unit` and `sh_entropy_unit` (their word DIRICHLET) that holds a mass's constants: this and the SHD_* row
comptime SH_HELD = 2


@always_inline
def _mass_constant[DIST: Int](n: D64, sum_a: D64) -> D64:
    """What the number of trials n and the sum of the parameters put into every point's log density or mass."""
    comptime if DIST == SHD_DIRICHLET:
        return sd_gammaln(sum_a)
    elif DIST == SHD_MULTINOMIAL:
        return sd_gammaln(dadd(n, D64_ONE))
    elif DIST == SHD_DIRICHLET_MULTINOMIAL:
        return dsub(dadd(sd_gammaln(sum_a), sd_gammaln(dadd(n, D64_ONE))), sd_gammaln(dadd(n, sum_a)))
    else:
        return sd_log_choose(sum_a, n)


@always_inline
def mass_at[DIST: Int, HELD: Bool = False](t: Int, f: FP, q: IP, par: Int, number: Int, held: Int = 0):
    """(lane w816: the point's own k parameters at `par` and trials at `number`: x_prep/stats_vectors_many.mojo gives each point
    its own.) HELD: the call's one vector, whose components' log Gamma (`sh_entropy_term_unit`, k words) and `_mass_constant`
    stand at `held`. q = [X, k, STRIDE, STEP, PAR, N, LOG, OUT, FLAGS, GIVEN, POINTS]; t = point, its components at X + STEP t + STRIDE i (binary64
    words). The density or mass, or (LOG) its logarithm, under the parameters PAR (k of them) and N (trials or draws). FLAGS, what
    a point is refused for, SH_FLAGS planes of POINTS float32 words (POINTS 0: none kept), 0 or 1 each: a component at 0 with a
    parameter below 1, a component below 0, one above 1, components that do not add up to 1 (within 1e-9, SciPy's rule), a
    component that is no whole number. GIVEN k - 1: the last component is what the others leave."""
    var k = p(q, 1)
    var n = _get_d(f, number)
    var log_ = D64_ZERO
    var total = D64_ZERO
    var sum_a = D64_ZERO
    var possible = True
    var flags = 0
    var least = D64_INF
    var most = D64_NEG_INF
    for i in range(k):  # the components
        var a = _get_d(f, par + 2 * i)
        var x: D64
        if i < p(q, 9):
            x = _get_d(f, p(q, 0) + 2 * (p(q, 3) * t + p(q, 2) * i))
        else:
            x = dsub(D64_ONE, total)
        total = dadd(total, x)
        comptime if not HELD:  # (`_mass_constant` holds what it is for)
            sum_a = dadd(sum_a, a)
        least = dmin(least, x)
        most = dmax(most, x)
        comptime if DIST == SHD_DIRICHLET:
            if deq(x, D64_ZERO) and dlt(a, D64_ONE):
                flags |= 1
            var own: D64
            comptime if HELD:
                own = _get_d(f, held + 2 * i)
            else:
                own = sd_gammaln(a)
            log_ = dadd(log_, dsub(sd_xlogy(dsub(a, D64_ONE), x), own))
        else:
            if not _is_count(x):
                possible = False
                if not deq(dfloor(x), x):
                    flags |= 16
                continue
            comptime if DIST == SHD_MULTINOMIAL:
                log_ = dadd(log_, dsub(sd_xlogy(x, a), sd_gammaln(dadd(x, D64_ONE))))
            elif DIST == SHD_DIRICHLET_MULTINOMIAL:
                var own: D64
                comptime if HELD:
                    own = _get_d(f, held + 2 * i)
                else:
                    own = sd_gammaln(a)
                log_ = dadd(log_, dsub(sd_gammaln(dadd(x, a)), dadd(own, sd_gammaln(dadd(x, D64_ONE)))))
            else:
                if dgt(x, a):
                    possible = False
                    continue
                comptime if HELD:  # (`sd_log_choose`, whose first term is the component's own)
                    log_ = dadd(log_, dsub(_get_d(f, held + 2 * i),
                                           dadd(sd_gammaln(dadd(x, D64_ONE)), sd_gammaln(dadd(dsub(a, x), D64_ONE)))))
                else:
                    log_ = dadd(log_, sd_log_choose(a, x))
    var constant: D64
    comptime if HELD:
        constant = _get_d(f, held + 2 * k)
    else:
        constant = _mass_constant[DIST](n, sum_a)
    comptime if DIST == SHD_DIRICHLET:
        log_ = dadd(log_, constant)
        if dgt(most, D64_ONE):
            flags |= 4
        if dgt(dabs(dsub(total, D64_ONE)), _dk[1e-9]()):
            flags |= 8
        if disnan(total):
            log_ = D64_NAN
    else:
        if not deq(total, n):
            possible = False
        comptime if DIST == SHD_HYPERGEOM:
            log_ = dsub(log_, constant)
        else:
            log_ = dadd(log_, constant)
    if dlt(least, D64_ZERO):
        flags |= 2
    if not possible:
        log_ = D64_NEG_INF
    if p(q, 6) == 0:
        log_ = D64_ZERO if deq(log_, D64_NEG_INF) else dexp(log_)
    _put_d(f, p(q, 7) + 2 * t, log_)
    if p(q, 10) != 0:
        for b in range(SH_FLAGS):  # small-loop(the flags)
            st(f, p(q, 8) + b * p(q, 10) + t, Float32((flags >> b) & 1))


@always_inline
def _moment[DIST: Int](t: Int, f: FP, q: IP):
    """q = [PAR, k, N, WHICH, OUT, SUM]; t = component i, or i k + j for the covariance (WHICH SHM_COV). SUM: the sum of the
    components, formed once a call (`sh_entropy_unit`)."""
    var r = moment_of[DIST](t, f, p(q, 0), p(q, 1), _get_d(f, p(q, 2)), p(q, 3), _get_d(f, p(q, 5)))
    _put_d(f, p(q, 4) + 2 * t, r)


@always_inline
def components_sum(f: FP, par: Int, k: Int) -> D64:
    """The sum of the k parameters at `par`."""
    var total = D64_ZERO
    for u in range(k):  # the components
        total = dadd(total, _get_d(f, par + 2 * u))
    return total


@always_inline
def moment_of[DIST: Int](t: Int, f: FP, par: Int, k: Int, n: D64, which: Int, sum_: D64) -> D64:
    """Element t of the moment `which` under the k parameters at `par`, their sum `sum_`, and n trials. With w_i = PAR_i over their
    sum A, every covariance here is c (w_i [i = j] - w_i w_j) and every mean m w_i: Dirichlet c = 1 / (A + 1), m = 1;
    multinomial c = m = n (w_i = PAR_i); Dirichlet-multinomial c = n (n + A) / (1 + A); hypergeometric c = n (A - n) / (A - 1)."""
    var total = sum_
    comptime if DIST == SHD_MULTINOMIAL:
        total = D64_ONE
    elif DIST == SHD_HYPERGEOM:
        if deq(total, D64_ZERO):  # (no ball at all: every count is 0)
            total = D64_ONE
    var i = t
    var j = t
    if which == SHM_COV:
        i = t // k
        j = t - i * k
    var wi = ddiv(_get_d(f, par + 2 * i), total)
    var wj = ddiv(_get_d(f, par + 2 * j), total)
    var m = n
    var c = n
    comptime if DIST == SHD_DIRICHLET:
        m = D64_ONE
        c = ddiv(D64_ONE, dadd(total, D64_ONE))
    elif DIST == SHD_DIRICHLET_MULTINOMIAL:
        c = ddiv(dmul(n, dadd(n, total)), dadd(D64_ONE, total))
    elif DIST == SHD_HYPERGEOM:
        # (one ball, or all of them, leaves nothing to vary)
        c = D64_ZERO
        if dgt(total, D64_ONE):
            c = ddiv(dmul(n, dsub(total, n)), dsub(total, D64_ONE))
    var r = dmul(m, wi)
    if which != SHM_MEAN:
        r = dmul(c, dsub(wi if i == j else D64_ZERO, dmul(wi, wj)))
    return r


def sh_entropy_term_unit(t: Int, f: FP, q: IP):
    """q = [PAR, RUNS, N, DIRICHLET, OUT]; t = i RUNS + u. Component i's part of the entropy: Dirichlet's log Gamma(a) -
    (a - 1) psi(a) (RUNS 1), or run u of the multinomial's n entr(p) + E log X!, X binomial (n, p): the counts from
    u SH_COUNTS + 2 on, SH_COUNTS of them. DIRICHLET SH_HELD + a SHD_* row: log Gamma(a) alone (RUNS 1), or log a! in the
    hypergeometric row, which `mass_at` reads at every point."""
    var i = t // p(q, 1)
    var u = t - i * p(q, 1)
    var a = _get_d(f, p(q, 0) + 2 * i)
    var r = D64_ZERO
    if p(q, 3) >= SH_HELD:
        r = sd_gammaln(dadd(a, D64_ONE) if p(q, 3) == SH_HELD + SHD_HYPERGEOM else a)
    elif p(q, 3) != 0:
        r = dsub(sd_gammaln(a), dmul(dsub(a, D64_ONE), sd_digamma(a)))
    else:
        r = count_entropy_run(u, _get_d(f, p(q, 2)), a)
    _put_d(f, p(q, 4) + 2 * t, r)


@always_inline
def count_entropy_run(u: Int, n: D64, a: D64) -> D64:
    """Run u of one outcome's part of the multinomial entropy (`sh_entropy_term_unit`), a its probability."""
    var r = D64_ZERO
    if u == 0:
        r = dmul(n, sd_entr(a))
    for c in range(u * SH_COUNTS + 2, (u + 1) * SH_COUNTS + 2):  # one run's counts
        var x = dfrom_int(c)
        if dgt(x, n):
            break
        r = dadd(r, dmul(disc_pmf[DISC_BINOM](x, n, a, D64_ZERO), sd_gammaln(dadd(x, D64_ONE))))
    return r


def sh_entropy_unit(t: Int, f: FP, q: IP):
    """q = [PAR, k, N, DIRICHLET, TERMS, RUNS, OUT]; t = 0. The entropy from its components' parts; or (DIRICHLET SH_HELD + a SHD_* row,
    RUNS 0) that row's `_mass_constant`, or (SH_HELD + SHD_N) the sum of the components."""
    var k = p(q, 1)
    var s = D64_ZERO
    for u in range(k * p(q, 5)):  # the parts
        s = dadd(s, _get_d(f, p(q, 4) + 2 * u))
    var total = components_sum(f, p(q, 0), k)
    if p(q, 3) >= SH_HELD:
        var n = _get_d(f, p(q, 2))
        s = total
        comptime for row in range(SHD_N):
            if p(q, 3) == SH_HELD + row:
                s = _mass_constant[row](n, total)
    elif p(q, 3) != 0:
        s = dadd(dsub(s, sd_gammaln(total)), dmul(dsub(total, dfrom_int(k)), sd_digamma(total)))
    else:
        s = dsub(s, sd_gammaln(dadd(_get_d(f, p(q, 2)), D64_ONE)))
    _put_d(f, p(q, 6), s)


def sh_gamma_draw_unit(t: Int, f: FP, q: IP):
    """q = [PAR, k, SEED, OUT]; t = s k + i. The logarithm of a gamma draw of shape a = PAR_i: one of shape a + 1 times a
    uniform to the power 1 / a, which a small a does not take below the least double."""
    var k = p(q, 1)
    var s = t // k
    var i = t - s * k
    var a = _get_d(f, p(q, 0) + 2 * i)
    var seed = _get_d(f, p(q, 2))
    var r = dlog(d_gammaincinv(dadd(a, D64_ONE), sh_uniform(seed, s, 2 * i)))
    _put_d(f, p(q, 3) + 2 * t, dadd(r, ddiv(dlog(sh_uniform(seed, s, 2 * i + 1)), a)))


def sh_share_unit(t: Int, f: FP, q: IP):
    """q = [DRAWS, k, OUT]; t = sample. The sample's k draws, given by their logarithms, over their sum: a Dirichlet draw."""
    var k = p(q, 1)
    var row = p(q, 0) + 2 * t * k
    var most = D64_NEG_INF
    for u in range(k):  # the components
        most = dmax(most, _get_d(f, row + 2 * u))
    var total = D64_ZERO
    for u in range(k):  # the components
        var v = dexp(dsub(_get_d(f, row + 2 * u), most))
        _put_d(f, row + 2 * u, v)
        total = dadd(total, v)
    for u in range(k):  # the components
        _put_d(f, p(q, 2) + 2 * (t * k + u), ddiv(_get_d(f, row + 2 * u), total))


def sh_count_draw_unit(t: Int, f: FP, q: IP):
    """q = [PAR, k, N, HYPERGEOM, SEED, OUT]; t = sample. The counts of the k kinds one after the other, each the quantile of
    its distribution given those before it: binomial of the trials left, or hypergeometric of the draws and balls left."""
    count_draws_at(t, f, q, p(q, 0), p(q, 2))


@always_inline
def count_draws_at(t: Int, f: FP, q: IP, par: Int, number: Int):
    """`sh_count_draw_unit` with the sample's own k parameters at `par` and trials at `number`."""
    var k = p(q, 1)
    var left = _get_d(f, number)
    var pool = D64_ZERO
    for i in range(k):  # the kinds
        pool = dadd(pool, _get_d(f, par + 2 * i))
    var seed = _get_d(f, p(q, 4))
    for i in range(k):  # the kinds
        var a = _get_d(f, par + 2 * i)
        var x = left
        if i < k - 1:
            var u = sh_uniform(seed, t, i)
            if deq(left, D64_ZERO) or deq(a, D64_ZERO):
                x = D64_ZERO
            elif p(q, 3) != 0:
                x = disc_quantile[DISC_HYPERGEOM](u, pool, a, left)
            elif dlt(a, pool):
                x = disc_quantile[DISC_BINOM](u, left, ddiv(a, pool), D64_ZERO)
        left = dsub(left, x)
        pool = dsub(pool, a)
        _put_d(f, p(q, 5) + 2 * (t * k + i), x)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sh_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SH_MATRIX:
        sh_matrix_unit(t, f, q)
    elif OP == SH_PIVOT:
        sh_pivot_unit(t, f, q)
    elif OP == SH_COLUMN:
        sh_column_unit(t, f, q)
    elif OP == SH_LOGDET:
        sh_logdet_unit(t, f, q)
    elif OP == SH_EIGEN:
        sh_eigen_unit(t, f, q)
    elif OP == SH_SQUARE:
        sh_square_unit(t, f, q)
    elif OP == SH_SQUARE_SINGULAR:
        sh_square_singular_unit(t, f, q)
    elif OP == SH_ELLIPTIC:
        sh_elliptic_unit(t, f, q)
    elif OP == SH_ELLIPTIC_ENTROPY:
        sh_elliptic_entropy_unit(t, f, q)
    elif OP == SH_ELLIPTIC_DRAW:
        sh_elliptic_draw_unit(t, f, q)
    elif OP == SH_ROOTS:
        sh_roots_unit(t, f, q)
    elif OP == SH_CUBE:
        _cube[False](t, f, q)
    elif OP == SH_CUBE_SINGULAR:
        _cube[True](t, f, q)
    elif OP == SH_CUBE_ADD:
        sh_cube_add_unit(t, f, q)
    elif OP == SH_OWN:
        sh_own_unit(t, f, q)
    elif OP == SH_CUBE_MEAN:
        sh_cube_mean_unit(t, f, q)
    elif OP == SH_CHECK:
        sh_check_unit(t, f, q)
    elif OP >= SH_MASS and OP < SH_MASS + SHD_N:
        _mass[OP - SH_MASS](t, f, q)
    elif OP >= SH_MOMENT and OP < SH_MOMENT + SHD_N:
        _moment[OP - SH_MOMENT](t, f, q)
    elif OP == SH_ENTROPY_TERM:
        sh_entropy_term_unit(t, f, q)
    elif OP == SH_ENTROPY:
        sh_entropy_unit(t, f, q)
    elif OP == SH_GAMMA_DRAW:
        sh_gamma_draw_unit(t, f, q)
    elif OP == SH_SHARE:
        sh_share_unit(t, f, q)
    elif OP == SH_COUNT_DRAW:
        sh_count_draw_unit(t, f, q)
    elif OP == SH_FISHER_NORM:
        sh_fisher_norm_unit(t, f, q)
    elif OP == SH_FISHER_UNIT:
        sh_fisher_unit_unit(t, f, q)
    elif OP == SH_FISHER:
        sh_fisher_unit(t, f, q)
    elif OP == SH_FISHER_HEIGHT:
        sh_fisher_height_unit(t, f, q)
    elif OP == SH_FISHER_DRAW:
        sh_fisher_draw_unit(t, f, q)
    elif OP == SH_FISHER_SUM:
        sh_fisher_sum_unit(t, f, q)
    elif OP == SH_FISHER_FIT:
        sh_fisher_fit_unit(t, f, q)
    elif OP >= SH_COVARIANCE and OP < SH_COVARIANCE + CVU_COUNT:
        run_covariance_unit[OP - SH_COVARIANCE](t, f, q)
    elif OP == SH_JACOBI:
        sh_jacobi_unit(t, f, q)
    elif OP == SH_NORMAL:
        sh_normal_unit(t, f, q)
