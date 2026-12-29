# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STEP OF A FIT'S SEARCH, AND ITS STATE (moved here whole from x_prep/stats_fit.mojo by lane w815, 2026-12-24; the body is
lanes w774's and w810's, unchanged): scipy.optimize.fmin over the free parameters of a distribution, one iteration a round of a
program. Two families stage it inside their own programs: the statistics' fits (x_prep/stats_fit.mojo SF_SEARCH_STEP, after
the blocks of x_prep/stats_ktests.mojo or x_prep/stats_censored.mojo) and rv_continuous of a density that is a saved program
(optimize/density_cells.mojo, after its own density blocks). The second is another library: it imported x_prep/stats_fit.mojo
and x_prep/stats_ktests.mojo, which brought the statistics' units into its build.

A LEAF (tools/ops/layering.json): a kernel body the asking family runs inside its own program, once a round of its search, so
a seam is not its form (a seam is one call per public operation, from the host). It imports the floor, x_prep/common.mojo and
optimize/nelder_mead_cells.mojo (leaves) alone, and holds what the step reads: the words of a block's record and of a block,
the state's layout, and the two-word float64 load and store of an arena of float32 words.

No state, no allocation, no launch."""
from std.memory import bitcast
from x_prep.common import FP, IP, p
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_INF, D64_NAN, dadd, dsub, dmul, ddiv, deq, dlog, dgt, dle, dneg, dabs, disnan,
    dfrom_int, dto_int, dcanon,
)
from optimize.nelder_mead_cells import NM_EXPAND, NM_REFLECT, nm_asks, nm_point, nm_shrunk, nm_takes

#: positions a block holds, and the float64 words of one block's record (x_prep/stats_ktests.mojo SK_BLOCK and SK_AD_REC are
#: these)
comptime SEARCH_BLOCK = 1024
comptime SEARCH_REC = 5

#: THE SEARCH'S STATE, float64 words: the phase, the iterations made, the points evaluated; then the simplex, a row a vertex
#: (its value, then its coordinates), the best first; then the parameter rows the density stage reads (SK_DIST_NLL's five
#: words: the two shapes, loc, scale, the third shape; a sixth, the fourth shape, of the laws that have one), one a trial
#: point, and behind them the row of what is held.
comptime SF_SEARCH_HEAD = 3
comptime SF_SEARCH_ROW = SEARCH_REC
#: the phases: the points are the first simplex's vertices, an iteration's four, a shrunk simplex's vertices; ended
comptime SFS_FIRST = 0
comptime SFS_ITERATE = 1
comptime SFS_SHRUNK = 2
comptime SFS_ENDED = 3
#: scipy.optimize.fmin's xtol and ftol
comptime _SEARCH_CLOSE = bitcast[DType.uint64](Float64(1.0e-4))
#: what a value with no finite log density adds: 100 log(the largest float64), SciPy's `_nnlf_and_penalty`
comptime _SEARCH_PENALTY = bitcast[DType.uint64](Float64(70978.2712893384))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))
#: a coordinate of fmin's first simplex: one twentieth up; from 0 it is SEARCH_RISE
comptime _STEPPED = bitcast[DType.uint64](Float64(1.05))
comptime SEARCH_RISE = bitcast[DType.uint64](Float64(0.00025))


@always_inline
def word_put_d(f: FP, i: Int, v: D64):
    """A float64 answer as two words (low, high): the one quiet NaN word for any NaN (`dcanon`). The kernel form: the arena's
    own pointer."""
    var u = dcanon(v)
    var w = f.unsafe_bitcast[UInt32]()
    w.unsafe_store(i, (u & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
    w.unsafe_store(i + 1, (u >> UInt64(32)).cast[DType.uint32]())


@always_inline
def word_get_d(f: FP, i: Int) -> D64:
    """A float64 word stored as (low, high) (`word_put_d`, or a float64 parameter the entry put)."""
    var w = f.unsafe_bitcast[UInt32]()
    return (UInt64(w.unsafe_load(i + 1)) << UInt64(32)) | UInt64(w.unsafe_load(i))


@always_inline
def sf_search_points(free: Int) -> Int:
    """The points evaluated together: an iteration's four, or the first simplex's free + 1."""
    return max(4, free + 1)


@always_inline
def sf_search_rows_at(free: Int) -> Int:
    """The float64 word of the state where the parameter rows start."""
    return SF_SEARCH_HEAD + (free + 1) * (free + 1)


@always_inline
def sf_search_words(free: Int, wide: Int = SF_SEARCH_ROW) -> Int:
    """The float64 words of the whole state, a parameter row being `wide` of them."""
    return sf_search_rows_at(free) + wide * (sf_search_points(free) + 1)


def sf_search_places(free: List[Int]) -> Int:
    """The step's word PLACES: three bits a free parameter, its word of a parameter row."""
    var places = 0
    for j in range(len(free)):  # small-loop(over the free parameters)
        places |= free[j] << (3 * j)
    return places


@always_inline
def sf_stepped(v: D64, rise: D64) -> D64:
    """A coordinate of a first simplex beside v: one twentieth up, or `rise` from 0."""
    return rise if deq(v, D64_ZERO) else dmul(_STEPPED, v)


def sf_search_state(row: List[D64], free: List[Int], rise: D64) -> List[D64]:
    """The state a search starts from (on the host, once a search or once for many that start alike): the first simplex's points,
    the parameter row itself and one more a word of `free`, that word a twentieth up, or `rise` from 0 (scipy.optimize.fmin's
    is 0.00025); the points only an iteration has are not evaluated in the first round; behind them the row of what is held."""
    var count = len(free)
    var points = sf_search_points(count)
    var first = sf_search_rows_at(count)
    var wide = len(row)  # (six words with a fourth shape, else five)
    var state = List[D64](length=sf_search_words(count, wide), fill=D64_ZERO)
    for c in range(points + 1):  # small-loop(the trial points, then the row of what is held: at most 8)
        for j in range(wide):  # small-loop(a row's words)
            state[first + wide * c + j] = row[j]
        if c >= 1 and c <= count:
            var at = first + wide * c + free[c - 1]
            state[at] = sf_stepped(state[at], rise)
        elif c > count and c < points:
            state[first + wide * c + 3] = D64_NAN  # not evaluated in the first round
    return state^


@always_inline
def _row_words(q: IP) -> Int:
    """The float64 words of a parameter row: six for a law with a fourth shape parameter (lane w810), else five."""
    return p(q, 7) if p(q, 7) != 0 else SF_SEARCH_ROW


@always_inline
def _point_value(f: FP, q: IP, c: Int, rows: Int, records: Int) -> D64:
    """Trial point c's penalized negative log likelihood (SciPy's `_penalized_nnlf`): n log(scale) less the finite log
    densities (the blocks' records at `records`), _SEARCH_PENALTY more for each value without one; +inf for a parameter outside
    its domain."""
    var nb = p(q, 1)
    var total = D64_ZERO
    var bad = D64_ZERO
    var outside = False
    for b in range(nb):  # the sample's blocks
        var rec = records + 2 * SEARCH_REC * (c * nb + b)
        total = dadd(total, word_get_d(f, rec))
        bad = dadd(bad, dadd(word_get_d(f, rec + 2), word_get_d(f, rec + 4)))
        outside = outside or dgt(word_get_d(f, rec + 6), D64_ZERO)
    if outside:
        return D64_INF
    var scale = word_get_d(f, rows + 2 * (_row_words(q) * c + 3))
    var value = dsub(dmul(dfrom_int(p(q, 0)), dlog(scale)), total)
    value = dadd(value, dmul(bad, _SEARCH_PENALTY))
    return D64_INF if disnan(value) else value


@always_inline
def _place_of[TABLE: Bool](q: IP, j: Int) -> Int:
    """The word of a parameter row that free parameter j is: three bits of the word PLACES, or (TABLE: rows of any width) an
    integer of its own behind the step's eight."""
    comptime if TABLE:
        return p(q, 8 + j)
    else:
        return (p(q, 5) >> (3 * j)) & 7


@always_inline
def _settle(f: FP, simplex: Int, width: Int, at: Int):
    """Vertex `at` moved up among the sorted ones before it, past every larger value: equal ones keep their order."""
    var k = at
    while k > 0 and dgt(word_get_d(f, simplex + 2 * width * (k - 1)), word_get_d(f, simplex + 2 * width * k)):  # small-loop(at most 5)
        for j in range(width):  # small-loop(a vertex's words: at most 6)
            var above = simplex + 2 * (width * (k - 1) + j)
            var below = simplex + 2 * (width * k + j)
            var held = word_get_d(f, above)
            word_put_d(f, above, word_get_d(f, below))
            word_put_d(f, below, held)
        k -= 1


@always_inline
def _simplex_close(f: FP, simplex: Int, width: Int) -> Bool:
    """Every vertex within xtol of the best one in each coordinate, its value within ftol (no for a NaN: two infinite
    values)."""
    for k in range(1, width):  # small-loop(the vertices but the best: at most 5)
        for j in range(width):  # small-loop(a vertex's words: at most 6)
            var apart = dabs(dsub(word_get_d(f, simplex + 2 * (width * k + j)), word_get_d(f, simplex + 2 * j)))
            if not dle(apart, _SEARCH_CLOSE):
                return False
    return True


@always_inline
def _leave_out(f: FP, rows: Int, wide: Int, c: Int):
    """Trial point c is not evaluated: a scale that is no number ends its density blocks at once."""
    word_put_d(f, rows + 2 * (wide * c + 3), D64_NAN)


def sf_search_step_unit[TABLE: Bool = False](t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE, FREE, PLACES, LIMIT, ROW (`_row_words`)]; t = 0. scipy.optimize.fmin over the FREE
    parameters, one iteration a round:
    the round's density stage has evaluated the points of the state's parameter rows (all four an iteration can ask for, in
    one launch), this step reads their values, moves the simplex and writes the next points. The arithmetic and the
    decisions are optimize/nelder_mead_cells.mojo's. PLACES: three bits a free parameter, its word of a row. LIMIT: SciPy's
    200 evaluations a free parameter, of the points its own order would have evaluated. Ended, it writes nothing more.
    TABLE: the places stand behind ROW, an integer a free parameter (a density of a program, whose shape parameters are as many
    as it has), and PLACES is not read; the statistics' laws have at most four shapes and keep the packed word."""
    sf_search_step_at[TABLE](f, q, p(q, 3), p(q, 2))


@always_inline
def sf_search_step_at[TABLE: Bool = False](f: FP, q: IP, state: Int, records: Int):
    """`sf_search_step_unit`'s statements on the search whose state stands at `state` and whose blocks' records at `records` (the
    one search of a fit, or one of many: x_prep/stats_goodness.mojo `sg_line_step_unit`)."""
    var phase = dto_int(word_get_d(f, state))
    if phase == SFS_ENDED:
        return
    var free = p(q, 4)
    var width = free + 1
    var wide = _row_words(q)
    var points = sf_search_points(free)
    var simplex = state + 2 * SF_SEARCH_HEAD
    var rows = state + 2 * sf_search_rows_at(free)
    var made = dto_int(word_get_d(f, state + 2))
    var tried = dto_int(word_get_d(f, state + 4))
    var worst = simplex + 2 * width * free
    if phase == SFS_FIRST:
        for k in range(width):  # small-loop(the first vertices: at most 6)
            word_put_d(f, simplex + 2 * width * k, _point_value(f, q, k, rows, records))
            for j in range(free):  # small-loop(over the free parameters: at most 5)
                word_put_d(f, simplex + 2 * (width * k + 1 + j), word_get_d(f, rows + 2 * (wide * k + _place_of[TABLE](q, j))))
        tried += width
        for k in range(1, width):  # small-loop(over the vertices)
            _settle(f, simplex, width, k)
    elif phase == SFS_SHRUNK:
        for k in range(1, width):  # small-loop(over the vertices but the best)
            word_put_d(f, simplex + 2 * width * k, _point_value(f, q, k - 1, rows, records))
        tried += free
        made += 1
        for k in range(1, width):  # small-loop(over the vertices)
            _settle(f, simplex, width, k)
    else:
        var value = _point_value(f, q, 0, rows, records)
        var largest = word_get_d(f, worst)
        var asked = nm_asks[DType.uint64](value, word_get_d(f, simplex), word_get_d(f, simplex + 2 * width * (free - 1)), largest)
        var taken = 0
        tried += 1
        if asked != NM_REFLECT:
            tried += 1
            var which = 1 if asked == NM_EXPAND else asked  # the points' order: reflected, expanded, contracted outside, inside
            var second = _point_value(f, q, which, rows, records)
            if nm_takes[DType.uint64](asked, second, value, largest):
                taken = which
                value = second
            elif asked != NM_EXPAND:
                taken = -1
        if taken < 0:
            for k in range(1, width):  # small-loop(over the vertices but the best)
                for j in range(free):  # small-loop(over the free parameters)
                    var at = simplex + 2 * (width * k + 1 + j)
                    var v = nm_shrunk[DType.uint64](word_get_d(f, simplex + 2 * (1 + j)), word_get_d(f, at), D64_HALF)
                    word_put_d(f, at, v)
                    word_put_d(f, rows + 2 * (wide * (k - 1) + _place_of[TABLE](q, j)), v)
            for c in range(free, points):  # small-loop(over the points a shrunk simplex has no vertex for)
                _leave_out(f, rows, wide, c)
            word_put_d(f, state, dfrom_int(SFS_SHRUNK))
            word_put_d(f, state + 4, dfrom_int(tried))
            return
        word_put_d(f, worst, value)
        for j in range(free):  # small-loop(over the free parameters)
            word_put_d(f, worst + 2 * (1 + j), word_get_d(f, rows + 2 * (wide * taken + _place_of[TABLE](q, j))))
        made += 1
        _settle(f, simplex, width, free)
    var ended = tried >= p(q, 6) or _simplex_close(f, simplex, width)
    word_put_d(f, state, dfrom_int(SFS_ENDED if ended else SFS_ITERATE))
    word_put_d(f, state + 2, dfrom_int(made))
    word_put_d(f, state + 4, dfrom_int(tried))
    if ended:
        for c in range(points):  # small-loop(over the points)
            _leave_out(f, rows, wide, c)
        return
    var held_scale = word_get_d(f, rows + 2 * (wide * points + 3))
    for c in range(4):  # small-loop(over an iteration's points)
        word_put_d(f, rows + 2 * (wide * c + 3), held_scale)  # (back where a point was left out)
    for c in range(4, points):  # small-loop(over the points only the first simplex has)
        _leave_out(f, rows, wide, c)
    var share = ddiv(D64_ONE, dfrom_int(free))
    for j in range(free):  # small-loop(over the free parameters)
        var centre = D64_ZERO
        for k in range(free):  # small-loop(over the vertices but the worst, ascending)
            centre = dadd(centre, word_get_d(f, simplex + 2 * (width * k + 1 + j)))
        centre = dmul(centre, share)
        var last = word_get_d(f, worst + 2 * (1 + j))
        var at = rows + 2 * _place_of[TABLE](q, j)
        var row = 2 * wide
        word_put_d(f, at, nm_point[DType.uint64](D64_TWO, centre, D64_ONE, last))
        word_put_d(f, at + row, nm_point[DType.uint64](_THREE, centre, D64_TWO, last))
        word_put_d(f, at + 2 * row, nm_point[DType.uint64](_THREE_HALVES, centre, D64_HALF, last))
        word_put_d(f, at + 3 * row, nm_point[DType.uint64](D64_HALF, centre, dneg(D64_HALF), last))
