# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MULTISCALE GRAPH CORRELATION OF THE STATISTICS ENTRY (lane w810, 2026-12-24): SciPy 1.18's `scipy.stats.multiscale_graphcorr`,
operation 6 of x_prep/stats_nulls_entry.mojo's table, whose request it reads: addresses 0 and 1 the arrays x and y (float64), ints 0 ..
17 their ranks and extents, 20 is_twosamp, 22 compute_distance (GC_EUCLIDEAN, GC_GIVEN for None, or lane w815's GC_SQEUCLIDEAN, GC_CITYBLOCK and GC_CHEBYSHEV), 36 reps, 37 and 38 the seed.

WHY NOTHING EXISTING TOOK THE NAME (AGENTS.md "No duplicates"). The correlation tests are of two columns; distance correlations of
matrices are in no other function.

THE RESULT: statistic, pvalue and the mapping mgc_dict (mgc_map, opt_scale, null_dist).

THE GPU PATH: one x_prep program; the matrices, their ranks and their variances once, then batches of replicates, as many at once as
_BATCH_WORDS holds, line 0 of the first one the observed arrangement; the host reads a flag, the scales and the answers.

THE COST: n^2 pairs a replicate, n^2 log n once; a replicate holds 4 n^2 words. Once per call. No state."""
from std.memory import bitcast
from core.d64_words import D64, ddiv, dfrom_int, dmul, dsub, D64_HALF, D64_ONE, D64_TWO, dw
from core.session_room import session_room
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnIntPtr, FnResult, FN_F64, FN_I64, fn_array
from core.resample_index_map import RESAMPLE_KIND_PERM_PAIRINGS, resample_key
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.tails_d64 import d_betaincinv
from x_prep.stats_lent import StatsLent
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_fit import SF_PUT
from x_prep.stats_graphcorr import (
    GC_CENTRE, GC_CHEBYSHEV, GC_CHECK, GC_CHECKED, GC_CHUNK, GC_COLUMN, GC_DISTANCE, GC_EUCLIDEAN, GC_FOLD, GC_GIVEN, GC_LABELS,
    GC_MARGIN, GC_NAMED, GC_PACK, GC_PVALUE, GC_RANK, GC_ROW, GC_RUN, GC_SCALE, GC_SQEUCLIDEAN,
)
from x_prep.stats_measures_entry import _mint, _w32, _words
from x_prep.stats_nulls import SN_ARRANGE, SN_MGC
from x_prep.stats_nulls_run import seed_words, sorted_lines64

comptime _Q_TWO = 20
comptime _Q_DISTANCE = 22
comptime _Q_REPS = 36
comptime _Q_SEED = 37
comptime _Q_SEED_GIVEN = 38

#: the words a batch of replicates holds at most. (The observations are bounded by the program's words alone: its matrices are some
#: 44 n^2 of the 2^31 it numbers, and `EncProgram.check_bound` refuses more in words)
comptime _BATCH_WORDS = 1 << 25
comptime _MOST_REPS = 1 << 27


@fieldwise_init
struct _Sides(ImplicitlyCopyable, Movable):
    """What the replicates read of one matrix: its centred columns, ranks, rank starts and rows in rank order, the sums and variances up
    to each rank, and the word that holds how many scales it has."""
    var c: Int
    var r: Int
    var start: Int
    var order: Int
    var sums: Int
    var spread: Int
    var scales: Int


def _matrix_of(x: FnArray, name: String) raises -> List[Int]:
    """The observations and columns of an array of one or two axes."""
    var rank = len(x.dims)
    if rank != 1 and rank != 2:
        var shape = String("(")
        for k in range(rank):  # small-loop(the array's axes)
            shape += String(x.dims[k]) + (", " if k + 1 < rank else "")
        raise Error("ValueError: Expected a 2-D array `" + name + "`, found shape " + shape + ")")
    var both: List[Int] = [x.dims[0], x.dims[1] if rank == 2 else 1]
    return both^


def _side(mut prog: EncProgram, x: Int, n: Int, d: Int, form: Int, split: Int) -> _Sides:
    """The stages of one matrix (x_prep/stats_graphcorr.mojo)."""
    var dist = prog.work(2 * n * n)
    # (lane w815) a distance by a name other than Euclid's is a kind of its own: chosen here, once per matrix
    prep_program_stage(prog.program, SN_MGC + (GC_NAMED if form >= GC_SQEUCLIDEAN else GC_DISTANCE), n * n, x, n, d, form, split,
                       dist)
    var line = sorted_lines64(prog, dist, n, n)
    var room = prog.work(2 * n * n)
    var ranks = prog.work(n * n)
    var start = prog.work(n * (n + 1))
    var order = prog.work(n * n)
    var count = prog.work(n)
    prep_program_stage(prog.program, SN_MGC + GC_RANK, n, dist, line, n, room, ranks, start, order, count)
    var c = prog.work(2 * n * n)
    prep_program_stage(prog.program, SN_MGC + GC_CENTRE, n, dist, n, c)
    var he = prog.work(2 * n * n)
    var hv = prog.work(2 * n * n)
    prep_program_stage(prog.program, SN_MGC + GC_MARGIN, n, c, ranks, n, he, hv)
    var sums = prog.work(2 * n)
    var spread = prog.work(2 * n)
    prep_program_stage(prog.program, SN_MGC + GC_FOLD, n, he, hv, n, sums, spread)
    var scales = prog.work(1)
    prep_program_stage(prog.program, SN_MGC + GC_RUN, 1, sums, spread, n, count, scales)
    return _Sides(c, ranks, start, order, sums, spread, scales)


def _checked(mut prog: EncProgram, x: Int, count: Int) -> Int:
    """A host word: 0, or 1 for an infinite value, 2 for a NaN."""
    var nb = (count + GC_CHUNK - 1) // GC_CHUNK
    var rec = prog.work(nb)
    prep_program_stage(prog.program, SN_MGC + GC_CHECK, nb, x, count, rec)
    var flag = prog.alloc(1)
    prep_program_stage(prog.program, SN_MGC + GC_CHECKED, 1, rec, nb, flag)
    return flag


@always_inline
def _int_at(arena: Int, at: Int) -> Int:
    return Int(bitcast[DType.int32](_w32(arena, at)))


def _threshold(n: Int) -> D64:
    """SciPy's bar for a local correlation: 2 q - 1, q the quantile 1 - 0.02 / s of the beta law of shapes s (s - 3) / 4 - 1 / 2, s = n - 1."""
    var s = dfrom_int(n - 1)
    var shape = dsub(ddiv(dmul(s, dfrom_int(n - 4)), dfrom_int(4)), D64_HALF)
    var level = dsub(D64_ONE, ddiv(dw(0.02), s))
    return dsub(dmul(d_betaincinv(shape, shape, level), D64_TWO), D64_ONE)


def multiscale_graphcorr_fn(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.multiscale_graphcorr(x, y, compute_distance, reps, workers, is_twosamp, random_state). How many scales the map has is
    read in the run that writes it, so each answer is a region of that run (x_prep/stats_lent.mojo `run_between`, `carry`)."""
    var xa = fn_array(a, q, 0, 0, -1)
    var ya = fn_array(a, q, 1, 9, -1)
    var xs = _matrix_of(xa, "x")
    var ys = _matrix_of(ya, "y")
    var form = q[unsafe_offset=_Q_DISTANCE]
    if form != GC_EUCLIDEAN and form != GC_GIVEN and (form < GC_SQEUCLIDEAN or form > GC_CHEBYSHEV):
        raise Error("ValueError: Compute_distance must be 'euclidean', 'sqeuclidean', 'cityblock', 'chebyshev' or None "
                    + "(pass the matrices of another distance as x and y with None)")
    var two = q[unsafe_offset=_Q_TWO] != 0
    if xs[0] != ys[0]:
        if xs[1] != ys[1]:
            raise Error("ValueError: Shape mismatch, x and y must have shape [n, p] and [n, q] or have shape [n, p] and [m, p].")
        two = True
    if two and xs[1] != ys[1]:
        raise Error("ValueError: multiscale_graphcorr: two samples must have the same number of columns, got " + String(xs[1]) + " and "
                    + String(ys[1]))
    if xs[0] < 5 or ys[0] < 5:
        raise Error("ValueError: MGC requires at least 5 samples to give reasonable results.")
    if form == GC_GIVEN:
        if two:
            raise Error("ValueError: Cannot run if inputs are distance matrices")
        if xs[1] != xs[0] or ys[1] != ys[0]:
            raise Error("ValueError: multiscale_graphcorr: with compute_distance=None x and y are square distance matrices")
    var reps = q[unsafe_offset=_Q_REPS]
    if reps < 0 or reps > _MOST_REPS:
        raise Error("ValueError: Number of reps must be an integer greater than 0.")
    var n = xs[0] + (ys[0] if two else 0)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address, ya.address]
    var x = enc_input(prog, 2 * xa.count(), 0)
    var y = enc_input(prog, 2 * ya.count(), 1)
    var bad_x = _checked(prog, x, xa.count())
    var bad_y = _checked(prog, y, ya.count())
    var split = 0
    if two:
        # one sample after the other, and the distance of their labels in y's place
        var both = prog.work(2 * (xa.count() + ya.count()))
        prep_program_stage(prog.program, SF_PUT, xa.count(), x, both)
        prep_program_stage(prog.program, SF_PUT, ya.count(), y, both + 2 * xa.count())
        x = both
        split = xs[0]
    var one = _side(prog, x, n, xs[1], form, 0)
    var other = _side(prog, y, n, ys[1], GC_LABELS if two else form, split)
    var bar: List[D64] = [_threshold(n)]
    var barw = _words(prog, bar)
    var seed = UInt64(q[unsafe_offset=_Q_SEED]) if q[unsafe_offset=_Q_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, "multiscale_graphcorr")
    var key = seed_words(prog, resample_key(seed, RESAMPLE_KIND_PERM_PAIRINGS))
    var lines = reps + 1
    # (lane w1377: fewer where the device has less free; a replicate reads its own map alone, by its own number)
    var per = 4 * n * n + n
    var batch = max(1, min(lines, session_room(min(lines * per, _BATCH_WORDS), 4) // per))
    var idx = prog.work(batch * n)
    var maps = prog.work(2 * batch * n * n)
    var parent = prog.work(batch * n * n)
    var size = prog.work(batch * n * n)
    var stats = prog.alloc(2 * lines)
    var place = prog.alloc(6)
    var packed = prog.alloc(2 * n * n)
    var first = 0
    while first < lines:  # driver-loop: over the batches of replicates
        var rows = min(batch, lines - first)
        if first == 0:
            prep_program_stage(prog.program, SN_ARRANGE, 1, key, n, 0, 0, 1, idx)  # line 0: every observation in its place
            if rows > 1:
                prep_program_stage(prog.program, SN_ARRANGE, rows - 1, key, n, 0, 0, 0, idx + n)
        else:
            prep_program_stage(prog.program, SN_ARRANGE, rows, key, n, 0, first - 1, 0, idx)
        prep_program_stage(prog.program, SN_MGC + GC_ROW, rows * n, idx, one.c, one.start, one.order, other.c, other.r, n, maps, one.scales)
        prep_program_stage(prog.program, SN_MGC + GC_COLUMN, rows * n, one.sums, one.spread, other.sums, other.spread, n, maps, one.scales,
                           other.scales)
        prep_program_stage(prog.program, SN_MGC + GC_SCALE, rows, maps, n, one.scales, other.scales, barw, parent, size, stats + 2 * first,
                           place if first == 0 else -1)
        if first == 0:
            prep_program_stage(prog.program, SN_MGC + GC_PACK, n * n, maps, n, one.scales, other.scales, packed)
        first += rows
    var pvalue = prog.alloc(2)
    prep_program_stage(prog.program, SN_MGC + GC_PVALUE, 1, stats, reps, pvalue)
    # (the two counts of scales, the words behind the chosen pair, come home)
    var at: List[Int] = [stats, place, packed, pvalue]
    var sizes: List[Int] = [2 * lines, 4, 2 * n * n, 2]
    var there = List[Int]()
    var ran = lent.run_between(prog, owners, at, sizes, there)
    var arena = ran.address()
    var worst = max(_int_at(arena, bad_x), _int_at(arena, bad_y))
    if worst == 2:
        raise Error("ValueError: The input contains nan values")
    if worst == 1:
        raise Error("ValueError: Inputs contain infinities")
    var names: List[String] = [
        String("statistic"), String("pvalue"), String("mgc_dict.mgc_map"), String("mgc_dict.opt_scale"), String("mgc_dict.null_dist"),
    ]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_I64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    if reps < 1000:
        fields.notice(2, String("The number of replications is low (under 1000), and p-value calculations may be unreliable. ")
                      + "Use the p-value result, with caution!")
    var scalar = List[Int]()
    lent.carry(fields, 0, scalar, there[0])
    lent.carry(fields, 1, scalar, there[3])
    var scales: List[Int] = [_int_at(arena, place + 4), _int_at(arena, place + 5)]
    lent.carry(fields, 2, scales, there[2])
    var pair: List[Int] = [2]
    lent.carry(fields, 3, pair, there[1])
    var null: List[Int] = [reps]
    lent.carry(fields, 4, null, there[0], 2)
    lent.close(fields)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)
