# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE GOODNESS-OF-FIT TESTS (lane w765b, 2026-12-23): SciPy 1.18's `scipy.stats.cramervonmises`,
`cramervonmises_2samp`, `anderson_ksamp`, `epps_singleton_2samp` and `goodness_of_fit`, on the table
"mojolearn.stats.goodness.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside
the summary statistics' table). core/schema/functions/stats_goodness.json describes the public functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: ks_1samp, kstest, anderson
and ks_2samp are served and are other statistics; none of the names above was. The named distributions and their parameters
are ks_1samp's (`_reference`), called.

THE OPERATIONS: 0 cramervonmises, 1 cramervonmises_2samp, 2 anderson_ksamp, 3 epps_singleton_2samp, 4 goodness_of_fit.
THE REQUEST (descriptor; every word borrowed for the call; the words named "as the measures'" are read by
x_prep/stats_measures_entry.mojo's functions at the same places):
  addresses (SG_FN_ADDRESSES): 0 the first array, or the sample list (as the measures'), 1 the second, 2 cramervonmises'
    args, epps_singleton_2samp's t or goodness_of_fit's known_shapes (float64 elements), 3 axis's sequence (as the measures')
  ints (SG_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form, 19 axis, 21 nan_policy, 22 the method (cramervonmises_2samp: 0 'auto', 1 'asymptotic', 2 'exact') or variant
    (anderson_ksamp: AK_*) or statistic (goodness_of_fit: SGS_*), 23 the distribution's code (cramervonmises and
    goodness_of_fit: as ks_1samp's, the one list of laws), 24 the count of the elements at address 2, 25 keepdims, 26 n_mc_samples, 27 the
    seed, 28 rng given, 29 known_loc given, 30 known_scale given, 32 axis's sequence count, 33 and 34 the dtype words of the arrays at
    addresses 0 and 1 (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SG_FN_FLOATS): 0 known_loc, 1 known_scale
THE RESULT: a RESULT this entry mints, the fields of SciPy's result object in its order.

THE SEED: goodness_of_fit's counter stream; none given is core/seed_none.mojo's sampler group, fixed.

THE GPU PATH. Every loop over the data is in the units of x_prep programs on this library's x_prep transport; one program a
call, cramervonmises_2samp two where nan_policy='omit' leaves the tests samples of different sizes (their exact nulls are
different tables: the host reads the sizes), and goodness_of_fit the fit of its data before (`stats.<law>.fit`'s programs) where a
law without a closed one is fitted; its simulated samples are fitted together, in the one program.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_INF, D64_ONE, D64_ZERO, deq, dw
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, fn_numbers
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from x_prep.axis_plan import _count
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_TAKE
from x_prep.stats_fit import SF_PUT
from x_prep.stats_lent import StatsLent
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_scprep_run import sp_sorted_pairs
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_goodness import (
    SG_AK_FIN, SG_AK_G, SG_AK_HARM, SG_AK_SUM, SG_CVM2_FIN, SG_CVM2_SUM, SG_CVM_AUTO, SG_CVM_FIN, SG_DRAW, SG_ES_CROSS,
    SG_ES_FIN, SG_ES_FOLD, SG_ES_MEAN, SG_ES_SCALE, SG_FIT, SG_FIT_FIN, SG_LINE_PROB, SG_LINE_ROW, SG_LINE_START, SG_LINE_STAT,
    SG_LINE_STEP, SG_MEDIAN, SG_PATH_START, SG_PATH_STEP, SG_PATH_TAIL,
    SGD_EXPON, SGD_LAPLACE, SGD_NORM, SGD_UNIFORM, SGS_AD, SGS_CVM, SGS_FILLIBEN, SGS_KS, SGS_N, AK_CONTINUOUS,
)
# lane w961: goodness_of_fit takes a law by the one list of laws (ks_1samp's codes)
from core.contin_d64 import (
    CONT_EXPON, CONT_HALFCAUCHY, CONT_HALFNORM, CONT_LAPLACE, CONT_PARETO, CONT_POWERLAW, CONT_UNIFORM, CONT_VONMISES,
)
from core.contin_laws import LAW_HALFLOGISTIC
from core.prep_stage_words import SX_LOGS
from core.special_tails_entry import cont_shape_count
from core.special_tails_eval import ST_DIST_COUNT, ST_LEVY_STABLE, ST_MORE, ST_NORM, dist_discrete, dist_fourth
from x_prep.seam_law_fit import seam_law_fit
from x_prep.stats_search_step import sf_search_places, sf_search_points, sf_search_rows_at, sf_search_state
from x_prep.stats_transforms import SY_CORRELATION
from core.msel_split_words import StResample
from core.seam_split import seam_split_resample_of_handle
from x_prep.stats_nulls import SN_SPLIT, SNN_AK
from x_prep.stats_nulls_run import NullOf, grouped_tail, observed, widened
from x_prep.stats_ktests import (
    KS_ASYMP, SK_AD_REC, SK_BLOCK, SK_DIST, SK_DIST_CVM, SK_DIST_KS, SK_DIST_NLL, SK_DIST_PPCC, SK_DIST_PPF, SK_KS_FIN, SK_KS_REC,
    SK_PLACE,
)
from x_prep.stats_ktests_entry import _pool_size, _reference, _two_fields
from x_prep.stats_measures import SM_FLAG_INT_BELOW, SM_WIDEN
from x_prep.stats_measures_entry import (
    _first_array, _flag_word, _fsum_tree, _laid, _mint, _read_d, _sample_count, _samples_of, _second_array,
    _single_plan, _sorted_lines, _w32, _words, _NP_OMIT, _NP_RAISE, _Request,
)
from x_prep.stats_pairs_entry import _all_nan, _fields_of, _shape_of
from x_prep.stats_summary_entry import _blocks_of, _raise_nan, _two_plans

comptime SG_FN_ABI = "mojolearn.stats.goodness.v1"
comptime SG_FN_CVM = 0
comptime SG_FN_CVM2 = 1
comptime SG_FN_AK = 2
comptime SG_FN_ES = 3
comptime SG_FN_FIT = 4
comptime SG_FN_OPERATION_COUNT = 5
comptime SG_FN_OPERATIONS = "0 cramervonmises -;1 cramervonmises_2samp -;2 anderson_ksamp -;3 epps_singleton_2samp -;4 goodness_of_fit known_scale"
comptime SG_FN_ADDRESSES = 4
comptime SG_FN_INTS = 35
comptime SG_FN_FLOATS = 2

comptime _A_NUMBERS = 2
comptime _Q_NAN_POLICY = 21
comptime _Q_METHOD = 22
comptime _Q_CODE = 23
comptime _Q_NUMBERS = 24
comptime _Q_DRAWS = 26
comptime _Q_SEED = 27
comptime _Q_SEED_GIVEN = 28
comptime _Q_LOC_GIVEN = 29
comptime _Q_SCALE_GIVEN = 30
#: (lane w810) anderson_ksamp's `method`: a PermutationMethod's handle, 0 for None
comptime _Q_RESAMPLE = 31
#: the dtype words of the arrays at addresses 0 and 1
comptime _Q_DTYPES = 33

#: cramervonmises_2samp's exact null: the most float32 words of its two tables together (1 GiB)
comptime _PATH_WORDS = 268435456
#: epps_singleton_2samp: the most points of the characteristic functions (a matrix of twice as many rows is inverted)
comptime _ES_POINTS = 16
#: goodness_of_fit: the most values its simulated samples hold together
comptime _MAX_DRAWS = 268435456
#: and of a law whose samples are each fitted by a search (float64 values, the logarithms of two tails each)
comptime _MAX_LAW_DRAWS = 67108864
#: those searches: scipy.optimize.fmin's 200 evaluations a free parameter (x_prep/stats_fit_entry.mojo _SEARCH_LIMIT), and the
#: first step of a parameter that starts at 0 (the location: a twentieth of the scale, as any other's is of itself)
comptime _LINE_LIMIT = 200
comptime _LINE_RISE = Float64(0.05)


def _cvm(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.cramervonmises(rvs, cdf, args=(), *, axis=0, nan_policy='propagate', keepdims=False), `cdf` a served
    distribution by name."""
    var dist = q[unsafe_offset=_Q_CODE]
    var par = _reference(a, q, dist, "cramervonmises")
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var n = pl.n
    var d = pl.d
    var fields = _two_fields()
    var shape = _shape_of(q, pl)
    if d == 0 or n == 0:
        _all_nan(fields, 2, shape, d, result)
        return
    var sizes: List[Int] = [n]
    _ = _pool_size(sizes, "cramervonmises")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, xa.count(), 0)
    var x = _laid(prog, xo, xa.dims, pl, True)
    var start = prog.work(2 * d)
    var seg = _sorted_lines(prog, x, n, d, start)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var rec = prog.work(2 * d * nb)
    prep_program_stage(prog.program, SK_DIST + dist, d * nb, seg, n, start, nb, _words(prog, par), rec, SK_DIST_CVM)
    var o = prog.alloc(4 * d)
    prep_program_stage(prog.program, SG_CVM_FIN, d, rec, nb, start, n, 1 if policy == _NP_OMIT else 0, o, o + 2 * d)
    var nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW) if policy == _NP_RAISE else -1
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o + 2 * d)
    var ran = lent.run(prog, owners, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _path_width(m: Int, n: Int) -> SIMD[DType.int64, 4]:
    """(one past a bound of zeta over the paths of m and n steps, L / m, L / n, the words of two tables)."""
    var a = m
    var b = n
    while b != 0:  # small-loop(Euclid's algorithm)
        var r = a % b
        a = b
        b = r
    var by_m = n // a
    var by_n = m // a
    var most = 0
    for s in range(1, m + n):  # driver-loop: over the anti-diagonals (sizes only: both ends of each)
        var right = by_m * min(s, m) - by_n * (s - min(s, m))
        var up = by_n * min(s, n) - by_m * (s - min(s, n))
        most += max(right * right, up * up)
    return SIMD[DType.int64, 4](Int64(most + 1), Int64(by_m), Int64(by_n), Int64(4 * (m + 1) * (most + 1)))


def _path_stages(mut prog: EncProgram, m: Int, n: Int, d: Int, null: Int, dst: Int) raises:
    """The exact p-values of the tests of samples of m and n values (NULL names them) into the words at `dst`."""
    if (m + 1) * n * m * (m + n) > _PATH_WORDS:  # (a first bound, so that the exact one below cannot overflow)
        raise Error("ValueError: cramervonmises_2samp: method='exact' is not counted for samples of " + String(m) + " and "
                    + String(n) + " values; use method='asymptotic'")
    var sizes = _path_width(m, n)
    if Int(sizes[3]) > _PATH_WORDS:
        raise Error("ValueError: cramervonmises_2samp: method='exact' is not counted for samples of " + String(m) + " and "
                    + String(n) + " values; use method='asymptotic'")
    var wide = Int(sizes[0])
    var cells = (m + 1) * wide
    var old = prog.work(2 * cells)
    var new = prog.work(2 * cells)
    prep_program_stage(prog.program, SG_PATH_START, cells, old)
    for s in range(1, m + n + 1):  # driver-loop: over the anti-diagonals (one stage each)
        prep_program_stage(prog.program, SG_PATH_STEP, cells, old, new, wide, s, n, Int(sizes[1]), Int(sizes[2]))
        var held = old
        old = new
        new = held
    prep_program_stage(prog.program, SG_PATH_TAIL, d, old + 2 * m * wide, wide, m, n, null, dst)


def _cvm2(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.cramervonmises_2samp(x, y, method='auto', *, axis=0, nan_policy='propagate', keepdims=False)."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var two = _two_plans(a, q, xa.dims, ya.dims, "Array shapes are incompatible for broadcasting.")
    var nx = two.x.n
    var ny = two.y.n
    var n = nx + ny
    var d = two.x.d
    var fields = _two_fields()
    var shape = _shape_of(q, two.x)
    if d == 0 or nx < 2 or ny < 2:
        _all_nan(fields, 2, shape, d, result)
        return
    var sizes: List[Int] = [nx, ny]
    _ = _pool_size(sizes, "cramervonmises_2samp")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var omit = policy == _NP_OMIT
    var method = q[unsafe_offset=_Q_METHOD]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var x = _laid(prog, xo, xa.dims, two.x, True)
    var y = _laid(prog, yo, ya.dims, two.y, True)
    var pool = prog.work(d * n)
    prep_program_stage(prog.program, SK_PLACE, d * nx, x, nx, pool, 1, n, 0, 0)
    prep_program_stage(prog.program, SK_PLACE, d * ny, y, ny, pool, 1, n, nx, 0)
    var pairs = sp_sorted_pairs(prog, pool, -1, n, d, 0)
    var start_x = prog.work(2 * d)
    var start_y = prog.work(2 * d)
    var seg_x = _sorted_lines(prog, x, nx, d, start_x)
    var seg_y = _sorted_lines(prog, y, ny, d, start_y)
    var nbx = _blocks_of(nx)
    var nby = _blocks_of(ny)
    var rec_x = prog.work(4 * d * nbx)
    var rec_y = prog.work(4 * d * nby)
    prep_program_stage(prog.program, SG_CVM2_SUM, d * nbx, seg_x, nx, start_x, nbx, pool, n, pairs, rec_x)
    prep_program_stage(prog.program, SG_CVM2_SUM, d * nby, seg_y, ny, start_y, nby, pool, n, pairs, rec_y)
    var o = prog.alloc(4 * d)
    var null = prog.alloc(6 * d)
    prep_program_stage(prog.program, SG_CVM2_FIN, d, rec_x, nbx, rec_y, nby, start_x, start_y, nx, ny, 1 if omit else 0,
                       method, o, o + 2 * d, null)
    if not omit and (method == 2 or (method == 0 and max(nx, ny) <= SG_CVM_AUTO)):
        _path_stages(prog, nx, ny, d, null, o + 2 * d)
    var nanx = -1
    var nany = -1
    if policy == _NP_RAISE:
        nanx = _flag_word(prog, start_x + 1, 2, nx, d, SM_FLAG_INT_BELOW)
        nany = _flag_word(prog, start_y + 1, 2, ny, d, SM_FLAG_INT_BELOW)
    if not omit:
        lent.put(fields, 0, shape, o)
        lent.put(fields, 1, shape, o + 2 * d)
        var only = lent.run(prog, owners, fields)
        if nanx >= 0:
            _raise_nan(only.address(), nanx)
            _raise_nan(only.address(), nany)
        lent.land(only)
        _ = only^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        _mint(result, fields)
        return
    # the sizes 'omit' leaves: one null for each different pair of them. The host reads them; the second program does too, where the
    # answers stay on the device from a copy of its own there
    var counted = null
    if lent.lends():
        counted = prog.alloc(6 * d)
        prep_program_stage(prog.program, SF_PUT, 3 * d, null, counted)
    var regions: List[Int] = [o, o + 2 * d, counted]
    var words: List[Int] = [2 * d, 2 * d, 6 * d]
    var there = List[Int]()
    var ran = lent.run_between(prog, owners, regions, words, there)
    var arena = ran.address()
    var pair = List[Int]()
    for t in range(d):  # driver-loop: over the tests (the sizes of their samples, two words each)
        var m = Int(_read_d(arena, null + 6 * t))
        var k = Int(_read_d(arena, null + 6 * t + 2))
        var known = m == 0
        for u in range(len(pair) // 2):  # small-loop(the different pairs of sizes)
            if pair[2 * u] == m and pair[2 * u + 1] == k:
                known = True
        if not known:
            pair.append(m)
            pair.append(k)
    if len(pair) == 0:
        lent.carry(fields, 0, shape, there[0])
        lent.carry(fields, 1, shape, there[1])
        lent.close(fields)
    else:
        var second = EncProgram(xprep_r3("work"))
        if lent.lends():
            lent.put(fields, 0, shape, enc_input(second, 2 * d, 0))
        else:
            lent.carry(fields, 0, shape, there[0])
        var pv = enc_input(second, 2 * d, 1)
        if not lent.lends():
            second.inout(pv, 2 * d)
        var held = enc_input(second, 6 * d, 2)
        var room = second.scratch_size  # (a pair's tables end with its p-values: every pair counts in the same scratch words)
        var most = room
        for u in range(len(pair) // 2):  # driver-loop: over the different pairs of sizes (one table each)
            second.scratch_size = room
            _path_stages(second, pair[2 * u], pair[2 * u + 1], d, held, pv)
            most = max(most, second.scratch_size)
        second.scratch_size = most
        lent.put(fields, 1, shape, pv)
        var again = lent.run(second, there, fields)
        lent.land(again)
        _ = again^  # read above
    _ = ran^  # read above, and the second program's input
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _anderson_ksamp(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.anderson_ksamp(samples, *, variant='midrank', method=None): the statistic and the p-value of SciPy's
    result with `variant` given."""
    var k = _sample_count(a)
    if k < 2:
        raise Error("ValueError: anderson_ksamp needs at least two samples")
    var s = _samples_of(a, q, k, False)  # (no axis word: each sample flattened)
    var sizes = List[Int]()
    var table = List[Int]()
    var n = 0
    for j in range(k):  # driver-loop: over the samples
        var one = _count(s.dims[j])
        if one == 0:
            raise Error("ValueError: anderson_ksamp encountered sample without observations")
        sizes.append(one)
        table.append(n)
        table.append(one)
        n += one
    _ = _pool_size(sizes, "anderson_ksamp")
    var prog = EncProgram(xprep_r3("work"))
    var pool = prog.work(n)
    var lines = prog.work(n)
    var start_j = prog.work(2 * k)
    for j in range(k):  # driver-loop: over the samples (one sort each)
        var xo = enc_input(prog, sizes[j], j)
        prep_program_stage(prog.program, SK_PLACE, sizes[j], xo, sizes[j], pool, 1, n, table[2 * j], 0)
        var seg = _sorted_lines(prog, xo, sizes[j], 1, start_j + 2 * j)
        prep_program_stage(prog.program, SK_PLACE, sizes[j], seg, sizes[j], lines, 1, n, table[2 * j], 0)
    var start = prog.work(2)
    var sorted_ = _sorted_lines(prog, pool, n, 1, start)
    var tab = prog.put_ints(table)
    var variant = q[unsafe_offset=_Q_METHOD]
    if variant < 0 or variant > AK_CONTINUOUS:
        raise Error("RuntimeError: stats goodness entry: variant word " + String(variant))
    var nb = _blocks_of(n)
    var rec = prog.work(2 * k * nb)
    prep_program_stage(prog.program, SG_AK_SUM + variant, k * nb, sorted_, n, nb, lines, tab, rec)
    var harm = prog.work(2 * nb)
    var twice = prog.work(2 * nb)
    prep_program_stage(prog.program, SG_AK_HARM, nb, n, harm)
    prep_program_stage(prog.program, SG_AK_G, nb, n, harm, twice)
    var o = prog.alloc(5)
    prep_program_stage(prog.program, SG_AK_FIN, 1, rec, k, nb, tab, n, harm, twice, variant, start, o, o + 2, o + 4)
    var ends = prog.alloc(4)
    prep_program_stage(prog.program, SM_WIDEN, 1, sorted_, ends)
    prep_program_stage(prog.program, SM_WIDEN, 1, sorted_ + n - 1, ends + 2)
    var o_p = o + 2
    var handle = q[unsafe_offset=_Q_RESAMPLE]
    if handle != 0:
        # (lane w810) a PermutationMethod: the sum before it is standardized, over the ways to share the pool out
        var rs: StResample = seam_split_resample_of_handle(handle, False, "anderson_ksamp")
        var wide = widened(prog, sorted_, n)
        var own = widened(prog, lines, n)
        var split = prog.work(n)
        prep_program_stage(prog.program, SN_SPLIT, n, wide, n, own, tab, split)
        var w = NullOf(SNN_AK + variant, wide, 0, n, -1, 1, k, tab, 0, n + k)
        var stat = observed(prog, w, split)
        o_p = grouped_tail(prog, w, sizes, stat, 2, rs, "anderson_ksamp").pvalue
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var fields = _two_fields()
    var scalar = List[Int]()
    lent.put(fields, 0, scalar, o)
    lent.put(fields, 1, scalar, o_p)
    var ran = lent.run(prog, s.addrs, fields)
    var arena = ran.address()
    if not (_w32(arena, nanw) > Float32(0)) and _read_d(arena, ends) == _read_d(arena, ends + 2):
        raise Error("ValueError: anderson_ksamp needs more than one distinct observation")
    lent.land(ran)
    var cap = _w32(arena, o + 4) if handle == 0 else Float32(0)
    if cap < Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "p-value capped: true value larger than 0.25.")
    elif cap > Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "p-value floored: true value smaller than 0.001.")
    _ = ran^  # read above
    _ = len(s.addrs)  # the caller's words, alive past the run
    _mint(result, fields)


def _epps_singleton(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.epps_singleton_2samp(x, y, t=(0.4, 0.8), *, axis=0, nan_policy='propagate', keepdims=False)."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var points = fn_numbers(a[unsafe_offset=_A_NUMBERS], q[unsafe_offset=_Q_NUMBERS])
    var count = len(points)
    if count < 1 or count > _ES_POINTS:
        raise Error("ValueError: epps_singleton_2samp: t takes 1 to " + String(_ES_POINTS) + " points, got " + String(count))
    var at = List[D64]()
    for u in range(count):  # small-loop(the points)
        if not (points[u] > 0.0):
            raise Error("ValueError: t must contain positive elements only.")
        at.append(dw(points[u]))
    var two = _two_plans(a, q, xa.dims, ya.dims, "Array shapes are incompatible for broadcasting.")
    var nx = two.x.n
    var ny = two.y.n
    var n = nx + ny
    var d = two.x.d
    var fields = _two_fields()
    var shape = _shape_of(q, two.x)
    if d == 0 or nx < 5 or ny < 5:
        _all_nan(fields, 2, shape, d, result)
        return
    var sizes: List[Int] = [nx, ny]
    _ = _pool_size(sizes, "epps_singleton_2samp")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var x = _laid(prog, xo, xa.dims, two.x, True)
    var y = _laid(prog, yo, ya.dims, two.y, True)
    var pool = prog.work(d * n)
    prep_program_stage(prog.program, SK_PLACE, d * nx, x, nx, pool, 1, n, 0, 0)
    prep_program_stage(prog.program, SK_PLACE, d * ny, y, ny, pool, 1, n, nx, 0)
    var start = prog.work(2 * d)
    var seg = _sorted_lines(prog, pool, n, d, start)
    var scale = prog.work(2 * d)
    prep_program_stage(prog.program, SG_ES_SCALE, d, seg, n, start, scale)
    var pw = _words(prog, at)
    var w = 2 * count
    var mean_x = prog.work(4 * d * w)
    var mean_y = prog.work(4 * d * w)
    var nbx = _blocks_of(nx)
    var nby = _blocks_of(ny)
    var cells = d * w * w
    # (the blocks' sums of the means, then, in the same words, those of the products)
    var rec_x = prog.work(4 * cells * nbx)
    var rec_y = prog.work(4 * cells * nby)
    prep_program_stage(prog.program, SG_ES_MEAN, d * w * nbx, x, nx, pw, count, scale, nbx, rec_x)
    prep_program_stage(prog.program, SG_ES_MEAN, d * w * nby, y, ny, pw, count, scale, nby, rec_y)
    prep_program_stage(prog.program, SG_ES_FOLD, d * w, rec_x, nbx, mean_x)
    prep_program_stage(prog.program, SG_ES_FOLD, d * w, rec_y, nby, mean_y)
    var cross_x = prog.work(4 * cells)
    var cross_y = prog.work(4 * cells)
    prep_program_stage(prog.program, SG_ES_CROSS, cells * nbx, x, nx, pw, count, scale, nbx, rec_x, mean_x)
    prep_program_stage(prog.program, SG_ES_CROSS, cells * nby, y, ny, pw, count, scale, nby, rec_y, mean_y)
    prep_program_stage(prog.program, SG_ES_FOLD, cells, rec_x, nbx, cross_x)
    prep_program_stage(prog.program, SG_ES_FOLD, cells, rec_y, nby, cross_y)
    var room = prog.work(4 * d * w * w)
    var o = prog.alloc(4 * d)
    var short = prog.work(d)
    prep_program_stage(prog.program, SG_ES_FIN, d, mean_x, mean_y, cross_x, cross_y, count, nx, ny,
                       1 if policy == _NP_OMIT else 0, room, o, o + 2 * d, short)
    var shortw = _fsum_tree(prog, short, d)
    var nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW) if policy == _NP_RAISE else -1
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o + 2 * d)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if nanw >= 0:
        _raise_nan(arena, nanw)
    if _w32(arena, shortw) > Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "Estimated covariance matrix does not have full rank. This indicates a bad "
                      + "choice of the input t and the test might not be consistent.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _closed_family(law: Int) -> Int:
    """The family (SGD_*) of a continuous law's code (core/special_tails_eval.mojo: the one list of laws, ks_1samp's) whose
    maximum-likelihood location and scale are closed forms here, -1 for every other law."""
    if law == ST_NORM:
        return SGD_NORM
    if law == ST_MORE + CONT_EXPON:
        return SGD_EXPON
    if law == ST_MORE + CONT_UNIFORM:
        return SGD_UNIFORM
    if law == ST_MORE + CONT_LAPLACE:
        return SGD_LAPLACE
    return -1


def _draws_of(q: FnIntPtr, n: Int, most: Int) raises -> Int:
    """n_mc_samples, refused where the lines would hold more than `most` values."""
    var draws = q[unsafe_offset=_Q_DRAWS]
    if draws < 1 or draws > most // n - 1:
        raise Error("ValueError: goodness_of_fit: n_mc_samples must be at least 1 and simulate at most " + String(most)
                    + " values, got " + String(draws) + " samples of " + String(n))
    return draws


def _drawn_lines(mut prog: EncProgram, q: FnIntPtr, n: Int, lines: Int, start: Int) raises -> Int:
    """The sorted lines of n float32 values: the sample (the program's first input) as line 0, whole draws of 24 bits as the others
    (x_prep/stats_goodness.mojo THE MONTE CARLO NULL). START as `_sorted_lines` writes it."""
    var seed = UInt64(q[unsafe_offset=_Q_SEED])
    if q[unsafe_offset=_Q_SEED_GIVEN] == 0:
        seed = seed_of_none(SEED_NONE_SAMPLER, "goodness_of_fit")
    var x = enc_input(prog, n, 0)
    var raw_ = prog.work(lines * n)
    var seeds: List[D64] = [seed]
    prep_program_stage(prog.program, SG_DRAW, lines * n, n, _words(prog, seeds), raw_)
    prep_program_stage(prog.program, SK_PLACE, n, x, n, raw_, 1, n, 0, 0)  # (line 0 is the sample)
    return _sorted_lines(prog, raw_, n, lines, start)


def _goodness_fields(mut lent: StatsLent, stats: Int, pv: Int, draws: Int, row: Int, shapes: Int) raises -> FnResult:
    """goodness_of_fit's result, placed before the run that writes it: the statistic, its p-value, the simulated ones, and what the data
    were compared with, the binary64 words loc, scale and then the `shapes` shape parameters at `row`."""
    var names: List[String] = [String("statistic"), String("pvalue"), String("null_distribution"), String("loc"),
                               String("scale"), String("shapes")]
    var fields = _fields_of(names^)
    var scalar = List[Int]()
    var many: List[Int] = [draws]
    lent.put(fields, 0, scalar, stats)
    lent.put(fields, 1, scalar, pv)
    lent.put(fields, 2, many, stats + 2)
    lent.put(fields, 3, scalar, row)
    lent.put(fields, 4, scalar, row + 2)
    var held: List[Int] = [shapes]
    lent.put(fields, 5, held, row + 4)
    return fields^


def _law_lines(mut prog: EncProgram, law: Int, which: Int, seg: Int, n: Int, lines: Int, row: List[D64], free: List[Int],
               shapes_free: Bool, stats: Int) raises:
    """The statistic of every line against a law whose fit is no closed form of the line, into STATS: line 0, the sample, against the
    parameter row it was fitted to; each other line, the law's quantiles of its draws, against the row fitted to IT, by the
    search of the law's own fit (x_prep/stats_fit_entry.mojo THE SEARCH: the same likelihood, step, tolerances and limit, all
    lines a round) from the row it was drawn from. x_prep/stats_goodness.mojo THE LAWS' LINES.
    The draws stand at location 0 and scale 1: the fit and the statistic move with a line that is shifted and stretched, so the
    null distribution is the same, and the search's tolerances are then relative to the scale. levy_stable's own location
    shifts with its scale at alpha = 1, so its lines are drawn as they are."""
    var draws = lines - 1
    var wide = 6 if dist_fourth(law) else 5
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var values = prog.work(2 * lines * n)
    prep_program_stage(prog.program, SM_WIDEN, n, seg, values)
    var from_ = row.copy()
    if law != ST_LEVY_STABLE:
        from_[2] = D64_ZERO
        from_[3] = D64_ONE
    var fromw = _words(prog, from_)
    var drawn = values + 2 * n
    prep_program_stage(prog.program, SG_LINE_PROB, draws * n, seg + n, drawn)
    prep_program_stage(prog.program, SK_DIST + law, draws * n, drawn, fromw, drawn, 0, 0, 0, SK_DIST_PPF)
    # Filliben's correlation is the same at any location and scale: with the shapes known no line is fitted, and one row serves
    var rows = fromw
    var apart = 0
    if which != SGS_FILLIBEN or shapes_free:
        rows = prog.work(2 * wide * lines)
        apart = 2 * wide
        prep_program_stage(prog.program, SG_LINE_START, wide, _words(prog, row), wide, rows)
        var held = List[D64](capacity=wide)
        for j in range(wide):  # small-loop(a parameter row's words)
            held.append(from_[j])
        var count = len(free)
        var first = sf_search_state(held, free, dw(_LINE_RISE))
        var words = len(first)
        var points = sf_search_points(count)
        var states = prog.work(2 * words * draws)
        var records = 2 * SK_AD_REC * nb * points
        var rec = prog.work(records * draws)
        var limit = _LINE_LIMIT * count
        var places = sf_search_places(free)
        var trials = states + 2 * sf_search_rows_at(count)
        prep_program_stage(prog.program, SG_LINE_START, words * draws, _words(prog, first), words, states)
        for _ in range(limit + 2):  # driver-loop: over the searches' iterations (each evaluates a point of the limit's; an ended one's blocks return at once)
            prep_program_stage(prog.program, SK_DIST + law, draws * points * nb, drawn, n, 0, nb, trials, rec, SK_DIST_NLL, points,
                               2 * words)
            prep_program_stage(prog.program, SG_LINE_STEP, draws, n, nb, rec, states, count, places, limit, wide, 2 * words, records)
        prep_program_stage(prog.program, SG_LINE_ROW, draws, states, count, places, wide, 2 * words, rows + apart)
    if which == SGS_FILLIBEN:
        var medians = prog.work(2 * n)
        prep_program_stage(prog.program, SG_MEDIAN, n, n, medians)
        var sums = prog.work(12 * lines * nb)
        # (a line's middle value stands for its mean: any centre gives the same correlation)
        prep_program_stage(prog.program, SK_DIST + law, lines * nb, values, n, nb, 0, medians, values + 2 * (n // 2), SK_DIST_PPCC,
                           sums, rows, 2 * n, apart)
        prep_program_stage(prog.program, SY_CORRELATION, lines, sums, nb, lines, n, stats, -1, 0)
        return
    var logs = prog.work(4 * lines * n)
    prep_program_stage(prog.program, SX_LOGS + law, lines * nb, values, n, rows, nb, apart, logs)
    prep_program_stage(prog.program, SG_LINE_STAT + which, lines, logs, n, stats)


comptime _ENDS_AT_THE_DATA = ("ValueError: goodness_of_fit: the distribution fitted to the data ends at their least or greatest value, where "
                              "Anderson and Darling's statistic is infinite for any data: take statistic='ks' or 'cvm'")


def _ends_at_the_data(law: Int, loc_free: Bool, scale_free: Bool) -> Bool:
    """Whether the law's own maximum-likelihood fit puts an end of its support at a value of the data itself (x_prep/stats_fit_entry.mojo
    `_likeliest`): that value's distribution function is 0 or 1, or a rounding from it, so 'ad' would compare the rounding."""
    var row = law - ST_MORE
    if row == CONT_HALFNORM or row == CONT_HALFCAUCHY or row == LAW_HALFLOGISTIC:
        return loc_free
    if row == CONT_PARETO:
        return loc_free or scale_free
    return row == CONT_POWERLAW and scale_free


def _goodness_law(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, law: Int, shapes: List[Float64], count: Int, result: Int) raises:
    """goodness_of_fit of every law but the four with a closed fit. What is not known is fitted by the law's own maximum-likelihood
    fit, `stats.<law>.fit`'s (x_prep/seam_law_fit.mojo), and each simulated sample likewise (`_law_lines`).
    NOTHING TO FIT and a statistic of the distribution function: a sample of the law is the law's quantile of a uniform
    sample, and its distribution function there the uniform sample itself, whatever the law (the probability integral
    transform), so the null's lines are the uniform family's (`_fit_line` with both parameters known, 0 and 1) and only the
    data read the law: by ks_1samp's and cramervonmises' blocks, or the logarithms of its tails for Anderson and Darling's."""
    var which = q[unsafe_offset=_Q_METHOD]
    var n = _first_array(a, q).count()
    var draws = _draws_of(q, n, _MAX_DRAWS)
    var lines = draws + 1
    if q[unsafe_offset=_Q_SCALE_GIVEN] != 0 and not (f[unsafe_offset=1] > 0.0):
        raise Error("ValueError: goodness_of_fit: known_scale must be positive")
    # the law's six parameter words (shape 1, shape 2, loc, scale, shape 3, shape 4: `law_words`' places)
    var row: List[Float64] = [0.0, 0.0, f[unsafe_offset=0], f[unsafe_offset=1] if q[unsafe_offset=_Q_SCALE_GIVEN] != 0 else 1.0, 0.0, 0.0]
    var known = (4 if q[unsafe_offset=_Q_LOC_GIVEN] != 0 else 0) | (8 if q[unsafe_offset=_Q_SCALE_GIVEN] != 0 else 0)
    var order = List[Int]()  # the law's parameters by their words, in SciPy's order: the shapes, loc, scale
    for i in range(count):  # small-loop(at most four shape parameters)
        order.append(i if i < 2 else i + 2)
        if len(shapes) != 0:
            row[order[i]] = shapes[i]
            known |= 1 << order[i]
    order.append(2)
    order.append(3)
    var free = List[Int]()
    for i in range(len(order)):  # small-loop(over the parameters)
        if (known >> order[i]) & 1 == 0:
            free.append(order[i])
    var shapes_free = False
    if len(free) != 0 or which == SGS_FILLIBEN:
        _ = _draws_of(q, n, _MAX_LAW_DRAWS)  # (the lines are held as float64 values with their tails)
    if len(free) != 0:
        if law == ST_MORE + CONT_VONMISES and (known & 4) == 0:
            raise Error("ValueError: goodness_of_fit: 'vonmises' is a distribution of angles, and a statistic of its distribution "
                        + "function depends on where the circle is cut, which a fitted loc would move: give known_loc (the data "
                        + "within pi of it), or take 'vonmises_line'")
        if which == SGS_AD and _ends_at_the_data(law, (known & 4) == 0, (known & 8) == 0):
            raise Error(String(_ENDS_AT_THE_DATA))
        var asked: List[Int] = [known]
        seam_law_fit(law, a[unsafe_offset=0], n, Int(asked.unsafe_ptr()), Int(row.unsafe_ptr()))
        var fitted = asked[0]
        free.clear()
        for i in range(len(order)):  # small-loop(over the parameters)
            if (fitted >> order[i]) & 1 != 0:
                free.append(order[i])
                shapes_free = shapes_free or i < count
    var par = List[D64](capacity=6)
    for j in range(6):  # small-loop(a parameter row's words)
        par.append(dw(row[j]))
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var start = prog.work(2 * lines)
    var seg = _drawn_lines(prog, q, n, lines, start)
    var stats = prog.alloc(2 * lines)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    if len(free) != 0 or which == SGS_FILLIBEN:
        _law_lines(prog, law, which, seg, n, lines, par, free, shapes_free, stats)
    else:
        var parw = _words(prog, par)
        var unread = prog.work(6)
        if which == SGS_KS:
            var rec = prog.work(2 * SK_KS_REC * nb)
            prep_program_stage(prog.program, SK_DIST + law, nb, seg, n, start, nb, parw, rec, SK_DIST_KS)
            prep_program_stage(prog.program, SK_KS_FIN, 1, rec, nb, start, n, 0, 0, KS_ASYMP, stats, unread, unread + 2, unread + 4)
        elif which == SGS_CVM:
            var rec = prog.work(2 * nb)
            prep_program_stage(prog.program, SK_DIST + law, nb, seg, n, start, nb, parw, rec, SK_DIST_CVM)
            prep_program_stage(prog.program, SG_CVM_FIN, 1, rec, nb, start, n, 0, stats, unread)
        else:
            var values = prog.work(2 * n)
            var logs = prog.work(4 * n)
            prep_program_stage(prog.program, SM_WIDEN, n, seg, values)
            prep_program_stage(prog.program, SX_LOGS + law, nb, values, n, parw, nb, 0, logs)
            prep_program_stage(prog.program, SG_LINE_STAT + SGS_AD, 1, logs, n, stats)
        # the null: lines 1 .. of the uniform sample (k + 1/2) / 2^24 against the uniform law, location 0 and scale 1 both known
        # (`_fit_line` writes STATS from its FIRST line, 1, on: the data's statistic above stands)
        var unit: List[D64] = [D64_ZERO, D64_ONE]
        var unitw = _words(prog, unit)
        prep_program_stage(prog.program, SG_FIT + SGS_N * SGD_UNIFORM + which, draws, seg, n, 3, unitw, unitw, stats, 1, 0)
    var o = prog.alloc(2)
    prep_program_stage(prog.program, SG_FIT_FIN, 1, stats, lines, 1 if which == SGS_FILLIBEN else 0, o)
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var ends = which == SGS_AD and len(free) != 0
    var first = stats
    if ends and lent.lends():  # (the statistic stays on the device; the host tests a copy of it)
        first = prog.alloc(2)
        prep_program_stage(prog.program, FI_BASE + FI_TAKE, 1, stats, 2, first, -1, 0)
    var held: List[D64] = [par[2], par[3]]
    for i in range(count):  # small-loop(at most four shape parameters)
        held.append(par[order[i]])
    var fields = _goodness_fields(lent, stats, o, draws, _words(prog, held), count)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, nanw) > Float32(0):
        raise Error("ValueError: goodness_of_fit: `data` must hold no NaN")
    if ends and deq(_read_d(arena, first), D64_INF):
        raise Error(String(_ENDS_AT_THE_DATA))
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _goodness(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.goodness_of_fit(dist, data, *, known_params, statistic='ad', n_mc_samples=9999, rng=None). `dist` is a
    continuous law by its name: the one list of laws ks_1samp, kstest and cramervonmises take (the schema's spellings are
    the laws' codes of core/special_tails_eval.mojo; a name that is no law is refused there, in words). norm, expon,
    uniform and laplace, whose maximum-likelihood location and scale are closed forms, fit what is not known in the line's own
    unit (a normal one's fitted scale, about a fitted mean, is by divisor n - 1, as SciPy fits it here); every other law fits it
    by its own fit (`_goodness_law`)."""
    var xa = _first_array(a, q)
    if len(xa.dims) != 1 or xa.count() == 0:
        raise Error("ValueError: goodness_of_fit: `data` must be a one-dimensional array of at least one value")
    var law = q[unsafe_offset=_Q_CODE]
    var which = q[unsafe_offset=_Q_METHOD]
    if law < 0 or law >= ST_DIST_COUNT or dist_discrete(law) or which < 0 or which >= SGS_N:
        raise Error("RuntimeError: stats goodness entry: distribution " + String(law) + ", statistic " + String(which))
    var shapes = fn_numbers(a[unsafe_offset=_A_NUMBERS], q[unsafe_offset=_Q_NUMBERS])
    var count = cont_shape_count(law)
    if len(shapes) != 0 and len(shapes) != count:
        raise Error("TypeError: goodness_of_fit: known_shapes holds the distribution's " + String(count)
                    + " shape parameter(s), all of them or none; got " + String(len(shapes)) + " values")
    var dist = _closed_family(law)
    if dist < 0:
        _goodness_law(lent, a, q, f, law, shapes, count, result)
        return
    var n = xa.count()
    var draws = _draws_of(q, n, _MAX_DRAWS)
    if q[unsafe_offset=_Q_SCALE_GIVEN] != 0 and not (f[unsafe_offset=1] > 0.0):
        raise Error("ValueError: goodness_of_fit: known_scale must be positive")
    var known = (1 if q[unsafe_offset=_Q_LOC_GIVEN] != 0 else 0) | (2 if q[unsafe_offset=_Q_SCALE_GIVEN] != 0 else 0)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var lines = draws + 1
    var start = prog.work(2 * lines)
    var seg = _drawn_lines(prog, q, n, lines, start)
    var par: List[D64] = [dw(f[unsafe_offset=0]) if (known & 1) != 0 else D64_ZERO, dw(f[unsafe_offset=1]) if (known & 2) != 0 else D64_ONE]
    var parw = _words(prog, par)
    var fitted = prog.alloc(4)
    var stats = prog.alloc(2 * lines)
    var medians = 0
    if which == SGS_FILLIBEN:
        medians = prog.work(2 * n + 2 * (n + 1))  # (and what line 0 makes of them for every line: `_fit_line`)
        prep_program_stage(prog.program, SG_MEDIAN, n, n, medians)
    var op = SG_FIT + SGS_N * dist + which
    prep_program_stage(prog.program, op, 1, seg, n, known, parw, fitted, stats, 0, medians)
    prep_program_stage(prog.program, op, draws, seg, n, known, parw, fitted, stats, 1, medians)
    var o = prog.alloc(2)
    prep_program_stage(prog.program, SG_FIT_FIN, 1, stats, lines, 1 if which == SGS_FILLIBEN else 0, o)
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var fields = _goodness_fields(lent, stats, o, draws, fitted, 0)  # (these four laws have no shape parameter)
    var ran = lent.run(prog, owners, fields)
    if _w32(ran.address(), nanw) > Float32(0):
        raise Error("ValueError: goodness_of_fit: `data` must hold no NaN")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_goodness_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.goodness.v1" (module note): programs on this library's x_prep transport."""
    try:
        if (na != SG_FN_ADDRESSES or np != SG_FN_INTS or nf != SG_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats goodness entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var lent = StatsLent()
        if operation == SG_FN_AK:
            lent.samples(r.a, SG_FN_ADDRESSES, 0)
        else:
            lent.array(r.a, q, SG_FN_ADDRESSES, 0, 0, _Q_DTYPES)
            lent.array(r.a, q, SG_FN_ADDRESSES, 1, 9, _Q_DTYPES + 1)
        var a = lent.words(r.a)
        if operation == SG_FN_CVM:
            _cvm(lent, a, q, result)
        elif operation == SG_FN_CVM2:
            _cvm2(lent, a, q, result)
        elif operation == SG_FN_AK:
            _anderson_ksamp(lent, a, q, result)
        elif operation == SG_FN_ES:
            _epps_singleton(lent, a, q, result)
        elif operation == SG_FN_FIT:
            _goodness(lent, a, q, r.f, result)
        else:
            raise Error("RuntimeError: unknown stats goodness function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
