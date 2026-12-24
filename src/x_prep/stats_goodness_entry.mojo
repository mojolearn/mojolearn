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
    args or epps_singleton_2samp's t (float64 elements), 3 axis's sequence (as the measures')
  ints (SG_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form, 19 axis, 21 nan_policy, 22 the method (cramervonmises_2samp: 0 'auto', 1 'asymptotic', 2 'exact') or variant
    (anderson_ksamp: AK_*) or statistic (goodness_of_fit: SGS_*), 23 the distribution's code (cramervonmises: as
    ks_1samp's; goodness_of_fit: SGD_*), 24 the count of the elements at address 2, 25 keepdims, 26 n_mc_samples, 27 the
    seed, 28 rng given, 29 known_loc given, 30 known_scale given, 32 axis's sequence count
  floats (SG_FN_FLOATS): 0 known_loc, 1 known_scale
THE RESULT: a RESULT this entry mints, the fields of SciPy's result object in its order.

THE SEED: goodness_of_fit's counter stream; none given is core/seed_none.mojo's sampler group, fixed.

THE GPU PATH. Every loop over the data is in the units of x_prep programs on this library's x_prep transport; one program a
call, cramervonmises_2samp two where nan_policy='omit' leaves the tests samples of different sizes (their exact nulls are
different tables: the host reads the sizes).

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_ONE, D64_ZERO, dw
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, fn_numbers
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from x_prep.axis_plan import _count
from x_prep.fn_prog_run import fn_prog_run, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_scprep_run import sp_sorted_pairs
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_goodness import (
    SG_AK_FIN, SG_AK_G, SG_AK_HARM, SG_AK_SUM, SG_CVM2_FIN, SG_CVM2_SUM, SG_CVM_AUTO, SG_CVM_FIN, SG_DRAW, SG_ES_CROSS,
    SG_ES_FIN, SG_ES_FOLD, SG_ES_MEAN, SG_ES_SCALE, SG_FIT, SG_FIT_FIN, SG_MEDIAN, SG_PATH_START, SG_PATH_STEP, SG_PATH_TAIL,
    SGD_N, SGS_FILLIBEN, SGS_N, AK_CONTINUOUS,
)
from core.msel_split_words import StResample
from core.seam_split import seam_split_resample_of_handle
from x_prep.stats_nulls import SN_SPLIT, SNN_AK
from x_prep.stats_nulls_run import NullOf, grouped_tail, observed, widened
from x_prep.stats_ktests import SK_BLOCK, SK_DIST, SK_DIST_CVM, SK_PLACE
from x_prep.stats_ktests_entry import _pool_size, _reference, _two_fields
from x_prep.stats_measures import SM_FLAG_INT_BELOW, SM_WIDEN
from x_prep.stats_measures_entry import (
    _copy_words, _first_array, _flag_word, _fsum_tree, _laid, _mint, _read_d, _sample_count, _samples_of, _second_array,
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
comptime SG_FN_INTS = 33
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

#: cramervonmises_2samp's exact null: the most float32 words of its two tables together (1 GiB)
comptime _PATH_WORDS = 268435456
#: epps_singleton_2samp: the most points of the characteristic functions (a matrix of twice as many rows is inverted)
comptime _ES_POINTS = 16
#: goodness_of_fit: the most values its simulated samples hold together
comptime _MAX_DRAWS = 268435456


def _cvm(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.cramervonmises(rvs, cdf, args=(), *, axis=0, nan_policy='propagate', keepdims=False), `cdf` a served
    distribution by name."""
    var dist = q[_Q_CODE]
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
    var policy = q[_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[0]]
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
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if nanw >= 0:
        _raise_nan(arena, nanw)
    _copy_words(fields.alloc(0, shape), arena, o, 2 * d)
    _copy_words(fields.alloc(1, shape), arena, o + 2 * d, 2 * d)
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


def _cvm2(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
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
    var policy = q[_Q_NAN_POLICY]
    var omit = policy == _NP_OMIT
    var method = q[_Q_METHOD]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[0], a[1]]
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
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if nanx >= 0:
        _raise_nan(arena, nanx)
        _raise_nan(arena, nany)
    _copy_words(fields.alloc(0, shape), arena, o, 2 * d)
    if not omit:
        _copy_words(fields.alloc(1, shape), arena, o + 2 * d, 2 * d)
    else:
        # the sizes 'omit' leaves: one null for each different pair of them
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
            _copy_words(fields.alloc(1, shape), arena, o + 2 * d, 2 * d)
        else:
            var second = EncProgram(xprep_r3("work"))
            var lent: List[Int] = [arena + 4 * (o + 2 * d), arena + 4 * null]
            var pv = enc_input(second, 2 * d, 0)
            second.inout(pv, 2 * d)
            var held = enc_input(second, 6 * d, 1)
            for u in range(len(pair) // 2):  # driver-loop: over the different pairs of sizes (one table each)
                _path_stages(second, pair[2 * u], pair[2 * u + 1], d, held, pv)
            var again = fn_prog_run(fn_select_plan().route, second, lent)
            _copy_words(fields.alloc(1, shape), again.address(), pv, 2 * d)
            _ = again^  # read above
    _ = ran^  # read above, and the second program's input
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _anderson_ksamp(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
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
    var variant = q[_Q_METHOD]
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
    var handle = q[_Q_RESAMPLE]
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
    var ran = fn_prog_run(fn_select_plan().route, prog, s.addrs)
    var arena = ran.address()
    if not (_w32(arena, nanw) > Float32(0)) and _read_d(arena, ends) == _read_d(arena, ends + 2):
        raise Error("ValueError: anderson_ksamp needs more than one distinct observation")
    var fields = _two_fields()
    var scalar = List[Int]()
    _copy_words(fields.alloc(0, scalar), arena, o, 2)
    _copy_words(fields.alloc(1, scalar), arena, o_p, 2)
    var cap = _w32(arena, o + 4) if handle == 0 else Float32(0)
    if cap < Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "p-value capped: true value larger than 0.25.")
    elif cap > Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "p-value floored: true value smaller than 0.001.")
    _ = ran^  # read above
    _ = len(s.addrs)  # the caller's words, alive past the run
    _mint(result, fields)


def _epps_singleton(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.epps_singleton_2samp(x, y, t=(0.4, 0.8), *, axis=0, nan_policy='propagate', keepdims=False)."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var points = fn_numbers(a[_A_NUMBERS], q[_Q_NUMBERS])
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
    var policy = q[_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[0], a[1]]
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
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if nanw >= 0:
        _raise_nan(arena, nanw)
    if _w32(arena, shortw) > Float32(0):
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "Estimated covariance matrix does not have full rank. This indicates a bad "
                      + "choice of the input t and the test might not be consistent.")
    _copy_words(fields.alloc(0, shape), arena, o, 2 * d)
    _copy_words(fields.alloc(1, shape), arena, o + 2 * d, 2 * d)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _goodness(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.goodness_of_fit(dist, data, *, known_params, statistic='ad', n_mc_samples=9999, rng=None) for the
    distributions whose maximum-likelihood location and scale are closed forms (a normal one's fitted scale, about a fitted
    mean, is by divisor n - 1, as SciPy fits it here)."""
    var xa = _first_array(a, q)
    if len(xa.dims) != 1 or xa.count() == 0:
        raise Error("ValueError: goodness_of_fit: `data` must be a one-dimensional array of at least one value")
    var dist = q[_Q_CODE]
    var which = q[_Q_METHOD]
    if dist < 0 or dist >= SGD_N or which < 0 or which >= SGS_N:
        raise Error("RuntimeError: stats goodness entry: distribution " + String(dist) + ", statistic " + String(which))
    var n = xa.count()
    var draws = q[_Q_DRAWS]
    if draws < 1 or draws > _MAX_DRAWS // n - 1:
        raise Error("ValueError: goodness_of_fit: n_mc_samples must be at least 1 and simulate at most " + String(_MAX_DRAWS)
                    + " values, got " + String(draws) + " samples of " + String(n))
    if q[_Q_SCALE_GIVEN] != 0 and not (f[1] > 0.0):
        raise Error("ValueError: goodness_of_fit: known_scale must be positive")
    var seed = UInt64(q[_Q_SEED])
    if q[_Q_SEED_GIVEN] == 0:
        seed = seed_of_none(SEED_NONE_SAMPLER, "goodness_of_fit")
    var known = (1 if q[_Q_LOC_GIVEN] != 0 else 0) | (2 if q[_Q_SCALE_GIVEN] != 0 else 0)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[0]]
    var x = enc_input(prog, n, 0)
    var lines = draws + 1
    var raw_ = prog.work(lines * n)
    var seeds: List[D64] = [seed]
    var seedw = _words(prog, seeds)
    prep_program_stage(prog.program, SG_DRAW, lines * n, n, seedw, raw_)
    prep_program_stage(prog.program, SK_PLACE, n, x, n, raw_, 1, n, 0, 0)  # (line 0 is the sample)
    var start = prog.work(2 * lines)
    var seg = _sorted_lines(prog, raw_, n, lines, start)
    var par: List[D64] = [dw(f[0]) if (known & 1) != 0 else D64_ZERO, dw(f[1]) if (known & 2) != 0 else D64_ONE]
    var parw = _words(prog, par)
    var fitted = prog.alloc(4)
    var stats = prog.alloc(2 * lines)
    var medians = 0
    if which == SGS_FILLIBEN:
        medians = prog.work(2 * n)
        prep_program_stage(prog.program, SG_MEDIAN, n, n, medians)
    var op = SG_FIT + SGS_N * dist + which
    prep_program_stage(prog.program, op, 1, seg, n, known, parw, fitted, stats, 0, medians)
    prep_program_stage(prog.program, op, draws, seg, n, known, parw, fitted, stats, 1, medians)
    var o = prog.alloc(2)
    prep_program_stage(prog.program, SG_FIT_FIN, 1, stats, lines, 1 if which == SGS_FILLIBEN else 0, o)
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if _w32(arena, nanw) > Float32(0):
        raise Error("ValueError: goodness_of_fit: `data` must hold no NaN")
    var names: List[String] = [String("statistic"), String("pvalue"), String("null_distribution"), String("loc"),
                               String("scale")]
    var fields = _fields_of(names^)
    var scalar = List[Int]()
    var many: List[Int] = [draws]
    _copy_words(fields.alloc(0, scalar), arena, stats, 2)
    _copy_words(fields.alloc(1, scalar), arena, o, 2)
    _copy_words(fields.alloc(2, many), arena, stats + 2, 2 * draws)
    _copy_words(fields.alloc(3, scalar), arena, fitted, 2)
    _copy_words(fields.alloc(4, scalar), arena, fitted + 2, 2)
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
        var a = r.a
        var q = r.q
        if operation == SG_FN_CVM:
            _cvm(a, q, result)
        elif operation == SG_FN_CVM2:
            _cvm2(a, q, result)
        elif operation == SG_FN_AK:
            _anderson_ksamp(a, q, result)
        elif operation == SG_FN_ES:
            _epps_singleton(a, q, result)
        elif operation == SG_FN_FIT:
            _goodness(a, q, r.f, result)
        else:
            raise Error("RuntimeError: unknown stats goodness function " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
