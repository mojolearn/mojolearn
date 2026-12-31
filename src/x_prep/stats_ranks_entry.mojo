# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE RANK ASSOCIATIONS AND THE CROSS TABLE (lane w765b, 2026-12-23): SciPy 1.18's
`scipy.stats.page_trend_test`, `weightedtau`, `chatterjeexi`, `somersd`, `QuantileTestResult.confidence_interval` (as
`quantile_test_confidence_interval`), `contingency.crosstab` and `contingency.margins`, on the table
"mojolearn.stats.ranks.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the
summary statistics' table). core/schema/functions/stats_ranks.json and stats_contingency.json describe the public functions
over the operations below.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: kendalltau weighs every
pair alike, spearmanr correlates ranks, friedmanchisquare has no order among its treatments; metrics' contingency matrix
is of two vectors of class codes for its scores and no public answer; none of the names above was served.

THE OPERATIONS: 0 page_trend_test, 1 weightedtau, 2 chatterjeexi, 3 somersd, 4 quantile_test_confidence_interval,
5 contingency.crosstab, 6 contingency.margins.
THE REQUEST (descriptor; every word borrowed for the call; the words named "as the measures'" are read by
x_prep/stats_measures_entry.mojo's functions at the same places):
  addresses (SR_FN_ADDRESSES): 0 the first array (somersd, margins: binary64), or crosstab's list; 1 the second (0: not
    given), or crosstab's list of levels; 2 page_trend_test's predicted ranks or weightedtau's ranks (float64 elements); 3
    axis's sequence (as the measures')
  ints (SR_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form, 19 axis, 20 alternative (0 'two-sided', 1 'less', 2 'greater'), 21 nan_policy, 22 page_trend_test's method (0
    'auto', 1 'asymptotic', 2 'exact'), 23 a flag (page_trend_test: ranked; weightedtau: additive; chatterjeexi:
    y_continuous; crosstab: sparse), 24 weightedtau's rank form (0 None, 1 a bool, 2 an array), 25 keepdims, 26 rank's bool, 27 the count of
    the elements at address 2, 28 predicted ranks given, 32 axis's sequence count, 33 and 34 the two
    arrays' dtype words (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SR_FN_FLOATS): 0 the quantile's probability, 1 confidence_level
THE RESULT: a RESULT this entry mints, the fields of SciPy's result object in its order.

SEED: chatterjeexi's PermutationMethod draws from its own rng (x_prep/stats_nulls_run.mojo); nothing else here draws.

THE GPU PATH. Every loop over the data is in the units of x_prep programs on this library's x_prep transport; one program a
call, crosstab and somersd two (the table's extents are the first one's answer). The host reads summed flags, counts and
the answers.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_ONE, dw, dmul, dfrom_int
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, FN_F64, FN_I32, FN_I64, field_text, fn_lent, fn_numbers
from core.host_parallel import host_parallelize
from x_prep.axis_plan import _count
from core.prep_stage_words import FI_BASE
from x_prep.fn_prog_run import FnProgRun
from x_prep.stats_finish import FI_NAN
from x_prep.stats_lent import StatsLent
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_scprep_run import sp_rank_pairs_stages, sp_sorted_pairs
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_GROUP_START, SP_SCAN_BLOCK, SP_SCAN_FILL, SP_SCAN_PART, SP_SCAN_TOP
from x_prep.stats_ktests_entry import _group_starts, _pool_size
from x_prep.stats_measures import SM_FLAG_INT_BELOW, SM_WIDEN
from x_prep.stats_measures_entry import (
    _copy_words, _first_array, _flag_word, _fsum_tree, _laid, _mint, _read_d, _sample_count, _samples_of, _second_array,
    _single_plan, _sorted_lines, _w32, _words, _NP_OMIT, _NP_RAISE, _Request,
)
from core.msel_split_words import StResample
from core.seam_split import seam_split_resample_of_handle
from x_prep.stats_nulls import SNN_XI, SNN_XI_CONTINUOUS
from x_prep.stats_nulls_run import NullOf, permuted_tail
from x_prep.stats_pairs import SV_PAIR_MASK
from x_prep.stats_pairs_entry import _all_nan, _fields_of, _shape_of
from x_prep.stats_ranks import (
    SR_CELL, SR_CODE, SR_COLUMN_RUN, SR_COMPOSE, SR_CONVOLVE, SR_GIVEN_CELL, SR_HEAD, SR_KEEP_WHOLE, SR_KEPT, SR_LEVEL,
    SR_MARGIN, SR_MERGE, SR_MERGE_START, SR_MIDDLE, SR_NAN, SR_NARROW, SR_NUMBER, SR_PAGE_EXACT, SR_PAGE_FIN, SR_PAGE_SUM,
    SR_PAGE_TAIL, SR_PERM_MASS, SR_PERM_START, SR_PERM_STEP, SR_PLACE, SR_QUANTILE_CI, SR_REC, SR_ROW_RUN, SR_RUN, SR_SCAN,
    SR_SCAN_SUM, SR_SOMERS_FIN, SR_SOMERS_ROW, SR_TAU_FIN, SR_TAU_SUMS, SR_TAU_TAIL, SR_UNIQUE, SR_WEIGHT, SR_WHOLE,
    SR_XI_FIN, SR_XI_PLACE, SR_XI_RUN, SR_XI_SPREAD, SR_XI_SUM,
)
from x_prep.stats_summary_entry import _blocks_of, _paired_plan, _raise_nan

comptime SR_FN_ABI = "mojolearn.stats.ranks.v1"
comptime SR_FN_PAGE_TREND = 0
comptime SR_FN_WEIGHTEDTAU = 1
comptime SR_FN_CHATTERJEEXI = 2
comptime SR_FN_SOMERSD = 3
comptime SR_FN_QUANTILE_CI = 4
comptime SR_FN_CROSSTAB = 5
comptime SR_FN_MARGINS = 6
comptime SR_FN_OPERATION_COUNT = 7
comptime SR_FN_OPERATIONS = "0 page_trend_test -;1 weightedtau -;2 chatterjeexi -;3 somersd -;4 quantile_test_confidence_interval p;5 crosstab -;6 margins -"
comptime SR_FN_ADDRESSES = 4
comptime SR_FN_INTS = 35
comptime SR_FN_FLOATS = 2

comptime _A_NUMBERS = 2
comptime _Q_ALT = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_METHOD = 22
comptime _Q_FLAG = 23
comptime _Q_RANK_FORM = 24
comptime _Q_RANK_WORD = 26
comptime _Q_NUMBERS = 27
comptime _Q_NUMBERS_GIVEN = 28
#: the dtype words of the two arrays
comptime _Q_DTYPES = 33
comptime _F_PROB = 0
comptime _F_LEVEL = 1

#: page_trend_test's exact null: the most columns (its table has a row a subset of them) and rows; so at most
#: 1,171,457 different sums (286 a row, and one)
comptime _PAGE_COLUMNS = 12
comptime _PAGE_ROWS = 4096
#: the whole numbers a float32 word holds one by one: the values of one line of weightedtau, the observations of a table
comptime _WHOLE32 = 16777216
#: the most cells of a cross table
comptime _MAX_CELLS = 67108864


# ---------------------------------------------------------------- page_trend_test


def _page_exact(mut prog: EncProgram, m: Int, n: Int, stat: Int, dst: Int):
    """The exact upper tail of Page's L over m rows of n ranks (stats_ranks.mojo PAGE'S EXACT NULL), one word at `dst`."""
    var least = n * (n + 1) * (n + 2) // 6
    var most = n * (n + 1) * (2 * n + 1) // 6
    var wide = most + 1
    var sets = 1 << n
    var table = prog.work(2 * sets * wide)
    prep_program_stage(prog.program, SR_PERM_START, sets * wide, table)
    for s in range(1, n + 1):  # driver-loop: over the columns (one stage each)
        prep_program_stage(prog.program, SR_PERM_STEP, sets * wide, table, wide, s, n)
    var orders = 1
    for k in range(2, n + 1):  # small-loop(n!, n at most 12)
        orders *= k
    var by: List[D64] = [dfrom_int(orders)]
    var width = most - least + 1
    var row = prog.work(2 * width)
    prep_program_stage(prog.program, SR_PERM_MASS, width, table + 2 * ((sets - 1) * wide + least), _words(prog, by), row)
    var mass = row
    var sums = width
    # two places of the last convolution's size, written in turn: a stage reads the one the stage before it wrote
    var room = 2 * (m * (width - 1) + 1)
    var next_ = prog.work(room)
    var other = prog.work(room if m > 2 else 2)
    for _ in range(1, m):  # driver-loop: over the rows (one convolution each)
        prep_program_stage(prog.program, SR_CONVOLVE, sums + width - 1, mass, sums, row, width, next_)
        mass = next_
        next_ = other
        other = mass
        sums += width - 1
    var nb = _blocks_of(sums)
    var parts = prog.work(2 * nb)
    prep_program_stage(prog.program, SR_PAGE_TAIL, nb, mass, sums, stat, m * least, parts)
    prep_program_stage(prog.program, SR_PAGE_EXACT, 1, parts, nb, dst)


def _page_trend(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.page_trend_test(data, ranked=False, predicted_ranks=None, method='auto')."""
    var xa = _first_array(a, q)
    if len(xa.dims) != 2:
        raise Error("ValueError: `data` must be a 2d array.")
    var m = xa.dims[0]
    var n = xa.dims[1]
    if m < 2 or n < 3:
        raise Error("ValueError: Page's L is only appropriate for data with two or more rows and three or more columns.")
    var predicted = List[Int](capacity=n)
    if q[unsafe_offset=_Q_NUMBERS_GIVEN] != 0:
        var given = fn_numbers(a[unsafe_offset=_A_NUMBERS], q[unsafe_offset=_Q_NUMBERS])
        var seen = List[Bool](length=n, fill=False)
        var good = len(given) == n
        for j in range(len(given)):  # driver-loop: over the columns (their predicted ranks)
            var r = given[j]
            if not good or not (r >= 1.0 and r <= Float64(n)) or Float64(Int(r)) != r or seen[Int(r) - 1]:
                good = False
                break
            seen[Int(r) - 1] = True
            predicted.append(Int(r))
        if not good:
            raise Error("ValueError: `predicted_ranks` must include each integer from 1 to " + String(n)
                        + " (the number of columns in `data`) exactly once.")
    else:
        for j in range(n):  # driver-loop: over the columns (their predicted ranks)
            predicted.append(j + 1)
    var exact = q[unsafe_offset=_Q_METHOD] == 2 or (q[unsafe_offset=_Q_METHOD] == 0 and not (n > 8 or (m > 12 and n > 3) or m > 20))
    if exact and (n > _PAGE_COLUMNS or m > _PAGE_ROWS):
        raise Error("ValueError: page_trend_test: method='exact' takes at most " + String(_PAGE_COLUMNS) + " columns and "
                    + String(_PAGE_ROWS) + " rows, got " + String(n) + " and " + String(m) + "; use method='asymptotic'")
    var ranked = q[unsafe_offset=_Q_FLAG] != 0
    var cells = m * n
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, cells, 0)
    var pairs = 0 if ranked else sp_sorted_pairs(prog, x, -1, n, m, 0)
    var nb = _blocks_of(cells)
    var rec = prog.work(2 * SR_REC * nb)
    prep_program_stage(prog.program, SR_PAGE_SUM, nb, x, n, cells, pairs, 1 if ranked else 0, prog.put_ints(predicted), rec)
    var o = prog.alloc(8)
    prep_program_stage(prog.program, SR_PAGE_FIN, 1, rec, nb, m, n, o, o + 2, o + 4)
    if exact:
        _page_exact(prog, m, n, o, o + 2)
    var names: List[String] = [String("statistic"), String("pvalue")]
    var fields = _fields_of(names^)
    var scalar = List[Int]()
    lent.put(fields, 0, scalar, o)
    lent.put(fields, 1, scalar, o + 2)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _read_d(arena, o + 4) != 0:
        raise Error("ValueError: `data` contains NaNs, which cannot be ranked meaningfully")
    if _read_d(arena, o + 6) != 0:
        raise Error("ValueError: `data` is not properly ranked. Rank the data or pass `ranked=False`.")
    lent.land(ran)
    var word: List[String] = [String("exact" if exact else "asymptotic")]
    fields.fields.append(field_text("method", word))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- weightedtau, chatterjeexi


def _int_scan(mut prog: EncProgram, counts: Int, n: Int) -> SIMD[DType.int64, 2]:
    """The int scan of n words: (the offset of the n + 1 sums before each place, that of the total, a host int word)."""
    var nb = (n + SP_SCAN_BLOCK - 1) // SP_SCAN_BLOCK
    var part = prog.alloc(nb + 1)
    var before = prog.work(n + 1)
    prep_program_stage(prog.program, SP_SCAN_PART, nb, counts, n, part)
    prep_program_stage(prog.program, SP_SCAN_TOP, 1, part, nb)
    prep_program_stage(prog.program, SP_SCAN_FILL, nb, counts, n, part, before)
    return SIMD[DType.int64, 2](Int64(before), Int64(part + nb))


def _placed(mut prog: EncProgram, src: Int, pos: Int, n: Int, d: Int) -> Int:
    """The d lines of n words in the order `pos` gives, NaN at the places no value takes."""
    var dst = prog.work(d * n)
    prep_program_stage(prog.program, SR_NAN, d * n, dst)
    prep_program_stage(prog.program, SR_PLACE, d * n, src, pos, n, dst)
    return dst


def _lexical_order(mut prog: EncProgram, keys: List[Int], n: Int, d: Int) -> Int:
    """Each value's place in the order of the keys, the first the most significant, equal ones as they stand (one stable
    sort a key, from the last): d n int words, -1 for a NaN."""
    var pos = prog.work(d * n)
    _ = sp_rank_pairs_stages(prog, keys[len(keys) - 1], -1, n, d, 0, pos)
    for u in range(1, len(keys)):  # driver-loop: over the keys (one sort each)
        var moved = _placed(prog, keys[len(keys) - 1 - u], pos, n, d)
        var second = prog.work(d * n)
        _ = sp_rank_pairs_stages(prog, moved, -1, n, d, 0, second)
        var both = prog.work(d * n)
        prep_program_stage(prog.program, SR_COMPOSE, d * n, pos, second, n, both)
        pos = both
    return pos


def _tau_pass(mut prog: EncProgram, kx: Int, ky: Int, n: Int, d: Int, start: Int, mode: Int, numbers: Int, product: Int,
              need: Int) -> Int:
    """The weighted tau of each line by the ranks `mode` names (SR_WEIGHT): d binary64 words."""
    var keys: List[Int] = [kx, ky]
    var pos = _lexical_order(prog, keys, n, d)
    var sx = _placed(prog, kx, pos, n, d)
    var sy = _placed(prog, ky, pos, n, d)
    var w = prog.work(2 * d * n)
    prep_program_stage(prog.program, SR_WEIGHT, d * n, pos, n, start, mode, numbers, w)
    var nb = _blocks_of(n)
    var sums = prog.work(2 * d * nb)
    var before = prog.work(2 * d * n)
    prep_program_stage(prog.program, SR_SCAN_SUM, d * nb, w, n, start, nb, sums)
    prep_program_stage(prog.program, SR_SCAN, d * nb, w, n, start, nb, sums, before)
    var rec = prog.work(2 * SR_REC * d * nb)
    prep_program_stage(prog.program, SR_TAU_SUMS + product, d * nb, w, before, sx, sy, n, start, nb, rec)
    var old = prog.work(2 * SR_RUN * d * n)
    var new = prog.work(2 * SR_RUN * d * n)
    prep_program_stage(prog.program, SR_MERGE_START, d * n, sy, w, old)
    var s = 1
    while s < n:  # driver-loop: over the merge levels (log2 n)
        prep_program_stage(prog.program, SR_MERGE + product, d * n, old, new, n, start, s)
        var held = old
        old = new
        new = held
        s *= 2
    var tail = prog.work(2 * SR_REC * d * nb)
    prep_program_stage(prog.program, SR_TAU_TAIL + product, d * nb, old, n, start, nb, tail)
    var o = prog.alloc(2 * d)
    prep_program_stage(prog.program, SR_TAU_FIN, d, rec, tail, nb, sx, old, n, start, need, o)
    return o


struct _Codes(Copyable, Movable):
    """One variable's different values: `codes` which of them each value is (float32), `values` them ascending with a NaN
    after them (binary64, host words), `count` the host int word of how many, `kept` that of the values that are no NaN."""
    var codes: Int
    var values: Int
    var count: Int
    var kept: Int

    def __init__(out self, codes: Int, values: Int, count: Int, kept: Int):
        self.codes = codes
        self.values = values
        self.count = count
        self.kept = kept


def _codes_of(mut prog: EncProgram, x: Int, n: Int, keep: Bool, codes: Int) -> _Codes:
    """The different values of one line of n, and at `codes` each value's code among them (`keep`: a NaN has none)."""
    var start = prog.alloc(2)
    var seg = _sorted_lines(prog, x, n, 1, start)
    var head = prog.work(n)
    prep_program_stage(prog.program, SR_HEAD, n, seg, start, head)
    var scan = _int_scan(prog, head, n)
    var before = Int(scan[0])
    var values = prog.alloc(2 * (n + 1))
    prep_program_stage(prog.program, SR_UNIQUE, n + 1, seg, head, before, n, values)
    prep_program_stage(prog.program, SR_CODE, n, x, seg, start, before, n, 1 if keep else 0, codes)
    return _Codes(codes, values, Int(scan[1]), start + 1)


def _weightedtau(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.weightedtau(x, y, rank=True, weigher=None, additive=True, *, axis=None, nan_policy='propagate',
    keepdims=False), its p-value NaN as SciPy's. A NaN counts as the smallest value ('propagate')."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var pl = _paired_plan(a, q, xa.dims, ya.dims)
    var n = pl.n
    var d = pl.d
    var names: List[String] = [String("statistic"), String("pvalue")]
    var fields = _fields_of(names^)
    var shape = _shape_of(q, pl)
    if d == 0 or n == 0:
        _all_nan(fields, 2, shape, d, result)
        return
    if n > _WHOLE32:
        raise Error("ValueError: weightedtau: at most " + String(_WHOLE32) + " pairs a line, got " + String(n))
    var form = q[unsafe_offset=_Q_RANK_FORM]
    if form == 2 and q[unsafe_offset=_Q_NUMBERS] != n:
        raise Error("ValueError: All inputs to `weightedtau` must be of the same size, found x-size " + String(n)
                    + " and rank-size " + String(q[unsafe_offset=_Q_NUMBERS]))
    if form == 2 and d > 1:
        raise Error("ValueError: weightedtau: an array of ranks belongs to one pair of samples; got " + String(d)
                    + " of them along axis")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var omit = policy == _NP_OMIT
    var product = 0 if q[unsafe_offset=_Q_FLAG] != 0 else 1
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var x = _laid(prog, xo, xa.dims, pl, True)
    var y = _laid(prog, yo, ya.dims, pl, True)
    if omit:
        var mx = prog.work(d * n)
        var my = prog.work(d * n)
        prep_program_stage(prog.program, SV_PAIR_MASK, d * n, x, y, n, mx, my, 0)
        x = mx
        y = my
    var keep = 1 if omit else 0
    var pairs_x = sp_sorted_pairs(prog, x, -1, n, d, 0)
    var pairs_y = sp_sorted_pairs(prog, y, -1, n, d, 0)
    var start = _group_starts(prog, x, n, d, pairs_x)
    var nanw = -1
    var nanv = -1
    if policy == _NP_RAISE:
        nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW)
        var start_y = _group_starts(prog, y, n, d, pairs_y)
        nanv = _flag_word(prog, start_y + 1, 2, n, d, SM_FLAG_INT_BELOW)
    var kx = prog.work(d * n)
    var ky = prog.work(d * n)
    prep_program_stage(prog.program, SR_NUMBER, d * n, x, n, pairs_x, keep, kx)
    prep_program_stage(prog.program, SR_NUMBER, d * n, y, n, pairs_y, keep, ky)
    if not omit:
        start = prog.work(2 * d)
        prep_program_stage(prog.program, SR_WHOLE, 2 * d, n, start)
    var o: Int
    if form == 2:
        owners.append(a[unsafe_offset=_A_NUMBERS])
        var given = enc_input(prog, 2 * n, 2)
        var narrow = prog.work(n)
        prep_program_stage(prog.program, SR_NARROW, n, given, narrow)
        # (a rank of a pair left out is no rank: SciPy numbers the ranks that are kept from 0)
        var ranks = prog.work(n)
        var held = prog.work(n)
        prep_program_stage(prog.program, SV_PAIR_MASK, n, narrow, kx, n, ranks, held, 0)
        var numbers = prog.work(n)
        _ = _codes_of(prog, ranks, n, False, numbers)
        o = _tau_pass(prog, kx, ky, n, d, start, 2, numbers, product, 2)
    elif form == 1 and q[unsafe_offset=_Q_RANK_WORD] == 0:
        var kept = prog.work(d * n)
        prep_program_stage(prog.program, SR_KEPT, d * n, kx, kept)
        var scan = _int_scan(prog, kept, d * n)
        o = _tau_pass(prog, kx, ky, n, d, start, 1, Int(scan[0]), product, 2)
    else:
        o = _tau_pass(prog, kx, ky, n, d, start, 0, 0, product, 2)
        if form == 1:
            var other = _tau_pass(prog, ky, kx, n, d, start, 0, 0, product, 2)
            var middle = prog.alloc(2 * d)
            prep_program_stage(prog.program, SR_MIDDLE, d, o, other, middle)
            o = middle
    var o_p = prog.alloc(2 * d)
    prep_program_stage(prog.program, FI_BASE + FI_NAN, d, o_p)
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o_p)
    var ran = lent.run(prog, owners, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
        _raise_nan(ran.address(), nanv)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _chatterjeexi(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.chatterjeexi(x, y, *, axis=0, y_continuous=False, method='asymptotic', nan_policy='propagate',
    keepdims=False)."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var pl = _paired_plan(a, q, xa.dims, ya.dims)
    var n = pl.n
    var d = pl.d
    var names: List[String] = [String("statistic"), String("pvalue")]
    var fields = _fields_of(names^)
    var shape = _shape_of(q, pl)
    if d == 0 or n == 0:
        _all_nan(fields, 2, shape, d, result)
        return
    var sizes: List[Int] = [n]
    _ = _pool_size(sizes, "chatterjeexi")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var x0 = _laid(prog, xo, xa.dims, pl, True)
    var y0 = _laid(prog, yo, ya.dims, pl, True)
    var x = prog.work(d * n)
    var y = prog.work(d * n)
    prep_program_stage(prog.program, SV_PAIR_MASK, d * n, x0, y0, n, x, y, 0)
    var pos = prog.work(d * n)
    _ = sp_rank_pairs_stages(prog, x, -1, n, d, 0, pos)
    var pairs = sp_sorted_pairs(prog, y, -1, n, d, 0)
    var start = _group_starts(prog, y, n, d, pairs)
    var nb = _blocks_of(n)
    var placed = prog.work(2 * d * n)
    prep_program_stage(prog.program, SR_XI_PLACE, d * n, y, n, pairs, start, pos, placed)
    var rec = prog.work(2 * SR_REC * d * nb)
    prep_program_stage(prog.program, SR_XI_SUM, d * nb, placed, n, start, nb, rec)
    var continuous = q[unsafe_offset=_Q_FLAG] != 0
    var spread = 0
    if not continuous:
        var start_s = prog.work(2 * d)
        var seg = _sorted_lines(prog, y, n, d, start_s)
        var sums = prog.work(2 * d * nb)
        prep_program_stage(prog.program, SR_XI_RUN, d * nb, seg, n, start_s, nb, sums)
        spread = prog.work(2 * SR_REC * d * nb)
        prep_program_stage(prog.program, SR_XI_SPREAD, d * nb, seg, n, start_s, nb, sums, spread)
    var o = prog.alloc(4 * d)
    prep_program_stage(prog.program, SR_XI_FIN, d, rec, spread, nb, n, start, 1 if continuous else 0,
                       1 if policy == _NP_OMIT else 0, o, o + 2 * d)
    var o_p = o + 2 * d
    if q[unsafe_offset=_Q_METHOD] > 0:
        # (lane w810) a PermutationMethod: xi of the rearrangements of y; -2 is 'asymptotic'
        var rs: StResample = seam_split_resample_of_handle(q[unsafe_offset=_Q_METHOD], False, "chatterjeexi")
        var w = NullOf(SNN_XI_CONTINUOUS if continuous else SNN_XI, placed, 0, n, 0, d, 0, 0, start, 0)
        o_p = permuted_tail(prog, w, o, 2, rs, False, "chatterjeexi").pvalue
    var nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW) if policy == _NP_RAISE else -1
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o_p)
    var ran = lent.run(prog, owners, fields)
    if nanw >= 0:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- crosstab, somersd


def _int_word(arena: Int, off: Int) -> Int:
    """A 32-bit integer word of the run's arena."""
    return Int(bitcast[DType.int32](_w32(arena, off)))


struct _Crossed(Movable):
    """The first program of a cross table, run: the observations' codes in lexical order (`codes`, a line of n a variable: their
    owner word for the second program, x_prep/stats_lent.mojo `run_between`), how many observations are in some cell, the
    table's extents and the owner word of each variable's values (`values`, binary64; empty where they were not asked for)."""
    var ran: FnProgRun
    var codes: Int
    var n: Int
    var m: Int
    var dims: List[Int]
    var values: List[Int]

    def __init__(out self, var ran: FnProgRun, codes: Int, n: Int, m: Int, var dims: List[Int], var values: List[Int]):
        self.ran = ran^
        self.codes = codes
        self.n = n
        self.m = m
        self.dims = dims^
        self.values = values^


def _cross(mut lent: StatsLent, mut prog: EncProgram, owners: List[Int], columns: List[Int], n: Int, levels: List[Int],
           sizes: List[Int], wide: List[Int]) raises -> _Crossed:
    """The codes of k variables of n observations each (`columns`, float32 arena lines), sorted. `levels[k]`: the arena
    word of the `sizes[k]` levels given for variable k, or -1 for its own different values. `wide[k]`: those levels in
    binary64, for a caller that answers the variables' values too; an empty list for one that does not."""
    var k = len(columns)
    var codes = prog.work(k * n)
    var found = List[_Codes]()
    var at = List[Int]()
    for j in range(k):  # driver-loop: over the variables (one sort each)
        var mine = codes + j * n
        if levels[j] >= 0:
            prep_program_stage(prog.program, SR_LEVEL, n, columns[j], levels[j], sizes[j], mine)
            found.append(_Codes(mine, -1, -1, -1))
        else:
            found.append(_codes_of(prog, columns[j], n, False, mine))
        at.append(mine)
    prep_program_stage(prog.program, SR_KEEP_WHOLE, n, codes, k, n)
    var pos = _lexical_order(prog, at, n, 1)
    var start = prog.alloc(2)
    var pairs = sp_sorted_pairs(prog, codes, -1, n, 1, 0)
    prep_program_stage(prog.program, SP_GROUP_START, 2, codes, -1, n, 1, start, pairs)
    var sorted_ = prog.alloc(k * n)
    prep_program_stage(prog.program, SR_NAN, k * n, sorted_)
    for j in range(k):  # driver-loop: over the variables
        prep_program_stage(prog.program, SR_PLACE, n, at[j], pos, n, sorted_ + j * n)
    var regions: List[Int] = [sorted_]
    var words: List[Int] = [k * n]
    for j in range(len(wide)):  # driver-loop: over the variables whose values are answered
        regions.append(wide[j] if wide[j] >= 0 else found[j].values)
        words.append(2 * sizes[j] if wide[j] >= 0 else 2 * (n + 1))
    var handed = List[Int]()
    var ran = lent.run_between(prog, owners, regions, words, handed)
    var arena = ran.address()
    var dims = List[Int](capacity=k)
    var values = List[Int](capacity=len(wide))
    for j in range(len(wide)):  # small-loop(the variables)
        values.append(handed[1 + j])
    for j in range(k):  # driver-loop: over the variables
        if found[j].values < 0:
            dims.append(sizes[j])
        else:
            dims.append(_int_word(arena, found[j].count) + (1 if _int_word(arena, found[j].kept) < n else 0))
    var m = _int_word(arena, start + 1)
    return _Crossed(ran^, handed[0], n, m, dims^, values^)


def _cells(dims: List[Int], who: String) raises -> Int:
    var size = 1
    for k in range(len(dims)):  # small-loop(the table's axes)
        if dims[k] > 0 and size > _MAX_CELLS // dims[k]:
            raise Error("ValueError: " + who + ": the table would have more than " + String(_MAX_CELLS) + " cells")
        size *= dims[k]
    return size


def _table_of(mut prog: EncProgram, mut owners: List[Int], c: _Crossed, size: Int) -> Int:
    """The counts of the cross table `c`, `size` integers in host words, in a further program."""
    var k = len(c.dims)
    owners.append(c.codes)
    var codes = enc_input(prog, k * c.n, len(owners) - 1)
    var o = prog.alloc(2 * size)
    prep_program_stage(prog.program, SR_CELL, size, codes, k, c.n, c.m, prog.put_ints(c.dims), size, o)
    return o


def _sparse_table(mut fields: FnResult, table_at: Int, rows: Int, cols: Int) raises:
    """(lane w844) crosstab's table of int64 counts at `table_at` as the CSR matrix "count" of its cells that are not 0."""
    var cells = fn_lent[DType.uint32](table_at, 2 * rows * cols)  # an int64 is two words of the arena
    var offsets_at = fields.alloc(fields.named("count.indptr", FN_I64), [rows + 1])
    var offsets = fn_lent[DType.int64](offsets_at, rows + 1)

    def _kept(r: Int) {imm cells, imm offsets_at, imm rows, imm cols}:
        var n = 0
        for c in range(cols):  # native data loop (one row's cells)
            var at = 2 * (r * cols + c)
            n += 1 if (cells[at] | cells[at + 1]) != 0 else 0
        var ends = fn_lent[DType.int64](offsets_at, rows + 1)
        ends[r + 1] = Int64(n)

    host_parallelize(_kept, rows, rows * cols)
    offsets[0] = 0
    for r in range(rows):  # driver-loop: over the CSR row offsets (structure)
        offsets[r + 1] += offsets[r]
    var count = Int(offsets[rows])
    var indices_at = fields.alloc(fields.named("count.indices", FN_I32), [count])
    var data_at = fields.alloc(fields.named("count.data", FN_I64), [count])

    def _row(r: Int) {imm cells, imm offsets_at, imm indices_at, imm data_at, imm rows, imm cols, imm count}:
        var starts = fn_lent[DType.int64](offsets_at, rows + 1)
        var indices = fn_lent[DType.int32](indices_at, count)
        var data = fn_lent[DType.int64](data_at, count)
        var to = Int(starts[r])
        for c in range(cols):  # native data loop (one row's cells)
            var at = 2 * (r * cols + c)
            var value = UInt64(cells[at]) | (UInt64(cells[at + 1]) << 32)
            if value != 0:
                indices[to] = Int32(c)
                data[to] = Int64(value)
                to += 1

    host_parallelize(_row, rows, rows * cols)
    fields.alloc_ints(fields.named("count.shape", FN_I64), [2], [rows, cols])


def _crosstab(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.contingency.crosstab(*args, levels=None, sparse=False): the different values of each variable (or the
    levels given) and the count of every combination, for `sparse` (two variables) as a CSR matrix, which is made on the host."""
    var k = _sample_count(a)
    if k == 0:
        raise Error("TypeError: At least one input sequence is required.")
    var sparse = q[unsafe_offset=_Q_FLAG] != 0
    if sparse and k != 2:
        raise Error("ValueError: When `sparse` is True, only two input sequences are allowed.")
    if k > 8:
        raise Error("ValueError: crosstab: at most 8 variables, got " + String(k))
    var s = _samples_of(a, q, k, False)  # (no axis word: each variable flattened)
    var n = _count(s.dims[0])
    for j in range(k):  # small-loop(the variables)
        if len(s.dims[j]) != 1:
            raise Error("ValueError: crosstab: each variable must be a 1-D sequence")
        if _count(s.dims[j]) != n:
            raise Error("ValueError: All input sequences must have the same length.")
    if n == 0 or n > _WHOLE32:
        raise Error("ValueError: crosstab: a table takes 1 to " + String(_WHOLE32) + " observations, got " + String(n))
    var prog = EncProgram(xprep_r3("work"))
    var owners = s.addrs.copy()
    var columns = List[Int]()
    for j in range(k):  # driver-loop: over the variables
        columns.append(enc_input(prog, n, j))
    var levels = List[Int](length=k, fill=-1)
    var sizes = List[Int](length=k, fill=0)
    var wide = List[Int](length=k, fill=-1)
    var second = a.unsafe_offset(1)
    if _sample_count(second) > 0:
        if _sample_count(second) != k:
            raise Error("ValueError: len(levels) must equal the number of input sequences")
        var v = _samples_of(second, q, k, False)
        for j in range(k):  # driver-loop: over the variables (their levels, and them as the answer holds them)
            sizes[j] = _count(v.dims[j])
            if sizes[j] > 0:
                owners.append(v.addrs[j])
                levels[j] = enc_input(prog, sizes[j], len(owners) - 1)
                wide[j] = prog.alloc(2 * sizes[j])
                prep_program_stage(prog.program, SM_WIDEN, sizes[j], levels[j], wide[j])
    var c = _cross(lent, prog, owners, columns, n, levels, sizes, wide)
    var size = _cells(c.dims, "crosstab")
    var table = EncProgram(xprep_r3("work"))
    var handed = List[Int]()
    var o = _table_of(table, handed, c, size)
    var names: List[String] = [String("count")]
    var dtypes: List[Int] = [FN_I64]
    var fields = FnResult(names^, dtypes^)
    for j in range(k):  # driver-loop: over the variables
        var one: List[Int] = [c.dims[j]]
        var which = fields.named("elements_" + String(j), FN_F64)
        if lent.lends():
            handed.append(c.values[j])
            var values = enc_input(table, 2 * c.dims[j], len(handed) - 1)
            lent.put(fields, which, one, values)
        else:
            _copy_words(fields.alloc(which, one), c.values[j], 0, 2 * c.dims[j])
    if not sparse:
        lent.put(fields, 0, c.dims, o)
    var ran = lent.run(table, handed, fields)
    lent.land(ran)
    if sparse:
        _sparse_table(fields, ran.address() + 4 * o, c.dims[0], c.dims[1])
    _ = ran^  # read above
    _ = c^  # the second program's input, alive past its run
    _ = len(owners)  # the caller's words, alive past the runs
    _mint(result, fields)


def _somers_stages(mut prog: EncProgram, cells: Int, dims: List[Int], alt: Int) -> Int:
    """Somers' D and its p-value of the integer counts at `cells`: two binary64 host words."""
    var r = dims[0]
    var c = dims[1]
    var rows = prog.work(2 * r * (c + 1))
    prep_program_stage(prog.program, SR_ROW_RUN, r, cells, c, rows)
    var run = prog.work(2 * (r + 1) * (c + 1))
    prep_program_stage(prog.program, SR_COLUMN_RUN, c + 1, rows, r, c + 1, run)
    var rec = prog.work(2 * SR_REC * r)
    prep_program_stage(prog.program, SR_SOMERS_ROW, r, cells, run, r, c, rec)
    var o = prog.alloc(4)
    prep_program_stage(prog.program, SR_SOMERS_FIN, 1, rec, r, c, run + 2 * (r * (c + 1) + c), alt, o, o + 2)
    return o


def _somers_fields(mut lent: StatsLent, o: Int, cells: Int, dims: List[Int]) raises -> FnResult:
    """somersd's three answers, placed before the run that writes them."""
    var names: List[String] = [String("statistic"), String("pvalue"), String("table")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_I64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    lent.put(fields, 0, scalar, o)
    lent.put(fields, 1, scalar, o + 2)
    lent.put(fields, 2, dims, cells)
    return fields^


def _somersd(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.somersd(x, y=None, alternative='two-sided'): x a table of counts, or x and y two rankings of the same
    objects, crossed first."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var prog = EncProgram(xprep_r3("work"))
    if len(xa.dims) == 1:
        var n = xa.count()
        if not ya.given() or ya.count() != n:
            raise Error("ValueError: Rankings must be of equal length.")
        if n == 0 or n > _WHOLE32:
            raise Error("ValueError: somersd: a ranking takes 1 to " + String(_WHOLE32) + " objects, got " + String(n))
        var first = EncProgram(xprep_r3("work"))
        var rankings: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
        var columns = List[Int]()
        for j in range(2):  # small-loop(the two rankings)
            var src = enc_input(first, 2 * n, j)
            var line = first.work(n)
            prep_program_stage(first.program, SR_NARROW, n, src, line)
            columns.append(line)
        var none = List[Int](length=2, fill=-1)
        var sizes = List[Int](length=2, fill=0)
        var c = _cross(lent, first, rankings, columns, n, none, sizes, List[Int]())
        var owners = List[Int]()
        var cells = _table_of(prog, owners, c, _cells(c.dims, "somersd"))
        var o = _somers_stages(prog, cells, c.dims, q[unsafe_offset=_Q_ALT])
        var fields = _somers_fields(lent, o, cells, c.dims)
        var ran = lent.run(prog, owners, fields)
        lent.land(ran)
        _ = ran^  # read above
        _ = c^  # the second program's input, alive past its run
        _ = len(rankings)  # the caller's words, alive past the run
        _mint(result, fields)
        return
    if len(xa.dims) != 2:
        raise Error("ValueError: x must be either a 1D or 2D array")
    var size = xa.count()
    if size == 0:
        raise Error("ValueError: At least two elements of the contingency table must be nonzero.")
    var owners: List[Int] = [a[unsafe_offset=0]]
    var src = enc_input(prog, 2 * size, 0)
    var cells = prog.alloc(2 * size)
    var fl = prog.work(3 * size)
    prep_program_stage(prog.program, SR_GIVEN_CELL, size, src, cells, fl, fl + size, fl + 2 * size)
    var negative = _fsum_tree(prog, fl, size)
    var broken = _fsum_tree(prog, fl + size, size)
    var filled = _fsum_tree(prog, fl + 2 * size, size)
    var o = _somers_stages(prog, cells, xa.dims, q[unsafe_offset=_Q_ALT])
    var fields = _somers_fields(lent, o, cells, xa.dims)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, negative) > Float32(0):
        raise Error("ValueError: All elements of the contingency table must be non-negative.")
    if _w32(arena, broken) > Float32(0):
        raise Error("ValueError: All elements of the contingency table must be integer.")
    if _w32(arena, filled) < Float32(2):
        raise Error("ValueError: At least two elements of the contingency table must be nonzero.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _margins(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.contingency.margins(a): the table's sums over all axes but one, for each axis, every axis kept."""
    var xa = _first_array(a, q)
    var r = len(xa.dims)
    var size = xa.count()
    var names = List[String]()
    var dtypes = List[Int]()
    var fields = FnResult(names^, dtypes^)
    if r == 0:
        raise Error("ValueError: margins: a must have at least one axis")
    var desc = List[Int]()
    var words = 0
    for k in range(r):  # small-loop(the table's axes)
        desc.append(xa.dims[k])
    for k in range(r):  # small-loop(the table's axes)
        desc.append(words)
        words += xa.dims[k]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, 2 * size, 0)
    var o = prog.alloc(2 * words)
    if words > 0:
        prep_program_stage(prog.program, SR_MARGIN, words, x, r, prog.put_ints(desc), o)
    for k in range(r):  # small-loop(the table's axes)
        var shape = List[Int](length=r, fill=1)
        shape[k] = xa.dims[k]
        lent.put(fields, fields.named("margins_" + String(k), FN_F64), shape, o + 2 * desc[r + k])
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the interval of a quantile


def _quantile_ci(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.quantile_test(x, p=p, alternative=..., axis=..., keepdims=...).confidence_interval(confidence_level)."""
    if not (f[unsafe_offset=_F_LEVEL] > 0.0 and f[unsafe_offset=_F_LEVEL] < 1.0):
        raise Error("ValueError: `confidence_level` must be a number between 0 and 1.")
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var n = pl.n
    var d = pl.d
    var names: List[String] = [String("low"), String("high")]
    var fields = _fields_of(names^)
    var shape = _shape_of(q, pl)
    if d == 0 or n == 0:
        _all_nan(fields, 2, shape, d, result)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, xa.count(), 0)
    var x = _laid(prog, xo, xa.dims, pl, True)
    var start = prog.work(2 * d)
    var seg = _sorted_lines(prog, x, n, d, start)
    var par: List[D64] = [dw(f[unsafe_offset=_F_PROB]), dw(f[unsafe_offset=_F_LEVEL])]
    var parw = _words(prog, par)
    var o = prog.alloc(4 * d)
    prep_program_stage(prog.program, SR_QUANTILE_CI, d, seg, start, n, parw, q[unsafe_offset=_Q_ALT], o, o + 2 * d)
    lent.put(fields, 0, shape, o)
    lent.put(fields, 1, shape, o + 2 * d)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_ranks_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.ranks.v1" (module note): programs on this library's x_prep transport."""
    try:
        if (na != SR_FN_ADDRESSES or np != SR_FN_INTS or nf != SR_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats ranks entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var lent = StatsLent()
        if operation == SR_FN_CROSSTAB:
            lent.samples(r.a, SR_FN_ADDRESSES, 0)
            lent.samples(r.a, SR_FN_ADDRESSES, 1)
        else:
            var wide = operation == SR_FN_SOMERSD or operation == SR_FN_MARGINS
            lent.array(r.a, q, SR_FN_ADDRESSES, 0, 0, _Q_DTYPES, wide)
            lent.array(r.a, q, SR_FN_ADDRESSES, 1, 9, _Q_DTYPES + 1, wide)
        var a = lent.words(r.a)
        if operation == SR_FN_PAGE_TREND:
            _page_trend(lent, a, q, result)
        elif operation == SR_FN_WEIGHTEDTAU:
            _weightedtau(lent, a, q, result)
        elif operation == SR_FN_CHATTERJEEXI:
            _chatterjeexi(lent, a, q, result)
        elif operation == SR_FN_SOMERSD:
            _somersd(lent, a, q, result)
        elif operation == SR_FN_QUANTILE_CI:
            _quantile_ci(lent, a, q, r.f, result)
        elif operation == SR_FN_CROSSTAB:
            _crosstab(lent, a, q, result)
        elif operation == SR_FN_MARGINS:
            _margins(lent, a, q, result)
        else:
            raise Error("RuntimeError: unknown stats ranks function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
