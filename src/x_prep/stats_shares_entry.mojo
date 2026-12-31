# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE FREQUENCY, P-VALUE, ENTROPY AND DISTANCE FUNCTIONS (lane w765, 2026-12-23): SciPy 1.18's
`scipy.stats.chisquare`, `power_divergence`, `combine_pvalues`, `entropy`, `differential_entropy`,
`wasserstein_distance`, `energy_distance`, `percentileofscore` and `tiecorrect`, on the table
"mojolearn.stats.shares.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside
the summary statistics' table). core/schema/functions/stats_shares.json describes the public functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: metrics.entropy is the
entropy of a labeling (a vector of class codes) and metrics.kl_divergence one of two dense vectors; chi2_contingency
tests a table against its margins; feature_selection.chi2 scores features; none takes frequencies along an axis.

THE OPERATIONS: 0 chisquare, 1 power_divergence, 2 combine_pvalues, 3 entropy, 4 differential_entropy,
5 wasserstein_distance, 6 energy_distance, 7 percentileofscore, 8 tiecorrect, 9 wasserstein_distance_nd (lane w765b).
THE REQUEST (descriptor; every word borrowed for the call; the words named "as the measures'" are read by
x_prep/stats_measures_entry.mojo's functions at the same places):
  addresses (SW_FN_ADDRESSES): 0 the first array, 1 the second (0: not given), 2 the first sample's weights, 3 axis's
    sequence (as the measures') or the second sample's weights
  ints (SW_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form, 19 axis, 21 nan_policy, 22 the method (combine_pvalues: 0 'fisher', 1 'pearson', 2 'mudholkar_george',
    3 'tippett', 4 'stouffer'; differential_entropy: 0 'vasicek', 1 'van es', 2 'correa', 3 'ebrahimi', 4 'auto';
    percentileofscore's kind: 0 'rank', 1 'strict', 2 'weak', 3 'mean'), 24 sum_check, 25 keepdims, 26 the window length
    (0: none given), 28 lambda_'s form, 29 its name code (as the measures'), 30 base given, 32 axis's sequence count, 34
    the third array's rank, 35 .. 42 its extents, 43 the fourth's rank, 44 .. 51 its extents, 52 .. 55 the dtype words of
    the arrays at addresses 0 .. 3 (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SW_FN_FLOATS): 0 lambda_ (as the measures'), 1 ddof, 2 base
THE RESULT: a RESULT this entry mints: `statistic` and `pvalue`, or the plain array as the field "result".

NO SEED: nothing here draws. THE GPU PATH: one x_prep program a call on this library's x_prep transport, every loop over
the data in its units; the host reads summed flags and the answers.

CARE: everything here runs once per call: the term, the form and the estimator are resolved before the first stage. No
state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_INF, D64_ONE, D64_ZERO, dgt, dlog, dlt, dv, dw
from core.env_switches import xprep_r3
from optimize.seam_transport import seam_transport_optimum
from core.fn_entry_kit import FnArray, FnF64Ptr, FnIntPtr, FnResult, FN_F64, fn_array
from x_prep.axis_plan import _Plan, _count, _desc
from x_prep.stats_lent import StatsLent
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_scprep_run import sp_rank_pairs_stages, sp_sorted_pairs
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER, SP_SCATTER, SP_ZERO
from x_prep.stats_ktests import SK_PLACE, SK_RANKS, SK_REC
from x_prep.stats_ktests_entry import _fill, _group_starts, _nan64, _pool_size, _segments, _two_fields
from x_prep.stats_measures import SM_FLAG_INT_BELOW
from x_prep.stats_measures_entry import (
    _copy_words, _first_array, _flag_word, _fsum_tree, _laid, _lambda_given, _mint, _read_d, _second_array, _single_plan,
    _sorted_lines, _w32, _words, _NP_OMIT, _NP_RAISE, _Request,
)
from x_prep.stats_shares import (
    SW_CUM, SW_CUM_SUM, SW_DISTANCE, SW_FORM, SW_GAPS, SW_GAPS_SQUARED, SW_PERCENTILE, SW_REC, SW_SPACING, SW_SPACING_FIN,
    SW_SUM, SW_TERM, SW_TIECORRECT, SW_TOTAL, SWE_EBRAHIMI, SWE_VAN_ES, SWE_VASICEK, SWF_CHI2, SWF_ENTROPY, SWF_FISHER,
    SWF_STOUFFER, SWT_CHI2, SWT_ENTROPY, SWT_FISHER, SWT_LOG, SWT_MODLOG, SWT_POWER, SWT_RELATIVE, SWT_STOUFFER,
)
from x_prep.stats_space import SJ_SPECIAL, SJ_TRANSPORT_COST, SJ_TRANSPORT_SHARES
from x_prep.stats_summary_entry import _answer_shape, _blocks_of, _one_field, _paired_plan, _raise_nan

comptime SW_FN_ABI = "mojolearn.stats.shares.v1"
comptime SW_FN_CHISQUARE = 0
comptime SW_FN_POWER_DIVERGENCE = 1
comptime SW_FN_COMBINE_PVALUES = 2
comptime SW_FN_ENTROPY = 3
comptime SW_FN_DIFFERENTIAL_ENTROPY = 4
comptime SW_FN_WASSERSTEIN = 5
comptime SW_FN_ENERGY = 6
comptime SW_FN_PERCENTILEOFSCORE = 7
comptime SW_FN_TIECORRECT = 8
comptime SW_FN_WASSERSTEIN_ND = 9
comptime SW_FN_OPERATION_COUNT = 10
comptime SW_FN_OPERATIONS = "0 chisquare ddof;1 power_divergence lambda_;2 combine_pvalues -;3 entropy base;4 differential_entropy base;5 wasserstein_distance -;6 energy_distance -;7 percentileofscore -;8 tiecorrect -;9 wasserstein_distance_nd -"
comptime SW_FN_ADDRESSES = 4
comptime SW_FN_INTS = 56
comptime SW_FN_FLOATS = 3

comptime _A_THIRD = 2
comptime _A_FOURTH = 3
comptime _Q_NAN_POLICY = 21
comptime _Q_METHOD = 22
comptime _Q_SUM_CHECK = 24
comptime _Q_WINDOW = 26
comptime _Q_BASE_GIVEN = 30
comptime _Q_THIRD = 34
comptime _Q_FOURTH = 43
#: the dtype words of the arrays at addresses 0 .. 3
comptime _Q_DTYPES = 52
comptime _F_DDOF = 1
comptime _F_BASE = 2

comptime _DE_AUTO = 4
#: the most numbers of a transport problem's dense matrix, a row a point and a column a pair of points (256 MB of float64:
#: some 250 points against 250, or one against 5792)
comptime _MAX_TRANSPORT = 1 << 25
#: past any line's length (an int32 stage word)
comptime _NO_MOST = 2147483647


# ---------------------------------------------------------------- shared pieces


def _lines64(mut prog: EncProgram, xo: Int, dims: List[Int], pl: _Plan) -> Int:
    """A binary64 operand at arena `xo` (two words a value) as the planned d lines of n values: `xo` itself when already
    laid out so, else one SP_ORDER_GATHER with a last axis of the two words."""
    var identity = False
    var plain = _desc(dims, pl, True, identity)
    if identity:
        return xo
    var rank = plain[0]
    var desc: List[Int] = [rank + 1]
    for k in range(rank):  # small-loop(the axes)
        desc.append(plain[1 + k])
    desc.append(2)
    for k in range(rank):  # small-loop(the axes)
        desc.append(2 * plain[1 + rank + k])
    desc.append(1)
    var total = 2 * pl.d * pl.n
    var dst = prog.work(total)
    var dw_ = prog.put_ints(desc)
    prep_program_stage(prog.program, SP_ORDER_GATHER, total, xo, dw_, dst)
    return dst


def _log_base(q: FnIntPtr, f: FnF64Ptr) raises -> D64:
    """The logarithm the answer is divided by: base's, or 1 (nats)."""
    if q[unsafe_offset=_Q_BASE_GIVEN] == 0:
        return D64_ONE
    if not (f[unsafe_offset=_F_BASE] > 0.0):
        raise Error("ValueError: `base` must be a positive number or `None`.")
    return dlog(dw(f[unsafe_offset=_F_BASE]))


# ---------------------------------------------------------------- frequencies, p-values, entropy


def _shares(mut lent: StatsLent, term: Int, form: Int, par: D64, lam: Float64, check: Bool, a: FnIntPtr, q: FnIntPtr,
            result: Int) raises:
    """The sums of `term` over the first array's lines, paired with the second's where it is given (broadcast against each
    other), and the answer `form` makes of them. `check`: the two arrays' sums along the axis must agree."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var pl = _paired_plan(a, q, xa.dims, ya.dims) if ya.given() else _single_plan(a, q, xa.dims)
    var d = pl.d
    var n = pl.n
    var plain = form == SWF_ENTROPY
    var fields = _one_field(FN_F64) if plain else _two_fields()
    var shape = _answer_shape(q, pl)
    if d == 0 or n == 0:
        _fill(fields.alloc(0, shape), d, _nan64())
        if not plain:
            _fill(fields.alloc(1, shape), d, _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, 2 * xa.count(), 0)
    var x = _lines64(prog, xo, xa.dims, pl)
    var y = -1
    if ya.given():
        owners.append(a[unsafe_offset=1])
        var yo = enc_input(prog, 2 * ya.count(), 1)
        y = _lines64(prog, yo, ya.dims, pl)
    var nb = _blocks_of(n)
    var sums = prog.work(2 * SW_REC * d * nb)
    prep_program_stage(prog.program, SW_SUM, d * nb, x, n, nb, y, sums)
    var total = prog.work(2 * SW_REC * d)
    var apart = prog.work(d)
    var missing = prog.work(d)
    prep_program_stage(prog.program, SW_TOTAL, d, sums, nb, total, apart, missing)
    var words: List[D64] = [par, dw(lam)]
    var parw = _words(prog, words)
    var rec = prog.work(2 * SW_REC * d * nb)
    prep_program_stage(prog.program, SW_TERM + term, d * nb, x, n, nb, y, total, rec, parw + 2)
    var o = prog.alloc(4 * d)
    prep_program_stage(prog.program, SW_FORM + form, d, rec, nb, 1 if policy == _NP_OMIT else 0, parw, o, o + 2 * d)
    var apartw = _fsum_tree(prog, apart, d) if check and ya.given() else -1
    var nanw = _fsum_tree(prog, missing, d) if policy == _NP_RAISE else -1
    lent.put(fields, 0, shape, o)
    if not plain:
        lent.put(fields, 1, shape, o + 2 * d)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if nanw >= 0:
        _raise_nan(arena, nanw)
    if apartw >= 0 and _w32(arena, apartw) > Float32(0):
        raise Error("ValueError: For each axis slice, the sum of the observed frequencies must agree with the sum of the "
                    + "expected frequencies to a relative tolerance of 1.4901161193847656e-08")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _power_divergence(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.chisquare(f_obs, f_exp=None, ddof=0, axis=0, *, sum_check=True) and power_divergence(f_obs, f_exp=None,
    ddof=0, axis=0, lambda_=None), each with nan_policy and keepdims."""
    var lam = 1.0
    var check = q[unsafe_offset=_Q_SUM_CHECK] != 0
    if operation == SW_FN_POWER_DIVERGENCE:
        lam = _lambda_given(q, f)
        check = True
    var term = SWT_POWER
    if lam == 1.0:
        term = SWT_CHI2
    elif lam == 0.0:
        term = SWT_LOG
    elif lam == -1.0:
        term = SWT_MODLOG
    _shares(lent, term, SWF_CHI2, dw(f[unsafe_offset=_F_DDOF]), lam, check, a, q, result)


def _combine_pvalues(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.combine_pvalues(pvalues, method='fisher', weights=None, *, axis=0, nan_policy, keepdims)."""
    var method = q[unsafe_offset=_Q_METHOD]
    if method < 0 or method > SWT_STOUFFER - SWT_FISHER:
        raise Error("RuntimeError: stats shares entry: method word " + String(method))
    if a[unsafe_offset=1] != 0 and method != SWT_STOUFFER - SWT_FISHER:
        raise Error("ValueError: combine_pvalues: weights are read by method='stouffer' only")
    # (the forms stand in the terms' order)
    _shares(lent, SWT_FISHER + method, SWF_FISHER + method, D64_ZERO, 1.0, False, a, q, result)


def _differential_entropy(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.differential_entropy(values, *, window_length=None, base=None, axis=0, method='auto', nan_policy,
    keepdims). 'auto' takes van Es' estimator up to 10 values, Ebrahimi's up to 1000 and Vasicek's above, for each line by
    the values it keeps."""
    var by = _log_base(q, f)
    var xa = _first_array(a, q)
    var pl = _single_plan(a, q, xa.dims)
    var d = pl.d
    var n = pl.n
    var fields = _one_field(FN_F64)
    var shape = _answer_shape(q, pl)
    if d == 0 or n == 0:
        _fill(fields.alloc(0, shape), d, _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var omit = 1 if policy == _NP_OMIT else 0
    var window = min(q[unsafe_offset=_Q_WINDOW], _NO_MOST // 2)  # (past any line: NaN; an int32 stage word)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, xa.count(), 0)
    var x = _laid(prog, xo, xa.dims, pl, True)
    var start = prog.work(2 * d)
    var seg = _sorted_lines(prog, x, n, d, start)
    var nb = _blocks_of(n)
    var rec = prog.work(4 * d * nb)
    var words: List[D64] = [by]
    var byw = _words(prog, words)
    var o = prog.alloc(2 * d)
    # (estimator, least, most): one row, or with 'auto' the three sizes' (a line with no NaN has n values, so only its own
    # estimator is staged unless NaNs may be left out)
    var rows: List[Int] = [q[unsafe_offset=_Q_METHOD], 0, _NO_MOST]
    if q[unsafe_offset=_Q_METHOD] == _DE_AUTO:
        rows = [SWE_VAN_ES, 0, 10, SWE_EBRAHIMI, 11, 1000, SWE_VASICEK, 1001, _NO_MOST]
    for r in range(len(rows) // 3):  # driver-loop: over the estimators
        var least = rows[3 * r + 1]
        var most = rows[3 * r + 2]
        if n < least:
            continue
        prep_program_stage(prog.program, SW_SPACING + rows[3 * r], d * nb, seg, n, start, nb, rec, window, least, most)
        prep_program_stage(prog.program, SW_SPACING_FIN + rows[3 * r], d, rec, nb, start, n, omit, window, least, most, byw,
                           o)
    var nanw = _flag_word(prog, start + 1, 2, n, d, SM_FLAG_INT_BELOW)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- wasserstein_distance, energy_distance


struct _Sample(Movable):
    """One weighted sample's stages: its values, their sorted chunks, the cumulative weights (-1: none) and, for weights,
    the host words of a flag (a weight below 0) and of the last block's position in CUM."""
    var values: Int
    var pairs: Int
    var cum: Int
    var bad: Int
    var total: Int

    def __init__(out self, values: Int, pairs: Int, cum: Int, bad: Int, total: Int):
        self.values = values
        self.pairs = pairs
        self.cum = cum
        self.bad = bad
        self.total = total


def _sample(mut prog: EncProgram, values: Int, n: Int, weights: Int) -> _Sample:
    """The sorted chunks of one sample of n values and, where weights (an arena word, -1 none) are given, the weight of its
    first k values in ascending order, k = 0 .. n."""
    if weights < 0:
        var plain = sp_sorted_pairs(prog, values, -1, n, 1, 0)
        return _Sample(values, plain, -1, -1, -1)
    var ranks = prog.work(n)
    var zero = prog.work(n)
    var seg = prog.work(n)
    var pairs = sp_rank_pairs_stages(prog, values, -1, n, 1, 0, ranks)
    var start = _group_starts(prog, values, n, 1, pairs)
    prep_program_stage(prog.program, SP_ZERO, n, zero, 0)
    prep_program_stage(prog.program, SP_ZERO, n, seg, 0)  # (a NaN value ranks nowhere: its place stays 0)
    prep_program_stage(prog.program, SP_SCATTER, n, weights, zero, ranks, n, 1, start, seg)
    var nb = _blocks_of(n)
    var sums = prog.work(2 * nb)
    var flags = prog.work(nb)
    prep_program_stage(prog.program, SW_CUM_SUM, nb, seg, n, sums, flags)
    var cum = prog.alloc(2 * (n + 1))
    prep_program_stage(prog.program, SW_CUM, nb, seg, n, sums, cum)
    return _Sample(values, pairs, cum, _fsum_tree(prog, flags, nb), cum + 2 * n)


def _check_values(x: FnArray, w: FnArray) raises:
    """SciPy's `_validate_distribution` on the shapes."""
    if len(x.dims) != 1:
        raise Error("ValueError: a distribution's values must be a 1-D array")
    if x.count() == 0:
        raise Error("ValueError: Distribution can't be empty.")
    if w.given() and (len(w.dims) != 1 or w.count() != x.count()):
        raise Error("ValueError: Value and weight array-likes for the same empirical distribution must be of the same size.")


def _check_weights(arena: Int, s: _Sample) raises:
    """`_validate_distribution` on the weights: one flag and their total."""
    if s.cum < 0:
        return
    if _w32(arena, s.bad) > Float32(0):
        raise Error("ValueError: All weights must be non-negative.")
    var total = _read_d(arena, s.total)
    if not (dgt(total, D64_ZERO) and dlt(total, D64_INF)):
        raise Error("ValueError: Weight array-like sum must be positive and finite. Set as None for an equal distribution of "
                    + "weight.")


def _distance(mut lent: StatsLent, operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.wasserstein_distance and energy_distance(u_values, v_values, u_weights=None, v_weights=None): the
    integral of the distance between the two distribution functions, or the root of twice that of its square."""
    var ua = _first_array(a, q)
    var va = _second_array(a, q)
    var uw = fn_array(a, q, _A_THIRD, _Q_THIRD, -1)
    var vw = fn_array(a, q, _A_FOURTH, _Q_FOURTH, -1)
    _check_values(ua, uw)
    _check_values(va, vw)
    var nu = ua.count()
    var nv = va.count()
    var sizes: List[Int] = [nu, nv]
    var n = _pool_size(sizes, "wasserstein_distance" if operation == SW_FN_WASSERSTEIN else "energy_distance")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var u = enc_input(prog, nu, 0)
    var v = enc_input(prog, nv, 1)
    var wu = -1
    var wv = -1
    if uw.given():
        owners.append(a[unsafe_offset=_A_THIRD])
        wu = enc_input(prog, nu, len(owners) - 1)
    if vw.given():
        owners.append(a[unsafe_offset=_A_FOURTH])
        wv = enc_input(prog, nv, len(owners) - 1)
    var su = _sample(prog, u, nu, wu)
    var sv = _sample(prog, v, nv, wv)
    var pool = prog.work(n)
    prep_program_stage(prog.program, SK_PLACE, nu, u, nu, pool, 1, n, 0, 0)
    prep_program_stage(prog.program, SK_PLACE, nv, v, nv, pool, 1, n, nu, 0)
    var start = prog.work(2)
    var seg = _sorted_lines(prog, pool, n, 1, start)
    var nb = _blocks_of(n)
    var rec = prog.work(2 * nb)
    var energy = operation == SW_FN_ENERGY
    prep_program_stage(prog.program, SW_GAPS_SQUARED if energy else SW_GAPS, nb, seg, n, su.values, nu, su.pairs, su.cum,
                       sv.values, nv, sv.pairs, sv.cum, rec)
    var o = prog.alloc(2)
    prep_program_stage(prog.program, SW_DISTANCE, 1, rec, nb, start, n, 1 if energy else 0, o)
    var fields = _one_field(FN_F64)
    var scalar = List[Int]()
    lent.put(fields, 0, scalar, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    _check_weights(arena, su)
    _check_weights(arena, sv)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _distance_nd(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.wasserstein_distance_nd(u_values, v_values, u_weights=None, v_weights=None): the least cost of moving one
    distribution to the other, a point a row; vectors are wasserstein_distance's. The costs and the shares are the program's, over the
    points where they lie; the simplex method reads them on the host, and its answer is a host number."""
    var ua = _first_array(a, q)
    var va = _second_array(a, q)
    var ranks = len(ua.dims)
    if ranks > 2 or len(va.dims) > 2 or ranks == 0 or len(va.dims) == 0:
        raise Error("ValueError: Invalid input values. The inputs must have either one or two dimensions.")
    if ranks != len(va.dims):
        raise Error("ValueError: Invalid input values. Dimensions of inputs must be equal.")
    if ranks == 1:
        _distance(lent, SW_FN_WASSERSTEIN, a, q, result)
        return
    var uw = fn_array(a, q, _A_THIRD, _Q_THIRD, -1)
    var vw = fn_array(a, q, _A_FOURTH, _Q_FOURTH, -1)
    var m = ua.dims[0]
    var n = va.dims[0]
    var d = ua.dims[1]
    if m == 0 or n == 0:
        raise Error("ValueError: Distribution can't be empty.")
    if (uw.given() and (len(uw.dims) != 1 or uw.count() != m)) or (vw.given() and (len(vw.dims) != 1 or vw.count() != n)):
        raise Error("ValueError: Value and weight array-likes for the same empirical distribution must be of the same size.")
    if va.dims[1] != d:
        raise Error("ValueError: Invalid input values. If two-dimensional, `u_values` and `v_values` must have the same "
                    + "number of columns.")
    # (the simplex method holds the dense program, m + n - 1 rows of m n numbers, and its pivots wait for one another)
    if max(m, n) > _MAX_TRANSPORT or m * n > _MAX_TRANSPORT or (m + n - 1) * m * n > _MAX_TRANSPORT:
        raise Error("ValueError: wasserstein_distance_nd: distributions of " + String(m) + " and " + String(n)
                    + " points are not served: the simplex method that solves the transport problem holds its dense matrix, a "
                    + "row a point and a column a pair of points, of at most " + String(_MAX_TRANSPORT) + " numbers")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var u = enc_input(prog, m * d, 0)
    var v = enc_input(prog, n * d, 1)
    var wu = 0
    var wv = 0
    var given = 0
    if uw.given():
        owners.append(a[unsafe_offset=_A_THIRD])
        wu = enc_input(prog, m, len(owners) - 1)
        given = 1
    if vw.given():
        owners.append(a[unsafe_offset=_A_FOURTH])
        wv = enc_input(prog, n, len(owners) - 1)
        given += 2
    var o = prog.alloc(2 * (m * n + m + n))
    var state = prog.alloc(2)
    var counts = List[Int]()  # the infinite and the NaN values of u, then of v
    if d > 0:
        for side in range(2):  # small-loop(the two distributions)
            var size = (m if side == 0 else n) * d
            var flags = prog.work(2 * size)
            prep_program_stage(prog.program, SJ_SPECIAL, size, u if side == 0 else v, size, flags)
            counts.append(_fsum_tree(prog, flags, size))
            counts.append(_fsum_tree(prog, flags + size, size))
    prep_program_stage(prog.program, SJ_TRANSPORT_COST, m * n, o, u, v, n, d)
    prep_program_stage(prog.program, SJ_TRANSPORT_SHARES, 1, o + 2 * m * n, wu, wv, given, m, n, state)
    var ran = lent.run_for_words(prog, owners)
    var arena = ran.address()
    if _w32(arena, state) != 0.0:
        raise Error("ValueError: All weights must be non-negative.")
    if _w32(arena, state + 1) != 0.0:
        raise Error("ValueError: Weight array-like sum must be positive and finite. Set as None for an equal distribution of "
                    + "weight.")
    var fields = _one_field(FN_F64)
    var scalar = List[Int]()
    var dst = fields.alloc(0, scalar)
    var infinite = False
    var undefined = False
    if d > 0:
        var one = _w32(arena, counts[0]) != 0.0
        var other = _w32(arena, counts[2]) != 0.0
        infinite = one != other
        undefined = (one and other) or _w32(arena, counts[1]) != 0.0 or _w32(arena, counts[3]) != 0.0
    if undefined:
        _fill(dst, 1, _nan64())
    elif infinite:
        _fill(dst, 1, dv(D64_INF))
    else:
        # (the solver reads float64 numbers in place: an arena word may stand at an odd one)
        var costs = List[Float64](length=m * n, fill=0.0)
        var shares = List[Float64](length=m + n, fill=0.0)
        var answer = List[Float64](length=2, fill=0.0)
        _copy_words(Int(costs.unsafe_ptr()), arena, o, 2 * m * n)
        _copy_words(Int(shares.unsafe_ptr()), arena, o + 2 * m * n, 2 * (m + n - 1))
        seam_transport_optimum(Int(costs.unsafe_ptr()), Int(shares.unsafe_ptr()), m, n, Int(answer.unsafe_ptr()))
        _ = len(costs) + len(shares)  # read through their addresses by the solver
        if answer[1] == 0.0:
            raise Error("RuntimeError: wasserstein_distance_nd: the transport problem was not solved within its limit of "
                        + "pivots")
        _fill(dst, 1, answer[0])
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- percentileofscore, tiecorrect


def _percentileofscore(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.percentileofscore(a, score, kind='rank', nan_policy='propagate')."""
    var xa = _first_array(a, q)
    var sa = _second_array(a, q)
    if len(xa.dims) != 1:
        raise Error("ValueError: `a` must be 1-dimensional.")
    var n = xa.count()
    var count = _count(sa.dims)
    var fields = _one_field(FN_F64)
    if n == 0 or count == 0:
        _fill(fields.alloc(0, sa.dims), count, _nan64())
        _mint(result, fields)
        return
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0], a[unsafe_offset=1]]
    var x = enc_input(prog, n, 0)
    var s = enc_input(prog, count, 1)
    var pairs = sp_sorted_pairs(prog, x, -1, n, 1, 0)
    var start = _group_starts(prog, x, n, 1, pairs)
    var o = prog.alloc(2 * count)
    prep_program_stage(prog.program, SW_PERCENTILE, count, x, n, pairs, start, s, q[unsafe_offset=_Q_METHOD],
                       1 if policy == _NP_OMIT else 0, o)
    var nanw = _flag_word(prog, start + 1, 2, n, 1, SM_FLAG_INT_BELOW)
    lent.put(fields, 0, sa.dims, o)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _raise_nan(ran.address(), nanw)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _tiecorrect(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.tiecorrect(rankvals): kruskal's rank records of one sample, their tie term over n^3 - n."""
    var xa = _first_array(a, q)
    if len(xa.dims) != 1:
        raise Error("ValueError: tiecorrect: rankvals must be a 1-D array")
    var n = xa.count()
    var fields = _one_field(FN_F64)
    var scalar = List[Int]()
    if n < 2:
        _fill(fields.alloc(0, scalar), 1, 1.0)
        _mint(result, fields)
        return
    var sizes: List[Int] = [n]
    _ = _pool_size(sizes, "tiecorrect")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, n, 0)
    var pairs = sp_sorted_pairs(prog, x, -1, n, 1, 0)
    var start = _group_starts(prog, x, n, 1, pairs)
    var seg = _segments(sizes, True)
    var nseg = len(seg) // 3
    var segw = prog.put_ints(seg)
    var rec = prog.work(2 * SK_REC * nseg)
    prep_program_stage(prog.program, SK_RANKS, nseg, x, n, pairs, segw, nseg, rec, 0, start)
    var o = prog.alloc(2)
    prep_program_stage(prog.program, SW_TIECORRECT, 1, rec, nseg, n, o)
    lent.put(fields, 0, scalar, o)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_shares_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.shares.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SW_FN_ADDRESSES or np != SW_FN_INTS or nf != SW_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats shares entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var f = r.f
        var lent = StatsLent()
        var shares = operation <= SW_FN_ENTROPY  # (their arrays are binary64)
        lent.array(r.a, q, SW_FN_ADDRESSES, 0, 0, _Q_DTYPES, shares)
        lent.array(r.a, q, SW_FN_ADDRESSES, 1, 9, _Q_DTYPES + 1, shares)
        if operation == SW_FN_WASSERSTEIN or operation == SW_FN_ENERGY or operation == SW_FN_WASSERSTEIN_ND:
            lent.array(r.a, q, SW_FN_ADDRESSES, _A_THIRD, _Q_THIRD, _Q_DTYPES + 2)
            lent.array(r.a, q, SW_FN_ADDRESSES, _A_FOURTH, _Q_FOURTH, _Q_DTYPES + 3)
        var a = lent.words(r.a)
        if operation == SW_FN_CHISQUARE or operation == SW_FN_POWER_DIVERGENCE:
            _power_divergence(lent, operation, a, q, f, result)
        elif operation == SW_FN_COMBINE_PVALUES:
            _combine_pvalues(lent, a, q, result)
        elif operation == SW_FN_ENTROPY:
            _shares(lent, SWT_RELATIVE if a[unsafe_offset=1] != 0 else SWT_ENTROPY, SWF_ENTROPY, _log_base(q, f), 1.0, False, a, q,
                    result)
        elif operation == SW_FN_DIFFERENTIAL_ENTROPY:
            _differential_entropy(lent, a, q, f, result)
        elif operation == SW_FN_WASSERSTEIN or operation == SW_FN_ENERGY:
            _distance(lent, operation, a, q, result)
        elif operation == SW_FN_WASSERSTEIN_ND:
            _distance_nd(lent, a, q, result)
        elif operation == SW_FN_PERCENTILEOFSCORE:
            _percentileofscore(lent, a, q, result)
        elif operation == SW_FN_TIECORRECT:
            _tiecorrect(lent, a, q, result)
        else:
            raise Error("RuntimeError: unknown stats shares function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
