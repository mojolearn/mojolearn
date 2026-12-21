# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE PUBLIC STATISTICS MEASURES (lane w530-t14, 2026-12-22; task T14 of the expose list): SciPy
1.18's `scipy.stats.pearsonr`, `spearmanr`, `kendalltau`, `f_oneway`, `chi2_contingency`, `describe`, `sem`, `iqr` and
`zscore`, and `PearsonRResult.confidence_interval` as `pearsonr_confidence_interval` (the form of
`ttest_confidence_interval`), on the table "mojolearn.stats.measures.v1", one Python-free `NativeDescriptorCall`
(metricsfn/function_rows_f2a.mojo routes it beside the statistics tests' table). core/schema/functions/stats.json
describes the public functions over the operations below.

WHY HERE, AND WHY NOTHING EXISTING TOOK THEIR NAMES (AGENTS.md "What we compute and is useful, we expose", "No
duplicates"). Searched: the schema's function and member names (`pearsonr`, `spearman`, `kendall`, `oneway`,
`contingency`, `describe`, `sem`, `iqr`, `zscore`): nothing public computed them. `feature_selection.f_classif`,
`chi2` and `r_regression` are scikit-learn's per-feature scores against one target (another operation and another
input form: a class vector, not k samples; a feature matrix against counts, not a contingency table; columns against
one y, not paired columns), so each kept name shares its body with these (x_prep/stats.mojo `anova_between` /
`anova_f`, `chi2_cell`, `pearson_take` / `pearson_r`); StandardScaler's column statistics and affine body are
describe's, sem's and zscore's; IsotonicRegression's exact doubled-rank Spearman sum is spearmanr's (x_linear/
spearman.mojo); `rankdata`'s ranks are spearmanr's; numpy's quantile family's order statistics (lane w530-t20,
x_prep/order_quantile.mojo) are iqr's. Every one of those callers does the same work as before (the bodies were
named, not changed: their words are unchanged).

THE OPERATIONS: 0 pearsonr, 1 spearmanr, 2 kendalltau, 3 f_oneway, 4 chi2_contingency, 5 describe, 6 sem, 7 iqr,
8 zscore, 9 pearsonr_confidence_interval.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SM_FN_ADDRESSES): 0 the first array (x, a, observed; f_oneway's ARRAY LIST table of samples: its count,
    then per sample its address, its cols, its dtype and the address of its 9-word shape block; the confidence
    interval's statistic), 1 the second array (y, b; 0 when not given; the confidence interval's n), 2 iqr's rng (two
    float64 numbers), 3 reserved (0)
  ints (SM_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form (0 None, 2 an int), 19 axis, 20 alternative (0 'two-sided', 1 'less', 2 'greater'), 21 nan_policy (0
    'propagate', 1 'omit', 2 'raise'), 22 kendalltau's method (0 'auto', 1 'asymptotic', 2 'exact'), 23 its variant (0
    'b', 1 'c'), 24 describe's bias, 25 keepdims, 26 f_oneway's equal_var, 27 chi2_contingency's correction, 28 lambda_'s
    form (0 None, 1 a number, 2 a name), 29 lambda_'s name code, 30 iqr's interpolation (x_prep/order_quantile.mojo
    ORDER_*), 31 iqr's scale form (1 a number, 2 'normal'), 32 .. 33 reserved
  floats (SM_FN_FLOATS): 0 lambda_ (a number), 1 confidence_level, 2 iqr's scale (a number), 3 ddof
THE RESULT: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult), the fields of SciPy's result object in its
order (describe's minmax as one (2, ...) field: row 0 the minimum, row 1 the maximum, so `mn, mx = res.minmax`
unpacks as SciPy's tuple does; zscore's and iqr's plain arrays as the field "result").

THE FP32 DIFFERENCE (the docstrings state it): the data are cast once to float32 and every sum over them is a float32
fold in one fixed order (blocks of XB rows ascending, then the blocks ascending), the same words on the CPU and on
every GPU vendor; SciPy computes in float64. The p-values, the moments' finishing (variance with ddof, skewness,
kurtosis, the standard error), the Spearman and Kendall coefficients (from exact integer sums) and the confidence
interval are formed in float64 on the host from those words, once per test, by the tree's one distribution-tail body
(core/tails_d64.mojo) over binary64 words (core/d64_words.mojo: every product pinned, every NaN published as the one
quiet NaN word), so the x86-64 and Arm CPU columns give the same words too. Inputs are reduced along one axis (an int,
or None for the flattened array); pearsonr and kendalltau take x and y of one shape (SciPy also broadcasts them: a
broadcastable pair of other shapes is refused naming numpy.broadcast_arrays).

CARE: everything here runs once per call (the view of the reduced axis, one x_prep program of a handful of stages on
this library's x_prep transport, the per-test float64 finishing split over the host's cores by chunks of features);
the work is the program's units, split over the host's cores or the device's threads. No state: a second binary
compiling this file holds nothing.
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import FnResult, FnArray, fn_array, fn_numbers, FN_F32, FN_F64, FN_I64, FnIntPtr, FnF64Ptr
from core.fn_words import fn_word_int
from core.env_switches import xprep_r3
from core.host_parallel import host_parallelize
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dw, dv, dadd, dsub, dmul, ddiv, dsqrt,
    dlog, dexp, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dmin, dfrom_int, dfrom_f32, dcanon,
)
from core.soft_f64 import sf64_div
from core.tails_d64 import d_student_p, d_normal_p, d_fdtrc, d_chdtrc, d_betainc, D_TAIL_LESS, D_TAIL_GREATER
from core.special_d64 import sd_ndtri
from x_prep.prep_encode_prog_run import (
    EncProgram, enc_input, enc_col_stats, ENC_OP_COLB_PART, ENC_OP_COLB_FOLD, ENC_OP_COLB_SS,
)
from x_prep.preprocessing_program import prep_program_stage
from x_prep.fn_prog_run import fn_prog_run, fn_select_plan
from x_prep.prep_rankdata_run import rankdata_stages, RD_PROPAGATE, RD_OMIT
from x_prep.prep_scprep_run import sp_rank_pairs_stages
from x_prep.sc_prep import SP_RD_AVERAGE, SP_GROUP_START, SP_ZERO, SP_SCATTER, SP_ORDER_QUANTILE
from x_prep.order_quantile import ORDER_METHODS, ORDER_OMIT_NAN
from x_prep.blocked import XB
from x_prep.stats_tests_run import st_tail_tasks, ST_TAIL_CHUNK
from x_prep.stats_measures import (
    SM_GATHER, SM_SCATTER, SM_PEARSON, SM_PEARSON_FIN, SM_SPEAR, SM_SPEAR_FIN, SM_M34, SM_M34_FIN, SM_ZSCALE,
    SM_ZSCORE, SM_ANOVA, SM_ANOVA_WELCH, SM_CT_MARGIN, SM_CT_PEARSON, SM_CT_LOG, SM_CT_MODLOG, SM_CT_POW, SM_FSUM, SM_KT_PAIR,
    SM_I64_FOLD, SM_IQR, SM_PAIRMASK, SM_CS_COUNT, SM_CS_MEAN, SM_CS_VAR, SM_CS_MIN, SM_CS_MAX, SM_CS_ROWS, SM_KT_REC,
    SM_SP_REC, SM_SP_OUT,
)

comptime SM_FN_ABI = "mojolearn.stats.measures.v1"
comptime SM_FN_PEARSONR = 0
comptime SM_FN_SPEARMANR = 1
comptime SM_FN_KENDALLTAU = 2
comptime SM_FN_F_ONEWAY = 3
comptime SM_FN_CHI2_CONTINGENCY = 4
comptime SM_FN_DESCRIBE = 5
comptime SM_FN_SEM = 6
comptime SM_FN_IQR = 7
comptime SM_FN_ZSCORE = 8
comptime SM_FN_PEARSONR_CI = 9
comptime SM_FN_OPERATION_COUNT = 10
comptime SM_FN_OPERATIONS = "0 pearsonr -;1 spearmanr -;2 kendalltau -;3 f_oneway -;4 chi2_contingency lambda_;5 describe ddof;6 sem ddof;7 iqr scale;8 zscore ddof;9 pearsonr_confidence_interval confidence_level"
comptime SM_FN_ADDRESSES = 4
comptime SM_FN_INTS = 34
comptime SM_FN_FLOATS = 4

comptime _A_FIRST = 0
comptime _A_SECOND = 1
comptime _A_RNG = 2
comptime _Q_A_RANK = 0
comptime _Q_B_RANK = 9
comptime _Q_AXIS_FORM = 18
comptime _Q_AXIS = 19
comptime _Q_ALT = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_KT_METHOD = 22
comptime _Q_KT_VARIANT = 23
comptime _Q_BIAS = 24
comptime _Q_KEEPDIMS = 25
comptime _Q_EQUAL_VAR = 26
comptime _Q_CORRECTION = 27
comptime _Q_LAMBDA_FORM = 28
comptime _Q_LAMBDA_CODE = 29
comptime _Q_INTERPOLATION = 30
comptime _Q_SCALE_FORM = 31
comptime _F_LAMBDA = 0
comptime _F_LEVEL = 1
comptime _F_SCALE = 2
comptime _F_DDOF = 3

comptime _NP_OMIT = 1
comptime _NP_RAISE = 2
comptime _KT_ASYMPTOTIC = 1
comptime _KT_EXACT = 2

#: records an int64 fold or a sum tree takes per group (a shape-only tree)
comptime _FOLD_W = 64
#: spearmanr ranks exactly while twice a rank fits float32's integers (THE RANKDATA writes (less + 1 + upto) / 2)
comptime _SPEAR_MAX_OBS = 8388608
#: kendalltau's tie-size sums stay below 2^63 (2 n^3 < 2^63 for n <= 2^20)
comptime _KT_MAX_N = 1048576
#: scipy.stats.iqr's scale 'normal': 2 sqrt(2) erfinv(1/2), the float SciPy holds (_scale_conversions)
comptime _IQR_NORMAL = 1.3489795003921634
#: float32's machine epsilon (SciPy's finfo(float32).eps in the skewness / kurtosis zero test)
comptime _EPS32 = 1.1920928955078125e-07
#: 100.0 as a float64 word (iqr's rng / 100)
comptime _HUNDRED = UInt64(0x4059000000000000)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _D64P = MutPointer[UInt64, MutUntrackedOrigin]


# ---------------------------------------------------------------- the view of the reduced axis


@fieldwise_init
struct _View(Copyable, Movable):
    """An array reduced along one axis as the view (outer, n, inner): feature c = (o, ii) holds its n samples at
    o n inner + i inner + ii; `axis` the reduced axis, -1 for the flattened array (axis=None)."""
    var outer: Int
    var n: Int
    var inner: Int
    var axis: Int

    def features(self) -> Int:
        return self.outer * self.inner


def _count(dims: List[Int]) -> Int:
    var total = 1
    for k in range(len(dims)):  # small-loop(the array's axes: at most 8)
        total *= dims[k]
    return total


def _view(dims: List[Int], q: FnIntPtr) raises -> _View:
    """The view of `dims` reduced along the call's axis (None: the flattened array; a negative axis counts from the
    end). A scalar is one value. SciPy's words for an axis out of range (the decorator's AxisError, a ValueError)."""
    var rank = len(dims)
    var total = _count(dims)
    var form = fn_word_int(q, _Q_AXIS_FORM)
    if form == 0:
        return _View(1, total, 1, -1)
    var ax = fn_word_int(q, _Q_AXIS)
    if rank == 0:
        if ax != 0 and ax != -1:
            raise Error("ValueError: `axis` is out of bounds for array of dimension 1")
        return _View(1, 1, 1, -1)
    var k = ax + rank if ax < 0 else ax
    if k < 0 or k >= rank:
        raise Error("ValueError: `axis` is out of bounds for array of dimension " + String(rank))
    var outer = 1
    var inner = 1
    for j in range(rank):  # small-loop(the array's axes)
        if j < k:
            outer *= dims[j]
        elif j > k:
            inner *= dims[j]
    return _View(outer, dims[k], inner, k)


def _reduced(dims: List[Int], v: _View, keepdims: Bool) -> List[Int]:
    """The shape of a per-feature answer: `dims` without the reduced axis (with it, of length one, when keepdims); the
    flattened array's answer is a scalar (every axis of length one with keepdims)."""
    var out = List[Int]()
    if v.axis < 0:
        if keepdims:
            for k in range(len(dims)):  # small-loop(the array's axes)
                out.append(1)
        return out^
    for k in range(len(dims)):  # small-loop(the array's axes)
        if k != v.axis:
            out.append(dims[k])
        elif keepdims:
            out.append(1)
    return out^


def _same_dims(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the axes)
        if a[k] != b[k]:
            return False
    return True


def _broadcastable(a: List[Int], b: List[Int]) -> Bool:
    """numpy's broadcasting rule on two shapes (aligned at the trailing axis, each pair equal or one of them 1)."""
    var ra = len(a)
    var rb = len(b)
    var r = max(ra, rb)
    for k in range(r):  # small-loop(the axes)
        var ea = a[ra - 1 - k] if k < ra else 1
        var eb = b[rb - 1 - k] if k < rb else 1
        if ea != eb and ea != 1 and eb != 1:
            return False
    return True


def _pair_shapes(a: List[Int], b: List[Int], who: String) raises:
    """x and y of one shape: SciPy's broadcast refusal for a pair numpy cannot broadcast; a broadcastable pair of other
    shapes refused naming numpy.broadcast_arrays (the arrays are read in place, not broadcast here)."""
    if _same_dims(a, b):
        return
    if not _broadcastable(a, b):
        raise Error("ValueError: Array shapes are incompatible for broadcasting.")
    raise Error("ValueError: " + who + ": x and y of shapes " + _shape_text(a) + " and " + _shape_text(b)
        + " are broadcast by SciPy; give arrays of one shape (numpy.broadcast_arrays(x, y))")


def _shape_text(dims: List[Int]) -> String:
    var s = String("(")
    for k in range(len(dims)):  # small-loop(the axes)
        if k > 0:
            s += ", "
        s += String(dims[k])
    if len(dims) == 1:
        s += ","
    return s + ")"


@always_inline
def _blocks(n: Int) -> Int:
    """The XB-row blocks of the blocked column statistics (x_prep/blocked.mojo)."""
    return (n + XB - 1) // XB


def _columns(mut prog: EncProgram, xo: Int, v: _View) -> Int:
    """The column matrix Z (n rows of d = outer inner words, feature c in column c) of the operand at arena `xo`: the
    operand itself when its reduced axis is the first (outer 1: already row-major by feature), else one SM_GATHER."""
    var d = v.features()
    if v.outer == 1:
        return xo
    var z = prog.work(v.n * d)
    prep_program_stage(prog.program, SM_GATHER, v.n * d, xo, v.n, d, v.inner, z, d, 0, 1)
    return z


def _col_stats(mut prog: EncProgram, z: Int, n: Int, d: Int) -> Int:
    """The blocked column statistics of Z (x_prep/blocked.mojo, the scalers' own body) into host words: SM_CS_ROWS rows
    of d (count, mean, population variance, minimum, maximum, max |x| of the non-NaN values)."""
    var cs = prog.alloc(SM_CS_ROWS * d)
    enc_col_stats(prog, True, z, n, d, cs, True)
    return cs


def _fsum_tree(mut prog: EncProgram, src: Int, n: Int) -> Int:
    """SM_FSUM levels over n float words at `src` (groups of _FOLD_W, ascending) until one word is left, in host words:
    its offset. A shape-only tree: the same words on every column."""
    var cur = src
    var c = n
    while True:  # driver-loop: over the sum tree's levels (log_W n: sizes only)
        var ng = max((c + _FOLD_W - 1) // _FOLD_W, 1)
        var dst = prog.alloc(ng) if ng == 1 else prog.work(ng)
        prep_program_stage(prog.program, SM_FSUM, ng, cur, c, dst, _FOLD_W)
        cur = dst
        c = ng
        if ng == 1:
            break
    return cur


def _i64_tree(mut prog: EncProgram, rec: Int, cnt: Int, d: Int, nr: Int) -> Int:
    """SM_I64_FOLD levels over d features' `cnt` records of nr int64 words (feature-major) until one record a feature is
    left, in host words: its offset (exact integers: any tree gives the same words)."""
    var cur = rec
    var c = cnt
    while True:  # driver-loop: over the fold's levels (log_W cnt: sizes only)
        var ng = max((c + _FOLD_W - 1) // _FOLD_W, 1)
        var dst = prog.alloc(2 * nr * d * ng) if ng == 1 else prog.work(2 * nr * d * ng)
        prep_program_stage(prog.program, SM_I64_FOLD, d * ng, cur, c, dst, _FOLD_W, ng, nr)
        cur = dst
        c = ng
        if ng == 1:
            break
    return cur


# ---------------------------------------------------------------- words


@always_inline
def _w32(arena: Int, off: Int) -> Float32:
    return _F32P(unsafe_from_address=arena)[off]


@always_inline
def _i32(arena: Int, off: Int) -> Int:
    return Int(bitcast[DType.int32](_U32P(unsafe_from_address=arena)[off]))


@always_inline
def _get64(arena: Int, off: Int) -> Int:
    """The int64 at arena words off, off + 1 (low, high: x_prep/stats_measures.mojo `st_put64`)."""
    var w = _U32P(unsafe_from_address=arena)
    var u = (UInt64(w[off + 1]) << UInt64(32)) | UInt64(w[off])
    return Int(bitcast[DType.int64](u))


@always_inline
def _two_word(hi: Int, lo: Int) -> D64:
    """hi 2^32 + lo (lo in [0, 2^32)) as the nearest double: hi 2^32 exact (|hi| < 2^53), one rounding in the sum."""
    return dadd(dmul(dfrom_int(hi), dw(4294967296.0)), dfrom_int(lo))


@always_inline
def _put(p: Int, at: Int, v: D64):
    """A float64 answer at field address p, element at: the one quiet NaN word for any NaN."""
    _F64P(unsafe_from_address=p)[at] = dv(dcanon(v))


def _refuse_nan_counts(arena: Int, cs: Int, d: Int, n: Int) raises:
    """nan_policy='raise' from the column statistics' counts (a column's count below n holds a NaN)."""
    for c in range(d):  # driver-loop: over the features (the tested units, not samples)
        if Int(_w32(arena, cs + c)) < n:
            raise Error("ValueError: The input contains nan values")


def _alt_word(word: Int) -> Int:
    """The schema's alternative code as the tail body's (core/tails_d64.mojo D_TAIL_*: 0 two-sided, 1 less, 2
    greater, the same codes)."""
    return word


def _first_array(a: FnIntPtr, q: FnIntPtr) raises -> FnArray:
    return fn_array(a, q, _A_FIRST, _Q_A_RANK, -1)


def _second_array(a: FnIntPtr, q: FnIntPtr) raises -> FnArray:
    return fn_array(a, q, _A_SECOND, _Q_B_RANK, -1)


# ---------------------------------------------------------------- describe, sem


def _describe_one(arena: Int, cs: Int, mom: Int, d: Int, n: Int, c: Int, omit: Bool, ddof: Float64, bias: Bool,
                  o_nobs: Int, o_mm: Int, o_mean: Int, o_var: Int, o_skew: Int, o_kurt: Int):
    """Feature c's describe words: SciPy's describe (propagate) and mstats' describe (omit) over the column statistics
    and the moment sums, in float64 words (the variance m2 n / (n - ddof); skewness m3 / m2^1.5 and kurtosis
    m4 / m2^2 - 3, NaN where m2 <= (eps mean)^2, bias-corrected when bias is False and n > 2, n > 3)."""
    var cnt = Int(_w32(arena, cs + c))
    var nobs = cnt if omit else n
    _I64P(unsafe_from_address=o_nobs)[c] = Int64(nobs)
    if (not omit and cnt < n) or cnt == 0:
        _put(o_mm, c, D64_NAN)
        _put(o_mm, d + c, D64_NAN)
        _put(o_mean, c, D64_NAN)
        _put(o_var, c, D64_NAN)
        _put(o_skew, c, D64_NAN)
        _put(o_kurt, c, D64_NAN)
        return
    var nn = dfrom_int(cnt)
    var mean = dfrom_f32(_w32(arena, cs + SM_CS_MEAN * d + c))
    var m2 = dfrom_f32(_w32(arena, cs + SM_CS_VAR * d + c))
    _put(o_mm, c, dfrom_f32(_w32(arena, cs + SM_CS_MIN * d + c)))
    _put(o_mm, d + c, dfrom_f32(_w32(arena, cs + SM_CS_MAX * d + c)))
    _put(o_mean, c, mean)
    _put(o_var, c, dmul(m2, ddiv(nn, dsub(nn, dw(ddof)))))
    var m3 = ddiv(dfrom_f32(_w32(arena, mom + c)), nn)
    var m4 = ddiv(dfrom_f32(_w32(arena, mom + d + c)), nn)
    var em = dmul(dw(_EPS32), mean)
    var zero = dle(m2, dmul(em, em))
    var m2_15 = dmul(m2, dsqrt(m2))
    var m2_2 = dmul(m2, m2)
    var skew = D64_NAN if zero else ddiv(m3, m2_15)
    var kurt = D64_NAN if zero else ddiv(m4, m2_2)
    if not bias and not zero and cnt > 2:
        var a = ddiv(dsqrt(dmul(dsub(nn, D64_ONE), nn)), dsub(nn, D64_TWO))
        skew = ddiv(dmul(a, m3), m2_15)
    if not bias and not zero and cnt > 3:
        var lead = ddiv(ddiv(D64_ONE, dsub(nn, D64_TWO)), dsub(nn, dfrom_int(3)))
        var n1 = dsub(nn, D64_ONE)
        var body = dsub(ddiv(dmul(dsub(dmul(nn, nn), D64_ONE), m4), m2_2), dmul(dfrom_int(3), dmul(n1, n1)))
        kurt = dadd(dmul(lead, body), dfrom_int(3))
    _put(o_skew, c, skew)
    _put(o_kurt, c, dsub(kurt, dfrom_int(3)))


def _describe(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.describe(a, axis=0, ddof=1, bias=True, nan_policy='propagate')."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    if xa.count() == 0:
        raise Error("ValueError: The input must not be empty.")
    var v = _view(dims, q)
    var policy = q[_Q_NAN_POLICY]
    var ddof = f[_F_DDOF]
    var bias = q[_Q_BIAS] != 0
    var d = v.features()
    var n = v.n
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[_A_FIRST]]
    var xo = enc_input(prog, xa.count(), 0)
    var z = _columns(prog, xo, v)
    var cs = _col_stats(prog, z, n, d)
    var nb = _blocks(n)
    var part = prog.work(2 * nb * d)
    var mom = prog.alloc(2 * d)
    prep_program_stage(prog.program, SM_M34, nb * d, z, n, d, cs, part, nb)
    prep_program_stage(prog.program, SM_M34_FIN, d, part, nb, d, mom)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if policy == _NP_RAISE:
        _refuse_nan_counts(arena, cs, d, n)
    var shape = _reduced(dims, v, False)
    var mm_shape: List[Int] = [2]
    for k in range(len(shape)):  # small-loop(the answer's axes)
        mm_shape.append(shape[k])
    var names: List[String] = [String("nobs"), String("minmax"), String("mean"), String("variance"), String("skewness"),
                               String("kurtosis")]
    var dtypes: List[Int] = [FN_I64, FN_F64, FN_F64, FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var o_nobs = fields.alloc(0, shape)
    var o_mm = fields.alloc(1, mm_shape)
    var o_mean = fields.alloc(2, shape)
    var o_var = fields.alloc(3, shape)
    var o_skew = fields.alloc(4, shape)
    var o_kurt = fields.alloc(5, shape)
    var omit = policy == _NP_OMIT

    def task(i: Int) {imm arena, imm cs, imm mom, imm d, imm n, imm omit, imm ddof, imm bias, imm o_nobs, imm o_mm,
                      imm o_mean, imm o_var, imm o_skew, imm o_kurt}:
        for c in range(i * ST_TAIL_CHUNK, min(d, (i + 1) * ST_TAIL_CHUNK)):  # driver-loop: over one chunk of features
            _describe_one(arena, cs, mom, d, n, c, omit, ddof, bias, o_nobs, o_mm, o_mean, o_var, o_skew, o_kurt)

    host_parallelize(task, st_tail_tasks(d))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def _sem(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.sem(a, axis=0, ddof=1, nan_policy='propagate', *, keepdims=False): the standard deviation with ddof
    over sqrt(n); NaN for a feature of at most one value (SciPy's too-small rule) or, with 'propagate', holding a NaN."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    var v = _view(dims, q)
    var policy = q[_Q_NAN_POLICY]
    var ddof = f[_F_DDOF]
    var d = v.features()
    var n = v.n
    var shape = _reduced(dims, v, q[_Q_KEEPDIMS] != 0)
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F64]
    var fields = FnResult(names^, dtypes^)
    var o_res = fields.alloc(0, shape)
    if d == 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[_A_FIRST]]
    var xo = enc_input(prog, xa.count(), 0)
    var z = _columns(prog, xo, v)
    var cs = _col_stats(prog, z, n, d)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if policy == _NP_RAISE:
        _refuse_nan_counts(arena, cs, d, n)
    var omit = policy == _NP_OMIT

    def task(i: Int) {imm arena, imm cs, imm d, imm n, imm omit, imm ddof, imm o_res}:
        for c in range(i * ST_TAIL_CHUNK, min(d, (i + 1) * ST_TAIL_CHUNK)):  # driver-loop: over one chunk of features
            var cnt = Int(_w32(arena, cs + c))
            if (not omit and cnt < n) or cnt <= 1:
                _put(o_res, c, D64_NAN)
                continue
            var nn = dfrom_int(cnt)
            var var_d = dmul(dfrom_f32(_w32(arena, cs + SM_CS_VAR * d + c)), ddiv(nn, dsub(nn, dw(ddof))))
            _put(o_res, c, ddiv(dsqrt(var_d), dsqrt(nn)))

    host_parallelize(task, st_tail_tasks(d))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- zscore


def _zscore(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.zscore(a, axis=0, ddof=0, nan_policy='propagate'): (a - mean) / std per feature, in a's shape, by
    StandardScaler.transform's affine body; NaN for every value of a feature holding a NaN ('propagate'), of fewer than
    ddof + 1 values, or whose deviation is at most |eps mean| (SciPy's zero test); with 'omit' the mean and deviation
    leave NaNs out and a NaN stays NaN."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    var total = xa.count()
    var v = _view(dims, q)
    var policy = q[_Q_NAN_POLICY]
    var d = v.features()
    var n = v.n
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F32]
    var fields = FnResult(names^, dtypes^)
    var dst = fields.alloc(0, dims)
    if total == 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[_A_FIRST]]
    var xo = enc_input(prog, total, 0)
    var z = _columns(prog, xo, v)
    var cs = _col_stats(prog, z, n, d)
    var dd: List[Float64] = [f[_F_DDOF]]
    var ddof_word = prog.put_floats(dd)
    var scale = prog.work(d)
    var bad = prog.work(d)
    prep_program_stage(prog.program, SM_ZSCALE, d, cs, d, n, ddof_word, 1 if policy == _NP_OMIT else 0, scale, bad)
    var out = prog.alloc(total)
    if v.outer == 1:
        prep_program_stage(prog.program, SM_ZSCORE, total, z, total, d, cs + SM_CS_MEAN * d, scale, out, bad)
    else:
        var zo = prog.work(total)
        prep_program_stage(prog.program, SM_ZSCORE, total, z, total, d, cs + SM_CS_MEAN * d, scale, zo, bad)
        prep_program_stage(prog.program, SM_SCATTER, total, zo, n, d, v.inner, out, d, 0, 1)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    if policy == _NP_RAISE:
        _refuse_nan_counts(ran.address(), cs, d, n)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=ran.address() + 4 * out),
                  count=total)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- iqr


def _int32_word(u: UInt64) -> Int:
    """A 32-bit pattern as the signed int32 value of the same bits (EncProgram.put_ints' words)."""
    var v = Int(u)
    if v >= 2147483648:
        return v - 4294967296
    return v


def _iqr(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.iqr(x, axis=None, rng=(25, 75), scale=1.0, nan_policy='propagate', interpolation='linear',
    keepdims=False): the two percentiles of each line by numpy's quantile family's one order-statistic body
    (x_prep/order_quantile.mojo, the method `interpolation` names), their difference over the scale."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    var total = xa.count()
    var v = _view(dims, q)
    var policy = q[_Q_NAN_POLICY]
    var rng = fn_numbers(a[_A_RNG], 2)
    if len(rng) != 2:
        raise Error("TypeError: `rng` must be a two element sequence.")
    var r0 = bitcast[DType.uint64](rng[0])
    var r1 = bitcast[DType.uint64](rng[1])
    if disnan(r0) or disnan(r1):
        raise Error("ValueError: `rng` must not contain NaNs.")
    var lo = sf64_div(r0, _HUNDRED)
    var hi = sf64_div(r1, _HUNDRED)
    if not dlt(r0, r1):
        lo = sf64_div(r1, _HUNDRED)
        hi = sf64_div(r0, _HUNDRED)
    if dlt(lo, D64_ZERO) or dgt(hi, D64_ONE):
        raise Error("ValueError: Elements of `rng` must be in the range [0, 100].")
    var method = q[_Q_INTERPOLATION]
    if method < 0 or method >= ORDER_METHODS:
        raise Error("RuntimeError: stats measures entry: interpolation word " + String(method))
    var scale = f[_F_SCALE] if q[_Q_SCALE_FORM] != 2 else Float64(_IQR_NORMAL)
    var d = v.features()
    var n = v.n
    var shape = _reduced(dims, v, q[_Q_KEEPDIMS] != 0)
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F32]
    var fields = FnResult(names^, dtypes^)
    var dst = fields.alloc(0, shape)
    if d == 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    if n == 0:
        # an empty line: SciPy's quantile of no value is NaN (its too-small warning)
        var p = _F32P(unsafe_from_address=dst)
        for c in range(d):  # driver-loop: over the answer's words (lines of no value)
            p[c] = bitcast[DType.float32](UInt32(0x7FC00000))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[_A_FIRST]]
    var xo = enc_input(prog, total, 0)
    # the lines feature-major (each line's n values contiguous: THE RANK's layout)
    var key = xo
    if v.inner != 1:
        key = prog.work(total)
        prep_program_stage(prog.program, SM_GATHER, total, xo, n, d, v.inner, key, 1, 0, n)
    var ranks = prog.work(total)
    var start = prog.alloc(2 * d)
    var zero = prog.work(total)
    var seg = prog.work(total)
    var pairs = sp_rank_pairs_stages(prog, key, -1, n, d, 0, ranks)
    prep_program_stage(prog.program, SP_GROUP_START, 2 * d, key, -1, n, 1, start, pairs)
    prep_program_stage(prog.program, SP_ZERO, total, zero, 0)
    prep_program_stage(prog.program, SP_SCATTER, total, key, zero, ranks, n, 1, start, seg)
    var qwords: List[Int] = [_int32_word(lo >> UInt64(32)), _int32_word(lo & UInt64(0xFFFFFFFF)),
                             _int32_word(hi >> UInt64(32)), _int32_word(hi & UInt64(0xFFFFFFFF))]
    var qw = prog.put_ints(qwords)
    var mode = method
    if policy == _NP_OMIT:
        mode |= ORDER_OMIT_NAN
    var qo = prog.work(2 * d)
    prep_program_stage(prog.program, SP_ORDER_QUANTILE, 2 * d, seg, n, start, d, qw, mode, qo)
    var sc: List[Float64] = [scale]
    var scw = prog.put_floats(sc)
    var out = prog.alloc(d)
    prep_program_stage(prog.program, SM_IQR, d, qo, d, scw, out)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    if policy == _NP_RAISE:
        for c in range(d):  # driver-loop: over the lines (the tested units, not samples)
            if _i32(ran.address(), start + 2 * c + 1) < n:
                raise Error("ValueError: The input contains nan values")
    unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=ran.address() + 4 * out), count=d)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- pearsonr and its confidence interval


def _pearson_p(r: D64, n: Int, alt: Int) -> D64:
    """SciPy's pearsonr p-value: r's tail under the beta distribution of a = b = n/2 - 1 on (-1, 1) (I_x(a, a) at
    x = (1 + r)/2, the complement y = (1 - r)/2 formed exactly from float32 r); 'two-sided' twice the survival of |r|.
    n == 2 answers 1 (SciPy's special case)."""
    if disnan(r):
        return D64_NAN
    if n == 2:
        return D64_ONE
    var ab = dsub(dmul(D64_HALF, dfrom_int(n)), D64_ONE)
    if alt == D_TAIL_LESS:
        return d_betainc(ab, ab, dmul(D64_HALF, dadd(D64_ONE, r)), dmul(D64_HALF, dsub(D64_ONE, r)))
    if alt == D_TAIL_GREATER:
        return d_betainc(ab, ab, dmul(D64_HALF, dsub(D64_ONE, r)), dmul(D64_HALF, dadd(D64_ONE, r)))
    var ar = dabs(r)
    return dmul(D64_TWO, d_betainc(ab, ab, dmul(D64_HALF, dsub(D64_ONE, ar)), dmul(D64_HALF, dadd(D64_ONE, ar))))


def _pearsonr(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.pearsonr(x, y, *, alternative='two-sided', method=None, axis=0): r of each pair of columns of x and y
    along axis by r_regression's Pearson body over the column means; NaN for a column holding a NaN or constant."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var xd = xa.dims.copy()
    var yd = ya.dims.copy()
    if fn_word_int(q, _Q_AXIS_FORM) == 0:
        # axis None: both raveled (sizes must match)
        if xa.count() != ya.count():
            raise Error("ValueError: `x` and `y` must be broadcastable.")
        xd = [xa.count()]
        yd = [ya.count()]
    elif not _same_dims(xd, yd):
        if not _broadcastable(xd, yd):
            raise Error("ValueError: `x` and `y` must be broadcastable.")
        _pair_shapes(xd, yd, "pearsonr")
    var v = _view(xd, q)
    var n = v.n
    if n < 2:
        raise Error("ValueError: `x` and `y` must have length at least 2.")
    var d = v.features()
    var shape = _reduced(xd, v, False)
    var names: List[String] = [String("statistic"), String("pvalue"), String("n")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var o_stat = fields.alloc(0, shape)
    var o_p = fields.alloc(1, shape)
    var o_n = fields.alloc(2, shape)
    if d == 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[_A_FIRST], a[_A_SECOND]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var w = 2 * d
    var z = prog.work(n * w)
    prep_program_stage(prog.program, SM_GATHER, n * d, xo, n, d, v.inner, z, w, 0, 1)
    prep_program_stage(prog.program, SM_GATHER, n * d, yo, n, d, v.inner, z, w, d, 1)
    var cs = _col_stats(prog, z, n, w)
    var pairs = List[Int](capacity=2 * d)
    for c in range(d):  # driver-loop: over the tested pairs (the table's words, once per call)
        pairs.append(c)
        pairs.append(d + c)
    var pw = prog.put_ints(pairs)
    var nb = _blocks(n)
    var part = prog.work(3 * nb * d)
    var rr = prog.alloc(d)
    prep_program_stage(prog.program, SM_PEARSON, nb * d, z, n, w, pw, cs, part, nb, d)
    prep_program_stage(prog.program, SM_PEARSON_FIN, d, part, nb, d, cs, w, n, pw, rr)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    var alt = _alt_word(q[_Q_ALT])

    def task(i: Int) {imm arena, imm rr, imm d, imm n, imm alt, imm o_stat, imm o_p, imm o_n}:
        for c in range(i * ST_TAIL_CHUNK, min(d, (i + 1) * ST_TAIL_CHUNK)):  # driver-loop: over one chunk of tests
            var r = dfrom_f32(_w32(arena, rr + c))
            if n == 2 and not disnan(r):
                # SciPy rounds r to exactly -1 or 1 for two observations
                r = D64_ONE if dgt(r, D64_ZERO) else (dneg(D64_ONE) if dlt(r, D64_ZERO) else r)
            _put(o_stat, c, r)
            _put(o_p, c, _pearson_p(r, n, alt))
            _put(o_n, c, dfrom_int(n))

    host_parallelize(task, st_tail_tasks(d))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


@always_inline
def _tanh(z: D64) -> D64:
    """tanh z = sign(z) (1 - e^{-2|z|}) / (1 + e^{-2|z|}): +-1 at an infinite z, no overflow."""
    if disnan(z):
        return D64_NAN
    var e = dexp(dneg(dmul(D64_TWO, dabs(z))))
    var t = ddiv(dsub(D64_ONE, e), dadd(D64_ONE, e))
    return dneg(t) if dlt(z, D64_ZERO) else t


def _ci_one(r: D64, n: D64, level: D64, alt: Int) -> Tuple[D64, D64]:
    """SciPy's `_pearsonr_fisher_ci`: atanh(r) +- h / sqrt(n - 3), h the normal quantile of the level (two-sided:
    1/2 + level/2), back through tanh; -1 and 1 when n <= 3."""
    if not dgt(n, dfrom_int(3)):
        return (dneg(D64_ONE), D64_ONE)
    var zr = dmul(D64_HALF, dlog(ddiv(dadd(D64_ONE, r), dsub(D64_ONE, r))))
    var se = dsqrt(ddiv(D64_ONE, dsub(n, dfrom_int(3))))
    if alt == D_TAIL_LESS:
        var h = sd_ndtri(level)
        return (dneg(D64_ONE), _tanh(dadd(zr, dmul(h, se))))
    if alt == D_TAIL_GREATER:
        var h = sd_ndtri(level)
        return (_tanh(dsub(zr, dmul(h, se))), D64_ONE)
    var h = sd_ndtri(dadd(D64_HALF, dmul(D64_HALF, level)))
    return (_tanh(dsub(zr, dmul(h, se))), _tanh(dadd(zr, dmul(h, se))))


def _pearsonr_ci(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """PearsonRResult.confidence_interval(confidence_level=0.95) as pearsonr_confidence_interval(statistic, n, ...): the
    Fisher-transformation interval of each r, in r's shape (fields `low`, `high`)."""
    var sa = fn_array(a, q, _A_FIRST, _Q_A_RANK, -1)
    var na = fn_array(a, q, _A_SECOND, _Q_B_RANK, -1)
    var dims = sa.dims.copy()
    if not _same_dims(dims, na.dims):
        raise Error("ValueError: confidence_interval: statistic and n must have one shape")
    var count = sa.count()
    var names: List[String] = [String("low"), String("high")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var o_lo = fields.alloc(0, dims)
    var o_hi = fields.alloc(1, dims)
    var level = dw(f[_F_LEVEL])
    var alt = _alt_word(q[_Q_ALT])
    var sp = a[_A_FIRST]
    var np = a[_A_SECOND]

    def task(i: Int) {imm sp, imm np, imm count, imm level, imm alt, imm o_lo, imm o_hi}:
        for k in range(i * ST_TAIL_CHUNK, min(count, (i + 1) * ST_TAIL_CHUNK)):  # driver-loop: over the intervals
            var r = dw(_F64P(unsafe_from_address=sp)[k])
            var nn = dw(_F64P(unsafe_from_address=np)[k])
            var both = _ci_one(r, nn, level, alt)
            _put(o_lo, k, both[0])
            _put(o_hi, k, both[1])

    host_parallelize(task, st_tail_tasks(count))
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- spearmanr


@fieldwise_init
struct _Vars(Copyable, Movable):
    """One spearmanr operand as variables: `k` variables of `n` observations, the view (outer, n, inner) that lays
    them as columns."""
    var k: Int
    var n: Int
    var outer: Int
    var inner: Int


def _spear_vars(dims: List[Int], form: Int, ax: Int) raises -> _Vars:
    """SciPy's spearmanr operand: axis None ravels it (one variable); axis 0 takes the columns of a 2-D array as the
    variables (a vector one variable), axis 1 its rows (numpy's vstack of a vector: one variable)."""
    var rank = len(dims)
    var total = _count(dims)
    if rank > 2:
        raise Error("ValueError: spearmanr only handles 1-D or 2-D arrays")
    if form == 0 or rank < 2:
        return _Vars(1, total, 1, 1)
    if ax == 0:
        return _Vars(dims[1], dims[0], 1, dims[1])
    return _Vars(dims[0], dims[1], dims[0], 1)


def _spear_one(arena: Int, cs: Int, sums: Int, pairs_at: Int, p: Int, n: Int, omit: Bool, alt: Int, rho_at: Int,
               pv_at: Int):
    """Pair p's rho = S_ab / sqrt(S_aa S_bb) (clipped to [-1, 1]; NaN for a constant variable) and its p-value, Student's
    tail of t = rho sqrt(dof / ((rho + 1)(1 - rho))) (the ratio clipped at 0) with dof = m - 2, m the pair's ranked
    rows; left NaN for a pair holding a NaN under 'propagate'."""
    var pr = FnIntPtr(unsafe_from_address=pairs_at)
    var ca = pr[2 * p]
    var cb = pr[2 * p + 1]
    var m = Int(_w32(arena, cs + ca))
    if not omit and (m < n or Int(_w32(arena, cs + cb)) < n):
        return
    var at = sums + 2 * SM_SP_OUT * p
    var sab = _two_word(_get64(arena, at), _get64(arena, at + 2))
    var saa = _two_word(_get64(arena, at + 4), _get64(arena, at + 6))
    var sbb = _two_word(_get64(arena, at + 8), _get64(arena, at + 10))
    var r = D64_NAN
    if dgt(saa, D64_ZERO) and dgt(sbb, D64_ZERO):
        r = ddiv(sab, dsqrt(dmul(saa, sbb)))
        if dgt(r, D64_ONE):
            r = D64_ONE
        elif dlt(r, dneg(D64_ONE)):
            r = dneg(D64_ONE)
    var dof = dfrom_int(m - 2)
    var pv = D64_NAN
    if not disnan(r):
        var ratio = ddiv(dof, dmul(dadd(r, D64_ONE), dsub(D64_ONE, r)))
        if dlt(ratio, D64_ZERO):
            ratio = D64_ZERO
        pv = d_student_p(dmul(r, dsqrt(ratio)), dof, alt)
    _D64P(unsafe_from_address=rho_at)[p] = r
    _D64P(unsafe_from_address=pv_at)[p] = pv


def _spearmanr(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.spearmanr(a, b=None, axis=0, nan_policy='propagate', alternative='two-sided'): the Pearson
    correlation of the average ranks (THE RANKDATA) of every pair of variables, from x_linear/spearman.mojo's exact
    doubled-rank sums (S_ab / sqrt(S_aa S_bb) once in float64), Student's t tail with n - 2 degrees of freedom. Two
    variables answer scalars, more a matrix. 'omit' ranks each pair on the rows where both are given (SciPy's
    mstats path)."""
    var form = fn_word_int(q, _Q_AXIS_FORM)
    var ax = fn_word_int(q, _Q_AXIS) if form != 0 else 0
    if form != 0 and (ax > 1 or ax < 0):
        raise Error("ValueError: spearmanr only handles 1-D or 2-D arrays, supplied axis argument " + String(ax)
            + ", please use only values 0, 1 or None for axis")
    var xa = _first_array(a, q)
    var va = _spear_vars(xa.dims, form, ax)
    var has_b = a[_A_SECOND] != 0
    var vb = _Vars(0, va.n, 1, 1)
    if has_b:
        var yb = _second_array(a, q)
        vb = _spear_vars(yb.dims, form, ax)
        if vb.n != va.n:
            var along = 1 if (form != 0 and ax == 1) else 0
            raise Error("ValueError: all the input array dimensions except for the concatenation axis must match "
                + "exactly, but along dimension " + String(along) + ", the array at index 0 has size "
                + String(va.n) + " and the array at index 1 has size " + String(vb.n))
    elif len(xa.dims) < 2 or form == 0:
        raise Error("ValueError: `spearmanr` needs at least 2 variables to compare")
    var k = va.k + vb.k
    var n = va.n
    var policy = q[_Q_NAN_POLICY]
    var alt = _alt_word(q[_Q_ALT])
    var names: List[String] = [String("statistic"), String("pvalue"), String("correlation")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar_shape = List[Int]()
    if n <= 1:
        # SciPy: an empty array or one observation answers NaN
        var o0 = fields.alloc(0, scalar_shape)
        var o1 = fields.alloc(1, scalar_shape)
        var o2 = fields.alloc(2, scalar_shape)
        _put(o0, 0, D64_NAN)
        _put(o1, 0, D64_NAN)
        _put(o2, 0, D64_NAN)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    if n > _SPEAR_MAX_OBS:
        raise Error("ValueError: spearmanr: at most " + String(_SPEAR_MAX_OBS) + " observations are ranked exactly"
            + " (twice a float32 average rank is an exact integer up to there), got " + String(n))
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[_A_FIRST]]
    var xo = enc_input(prog, xa.count(), 0)
    var z = xo
    if has_b or va.outer != 1:
        z = prog.work(n * k)
        prep_program_stage(prog.program, SM_GATHER, n * va.k, xo, n, va.k, va.inner, z, k, 0, 1)
        if has_b:
            owners.append(a[_A_SECOND])
            var yo = enc_input(prog, _second_array(a, q).count(), 1)
            prep_program_stage(prog.program, SM_GATHER, n * vb.k, yo, n, vb.k, vb.inner, z, k, va.k, 1)
    var omit = policy == _NP_OMIT
    # THE PAIRS: (i, j), i < j, of the k variables, i ascending then j
    var np_ = k * (k - 1) // 2
    var src = z
    var width = k
    var pairs = List[Int](capacity=2 * max(np_, 1))
    if omit:
        # each pair's two columns side by side, NaN where either is NaN (SciPy's mstats path, per pair)
        var zp = List[Int](capacity=2 * max(np_, 1))
        for i in range(k):  # driver-loop: over the variable pairs (the table's words, once per call)
            for j in range(i + 1, k):  # driver-loop: over the second variable of each pair
                zp.append(i)
                zp.append(j)
        var zpw = prog.put_ints(zp)
        width = 2 * np_
        src = prog.work(n * width)
        prep_program_stage(prog.program, SM_PAIRMASK, n * np_, z, n, k, zpw, src, np_)
        for p in range(np_):  # driver-loop: over the pairs
            pairs.append(2 * p)
            pairs.append(2 * p + 1)
    else:
        for i in range(k):  # driver-loop: over the variable pairs
            for j in range(i + 1, k):  # driver-loop: over the second variable of each pair
                pairs.append(i)
                pairs.append(j)
    var cs = _col_stats(prog, src, n, width)
    var plan = rankdata_stages(prog, src, n, width, True, SP_RD_AVERAGE, RD_OMIT if omit else RD_PROPAGATE)
    var pw = prog.put_ints(pairs)
    var nb = _blocks(n)
    var part = prog.work(2 * SM_SP_REC * nb * max(np_, 1))
    var sums = prog.alloc(2 * SM_SP_OUT * max(np_, 1))
    if np_ > 0:
        prep_program_stage(prog.program, SM_SPEAR, nb * np_, plan.out, n, width, pw, cs, part, nb, np_)
        prep_program_stage(prog.program, SM_SPEAR_FIN, np_, part, nb, np_, sums)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if policy == _NP_RAISE:
        _refuse_nan_counts(arena, cs, width, n)
    # rho and its p-value per pair (float64 words)
    var rho = List[UInt64](length=max(np_, 1), fill=D64_NAN)
    var pv = List[UInt64](length=max(np_, 1), fill=D64_NAN)
    var any_nan_var = False
    if not omit:
        for c in range(k):  # driver-loop: over the variables
            if Int(_w32(arena, cs + c)) < n:
                any_nan_var = True
    if omit:
        for p in range(np_):  # driver-loop: over the pairs (a count compare each: SciPy's refusal before any answer)
            if Int(_w32(arena, cs + pairs[2 * p])) - 2 < 0:
                raise Error("ValueError: The input must have at least 3 entries!")
    var pairs_at = Int(pairs.unsafe_ptr())
    var rho_at = Int(rho.unsafe_ptr())
    var pv_at = Int(pv.unsafe_ptr())

    def task(i: Int) {imm arena, imm cs, imm sums, imm pairs_at, imm rho_at, imm pv_at, imm np_, imm n, imm omit,
                      imm alt}:
        for p in range(i * ST_TAIL_CHUNK, min(np_, (i + 1) * ST_TAIL_CHUNK)):  # driver-loop: over one chunk of pairs
            _spear_one(arena, cs, sums, pairs_at, p, n, omit, alt, rho_at, pv_at)

    host_parallelize(task, st_tail_tasks(np_))
    _ = len(pairs)  # read by the tasks
    if k <= 2:
        var o0 = fields.alloc(0, scalar_shape)
        var o1 = fields.alloc(1, scalar_shape)
        var o2 = fields.alloc(2, scalar_shape)
        var r0 = rho[0] if np_ > 0 else D64_ONE
        var p0 = pv[0] if np_ > 0 else D64_ZERO
        if any_nan_var:
            r0 = D64_NAN
            p0 = D64_NAN
        _put(o0, 0, r0)
        _put(o1, 0, p0)
        _put(o2, 0, r0)
    else:
        var mshape: List[Int] = [k, k]
        var o0 = fields.alloc(0, mshape)
        var o1 = fields.alloc(1, mshape)
        var o2 = fields.alloc(2, mshape)
        for i in range(k):  # driver-loop: over the matrix's diagonal (variables)
            _put(o0, i * k + i, D64_ONE)
            _put(o1, i * k + i, D64_ZERO)
            _put(o2, i * k + i, D64_ONE)
            if not omit and Int(_w32(arena, cs + i)) < n:
                _put(o0, i * k + i, D64_NAN)
                _put(o1, i * k + i, D64_NAN)
                _put(o2, i * k + i, D64_NAN)
        var p = 0
        for i in range(k):  # driver-loop: over the variable pairs
            for j in range(i + 1, k):  # driver-loop: over the second variable of each pair
                _put(o0, i * k + j, rho[p])
                _put(o0, j * k + i, rho[p])
                _put(o1, i * k + j, pv[p])
                _put(o1, j * k + i, pv[p])
                _put(o2, i * k + j, rho[p])
                _put(o2, j * k + i, rho[p])
                p += 1
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- kendalltau


def _factorial(n: Int) -> D64:
    """n! as the double of the running product (exact through 18!)."""
    var f = D64_ONE
    for i in range(2, n + 1):  # small-loop(the factors of n!)
        f = dmul(f, dfrom_int(i))
    return f


def _kendall_p_exact(n: Int, c_in: Int, alt: Int) -> D64:
    """SciPy's mstats `_kendall_p_exact(n, c, alternative)`: the exact p-value of c concordant pairs among n untied
    values (Kendall's recursion over the counts of inversions, the left tail, then the alternative's side), in float64
    words: the counts summed in numpy's order of its cumulative sums."""
    var tot = n * (n - 1) // 2
    var in_right = c_in >= tot - c_in
    var greater = alt == D_TAIL_GREATER
    var c = min(c_in, tot - c_in)
    var prob = D64_ONE
    var mass = D64_ONE
    if n == 1:
        prob = D64_ONE
        mass = D64_ONE
    elif n == 2:
        prob = D64_ONE
        mass = D64_HALF
    elif c == 0:
        prob = ddiv(D64_TWO, _factorial(n)) if n < 171 else D64_ZERO
        mass = dmul(D64_HALF, prob)
    elif c == 1:
        prob = ddiv(D64_TWO, _factorial(n - 1)) if n < 172 else D64_ZERO
        mass = ddiv(dfrom_int(n - 1), _factorial(n))
    elif 4 * c == n * (n - 1) and alt != D_TAIL_LESS and alt != D_TAIL_GREATER:
        prob = D64_ONE
    else:
        var counts = List[UInt64](length=c + 1, fill=D64_ZERO)
        counts[0] = D64_ONE
        counts[1] = D64_ONE
        var big = n >= 171
        for j in range(3, n + 1):  # driver-loop: over Kendall's recursion steps (n, a parameter, not data)
            var acc = D64_ZERO
            for i in range(c + 1):  # driver-loop: over the inversion counts (the cumulative sum)
                acc = dadd(acc, counts[i])
                counts[i] = ddiv(acc, dfrom_int(j)) if big else acc
            if j <= c:
                var i = c
                while i >= j:  # driver-loop: over the counts past j (descending: the subtrahend unchanged)
                    counts[i] = dsub(counts[i], counts[i - j])
                    i -= 1
        var s = D64_ZERO
        for i in range(c + 1):  # driver-loop: over the inversion counts
            s = dadd(s, counts[i])
        if big:
            prob = s
            mass = dmul(D64_HALF, counts[c])
        else:
            var fact = _factorial(n)
            prob = ddiv(dmul(D64_TWO, s), fact)
            mass = ddiv(counts[c], fact)
    if alt == D_TAIL_LESS or alt == D_TAIL_GREATER:
        if in_right == greater:
            prob = dmul(D64_HALF, prob)
        else:
            prob = dadd(dsub(D64_ONE, dmul(D64_HALF, prob)), mass)
    if dlt(prob, D64_ZERO):
        prob = D64_ZERO
    if dgt(prob, D64_ONE):
        prob = D64_ONE
    return prob


def _kendall_one(arena: Int, rec: Int, c: Int, omit: Bool, method: Int, variant: Int, alt: Int,
                 o_stat: Int, o_p: Int, o_corr: Int):
    """Feature c's tau and p-value from its folded pair classes (SciPy's `_kendalltau` after its sorts, the same
    integers); the caller refused method='exact' with ties first."""
    var at = rec + 2 * SM_KT_REC * c
    var size = _get64(arena, at)
    var nans = _get64(arena, at + 2)
    var dis = _get64(arena, at + 4)
    var xt = _get64(arena, at + 6)
    var yt = _get64(arena, at + 8)
    var nt = _get64(arena, at + 10)
    var x0 = _get64(arena, at + 12)
    var x1 = _get64(arena, at + 14)
    var y0 = _get64(arena, at + 16)
    var y1 = _get64(arena, at + 18)
    var xd = _get64(arena, at + 20)
    var yd = _get64(arena, at + 22)
    var tot = size * (size - 1) // 2
    if (nans > 0 and not omit) or size <= 1 or xt == tot or yt == tot:
        _put(o_stat, c, D64_NAN)
        _put(o_p, c, D64_NAN)
        _put(o_corr, c, D64_NAN)
        return
    var cmd = tot - xt - yt + nt - 2 * dis
    var tau = D64_NAN
    if variant == 0:
        tau = ddiv(ddiv(dfrom_int(cmd), dsqrt(dfrom_int(tot - xt))), dsqrt(dfrom_int(tot - yt)))
    else:
        var mc = min(xd, yd)
        var den = ddiv(dmul(dfrom_int(size * size), dfrom_int(mc - 1)), dfrom_int(mc))
        tau = ddiv(dmul(D64_TWO, dfrom_int(cmd)), den)
    if dgt(tau, D64_ONE):
        tau = D64_ONE
    if dlt(tau, dneg(D64_ONE)):
        tau = dneg(D64_ONE)
    var exact = method == _KT_EXACT
    if method != _KT_EXACT and method != _KT_ASYMPTOTIC:
        exact = xt == 0 and yt == 0 and (size <= 33 or min(dis, tot - dis) <= 1)
    var p = D64_NAN
    if exact:
        p = _kendall_p_exact(size, tot - dis, alt)
    else:
        var nn = dfrom_int(size)
        var m = dmul(nn, dsub(nn, D64_ONE))
        var head = ddiv(dsub(dsub(dmul(m, dadd(dmul(D64_TWO, nn), dfrom_int(5))), dfrom_int(x1)), dfrom_int(y1)),
                        dfrom_int(18))
        var mid = ddiv(dmul(D64_TWO, dmul(dfrom_int(xt), dfrom_int(yt))), m)
        var tail = ddiv(dmul(dfrom_int(x0), dfrom_int(y0)), dmul(dmul(dfrom_int(9), m), dsub(nn, D64_TWO)))
        var var_ = dadd(dadd(head, mid), tail)
        p = d_normal_p(ddiv(dfrom_int(cmd), dsqrt(var_)), alt)
    _put(o_stat, c, tau)
    _put(o_p, c, p)
    _put(o_corr, c, tau)


def _kendalltau(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.kendalltau(x, y, *, nan_policy='propagate', method='auto', variant='b', alternative='two-sided',
    axis=None, keepdims=False): tau-b or tau-c of each slice pair from its pair classes (x_prep/stats_measures.mojo
    SM_KT_PAIR, exact integers), the exact null for untied samples (SciPy's 'auto' rule) or the normal approximation."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var xd = xa.dims.copy()
    var yd = ya.dims.copy()
    var v = _View(1, xa.count(), 1, -1)
    if fn_word_int(q, _Q_AXIS_FORM) == 0:
        if xa.count() != ya.count():
            raise Error("ValueError: Array shapes are incompatible for broadcasting.")
    else:
        _pair_shapes(xd, yd, "kendalltau")
        v = _view(xd, q)
    var n = v.n
    var d = v.features()
    if n > _KT_MAX_N:
        raise Error("ValueError: kendalltau: at most " + String(_KT_MAX_N) + " paired values a test are counted"
            + " exactly, got " + String(n))
    var policy = q[_Q_NAN_POLICY]
    var shape = _reduced(xd, v, q[_Q_KEEPDIMS] != 0)
    var names: List[String] = [String("statistic"), String("pvalue"), String("correlation")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var o_stat = fields.alloc(0, shape)
    var o_p = fields.alloc(1, shape)
    var o_corr = fields.alloc(2, shape)
    if d == 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    if n == 0:
        for c in range(d):  # driver-loop: over the answer's words (empty slices: SciPy's NaN)
            _put(o_stat, c, D64_NAN)
            _put(o_p, c, D64_NAN)
            _put(o_corr, c, D64_NAN)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[_A_FIRST], a[_A_SECOND]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var rec = prog.work(2 * SM_KT_REC * d * n)
    prep_program_stage(prog.program, SM_KT_PAIR, d * n, xo, yo, n, v.inner, rec)
    var folded = _i64_tree(prog, rec, n, d, SM_KT_REC)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if policy == _NP_RAISE:
        for c in range(d):  # driver-loop: over the tests (not samples)
            if _get64(arena, folded + 2 * SM_KT_REC * c + 2) > 0:
                raise Error("ValueError: The input contains nan values")
    var omit = policy == _NP_OMIT
    var method = q[_Q_KT_METHOD]
    var variant = q[_Q_KT_VARIANT]
    var alt = _alt_word(q[_Q_ALT])
    if method == _KT_EXACT:
        for c in range(d):  # driver-loop: over the tests (two words each: SciPy's refusal before any answer)
            var at = folded + 2 * SM_KT_REC * c
            if _get64(arena, at + 6) != 0 or _get64(arena, at + 8) != 0:
                raise Error("ValueError: Ties found; exact method cannot be used.")

    def task(i: Int) {imm arena, imm folded, imm d, imm omit, imm method, imm variant, imm alt, imm o_stat, imm o_p,
                      imm o_corr}:
        for c in range(i * ST_TAIL_CHUNK, min(d, (i + 1) * ST_TAIL_CHUNK)):  # driver-loop: over one chunk of tests
            _kendall_one(arena, folded, c, omit, method, variant, alt, o_stat, o_p, o_corr)

    host_parallelize(task, st_tail_tasks(d))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- f_oneway


comptime _LIST_WORDS = 4


def _f_oneway(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.f_oneway(*samples, axis=0, equal_var=True, nan_policy='propagate', keepdims=False): the one-way ANOVA
    (f_classif's body over the k samples' blocked column statistics) or Welch's, the F tail by core/tails_d64.mojo."""
    var table = a[_A_FIRST]
    var k = Int(_I64P(unsafe_from_address=table)[0]) if table != 0 else 0
    if k < 2:
        raise Error("TypeError: At least two samples are required; got " + String(k) + ".")
    var policy = q[_Q_NAN_POLICY]
    var form = fn_word_int(q, _Q_AXIS_FORM)
    var views = List[_View]()
    var addrs = List[Int]()
    var counts = List[Int]()
    var dims0 = List[Int]()
    for j in range(k):  # driver-loop: over the samples (the call's arrays)
        var w = _I64P(unsafe_from_address=table) + 1 + j * _LIST_WORDS
        if Int(w[2]) != FN_F32:
            raise Error("RuntimeError: stats measures entry: a sample is not float32 (the call casts it)")
        var block = _I64P(unsafe_from_address=Int(w[3]))
        var rank = Int(block[0])
        var dims = List[Int]()
        for kk in range(rank):  # small-loop(the sample's axes: at most 8)
            dims.append(Int(block[1 + kk]))
        var v = _view(dims, q)
        if form != 0:
            if j == 0:
                dims0 = dims.copy()
            elif len(dims) != len(dims0):
                raise Error("ValueError: Array shapes are incompatible for broadcasting.")
            else:
                for kk in range(len(dims)):  # small-loop(the axes)
                    if kk != v.axis and dims[kk] != dims0[kk]:
                        raise Error("ValueError: Array shapes are incompatible for broadcasting.")
        views.append(v.copy())
        addrs.append(Int(w[0]))
        counts.append(_count(dims))
        if j == 0:
            dims0 = dims.copy()
    var d = views[0].features()
    var shape = _reduced(dims0, views[0], q[_Q_KEEPDIMS] != 0)
    var names: List[String] = [String("statistic"), String("pvalue")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var o_stat = fields.alloc(0, shape)
    var o_p = fields.alloc(1, shape)
    if d == 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var cs = prog.alloc(k * SM_CS_ROWS * d)
    var tab = List[Int](capacity=3 * k)
    for j in range(k):  # driver-loop: over the samples (one block-statistics pass each)
        owners.append(addrs[j])
        var nj = views[j].n
        var xo = enc_input(prog, counts[j], j)
        var z = _columns(prog, xo, views[j])
        var nb = _blocks(nj)
        var csj = cs + j * SM_CS_ROWS * d
        var part = prog.work(5 * nb * d)
        # the sum-of-squares partials are host words: the ANOVA unit finds them through the table (no scratch offset)
        var ss = prog.alloc(nb * d)
        prep_program_stage(prog.program, ENC_OP_COLB_PART, nb * d, z, nj, d, part, nb)
        prep_program_stage(prog.program, ENC_OP_COLB_FOLD, d, part, nb, d, csj)
        prep_program_stage(prog.program, ENC_OP_COLB_SS, nb * d, z, nj, d, csj, ss, nb)
        tab.append(ss)
        tab.append(nb)
        tab.append(nj)
    var tw = prog.put_ints(tab)
    var res = prog.alloc(3 * d)
    # the classic or Welch's formula is the stage's op word (a compile-time choice in the unit)
    var anova_kind = SM_ANOVA if q[_Q_EQUAL_VAR] != 0 else SM_ANOVA_WELCH
    prep_program_stage(prog.program, anova_kind, d, cs, k, d, tw, 0, 1 if policy == _NP_OMIT else 0, res)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if policy == _NP_RAISE:
        for j in range(k):  # driver-loop: over the samples
            _refuse_nan_counts(arena, cs + j * SM_CS_ROWS * d, d, views[j].n)

    def task(i: Int) {imm arena, imm res, imm d, imm o_stat, imm o_p}:
        for c in range(i * ST_TAIL_CHUNK, min(d, (i + 1) * ST_TAIL_CHUNK)):  # driver-loop: over one chunk of features
            var fv = dfrom_f32(_w32(arena, res + c))
            var dfn = dfrom_f32(_w32(arena, res + d + c))
            var dfd = dfrom_f32(_w32(arena, res + 2 * d + c))
            _put(o_stat, c, fv)
            _put(o_p, c, D64_NAN if disnan(fv) else d_fdtrc(dfn, dfd, fv))

    host_parallelize(task, st_tail_tasks(d))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- chi2_contingency


#: lambda_'s names (SciPy's _power_div_lambda_names, in its order): their powers
def _lambda_of(code: Int) -> Float64:
    if code == 0:
        return 1.0
    if code == 1:
        return 0.0
    if code == 2:
        return -0.5
    if code == 3:
        return -1.0
    if code == 4:
        return -2.0
    return 2.0 / 3.0


def _zero_position(arena: Int, marg: Int, dims: List[Int]) -> String:
    """The first cell (C order) whose expected count is 0, as SciPy prints `zeropos` (numpy 2's np.int64 items): every
    margin is positive except some; the cell of all-zero indexes when an axis's first margin is 0, else the last axis
    holding a zero margin at its first such index (the other indexes 0). Empty when no margin is 0."""
    var r = len(dims)
    var off = 0
    var last = -1
    var at = 0
    var first_zero = False
    for k in range(r):  # driver-loop: over the table's axes (its structure)
        for i in range(dims[k]):  # driver-loop: over the axis's categories (the table's structure)
            if _w32(arena, marg + off + i) == Float32(0):
                if i == 0:
                    first_zero = True
                last = k
                at = i
                break
        off += dims[k]
    if last < 0:
        return String("")
    var s = String("(")
    for k in range(r):  # small-loop(the axes)
        if k > 0:
            s += ", "
        var idx = 0
        if not first_zero and k == last:
            idx = at
        s += "np.int64(" + String(idx) + ")"
    if r == 1:
        s += ","
    return s + ")"


def _chi2_contingency(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.chi2_contingency(observed, correction=True, lambda_=None, *, method=None): the expected counts of
    independence (the product of the margins over the total to the power ndim - 1), Yates' correction for one degree of
    freedom, the power-divergence statistic of lambda_ (chi2's cell for Pearson's), the chi-square tail."""
    var oa = _first_array(a, q)
    var dims = oa.dims.copy()
    if len(dims) == 0:
        dims.append(1)
    var size = oa.count()
    if size == 0:
        raise Error("ValueError: No data; `observed` has size 0.")
    var r = len(dims)
    var sum_shape = 0
    for k in range(r):  # small-loop(the table's axes)
        sum_shape += dims[k]
    var dof = size - sum_shape + r - 1
    var lam = 1.0
    var lf = q[_Q_LAMBDA_FORM]
    if lf == 1:
        lam = f[_F_LAMBDA]
    elif lf == 2:
        lam = _lambda_of(q[_Q_LAMBDA_CODE])
    var kind = SM_CT_POW
    if lam == 1.0:
        kind = SM_CT_PEARSON
    elif lam == 0.0:
        kind = SM_CT_LOG
    elif lam == -1.0:
        kind = SM_CT_MODLOG
    var yates = dof == 1 and q[_Q_CORRECTION] != 0
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[_A_FIRST]]
    var xo = enc_input(prog, size, 0)
    var desc = List[Int](capacity=2 * r)
    for k in range(r):  # small-loop(the table's axes)
        desc.append(dims[k])
    var off = 0
    for k in range(r):  # small-loop(the table's axes)
        desc.append(off)
        off += dims[k]
    var dw_ = prog.put_ints(desc)
    var marg = prog.alloc(sum_shape)
    var neg = prog.work(dims[0])
    prep_program_stage(prog.program, SM_CT_MARGIN, sum_shape, xo, r, dw_, marg, neg)
    var totw = _fsum_tree(prog, marg, dims[0])
    var negw = _fsum_tree(prog, neg, dims[0])
    var lw = List[Float64]()
    lw.append(lam)
    var lamw = prog.put_floats(lw)
    var ex = prog.alloc(size)
    var term = prog.work(size)
    prep_program_stage(prog.program, kind, size, xo, r, dw_, marg, totw, ex, term, 1 if yates else 0, lamw)
    var statw = _fsum_tree(prog, term, size)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if _w32(arena, negw) > Float32(0):
        raise Error("ValueError: All values in `observed` must be nonnegative.")
    var total = _w32(arena, totw)
    if total == total and (total != Float32(0) or r == 1):
        var pos = _zero_position(arena, marg, dims)
        if pos.byte_length() > 0:
            raise Error("ValueError: The internally computed table of expected frequencies has a zero element at "
                + pos + ".")
    var names: List[String] = [String("statistic"), String("pvalue"), String("dof"), String("expected_freq")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_I64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar_shape = List[Int]()
    var o_stat = fields.alloc(0, scalar_shape)
    var o_p = fields.alloc(1, scalar_shape)
    var o_dof = fields.alloc(2, scalar_shape)
    var o_ex = fields.alloc(3, oa.dims)
    _I64P(unsafe_from_address=o_dof)[0] = Int64(dof)
    if dof == 0:
        _put(o_stat, 0, D64_ZERO)
        _put(o_p, 0, D64_ONE)
    else:
        var stat = dfrom_f32(_w32(arena, statw))
        _put(o_stat, 0, stat)
        _put(o_p, 0, d_chdtrc(dfrom_int(dof), stat))

    def task(i: Int) {imm arena, imm ex, imm size, imm o_ex}:
        for c in range(i * ST_TAIL_CHUNK, min(size, (i + 1) * ST_TAIL_CHUNK)):  # driver-loop: over one chunk of cells
            _put(o_ex, c, dfrom_f32(_w32(arena, ex + c)))

    host_parallelize(task, st_tail_tasks(size))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


# ---------------------------------------------------------------- the entry


def stats_measures_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.measures.v1" (module note): one program on this library's x_prep transport, the
    float64 finishing on the host."""
    try:
        if (na != SM_FN_ADDRESSES or np != SM_FN_INTS or nf != SM_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats measures entry: the request layout differs")
        if operation < 0 or operation >= SM_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown stats measures function " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        if operation == SM_FN_PEARSONR:
            _pearsonr(a, q, result)
        elif operation == SM_FN_SPEARMANR:
            _spearmanr(a, q, result)
        elif operation == SM_FN_KENDALLTAU:
            _kendalltau(a, q, result)
        elif operation == SM_FN_F_ONEWAY:
            _f_oneway(a, q, result)
        elif operation == SM_FN_CHI2_CONTINGENCY:
            _chi2_contingency(a, q, f, result)
        elif operation == SM_FN_DESCRIBE:
            _describe(a, q, f, result)
        elif operation == SM_FN_SEM:
            _sem(a, q, f, result)
        elif operation == SM_FN_IQR:
            _iqr(a, q, f, result)
        elif operation == SM_FN_ZSCORE:
            _zscore(a, q, f, result)
        else:
            _pearsonr_ci(a, q, f, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
