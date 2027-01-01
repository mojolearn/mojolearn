# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE PUBLIC STATISTICS MEASURES (lane w530-t14, 2026-12-22; task T14 of the expose list; audit
w530-t14a): SciPy 1.18's `scipy.stats.pearsonr`, `spearmanr`, `kendalltau`, `f_oneway`, `chi2_contingency`, `describe`,
`sem`, `iqr` and `zscore`, and `PearsonRResult.confidence_interval` as `pearsonr_confidence_interval` (the form of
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
spearman.mojo); `rankdata`'s ranks (THE RANK and THE RANKDATA's counts) are spearmanr's and kendalltau's; numpy's
quantile family's order statistics and gather (lane w530-t20, x_prep/order_quantile.mojo) are iqr's and every
operand's. Every one of those callers does the same work as before (the bodies were named, not changed).

THE OPERATIONS: 0 pearsonr, 1 spearmanr, 2 kendalltau, 3 f_oneway, 4 chi2_contingency, 5 describe, 6 sem, 7 iqr,
8 zscore, 9 pearsonr_confidence_interval.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SM_FN_ADDRESSES): 0 the first array (x, a, observed; f_oneway's ARRAY LIST table of samples: its count,
    then per sample its address, its cols, its dtype and the address of its 9-word shape block; the confidence
    interval's statistic), 1 the second array (y, b; 0 when not given; the confidence interval's n), 2 iqr's rng (two
    float64 numbers), or pearsonr_confidence_interval's data, a table of samples as f_oneway's (0: not given), 3 axis's sequence (float64 elements; 0 unless axis is a tuple)
  ints (SM_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 the second's rank, 10 .. 17 its extents, 18 axis's
    form (0 None; 3 a sequence; otherwise an int at 19: 1 from the int-only functions' none flag, 2 from the
    tuple-axis functions' words), 19 axis, 20 alternative (0 'two-sided', 1 'less', 2 'greater'), 21 nan_policy (0
    'propagate', 1 'omit', 2 'raise'), 22 kendalltau's method (0 'auto', 1 'asymptotic', 2 'exact'), 23 its variant (0
    'b', 1 'c'; describe: equal values have the moments 0), 24 describe's bias, 25 keepdims, 26 f_oneway's equal_var, 27 chi2_contingency's correction, 28 lambda_'s
    form (0 None, 1 a number, 2 a name), 29 lambda_'s name code, 30 iqr's interpolation (x_prep/order_quantile.mojo
    ORDER_*; from ORDER_METHODS on SciPy's own, x_prep/stats_nulls.mojo SNQ_DAVIS .. SNQ_NEAREST), 31 iqr's scale form
    (1 a number, 2 'normal'), 32 axis's sequence count, 33 pearsonr's and chi2_contingency's resampling method, and the interval's BootstrapMethod, a handle (0: None),
    34 and 35 the dtype words of the two arrays (x_prep/stats_lent.mojo: an array on the device is read there and the answers stay there)
  floats (SM_FN_FLOATS): 0 lambda_ (a number), 1 confidence_level, 2 iqr's scale (a number), 3 ddof
THE RESULT: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult), the fields of SciPy's result object in its
order (describe's minmax as one (2, ...) field: row 0 the minimum, row 1 the maximum, so `mn, mx = res.minmax`
unpacks as SciPy's tuple does; zscore's, sem's and iqr's plain arrays as the field "result").

AXES AND BROADCASTING (SciPy's `_axis_nan_policy` decorator and pearsonr's own rules): sem, iqr, f_oneway and kendalltau
take an int, a tuple of ints or None; describe, zscore and pearsonr an int or None; spearmanr 0, 1 or None. The reduced
axes of each operand are gathered (x_prep/order_quantile.mojo SP_ORDER_GATHER: up to 8 planned axes read through any
strides) into the column matrix Z (the reduced axes first: n rows of d words) or into lines (the kept axes first: d
lines of n), and only when the input is not already laid out so. A broadcast axis is read with stride 0: pearsonr and
kendalltau broadcast x and y (pearsonr not along axis), f_oneway its samples apart from the reduced axes.

THE FP32 DIFFERENCE (the docstrings state it): the data are cast once to float32 and every sum over them is a float32
fold in one fixed order (blocks of XB rows ascending, then the blocks ascending; a contingency table's statistic a
fixed tree of 64-word groups), the same words on the CPU and on every GPU vendor; SciPy computes in float64. The
p-values, the moments' finishing (variance with ddof, skewness, kurtosis, the standard error), the Spearman and
Kendall coefficients (from exact integer sums) and the confidence interval are formed in float64 by units of the same
program (x_prep/stats_measures.mojo SM_FIN_*, SM_KT_FIN: lane t2's one tail body over binary64 words, every product
pinned), one unit per test on the device or the host's cores: no host loop over a downloaded buffer (AGENTS.md "The
GPU path"). This entry copies the answer regions into the result fields and reads one summed flag word per refusal.

CARE: everything here runs once per call (the axes, the gather descriptors, one x_prep program of a handful of
stages on this library's x_prep transport, the copies of the answers); the work is the program's units, split over
the host's cores or the device's threads. No state: a second binary compiling this file holds nothing.
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import FnResult, FnArray, field_i64, fn_array, fn_lent, fn_numbers, FN_F32, FN_F64, FN_I64, FnIntPtr, FnF64Ptr
from core.fn_f5_shared import f5_floats, f5_singles
from core.fn_words import fn_word_int
# audit w656a: pearsonr's ConstantInputWarning category
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_CONSTANT_INPUT, MEMBER_NOTICE_CATEGORY_NEAR_CONSTANT_INPUT
from core.env_switches import xprep_r3
from core.d64_words import D64, D64_HALF, D64_ZERO, D64_ONE, dadd, dfrom_int, dgt, disnan, dlt, dmul, dsqrt, dv
from core.special_d64 import sd_ndtri
from core.tails_d64 import D_TAIL_GREATER, D_TAIL_LESS
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_PHI
from core.msel_split_words import StBootstrap, StResample
from core.seam_split import seam_split_bootstrap_of_handle, seam_split_resample_of_handle
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA
# lane w816: pearsonr's bootstrap interval, resampled by the resample table's own operation
from resample.seam_pearson_ci import seam_pearson_bootstrap_intervals
from x_prep.stats_nulls import (
    SN_CELLS, SN_DAVIS, SN_DAVIS_FIN, SN_QUANTILE, SN_VALID, SNN_CHI2, SNQ_DAVIS, SNQ_NEAREST,
)
from x_prep.stats_nulls_run import Law, NullOf, observed, permuted_tail, resampled_correlation, sorted_lines64, widened
from x_prep.stats_ranks import SR_NARROW
from x_prep.stats_summary import SU_BLOCK
from core.soft_f64 import sf64_div
from x_prep.prep_encode_prog_run import (
    EncProgram, enc_input, enc_col_stats, ENC_OP_COLB_PART, ENC_OP_COLB_FOLD, ENC_OP_COLB_SS,
)
from x_prep.preprocessing_program import prep_program_stage
from x_prep.fn_prog_run import FnProgRun, fn_prog_run, fn_select_plan
from core.device_lent import is_lent_word, lent_address
from x_prep.stats_lent import StatsLent
from x_prep.prep_scprep_run import sp_rank_pairs_stages, sp_sorted_pairs
from x_prep.sc_prep import SP_GROUP_START, SP_ZERO, SP_SCATTER, SP_ORDER_QUANTILE, SP_ORDER_GATHER
from x_prep.order_quantile import ORDER_METHODS, ORDER_OMIT_NAN
from x_prep.axis_plan import (
    _Plan, _aligned, _axes_named, _axes_reduced, _broadcast, _count, _desc, _plan_of,
)
from x_prep.blocked import XB
from x_prep.stats_measures import (
    SM_PEARSON, SM_PEARSON_FIN, SM_RANK2, SM_SPEAR, SM_SPEAR_FIN, SM_M34, SM_M34_FIN, SM_ZSCALE, SM_ZSCORE, SM_ANOVA,
    SM_ANOVA_WELCH, SM_CT_MARGIN, SM_CT_PEARSON, SM_CT_LOG, SM_CT_MODLOG, SM_CT_POW, SM_FSUM, SM_I64_FOLD, SM_IQR,
    SM_PAIRMASK, SM_KT_MASK, SM_KT_KEYS, SM_KT_BASE2, SM_KT_MERGE2, SM_KT_JOINT, SM_KT_BASE1, SM_KT_MERGE1, SM_KT_FIN,
    SM_FIN_PEARSON, SM_FIN_SPEAR, SM_SPEAR_MATRIX, SM_FIN_F, SM_FIN_CHI2, SM_FIN_DESCRIBE, SM_FIN_SEM, SM_WIDEN,
    SM_FIN_CI, SM_FLAG, SM_CS_MEAN, SM_CS_ROWS, SM_SP_REC, SM_KT_KREC, KT_C, SM_FLAG_FLOAT_BELOW, SM_FLAG_INT_BELOW,
    SM_FLAG_ZERO, SM_KT_OMIT, SM_KT_EXACT, SM_KT_ASYMPTOTIC, SM_KT_VARIANT_C,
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
comptime SM_FN_INTS = 36
comptime SM_FN_FLOATS = 4

comptime _A_FIRST = 0
comptime _A_SECOND = 1
comptime _A_RNG = 2
#: (lane w816) pearsonr_confidence_interval's data: the sample list (x, y); 0: not given
comptime _A_PAIR = 2
comptime _A_AXES = 3
comptime _Q_A_RANK = 0
comptime _Q_B_RANK = 9
comptime _Q_AXIS_FORM = 18
comptime _Q_AXIS = 19
comptime _Q_ALT = 20
comptime _Q_NAN_POLICY = 21
comptime _Q_KT_METHOD = 22
comptime _Q_KT_VARIANT = 23
#: describe's: 1 from x_prep/stats_masked_entry.mojo (equal values have the moments 0); 0 in stats.describe's request
comptime _Q_LEVEL = 23
comptime _Q_BIAS = 24
comptime _Q_KEEPDIMS = 25
comptime _Q_EQUAL_VAR = 26
comptime _Q_CORRECTION = 27
comptime _Q_LAMBDA_FORM = 28
comptime _Q_LAMBDA_CODE = 29
comptime _Q_INTERPOLATION = 30
comptime _Q_SCALE_FORM = 31
comptime _Q_AXES_COUNT = 32
#: (lane w810) pearsonr's and chi2_contingency's `method`: a PermutationMethod's or MonteCarloMethod's handle, 0 for None
comptime _Q_RESAMPLE = 33
#: (lane w1280) the two arrays' dtype words (core/device_write.mojo DEVICE_ARRAY_BIT: lent on the device)
comptime _Q_A_DTYPE = 34
comptime _Q_B_DTYPE = 35
comptime _F_LAMBDA = 0
comptime _F_LEVEL = 1
comptime _F_SCALE = 2
comptime _F_DDOF = 3

#: axis's form word: None, and a tuple of ints (every other value is one int at _Q_AXIS)
comptime _AXIS_NONE = 0
comptime _AXIS_SEQ = 3

comptime _NP_OMIT = 1
comptime _NP_RAISE = 2
comptime _KT_ASYMPTOTIC = 1
comptime _KT_EXACT = 2

#: records an int64 fold or a sum tree takes per group (a shape-only tree)
comptime _FOLD_W = 64
#: the int32 position words of the ranks and of Kendall's merge sort: the true limit of the exact integer forms
comptime _MAX_LINE = 2147483647
#: kendalltau's exact null: the most float64 workspace words it may hold for all tests together (2^28 words, 1 GiB)
comptime _KT_WS_MAX = 268435456
#: scipy.stats.iqr's scale 'normal': 2 sqrt(2) erfinv(1/2), the float SciPy holds (_scale_conversions)
comptime _IQR_NORMAL = 1.3489795003921634
#: 100.0 as a float64 word (iqr's rng / 100)
comptime _HUNDRED = UInt64(0x4059000000000000)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]


# ---------------------------------------------------------------- shapes, axes and the plan of an operand


struct _Request(Movable):
    """The words of one call, lent for it: `a` the addresses, `q` the ints, `f` the floats. The one place where the
    statistics entries of this directory make pointers of a request's three addresses."""
    var a: FnIntPtr
    var q: FnIntPtr
    var f: FnF64Ptr

    def __init__(out self, aa: Int, pp: Int, ff: Int):
        self.a = FnIntPtr(unsafe_from_address=aa)
        self.q = FnIntPtr(unsafe_from_address=pp)
        self.f = FnF64Ptr(unsafe_from_address=ff)


def _shape_text(dims: List[Int]) -> String:
    var s = String("(")
    for k in range(len(dims)):  # small-loop(the axes)
        if k > 0:
            s += ", "
        s += String(dims[k])
    if len(dims) == 1:
        s += ","
    return s + ")"


def _axis_form(q: FnIntPtr) -> Int:
    return fn_word_int(q, _Q_AXIS_FORM)


def _axis_set(a: FnIntPtr, q: FnIntPtr, rank: Int) raises -> List[Bool]:
    """The reduced axes of a rank-`rank` target (axis given: None is the caller's): one int or a tuple of ints, a
    negative axis counted from the end, with the decorator's refusals (an axis out of range, an axis named twice, a
    non-integer element)."""
    return _axes_reduced(_axis_words(a, q), rank)


def _axis_words(a: FnIntPtr, q: FnIntPtr) raises -> List[Int]:
    """The axes the call names, as given: one int or a tuple of ints (axis=None is the caller's)."""
    if _axis_form(q) == _AXIS_SEQ:
        return _axes_named(fn_numbers(a[unsafe_offset=_A_AXES], q[unsafe_offset=_Q_AXES_COUNT]))
    var one: List[Int] = [fn_word_int(q, _Q_AXIS)]
    return one^


def _single_plan(a: FnIntPtr, q: FnIntPtr, dims: List[Int]) raises -> _Plan:
    """One operand reduced along the call's axis (None: flattened; an int or a tuple where the function takes it). A
    scalar is one value."""
    if _axis_form(q) == _AXIS_NONE:
        var flat: List[Int] = [_count(dims)]
        var every: List[Bool] = [True]
        return _plan_of(flat, every, len(dims))
    var tgt = dims.copy()
    if len(tgt) == 0:
        tgt.append(1)
    var red = _axis_set(a, q, len(tgt))
    return _plan_of(tgt, red, -1)


#: `_laid`'s "no destination given": never an arena word (a host offset >= 0) nor a scratch word (SCRATCH_BASE + k,
#: negative). Lane w612a: the old sentinel test `dst >= 0` read every scratch destination as none, so spearmanr's
#: two-array form gathered a and b into fresh words and ranked its unwritten `lines` block (NaN for spearmanr(x, y))
comptime _NO_DST = -(1 << 62)


def _laid(mut prog: EncProgram, xo: Int, src: List[Int], pl: _Plan, lines: Bool, force: Bool = False,
          dst: Int = _NO_DST) -> Int:
    """The operand at arena `xo` as the planned array (Z or lines, d n words): `xo` itself when already laid out (and
    not `force`d), else one SP_ORDER_GATHER into `dst` (a host or scratch word; new words when not given)."""
    var identity = False
    var desc = _desc(src, pl, lines, identity)
    if identity and not force:
        return xo
    var total = pl.d * pl.n
    var out = dst if dst != _NO_DST else prog.work(total)
    if total > 0:
        var dw = prog.put_ints(desc)
        prep_program_stage(prog.program, SP_ORDER_GATHER, total, xo, dw, out)
    return out


def _unlaid_desc(pl: _Plan) -> List[Int]:
    """SP_ORDER_GATHER's descriptor reading the column matrix Z of `pl` back in the target's own axis order (zscore's
    answer in a's shape): a reduced axis's stride is its C-order stride among the reduced axes times d, a kept axis's
    its C-order stride among the kept axes."""
    var rank = len(pl.tgt)
    var desc: List[Int] = [rank]
    for k in range(rank):  # small-loop(the axes)
        desc.append(pl.tgt[k])
    var strides = List[Int](length=rank, fill=0)
    var acc_r = pl.d
    var acc_k = 1
    for kk in range(rank):  # small-loop(the axes)
        var k = rank - 1 - kk
        if pl.red[k]:
            strides[k] = acc_r
            acc_r *= pl.tgt[k]
        else:
            strides[k] = acc_k
            acc_k *= pl.tgt[k]
    for k in range(rank):  # small-loop(the axes)
        desc.append(strides[k])
    return desc^


# ---------------------------------------------------------------- program pieces


@always_inline
def _blocks(n: Int) -> Int:
    """The XB-row blocks of the blocked column statistics (x_prep/blocked.mojo)."""
    return (n + XB - 1) // XB


def _col_stats(mut prog: EncProgram, z: Int, n: Int, d: Int) -> Int:
    """The blocked column statistics of Z (x_prep/blocked.mojo, the scalers' own body): SM_CS_ROWS rows of d (count,
    mean, population variance, minimum, maximum, max |x| of the non-NaN values)."""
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


def _flag_word(mut prog: EncProgram, src: Int, stride: Int, need: Int, count: Int, mode: Int) -> Int:
    """SM_FLAG over `count` features, summed to one host word (a refusal reads it)."""
    var fl = prog.work(max(count, 1))
    prep_program_stage(prog.program, SM_FLAG, count, src, stride, need, fl, mode)
    return _fsum_tree(prog, fl, count)


def _i64_tree(mut prog: EncProgram, rec: Int, cnt: Int, d: Int, nr: Int) -> Int:
    """SM_I64_FOLD levels over d features' `cnt` records of nr int64 words (feature-major) until one record a feature is
    left (exact integers: any tree gives the same words)."""
    var cur = rec
    var c = cnt
    while True:  # driver-loop: over the fold's levels (log_W cnt: sizes only)
        var ng = max((c + _FOLD_W - 1) // _FOLD_W, 1)
        var dst = prog.work(2 * nr * d * ng)
        prep_program_stage(prog.program, SM_I64_FOLD, d * ng, cur, c, dst, _FOLD_W, ng, nr)
        cur = dst
        c = ng
        if ng == 1:
            break
    return cur


def _int32_word(u: UInt64) -> Int:
    """A 32-bit pattern as the signed int32 value of the same bits (EncProgram.put_ints' words)."""
    var v = Int(u)
    if v >= 2147483648:
        return v - 4294967296
    return v


def _d64_words(mut prog: EncProgram, v: Float64) -> Int:
    """A float64 parameter as two int words (low, high: x_prep/stats_measures.mojo `_get_d`)."""
    var u = bitcast[DType.uint64](v)
    var words: List[Int] = [_int32_word(u & UInt64(0xFFFFFFFF)), _int32_word(u >> UInt64(32))]
    return prog.put_ints(words)


def _words(mut prog: EncProgram, values: List[D64]) -> Int:
    """float64 parameters as int words, (low, high) each."""
    var words = List[Int](capacity=2 * len(values))
    for i in range(len(values)):  # small-loop(a program's parameter words)
        words.append(_int32_word(values[i] & UInt64(0xFFFFFFFF)))
        words.append(_int32_word(values[i] >> UInt64(32)))
    return prog.put_ints(words)


def _read_d(arena: Int, off: Int) -> D64:
    """A float64 answer word of the run's arena (two 32-bit words, low first)."""
    var w = _U32P(unsafe_from_address=arena)
    return (UInt64(w[unsafe_offset=off + 1]) << 32) | UInt64(w[unsafe_offset=off])


@always_inline
def _w32(arena: Int, off: Int) -> Float32:
    return _F32P(unsafe_from_address=arena)[unsafe_offset=off]


def _refuse_if(arena: Int, word: Int, text: String) raises:
    """A summed flag word above zero refuses with SciPy's words."""
    if _w32(arena, word) > Float32(0):
        raise Error(text)


def _copy_words(dst: Int, arena: Int, off: Int, words: Int):
    """An answer region (`words` 32-bit words at arena `off`) into a result field, byte for byte."""
    if words > 0:
        unsafe_memcpy(dest=_U32P(unsafe_from_address=dst), src=_U32P(unsafe_from_address=arena + 4 * off),
                      count=words)


def _mint(result: Int, mut fields: FnResult) raises:
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def _first_array(a: FnIntPtr, q: FnIntPtr) raises -> FnArray:
    return fn_array(a, q, _A_FIRST, _Q_A_RANK, -1)


def _second_array(a: FnIntPtr, q: FnIntPtr) raises -> FnArray:
    return fn_array(a, q, _A_SECOND, _Q_B_RANK, -1)


# ---------------------------------------------------------------- describe, sem


def _describe(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.describe(a, axis=0, ddof=1, bias=True, nan_policy='propagate')."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    if xa.count() == 0:
        raise Error("ValueError: The input must not be empty.")
    var pl = _single_plan(a, q, dims)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var d = pl.d
    var n = pl.n
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=_A_FIRST]]
    var xo = enc_input(prog, xa.count(), 0)
    var z = _laid(prog, xo, dims, pl, False)
    var cs = _col_stats(prog, z, n, d)
    var nb = _blocks(n)
    var part = prog.work(2 * nb * d)
    var mom = prog.work(2 * d)
    prep_program_stage(prog.program, SM_M34, nb * d, z, n, d, cs, part, nb)
    prep_program_stage(prog.program, SM_M34_FIN, d, part, nb, d, mom)
    var ddw = _d64_words(prog, f[unsafe_offset=_F_DDOF])
    var o_nobs = prog.alloc(2 * d)
    var o_mm = prog.alloc(4 * d)
    var o_mean = prog.alloc(2 * d)
    var o_var = prog.alloc(2 * d)
    var o_skew = prog.alloc(2 * d)
    var o_kurt = prog.alloc(2 * d)
    var flags = (1 if policy == _NP_OMIT else 0) | (2 if q[unsafe_offset=_Q_BIAS] != 0 else 0) | (4 if q[unsafe_offset=_Q_LEVEL] != 0 else 0)
    prep_program_stage(prog.program, SM_FIN_DESCRIBE, d, cs, mom, d, n, flags, ddw, o_nobs, o_mm, o_mean, o_var,
                       o_skew, o_kurt)
    var nanw = _flag_word(prog, cs, 1, n, d, SM_FLAG_FLOAT_BELOW)
    var mm_shape: List[Int] = [2]
    for k in range(len(pl.shape)):  # small-loop(the answer's axes)
        mm_shape.append(pl.shape[k])
    var names: List[String] = [String("nobs"), String("minmax"), String("mean"), String("variance"), String("skewness"),
                               String("kurtosis")]
    var dtypes: List[Int] = [FN_I64, FN_F64, FN_F64, FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    lent.put(fields, 0, pl.shape, o_nobs)
    lent.put(fields, 1, mm_shape, o_mm)
    lent.put(fields, 2, pl.shape, o_mean)
    lent.put(fields, 3, pl.shape, o_var)
    lent.put(fields, 4, pl.shape, o_skew)
    lent.put(fields, 5, pl.shape, o_kurt)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _refuse_if(ran.address(), nanw, "ValueError: The input contains nan values")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _sem(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.sem(a, axis=0, ddof=1, nan_policy='propagate', *, keepdims=False): the standard deviation with ddof
    over sqrt(n); NaN for a slice of at most one value (SciPy's too-small rule) or, with 'propagate', holding a NaN."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    var pl = _single_plan(a, q, dims)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var d = pl.d
    var n = pl.n
    var shape = pl.keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else pl.shape.copy()
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F64]
    var fields = FnResult(names^, dtypes^)
    if d == 0:
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=_A_FIRST]]
    var xo = enc_input(prog, xa.count(), 0)
    var z = _laid(prog, xo, dims, pl, False)
    var cs = _col_stats(prog, z, n, d)
    var ddw = _d64_words(prog, f[unsafe_offset=_F_DDOF])
    var out = prog.alloc(2 * d)
    prep_program_stage(prog.program, SM_FIN_SEM, d, cs, d, n, 1 if policy == _NP_OMIT else 0, ddw, out)
    var nanw = _flag_word(prog, cs, 1, n, d, SM_FLAG_FLOAT_BELOW)
    lent.put(fields, 0, shape, out)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _refuse_if(ran.address(), nanw, "ValueError: The input contains nan values")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- zscore


def _zscore(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.zscore(a, axis=0, ddof=0, nan_policy='propagate'): (a - mean) / std per feature, in a's shape, by
    StandardScaler.transform's affine body; NaN for every value of a feature holding a NaN ('propagate'), of fewer than
    ddof + 1 values, or whose deviation is at most |eps mean| (SciPy's zero test); with 'omit' the mean and deviation
    leave NaNs out and a NaN stays NaN."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    var total = xa.count()
    var pl = _single_plan(a, q, dims)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var d = pl.d
    var n = pl.n
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F32]
    var fields = FnResult(names^, dtypes^)
    if total == 0:
        _ = fields.alloc(0, dims)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=_A_FIRST]]
    var xo = enc_input(prog, total, 0)
    var identity = False
    _ = _desc(dims, pl, False, identity)
    var z = _laid(prog, xo, dims, pl, False)
    var cs = _col_stats(prog, z, n, d)
    var dd: List[Float64] = [f[unsafe_offset=_F_DDOF]]
    var ddof_word = prog.put_floats(dd)
    var scale = prog.work(d)
    var bad = prog.work(d)
    prep_program_stage(prog.program, SM_ZSCALE, d, cs, d, n, ddof_word, 1 if policy == _NP_OMIT else 0, scale, bad)
    var out = prog.alloc(total)
    if identity:
        prep_program_stage(prog.program, SM_ZSCORE, total, z, total, d, cs + SM_CS_MEAN * d, scale, out, bad)
    else:
        var zo = prog.work(total)
        prep_program_stage(prog.program, SM_ZSCORE, total, z, total, d, cs + SM_CS_MEAN * d, scale, zo, bad)
        var back = prog.put_ints(_unlaid_desc(pl))
        prep_program_stage(prog.program, SP_ORDER_GATHER, total, zo, back, out)
    var nanw = _flag_word(prog, cs, 1, n, d, SM_FLAG_FLOAT_BELOW)
    lent.put(fields, 0, dims, out)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _refuse_if(ran.address(), nanw, "ValueError: The input contains nan values")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- iqr


def _sorted_lines(mut prog: EncProgram, key: Int, n: Int, d: Int, start: Int) -> Int:
    """The d lines of n values at `key` sorted, NaNs left out, by THE RANK (each value scattered to its rank): the
    offset of the sorted block; START (2 d int words at `start`): word 2 b + 1 the values line b keeps. (lane w731:
    iqr's stages, named: the k-sample and normality tests of x_prep/stats_ktests_entry.mojo stage the same sort.)"""
    var cnt = d * n
    var ranks = prog.work(cnt)
    var zero = prog.work(cnt)
    var seg = prog.work(cnt)
    var pairs = sp_rank_pairs_stages(prog, key, -1, n, d, 0, ranks)
    prep_program_stage(prog.program, SP_GROUP_START, 2 * d, key, -1, n, 1, start, pairs)
    prep_program_stage(prog.program, SP_ZERO, cnt, zero, 0)
    prep_program_stage(prog.program, SP_SCATTER, cnt, key, zero, ranks, n, 1, start, seg)
    return seg


def _iqr_ends_of_quantile(mut prog: EncProgram, key: Int, n: Int, d: Int, lo: D64, hi: D64, method: Int, omit: Bool,
                          qo: Int) -> Int:
    """The quantiles `lo` and `hi` of the d lines of n float32 values at `key` by a method SciPy has beside numpy's
    ('harrell-davis', 'round_outward', 'round_inward', 'round_nearest': SNQ_*), in the stages of stats.quantile
    (x_prep/stats_nulls_entry.mojo `_quantile`: the sort, the counts, the quantile), binary64 to the end and rounded once into
    the 2 d float32 words at `qo`, quantile by quantile (SM_IQR's layout). By line, every second word from the answer on: 1,
    or 0 where it holds a NaN."""
    var line = sorted_lines64(prog, widened(prog, key, d * n), n, d)
    var valid = prog.work(2 * d)
    prep_program_stage(prog.program, SN_VALID, d, line, n, 1 if omit else 0, valid, -1)
    # both probabilities (four int words) once a line: a gather that reads them with stride 0
    var both = _words(prog, [lo, hi])
    var each = prog.put_ints([2, d, 4, 0, 1])
    var probs = prog.work(4 * d)
    prep_program_stage(prog.program, SP_ORDER_GATHER, 4 * d, both, each, probs)
    var wide = prog.work(4 * d)
    if method == SNQ_DAVIS:
        var nb = (n + SU_BLOCK - 1) // SU_BLOCK
        var rec = prog.work(4 * d * nb)
        prep_program_stage(prog.program, SN_DAVIS, 2 * d * nb, line, n, valid, probs, 2, nb, rec)
        prep_program_stage(prog.program, SN_DAVIS_FIN, 2 * d, rec, nb, valid, probs, 2, wide)
    else:
        prep_program_stage(prog.program, SN_QUANTILE, 2 * d, line, n, valid, probs, 2, method, -1, wide)
    var narrow = prog.work(2 * d)
    prep_program_stage(prog.program, SR_NARROW, 2 * d, wide, narrow)
    var turned = prog.put_ints([2, 2, d, 1, 2])
    prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * d, narrow, turned, qo)
    return valid + 1


def _iqr(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.iqr(x, axis=None, rng=(25, 75), scale=1.0, nan_policy='propagate', interpolation='linear',
    keepdims=False): the two percentiles of each line by numpy's quantile family's one order-statistic body
    (x_prep/order_quantile.mojo, the method `interpolation` names), or for SciPy's own four methods by
    `scipy.stats.quantile`'s (`_iqr_ends_of_quantile`), their difference over the scale."""
    var xa = _first_array(a, q)
    var dims = xa.dims.copy()
    var total = xa.count()
    var pl = _single_plan(a, q, dims)
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var rng = fn_numbers(a[unsafe_offset=_A_RNG], 2)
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
    var method = q[unsafe_offset=_Q_INTERPOLATION]
    if method < 0 or method > ORDER_METHODS + SNQ_NEAREST - SNQ_DAVIS:
        raise Error("RuntimeError: stats measures entry: interpolation word " + String(method))
    var scale = f[unsafe_offset=_F_SCALE] if q[unsafe_offset=_Q_SCALE_FORM] != 2 else Float64(_IQR_NORMAL)
    var d = pl.d
    var n = pl.n
    var shape = pl.keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else pl.shape.copy()
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F32]
    var fields = FnResult(names^, dtypes^)
    if d == 0:
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    if n == 0:
        # an empty line: SciPy's quantile of no value is NaN (its too-small warning)
        var pt = _F32P(unsafe_from_address=fields.alloc(0, shape))
        for c in range(d):  # driver-loop: over the answer's words (lines of no value: a constant, no data read)
            pt[unsafe_offset=c] = bitcast[DType.float32](UInt32(0x7FC00000))
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=_A_FIRST]]
    var xo = enc_input(prog, total, 0)
    # the lines (each line's n values contiguous: THE RANK's layout)
    var key = _laid(prog, xo, dims, pl, True)
    var qo = prog.work(2 * d)
    # by line, the word that says whether it holds a NaN, and what it is at least where it holds none (every second word)
    var whole: Int
    var need = n
    if method < ORDER_METHODS:
        var start = prog.work(2 * d)
        var seg = _sorted_lines(prog, key, n, d, start)
        var qwords: List[Int] = [_int32_word(lo >> UInt64(32)), _int32_word(lo & UInt64(0xFFFFFFFF)),
                                 _int32_word(hi >> UInt64(32)), _int32_word(hi & UInt64(0xFFFFFFFF))]
        var qw = prog.put_ints(qwords)
        var mode = method
        if policy == _NP_OMIT:
            mode |= ORDER_OMIT_NAN
        prep_program_stage(prog.program, SP_ORDER_QUANTILE, 2 * d, seg, n, start, d, qw, mode, qo)
        whole = start + 1
    else:
        whole = _iqr_ends_of_quantile(prog, key, n, d, lo, hi, method - ORDER_METHODS + SNQ_DAVIS, policy == _NP_OMIT, qo)
        need = 1
    var sc: List[Float64] = [scale]
    var scw = prog.put_floats(sc)
    var out = prog.alloc(d)
    prep_program_stage(prog.program, SM_IQR, d, qo, d, scw, out)
    var nanw = _flag_word(prog, whole, 2, need, d, SM_FLAG_INT_BELOW)
    lent.put(fields, 0, shape, out)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _refuse_if(ran.address(), nanw, "ValueError: The input contains nan values")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- pearsonr and its confidence interval


@fieldwise_init
struct _Pair(Movable):
    """pearsonr's two samples along the call's axis: their extents (flattened for axis=None) and the plan both are read by."""
    var xd: List[Int]
    var yd: List[Int]
    var pl: _Plan


def _paired(xg: List[Int], yg: List[Int], q: FnIntPtr) raises -> _Pair:
    """The pairing of samples of extents `xg` and `yg` (lane w816: named; pearsonr's, and its bootstrap interval's), with
    SciPy's refusals."""
    var xd = xg.copy()
    var yd = yg.copy()
    var ax = -1
    if _axis_form(q) == _AXIS_NONE:
        xd = [_count(xg)]
        yd = [_count(yg)]
    else:
        ax = fn_word_int(q, _Q_AXIS)
    var rank = max(len(xd), len(yd))
    if rank == 0:
        rank = 1
    var xs = _aligned(xd, rank)
    var ys = _aligned(yd, rank)
    var k = ax + rank if ax < 0 else ax
    if k < 0 or k >= rank:
        raise Error("ValueError: `axis` is out of bounds for array of dimension " + String(rank))
    var red = List[Bool](length=rank, fill=False)
    red[k] = True
    var both: List[List[Int]] = [xs.copy(), ys.copy()]
    var tgt = _broadcast(both, red, "`x` and `y` must be broadcastable.")
    if xs[k] != ys[k]:
        raise Error("ValueError: `x` and `y` must have the same length along `axis`.")
    if xs[k] < 2:
        raise Error("ValueError: `x` and `y` must have length at least 2.")
    tgt[k] = xs[k]
    return _Pair(xd^, yd^, _plan_of(tgt, red, -1))


def _pearsonr(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.pearsonr(x, y, *, alternative='two-sided', method=None, axis=0): r of each pair of slices of x and y
    along axis (x and y broadcast apart from axis, of one length along it) by r_regression's Pearson body over the
    column means; NaN for a slice holding a NaN or constant."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var pair = _paired(xa.dims, ya.dims, q)
    ref xd = pair.xd
    ref yd = pair.yd
    ref pl = pair.pl
    var n = pl.n
    var d = pl.d
    var names: List[String] = [String("statistic"), String("pvalue"), String("n")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    if d == 0:
        for k in range(3):  # small-loop(the three answers, of no value)
            _ = fields.alloc(k, pl.shape)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=_A_FIRST], a[unsafe_offset=_A_SECOND]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    if q[unsafe_offset=_Q_RESAMPLE] != 0:
        # (lane w810) a PermutationMethod or a MonteCarloMethod: r and its null in float64, by one body
        var rs: StResample = seam_split_resample_of_handle(q[unsafe_offset=_Q_RESAMPLE], True, "pearsonr")
        var lx = _laid(prog, xo, xd, pl, True)
        var ly = _laid(prog, yo, yd, pl, True)
        var wx = widened(prog, lx, d * n)
        var wy = widened(prog, ly, d * n)
        var par: List[D64] = [D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE, D64_ZERO, D64_ZERO]
        var normal = Law(0, _words(prog, par))  # (0: core/special_tails_eval.mojo ST_NORM)
        var stat = 0
        var tail = resampled_correlation(prog, wx, wy, n, d, -1, q[unsafe_offset=_Q_ALT], rs, normal, stat, "pearsonr")
        # how many pairs each test has: the one number, once a test
        var size: List[D64] = [bitcast[DType.uint64](Float64(n))]
        var once = _words(prog, size)
        var sizes = prog.alloc(2 * d)
        var each = prog.put_ints([2, d, 2, 0, 1])
        prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * d, once, each, sizes)
        lent.put(fields, 0, pl.shape, stat)
        lent.put(fields, 1, pl.shape, tail.pvalue)
        lent.put(fields, 2, pl.shape, sizes)
        var ran = lent.run(prog, owners, fields)
        lent.land(ran)
        _ = ran^  # read above
        _ = len(owners)  # the caller's words, alive past the run
        _mint(result, fields)
        return
    var zx = _laid(prog, xo, xd, pl, False)
    var zy = _laid(prog, yo, yd, pl, False)
    var csx = _col_stats(prog, zx, n, d)
    var csy = _col_stats(prog, zy, n, d)
    var nb = _blocks(n)
    var part = prog.work(3 * nb * d)
    var rr = prog.work(d)
    # lane w656 (T9): one int word, zeroed, that SM_PEARSON_FIN sets to 1 when some slice is constant (SciPy's
    # ConstantInputWarning); read once below, one notice per call
    # (lane w805: and the word after it, for a nearly constant one)
    var konst = prog.alloc(2)
    prep_program_stage(prog.program, SP_ZERO, 2, konst, 0)
    prep_program_stage(prog.program, SM_PEARSON, nb * d, zx, zy, n, d, csx, csy, part, nb)
    prep_program_stage(prog.program, SM_PEARSON_FIN, d, part, nb, d, csx, csy, n, rr, konst)
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    var o_n = prog.alloc(2 * d)
    prep_program_stage(prog.program, SM_FIN_PEARSON, d, rr, n, q[unsafe_offset=_Q_ALT], o_stat, o_p, o_n)
    lent.put(fields, 0, pl.shape, o_stat)
    lent.put(fields, 1, pl.shape, o_p)
    lent.put(fields, 2, pl.shape, o_n)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    var flags = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ran.address() + 4 * konst)
    var constant = Int(flags[unsafe_offset=0]) != 0
    var nearly = Int(flags[unsafe_offset=1]) != 0
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    if constant:
        # SciPy's ConstantInputWarning (a RuntimeWarning subclass, through scipy.stats' DegenerateDataWarning), its
        # words; audit w656a: its own category (was 2, RuntimeWarning, which a caller filtering SciPy's class misses)
        fields.notice(MEMBER_NOTICE_CATEGORY_CONSTANT_INPUT, String("An input array is constant; the correlation coefficient is not defined."))
    if nearly:
        fields.notice(MEMBER_NOTICE_CATEGORY_NEAR_CONSTANT_INPUT, String("An input array is nearly constant; the computed correlation coefficient may be inaccurate."))
    _mint(result, fields)


def _pearsonr_bootstrap(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, level: Float64, dims: List[Int], low: Int, high: Int) raises -> Int:
    """PearsonRResult.confidence_interval(confidence_level, method=BootstrapMethod(...)) (lane w816; SciPy's
    `_pearsonr_bootstrap_ci`): the bootstrap interval of each r over its resampled pairs, into `low` and `high`. The pairs are
    laid out by one program (both samples' lines, then a gather that puts each y beside its x) and resampled by
    stats.bootstrap's own operation, asked for once (resample/seam_pearson_ci.mojo). The answer is how many tests have a NaN
    end. A call that was lent a sample leaves the pairs on the device, where they are resampled."""
    var how: StBootstrap = seam_split_bootstrap_of_handle(q[unsafe_offset=_Q_RESAMPLE], "confidence_interval")
    if _list_count(a[unsafe_offset=_A_PAIR]) != 2:
        raise Error("ValueError: confidence_interval: a BootstrapMethod resamples the observations: give data=(x, y), the two "
            + "samples pearsonr was given")
    var xg = List[Int]()
    var yg = List[Int]()
    var x_at = _list_item(a[unsafe_offset=_A_PAIR], 0, FN_F32, xg)
    var y_at = _list_item(a[unsafe_offset=_A_PAIR], 1, FN_F32, yg)
    var pair = _paired(xg, yg, q)
    ref pl = pair.pl
    var same = len(dims) == len(pl.shape)
    for k in range(len(dims)):  # small-loop(the axes)
        same = same and dims[k] == pl.shape[k]
    if not same:
        raise Error("ValueError: confidence_interval: statistic has the shape " + _shape_text(dims) + " and data's tests "
            + _shape_text(pl.shape))
    var n = pl.n
    var d = pl.d
    if d == 0:
        return 0
    var total = d * n
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [x_at, y_at]
    var xo = enc_input(prog, _count(xg), 0)
    var yo = enc_input(prog, _count(yg), 1)
    var lines = prog.work(2 * total)
    _ = _laid(prog, xo, pair.xd, pl, True, True, lines)
    _ = _laid(prog, yo, pair.yd, pl, True, True, lines + total)
    # test c's observation i: x at c n + i, y the same place behind all of x's
    var desc: List[Int] = [3, d, n, 2, n, 1, total]
    var dw_ = prog.put_ints(desc)
    var pairs = prog.alloc(2 * total)
    prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * total, lines, dw_, pairs)
    var handed = List[Int]()
    var ran = lent.run_between(prog, owners, [pairs], [2 * total], handed)
    var there = is_lent_word(handed[0])
    var undefined = seam_pearson_bootstrap_intervals(lent_address(handed[0], 2 * total) if there else handed[0], low, high, level, d, n, how,
                                                     q[unsafe_offset=_Q_ALT], there)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return undefined


def _pearsonr_ci(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """PearsonRResult.confidence_interval(confidence_level=0.95, method=None) as pearsonr_confidence_interval(statistic, n,
    ...): the Fisher-transformation interval of each r (SM_FIN_CI, one unit per interval), in r's shape (fields `low`,
    `high`), or with a BootstrapMethod `_pearsonr_bootstrap`'s."""
    var sa = fn_array(a, q, _A_FIRST, _Q_A_RANK, -1)
    var na = fn_array(a, q, _A_SECOND, _Q_B_RANK, -1)
    var dims = sa.dims.copy()
    if len(dims) != len(na.dims) or _count(dims) != na.count():
        raise Error("ValueError: confidence_interval: statistic and n must have one shape")
    for k in range(len(dims)):  # small-loop(the axes)
        if dims[k] != na.dims[k]:
            raise Error("ValueError: confidence_interval: statistic and n must have one shape")
    var count = sa.count()
    var names: List[String] = [String("low"), String("high")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var resampled = q[unsafe_offset=_Q_RESAMPLE] != 0
    if not resampled and a[unsafe_offset=_A_PAIR] != 0:
        raise Error("ValueError: confidence_interval: data is read with a BootstrapMethod alone; leave it out with method=None")
    if count == 0 or resampled:
        var f_lo = fields.alloc(0, dims)
        var f_hi = fields.alloc(1, dims)
        # (lane w816) a BootstrapMethod: the interval of the resampled pairs, its ends the resamplers' host numbers
        if resampled and _pearsonr_bootstrap(lent, a, q, f[unsafe_offset=_F_LEVEL], dims, f_lo, f_hi) > 0:
            fields.notice(MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA, String("The BCa confidence interval cannot be calculated. This problem is known to occur when the distribution is degenerate or the statistic is np.min."))
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=_A_FIRST], a[unsafe_offset=_A_SECOND]]
    # the caller's float64 words, two arena words each, read as binary64 words by the unit
    var so = enc_input(prog, 2 * count, 0)
    var no = enc_input(prog, 2 * count, 1)
    var level = bitcast[DType.uint64](f[unsafe_offset=_F_LEVEL])
    var alt = q[unsafe_offset=_Q_ALT]
    if alt != D_TAIL_LESS and alt != D_TAIL_GREATER:
        level = dadd(D64_HALF, dmul(D64_HALF, level))
    var quantile: List[D64] = [sd_ndtri(level)]  # (one a call: every interval is this wide in atanh's scale)
    var lw = _words(prog, quantile)
    var o_lo = prog.alloc(2 * count)
    var o_hi = prog.alloc(2 * count)
    prep_program_stage(prog.program, SM_FIN_CI, count, so, no, lw, alt, o_lo, o_hi)
    lent.put(fields, 0, dims, o_lo)
    lent.put(fields, 1, dims, o_hi)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- spearmanr


@fieldwise_init
struct _Vars(Copyable, Movable):
    """One spearmanr operand as variables: `k` lines of `n` observations, and the plan that lays them out."""
    var k: Int
    var n: Int
    var pl: _Plan


def _spear_vars(dims: List[Int], form: Int, ax: Int) raises -> _Vars:
    """SciPy's spearmanr operand: axis None ravels it (one variable); axis 0 takes the columns of a 2-D array as the
    variables (a vector one variable), axis 1 its rows (numpy's vstack of a vector: one variable)."""
    var rank = len(dims)
    var total = _count(dims)
    if rank > 2:
        raise Error("ValueError: spearmanr only handles 1-D or 2-D arrays")
    if form == _AXIS_NONE or rank < 2:
        var flat: List[Int] = [total]
        var every: List[Bool] = [True]
        return _Vars(1, total, _plan_of(flat, every, -1))
    var red = List[Bool](length=2, fill=False)
    red[ax] = True
    var pl = _plan_of(dims, red, -1)
    var nk = pl.d
    var nn = pl.n
    return _Vars(nk, nn, pl^)


def _spearmanr(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.spearmanr(a, b=None, axis=0, nan_policy='propagate', alternative='two-sided'): the Pearson
    correlation of the average ranks of every pair of variables, from x_linear/spearman.mojo's exact doubled-rank sums
    over exact int ranks (SM_RANK2: no float rounds a rank, n < 2^31), Student's t tail with n - 2 degrees of freedom.
    Two variables answer scalars, more a matrix. 'omit' ranks each pair on the rows where both are given (SciPy's
    mstats path)."""
    var form = _axis_form(q)
    var ax = fn_word_int(q, _Q_AXIS) if form != _AXIS_NONE else 0
    if form != _AXIS_NONE and (ax > 1 or ax < 0):
        raise Error("ValueError: spearmanr only handles 1-D or 2-D arrays, supplied axis argument " + String(ax)
            + ", please use only values 0, 1 or None for axis")
    var xa = _first_array(a, q)
    var va = _spear_vars(xa.dims, form, ax)
    var has_b = a[unsafe_offset=_A_SECOND] != 0
    var kb = 0
    var bdims = List[Int]()
    var vb = _Vars(0, va.n, va.pl.copy())
    if has_b:
        var yb = _second_array(a, q)
        bdims = yb.dims.copy()
        vb = _spear_vars(bdims, form, ax)
        kb = vb.k
        if vb.n != va.n:
            var along = 1 if (form != _AXIS_NONE and ax == 1) else 0
            raise Error("ValueError: all the input array dimensions except for the concatenation axis must match "
                + "exactly, but along dimension " + String(along) + ", the array at index 0 has size "
                + String(va.n) + " and the array at index 1 has size " + String(vb.n))
    elif len(xa.dims) < 2 or form == _AXIS_NONE:
        raise Error("ValueError: `spearmanr` needs at least 2 variables to compare")
    var k = va.k + kb
    var n = va.n
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var omit = policy == _NP_OMIT
    var names: List[String] = [String("statistic"), String("pvalue"), String("correlation")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar_shape = List[Int]()
    if n <= 1 or k == 1:
        # SciPy: an empty array or one observation answers NaN; one variable its correlation with itself (1, 0)
        var nan_ = bitcast[DType.float64](UInt64(0x7FF8000000000000))
        var r1 = nan_ if n <= 1 else Float64(1.0)
        var p1 = nan_ if n <= 1 else Float64(0.0)
        _F64P(unsafe_from_address=fields.alloc(0, scalar_shape))[unsafe_offset=0] = r1
        _F64P(unsafe_from_address=fields.alloc(1, scalar_shape))[unsafe_offset=0] = p1
        _F64P(unsafe_from_address=fields.alloc(2, scalar_shape))[unsafe_offset=0] = r1
        _mint(result, fields)
        return
    if n > _MAX_LINE:
        raise Error("ValueError: spearmanr: at most " + String(_MAX_LINE) + " observations a variable are ranked"
            + " (the int32 rank words), got " + String(n))
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=_A_FIRST]]
    var xo = enc_input(prog, xa.count(), 0)
    # the k variables as lines of n: a's, then b's
    var lines = prog.work(k * n)
    if has_b:
        owners.append(a[unsafe_offset=_A_SECOND])
        var yo = enc_input(prog, _count(bdims), 1)
        _ = _laid(prog, xo, xa.dims, va.pl, True, True, lines)
        _ = _laid(prog, yo, bdims, vb.pl, True, True, lines + va.k * n)
    else:
        lines = _laid(prog, xo, xa.dims, va.pl, True)
    # THE PAIRS: (i, j), i < j, of the k variables, i ascending then j
    var np_ = k * (k - 1) // 2
    var pairs = List[Int](capacity=2 * np_)
    for i in range(k):  # driver-loop: over the variable pairs (the table's words, once per call)
        for j in range(i + 1, k):  # driver-loop: over the second variable of each pair
            pairs.append(i)
            pairs.append(j)
    var src = lines
    var nl = k
    var lw = List[Int](capacity=2 * np_)
    if omit:
        # each pair's two lines, NaN where either is NaN (SciPy's mstats path, per pair)
        var pw0 = prog.put_ints(pairs)
        nl = 2 * np_
        src = prog.work(nl * n)
        prep_program_stage(prog.program, SM_PAIRMASK, np_ * n, lines, n, pw0, src, np_)
        for p in range(np_):  # driver-loop: over the pairs (the table's words)
            lw.append(2 * p)
            lw.append(2 * p + 1)
    else:
        lw = pairs.copy()
    # of more than two variables every line is in k - 1 pairs: its sum with itself is a pair of its own behind them, formed once
    # (without 'omit' alone, where a pair reads every row of its two lines)
    var apart = k > 2 and not omit
    var counted = np_
    if apart:
        counted += k
        for v in range(k):  # small-loop(the variables)
            lw.append(v)
            lw.append(v)
    var lwords = prog.put_ints(lw)
    var spairs = sp_sorted_pairs(prog, src, -1, n, nl, 0)
    var st = prog.work(2 * nl)
    prep_program_stage(prog.program, SP_GROUP_START, 2 * nl, src, -1, n, 1, st, spairs)
    var r2 = prog.work(nl * n)
    prep_program_stage(prog.program, SM_RANK2, nl * n, src, n, spairs, st, 1 if omit else 0, r2)
    var nb = _blocks(n)
    var part = prog.work(2 * SM_SP_REC * nb * counted)
    var sums = prog.work(2 * SM_SP_REC * counted)
    prep_program_stage(prog.program, SM_SPEAR, nb * counted, r2, n, lwords, st, part, nb, counted, 1 if apart else 0)
    prep_program_stage(prog.program, SM_SPEAR_FIN, counted, part, nb, counted, sums)
    var rho = prog.alloc(2 * np_)
    var pv = prog.alloc(2 * np_)
    var short = prog.work(np_)
    var fl = (1 if omit else 0) | (q[unsafe_offset=_Q_ALT] << 1)
    prep_program_stage(prog.program, SM_FIN_SPEAR, np_, sums, lwords, st, n, fl, rho, pv, short,
                       sums + 2 * SM_SP_REC * np_ if apart else -1)
    var shortw = _fsum_tree(prog, short, np_)
    var nanw = _flag_word(prog, st + 1, 2, n, nl, SM_FLAG_INT_BELOW)
    var o_s = 0
    var o_p = 0
    var o_c = 0
    if k > 2:
        o_s = prog.alloc(2 * k * k)
        o_p = prog.alloc(2 * k * k)
        o_c = prog.alloc(2 * k * k)
        prep_program_stage(prog.program, SM_SPEAR_MATRIX, k * k, rho, pv, r2, st, k, n, 1 if omit else 0, o_s, o_p,
                           o_c)
    if k == 2:
        lent.put(fields, 0, scalar_shape, rho)
        lent.put(fields, 1, scalar_shape, pv)
        lent.put(fields, 2, scalar_shape, rho)
    else:
        var mshape: List[Int] = [k, k]
        lent.put(fields, 0, mshape, o_s)
        lent.put(fields, 1, mshape, o_p)
        lent.put(fields, 2, mshape, o_c)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if policy == _NP_RAISE:
        _refuse_if(arena, nanw, "ValueError: The input contains nan values")
    if omit:
        _refuse_if(arena, shortw, "ValueError: The input must have at least 3 entries!")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- kendalltau


def _kendalltau(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.kendalltau(x, y, *, nan_policy='propagate', method='auto', variant='b', alternative='two-sided',
    axis=None, keepdims=False): tau-b or tau-c of each slice pair (x and y broadcast together, SciPy's paired samples)
    by the O(n log n) count of x_prep/stats_measures.mojo (module note), the exact null for untied samples (SciPy's
    'auto' rule) or the normal approximation."""
    var xa = _first_array(a, q)
    var ya = _second_array(a, q)
    var xd = xa.dims.copy()
    var yd = ya.dims.copy()
    var none_rank = -1
    var rank = 1
    var red = List[Bool]()
    if _axis_form(q) == _AXIS_NONE:
        none_rank = max(len(xd), len(yd))
        xd = [xa.count()]
        yd = [ya.count()]
        rank = 1
        red = [True]
    else:
        rank = max(max(len(xd), len(yd)), 1)
        red = _axis_set(a, q, rank)
    var xs = _aligned(xd, rank)
    var ys = _aligned(yd, rank)
    var none_red = List[Bool](length=rank, fill=False)
    var both: List[List[Int]] = [xs.copy(), ys.copy()]
    # paired samples: every axis broadcast, the reduced ones too
    var tgt = _broadcast(both, none_red, "Array shapes are incompatible for broadcasting.")
    var pl = _plan_of(tgt, red, none_rank)
    var n = pl.n
    var d = pl.d
    if n > _MAX_LINE:
        raise Error("ValueError: kendalltau: at most " + String(_MAX_LINE) + " paired values a test are counted"
            + " (the int32 position words), got " + String(n))
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var method = q[unsafe_offset=_Q_KT_METHOD]
    var shape = pl.keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else pl.shape.copy()
    var names: List[String] = [String("statistic"), String("pvalue"), String("correlation")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    if d == 0 or n == 0:
        var nan_ = bitcast[DType.float64](UInt64(0x7FF8000000000000))
        for k in range(3):  # small-loop(the three answers)
            var empty = _F64P(unsafe_from_address=fields.alloc(k, shape))
            for c in range(d):  # driver-loop: over the answer's words (empty slices: SciPy's NaN, a constant)
                empty[unsafe_offset=c] = nan_
        _mint(result, fields)
        return
    var wlen = kendall_workspace(method, n, d, policy == _NP_OMIT)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=_A_FIRST], a[unsafe_offset=_A_SECOND]]
    var xo = enc_input(prog, xa.count(), 0)
    var yo = enc_input(prog, ya.count(), 1)
    var lx = _laid(prog, xo, xd, pl, True)
    var ly = _laid(prog, yo, yd, pl, True)
    var counts = kendall_counts(prog, lx, ly, n, d)
    var ws = prog.work(max(2 * wlen * d, 1))
    var o_tau = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    var nanf = prog.work(d)
    var tief = prog.work(d)
    var flags = kendall_flags(q[unsafe_offset=_Q_ALT], method, policy == _NP_OMIT)
    if q[unsafe_offset=_Q_KT_VARIANT] != 0:
        flags |= SM_KT_VARIANT_C
    prep_program_stage(prog.program, SM_KT_FIN, d, counts.ties, counts.joint, counts.against, counts.kept, n, flags, ws, wlen, o_tau, o_p,
                       nanf, tief)
    var nanw = _fsum_tree(prog, nanf, d)
    var tiew = _fsum_tree(prog, tief, d)
    lent.put(fields, 0, shape, o_tau)
    lent.put(fields, 1, shape, o_p)
    lent.put(fields, 2, shape, o_tau)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if policy == _NP_RAISE:
        _refuse_if(arena, nanw, "ValueError: The input contains nan values")
    if method == _KT_EXACT:
        _refuse_if(arena, tiew, "ValueError: Ties found; exact method cannot be used.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# (audit w1241a) `_kendalltau`'s own parts, named, the same stages in the same order: x_prep/stats_masked_entry.mojo stages them over the
# pairs that are not masked, and finishes them by its own unit.


def kendall_workspace(method: Int, n: Int, d: Int, omit: Bool) raises -> Int:
    """The exact null's workspace, float64 words a test: the counts of inversions up to the smaller of con and dis (at most size
    (size - 1) / 4). ('auto' takes the recursion only for at most 33 values: at most 265 counts a test, and none when every test has
    more than 33 values; one or no discordance from perfect order is a closed form.)"""
    var wlen = 0
    if method == _KT_EXACT:
        wlen = n * (n - 1) // 4 + 1
    elif method != _KT_ASYMPTOTIC and (n <= 33 or omit):
        var m33 = min(n, 33)
        wlen = m33 * (m33 - 1) // 4 + 1
    if method == _KT_EXACT and 2 * wlen * d > _KT_WS_MAX:
        raise Error("ValueError: kendalltau: method='exact' keeps n (n - 1) / 4 + 1 float64 counts a test ("
            + String(wlen) + " for n = " + String(n) + ", " + String(d) + " tests): more than this library holds; "
            + "use method='asymptotic'")
    return wlen


def kendall_flags(alternative: Int, method: Int, omit: Bool) -> Int:
    """SM_KT_FIN's flags."""
    var flags = alternative << 4
    if omit:
        flags |= SM_KT_OMIT
    if method == _KT_EXACT:
        flags |= SM_KT_EXACT
    elif method == _KT_ASYMPTOTIC:
        flags |= SM_KT_ASYMPTOTIC
    return flags


@fieldwise_init
struct KendallCounts(Copyable, Movable):
    """What SM_KT_FIN reads of each test: its ties' record, its joint ties, its discordant pairs, and SP_GROUP_START's two words, the
    second how many pairs have no NaN."""
    var ties: Int
    var joint: Int
    var against: Int
    var kept: Int


def kendall_counts(mut prog: EncProgram, lx: Int, ly: Int, n: Int, d: Int) -> KendallCounts:
    """The pairs of the d lines of n values at `lx` and `ly` (float32), one with a NaN left out, counted in O(n log n)."""
    var total = d * n
    var mx = prog.work(total)
    var my = prog.work(total)
    prep_program_stage(prog.program, SM_KT_MASK, total, lx, ly, mx, my)
    var px = sp_sorted_pairs(prog, mx, -1, n, d, 0)
    var py = sp_sorted_pairs(prog, my, -1, n, d, 0)
    var sty = prog.work(2 * d)
    prep_program_stage(prog.program, SP_GROUP_START, 2 * d, my, -1, n, 1, sty, py)
    var nch = (n + KT_C - 1) // KT_C
    var units = d * nch
    var seq0 = prog.work(2 * total)
    var seq1 = prog.work(2 * total)
    var krec = prog.work(2 * SM_KT_KREC * units)
    prep_program_stage(prog.program, SM_KT_KEYS, units, mx, my, n, px, py, seq0, nch, krec)
    # phase A: the (x key, y key) pairs stably by x key (SciPy's (x, y) order)
    prep_program_stage(prog.program, SM_KT_BASE2, units, seq0, seq1, n, sty, nch, 0)
    var cur = seq1
    var other = seq0
    var w = KT_C
    while w < n:  # driver-loop: over the merge levels (log2(n / KT_C): sizes only)
        prep_program_stage(prog.program, SM_KT_MERGE2, units, cur, other, n, w, sty, nch, 0)
        var tmp = cur
        cur = other
        other = tmp
        w *= 2
    var ky0 = prog.work(total)
    var ky1 = prog.work(total)
    var jrec = prog.work(2 * units)
    prep_program_stage(prog.program, SM_KT_JOINT, units, cur, n, sty, nch, jrec, ky0)
    # phase B: the y keys sorted, the discordant pairs counted per chunk
    var cnt = prog.work(2 * units)
    prep_program_stage(prog.program, SM_KT_BASE1, units, ky0, ky1, n, sty, nch, cnt)
    cur = ky1
    other = ky0
    w = KT_C
    while w < n:  # driver-loop: over the merge levels (log2(n / KT_C): sizes only)
        prep_program_stage(prog.program, SM_KT_MERGE1, units, cur, other, n, w, sty, nch, cnt)
        var tmp = cur
        cur = other
        other = tmp
        w *= 2
    var kf = _i64_tree(prog, krec, nch, d, SM_KT_KREC)
    var jf = _i64_tree(prog, jrec, nch, d, 1)
    var df = _i64_tree(prog, cnt, nch, d, 1)
    return KendallCounts(kf, jf, df, sty)


# ---------------------------------------------------------------- f_oneway


comptime _LIST_WORDS = 4


# (lane w731) f_oneway's samples and their block statistics, named: the k-sample tests of
# x_prep/stats_ktests_entry.mojo (kruskal, levene, bartlett, ...) read their samples and stage their columns by the same
# functions. f_oneway does the same work as before, stage for stage.


@fieldwise_init
struct _Samples(Movable):
    """A `*samples` argument planned along the call's axis: per sample its address, its own extents, its source extents
    (flattened for axis=None) and its plan; d tests of the answer's `shape`."""
    var addrs: List[Int]
    var dims: List[List[Int]]
    var srcs: List[List[Int]]
    var plans: List[_Plan]
    var d: Int
    var shape: List[Int]


def _list_count(table: Int) -> Int:
    """The arrays of the sample list at `table` (0: none given)."""
    return Int(fn_lent[DType.int64](table, 1)[0]) if table != 0 else 0


def _list_item(table: Int, j: Int, dtype: Int, mut dims: List[Int]) raises -> Int:
    """The address of sample j of the list at `table`, its extents appended to `dims` (lane w816: named; f_oneway's samples
    and the observations of pearsonr's bootstrap interval)."""
    var wp = fn_lent[DType.int64](table + 8 * (1 + j * _LIST_WORDS), _LIST_WORDS)
    if Int(wp[2]) != dtype:
        raise Error("RuntimeError: stats measures entry: a sample is not of the entry's dtype (the call casts it)")
    var rank = Int(fn_lent[DType.int64](Int(wp[3]), 1)[0])
    var extents = fn_lent[DType.int64](Int(wp[3]) + 8, rank)
    for kk in range(rank):  # small-loop(the sample's axes: at most 8)
        dims.append(Int(extents[kk]))
    return Int(wp[0])


def _sample_count(a: FnIntPtr) -> Int:
    """The arrays of the call's sample list (0: none given)."""
    return _list_count(a[unsafe_offset=_A_FIRST])


def _samples_of(a: FnIntPtr, q: FnIntPtr, k: Int, paired: Bool, dtype: Int = FN_F32) raises -> _Samples:
    """The k samples (at least one) of `dtype` planned: broadcast apart from the reduced axes, each keeping its own reduced
    extents (SciPy's `_axis_nan_policy` decorator); `paired`: broadcast along the reduced axes too, one length for all."""
    var table = a[unsafe_offset=_A_FIRST]
    var flat_axes = _axis_form(q) == _AXIS_NONE
    var addrs = List[Int]()
    var all_dims = List[List[Int]]()
    var rank = 1
    for j in range(k):  # driver-loop: over the samples (the call's arrays)
        var dims = List[Int]()
        addrs.append(_list_item(table, j, dtype, dims))
        rank = max(rank, len(dims))
        all_dims.append(dims^)
    var none_rank = rank if flat_axes else -1
    var srcs = List[List[Int]]()
    var aligned = List[List[Int]]()
    for j in range(k):  # driver-loop: over the samples
        if flat_axes:
            var flat: List[Int] = [_count(all_dims[j])]
            srcs.append(flat.copy())
            aligned.append(flat^)
        else:
            srcs.append(all_dims[j].copy())
            aligned.append(_aligned(all_dims[j], rank))
    var red = List[Bool]()
    if flat_axes:
        red = [True]
    else:
        red = _axis_set(a, q, rank)
    var none_red = red.copy()
    if paired:
        none_red = List[Bool](length=len(red), fill=False)
    var kept = _broadcast(aligned, none_red, "Array shapes are incompatible for broadcasting.")
    var plans = List[_Plan]()
    for j in range(k):  # driver-loop: over the samples
        var tgt = kept.copy()
        for kk in range(len(tgt)):  # small-loop(the axes)
            if red[kk] and not paired:
                tgt[kk] = aligned[j][kk]
        plans.append(_plan_of(tgt, red, none_rank))
    var d = plans[0].d
    var shape = plans[0].keep_shape.copy() if q[unsafe_offset=_Q_KEEPDIMS] != 0 else plans[0].shape.copy()
    return _Samples(addrs^, all_dims^, srcs^, plans^, d, shape^)


def _sample_columns(mut prog: EncProgram, z: Int, nj: Int, d: Int, csj: Int, flags: Int, mut tab: List[Int]):
    """One sample's blocked column statistics (`csj`, SM_CS_ROWS rows of d) from its column matrix z of nj rows, a flag
    per column holding a NaN (`flags`), and its row of the ANOVA units' table (the sum-of-squares partials' offset, the
    blocks, the rows)."""
    var nb = _blocks(nj)
    var part = prog.work(5 * nb * d)
    # the sum-of-squares partials are host words: the ANOVA unit finds them through the table (no scratch offset)
    var ss = prog.alloc(nb * d)
    prep_program_stage(prog.program, ENC_OP_COLB_PART, nb * d, z, nj, d, part, nb)
    prep_program_stage(prog.program, ENC_OP_COLB_FOLD, d, part, nb, d, csj)
    prep_program_stage(prog.program, ENC_OP_COLB_SS, nb * d, z, nj, d, csj, ss, nb)
    prep_program_stage(prog.program, SM_FLAG, d, csj, 1, nj, flags, SM_FLAG_FLOAT_BELOW)
    tab.append(ss)
    tab.append(nb)
    tab.append(nj)


def _f_oneway(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.f_oneway(*samples, axis=0, equal_var=True, nan_policy='propagate', keepdims=False): the one-way ANOVA
    (f_classif's body over the k samples' blocked column statistics) or Welch's, the F tail by core/tails_d64.mojo.
    The samples broadcast apart from the reduced axes (SciPy's decorator), each keeping its own reduced extents."""
    var k = _sample_count(a)
    if k < 2:
        raise Error("TypeError: At least two samples are required; got " + String(k) + ".")
    var policy = q[unsafe_offset=_Q_NAN_POLICY]
    var s = _samples_of(a, q, k, False)
    var d = s.d
    var names: List[String] = [String("statistic"), String("pvalue")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    if d == 0:
        _ = fields.alloc(0, s.shape)
        _ = fields.alloc(1, s.shape)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var cs = prog.alloc(k * SM_CS_ROWS * d)
    var tab = List[Int](capacity=3 * k)
    var nanf = prog.work(k * d)
    for j in range(k):  # driver-loop: over the samples (one block-statistics pass each)
        owners.append(s.addrs[j])
        var xo = enc_input(prog, _count(s.dims[j]), j)
        var z = _laid(prog, xo, s.srcs[j], s.plans[j], False)
        _sample_columns(prog, z, s.plans[j].n, d, cs + j * SM_CS_ROWS * d, nanf + j * d, tab)
    var tw = prog.put_ints(tab)
    var res = prog.work(3 * d)
    # the classic or Welch's formula is the stage's op word (a compile-time choice in the unit)
    var anova_kind = SM_ANOVA if q[unsafe_offset=_Q_EQUAL_VAR] != 0 else SM_ANOVA_WELCH
    var weights = prog.work(k * d) if anova_kind == SM_ANOVA_WELCH else 0
    prep_program_stage(prog.program, anova_kind, d, cs, k, d, tw, weights, 1 if policy == _NP_OMIT else 0, res)
    var o_stat = prog.alloc(2 * d)
    var o_p = prog.alloc(2 * d)
    prep_program_stage(prog.program, SM_FIN_F, d, res, d, o_stat, o_p)
    var nanw = _fsum_tree(prog, nanf, k * d)
    lent.put(fields, 0, s.shape, o_stat)
    lent.put(fields, 1, s.shape, o_p)
    var ran = lent.run(prog, owners, fields)
    if policy == _NP_RAISE:
        _refuse_if(ran.address(), nanw, "ValueError: The input contains nan values")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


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
    holding a zero margin at its first such index (the other indexes 0). Read only to word a refusal."""
    var r = len(dims)
    var off = 0
    var last = -1
    var at = 0
    var first_zero = False
    for k in range(r):  # driver-loop: over the table's axes (its structure)
        for i in range(dims[k]):  # driver-loop: over the axis's categories (only on the refusal path)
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


@fieldwise_init
struct _TableStages(Copyable, Movable):
    """A contingency table's stages in one program: where their answers stand in its arena (the statistic, the p-value and
    the expected counts, binary64; the total, the refusals' flags and the margins, float32), the table's size and degrees
    of freedom."""
    var o_stat: Int
    var o_p: Int
    var o_ex: Int
    var totw: Int
    var negw: Int
    var zerow: Int
    var marg: Int
    var size: Int
    var dof: Int


struct _Contingency(Movable):
    """A contingency table's own run and where its answers stand in the run's arena."""
    var ran: FnProgRun
    var at: _TableStages

    def __init__(out self, var ran: FnProgRun, var at: _TableStages):
        self.ran = ran^
        self.at = at^


def _lambda_given(q: FnIntPtr, f: FnF64Ptr) -> Float64:
    """The power of the request's lambda_: None is Pearson's, a number, a member of the family by name."""
    if q[unsafe_offset=_Q_LAMBDA_FORM] == 1:
        return f[unsafe_offset=_F_LAMBDA]
    if q[unsafe_offset=_Q_LAMBDA_FORM] == 2:
        return _lambda_of(q[unsafe_offset=_Q_LAMBDA_CODE])
    return 1.0


def _chi2_contingency(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.chi2_contingency(observed, correction=True, lambda_=None, *, method=None): the expected counts of
    independence (the product of the margins over the total to the power ndim - 1), Yates' correction for one degree of
    freedom, the power-divergence statistic of lambda_ (chi2's cell for Pearson's), the chi-square tail."""
    var oa = _first_array(a, q)
    var resampled = q[unsafe_offset=_Q_RESAMPLE] != 0
    if resampled:
        if len(oa.dims) != 2:
            raise Error("ValueError: chi2_contingency: `method` is only compatible with two-way tables.")
        if q[unsafe_offset=_Q_CORRECTION] != 0:
            raise Error("ValueError: `correction=True` is not compatible with `method`.")
        if q[unsafe_offset=_Q_LAMBDA_FORM] != 0:
            raise Error("ValueError: `lambda_` is not compatible with `method`.")
    var names: List[String] = [String("statistic"), String("pvalue"), String("dof"), String("expected_freq")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_I64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var c = _contingency(lent, fields, a[unsafe_offset=_A_FIRST], oa.dims, q[unsafe_offset=_Q_CORRECTION] != 0, _lambda_given(q, f),
                         _TABLE_NOTHING if resampled else _TABLE_ALL)
    if resampled:
        var expected = List[D64]()
        for i in range(c.at.size):  # small-loop(the table's cells)
            expected.append(_read_d(c.ran.address(), c.at.o_ex + 2 * i))
        _chi2_resampled(q[unsafe_offset=_Q_RESAMPLE], oa, expected, c.at.dof, result)
    _ = c^  # read above
    if not resampled:
        _mint(result, fields)


def _chi2_resampled(handle: Int, oa: FnArray, expected: List[D64], dof: Int, result: Int) raises:
    """chi2_contingency's `method`: Pearson's statistic over the tables that the rearrangements of the observations' columns make, all of
    the observed margins. A MonteCarloMethod draws such tables too (SciPy's random_table: the same law), and is never exact."""
    var rs: StResample = seam_split_resample_of_handle(handle, True, "chi2_contingency")
    var rows = oa.dims[0]
    var cols = oa.dims[1]
    # (the counts make the observations that are rearranged, so the host reads them: a table on the device comes home, counted)
    var home = StatsLent.home[DType.float32](oa.address, rows * cols)
    var cells = f5_singles(Int(home.unsafe_ptr()) if len(home) > 0 else oa.address)
    var upto = List[Int]()
    var total = 0
    for i in range(rows * cols):  # small-loop(the table's cells)
        var v = Float64(cells[unsafe_offset=i])
        if v != Float64(Int(v)) or v > 1.0e9:
            raise Error("ValueError: chi2_contingency: with `method` the table holds counts, whole numbers")
        total += Int(v)
        upto.append(total)
    _ = len(home)  # read above
    if total < 1 or total > 1 << 24:
        raise Error("ValueError: chi2_contingency: with `method` the table holds between 1 and 16777216 observations, got " + String(total))
    var prog = EncProgram(xprep_r3("work"))
    var uptow = prog.put_ints(upto)
    var expw = _words(prog, expected)
    var r = prog.work(total)
    var col = prog.work(total)
    prep_program_stage(prog.program, SN_CELLS, total, uptow, rows * cols, cols, r, col)
    var w = NullOf(SNN_CHI2, r, col, total, 0, 1, rows, cols, expw, rows * cols)
    var stat = observed(prog, w, -1)
    var tail = permuted_tail(prog, w, stat, 2, rs, False, "chi2_contingency")
    var owners = List[Int]()
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var names: List[String] = [String("statistic"), String("pvalue"), String("expected_freq")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    _copy_words(fields.alloc(0, scalar), ran.address(), stat, 2)
    _copy_words(fields.alloc(1, scalar), ran.address(), tail.pvalue, 2)
    fields.fields.append(field_i64("dof", dof))
    var table = f5_floats(fields.alloc(2, oa.dims))
    for i in range(rows * cols):  # small-loop(the table's cells)
        table[unsafe_offset=i] = dv(expected[i])
    _ = ran^  # read above
    _mint(result, fields)


def _table_dims(given: List[Int]) -> List[Int]:
    """A table's extents (a scalar is one count)."""
    var dims = given.copy()
    if len(dims) == 0:
        dims.append(1)
    return dims^


def _table_stages(mut prog: EncProgram, xo: Int, dims: List[Int], correction: Bool, lam: Float64) raises -> _TableStages:
    """chi2_contingency's stages over the float32 counts at arena `xo`, of extents `dims` (at least one axis): its own
    run's (`_contingency`), or a further part of a program that made the counts (median_test)."""
    var size = _count(dims)
    if size == 0:
        raise Error("ValueError: No data; `observed` has size 0.")
    var r = len(dims)
    var sum_shape = 0
    for k in range(r):  # small-loop(the table's axes)
        sum_shape += dims[k]
    var dof = size - sum_shape + r - 1
    var kind = SM_CT_POW
    if lam == 1.0:
        kind = SM_CT_PEARSON
    elif lam == 0.0:
        kind = SM_CT_LOG
    elif lam == -1.0:
        kind = SM_CT_MODLOG
    var yates = dof == 1 and correction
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
    var zerow = _flag_word(prog, marg, 1, 0, sum_shape, SM_FLAG_ZERO)
    var lw: List[Float64] = [lam]
    var lamw = prog.put_floats(lw)
    var ex = prog.work(size)
    var term = prog.work(size)
    prep_program_stage(prog.program, kind, size, xo, r, dw_, marg, totw, ex, term, 1 if yates else 0, lamw)
    var statw = _fsum_tree(prog, term, size)
    var o_stat = prog.alloc(2)
    var o_p = prog.alloc(2)
    var o_ex = prog.alloc(2 * size)
    prep_program_stage(prog.program, SM_FIN_CHI2, 1, statw, dof, o_stat, o_p)
    prep_program_stage(prog.program, SM_WIDEN, size, ex, o_ex)
    return _TableStages(o_stat, o_p, o_ex, totw, negw, zerow, marg, size, dof)


#: what `_contingency` answers in the call's fields: nothing (its caller reads the run), chi2_contingency's four, or the expected
#: counts alone
comptime _TABLE_NOTHING = 0
comptime _TABLE_ALL = 1
comptime _TABLE_EXPECTED = 2
#: contingency.association of a two-way table: this plus its method (0 'cramer', 1 'tschuprow', 2 'pearson')
comptime _TABLE_PHI = 3


def _contingency(mut lent: StatsLent, mut fields: FnResult, address: Int, given: List[Int], correction: Bool, lam: Float64, answers: Int,
                 refuses: Bool = True) raises -> _Contingency:
    """The run of chi2_contingency over the float32 counts at `address`, of extents `given` (lane w765: named, for
    contingency.association and contingency.expected_freq; the same stages in the same order), with SciPy's refusals of a
    negative count and of a zero expected count unless not `refuses` (expected_freq has neither). `answers`: _TABLE_*."""
    var dims = _table_dims(given)
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [address]
    var xo = enc_input(prog, _count(dims), 0)
    var at = _table_stages(prog, xo, dims, correction, lam)
    if answers == _TABLE_ALL:
        var scalar = List[Int]()
        lent.put(fields, 0, scalar, at.o_stat)
        lent.put(fields, 1, scalar, at.o_p)
        # (a number of the table's shape alone)
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fields.alloc(2, scalar))[] = Int64(at.dof)
        lent.put(fields, 3, given, at.o_ex)
    elif answers == _TABLE_EXPECTED:
        lent.put(fields, 0, given, at.o_ex)
    elif answers >= _TABLE_PHI:
        var measure = answers - _TABLE_PHI
        var by: List[D64] = [dfrom_int(min(dims[0], dims[1]) - 1)]
        if measure == 1:
            by[0] = dsqrt(dmul(dfrom_int(dims[0] - 1), dfrom_int(dims[1] - 1)))
        var byw = _words(prog, by)
        var o = prog.alloc(2)
        prep_program_stage(prog.program, FI_BASE + FI_PHI, 1, at.o_stat, at.totw, byw, o, 1 if measure == 2 else 0)
        var scalar = List[Int]()
        lent.put(fields, 0, scalar, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    var total = _w32(arena, at.totw)
    if refuses:
        _refuse_if(arena, at.negw, "ValueError: All values in `observed` must be nonnegative.")
    if refuses and total == total and (total != Float32(0) or len(dims) == 1) and _w32(arena, at.zerow) > Float32(0):
        raise Error("ValueError: The internally computed table of expected frequencies has a zero element at "
            + _zero_position(arena, at.marg, dims) + ".")
    lent.land(ran)
    _ = len(owners)  # the caller's words, alive past the run
    return _Contingency(ran^, at^)


# ---------------------------------------------------------------- the entry


def stats_measures_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.measures.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SM_FN_ADDRESSES or np != SM_FN_INTS or nf != SM_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats measures entry: the request layout differs")
        if operation < 0 or operation >= SM_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown stats measures function " + String(operation))
        var r = _Request(aa, pp, ff)
        var q = r.q
        var f = r.f
        var lent = StatsLent()
        if operation == SM_FN_F_ONEWAY:
            lent.samples(r.a, SM_FN_ADDRESSES, _A_FIRST)
        else:
            lent.array(r.a, q, SM_FN_ADDRESSES, _A_FIRST, _Q_A_RANK, _Q_A_DTYPE, operation == SM_FN_PEARSONR_CI)
            lent.array(r.a, q, SM_FN_ADDRESSES, _A_SECOND, _Q_B_RANK, _Q_B_DTYPE, operation == SM_FN_PEARSONR_CI)
            if operation == SM_FN_PEARSONR_CI:
                lent.samples(r.a, SM_FN_ADDRESSES, _A_PAIR)
        var a = lent.words(r.a)
        if operation == SM_FN_PEARSONR:
            _pearsonr(lent, a, q, result)
        elif operation == SM_FN_SPEARMANR:
            _spearmanr(lent, a, q, result)
        elif operation == SM_FN_KENDALLTAU:
            _kendalltau(lent, a, q, result)
        elif operation == SM_FN_F_ONEWAY:
            _f_oneway(lent, a, q, result)
        elif operation == SM_FN_CHI2_CONTINGENCY:
            _chi2_contingency(lent, a, q, f, result)
        elif operation == SM_FN_DESCRIBE:
            _describe(lent, a, q, f, result)
        elif operation == SM_FN_SEM:
            _sem(lent, a, q, f, result)
        elif operation == SM_FN_IQR:
            _iqr(lent, a, q, f, result)
        elif operation == SM_FN_ZSCORE:
            _zscore(lent, a, q, f, result)
        else:
            _pearsonr_ci(lent, a, q, f, result)
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
