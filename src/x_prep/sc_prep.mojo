# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Count-data preprocessing as x_prep units (lane sc-prep-1, 2026-11-28): the row-total normalizer with a column
subset, the log transform, the clipped scaler, the variable-column recipes (seurat, cell_ranger, seurat_v3) and the
covariate regression.

References: Scanpy 1.10 `scanpy/preprocessing/_normalization.py` (`normalize_total`, `_normalize_data`),
`_simple.py` (`log1p`, `scale`, `regress_out`), `_highly_variable_genes.py` (`_highly_variable_genes_single_batch`,
`_highly_variable_genes_seurat_v3`, `_stats_seurat`, `_stats_cell_ranger`, `_subset_genes`); Cleveland and Devlin
1988 (loess, degree 2, tricube weights); numpy `percentile` (linear, `_lerp`) and `pinv`.

The units run in the prep lane's program model (x_prep/common.mojo): one source, the device launches one thread per
unit, the host column runs the same function over its pool, so CPU == GPU bit for bit by construction. Each unit's
loops run in ascending index order and that order is the fold order on every column. Every float a unit stores goes
through `st` (x_prep/common.mojo), every int word through `sti`.

Layouts. A dense X is n x d float32 row-major. A CSR X is INDPTR (n + 1 int words), INDICES and DATA (nnz words
each, int and float); a unit with a MODE word reads dense (0) or CSR (1). Per-batch gene arrays are b*d + g. The
column statistics read a gene-major, batch-ordered block G (dc genes x n rows, `sp_gather_*`): one program gathers
it block of genes after block of genes into the same device words, a memory bound only (every gene's units read
only its column, so the blocks change no bit), and each block's units write their genes' words of the whole-gene
result in place.

No unit walks every row or every gene on one thread where the work can be cut: the row order is a counting sort
over blocks of rows (THE ROW ORDER), ranks and the top-n choices come from sorted chunks (THE RANK, THE TOP-N
CHOICES). Each is an exact order or an exact count, so the words are those of the serial forms they replace.
"""
from checks.numerics import ftz, portable_log1pf
from x_prep.common import FP, IP, p, ld, raw, st, ldi, sti, is_nan, canonical_nan, canon, key
from x_prep.blocked import csr_dense_unit
from x_prep.prims import add, sub, mul, div, logf, expf, sqrtf
# lane w530-t20: the order-statistic bodies (one each) and the plain-array quantile family's two units
from x_prep.prims import quantile_lerp_frac, order_median
from x_prep.order_quantile import sp_order_gather_unit, sp_order_quantile_unit
from x_prep.utils_units import UT_N, run_ut_unit  # lane w818: scikit-learn's numerical utilities
# lane w550-a1: the special functions' element (the one body of special.<name>), FunctionTransformer's named functions
from core.special_scalar import special_expm1
from core.special_values import sp_value_f32, sp_arity, SP_END as SPECIAL_END
from x_prep.func_special_words import se_code_known
# audit w550-a1a / w550-a1b: the Session's one-argument element bodies (THE NAMED FUNCTIONS below), the CELLS only:
# checks/numerics.mojo's activation and transcendental bodies (the ones the tape's `_unary` and the import family's
# `imp_unary_value` call) and the import family's scalar cells (core/elementwise_cells.mojo, which imports
# checks/numerics and core/special_scalar alone): never autograd/ops.mojo or autograd/import_ops.mojo, whose op
# kernels and sequence/ops.mojo machinery the prep units have no use for
from std.math import floor, ceil
from checks.numerics import (
    identical_div, identical_tanh, identical_exp, identical_log, identical_sqrt, identical_sigmoid, identical_silu,
    identical_gelu_erf, identical_leaky_relu, identical_elu, identical_hardsigmoid, identical_hardswish,
    identical_clamp, identical_sin, identical_cos,
)
from core.elementwise_cells import identical_round_even, identical_abs, identical_signed_pow, unit_word
# audit w550-a1a: special.log_ndtr's element (the special tails' one body, core/tails_d64.mojo d_log_ndtr, as
# core/special_tails_eval.mojo `tails_eval` calls it: float64 words, rounded once to float32)
from std.memory import bitcast
from core.tails_d64 import d_log_ndtr
from core.d64_words import dcanon, dfrom_int, D64_NAN  # (lane w656: rankdata's float64 ranks)
from core.cast_in import f64_to_f32_bits, f32_to_f64_bits

#: The op range of these units (after lane sc-stats-1's 280 .. 290, x_prep/markers.mojo).
comptime SP_BASE = 300
comptime SP_N = 83 + UT_N

comptime SP_ZERO = SP_BASE + 0
comptime SP_INCLUDE = SP_BASE + 1
comptime SP_ROW_SUM = SP_BASE + 2
comptime SP_EXCL_RULE = SP_BASE + 3
comptime SP_MEDIAN_POS = SP_BASE + 4
comptime SP_SCALE_ROWS = SP_BASE + 5
comptime SP_LOG1P = SP_BASE + 6
comptime SP_ORDER = SP_BASE + 7
comptime SP_GATHER_DENSE = SP_BASE + 8
comptime SP_GATHER_CSR = SP_BASE + 9
comptime SP_SEG_STATS = SP_BASE + 10
comptime SP_SEG_CLIP = SP_BASE + 11
comptime SP_DISP = SP_BASE + 12
comptime SP_MINMAX = SP_BASE + 13
comptime SP_BIN_SEURAT = SP_BASE + 14
comptime SP_PERCENTILES = SP_BASE + 15
comptime SP_BIN_CR = SP_BASE + 16
comptime SP_BIN_STATS = SP_BASE + 17
comptime SP_RANK = SP_BASE + 18
comptime SP_GROUP_START = SP_BASE + 19
comptime SP_SCATTER = SP_BASE + 20
comptime SP_SEG_MEDIAN = SP_BASE + 21
comptime SP_ABSDEV = SP_BASE + 22
comptime SP_NORM_DISP = SP_BASE + 23
comptime SP_HV_CUT = SP_BASE + 24
comptime SP_COMBINE = SP_BASE + 25
comptime SP_HV_BATCH = SP_BASE + 26
comptime SP_V3_KEY = SP_BASE + 27
comptime SP_LOESS = SP_BASE + 28
comptime SP_COUNT = SP_BASE + 29
comptime SP_V3_CLIPVAL = SP_BASE + 30
comptime SP_V3_NORMVAR = SP_BASE + 31
comptime SP_V3_SELECT = SP_BASE + 32
comptime SP_V3_HV = SP_BASE + 33
comptime SP_SCAN_PART = SP_BASE + 34
comptime SP_SCAN_TOP = SP_BASE + 35
comptime SP_SCAN_FILL = SP_BASE + 36
comptime SP_COMPACT = SP_BASE + 37
comptime SP_COL_SELECT = SP_BASE + 38
comptime SP_CSR_SELECT = SP_BASE + 39
comptime SP_SCALE_APPLY = SP_BASE + 40
comptime SP_SCALE_CSR = SP_BASE + 41
comptime SP_PINV = SP_BASE + 42
comptime SP_DENSIFY = SP_BASE + 43
comptime SP_RESID = SP_BASE + 44
#: The rank's pairs and chunk sorts (lane sc-leftovers-1; THE RANK, below).
comptime SP_RANK_KEYS = SP_BASE + 45
comptime SP_RANK_SORT = SP_BASE + 46
#: The row order's block counts and their fold (lane sc-kernels-fix-1; THE ROW ORDER, below).
comptime SP_ORDER_COUNT = SP_BASE + 47
comptime SP_ORDER_FOLD = SP_BASE + 48
#: The sort keys of the two top-n choices that order by two words (lane sc-kernels-fix-1; THE TOP-N CHOICES).
comptime SP_HVB_KEYS = SP_BASE + 49
comptime SP_V3_KEYS = SP_BASE + 50
#: The per-block parts of seurat's range and bin statistics (lane sc-kernels-fix-1; THE GENE BLOCKS OF A BATCH).
comptime SP_MINMAX_PART = SP_BASE + 51
comptime SP_BIN_PART = SP_BASE + 52
#: The cytometry arcsinh and its inverse (lane sc-cyto-1; ArcsinhTransformer). The last two kinds of the range,
#: so every older kind's comptime compare comes first.
comptime SP_ASINH = SP_BASE + 53
comptime SP_SINH = SP_BASE + 54
#: scipy.stats.rankdata (lane flowsom-1, 2026-11-29): the ranks of every method on THE RANK's sorted chunks, and the
#: dense ranks from the run heads' prefix (below, THE RANKDATA). The last two kinds of the range, after every older one.
comptime SP_RANKDATA = SP_BASE + 55
comptime SP_RANKDATA_DENSE = SP_BASE + 56
#: The plain-array quantile family (lane w530-t20, 2026-12-22; x_prep/order_quantile.mojo): the gather of a permuted
#: array into contiguous lines, and the quantile / median of each line's sorted run (THE RANK's chunks, scattered).
#: The last two kinds of the range, after every older one.
comptime SP_ORDER_GATHER = SP_BASE + 57
comptime SP_ORDER_QUANTILE = SP_BASE + 58
#: FunctionTransformer (lane w550-a1, 2026-12-22; THE NAMED FUNCTIONS below): one kind per operation code of the
#: special functions' table (core/special_values.mojo SP_*, code 0 the identity), so a kernel never chooses among the
#: formulas by a run-time word (AGENTS.md part 6); then the strided row gather and the closeness flag of its
#: check_inverse. The last kinds of the range, after every older one.
comptime SP_FUNC_BASE = SP_BASE + 59
comptime SP_FUNC_CODES = SPECIAL_END
comptime SP_ROWS_STRIDED = SP_FUNC_BASE + SP_FUNC_CODES
comptime SP_CLOSE = SP_ROWS_STRIDED + 1
#: audit w550-a1a: the Session's element bodies as ONE kind (THE NAMED FUNCTIONS: the function a run-time word, as the
#: tape's own unary kernels read it, `op_imp_unary_fwd`); the last kind of the range
comptime SP_FUNC_NN = SP_CLOSE + 1
#: lane w818: the units of scikit-learn's numerical utilities (x_prep/utils_units.mojo UT_*, one kind each); the last
#: kinds of the range
comptime SP_UT_BASE = SP_FUNC_NN + 1
#: SP_RANKDATA's method words (scipy's names)
comptime SP_RD_AVERAGE = 0
comptime SP_RD_MIN = 1
comptime SP_RD_MAX = 2
comptime SP_RD_DENSE = 3
comptime SP_RD_ORDINAL = 4

#: Input layout words.
comptime SP_DENSE = 0
comptime SP_CSR = 1
#: Gather transforms (PRE).
comptime SP_PRE_NONE = 0
comptime SP_PRE_EXPM1 = 1
#: -0.0 -> +0.0 and one NaN word (`canon`): equal values get equal sort keys (rank_genes_groups' block)
comptime SP_PRE_CANON = 2
#: Variable-column flavors.
comptime SP_SEURAT = 0
comptime SP_CELL_RANGER = 1
comptime SP_SEURAT_V3 = 2
comptime SP_SEURAT_V3_PAPER = 3
#: Rows a scan block counts (`sp_scan_*`).
comptime SP_SCAN_BLOCK = 1024
#: Cell Ranger's percentile edges: 10, 15, .., 100 (19 edges, 20 bins).
comptime SP_CR_EDGES = 19

comptime _LN10 = Float32(2.3025851)
comptime _MAD_SCALE = Float32(0.6744898)  # scipy.stats.norm.ppf(0.75), statsmodels' `mad` normalization
comptime _MEAN_FLOOR = Float32(1.0e-12)    # Scanpy: mean[mean == 0] = 1e-12
comptime _F32_EPS = Float32(1.1920929e-07)


@always_inline
def is_sp_op(op: Int) -> Bool:
    return op >= SP_BASE and op < SP_BASE + SP_N


@always_inline
def _nan() -> Float32:
    return canonical_nan()


@always_inline
def _nan_to_num(v: Float32) -> Float32:
    """numpy `nan_to_num` on a float32: NaN -> 0 (infinities keep their order against every finite cut)."""
    if is_nan(v):
        return Float32(0)
    return v


@always_inline
def _log1p(x: Float32) -> Float32:
    return ftz(portable_log1pf(ftz(x)))


@always_inline
def expm1f(x: Float32) -> Float32:
    """exp(x) - 1 without cancellation: core/special_scalar.mojo `special_expm1`, the one float32 body."""
    return special_expm1(ftz(x))


@always_inline
def _row_lo(f: FP, indptr: Int, r: Int) -> Int:
    return ldi(f, indptr + r)


# ---------------------------------------------------------------- small helpers


def sp_zero_unit(t: Int, f: FP, q: IP):
    """q = [OUT, ONE]; t = word: OUT[t] = ONE (0 or 1) as a float."""
    f.unsafe_store(p(q, 0) + t, Float32(p(q, 1)))


def sp_include_unit(t: Int, f: FP, q: IP):
    """q = [IDX, EXCL]; t = i: EXCL[IDX[i]] = 0 (the column subset of the row totals; EXCL starts all ones)."""
    f.unsafe_store(p(q, 1) + ldi(f, p(q, 0) + t), Float32(0))


# ---------------------------------------------------------------- the row totals


def sp_row_sum_unit(t: Int, f: FP, q: IP):
    """q = [MODE, X, INDPTR, INDICES, n, d, EXCL, OUT]; t = row. OUT[t] = the row's sum over the columns c with
    EXCL[c] == 0 (EXCL < 0: every column), columns ascending (dense) or in stored order (CSR)."""
    var mode = p(q, 0)
    var X = p(q, 1)
    var d = p(q, 5)
    var excl = p(q, 6)
    var s = Float32(0)
    if mode == SP_DENSE:
        for c in range(d):
            if excl < 0 or raw(f, excl + c) == Float32(0):
                s = add(s, ld(f, X + t * d + c))
    else:
        var ix = p(q, 3)
        var lo = _row_lo(f, p(q, 2), t)
        var hi = _row_lo(f, p(q, 2), t + 1)
        for e in range(lo, hi):
            if excl < 0 or raw(f, excl + ldi(f, ix + e)) == Float32(0):
                s = add(s, ld(f, X + e))
    st(f, p(q, 7) + t, s)


def sp_excl_rule_unit(t: Int, f: FP, q: IP):
    """q = [MODE, X, INDPTR, INDICES, n, d, SUMS, FRAC, EXCL]; t = row. Scanpy's `exclude_highly_expressed`: a
    column holding more than FRAC (a float word) of this row's total SUMS[t] is marked EXCL[c] = 1. A column is
    marked by every row that finds it and every mark writes the same word 1.0, so the marks are the same whatever
    order the rows run in (EXCL starts with the caller's subset: 0 counted, 1 left out)."""
    var mode = p(q, 0)
    var X = p(q, 1)
    var d = p(q, 5)
    var cut = mul(ld(f, p(q, 6) + t), ld(f, p(q, 7)))
    var excl = p(q, 8)
    if mode == SP_DENSE:
        for c in range(d):
            if ld(f, X + t * d + c) > cut:
                f.unsafe_store(excl + c, Float32(1))
    else:
        var ix = p(q, 3)
        var lo = _row_lo(f, p(q, 2), t)
        var hi = _row_lo(f, p(q, 2), t + 1)
        for e in range(lo, hi):
            if ld(f, X + e) > cut:
                f.unsafe_store(excl + ldi(f, ix + e), Float32(1))


def sp_median_pos_unit(t: Int, f: FP, q: IP):
    """q = [S, n, OUT]; t = 0. S holds n totals sorted ascending (`sort_cols`, NaN last). OUT = the median of the
    totals above zero (numpy median: the mean of the two middle values), NaN when none is."""
    var S = p(q, 0)
    var n = p(q, 1)
    var lo = 0
    var hi = n
    while lo < hi:  # the first total above zero
        var mid = (lo + hi) // 2
        var v = ld(f, S + mid)
        if v > Float32(0) and not is_nan(v):
            hi = mid
        else:
            lo = mid + 1
    var a = lo
    var b = n
    while a < b:  # the first NaN after them
        var mid = (a + b) // 2
        if is_nan(raw(f, S + mid)):
            b = mid
        else:
            a = mid + 1
    var m = a - lo
    if m <= 0:
        f.unsafe_store(p(q, 2), _nan())
        return
    # lane w530-t20: x_prep/prims.mojo order_median, the one median body (the same words)
    st(f, p(q, 2), order_median(f, S + lo, m))


def sp_scale_rows_unit(t: Int, f: FP, q: IP):
    """q = [MODE, X, INDPTR, n, d, SUMS, TARGET, OUT]; t = row. Scanpy's `normalize_total`: the row's scale is
    total / TARGET, a zero scale counts as one (`axis_mul_or_truediv(..., allow_divide_by_zero=False)`: a row
    whose total is zero is left unchanged, also when the exclusion rule or the column subset leaves it no counted
    value), every value of the row (the left-out columns too) is divided by it.
    Dense: OUT is n x d; CSR: OUT is the row's stored values (the structure is the input's)."""
    var mode = p(q, 0)
    var X = p(q, 1)
    var d = p(q, 4)
    # oracle-3 (2026-12-05): the zero test is on the scale, after the division, as Scanpy's; before, a zero total
    # was made one BEFORE the division, so the row was multiplied by TARGET (x_prep d8ee5829cb, Scanpy 1.9's order)
    var s = div(ld(f, p(q, 5) + t), ld(f, p(q, 6)))
    if s == Float32(0):
        s = Float32(1)
    var o = p(q, 7)
    if mode == SP_DENSE:
        for j in range(d):
            st(f, o + t * d + j, div(ld(f, X + t * d + j), s))
    else:
        var lo = _row_lo(f, p(q, 2), t)
        var hi = _row_lo(f, p(q, 2), t + 1)
        for e in range(lo, hi):
            st(f, o + e, div(ld(f, X + e), s))


# ---------------------------------------------------------------- the log transform


def sp_log1p_unit(t: Int, f: FP, q: IP):
    """q = [X, LOGBASE, OUT]; t = value (dense: every value; CSR: the stored values, so log1p(0) = 0 keeps the
    structure). OUT = log1p(x), divided by the word LOGBASE (a float word offset) when it is not -1: the program
    builder writes logf(base) there once (bindings/prep_scprep_run.mojo `log1p_stage`; lane loop-audit-10, the
    unit took the logarithm of the same word once per value), so every column divides by the same word."""
    var y = _log1p(ld(f, p(q, 0) + t))
    if p(q, 1) >= 0:
        y = div(y, ld(f, p(q, 1)))
    st(f, p(q, 2) + t, y)


# ---------------------------------------------------------------- the cytometry arcsinh (lane sc-cyto-1)


# asinh(x / cofactor) is the standard transform of cytometry intensities (CyTOF cofactor 5, flow cytometry 150;
# flowCore `arcsinhTransform(a=0, b=1/cofactor, c=0)`, CATALYST and FlowSOM's `transform`). The two bodies below
# are written once and every column calls them (the device unit and the host column run the same unit). Each
# operation rounds through the identical prims (`add`, `mul`, `div`, `sqrtf`, `logf`, `expf`, `_log1p`), so the
# words are the same on every vendor and the host.

comptime _ASINH_BIG = Float32(4096.0)  # 2**12: above it log(2|v|) is asinh(|v|) to below half a float32 ulp
comptime _SINH_SMALL = Float32(22.0)   # fdlibm's sinh cut: below it the expm1 form, above it exp(|y|) / 2
comptime _LN2_SP = Float32(0.6931472)


@always_inline
def asinh_f32(v: Float32) -> Float32:
    """asinh(v): log1p(s + s^2 / (1 + sqrt(1 + s^2))) for s = |v| below 2**12 (the cancellation-free form of
    log(s + sqrt(s^2 + 1))), log(s) + ln 2 above it (s^2 would overflow; the dropped 1 / (4 s^2) is below half
    an ulp there), the sign of v restored by an exact negation. 0 and -0 return themselves (zeros stay zeros, so
    a CSR structure is kept), NaN returns the one quiet NaN word, +-inf return +-inf."""
    if is_nan(v):
        return canonical_nan()
    if v == Float32(0):
        return v
    var s = abs(v)
    var y: Float32
    if s >= _ASINH_BIG:
        y = add(logf(s), _LN2_SP)
    else:
        var s2 = mul(s, s)
        y = _log1p(add(s, div(s2, add(Float32(1), sqrtf(add(Float32(1), s2))))))
    return -y if v < Float32(0) else y


@always_inline
def sinh_f32(y: Float32) -> Float32:
    """sinh(y), the inverse of `asinh_f32`: with s = |y| and E = expm1(s), (E + E / (E + 1)) / 2 below 22
    (fdlibm's form, exact near 0), above it (w / 2) * w with w = exp(s / 2) (s / 2 and the halving are exact, so
    the product overflows only where sinh itself leaves float32, about s = 89.4). The sign of y restored by an
    exact negation; 0 and -0 return themselves; NaN returns the one quiet NaN word."""
    if is_nan(y):
        return canonical_nan()
    if y == Float32(0):
        return y
    var s = abs(y)
    var h: Float32
    if s < _SINH_SMALL:
        var e = expm1f(s)
        h = mul(Float32(0.5), add(e, div(e, add(e, Float32(1)))))
    else:
        var w = expf(mul(Float32(0.5), s))
        h = mul(mul(Float32(0.5), w), w)
    return -h if y < Float32(0) else h


def sp_asinh_unit(t: Int, f: FP, q: IP):
    """q = [X, COF, OUT]; t = value (dense: every value; CSR: the stored values, asinh(0) = 0 keeps the
    structure). OUT = asinh(x / cofactor), the cofactor the one float word COF (bindings/prep_scprep_run.mojo
    `asinh_stage`)."""
    st(f, p(q, 2) + t, asinh_f32(div(ld(f, p(q, 0) + t), ld(f, p(q, 1)))))


def sp_sinh_unit(t: Int, f: FP, q: IP):
    """q = [Y, COF, OUT]; t = value. OUT = sinh(y) * cofactor: `sp_asinh_unit`'s inverse. A NaN is stored as the
    one quiet NaN word, never multiplied (a vendor's multiply may return its own NaN word)."""
    var h = sinh_f32(ld(f, p(q, 0) + t))
    st(f, p(q, 2) + t, h if is_nan(h) else mul(h, ld(f, p(q, 1))))


# ---------------------------------------------------------------- THE NAMED FUNCTIONS (lane w550-a1)


# FunctionTransformer(func=<name>) applies one of Mojolearn's public element functions to every value of X: the
# one-argument functions of the special functions' table (core/special_values.mojo), each its own kind
# (SP_FUNC_BASE + its operation code; code 0 the identity, scikit-learn's func=None). The element is
# `sp_value_f32[CODE]`, the body `special.<name>` of a float32 array runs on every column (AGENTS.md "One body per
# operation"), so FunctionTransformer(func='log1p').transform(X) and special.log1p(X) give the same words. The words
# are read and stored as they are (no flush here: the element flushes where its body does), as the special entry's
# element (`_sp_element`) reads and stores them. A two-argument code is never emitted (the schema's spellings name
# one-argument functions only); its instance stores the quiet NaN word so that every kind of the range compiles.


def sp_func_unit[CODE: Int](t: Int, f: FP, q: IP):
    """q = [X, OUT]; t = value. OUT = func(X) for the function of operation CODE (code 0: the word itself)."""
    comptime arity = sp_arity(CODE)
    comptime if CODE == 0:
        f.unsafe_store(p(q, 1) + t, f.unsafe_load(p(q, 0) + t))
    elif arity == 1:
        f.unsafe_store(p(q, 1) + t, sp_value_f32[CODE](f.unsafe_load(p(q, 0) + t), Float32(0)))
    else:
        f.unsafe_store(p(q, 1) + t, canonical_nan())


# THE SESSION'S ELEMENTS (audit w550-a1a): FunctionTransformer's function word above the special functions' codes names
# one of the Session's one-argument element bodies, the bodies `Session.<name>` runs on every vendor and the host:
#   32 + k   the import family's unary kind k (autograd/import_ops.mojo IMP_*: the numbers the schema's spellings
#            hold), with its two float words (alpha / beta, min / max, the exponent; `ft_words`)
#   64 + j   the tape's unary op RELU + j (autograd/ops.mojo: relu, sigmoid, tanh, exp, log, sqrt)
#   80       NumPy's square, x * x (the prep units' own product, `mul`)
#   81       special.log_ndtr, the special tails' float64 body (core/tails_d64.mojo d_log_ndtr) of the word, rounded
#            once to float32, as special.log_ndtr answers a float32 array
#   128 + c  the elementwise special function of public code c (gamma, erfinv, cbrt, expi, j0 ..: the one-argument names of
#            core/special_elem_eval.mojo's table), a kind of its own that names its function in the op word
#            (x_prep/func_special.mojo; audit w760), not this unit's
# Each word runs the BODY the Session's op runs (checks/numerics.mojo identical_*, core/elementwise_cells.mojo's
# cells) with the same statements as the Session's dispatch (autograd/ops.mojo `_unary`, autograd/import_ops.mojo
# `imp_unary_value`); audit w550-a1b: through the cells only, so the prep units compile no op kernel of the tape or of
# the import family. The function is ONE run-time word every unit of the stage reads (uniform: no unit takes another
# branch than its neighbours), as the tape's unary kernel reads its kind; the special codes keep their own kinds.
comptime FT_GELU = 34
comptime FT_SILU = 37
comptime FT_LEAKY_RELU = 38
comptime FT_ELU = 39
comptime FT_HARD_SIGMOID = 40
comptime FT_HARD_SWISH = 41
comptime FT_CLIP = 42
comptime FT_ABS = 43
comptime FT_FLOOR = 44
comptime FT_CEIL = 45
comptime FT_ROUND = 46
comptime FT_SIN = 47
comptime FT_COS = 48
comptime FT_SIGN = 49
comptime FT_RECIPROCAL = 50
comptime FT_NOT = 51
comptime FT_POW_SCALAR = 52
comptime FT_RELU = 64
comptime FT_SIGMOID = 65
comptime FT_TANH = 66
comptime FT_EXP = 67
comptime FT_LOG = 68
comptime FT_SQRT = 69
comptime FT_SQUARE = 80
comptime FT_LOG_NDTR = 81
comptime FT_ELEM = 128
#: kw_args' key bits (x_prep/prep_schema_hooks.mojo `func_kw_args_hook`: each key's bit in the mask word; alpha, min
#: and exponent fill the first float word, beta and max the second)
comptime FT_KEY_ALPHA = 1
comptime FT_KEY_BETA = 2
comptime FT_KEY_MIN = 4
comptime FT_KEY_MAX = 8
comptime FT_KEY_EXPONENT = 16


def ft_code_known(code: Int) -> Bool:
    """Whether `code` is a function word of FunctionTransformer (0 the identity; a one-argument special code; a Session
    element above; an elementwise special function). Host side, once per construction."""
    if code == 0:
        return True
    if code >= FT_ELEM:
        return se_code_known(code - FT_ELEM)
    if code > 0 and code < SPECIAL_END:
        return sp_arity(code) == 1
    if code == FT_GELU or (code >= FT_SILU and code <= FT_POW_SCALAR):
        return True
    if code >= FT_RELU and code <= FT_SQRT:
        return True
    return code == FT_SQUARE or code == FT_LOG_NDTR


def ft_keys_taken(code: Int) -> Int:
    """The kw_args key bits function `code` takes (the Session method's own float parameters, by their names)."""
    if code == FT_LEAKY_RELU or code == FT_ELU:
        return FT_KEY_ALPHA
    if code == FT_HARD_SIGMOID:
        return FT_KEY_ALPHA | FT_KEY_BETA
    if code == FT_CLIP:
        return FT_KEY_MIN | FT_KEY_MAX
    if code == FT_POW_SCALAR:
        return FT_KEY_EXPONENT
    return 0


def ft_words(code: Int, mask: Int, a: Float64, b: Float64) raises -> Tuple[Float64, Float64]:
    """The two float words of function `code` from kw_args (`mask` its key bits, `a` / `b` its two given words): each
    keyword not given takes the Session method's default (leaky_relu alpha 0.01, elu alpha 1.0, hard_sigmoid alpha 0.2
    and beta 0.5, clip min / max None: no bound; hard_swish's fixed 1/6 and 1/2, ONNX HardSwish). pow_scalar's exponent
    has no default. Host side, once per call (a few compares)."""
    var x = a
    var y = b
    if code == FT_LEAKY_RELU:
        x = a if (mask & FT_KEY_ALPHA) != 0 else 0.01
    elif code == FT_ELU:
        x = a if (mask & FT_KEY_ALPHA) != 0 else 1.0
    elif code == FT_HARD_SIGMOID:
        x = a if (mask & FT_KEY_ALPHA) != 0 else 0.2
        y = b if (mask & FT_KEY_BETA) != 0 else 0.5
    elif code == FT_HARD_SWISH:
        x = Float64(identical_div(Float32(1), Float32(6)))
        y = 0.5
    elif code == FT_CLIP:
        x = a if (mask & FT_KEY_MIN) != 0 else -Float64.MAX
        y = b if (mask & FT_KEY_MAX) != 0 else Float64.MAX
        if x > y:
            raise Error("ValueError: FunctionTransformer: clip needs kw_args min <= max")
    elif code == FT_POW_SCALAR and (mask & FT_KEY_EXPONENT) == 0:
        raise Error("TypeError: FunctionTransformer: pow_scalar needs its exponent: pass kw_args={'exponent': value}")
    return (x, y)


def sp_func_nn_unit(t: Int, f: FP, q: IP):
    """q = [X, OUT, CODE, W]; t = value. OUT = the Session element of function word CODE (THE SESSION'S ELEMENTS) of
    X's word, its two float words at W (ld: the arena's words as the stage put them)."""
    var code = p(q, 2)
    var x = f.unsafe_load(p(q, 0) + t)
    var f0 = ld(f, p(q, 3))
    var f1 = ld(f, p(q, 3) + 1)
    var y = x
    if code == FT_RELU:
        y = x if x > 0 else Float32(0)
    elif code == FT_SIGMOID:
        y = ftz(identical_sigmoid(x))
    elif code == FT_TANH:
        y = ftz(identical_tanh(x))
    elif code == FT_EXP:
        y = ftz(identical_exp(x))
    elif code == FT_LOG:
        y = ftz(identical_log(x))
    elif code == FT_SQRT:
        y = ftz(identical_sqrt(x))
    elif code == FT_GELU:
        y = ftz(identical_gelu_erf(x))
    elif code == FT_SILU:
        y = ftz(identical_silu(x))
    elif code == FT_LEAKY_RELU:
        y = identical_leaky_relu(x, f0)
    elif code == FT_ELU:
        y = identical_elu(x, f0)
    elif code == FT_HARD_SIGMOID:
        y = identical_hardsigmoid(x, f0, f1)
    elif code == FT_HARD_SWISH:
        y = identical_hardswish(x, f0, f1)
    elif code == FT_CLIP:
        y = ftz(identical_clamp(x, f0, f1))
    elif code == FT_ABS:
        y = identical_abs(x)
    elif (code == FT_FLOOR or code == FT_CEIL or code == FT_ROUND) and x != x:
        y = x  # a NaN passes through as its own word, never a library's NaN
    elif code == FT_FLOOR:
        y = floor(x)
    elif code == FT_CEIL:
        y = ceil(x)
    elif code == FT_ROUND:
        y = identical_round_even(x)
    elif code == FT_SIN:
        y = ftz(identical_sin(x))
    elif code == FT_COS:
        y = ftz(identical_cos(x))
    elif code == FT_SIGN:
        if x != x:
            y = x
        elif x > Float32(0):
            y = Float32(1)
        elif x < Float32(0):
            y = Float32(-1)
        else:
            y = Float32(0)
    elif code == FT_RECIPROCAL:
        y = ftz(identical_div(Float32(1), x))
    elif code == FT_NOT:
        y = unit_word(x == Float32(0))
    elif code == FT_POW_SCALAR:
        y = identical_signed_pow(x, f0)
    elif code == FT_SQUARE:
        y = mul(x, x)
    elif code == FT_LOG_NDTR:
        var r = dcanon(d_log_ndtr(f32_to_f64_bits(UInt64(bitcast[DType.uint32](x)))))
        y = bitcast[DType.float32](f64_to_f32_bits(r))
    f.unsafe_store(p(q, 1) + t, y)


def sp_rows_strided_unit(t: Int, f: FP, q: IP):
    """q = [X, d, STEP, G]; t = r*d + c. G[t] = X[r*STEP, c]: rows 0, STEP, 2 STEP, ... of the row-major n x d X
    (numpy's X[::STEP]), the word as it is. FunctionTransformer's check_inverse sample."""
    var d = p(q, 1)
    var r = t // d
    var c = t - r * d
    f.unsafe_store(p(q, 3) + t, f.unsafe_load(p(q, 0) + r * p(q, 2) * d + c))


#: np.allclose's defaults as scikit-learn's `_allclose_dense_sparse` passes them (rtol 1e-7, atol 1e-9), cast to
#: float32 as NumPy 2 casts a Python float against a float32 array (NEP 50)
comptime _CLOSE_RTOL = Float32(1e-7)
comptime _CLOSE_ATOL = Float32(1e-9)
#: the largest finite float32: |x| <= it is false for an infinity and for NaN
comptime _F32_MAX = Float32(3.4028234663852886e38)


def sp_close_unit(t: Int, f: FP, q: IP):
    """q = [A, B, FLAG]; t = value. FLAG[0] = 1 when A[t] and B[t] are not close by np.isclose(A, B) (rtol 1e-7,
    atol 1e-9, equal_nan False, in float32): both finite and |A - B| > atol + rtol |B|, or either not finite and
    A != B (a NaN is never close). Every unit that writes FLAG writes the same word 1, so the flag is the same
    whichever units run and in whatever order; the caller zeroes it first (SP_ZERO)."""
    var a = ld(f, p(q, 0) + t)
    var b = ld(f, p(q, 1) + t)
    var close: Bool
    if not (abs(a) <= _F32_MAX) or not (abs(b) <= _F32_MAX):
        close = a == b
    else:
        close = abs(sub(a, b)) <= add(_CLOSE_ATOL, mul(_CLOSE_RTOL, abs(b)))
    if not close:
        f.unsafe_store(p(q, 2), Float32(1))


# ---------------------------------------------------------------- the gene-major block


# THE ROW ORDER (lane sc-kernels-fix-1, 2026-11-28). START[b] = the rows whose code is below b (START[B] = n) and
# PERM[START[b] ..] = the rows of batch b ascending: a stable counting sort of the rows by their batch code.
# Before, one unit per batch walked all n rows twice (B threads, n B steps, and one thread over every row when
# there is one batch; recoverable at this lane's parent sha). Now the rows are cut into blocks and every stage is
# one unit per block or per batch (`row_order_stage`, core/prep_scprep_run.mojo):
#   SP_ORDER_COUNT  one unit per block of rows: its rows counted per batch, CNT[blk*B + b];
#   SP_ORDER_FOLD   one unit per batch: CNT's column b turned into its exclusive prefix over the blocks (the
#                   batch's rows in earlier blocks), TOT[b] the batch's rows;
#   the int scan    START = the exclusive prefix of TOT (SP_SCAN_PART, SP_SCAN_TOP, SP_SCAN_FILL, below);
#   SP_ORDER        one unit per block: each of its rows written at START[b] + CNT[blk*B + b], counting on.
# A row's place is START[its batch] + the rows of its batch before it: one answer, the old units' words. One
# batch (CODES < 0): SP_ORDER alone, one unit per block of rows writing the identity.
# A block is `sp_order_block_len` rows: at least SP_SCAN_BLOCK and at least B, so the counters (blocks x B int
# words) stay within n + B words (a memory rule over the sizes of the input, every n and B alike).


@always_inline
def sp_order_block_len(groups: Int) -> Int:
    """Rows per block of the row order (THE ROW ORDER)."""
    return groups if groups > SP_SCAN_BLOCK else SP_SCAN_BLOCK


@always_inline
def sp_order_blocks(n: Int, groups: Int) -> Int:
    """Blocks of rows of the row order (at least one)."""
    var l = sp_order_block_len(groups)
    var b = (n + l - 1) // l
    return b if b > 1 else 1


def sp_order_count_unit(t: Int, f: FP, q: IP):
    """q = [CODES, n, B, CNT]; t = block of rows. CNT[t*B + b] = the block's rows whose code is b (int words; a
    code outside [0, B) is counted nowhere, as the old units placed no such row)."""
    var codes = p(q, 0)
    var n = p(q, 1)
    var k = p(q, 2)
    var cnt = p(q, 3) + t * k
    var l = sp_order_block_len(k)
    for b in range(k):
        sti(f, cnt + b, 0)
    var lo = t * l
    var hi = min(n, lo + l)
    for i in range(lo, hi):
        var c = ldi(f, codes + i)
        if c >= 0 and c < k:
            sti(f, cnt + c, ldi(f, cnt + c) + 1)


def sp_order_fold_unit(t: Int, f: FP, q: IP):
    """q = [CNT, NBLK, B, TOT]; t = batch b. CNT[blk*B + b] becomes the batch's rows in the blocks before blk
    (blocks ascending: a short pass over the block counts, the scan's middle step), TOT[b] = the batch's rows."""
    var cnt = p(q, 0)
    var nblk = p(q, 1)
    var k = p(q, 2)
    var acc = 0
    for blk in range(nblk):
        var at = cnt + blk * k + t
        var v = ldi(f, at)
        sti(f, at, acc)
        acc += v
    sti(f, p(q, 3) + t, acc)


def sp_order_unit(t: Int, f: FP, q: IP):
    """q = [CODES, n, B, START, PERM, CNT]; t = block of rows. Each row i of the block, ascending:
    PERM[START[b] + CNT[t*B + b]] = i for its batch b, CNT counting on (the block's own counters). CODES < 0: one
    batch, PERM the identity over the block (blocks of SP_SCAN_BLOCK rows); block 0 also writes START = [0, n]."""
    var codes = p(q, 0)
    var n = p(q, 1)
    var k = p(q, 2)
    var start = p(q, 3)
    var perm = p(q, 4)
    if codes < 0:
        if t == 0:
            sti(f, start, 0)
            sti(f, start + 1, n)
        var ilo = t * SP_SCAN_BLOCK
        var ihi = min(n, ilo + SP_SCAN_BLOCK)
        for i in range(ilo, ihi):
            sti(f, perm + i, i)
        return
    var cnt = p(q, 5) + t * k
    var l = sp_order_block_len(k)
    var lo = t * l
    var hi = min(n, lo + l)
    for i in range(lo, hi):
        var c = ldi(f, codes + i)
        if c >= 0 and c < k:
            var seen = ldi(f, cnt + c)
            sti(f, perm + ldi(f, start + c) + seen, i)
            sti(f, cnt + c, seen + 1)


@always_inline
def _pre(v: Float32, pre: Int) -> Float32:
    if pre == SP_PRE_EXPM1:
        return expm1f(v)
    if pre == SP_PRE_CANON:
        return canon(v)
    return v


def sp_gather_dense_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, c0, PERM, G, PRE]; t = c*n + pos. G[t] = pre(X[PERM[pos], c0 + c])."""
    var n = p(q, 1)
    var d = p(q, 2)
    var c = t // n
    var pos = t - c * n
    var row = ldi(f, p(q, 4) + pos)
    st(f, p(q, 5) + t, _pre(ld(f, p(q, 0) + row * d + p(q, 3) + c), p(q, 6)))


def sp_gather_csr_unit(t: Int, f: FP, q: IP):
    """q = [INDPTR, INDICES, DATA, n, c0, dc, PERM, G, PRE]; t = pos. Row PERM[pos]'s values of the columns
    [c0, c0 + dc) into G[c*n + pos]: zeros, each stored entry added in stored order (a repeated column sums, as
    SciPy's), then pre (expm1(0) = 0, so the zeros stay zeros)."""
    var n = p(q, 3)
    var c0 = p(q, 4)
    var dc = p(q, 5)
    var g = p(q, 7)
    var pre = p(q, 8)
    var row = ldi(f, p(q, 6) + t)
    for c in range(dc):
        f.unsafe_store(g + c * n + t, Float32(0))
    var lo = ldi(f, p(q, 0) + row)
    var hi = ldi(f, p(q, 0) + row + 1)
    var ix = p(q, 1)
    var data = p(q, 2)
    for e in range(lo, hi):
        var c = ldi(f, ix + e) - c0
        if c >= 0 and c < dc:
            var at = g + c * n + t
            f.unsafe_store(at, add(raw(f, at), ld(f, data + e)))
    if pre != SP_PRE_NONE:
        for c in range(dc):
            var at = g + c * n + t
            st(f, at, _pre(raw(f, at), pre))


@always_inline
def seg_sum(f: FP, base: Int, lo: Int, hi: Int, s_in: Float32) -> Float32:
    """s_in + the words base[lo .. hi), ascending (the first pass of every segment mean in this file and in
    x_prep/markers.mojo; a second range continues the fold through s_in)."""
    var s = s_in
    for i in range(lo, hi):
        s = add(s, ld(f, base + i))
    return s


@always_inline
def seg_ss(f: FP, base: Int, lo: Int, hi: Int, mean: Float32, s_in: Float32) -> Float32:
    """s_in + the squared deviations of base[lo .. hi) about `mean`, ascending (the second pass)."""
    var s = s_in
    for i in range(lo, hi):
        var e = sub(ld(f, base + i), mean)
        s = add(s, mul(e, e))
    return s


def sp_seg_stats_unit(t: Int, f: FP, q: IP):
    """q = [G, n, dc, START, NSEG, ALL, OUT, c0, d]; t = s*dc + c, s < NSEG + ALL. Segment s < NSEG is batch s's
    rows [START[s], START[s + 1]); s == NSEG (ALL = 1) is every row. Two passes (the mean, then the squared
    deviations, rows in batch order). OUT is the WHOLE-gene result (two segment-major blocks of NS x d words, NS =
    NSEG + ALL), written by every gene block of one program in place: OUT[s*d + c0 + c] the mean,
    OUT[NS*d + s*d + c0 + c] the variance with ddof 1 (Scanpy's `_get_mean_var`); no row: both NaN, one row: the
    variance NaN."""
    var G = p(q, 0)
    var n = p(q, 1)
    var dc = p(q, 2)
    var start = p(q, 3)
    var nseg = p(q, 4)
    var ns = nseg + p(q, 5)
    var s = t // dc
    var c = t - s * dc
    var lo = 0
    var hi = n
    if s < nseg:
        lo = ldi(f, start + s)
        hi = ldi(f, start + s + 1)
    var base = G + c * n
    var w = p(q, 8)  # the whole gene count: the stride of a segment's row in OUT
    var o = p(q, 6) + p(q, 7)  # OUT at this block's first gene
    var cnt = hi - lo
    if cnt <= 0:
        f.unsafe_store(o + s * w + c, _nan())
        f.unsafe_store(o + ns * w + s * w + c, _nan())
        return
    var mean = div(seg_sum(f, base, lo, hi, Float32(0)), Float32(cnt))
    st(f, o + s * w + c, mean)
    if cnt < 2:
        f.unsafe_store(o + ns * w + s * w + c, _nan())
        return
    var ss = seg_ss(f, base, lo, hi, mean, Float32(0))
    st(f, o + ns * w + s * w + c, div(ss, Float32(cnt - 1)))


def sp_seg_clip_unit(t: Int, f: FP, q: IP):
    """q = [G, n, dc, START, NSEG, CLIP, c0, d, OUT]; t = s*dc + c. Seurat v3's clipped sums over batch s's rows:
    x clipped at CLIP[s*d + c0 + c]. OUT is the whole-gene result (two blocks of NSEG x d words, written by every
    gene block of one program in place): OUT[s*d + c0 + c] the sum, OUT[NSEG*d + s*d + c0 + c] the sum of
    squares."""
    var G = p(q, 0)
    var n = p(q, 1)
    var dc = p(q, 2)
    var start = p(q, 3)
    var nseg = p(q, 4)
    var s = t // dc
    var c = t - s * dc
    var at = s * p(q, 7) + p(q, 6) + c  # the gene's word in a segment-major block of d
    var clip = ld(f, p(q, 5) + at)
    var lo = ldi(f, start + s)
    var hi = ldi(f, start + s + 1)
    var base = G + c * n
    var sm = Float32(0)
    var sq = Float32(0)
    for i in range(lo, hi):
        var v = ld(f, base + i)
        if v > clip:
            v = clip
        sm = add(sm, v)
        sq = add(sq, mul(v, v))
    st(f, p(q, 8) + at, sm)
    st(f, p(q, 8) + nseg * p(q, 7) + at, sq)


# ---------------------------------------------------------------- seurat and cell_ranger


def sp_disp_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, VAR, FLAVOR, OUTM, OUTD]; t = b*d + g. Scanpy: a zero mean becomes 1e-12; dispersion = var /
    mean; seurat: a zero dispersion is NaN, the dispersion its log and the mean log1p(mean)."""
    var m = ld(f, p(q, 0) + t)
    var v = ld(f, p(q, 1) + t)
    if m == Float32(0):
        m = _MEAN_FLOOR
    var disp = div(v, m)
    if p(q, 2) == SP_SEURAT:
        if disp == Float32(0):
            disp = _nan()
        elif not is_nan(disp):
            disp = logf(disp)
        m = _log1p(m)
    if is_nan(disp):
        f.unsafe_store(p(q, 4) + t, _nan())
    else:
        st(f, p(q, 4) + t, disp)
    st(f, p(q, 3) + t, m)


# THE GENE BLOCKS OF A BATCH (lane sc-kernels-fix-1, 2026-11-28). Seurat's range and bin statistics were one unit
# per batch, or per (batch, bin), walking all d genes (recoverable at this lane's parent sha). They are now a part
# stage of one unit per (batch, block of SP_SCAN_BLOCK genes) and a fold of one unit per batch, or per (batch,
# bin), over the blocks' words, blocks ascending (a short pass: d / SP_SCAN_BLOCK words).
#   the range   the minimum and maximum take a value only when it is strictly beyond the one held, genes
#               ascending, so a block's own extremes folded in block order are the serial walk's words.
#   the bins    each block adds its genes into its own counters per bin (genes ascending); the fold adds the
#               blocks' sums in block order. The sums are float32 folds, so THE FOLD ORDER CHANGES against the
#               serial walk when a batch has more than one block of genes (d > SP_SCAN_BLOCK): bits change, on
#               every column together (host and device run these units).


@always_inline
def sp_gene_blocks(d: Int) -> Int:
    """Blocks of SP_SCAN_BLOCK genes of one batch (at least one)."""
    var b = (d + SP_SCAN_BLOCK - 1) // SP_SCAN_BLOCK
    return b if b > 1 else 1


def sp_minmax_part_unit(t: Int, f: FP, q: IP):
    """q = [M, d, PART]; t = b*NBLK + blk (NBLK = `sp_gene_blocks(d)`). PART[2t], PART[2t + 1] = the minimum and
    maximum of the block's non-NaN means of batch b, genes ascending (NaN when it has none)."""
    var d = p(q, 1)
    var nblk = sp_gene_blocks(d)
    var b = t // nblk
    var blk = t - b * nblk
    var M = p(q, 0) + b * d
    var glo = blk * SP_SCAN_BLOCK
    var ghi = min(d, glo + SP_SCAN_BLOCK)
    var lo = _nan()
    var hi = _nan()
    for g in range(glo, ghi):
        var v = ld(f, M + g)
        if is_nan(v):
            continue
        if is_nan(lo) or v < lo:
            lo = v
        if is_nan(hi) or v > hi:
            hi = v
    f.unsafe_store(p(q, 2) + 2 * t, lo)
    f.unsafe_store(p(q, 2) + 2 * t + 1, hi)


def sp_minmax_unit(t: Int, f: FP, q: IP):
    """q = [PART, NBLK, OUT]; t = batch b. OUT[2b], OUT[2b + 1] = the minimum and maximum of batch b's non-NaN
    means: the blocks' extremes (SP_MINMAX_PART) folded in block order (THE GENE BLOCKS OF A BATCH)."""
    var nblk = p(q, 1)
    var part = p(q, 0) + 2 * t * nblk
    var lo = _nan()
    var hi = _nan()
    for blk in range(nblk):
        var a = raw(f, part + 2 * blk)
        var z = raw(f, part + 2 * blk + 1)
        if not is_nan(a) and (is_nan(lo) or a < lo):
            lo = a
        if not is_nan(z) and (is_nan(hi) or z > hi):
            hi = z
    f.unsafe_store(p(q, 2) + 2 * t, lo)
    f.unsafe_store(p(q, 2) + 2 * t + 1, hi)


def sp_bin_seurat_unit(t: Int, f: FP, q: IP):
    """q = [M, d, MINMAX, NBINS, BIN]; t = b*d + g. pandas `cut(mean, bins=NBINS)`: NBINS equal-width bins over
    [min, max], the lowest edge moved down by 0.1% of the range (a constant range: both ends moved by 0.1% of
    |min|, or 0.001), right-inclusive; BIN the bin index (an int word), -1 for a NaN mean."""
    var d = p(q, 1)
    var b = t // d
    var v = ld(f, p(q, 0) + t)
    if is_nan(v):
        sti(f, p(q, 4) + t, -1)
        return
    var mn = ld(f, p(q, 2) + 2 * b)
    var mx = ld(f, p(q, 2) + 2 * b + 1)
    var nb = p(q, 3)
    if mn == mx:
        var adj = mul(abs(mn), Float32(0.001)) if mn != Float32(0) else Float32(0.001)
        mn = sub(mn, adj)
        mx = add(mx, adj)
    else:
        var adj = mul(sub(mx, mn), Float32(0.001))
        var first = sub(mn, adj)
        var step = div(sub(mx, mn), Float32(nb))
        var below = 0
        if first < v:
            below = 1
        for i in range(1, nb):
            if add(mn, mul(Float32(i), step)) < v:
                below += 1
        sti(f, p(q, 4) + t, min(max(below - 1, 0), nb - 1))
        return
    var step = div(sub(mx, mn), Float32(nb))
    var below = 0
    for i in range(nb):
        if add(mn, mul(Float32(i), step)) < v:
            below += 1
    sti(f, p(q, 4) + t, min(max(below - 1, 0), nb - 1))


@always_inline
def _valid_count(f: FP, S: Int, d: Int) -> Int:
    """The non-NaN words of a block sorted NaN last: the first NaN's index."""
    var a = 0
    var b = d
    while a < b:
        var mid = (a + b) // 2
        if is_nan(raw(f, S + mid)):
            b = mid
        else:
            a = mid + 1
    return a


def sp_percentiles_unit(t: Int, f: FP, q: IP):
    """q = [S, d, OUT]; t = b*19 + k. numpy `percentile(mean, 10 + 5k)` (linear, `_lerp`) of batch b's sorted
    non-NaN means S[b*d ..]; NaN when there is none."""
    var d = p(q, 1)
    var b = t // SP_CR_EDGES
    var k = t - b * SP_CR_EDGES
    var S = p(q, 0) + b * d
    var m = _valid_count(f, S, d)
    if m == 0:
        f.unsafe_store(p(q, 2) + t, _nan())
        return
    var pos = div(mul(Float32(m - 1), Float32(10 + 5 * k)), Float32(100))
    var lo = Int(pos)
    if lo > m - 1:
        lo = m - 1
    var frac = sub(pos, Float32(lo))
    var hi = min(lo + 1, m - 1)
    var a = ld(f, S + lo)
    var c = ld(f, S + hi)
    # lane w530-t20: x_prep/prims.mojo quantile_lerp, the one interpolation body, through quantile_lerp_frac (1 - frac
    # formed only from frac >= 0.5: the statements this branch ran before; the same words)
    st(f, p(q, 2) + t, quantile_lerp_frac(a, c, frac))


def sp_bin_cr_unit(t: Int, f: FP, q: IP):
    """q = [M, d, PCT, BIN]; t = b*d + g. Cell Ranger's bins: edges -inf, the 19 percentiles, +inf, right-inclusive:
    BIN = the percentiles below the mean (0 .. 19), -1 for a NaN mean."""
    var d = p(q, 1)
    var b = t // d
    var v = ld(f, p(q, 0) + t)
    if is_nan(v):
        sti(f, p(q, 3) + t, -1)
        return
    var below = 0
    for k in range(SP_CR_EDGES):
        if ld(f, p(q, 2) + b * SP_CR_EDGES + k) < v:
            below += 1
    sti(f, p(q, 3) + t, below)


def sp_bin_part_unit(t: Int, f: FP, q: IP):
    """q = [D, BIN, d, NBINS, MEAN, PART, PASS]; t = b*NBLK + blk (NBLK = `sp_gene_blocks(d)`). The block's genes
    of batch b with a bin in [0, NBINS) and a non-NaN dispersion, genes ascending, added into the block's own two
    words per bin at PART[2*(t*NBINS + k)]: PASS 0 the count (an int word) and the sum; PASS 1 (the second word)
    the sum of squared deviations about MEAN[b*NBINS + k], the bin's mean of PASS 0's fold."""
    var d = p(q, 2)
    var nbins = p(q, 3)
    var nblk = sp_gene_blocks(d)
    var b = t // nblk
    var blk = t - b * nblk
    var D = p(q, 0) + b * d
    var B = p(q, 1) + b * d
    var mean = p(q, 4) + b * nbins
    var part = p(q, 5) + 2 * t * nbins
    var second = p(q, 6) != 0
    for k in range(nbins):
        if not second:
            sti(f, part + 2 * k, 0)
        f.unsafe_store(part + 2 * k + 1, Float32(0))
    var glo = blk * SP_SCAN_BLOCK
    var ghi = min(d, glo + SP_SCAN_BLOCK)
    for g in range(glo, ghi):
        var v = ld(f, D + g)
        var k = ldi(f, B + g)
        if k < 0 or k >= nbins or is_nan(v):
            continue
        var at = part + 2 * k
        if second:
            var e = sub(v, raw(f, mean + k))
            f.unsafe_store(at + 1, add(raw(f, at + 1), mul(e, e)))
        else:
            sti(f, at, ldi(f, at) + 1)
            f.unsafe_store(at + 1, add(raw(f, at + 1), v))


def sp_bin_stats_unit(t: Int, f: FP, q: IP):
    """q = [PART, d, NBINS, MEAN, CNT, AVG, DEV, PASS]; t = b*NBINS + k. Seurat's bin statistics over batch b's
    genes in bin k with a non-NaN dispersion, from the blocks' words (SP_BIN_PART), blocks ascending (THE GENE
    BLOCKS OF A BATCH). PASS 0: CNT[t] the bin's genes (an int word), MEAN[t] their mean (NaN for none), the
    word as it is. PASS 1: the standard deviation (ddof 1) from the blocks' squared deviations, then Scanpy's
    `_postprocess_dispersions_seurat`: a bin whose deviation is NaN (one gene) takes DEV = its mean, AVG = 0."""
    var d = p(q, 1)
    var nbins = p(q, 2)
    var nblk = sp_gene_blocks(d)
    var b = t // nbins
    var k = t - b * nbins
    var part = p(q, 0) + 2 * (b * nblk * nbins + k)
    var stride = 2 * nbins
    if p(q, 7) == 0:
        var total = 0
        var sm = Float32(0)
        for blk in range(nblk):
            total += ldi(f, part + blk * stride)
            sm = add(sm, raw(f, part + blk * stride + 1))
        sti(f, p(q, 4) + t, total)
        if total > 0:
            f.unsafe_store(p(q, 3) + t, div(sm, Float32(total)))
        else:
            f.unsafe_store(p(q, 3) + t, _nan())
        return
    var cnt = ldi(f, p(q, 4) + t)
    var avg = raw(f, p(q, 3) + t)
    var dev = _nan()
    if cnt > 1:
        var ss = Float32(0)
        for blk in range(nblk):
            ss = add(ss, raw(f, part + blk * stride + 1))
        dev = sqrtf(div(ss, Float32(cnt - 1)))
    if is_nan(dev):
        dev = avg
        avg = Float32(0)
    if is_nan(avg):
        f.unsafe_store(p(q, 5) + t, _nan())
    else:
        st(f, p(q, 5) + t, avg)
    if is_nan(dev):
        f.unsafe_store(p(q, 6) + t, _nan())
    else:
        st(f, p(q, 6) + t, dev)


# THE RANK (lane sc-leftovers-1, 2026-11-28). RANK[b*d + g] = the genes of batch b in g's group (GROUP < 0: one
# group) with a non-NaN key that sort before g's (ascending, or descending when DESC; equal keys, -0.0 == +0.0, by
# index), -1 for a NaN key or a group below zero. Before, one unit per gene counted the whole batch: d^2 work per
# batch (sp_rank_unit, recoverable at this lane's parent sha). Now three stages (`sp_rank_stages`,
# core/prep_scprep_run.mojo), split across every core and the device's threads:
#   SP_RANK_KEYS  one unit per gene: its (order word, gene) pair;
#   SP_RANK_SORT  one unit per chunk of a batch (at most SP_RANK_CHUNKS_MAX chunks of at least SP_RANK_CHUNK_MIN
#                 genes): the chunk heap-sorted by (excluded, group, order word, gene);
#   SP_RANK       one unit per gene: per chunk, the genes before it minus the genes of a lower group (two binary
#                 searches), summed over the batch's chunks.
# The rank is an exact count under a total order, so the words are the counted form's on every column and every
# chunk count: the bits do not change. Work per batch: d log d for the sorts, d x chunks x log(chunk) for the
# searches (a size rule: the chunk length grows with d so the chunk count stays bounded).
comptime SP_RANK_CHUNK_MIN = 1024
comptime SP_RANK_CHUNKS_MAX = 64


@always_inline
def sp_rank_chunk_len(d: Int) -> Int:
    """Genes per sorted chunk of a batch of `d` (module note, THE RANK)."""
    var wide = (d + SP_RANK_CHUNKS_MAX - 1) // SP_RANK_CHUNKS_MAX
    return wide if wide > SP_RANK_CHUNK_MIN else SP_RANK_CHUNK_MIN


@always_inline
def sp_rank_chunks(d: Int) -> Int:
    """Sorted chunks of a batch of `d` (at least one)."""
    var w = sp_rank_chunk_len(d)
    var c = (d + w - 1) // w
    return c if c > 1 else 1


@always_inline
def _rank_class(f: FP, kb: Int, grp: Int, gb: Int, g: Int) -> UInt64:
    """Gene g's (excluded, group) as one word: 1 << 32 for a NaN key or a group below zero (after every ranked
    gene), else its group (0 for one group)."""
    var mine = 0
    if grp >= 0:
        mine = ldi(f, gb + g)
    if is_nan(ld(f, kb + g)) or mine < 0:
        return UInt64(1) << 32
    return UInt64(UInt32(mine))


@always_inline
def _rank_order(value: Float32, desc: Bool) -> UInt32:
    """A value's order word: `key` with -0.0 folded to +0.0 (equal values tie), complemented when `desc`."""
    var x = value
    if x == Float32(0):
        x = Float32(0)
    var k = key(x)
    return ~k if desc else k


@always_inline
def _rank_word(f: FP, o: Int) -> UInt64:
    """A pair's (order word, gene) as one word."""
    var w = f.unsafe_bitcast[UInt32]()
    return (UInt64(w.unsafe_load(o)) << 32) | UInt64(w.unsafe_load(o + 1))


@always_inline
def _rank_less(f: FP, kb: Int, grp: Int, gb: Int, o: Int, cls: UInt64, word: UInt64) -> Bool:
    """The pair at word `o` sorts before the key (cls, word)."""
    var w = f.unsafe_bitcast[UInt32]()
    var c = _rank_class(f, kb, grp, gb, Int(w.unsafe_load(o + 1)))
    if c != cls:
        return c < cls
    return _rank_word(f, o) < word


def sp_rank_keys_unit(t: Int, f: FP, q: IP):
    """q = [KEY, d, DESC, PAIRS]; t = b*d + g. PAIRS[2t], PAIRS[2t + 1] = (order word, g): `key` of the value
    (-0.0 folded to +0.0, so equal values tie), complemented when DESC."""
    var d = p(q, 1)
    var g = t % d
    var w = f.unsafe_bitcast[UInt32]()
    w.unsafe_store(p(q, 3) + 2 * t, _rank_order(ld(f, p(q, 0) + t), p(q, 2) != 0))
    w.unsafe_store(p(q, 3) + 2 * t + 1, UInt32(g))


@always_inline
def _rank_sift(f: FP, kb: Int, grp: Int, gb: Int, base: Int, start: Int, n: Int):
    var w = f.unsafe_bitcast[UInt32]()
    var root = start
    while True:
        var child = 2 * root + 1
        if child >= n:
            return
        if child + 1 < n:
            var oc = base + 2 * (child + 1)
            if _rank_less(f, kb, grp, gb, base + 2 * child, _rank_class(f, kb, grp, gb, Int(w.unsafe_load(oc + 1))),
                          _rank_word(f, oc)):
                child += 1
        var oc2 = base + 2 * child
        if not _rank_less(f, kb, grp, gb, base + 2 * root,
                          _rank_class(f, kb, grp, gb, Int(w.unsafe_load(oc2 + 1))), _rank_word(f, oc2)):
            return
        var a0 = w.unsafe_load(base + 2 * root)
        var a1 = w.unsafe_load(base + 2 * root + 1)
        w.unsafe_store(base + 2 * root, w.unsafe_load(oc2))
        w.unsafe_store(base + 2 * root + 1, w.unsafe_load(oc2 + 1))
        w.unsafe_store(oc2, a0)
        w.unsafe_store(oc2 + 1, a1)
        root = child


def sp_rank_sort_unit(t: Int, f: FP, q: IP):
    """q = [KEY, GROUP, d, PAIRS]; t = b*C + c (C = `sp_rank_chunks(d)`). Chunk c of batch b's pairs heap-sorted
    ascending by (class, order word, gene) (module note, THE RANK). The order is total (the gene breaks every
    tie), so the sorted chunk has one answer."""
    var d = p(q, 2)
    var nc = sp_rank_chunks(d)
    var b = t // nc
    var c = t - b * nc
    var cl = sp_rank_chunk_len(d)
    var lo = c * cl
    var n = min(d - lo, cl)
    if n < 2:
        return
    var kb = p(q, 0) + b * d
    var grp = p(q, 1)
    var gb = grp + b * d
    var w = f.unsafe_bitcast[UInt32]()
    var base = p(q, 3) + 2 * (b * d + lo)
    var start = n // 2 - 1
    while start >= 0:
        _rank_sift(f, kb, grp, gb, base, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        var a0 = w.unsafe_load(base)
        var a1 = w.unsafe_load(base + 1)
        w.unsafe_store(base, w.unsafe_load(base + 2 * end))
        w.unsafe_store(base + 1, w.unsafe_load(base + 2 * end + 1))
        w.unsafe_store(base + 2 * end, a0)
        w.unsafe_store(base + 2 * end + 1, a1)
        _rank_sift(f, kb, grp, gb, base, 0, end)
        end -= 1


@always_inline
def _rank_lower(f: FP, kb: Int, grp: Int, gb: Int, base: Int, n: Int, cls: UInt64, word: UInt64) -> Int:
    """The pairs of a sorted chunk (n at word `base`) before the key (cls, word): a binary search."""
    var lo = 0
    var hi = n
    while lo < hi:
        var mid = (lo + hi) // 2
        if _rank_less(f, kb, grp, gb, base + 2 * mid, cls, word):
            lo = mid + 1
        else:
            hi = mid
    return lo


def sp_rank_unit(t: Int, f: FP, q: IP):
    """q = [KEY, GROUP, d, DESC, RANK, PAIRS]; t = b*d + g. RANK (an int word) as the module note, THE RANK,
    states, from the chunks SP_RANK_SORT left in PAIRS: per chunk, its pairs before g's minus its pairs of a lower
    class (a lower group)."""
    var d = p(q, 2)
    var b = t // d
    var g = t - b * d
    var kb = p(q, 0) + b * d
    var grp = p(q, 1)
    var gb = grp + b * d
    var cls = _rank_class(f, kb, grp, gb, g)
    if cls == (UInt64(1) << 32):
        sti(f, p(q, 4) + t, -1)
        return
    var word = (UInt64(_rank_order(ld(f, kb + g), p(q, 3) != 0)) << 32) | UInt64(UInt32(g))
    var nc = sp_rank_chunks(d)
    var cl = sp_rank_chunk_len(d)
    var r = 0
    for c in range(nc):  # small-loop(the batch's sorted chunks, at most SP_RANK_CHUNKS_MAX)
        var lo = c * cl
        var n = min(d - lo, cl)
        var base = p(q, 5) + 2 * (b * d + lo)
        r += _rank_lower(f, kb, grp, gb, base, n, cls, word)
        if cls != UInt64(0):  # (no class is below 0, one group's only one: nothing to search for)
            r -= _rank_lower(f, kb, grp, gb, base, n, cls, UInt64(0))
    sti(f, p(q, 4) + t, r)


def sp_group_start_unit(t: Int, f: FP, q: IP):
    """q = [KEY, GROUP, d, NG, START, PAIRS]; t = b*(NG + 1) + k. START[t] = batch b's genes with a non-NaN key
    whose group is in [0, k) (k = NG: all of them), the start of group k's run in the batch's sorted block: the
    pairs of the batch's sorted chunks (THE RANK, sorted by this KEY and GROUP) whose class is below k, one
    binary search per chunk (lane sc-kernels-fix-1; before, one unit per (batch, group) walked all d genes). An
    exact count: the same words."""
    var d = p(q, 2)
    var ng = p(q, 3)
    var b = t // (ng + 1)
    var k = t - b * (ng + 1)
    var kb = p(q, 0) + b * d
    var grp = p(q, 1)
    var cnt = _rank_before(f, kb, grp, grp + b * d, p(q, 5) + 2 * b * d, d, UInt64(UInt32(k)), UInt64(0))
    sti(f, p(q, 4) + t, cnt)


def sp_scatter_unit(t: Int, f: FP, q: IP):
    """q = [KEY, GROUP, RANK, d, NG, START, SEG]; t = b*d + g. SEG[b*d + START[b*(NG + 1) + group] + rank] = key:
    each group's keys in sorted order (unranked genes write nothing)."""
    var d = p(q, 3)
    var ng = p(q, 4)
    var b = t // d
    var r = ldi(f, p(q, 2) + t)
    if r < 0:
        return
    var grp = ldi(f, p(q, 1) + t)
    var at = ldi(f, p(q, 5) + b * (ng + 1) + grp)
    f.unsafe_store(p(q, 6) + b * d + at + r, raw(f, p(q, 0) + t))


def sp_seg_median_unit(t: Int, f: FP, q: IP):
    """q = [SEG, d, NG, START, OUT]; t = b*NG + k. The median of group k's sorted run in batch b (pandas median:
    the mean of the two middle values), NaN for an empty group."""
    var d = p(q, 1)
    var ng = p(q, 2)
    var b = t // ng
    var k = t - b * ng
    var lo = ldi(f, p(q, 3) + b * (ng + 1) + k)
    var hi = ldi(f, p(q, 3) + b * (ng + 1) + k + 1)
    var m = hi - lo
    if m <= 0:
        f.unsafe_store(p(q, 4) + t, _nan())
        return
    var S = p(q, 0) + b * d + lo
    # lane w530-t20: x_prep/prims.mojo order_median, the one median body (the same words)
    st(f, p(q, 4) + t, order_median(f, S, m))


def sp_absdev_unit(t: Int, f: FP, q: IP):
    """q = [D, BIN, MED, d, NG, OUT]; t = b*d + g. |D - its bin's median| (NaN for a NaN dispersion or no bin)."""
    var d = p(q, 3)
    var b = t // d
    var v = ld(f, p(q, 0) + t)
    var k = ldi(f, p(q, 1) + t)
    if is_nan(v) or k < 0:
        f.unsafe_store(p(q, 5) + t, _nan())
        return
    var med = ld(f, p(q, 2) + b * p(q, 4) + k)
    if is_nan(med):
        f.unsafe_store(p(q, 5) + t, _nan())
        return
    st(f, p(q, 5) + t, abs(sub(v, med)))


def sp_norm_disp_unit(t: Int, f: FP, q: IP):
    """q = [D, BIN, AVG, DEV, d, NG, FLAVOR, OUT]; t = b*d + g. The normalized dispersion (D - AVG) / DEV of the
    gene's bin; cell_ranger's DEV is the median absolute deviation over 0.6744898 (statsmodels `mad`)."""
    var d = p(q, 4)
    var b = t // d
    var v = ld(f, p(q, 0) + t)
    var k = ldi(f, p(q, 1) + t)
    if is_nan(v) or k < 0:
        f.unsafe_store(p(q, 7) + t, _nan())
        return
    var at = b * p(q, 5) + k
    var avg = ld(f, p(q, 2) + at)
    var dev = ld(f, p(q, 3) + at)
    if p(q, 6) == SP_CELL_RANGER:
        dev = div(dev, _MAD_SCALE)
    var r = div(sub(v, avg), dev)
    if is_nan(r):
        f.unsafe_store(p(q, 7) + t, _nan())
    else:
        st(f, p(q, 7) + t, r)


# THE TOP-N CHOICES (lane sc-kernels-fix-1, 2026-11-28). The three choices of the first NTOP genes each counted,
# per gene, the genes that come before it: one unit per gene walking all d (d^2 work; recoverable at this lane's
# parent sha). They now read the sorted chunks of THE RANK (SP_RANK_KEYS, SP_RANK_SORT over PAIRS; the builders
# are `sp_sorted_pairs`, core/prep_scprep_run.mojo): per gene one binary search per chunk, d log d in all.
# Each count is an exact count under the same order as before, so every HV word is the counted form's.
#   sp_hv_cut    fewer than NTOP non-NaN DN of the batch are ABOVE the gene's value: the pairs of the batch's
#                DN (descending) whose order word is below the value's.
#   sp_hv_batch  the gene's place in (NBAT descending, DN descending with NaN last, gene): SP_HVB_KEYS writes
#                the group word 2 (NB - NBAT) + (1 for a NaN DN) and the key DN (0 for a NaN); the place is
#                the pairs before the gene's in (group, key descending, gene).
#   sp_v3_hv     the gene's place in (median rank ascending with NaN last, NBAT descending, gene): SP_V3_KEYS
#                writes the group word 2 * rank (a median of integers: twice it is an integer; NaN: 2 d + 1)
#                and the key NBAT; the place is the pairs before the gene's in (group, key descending, gene).


@always_inline
def _rank_before(f: FP, kb: Int, grp: Int, gb: Int, pairs: Int, d: Int, cls: UInt64, word: UInt64) -> Int:
    """The pairs of one batch's sorted chunks (PAIRS at word `pairs`, d genes) before the key (cls, word): the
    sum of one binary search per chunk."""
    var nc = sp_rank_chunks(d)
    var cl = sp_rank_chunk_len(d)
    var r = 0
    for c in range(nc):  # small-loop(the batch's sorted chunks, at most SP_RANK_CHUNKS_MAX)
        var lo = c * cl
        r += _rank_lower(f, kb, grp, gb, pairs + 2 * lo, min(d - lo, cl), cls, word)
    return r


# THE RANKDATA (lane flowsom-1, 2026-11-29): scipy.stats.rankdata over B slices of L values each (one batch of THE
# RANK per slice), from the chunks SP_RANK_SORT left in PAIRS (one group; the order words of `_rank_order`, so -0.0
# ties +0.0 and NaN sorts after every value, outside the ranked class). For value v of slice b: LESS = the pairs of
# the slice before (v, index 0), UPTO = before (v, the largest index) = LESS plus the values equal to v, ORD =
# before (v, its own index), each the sum of one binary search per chunk (`_rank_before`): exact counts, so the words
# are the same on every column and at every chunk count. min = LESS + 1, max = UPTO, average = (LESS + 1 + UPTO) / 2,
# ordinal = ORD + 1. Dense: the first value of each run of equal values (ORD == LESS) marks HEADS[b L + LESS];
# after the int scan of HEADS, dense = its exclusive prefix at b L + LESS minus the one at b L, plus 1
# (SP_RANKDATA_DENSE). A NaN value ranks NaN; with POLICY 0 (scipy's 'propagate') every value of a slice holding a
# NaN ranks NaN (the slice's count of ranked values, START[2 b + 1] from SP_GROUP_START, below L). The ranks are
# float64 (scipy.stats.rankdata's dtype; lane w656, 2026-12-22, was float32 words, exact only while 2 L was below
# 2^24): every rank is an integer or a half, so the unit computes TWICE the rank as an exact integer (average:
# LESS + 1 + UPTO) and writes rank = twice / 2 as one binary64 word pair (`_put_rank`: the integer's exact double,
# its exponent lowered by one: integer operations only, the same word on the host and on every GPU, Apple's
# included, which has no float64 unit). Exact for every L below 2^52. The ranks are written straight into the
# answer's layout: with BY_COLUMN the slice b is column b of an (L, NB) array, so value g of slice b goes to
# g * NB + b (no transpose stage after the ranks).
# Audit w656a: SciPy 1.18's dtype is the input's floating type (scipy/stats/_stats_py.py `_rankdata`: dtype =
# xp_result_type(x, force_floating=True), the ranks cast to it), so a float32 `a` answers float32 ranks and every
# other dtype float64. WIDE (a stage word, the same for every unit of a call) chooses: 1 the binary64 pair (two words
# a rank), 0 one float32 word, that same exact double narrowed once to nearest-even by integer operations
# (core/cast_in.mojo `f64_to_f32_bits`): exact while twice the rank is below 2^24, then the float32 nearest the rank.
@always_inline
def _put_rank(f: FP, o: Int, twice: Int, wide: Int):
    """The rank twice / 2 (TWICE >= 1 an exact integer; 0 for NaN, a rank is never 0) at word `o`: WIDE nonzero, the
    float64 word pair (low, high); else one float32 word. dfrom_int is exact below 2^53 and halving a nonzero double
    lowers its exponent field by one."""
    var d = D64_NAN if twice == 0 else dfrom_int(twice) - (UInt64(1) << UInt64(52))
    var w = f.unsafe_bitcast[UInt32]()
    if wide != 0:
        w.unsafe_store(o, (d & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
        w.unsafe_store(o + 1, (d >> UInt64(32)).cast[DType.uint32]())
    else:
        w.unsafe_store(o, f64_to_f32_bits(d))


@always_inline
def _rank_at(t: Int, b: Int, g: Int, nb: Int, by_column: Int) -> Int:
    """The answer's element of value g of slice b (t = b*L + g): t itself, or g * NB + b with BY_COLUMN."""
    return g * nb + b if by_column != 0 else t


def sp_rankdata_unit(t: Int, f: FP, q: IP):
    """q = [KEY, L, METHOD, POLICY, PAIRS, START, OUT, LESSW, HEADS, NB, BY_COLUMN, WIDE]; t = b*L + g (module note,
    THE RANKDATA). OUT holds the ranks in the answer's layout: two words each with WIDE (float64), else one (float32).
    LESSW and HEADS (int words) are read and written only for METHOD dense."""
    var nl = p(q, 1)
    var b = t // nl
    var g = t - b * nl
    var kb = p(q, 0) + b * nl
    var wide = p(q, 11)
    var o = p(q, 6) + (1 + wide) * _rank_at(t, b, g, p(q, 9), p(q, 10))
    var method = p(q, 2)
    var v = ld(f, kb + g)
    if is_nan(v) or (p(q, 3) == 0 and ldi(f, p(q, 5) + 2 * b + 1) < nl):
        _put_rank(f, o, 0, wide)
        if method == SP_RD_DENSE:
            sti(f, p(q, 7) + t, -1)
        return
    var pb = p(q, 4) + 2 * b * nl
    var w = UInt64(_rank_order(v, False)) << 32
    var less = _rank_before(f, kb, -1, 0, pb, nl, UInt64(0), w)
    if method == SP_RD_MIN:
        _put_rank(f, o, 2 * (less + 1), wide)
        return
    if method == SP_RD_ORDINAL or method == SP_RD_DENSE:
        var own = _rank_before(f, kb, -1, 0, pb, nl, UInt64(0), w | UInt64(UInt32(g)))
        if method == SP_RD_ORDINAL:
            _put_rank(f, o, 2 * (own + 1), wide)
            return
        sti(f, p(q, 7) + t, less)
        if own == less:
            sti(f, p(q, 8) + b * nl + less, 1)
        return
    var upto = _rank_before(f, kb, -1, 0, pb, nl, UInt64(0), w | UInt64(0xFFFFFFFF))
    if method == SP_RD_MAX:
        _put_rank(f, o, 2 * upto, wide)
        return
    _put_rank(f, o, less + 1 + upto, wide)


def sp_rankdata_dense_unit(t: Int, f: FP, q: IP):
    """q = [L, LESSW, PFX, OUT, NB, BY_COLUMN, WIDE]; t = b*L + g. The dense rank from the exclusive prefix PFX of the
    run heads (module note, THE RANKDATA), written as sp_rankdata_unit writes a rank; a NaN rank (LESSW -1) keeps the
    NaN that unit wrote."""
    var nl = p(q, 0)
    var b = t // nl
    var less = ldi(f, p(q, 1) + t)
    if less < 0:
        return
    var at = p(q, 2) + b * nl
    var wide = p(q, 6)
    var o = p(q, 3) + (1 + wide) * _rank_at(t, b, t - b * nl, p(q, 4), p(q, 5))
    _put_rank(f, o, 2 * (ldi(f, at + less) - ldi(f, at) + 1), wide)


def sp_hv_cut_unit(t: Int, f: FP, q: IP):
    """q = [M, DN, d, NTOP, CUT, HV, PAIRS]; t = b*d + g. Scanpy's `_subset_genes` in batch b, HV an int word
    1 / 0. NTOP >= 0: the gene's nan_to_num(DN) is at least the NTOP-th largest non-NaN DN, i.e. fewer than NTOP
    non-NaN DN of the batch are above it (ties at the cut all kept, as Scanpy's `>= disp_cut_off`); PAIRS holds
    the batch's DN pairs in sorted chunks, descending, one group (THE TOP-N CHOICES). NTOP < 0: CUT[0..3] (float
    words min_mean, max_mean, min_disp, max_disp) as open bounds on the mean and nan_to_num(DN)."""
    var d = p(q, 2)
    var b = t // d
    var ntop = p(q, 3)
    var v = _nan_to_num(ld(f, p(q, 1) + t))
    var hv = False
    if ntop >= 0:
        # the non-NaN pairs (class 0) whose order word is below the value's: the DN above it (gene word 0 is
        # the lowest, so no pair of the value's own order word is counted)
        var kb = p(q, 1) + b * d
        var word = UInt64(_rank_order(v, True)) << 32
        var above = _rank_before(f, kb, -1, kb, p(q, 6) + 2 * b * d, d, UInt64(0), word)
        hv = above < ntop
    else:
        var cut = p(q, 4)
        var m = ld(f, p(q, 0) + t)
        hv = (m > ld(f, cut) and m < ld(f, cut + 1) and v > ld(f, cut + 2) and v < ld(f, cut + 3))
    sti(f, p(q, 5) + t, 1 if hv else 0)


def sp_combine_unit(t: Int, f: FP, q: IP):
    """q = [M, D, DN, HV, d, NB, OUTM, OUTD, OUTDN, NBAT]; t = g. Scanpy's batch merge: the mean over batches of
    the means, dispersions and normalized dispersions (NaN skipped, pandas `mean`), batches ascending; NBAT = the
    batches that selected the gene (an int word)."""
    var d = p(q, 4)
    var nb = p(q, 5)
    var g = t
    var nbat = 0
    comptime for which in range(3):
        var src = p(q, which)
        var cnt = 0
        var sm = Float32(0)
        for b in range(nb):
            var v = ld(f, src + b * d + g)
            if not is_nan(v):
                cnt += 1
                sm = add(sm, v)
        var dst = p(q, 6 + which) + g
        if cnt == 0:
            f.unsafe_store(dst, _nan())
        else:
            st(f, dst, div(sm, Float32(cnt)))
    for b in range(nb):
        nbat += ldi(f, p(q, 3) + b * d + g)
    sti(f, p(q, 9) + g, nbat)


def sp_hvb_keys_unit(t: Int, f: FP, q: IP):
    """q = [NBAT, DN, NB, GROUP, KEY]; t = g. The sort words of the batched selection (THE TOP-N CHOICES):
    GROUP[g] = 2 (NB - NBAT[g]) + (1 for a NaN DN) (an int word: more batches first, a NaN DN after the others of
    its batch count), KEY[g] = DN[g], 0 for a NaN (NaNs tie, so their order is the gene's)."""
    var v = ld(f, p(q, 1) + t)
    var group = 2 * (p(q, 2) - ldi(f, p(q, 0) + t))
    if is_nan(v):
        group += 1
        v = Float32(0)
    sti(f, p(q, 3) + t, group)
    st(f, p(q, 4) + t, v)


@always_inline
def _place(f: FP, kb: Int, gb: Int, pairs: Int, d: Int, g: Int) -> Int:
    """Gene g's place among the d genes sorted by (GROUP ascending, KEY descending, gene): the pairs before its
    own in the sorted chunks at PAIRS (every gene is ranked: no NaN key, no group below zero)."""
    var cls = _rank_class(f, kb, gb, gb, g)
    var word = (UInt64(_rank_order(ld(f, kb + g), True)) << 32) | UInt64(UInt32(g))
    return _rank_before(f, kb, gb, gb, pairs, d, cls, word)


def sp_hv_batch_unit(t: Int, f: FP, q: IP):
    """q = [NBAT, DN, M, d, NTOP, CUT, HV, GROUP, KEY, PAIRS]; t = g. Scanpy's batched selection. NTOP >= 0: the
    genes sorted by (NBAT descending, DN descending, NaN last; a stable sort: ties by index), the first NTOP
    selected: the gene's place in that order, read off the sorted chunks of SP_HVB_KEYS' words (THE TOP-N
    CHOICES). NTOP < 0: the cutoffs CUT on the merged mean and the merged DN with NaN as 0."""
    var d = p(q, 3)
    var ntop = p(q, 4)
    var g = t
    var hv = False
    if ntop >= 0:
        hv = _place(f, p(q, 8), p(q, 7), p(q, 9), d, g) < ntop
    else:
        var cut = p(q, 5)
        var m = ld(f, p(q, 2) + g)
        var v = _nan_to_num(ld(f, p(q, 1) + g))
        hv = (m > ld(f, cut) and m < ld(f, cut + 1) and v > ld(f, cut + 2) and v < ld(f, cut + 3))
    sti(f, p(q, 6) + g, 1 if hv else 0)


# ---------------------------------------------------------------- seurat_v3


def sp_v3_key_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, VAR, LX, LY]; t = b*d + g. A gene with variance above zero: LX = log10(mean), LY = log10(var);
    a constant gene: both NaN (Scanpy's `not_const`)."""
    var m = ld(f, p(q, 0) + t)
    var v = ld(f, p(q, 1) + t)
    if not (v > Float32(0)) or not (m > Float32(0)):
        f.unsafe_store(p(q, 2) + t, _nan())
        f.unsafe_store(p(q, 3) + t, _nan())
        return
    st(f, p(q, 2) + t, div(logf(m), _LN10))
    st(f, p(q, 3) + t, div(logf(v), _LN10))


@always_inline
def _det3(a: Float32, b: Float32, c: Float32, d: Float32, e: Float32, g: Float32, h: Float32, i: Float32,
          j: Float32) -> Float32:
    """The determinant of [[a, b, c], [d, e, g], [h, i, j]], the cofactors of the first row, left to right."""
    var c0 = sub(mul(e, j), mul(g, i))
    var c1 = sub(mul(d, j), mul(g, h))
    var c2 = sub(mul(d, i), mul(e, h))
    return add(sub(mul(a, c0), mul(b, c1)), mul(c, c2))


def sp_loess_unit(t: Int, f: FP, q: IP):
    """q = [LX, SY, SX, d, SPAN, EST, START]; t = b*d + g. The loess fit (degree 2, tricube weights, no robustness
    steps; Cleveland's direct surface) of LY on LX among batch b's non-NaN genes, evaluated at the gene's own LX.
    SX / SY: the batch's (LX, LY) pairs in ascending LX (SP_SCATTER by THE RANK of LX), its m = START[2 b + 1]
    non-NaN genes first. h = the distance to its q-th nearest neighbour (q = floor(SPAN * m), at least 3, at most
    m): the window of q consecutive sorted x around x0 found by a binary search on its first index (the nearer end
    wins, a tie to the left: the greedy walk's window), h the larger of its two end distances. Weights
    (1 - (|x - x0| / h)^3)^3 for |x - x0| < h (h = 0: the points at x0), u = (x - x0) / h, folded over that window
    in ascending x (lane sc-cyto-2, 2026-11-29: the window, not every gene of the batch; audit perf-audit-11 named
    the d^2 per batch; bits change: the fold order), the 3 x 3 weighted normal equations solved by Cramer's rule,
    EST = the intercept (a singular system: the weighted mean). A NaN LX (a constant gene): EST = 0 (Scanpy's
    `estimat_var` zeros).
    Not shared with STL's `op_stl_loess` (sequence/stl_grid.mojo): that is netlib stl's `stl_est`, degree 0 or 1
    on integer abscissae with a fixed window length, the 0.001 / 0.999 weight thresholds and robustness weights;
    this is degree 2 on real x with a span: a common body would change one of them, and both are windowed."""
    var d = p(q, 3)
    var b = t // d
    var x0 = ld(f, p(q, 0) + t)
    if is_nan(x0):
        st(f, p(q, 5) + t, Float32(0))
        return
    var SX = p(q, 2) + b * d
    var SY = p(q, 1) + b * d
    var m = ldi(f, p(q, 6) + 2 * b + 1)
    var qq = Int(mul(ld(f, p(q, 4)), Float32(m)))
    if qq < 3:
        qq = 3
    if qq > m:
        qq = m
    # the window [s, s + qq): the first start whose left end is no farther than the point past its right end
    var lo = 0
    var hi = m - qq
    while lo < hi:
        var mid = (lo + hi) // 2
        if sub(x0, ld(f, SX + mid)) > sub(ld(f, SX + mid + qq), x0):
            lo = mid + 1
        else:
            hi = mid
    var wl = lo
    var wr = lo + qq - 1
    var hl = sub(x0, ld(f, SX + wl))
    var hr = sub(ld(f, SX + wr), x0)
    var h = hl if hl > hr else hr
    if h == Float32(0):
        # every point at x0 counts (the old scan's dist == 0 test over the whole batch)
        while wl > 0 and ld(f, SX + wl - 1) == x0:
            wl -= 1
        while wr + 1 < m and ld(f, SX + wr + 1) == x0:
            wr += 1
    var s0 = Float32(0)
    var s1 = Float32(0)
    var s2 = Float32(0)
    var s3 = Float32(0)
    var s4 = Float32(0)
    var t0 = Float32(0)
    var t1 = Float32(0)
    var t2 = Float32(0)
    for k in range(wl, wr + 1):
        var x = ld(f, SX + k)
        var dist = abs(sub(x, x0))
        if h > Float32(0):
            if not (dist < h):
                continue
        elif dist != Float32(0):
            continue
        var w = Float32(1)
        var u = Float32(0)
        if h > Float32(0):
            u = div(sub(x, x0), h)
            var r = abs(u)  # dist / h: the one quotient, its sign off (rounding to nearest is symmetric)
            var c = sub(Float32(1), mul(mul(r, r), r))
            w = mul(mul(c, c), c)
        var y = ld(f, SY + k)
        var wu = mul(w, u)
        var wu2 = mul(wu, u)
        s0 = add(s0, w)
        s1 = add(s1, wu)
        s2 = add(s2, wu2)
        s3 = add(s3, mul(wu2, u))
        s4 = add(s4, mul(mul(wu2, u), u))
        t0 = add(t0, mul(w, y))
        t1 = add(t1, mul(wu, y))
        t2 = add(t2, mul(wu2, y))
    var det = _det3(s0, s1, s2, s1, s2, s3, s2, s3, s4)
    var est: Float32
    if det == Float32(0) or is_nan(det):
        est = div(t0, s0)
    else:
        est = div(_det3(t0, s1, s2, t1, s2, s3, t2, s3, s4), det)
    st(f, p(q, 5) + t, est)


def sp_count_unit(t: Int, f: FP, q: IP):
    """q = [START, OUT]; t = batch b. OUT[b] = START[b + 1] - START[b] (the batch's rows, an int word)."""
    sti(f, p(q, 1) + t, ldi(f, p(q, 0) + t + 1) - ldi(f, p(q, 0) + t))


def sp_v3_clipval_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, EST, NCNT, d, REGSTD, CLIP]; t = b*d + g. reg_std = sqrt(10^EST), clip = reg_std * sqrt(N_b) +
    mean (Scanpy's `clip_val`)."""
    var d = p(q, 3)
    var b = t // d
    var reg = sqrtf(expf(mul(ld(f, p(q, 1) + t), _LN10)))
    st(f, p(q, 4) + t, reg)
    st(f, p(q, 5) + t, add(mul(reg, sqrtf(Float32(ldi(f, p(q, 2) + b)))), ld(f, p(q, 0) + t)))


def sp_v3_normvar_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, REGSTD, SUM, SQ, NCNT, d, OUT]; t = b*d + g. Scanpy's `norm_gene_var`:
    (N mean^2 + sq - 2 sum mean) / ((N - 1) reg_std^2)."""
    var d = p(q, 5)
    var b = t // d
    var nn = Float32(ldi(f, p(q, 4) + b))
    var m = ld(f, p(q, 0) + t)
    var reg = ld(f, p(q, 1) + t)
    var num = sub(add(mul(nn, mul(m, m)), ld(f, p(q, 3) + t)), mul(mul(Float32(2), ld(f, p(q, 2) + t)), m))
    st(f, p(q, 6) + t, div(num, mul(sub(nn, Float32(1)), mul(reg, reg))))


def sp_v3_select_unit(t: Int, f: FP, q: IP):
    """q = [RANK, NV, d, NB, NTOP, OUTRANK, OUTNB, OUTVN]; t = g. Over the batches: OUTNB the batches where the
    gene's rank (descending normalized variance) is below NTOP, OUTRANK the median of those ranks (np.ma.median:
    the mean of the two middle values; NaN when none), OUTVN the mean normalized variance."""
    var d = p(q, 2)
    var nb = p(q, 3)
    var ntop = p(q, 4)
    var g = t
    var cnt = 0
    var sm = Float32(0)
    for b in range(nb):
        sm = add(sm, ld(f, p(q, 1) + b * d + g))
        if ldi(f, p(q, 0) + b * d + g) < ntop:
            cnt += 1
    st(f, p(q, 7) + g, div(sm, Float32(nb)))
    sti(f, p(q, 6) + g, cnt)
    if cnt == 0:
        f.unsafe_store(p(q, 5) + g, _nan())
        return
    var k1 = (cnt - 1) // 2
    var k2 = cnt // 2
    var v1 = 0
    var v2 = 0
    for b in range(nb):
        var r = ldi(f, p(q, 0) + b * d + g)
        if r >= ntop:
            continue
        var pos = 0
        for b2 in range(nb):
            var r2 = ldi(f, p(q, 0) + b2 * d + g)
            if r2 < ntop and (r2 < r or (r2 == r and b2 < b)):
                pos += 1
        if pos == k1:
            v1 = r
        if pos == k2:
            v2 = r
    st(f, p(q, 5) + g, mul(add(Float32(v1), Float32(v2)), Float32(0.5)))


def sp_v3_keys_unit(t: Int, f: FP, q: IP):
    """q = [RANK, NBAT, d, GROUP, KEY]; t = g. The sort words of seurat_v3's choice (THE TOP-N CHOICES):
    GROUP[g] = twice the median rank (the median of integer ranks is a whole or a half, so twice it is an integer
    and equal medians give equal words; an int word), 2 d + 1 for a NaN median (after every rank, which is below
    d); KEY[g] = NBAT[g] as a float."""
    var r = ld(f, p(q, 0) + t)
    var group = 2 * p(q, 2) + 1
    if not is_nan(r):
        group = Int(mul(r, Float32(2)))
    sti(f, p(q, 3) + t, group)
    st(f, p(q, 4) + t, Float32(ldi(f, p(q, 1) + t)))


def sp_v3_hv_unit(t: Int, f: FP, q: IP):
    """q = [RANK, NBAT, d, NTOP, HV, GROUP, KEY, PAIRS]; t = g. Scanpy's seurat_v3 choice: the genes sorted by
    (median rank ascending, NaN last; batches descending; a stable sort: ties by index), the first NTOP selected:
    the gene's place in that order, read off the sorted chunks of SP_V3_KEYS' words (THE TOP-N CHOICES)."""
    var place = _place(f, p(q, 6), p(q, 5), p(q, 7), p(q, 2), t)
    sti(f, p(q, 4) + t, 1 if place < p(q, 3) else 0)


# ---------------------------------------------------------------- prefix sums and column selection


def sp_scan_part_unit(t: Int, f: FP, q: IP):
    """q = [CNT, n, PART]; t = block. PART[t] = the sum of the int words CNT[t*1024 .. min(n, (t+1)*1024))."""
    var lo = t * SP_SCAN_BLOCK
    var hi = min(p(q, 1), lo + SP_SCAN_BLOCK)
    var s = 0
    for i in range(lo, hi):
        s += ldi(f, p(q, 0) + i)
    sti(f, p(q, 2) + t, s)


def sp_scan_top_unit(t: Int, f: FP, q: IP):
    """q = [PART, nb]; t = 0. PART becomes its exclusive prefix sums (nb = ceil(n / 1024) blocks: a short serial
    pass over the block sums, the scan's middle step)."""
    var acc = 0
    var part = p(q, 0)
    var nb = p(q, 1)
    for i in range(nb):
        var v = ldi(f, part + i)
        sti(f, part + i, acc)
        acc += v
    sti(f, part + nb, acc)


def sp_scan_fill_unit(t: Int, f: FP, q: IP):
    """q = [CNT, n, PART, OUT]; t = block. OUT[i] = the exclusive prefix sum of CNT at i; the last block also
    writes OUT[n] = the total (OUT is n + 1 int words, a CSR INDPTR)."""
    var n = p(q, 1)
    var lo = t * SP_SCAN_BLOCK
    var hi = min(n, lo + SP_SCAN_BLOCK)
    var acc = ldi(f, p(q, 2) + t)
    var cnt = p(q, 0)
    var o = p(q, 3)
    for i in range(lo, hi):
        sti(f, o + i, acc)
        acc += ldi(f, cnt + i)
    if hi == n:
        sti(f, o + n, acc)


def sp_compact_unit(t: Int, f: FP, q: IP):
    """q = [HV, POS, IDX, INV]; t = g. POS the exclusive prefix of HV (int words): a kept gene g writes IDX[POS[g]] =
    g and INV[g] = POS[g]; a dropped gene INV[g] = -1."""
    if ldi(f, p(q, 0) + t) != 0:
        var at = ldi(f, p(q, 1) + t)
        sti(f, p(q, 2) + at, t)
        sti(f, p(q, 3) + t, at)
    else:
        sti(f, p(q, 3) + t, -1)


def sp_col_select_unit(t: Int, f: FP, q: IP):
    """q = [X, d, IDX, k, OUT]; t = i*k + j. OUT[t] = X[i*d + IDX[j]] (the word as it is)."""
    var k = p(q, 3)
    var i = t // k
    var j = t - i * k
    f.unsafe_store(p(q, 4) + t, raw(f, p(q, 0) + i * p(q, 1) + ldi(f, p(q, 2) + j)))


def sp_csr_select_unit(t: Int, f: FP, q: IP):
    """q = [INDPTR, INDICES, DATA, INV, OPTR, OIDX, ODATA, CNT]; t = row. Without CNT (< 0) the row's kept entries
    are written at OPTR[t] in stored order, each column renumbered by INV; with CNT the unit is
    `sp_csr_count_unit` (one op for both passes: q[7] >= 0 counts)."""
    var lo = ldi(f, p(q, 0) + t)
    var hi = ldi(f, p(q, 0) + t + 1)
    var ix = p(q, 1)
    var inv = p(q, 3)
    if p(q, 7) >= 0:
        var c = 0
        for e in range(lo, hi):
            if ldi(f, inv + ldi(f, ix + e)) >= 0:
                c += 1
        sti(f, p(q, 7) + t, c)
        return
    var w = ldi(f, p(q, 4) + t)
    var data = p(q, 2)
    var oix = p(q, 5)
    var odata = p(q, 6)
    for e in range(lo, hi):
        var nc = ldi(f, inv + ldi(f, ix + e))
        if nc >= 0:
            sti(f, oix + w, nc)
            f.unsafe_store(odata + w, raw(f, data + e))
            w += 1


# ---------------------------------------------------------------- the clipped scaler


@always_inline
def _clip(var v: Float32, mv: Float32, both: Bool) -> Float32:
    if v > mv:
        return mv
    if both and v < -mv:
        return -mv
    return v


def sp_scale_apply_unit(t: Int, f: FP, q: IP):
    """q = [X, d, MEAN, STD, ZC, MAXV, OUT]; t = i*d + c (dense). (x - mean) / std (without the centring when ZC
    is 0); MAXV (a float word, -1: none) clips at +max_value, and at -max_value too when centred (Scanpy 1.10)."""
    var c = t % p(q, 1)
    var v = ld(f, p(q, 0) + t)
    var zc = p(q, 4) != 0
    if zc:
        v = sub(v, ld(f, p(q, 2) + c))
    v = div(v, ld(f, p(q, 3) + c))
    if p(q, 5) >= 0:
        v = _clip(v, ld(f, p(q, 5)), zc)
    st(f, p(q, 6) + t, v)


def sp_scale_csr_unit(t: Int, f: FP, q: IP):
    """q = [DATA, INDICES, STD, MAXV, OUT]; t = stored entry. The uncentred scale of a CSR value, x / std of its
    column, clipped at +max_value (MAXV, -1: none); the structure is the input's."""
    var v = div(ld(f, p(q, 0) + t), ld(f, p(q, 2) + ldi(f, p(q, 1) + t)))
    if p(q, 3) >= 0:
        v = _clip(v, ld(f, p(q, 3)), False)
    st(f, p(q, 4) + t, v)


# ---------------------------------------------------------------- covariate regression


def sp_pinv_unit(t: Int, f: FP, q: IP):
    """q = [EVAL, EVEC, m, P]; t = i*m + j. The pseudo-inverse of the symmetric Gram from its eigenpairs (x_prep
    `eigh`: EVAL descending, EVEC[c*m + r] component c of eigenvector r): P[i, j] = sum over r with
    EVAL[r] > EVAL[0] * m * eps of V[i, r] V[j, r] / EVAL[r], r ascending (numpy pinv's cut, float32 eps)."""
    var m = p(q, 2)
    var i = t // m
    var j = t - i * m
    var W = p(q, 0)
    var V = p(q, 1)
    var top = abs(ld(f, W))
    var tol = mul(mul(top, Float32(m)), _F32_EPS)
    var s = Float32(0)
    for r in range(m):
        var lam = ld(f, W + r)
        if lam > tol:
            s = add(s, div(mul(ld(f, V + i * m + r), ld(f, V + j * m + r)), lam))
    st(f, p(q, 3) + t, s)


def sp_resid_unit(t: Int, f: FP, q: IP):
    """q = [R, d, Z, k, COEF]; t = i*d + j. R[t] -= sum_l Z[i*k + l] * COEF[l*d + j], l ascending, in place (the
    residual of the gene's least-squares fit on the standardized covariates; each product rounded before its add)."""
    var d = p(q, 1)
    var k = p(q, 3)
    var i = t // d
    var j = t - i * d
    var acc = Float32(0)
    for l in range(k):
        acc = add(acc, mul(ld(f, p(q, 2) + i * k + l), ld(f, p(q, 4) + l * d + j)))
    st(f, p(q, 0) + t, sub(ld(f, p(q, 0) + t), acc))


def run_sp_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SP_ZERO:
        sp_zero_unit(t, f, q)
    comptime if OP == SP_INCLUDE:
        sp_include_unit(t, f, q)
    comptime if OP == SP_ROW_SUM:
        sp_row_sum_unit(t, f, q)
    comptime if OP == SP_EXCL_RULE:
        sp_excl_rule_unit(t, f, q)
    comptime if OP == SP_MEDIAN_POS:
        sp_median_pos_unit(t, f, q)
    comptime if OP == SP_SCALE_ROWS:
        sp_scale_rows_unit(t, f, q)
    comptime if OP == SP_LOG1P:
        sp_log1p_unit(t, f, q)
    comptime if OP == SP_ORDER:
        sp_order_unit(t, f, q)
    comptime if OP == SP_ORDER_COUNT:
        sp_order_count_unit(t, f, q)
    comptime if OP == SP_ORDER_FOLD:
        sp_order_fold_unit(t, f, q)
    comptime if OP == SP_GATHER_DENSE:
        sp_gather_dense_unit(t, f, q)
    comptime if OP == SP_GATHER_CSR:
        sp_gather_csr_unit(t, f, q)
    comptime if OP == SP_SEG_STATS:
        sp_seg_stats_unit(t, f, q)
    comptime if OP == SP_SEG_CLIP:
        sp_seg_clip_unit(t, f, q)
    comptime if OP == SP_DISP:
        sp_disp_unit(t, f, q)
    comptime if OP == SP_MINMAX:
        sp_minmax_unit(t, f, q)
    comptime if OP == SP_MINMAX_PART:
        sp_minmax_part_unit(t, f, q)
    comptime if OP == SP_BIN_PART:
        sp_bin_part_unit(t, f, q)
    comptime if OP == SP_BIN_SEURAT:
        sp_bin_seurat_unit(t, f, q)
    comptime if OP == SP_PERCENTILES:
        sp_percentiles_unit(t, f, q)
    comptime if OP == SP_BIN_CR:
        sp_bin_cr_unit(t, f, q)
    comptime if OP == SP_BIN_STATS:
        sp_bin_stats_unit(t, f, q)
    comptime if OP == SP_RANK:
        sp_rank_unit(t, f, q)
    comptime if OP == SP_RANK_KEYS:
        sp_rank_keys_unit(t, f, q)
    comptime if OP == SP_RANK_SORT:
        sp_rank_sort_unit(t, f, q)
    comptime if OP == SP_GROUP_START:
        sp_group_start_unit(t, f, q)
    comptime if OP == SP_SCATTER:
        sp_scatter_unit(t, f, q)
    comptime if OP == SP_SEG_MEDIAN:
        sp_seg_median_unit(t, f, q)
    comptime if OP == SP_ABSDEV:
        sp_absdev_unit(t, f, q)
    comptime if OP == SP_NORM_DISP:
        sp_norm_disp_unit(t, f, q)
    comptime if OP == SP_HV_CUT:
        sp_hv_cut_unit(t, f, q)
    comptime if OP == SP_COMBINE:
        sp_combine_unit(t, f, q)
    comptime if OP == SP_HV_BATCH:
        sp_hv_batch_unit(t, f, q)
    comptime if OP == SP_HVB_KEYS:
        sp_hvb_keys_unit(t, f, q)
    comptime if OP == SP_V3_KEYS:
        sp_v3_keys_unit(t, f, q)
    comptime if OP == SP_V3_KEY:
        sp_v3_key_unit(t, f, q)
    comptime if OP == SP_LOESS:
        sp_loess_unit(t, f, q)
    comptime if OP == SP_COUNT:
        sp_count_unit(t, f, q)
    comptime if OP == SP_V3_CLIPVAL:
        sp_v3_clipval_unit(t, f, q)
    comptime if OP == SP_V3_NORMVAR:
        sp_v3_normvar_unit(t, f, q)
    comptime if OP == SP_V3_SELECT:
        sp_v3_select_unit(t, f, q)
    comptime if OP == SP_V3_HV:
        sp_v3_hv_unit(t, f, q)
    comptime if OP == SP_SCAN_PART:
        sp_scan_part_unit(t, f, q)
    comptime if OP == SP_SCAN_TOP:
        sp_scan_top_unit(t, f, q)
    comptime if OP == SP_SCAN_FILL:
        sp_scan_fill_unit(t, f, q)
    comptime if OP == SP_COMPACT:
        sp_compact_unit(t, f, q)
    comptime if OP == SP_COL_SELECT:
        sp_col_select_unit(t, f, q)
    comptime if OP == SP_CSR_SELECT:
        sp_csr_select_unit(t, f, q)
    comptime if OP == SP_SCALE_APPLY:
        sp_scale_apply_unit(t, f, q)
    comptime if OP == SP_SCALE_CSR:
        sp_scale_csr_unit(t, f, q)
    comptime if OP == SP_PINV:
        sp_pinv_unit(t, f, q)
    comptime if OP == SP_DENSIFY:
        # q = [INDPTR, INDICES, DATA, d, OUT]; t = row: MultinomialNB's CSR -> dense body (x_prep/blocked.mojo)
        csr_dense_unit(t, f, q)
    comptime if OP == SP_RESID:
        sp_resid_unit(t, f, q)
    # lane sc-cyto-1: the last two kinds (ArcsinhTransformer), after every older one
    comptime if OP == SP_ASINH:
        sp_asinh_unit(t, f, q)
    comptime if OP == SP_SINH:
        sp_sinh_unit(t, f, q)
    # lane flowsom-1: rankdata, the last two kinds, after every older one
    comptime if OP == SP_RANKDATA:
        sp_rankdata_unit(t, f, q)
    comptime if OP == SP_RANKDATA_DENSE:
        sp_rankdata_dense_unit(t, f, q)
    # lane w530-t20: the plain-array quantile family (x_prep/order_quantile.mojo), the last two kinds, after every older one
    comptime if OP == SP_ORDER_GATHER:
        sp_order_gather_unit(t, f, q)
    comptime if OP == SP_ORDER_QUANTILE:
        sp_order_quantile_unit(t, f, q)
    # lane w550-a1: FunctionTransformer's named functions (one kind per operation code), its strided sample and its
    # closeness flag, the last kinds, after every older one
    comptime if OP >= SP_FUNC_BASE and OP < SP_FUNC_BASE + SP_FUNC_CODES:
        sp_func_unit[OP - SP_FUNC_BASE](t, f, q)
    comptime if OP == SP_ROWS_STRIDED:
        sp_rows_strided_unit(t, f, q)
    comptime if OP == SP_CLOSE:
        sp_close_unit(t, f, q)
    comptime if OP == SP_FUNC_NN:
        sp_func_nn_unit(t, f, q)  # audit w550-a1a: the Session's element bodies
    # lane w818: the numerical utilities, the last kinds, after every older one
    comptime if OP >= SP_UT_BASE and OP < SP_UT_BASE + UT_N:
        run_ut_unit[OP - SP_UT_BASE](t, f, q)
