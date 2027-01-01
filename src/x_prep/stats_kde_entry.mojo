# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE GAUSSIAN KERNEL DENSITY AND THE SENSITIVITY INDICES (lane w810, 2026-12-24): SciPy 1.18's
`scipy.stats.gaussian_kde`, its constructor and methods as functions of the kernels, and `sobol_indices` of a function's values, on the
table "mojolearn.stats.kde.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the summary
statistics' table). core/schema/functions/stats_kde.json describes the functions and the object gaussian_kde that holds them.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). KernelDensity is scikit-learn's estimator: one bandwidth for every
direction, no covariance, log densities of float32 data by a tree; gaussian_kde shapes its kernels by the data's covariance and
integrates, resamples and restricts the density. No function gave variance-based sensitivity indices.

A DENSITY is what the constructor answers and its methods take by parts: the data (d, n), the weights that sum to 1, the kernels'
covariance (d, d), the bandwidth factor and the effective number of points neff. THE KERNELS are the first three in one matrix, (d + 1,
n + d): the data beside the covariance, then a row of the weights: a density given as one array (integrate_kde's other).

THE OPERATIONS: 0 the constructor (dataset, weights, bw_method), 1 set_bandwidth, 2 marginal: the three answer a density; 3 evaluate,
4 logpdf, 5 integrate_box_1d, 6 integrate_box, 7 integrate_gaussian, 8 integrate_kde, 9 resample, 10 covariance_factor, 11
scotts_factor, 12 silverman_factor; 13 sobol_indices; 14 inv_cov (of the covariance at address 2) and 15 n (the length of the weights at
address 1), the object's two properties (lane w815); 16 sobol_indices_bootstrap (lane w816; x_prep/stats_sensitivity_entry.mojo, with
13's function form).
THE REQUEST (descriptor; every array float64, borrowed for the call):
  addresses (KE_FN_ADDRESSES): 0 the data (8: the other density's kernels; 13: f_A), 1 the weights (8: the kernels; 13: f_B), 2 the kernels'
    covariance (13: f_AB), 3 the points, the low bounds or the mean, 4 the high bounds or integrate_gaussian's covariance (16: 3 and 4 the
    first and total orders' distributions of the earlier calls), 5 the factor or
    neff (one number), 6 marginal's dimensions (elements), 7 sobol_indices' dists, a table of the distributions' laws (float64 arrays,
    as f_oneway's samples), 8 the column's compute entry of the distribution objects (the route row's companion)
  ints (KE_FN_INTS): 9 k .. 9 k + 8 array k's rank and extents (k 0 .. 5), 54 the bandwidth's method (KDF_*, 3: None), 55 the count of
    marginal's dimensions, 56 the seed, 57 whether it is given, 58 the size, maxpts, n or n_resamples, 59 whether that is given,
    60 d, 61 func's handle (0: none), 62 its name (NAMED_*; -1: none), 63 + k the dtype word of array k (x_prep/stats_lent.mojo: an array
    on the device is read there and the answers stay there)
  floats (KE_FN_FLOATS): 0 the bandwidth factor or the confidence level, 1 and 2 the ends of integrate_box_1d
THE RESULT: a RESULT this entry mints.

THE GPU PATH: one x_prep program a call on this library's x_prep transport, every loop over the data, the points and the dimensions in its
units (the density is a sum over all pairs of a point and a data point); the host reads flags, the density's numbers and the answers.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.d64_words import D64, D64_ZERO, disnan, dv, dw
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, FN_F64, FN_I64, fn_array, fn_numbers
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.device_lent import is_lent_word
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_BANDWIDTH, FI_TAKE
from x_prep.stats_lent import StatsLent
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_graphcorr_entry import _checked
from x_prep.stats_kde import (
    KD_BLOCK, KD_BOX, KD_CUM, KD_DENSITY, KD_FACTOR, KD_FOLD, KD_INDEX, KD_INVERSE, KD_PACK, KD_PAIRS, KD_PLACE, KD_ROWS,
    KD_SIDES, KD_SPREAD, KD_SUM, KD_TAKE, KD_WEIGHT, KD_WHITEN, KDF_GIVEN, KDF_SCOTT, KDF_SILVERMAN, KDI_FIRST, KDI_SQUARE,
    KDI_TOTAL, KDS_MEAN, KDS_ONE, KDS_PRODUCT, KDS_SQUARE, kd_bandwidth,
)
from x_prep.stats_ktests_entry import _fill
from x_prep.stats_measures_entry import _copy_words, _fsum_tree, _mint, _read_d, _shape_text, _w32, _words, _Request
from x_prep.stats_nulls import SN_KDE
from x_prep.stats_pairs_entry import _fields_of
from x_prep.stats_sensitivity_entry import (
    SA_DISTS, SA_LAW_COMPUTE, SQ_FUNC, SQ_NAMED, Sampled, index_shape, index_sums, output_means, sampled_function, sobol_bootstrap,
    value_shape,
)
from x_prep.stats_vectors import SH_ELLIPTIC_DRAW, SH_NORMAL
from x_prep.stats_vectors_entry import _factored, cube_stages

comptime KE_FN_ABI = "mojolearn.stats.kde.v1"
comptime KE_FN_OPERATION_COUNT = 17
comptime KE_FN_OPERATIONS = "0 gaussian_kde_fit bw_method;1 gaussian_kde_set_bandwidth bw_method;2 gaussian_kde_marginal -;3 gaussian_kde_evaluate -;4 gaussian_kde_logpdf -;5 gaussian_kde_integrate_box_1d -,low,high;6 gaussian_kde_integrate_box -;7 gaussian_kde_integrate_gaussian -;8 gaussian_kde_integrate_kde -;9 gaussian_kde_resample -;10 gaussian_kde_covariance_factor -;11 gaussian_kde_scotts_factor -;12 gaussian_kde_silverman_factor -;13 sobol_indices -;14 gaussian_kde_inv_cov -;15 gaussian_kde_n -;16 sobol_indices_bootstrap confidence_level"
comptime KE_FN_ADDRESSES = 9
comptime KE_FN_INTS = 69
comptime KE_FN_FLOATS = 3
#: the address of the column's compute entry of the distribution objects (the route row's companion; lane w816)
comptime KE_LAW_SLOT = SA_LAW_COMPUTE

comptime _A_NUMBER = 5
comptime _A_DIMS = 6
comptime _Q_METHOD = 54
comptime _Q_DIMS = 55
comptime _Q_SEED = 56
comptime _Q_SEED_GIVEN = 57
comptime _Q_SIZE = 58
comptime _Q_SIZE_GIVEN = 59
comptime _Q_DIMENSIONS = 60
#: the dtype words of the arrays at addresses 0 .. 5
comptime _Q_DTYPES = 63
comptime _NEFF_TEXT = "ValueError: gaussian_kde: neff must be above 0 and d at least 1"

comptime _KEEP = 3  # set_bandwidth(None): the factor as it is
comptime _MOST_POINTS = 1 << 32
comptime _MOST_PAIRS_WORDS = 1 << 30
comptime _LOWER_DIMENSIONAL = "LinAlgError: The data appears to lie in a lower-dimensional subspace of the space in which it is expressed. This has resulted in a singular data covariance matrix, which cannot be treated using the algorithms implemented in `gaussian_kde`. Consider performing principal component analysis / dimensionality reduction and using `gaussian_kde` with the transformed data."


@fieldwise_init
struct _Kernels(ImplicitlyCopyable, Movable):
    """The kernels in a program's words: the data in rows of d, the weights, the covariance; n points of d dimensions."""
    var x: Int
    var w: Int
    var cov: Int
    var n: Int
    var d: Int


def _packed(mut prog: EncProgram, a: FnIntPtr, q: FnIntPtr, k: Int, mut owners: List[Int]) raises -> _Kernels:
    """Array k, a density's kernels as one matrix (THE KERNELS), taken apart."""
    var ka = fn_array(a, q, k, 9 * k, -1)
    if len(ka.dims) != 2 or ka.dims[0] < 2 or ka.dims[1] <= ka.dims[0]:
        raise Error("ValueError: gaussian_kde.integrate_kde: a density is given by its kernels, the matrix (d + 1, n + d) that "
                    + "gaussian_kde_fit answers, got shape " + _shape_text(ka.dims))
    var d = ka.dims[0] - 1
    var wide = ka.dims[1]
    var n = wide - d
    var src = enc_input(prog, 2 * ka.count(), len(owners))
    owners.append(ka.address)
    var x = prog.work(2 * n * d)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, n * d, src, d, 1, wide, x)
    var cov = prog.work(2 * d * d)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, d * d, src + 2 * n, d, wide, 1, cov)
    return _Kernels(x, src + 2 * d * wide, cov, n, d)


def _kernels(mut prog: EncProgram, a: FnIntPtr, q: FnIntPtr, mut owners: List[Int], spread: Bool = True) raises -> _Kernels:
    """The density's own parts: the data (d, n), the weights (n) and (`spread`) the kernels' covariance (d, d)."""
    var xa = fn_array(a, q, 0, 0, -1)
    var wa = fn_array(a, q, 1, 9, -1)
    if len(xa.dims) != 2 or xa.count() < 2 or wa.count() != xa.dims[1]:
        raise Error("ValueError: gaussian_kde: the data are (d, n) and the weights n, as gaussian_kde_fit answers them, got shapes "
                    + _shape_text(xa.dims) + " and " + _shape_text(wa.dims))
    var d = xa.dims[0]
    var n = xa.dims[1]
    var src = enc_input(prog, 2 * n * d, len(owners))
    owners.append(xa.address)
    var w = enc_input(prog, 2 * n, len(owners))
    owners.append(wa.address)
    var x = prog.work(2 * n * d)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, n * d, src, d, 1, n, x)
    var cov = 0
    if spread:
        var ca = fn_array(a, q, 2, 18, -1)
        if ca.count() != d * d:
            raise Error("ValueError: gaussian_kde: the kernels' covariance is (d, d), as gaussian_kde_fit answers it, got shape "
                        + _shape_text(ca.dims))
        cov = enc_input(prog, 2 * d * d, len(owners))
        owners.append(ca.address)
    return _Kernels(x, w, cov, n, d)


def _blocks(n: Int) -> Int:
    return (n + KD_BLOCK - 1) // KD_BLOCK


def _summed(mut prog: EncProgram, x: Int, w: Int, mean: Int, n: Int, d: Int, lines: Int, what: Int) -> Int:
    """KD_SUM's sums, one a line."""
    var nb = _blocks(n)
    var rec = prog.work(2 * lines * nb)
    prep_program_stage(prog.program, SN_KDE + KD_SUM, lines * nb, x, w, mean, d, n, nb, rec, what)
    var o = prog.work(2 * lines)
    prep_program_stage(prog.program, SN_KDE + KD_FOLD, lines, rec, nb, o)
    return o


def _one_word(mut prog: EncProgram, value: Float64) -> Int:
    var one: List[D64] = [dw(value)]
    return _words(prog, one)


def _built(mut lent: StatsLent, mut prog: EncProgram, owners: List[Int], x: Int, raw: Int, given: Bool, n: Int, d: Int, method: Int,
           valuew: Int, result: Int) raises:
    """The constructor's stages and answer: n data points of d dimensions in rows at `x`, the weights at `raw` (or none `given`), the
    bandwidth's method and the word of its value."""
    var bad = _checked(prog, x, n * d)
    var total = raw
    if given:
        total = _summed(prog, x, raw, x, n, 1, 1, KDS_ONE)
    var w = prog.work(2 * n)
    var flags = prog.work(n)
    prep_program_stage(prog.program, SN_KDE + KD_WEIGHT, n, raw, 1 if given else 0, total, n, w, flags)
    var wrong = _fsum_tree(prog, flags, n)
    var squares = _summed(prog, x, w, x, n, 1, 1, KDS_SQUARE)
    var mean = _summed(prog, x, w, x, n, d, d, KDS_MEAN)
    var products = _summed(prog, x, w, mean, n, d, d * d, KDS_PRODUCT)
    var numbers = prog.alloc(4)
    prep_program_stage(prog.program, SN_KDE + KD_FACTOR, 1, squares, d, method, valuew, numbers)
    var cov = prog.alloc(2 * d * d)
    prep_program_stage(prog.program, SN_KDE + KD_SPREAD, d * d, products, squares, numbers, d, cov)
    var part = _factored(prog, cov, 2, d, False)
    var inverse = prog.alloc(2 * d * d)
    prep_program_stage(prog.program, SN_KDE + KD_INVERSE, d, part.at, d, inverse)
    var packed = prog.alloc(2 * (d + 1) * (n + d))
    prep_program_stage(prog.program, SN_KDE + KD_PACK, (d + 1) * (n + d), x, w, cov, n, d, packed)
    var data = prog.alloc(2 * n * d)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, n * d, x, n, 1, d, data)
    var weights = prog.alloc(2 * n)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, n, w, 1, 1, 0, weights)
    var sizes: List[D64] = [UInt64(d), UInt64(n)]  # (two int64 words of the answer, carried as they are)
    var sizesw = _words(prog, sizes)
    var both = prog.alloc(4)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, 2, sizesw, 1, 1, 0, both)
    var names: List[String] = [
        String("kernels"), String("dataset"), String("weights"), String("covariance"), String("inv_cov"), String("factor"), String("neff"),
        String("d"), String("n"),
    ]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64, FN_F64, FN_F64, FN_F64, FN_F64, FN_I64, FN_I64]
    var fields = FnResult(names^, dtypes^)
    var whole: List[Int] = [d + 1, n + d]
    lent.put(fields, 0, whole, packed)
    var rows: List[Int] = [d, n]
    lent.put(fields, 1, rows, data)
    var line: List[Int] = [n]
    lent.put(fields, 2, line, weights)
    var square: List[Int] = [d, d]
    lent.put(fields, 3, square, cov)
    lent.put(fields, 4, square, inverse)
    var scalar = List[Int]()
    lent.put(fields, 5, scalar, numbers)
    lent.put(fields, 6, scalar, numbers + 2)
    lent.put(fields, 7, scalar, both)
    lent.put(fields, 8, scalar, both + 2)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, bad) != 0.0:
        raise Error("ValueError: array must not contain infs or NaNs")
    if _w32(arena, wrong) != 0.0:
        raise Error("ValueError: aweights cannot be negative")
    if disnan(_read_d(arena, part.det)):
        raise Error(String(_LOWER_DIMENSIONAL))
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _fit(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.gaussian_kde(dataset, bw_method=None, weights=None): dataset (d, n), or n values of one dimension."""
    var xa = fn_array(a, q, 0, 0, -1)
    var rank = len(xa.dims)
    if rank > 2:
        raise Error("ValueError: gaussian_kde: `dataset` must be a vector or a matrix (dimensions, points), got shape " + _shape_text(xa.dims))
    if xa.count() < 2:
        raise Error("ValueError: `dataset` input should have multiple elements.")
    var d = xa.dims[0] if rank == 2 else 1
    var n = xa.count() // d
    var wa = fn_array(a, q, 1, 9, -1)
    if wa.given():
        if len(wa.dims) > 1:
            raise Error("ValueError: `weights` input should be one-dimensional.")
        if wa.count() != n:
            raise Error("ValueError: `weights` input should be of length n")
    if d > n:
        raise Error(String("ValueError: Number of dimensions is greater than number of samples. This results in a singular data covariance ")
                    + "matrix, which cannot be treated using the algorithms implemented in `gaussian_kde`. Note that `gaussian_kde` interprets "
                    + "each *column* of `dataset` to be a point; consider transposing the input to `dataset`.")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address]
    var src = enc_input(prog, 2 * n * d, 0)
    var x = prog.work(2 * n * d)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, n * d, src, d, 1, n, x)
    var raw = 0
    if wa.given():
        owners.append(wa.address)
        raw = enc_input(prog, 2 * n, 1)
    var method = q[unsafe_offset=_Q_METHOD]
    var valuew = _one_word(prog, f[unsafe_offset=0])
    _built(lent, prog, owners, x, raw, wa.given(), n, d, KDF_SCOTT if method == _KEEP else method, valuew, result)


def _number_word(mut prog: EncProgram, a: FnIntPtr, q: FnIntPtr, mut owners: List[Int]) raises -> Int:
    """The arena word of the factor or neff given: `_number`'s, or the caller's own where it lies on the device."""
    var na = fn_array(a, q, _A_NUMBER, 45, -1)
    if not is_lent_word(na.address):
        return _one_word(prog, _number(a, q))
    if na.count() != 1:
        raise Error("ValueError: gaussian_kde: the factor and neff are one number each, got shape " + _shape_text(na.dims))
    owners.append(na.address)
    return enc_input(prog, 2, len(owners) - 1)


def _rebuilt(mut lent: StatsLent, which: Int,a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """gaussian_kde.set_bandwidth(bw_method) (1), and .marginal(dimensions) (2): the kernels made again from the data and the weights."""
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var ks = _kernels(prog, a, q, owners, False)
    if which == 1:
        var keep = q[unsafe_offset=_Q_METHOD] == _KEEP
        var valuew = _number_word(prog, a, q, owners) if keep else _one_word(prog, f[unsafe_offset=0])
        _built(lent, prog, owners, ks.x, ks.w, True, ks.n, ks.d, KDF_GIVEN if keep else q[unsafe_offset=_Q_METHOD], valuew, result)
        return
    var dims = List[Int]()
    var invalid = List[Int]()
    for v in fn_numbers(a[unsafe_offset=_A_DIMS], q[unsafe_offset=_Q_DIMS]):  # small-loop(the dimensions kept: at most d)
        var e = Int(v)
        if e < -ks.d or e >= ks.d:
            invalid.append(e)
        dims.append(e + ks.d if e < 0 else e)
    if len(dims) == 0:
        raise Error("ValueError: gaussian_kde.marginal: `dimensions` must name at least one dimension")
    var seen = List[Bool](length=ks.d, fill=False)
    for e in dims:  # small-loop(the dimensions kept)
        if e >= 0 and e < ks.d:
            if seen[e]:
                raise Error("ValueError: All elements of `dimensions` must be unique.")
            seen[e] = True
    if len(invalid) > 0:
        var text = String("[")
        for k in range(len(invalid)):  # small-loop(the dimensions refused)
            text += String(invalid[k]) + (" " if k + 1 < len(invalid) else "")
        raise Error("ValueError: Dimensions " + text + "] are invalid for a distribution in " + String(ks.d) + " dimensions.")
    var kept = len(dims)
    var dimsw = prog.put_ints(dims)
    var x = prog.work(2 * ks.n * kept)
    prep_program_stage(prog.program, SN_KDE + KD_ROWS, ks.n * kept, ks.x, ks.d, dimsw, kept, x)
    var valuew = _number_word(prog, a, q, owners)
    _built(lent, prog, owners, x, ks.w, True, ks.n, kept, KDF_GIVEN, valuew, result)


def _densities(mut prog: EncProgram, ks: _Kernels, points: Int, m: Int, cov: Int, logs: Bool, dst: Int, mut det: Int):
    """The density (or its logarithm) of the m points in rows at `points` under kernels of the covariance at `cov`; `det`: the host word that
    is NaN where that matrix is not positive definite."""
    var part = _factored(prog, cov, 2, ks.d, False)
    det = part.det
    var data = prog.work(2 * ks.n * ks.d)
    prep_program_stage(prog.program, SN_KDE + KD_WHITEN, ks.n, ks.x, part.at, ks.d, data)
    var at = prog.work(2 * m * ks.d)
    prep_program_stage(prog.program, SN_KDE + KD_WHITEN, m, points, part.at, ks.d, at)
    var nb = _blocks(ks.n)
    var rec = prog.work(4 * m * nb)
    var weights = ks.w
    if logs:
        weights = prog.work(2 * ks.n)
        prep_program_stage(prog.program, SN_KDE + KD_WEIGHT, ks.n, ks.w, 2, 0, ks.n, weights, 0)
    prep_program_stage(prog.program, SN_KDE + KD_PAIRS, m * nb, at, data, weights, ks.n, ks.d, nb, 1 if logs else 0, rec)
    prep_program_stage(prog.program, SN_KDE + KD_DENSITY, m, rec, nb, part.det, ks.d, 1 if logs else 0, dst)


def _no_answer(shape: List[Int], result: Int) raises:
    """An answer of no element."""
    var names: List[String] = [String("result")]
    var fields = _fields_of(names^)
    _ = fields.alloc(0, shape)
    _mint(result, fields)


def _one_answer(mut lent: StatsLent, mut prog: EncProgram, owners: List[Int], shape: List[Int], at: Int, det: Int, refused: String,
                result: Int) raises:
    """The one run, and its answer: `shape` binary64 numbers from arena `at` on. `det` (-1: none): the host word whose NaN is `refused`."""
    var names: List[String] = [String("result")]
    var fields = _fields_of(names^)
    lent.put(fields, 0, shape, at)
    var ran = lent.run(prog, owners, fields)
    if det != -1 and disnan(_read_d(ran.address(), det)):
        raise Error(refused)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


comptime _NOT_DEFINITE = "LinAlgError: gaussian_kde: the kernels' covariance is not positive definite"


def _evaluate(mut lent: StatsLent, logs: Bool,a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """gaussian_kde.evaluate(points) and .logpdf(x): points (d, m), or m values of one dimension; a vector of d values is one point."""
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var ks = _kernels(prog, a, q, owners)
    var pa = fn_array(a, q, 3, 27, -1)
    var rank = len(pa.dims)
    if rank > 2:
        raise Error("ValueError: gaussian_kde: the points must be a vector or a matrix (dimensions, points), got shape " + _shape_text(pa.dims))
    var rows = pa.dims[0] if rank == 2 else 1
    var m = pa.dims[1] if rank == 2 else pa.count()
    if rows != ks.d:
        if rows != 1 or m != ks.d:
            raise Error("ValueError: points have dimension " + String(rows) + ", dataset has dimension " + String(ks.d))
        m = 1
    if 2 * m * max(ks.d, 2 * _blocks(ks.n)) > _MOST_PAIRS_WORDS:
        raise Error("ValueError: gaussian_kde: " + String(m) + " points a call hold more than the " + String(_MOST_PAIRS_WORDS * 4 >> 30)
                    + " GB of partial sums one call works on; evaluate them in parts (each point's density is its own)")
    var shape: List[Int] = [m]
    if m == 0:
        _no_answer(shape, result)
        return
    owners.append(pa.address)
    var src = enc_input(prog, 2 * m * ks.d, len(owners) - 1)
    var points = prog.work(2 * m * ks.d)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, m * ks.d, src, ks.d, 1, m, points)
    var o = prog.alloc(2 * m)
    var det = 0
    _densities(prog, ks, points, m, ks.cov, logs, o, det)
    _one_answer(lent, prog, owners, shape, o, det, String(_NOT_DEFINITE), result)


def _added(mut prog: EncProgram, one: Int, other: Int, count: Int) -> Int:
    """Two matrices' words added, element by element (each pair a line of two values)."""
    var both = prog.work(4 * count)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, count, one, 1, 1, 0, both)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, count, other, 1, 1, 0, both + 2 * count)
    var pairs = prog.work(4 * count)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, 2 * count, both, 2, 1, count, pairs)
    var o = prog.work(2 * count)
    prep_program_stage(prog.program, SN_KDE + KD_FOLD, count, pairs, 2, o)
    return o


def _integrate(mut lent: StatsLent, which: Int,a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """gaussian_kde.integrate_box_1d(low, high) (5), .integrate_box(low_bounds, high_bounds, maxpts, rng) (6), .integrate_gaussian(mean, cov)
    (7) and .integrate_kde(other) (8): one number."""
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var ks = _packed(prog, a, q, 1, owners) if which == 8 else _kernels(prog, a, q, owners)
    var o = prog.alloc(2)
    var det = -1
    if which == 5:
        if ks.d != 1:
            raise Error("ValueError: integrate_box_1d() only handles 1D pdfs")
        var ends: List[D64] = [dw(f[unsafe_offset=1]), dw(f[unsafe_offset=2])]
        var endsw = _words(prog, ends)
        var nb = _blocks(ks.n)
        var rec = prog.work(2 * nb)
        prep_program_stage(prog.program, SN_KDE + KD_BOX, nb, ks.x, ks.w, ks.n, ks.cov, endsw, rec)
        prep_program_stage(prog.program, SN_KDE + KD_FOLD, 1, rec, nb, o)
    elif which == 6:
        det = _box(prog, a, q, ks, owners, o)
    elif which == 7:
        var ma = fn_array(a, q, 3, 27, -1)
        var ca = fn_array(a, q, 4, 36, -1)
        if ma.count() != ks.d:
            raise Error("ValueError: mean does not have dimension " + String(ks.d))
        if ca.count() != ks.d * ks.d or (len(ca.dims) == 2 and ca.dims[0] != ks.d) or len(ca.dims) > 2:
            raise Error("ValueError: covariance does not have dimension " + String(ks.d))
        owners.append(ma.address)
        var mean = enc_input(prog, 2 * ks.d, len(owners) - 1)
        owners.append(ca.address)
        var cov = enc_input(prog, 2 * ks.d * ks.d, len(owners) - 1)
        var sum_ = _added(prog, ks.cov, cov, ks.d * ks.d)
        _densities(prog, ks, mean, 1, sum_, False, o, det)
    else:
        var other = _packed(prog, a, q, 0, owners)
        if other.d != ks.d:
            raise Error("ValueError: KDEs are not the same dimensionality")
        var sum_ = _added(prog, ks.cov, other.cov, ks.d * ks.d)
        var each = prog.work(2 * other.n)
        _densities(prog, ks, other.x, other.n, sum_, False, each, det)
        # the other density's weighted mean of them
        var mean = _summed(prog, each, other.w, each, other.n, 1, 1, KDS_MEAN)
        prep_program_stage(prog.program, SN_KDE + KD_TAKE, 1, mean, 1, 1, 0, o)
    var scalar = List[Int]()
    _one_answer(lent, prog, owners, scalar, o, det, "LinAlgError: gaussian_kde: the sum of the covariances is not positive definite", result)


def _box(mut prog: EncProgram, a: FnIntPtr, q: FnIntPtr, ks: _Kernels, mut owners: List[Int], dst: Int) raises -> Int:
    """integrate_box's stages: each data point's kernel over the box, by the multivariate normal's integral (SciPy's method and tolerances;
    exact in one dimension), and their weighted mean; the determinant's host word."""
    var la = fn_array(a, q, 3, 27, -1)
    var ha = fn_array(a, q, 4, 36, -1)
    if la.count() != ks.d or ha.count() != ks.d:
        raise Error("ValueError: gaussian_kde.integrate_box: the bounds must be " + String(ks.d) + " numbers each")
    var most = q[unsafe_offset=_Q_SIZE] if q[unsafe_offset=_Q_SIZE_GIVEN] != 0 else 1000000 * ks.d
    if most < 1 or most > _MOST_POINTS:
        raise Error("ValueError: gaussian_kde.integrate_box: maxpts must be a positive integer of at most " + String(_MOST_POINTS))
    owners.append(la.address)
    var lows = enc_input(prog, 2 * ks.d, len(owners) - 1)
    owners.append(ha.address)
    var highs = enc_input(prog, 2 * ks.d, len(owners) - 1)
    var low = prog.work(2 * ks.n * ks.d)
    var high = prog.work(2 * ks.n * ks.d)
    prep_program_stage(prog.program, SN_KDE + KD_SIDES, ks.n * ks.d, ks.x, ks.d, lows, low)
    prep_program_stage(prog.program, SN_KDE + KD_SIDES, ks.n * ks.d, ks.x, ks.d, highs, high)
    var part = _factored(prog, ks.cov, 2, ks.d, False)
    var none = List[D64](length=ks.d, fill=D64_ZERO)
    var zeros = _words(prog, none)
    var close: List[D64] = [dw(1e-5), dw(1e-5)]
    var each = prog.work(2 * ks.n)
    cube_stages(prog, high, zeros, part.at, False, 0, ks.d, ks.n, zeros, most, close, each, 2, low, _seed_of(q, "gaussian_kde.integrate_box"))
    var mean = _summed(prog, each, ks.w, each, ks.n, 1, 1, KDS_MEAN)
    prep_program_stage(prog.program, SN_KDE + KD_TAKE, 1, mean, 1, 1, 0, dst)
    return part.det


def _seed_of(q: FnIntPtr, who: String) raises -> UInt64:
    return UInt64(q[unsafe_offset=_Q_SEED]) if q[unsafe_offset=_Q_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, who)


def _number(a: FnIntPtr, q: FnIntPtr) raises -> Float64:
    """The factor or neff given, one number the host reads (one on the device comes home, counted)."""
    var na = fn_array(a, q, _A_NUMBER, 45, -1)
    if na.count() != 1:
        raise Error("ValueError: gaussian_kde: the factor and neff are one number each, got shape " + _shape_text(na.dims))
    if is_lent_word(na.address):
        return StatsLent.home[DType.float64](na.address, 1)[0]
    return fn_numbers(na.address, 1)[0]


def _resample(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """gaussian_kde.resample(size=None, seed=None): (d, size) draws, int(neff) of them where no size is given: the one case in which
    neff is read, on the host, since it is the answer's length."""
    var size = q[unsafe_offset=_Q_SIZE] if q[unsafe_offset=_Q_SIZE_GIVEN] != 0 else Int(_number(a, q))
    if size < 0:
        raise Error("ValueError: negative dimensions are not allowed")
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var ks = _kernels(prog, a, q, owners)
    var shape: List[Int] = [ks.d, size]
    if size == 0:
        _no_answer(shape, result)
        return
    if 2 * size * (ks.d + 1) > _MOST_PAIRS_WORDS:
        raise Error("ValueError: gaussian_kde.resample: " + String(size) + " draws a call hold more than the "
                    + String(_MOST_PAIRS_WORDS * 4 >> 30) + " GB of normal values one call works on; draw them in parts, a seed each")
    var part = _factored(prog, ks.cov, 2, ks.d, False)
    var cum = prog.work(2 * ks.n)
    prep_program_stage(prog.program, SN_KDE + KD_CUM, 1, ks.w, ks.n, cum)
    var seed: List[D64] = [_seed_of(q, "gaussian_kde.resample")]
    var seedw = _words(prog, seed)
    var none = List[D64](length=ks.d, fill=D64_ZERO)
    var zeros = _words(prog, none)  # the kernel's mean, and no degrees of freedom: normal draws
    var draws = prog.work(2 * size * (ks.d + 1))
    prep_program_stage(prog.program, SH_NORMAL, size * (ks.d + 1), ks.d, zeros, seedw, draws)
    var own = prog.work(2 * size * ks.d)
    prep_program_stage(prog.program, SH_ELLIPTIC_DRAW, size * ks.d, zeros, part.at, ks.d, draws, 0, own, 0)
    var o = prog.alloc(2 * size * ks.d)
    prep_program_stage(prog.program, SN_KDE + KD_PLACE, size * ks.d, ks.x, cum, ks.n, ks.d, size, own, seedw, o)
    _one_answer(lent, prog, owners, shape, o, part.det, String(_NOT_DEFINITE), result)


def _factor_there(mut lent: StatsLent, which: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """`_factor` of a number that lies on the device: the same arithmetic as the one stage of a program, its answer there."""
    var d = q[unsafe_offset=_Q_DIMENSIONS]
    if which != 10 and d < 1:
        raise Error(String(_NEFF_TEXT))
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var number = _number_word(prog, a, q, owners)
    var o = prog.alloc(2)
    var flag = prog.alloc(1)
    if which == 10:
        prep_program_stage(prog.program, FI_BASE + FI_TAKE, 1, number, 2, o, -1, 0)
    else:
        prep_program_stage(prog.program, FI_BASE + FI_BANDWIDTH, 1, number, d, KDF_SCOTT if which == 11 else KDF_SILVERMAN, o, flag)
    var names: List[String] = [String("result")]
    var fields = _fields_of(names^)
    var scalar = List[Int]()
    lent.put(fields, 0, scalar, o)
    var ran = lent.run(prog, owners, fields)
    if which != 10 and _w32(ran.address(), flag) != 0.0:
        raise Error(String(_NEFF_TEXT))
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _factor(mut lent: StatsLent, which: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """gaussian_kde.covariance_factor() (10: the factor given), .scotts_factor() (11) and .silverman_factor() (12: of neff and d): one
    number each."""
    if lent.lends():
        _factor_there(lent, which, a, q, result)
        return
    var r = _number(a, q)
    if which != 10:
        var d = q[unsafe_offset=_Q_DIMENSIONS]
        if d < 1 or not (r > 0.0):
            raise Error(String(_NEFF_TEXT))
        r = dv(kd_bandwidth(dw(r), d, KDF_SCOTT if which == 11 else KDF_SILVERMAN))
    var names: List[String] = [String("result")]
    var fields = _fields_of(names^)
    var scalar = List[Int]()
    _fill(fields.alloc(0, scalar), 1, r)
    _mint(result, fields)


def _inverse(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """(lane w815) gaussian_kde.inv_cov: the inverse of the kernels' covariance (d, d), by the factor and the unit the constructor's
    own `inv_cov` comes from (`_built`), so the two are the same bits. A property of the object, of the covariance it holds: it
    follows set_bandwidth and marginal. Once per call."""
    var ca = fn_array(a, q, 2, 18, -1)
    if len(ca.dims) != 2 or ca.dims[0] != ca.dims[1] or ca.dims[0] < 1:
        raise Error("ValueError: gaussian_kde: the kernels' covariance is (d, d), as gaussian_kde_fit answers it, got shape "
                    + _shape_text(ca.dims))
    var d = ca.dims[0]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [ca.address]
    var cov = enc_input(prog, 2 * d * d, 0)
    var part = _factored(prog, cov, 2, d, False)
    var inverse = prog.alloc(2 * d * d)
    prep_program_stage(prog.program, SN_KDE + KD_INVERSE, d, part.at, d, inverse)
    var square: List[Int] = [d, d]
    _one_answer(lent, prog, owners, square, inverse, part.det, String(_NOT_DEFINITE), result)


def _points_held(a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """(lane w815) gaussian_kde.n: the number of data points, the length of the weights the object holds (no data read)."""
    var wa = fn_array(a, q, 1, 9, -1)
    if len(wa.dims) != 1 or wa.count() < 1:
        raise Error("ValueError: gaussian_kde: the weights are (n,), as gaussian_kde_fit answers them, got shape "
                    + _shape_text(wa.dims))
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_I64]
    var fields = FnResult(names^, dtypes^)
    var scalar = List[Int]()
    var count: List[Int] = [wa.count()]
    fields.alloc_ints(0, scalar, count)
    _mint(result, fields)


# ---------------------------------------------------------------- sobol_indices


def _sobol_indices(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.sobol_indices(func={'f_A', 'f_B', 'f_AB'}, n): the first-order and total-order indices of each variable for each output,
    by Saltelli's estimators of 2010. Lane w816: or of a function, whose values at SciPy's points
    x_prep/stats_sensitivity_entry.mojo forms first (`sampled_function`); they are then answers too."""
    var n = q[unsafe_offset=_Q_SIZE]
    if n < 1 or (n & (n - 1)) != 0:
        raise Error("ValueError: The balance properties of Sobol' points require 'n' to be a power of 2.")
    var sampled = q[unsafe_offset=SQ_FUNC] != 0 or q[unsafe_offset=SQ_NAMED] >= 0
    var made = Sampled(0)
    var aa = fn_array(a, q, 0, 0, -1)
    var ba = fn_array(a, q, 1, 9, -1)
    var ca = fn_array(a, q, 2, 18, -1)
    if sampled:
        made = sampled_function(a, q, n)
        aa = made.array(0, n)
        ba = made.array(1, n)
        ca = made.array(2, n)
    elif not aa.given() or not ba.given() or not ca.given():
        raise Error("TypeError: mojolearn.stats.sobol_indices: give func (a mojolearn.optimize.UserObjective, 'ishigami' or 'sobol_g') "
                    + "with dists, or the function's values f_A, f_B and f_AB")
    elif a[unsafe_offset=SA_DISTS] != 0 or q[unsafe_offset=_Q_SEED_GIVEN] != 0:
        raise Error("TypeError: mojolearn.stats.sobol_indices: dists and rng make the points of func; with the values f_A, f_B and f_AB "
                    + "leave them out")
    var sizes = value_shape(aa, ba, ca, n)
    var s = sizes.s
    var d = sizes.d
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [aa.address, ba.address, ca.address]
    var fa = enc_input(prog, 2 * s * n, 0)
    var fb = enc_input(prog, 2 * s * n, 1)
    var fab = enc_input(prog, 2 * d * s * n, 2)
    var mean = output_means(prog, fa, fb, fab, s, n, d)
    var squares = index_sums(prog, fa, fb, fab, mean, s, n, s, KDI_SQUARE)
    var names: List[String] = [String("first_order"), String("total_order"), String("f_A"), String("f_B"), String("f_AB")]
    var fields = _fields_of(names^)
    var shape = index_shape(s, d)
    var at = List[Int]()
    for which in range(2):  # small-loop(the two orders)
        var what = KDI_FIRST if which == 0 else KDI_TOTAL
        var each = index_sums(prog, fa, fb, fab, mean, s, n, d * s, what)
        at.append(prog.alloc(2 * s * d))
        prep_program_stage(prog.program, SN_KDE + KD_INDEX, s * d, each, squares, s, d, n, what, at[which])
    for which in range(2):  # small-loop(the two orders)
        lent.put(fields, which, shape, at[which])
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    if sampled:
        # the values the points gave, which the result's bootstrap takes
        _copy_words(fields.alloc(2, aa.dims), aa.address, 0, 2 * aa.count())
        _copy_words(fields.alloc(3, ba.dims), ba.address, 0, 2 * ba.count())
        _copy_words(fields.alloc(4, ca.dims), ca.address, 0, 2 * ca.count())
        _ = len(made.values)  # read above
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_kde_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.kde.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != KE_FN_ADDRESSES or np != KE_FN_INTS or nf != KE_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats kde entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var q = r.q
        var lent = StatsLent()
        for k in range(6):  # small-loop(the call's arrays)
            lent.array(r.a, q, KE_FN_ADDRESSES, k, 9 * k, _Q_DTYPES + k, True)
        var a = lent.words(r.a)
        if operation == 0:
            _fit(lent, a, q, r.f, result)
        elif operation == 1 or operation == 2:
            _rebuilt(lent, operation, a, q, r.f, result)
        elif operation == 3 or operation == 4:
            _evaluate(lent, operation == 4, a, q, result)
        elif operation >= 5 and operation <= 8:
            _integrate(lent, operation, a, q, r.f, result)
        elif operation == 9:
            _resample(lent, a, q, result)
        elif operation >= 10 and operation <= 12:
            _factor(lent, operation, a, q, result)
        elif operation == 13:
            _sobol_indices(lent, a, q, result)
        elif operation == 14:
            _inverse(lent, a, q, result)
        elif operation == 15:
            _points_held(a, q, result)
        elif operation == 16:
            sobol_bootstrap(lent, a, q, r.f, result)
        else:
            raise Error("RuntimeError: unknown stats kde function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
