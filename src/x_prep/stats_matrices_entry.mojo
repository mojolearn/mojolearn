# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE DISTRIBUTIONS OF MATRICES (lane w765b, 2026-12-23): SciPy 1.18's `scipy.stats.matrix_normal`,
`wishart`, `invwishart`, `ortho_group`, `special_ortho_group`, `unitary_group` and `random_correlation`, their methods as
functions of the parameters, on the table "mojolearn.stats.matrices.v1", one Python-free `NativeDescriptorCall`
(metricsfn/function_rows_f2a.mojo routes it beside the summary statistics' table). The files
core/schema/functions/stats_<distribution>.json describe the public functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: no distribution of matrices
is served; linalg.qr answers one float32 matrix, whose signs are the reflections', and draws nothing.

THE OPERATIONS: 8 distribution + method: distribution 0 matrix_normal, 1 wishart, 2 invwishart, and method 0 pdf, 1 logpdf, 2
mode, 3 rvs, 4 entropy, 5 mean, 6 var; 24 ortho_group.rvs, 25 special_ortho_group.rvs, 26 unitary_group.rvs, 27
random_correlation.rvs; 28 matrix_t.pdf, 29 its logarithm, 31 its rvs (lane w810: df the float 0).
THE REQUEST (descriptor; every array float64, borrowed for the call): the layout of x_prep/stats_vectors_entry.mojo.
  addresses (SZ_FN_ADDRESSES): 0 x, 1 the mean or the eigenvalues, 2 the rows' covariance or the scale, 3 the size (elements),
    4 the columns' covariance
  ints (SZ_FN_INTS): 0 x's rank, 1 .. 8 its extents, 9 .. 17 the second array's, 18 .. 26 the third's, 27 .. 35 the fourth's, 36
    the count of the size's elements, 37 the seed, 38 the seed given, 39 the dimension of a group, 40 .. 43 the
    dtype words of the four arrays (x_prep/stats_lent.mojo: an array on the device is read there and the answer stays there); of a
    group's draws, which have no array, int 0 is 1 for a caller that keeps them on the device (the schema's "device_answers")
  floats (SZ_FN_FLOATS): 0 the degrees of freedom, 1 tol, 2 diag_tol
THE RESULT: a RESULT this entry mints, the field "result"; none where the moment does not exist (SciPy's None).

THE SEED: the draws' counter stream; none given is core/seed_none.mojo's sampler group, fixed.

THE GPU PATH. One x_prep program a call on this library's x_prep transport, every loop over points, draws and elements in its
units; the host loops over a factor's or a sweep's columns, and reads flags and answers.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, dfrom_int, disnan, dmul, dneg, dsub, dv, dw
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnF64Ptr, FnIntPtr, FN_C128, FN_F64, fn_array, fn_numbers
from x_prep.axis_plan import _count
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_matrices import (
    SZ_BARTLETT, SZ_CONST, SZ_CORRELATION, SZ_ELIMINATE, SZ_GROUP, SZ_LOWER, SZ_MOMENT, SZ_NORMALIZE, SZ_NORMAL_ENTROPY,
    SZ_NORMAL_LOG, SZ_PIVOT, SZ_PRODUCT, SZ_PROJECT, SZ_RIGHT_SOLVE, SZ_SCALE, SZ_STUDENT_CONST, SZ_STUDENT_LOG, SZ_WISHART_LOG, SZM_INVERSE, SZM_MEAN,
    SZM_MODE, SZM_VAR, SZ_ACROSS, SZ_LOG_SUM, SZ_POINT,
)
from x_prep.stats_lent import StatsLent
from x_prep.stats_measures_entry import (
    _first_array, _fsum_tree, _mint, _read_d, _second_array, _w32, _words, _Request,
)
from x_prep.stats_nulls_run import line_sums, sorted_lines64
from x_prep.stats_summary_entry import _one_field
from x_prep.stats_vectors import SH_MATRIX, SH_NORMAL, SH_SQUARE
from x_prep.stats_vectors_entry import _columns, _draw_shape, _Factor, _factored, _seed, _squeezed, lend_arrays, told

comptime SZ_FN_ABI = "mojolearn.stats.matrices.v1"
comptime SZ_FN_OPERATION_COUNT = 32
comptime SZ_FN_OPERATIONS = "0 matrix_normal.pdf -;1 matrix_normal.logpdf -;3 matrix_normal.rvs -;4 matrix_normal.entropy -;8 wishart.pdf df;9 wishart.logpdf df;10 wishart.mode df;11 wishart.rvs df;12 wishart.entropy df;13 wishart.mean df;14 wishart.var df;16 invwishart.pdf df;17 invwishart.logpdf df;18 invwishart.mode df;19 invwishart.rvs df;20 invwishart.entropy df;21 invwishart.mean df;22 invwishart.var df;24 ortho_group.rvs -;25 special_ortho_group.rvs -;26 unitary_group.rvs -;27 random_correlation.rvs -,tol,diag_tol;28 matrix_t.pdf df;29 matrix_t.logpdf df;31 matrix_t.rvs df"
comptime SZ_FN_ADDRESSES = 5
comptime SZ_FN_INTS = 44
comptime SZ_FN_FLOATS = 3

comptime _A_COLUMNS = 4
comptime _Q_THIRD = 18
comptime _Q_COLUMNS = 27
comptime _Q_DIM = 39
comptime _Q_DTYPES = 40
comptime _Q_KEEP = 0  # (a group's draws have no array: 1 for a caller that keeps them on the device)

comptime _PDF = 0
comptime _LOGPDF = 1
comptime _MODE = 2
comptime _RVS = 3
comptime _ENTROPY = 4
comptime _MEAN = 5

#: the largest side of a matrix whose density is one unit a point; a larger one's is in stages of its own (`_whitened_log`,
#: `_wishart_log`, audit w1092b). matrix_normal's density of a side of 257 to 1024, and matrix_t's of a longer side of as
#: many, were one unit too: one GPU thread's m^2 n + n^2 m products, 2 x 10^9 of soft float64 at 1024. In stages every column
#: solved for is a thread, so those sizes take them as well, on every column alike; the constant is then the entropy's less half
#: the count of the elements, not the sum the unit made, and the last bits of these densities change. A matrix's sides are bounded by the program's 2^31 words alone (`EncProgram.check_bound`)
comptime _POINT_UNIT = 256

comptime _NOT_DEFINITE = "LinAlgError: When `allow_singular is False`, the input matrix must be symmetric positive definite."


def _square_side(a: FnArray, name: String, other: Int) raises -> Int:
    """The dimension of a covariance given as a matrix, its diagonal or a number (`other` then, the mean's)."""
    var rank = len(a.dims)
    if rank == 0:
        return other
    if rank > 2:
        raise Error("ValueError: `" + name + "` must be a scalar or a 2D array.")
    if rank == 2 and a.dims[0] != a.dims[1]:
        raise Error("ValueError: Array `" + name + "` must be square.")
    if a.dims[0] == 0:
        raise Error("ValueError: Array `" + name + "` has invalid shape.")
    return a.dims[0]


def _lent(mut prog: EncProgram, mut owners: List[Int], a: FnArray, instead: D64) -> Int:
    """An array the caller lends as the program's words, or the one number it stands for when it is not given."""
    if not a.given():
        var one: List[D64] = [instead]
        return _words(prog, one)
    owners.append(a.address)
    return enc_input(prog, 2 * a.count(), len(owners) - 1)


def _sample_shape(a: FnIntPtr, q: FnIntPtr, rows: Int, columns: Int) raises -> List[Int]:
    """The shape of the draws: size's (nothing for one draw), then the matrix's."""
    var shape = _draw_shape(a, q)
    if len(shape) == 1 and shape[0] == 1:
        shape = List[Int]()
    shape.append(rows)
    shape.append(columns)
    return shape^


# ---------------------------------------------------------------- matrix_normal


def _matrix_normal(mut lent: StatsLent, student: Bool, method: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.matrix_normal: pdf, logpdf, rvs, entropy; and (`student`, lane w810) scipy.stats.matrix_t: pdf, logpdf, rvs, the same
    law with the rows' covariance an inverse Wishart matrix of df + rows - 1 degrees of freedom about row_spread."""
    var row_name = String("row_spread") if student else String("rowcov")
    var col_name = String("col_spread") if student else String("colcov")
    var df = f[unsafe_offset=0] if student else 0.0
    if student and not (df > 0.0 and df < 1.0e300):
        raise Error("ValueError: Degrees of freedom must be positive.")
    var xa = _first_array(a, q)
    var ma = _second_array(a, q)
    var ra = fn_array(a, q, 2, _Q_THIRD, -1)
    var ca = fn_array(a, q, _A_COLUMNS, _Q_COLUMNS, -1)
    if ma.given() and len(ma.dims) != 2:
        raise Error("ValueError: Array `mean` must be two dimensional.")
    if ma.given() and ma.count() == 0:
        raise Error("ValueError: Array `mean` has invalid shape.")
    var m = _square_side(ra, row_name, ma.dims[0] if ma.given() else 1)
    var n = _square_side(ca, col_name, ma.dims[1] if ma.given() else 1)
    if ma.given() and ma.dims[0] != m:
        raise Error("ValueError: Arrays `mean` and `" + row_name + "` must have the same number of rows.")
    if ma.given() and ma.dims[1] != n:
        raise Error("ValueError: Arrays `mean` and `" + col_name + "` must have the same number of columns.")
    var shape = List[Int]()
    var points = 1
    if method <= _LOGPDF:
        var rank = len(xa.dims)
        if rank < 2 or xa.dims[rank - 2] != m or xa.dims[rank - 1] != n:
            raise Error("ValueError: The shape of array `X` is not compatible with the distribution parameters.")
        for k in range(rank - 2):  # small-loop(X's axes)
            shape.append(xa.dims[k])
        points = _count(shape)
        shape = _squeezed(shape)
    elif method == _RVS:
        points = _count(_draw_shape(a, q))
        shape = _sample_shape(a, q, m, n)
    var fields = _one_field(FN_F64)
    if points == 0:
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var mean: Int
    if ma.given():
        mean = _lent(prog, owners, ma, D64_ZERO)
    else:
        var none = List[D64](length=m * n, fill=D64_ZERO)
        mean = _words(prog, none)
    var x = 0
    if method <= _LOGPDF:
        x = _lent(prog, owners, xa, D64_ZERO)
    var rows = _factored(prog, _lent(prog, owners, ra, D64_ONE), len(ra.dims), m, False)
    var columns = _factored(prog, _lent(prog, owners, ca, D64_ONE), len(ca.dims), n, False)
    var o: Int
    var words = 2
    if method == _ENTROPY:
        o = prog.alloc(2)
        prep_program_stage(prog.program, SZ_NORMAL_ENTROPY, 1, m, n, rows.det, columns.det, o)
    elif method == _RVS and student:
        var seed = _seed(q, "matrix_t.rvs")
        var free: List[D64] = [dw(df + Float64(m - 1))]
        var freew = _words(prog, free)
        # the rows' factor of each sample, C A^-1 (`_wishart_draws`), whose square is the inverse Wishart matrix
        var wide = _bartlett_solved(prog, rows.at, m, points, freew, seed)
        # (the matrices' normal draws are of a stream of their own)
        var seeds: List[D64] = [seed ^ UInt64(0x9E3779B97F4A7C15)]
        var seedw = _words(prog, seeds)
        var none: List[D64] = [D64_ZERO]
        var nonew = _words(prog, none)
        var each = m * n + 1
        var z = prog.work(2 * points * each)
        prep_program_stage(prog.program, SH_NORMAL, points * each, m * n, nonew, seedw, z)
        prep_program_stage(prog.program, SZ_LOWER, n * n, columns.at, n)
        words = 2 * points * m * n
        var half = prog.work(words)
        prep_program_stage(prog.program, SZ_PRODUCT, points * m * n, wide, m * m, m, 1, z, each, n, 1, m, 0, 0, m, n, half)
        o = prog.alloc(words)
        prep_program_stage(prog.program, SZ_PRODUCT, points * m * n, half, m * n, n, 1, columns.at, 0, 1, n, n, mean, 1, m, n,
                           o)
    elif method <= _LOGPDF and max(m, n) > _POINT_UNIT:
        words = 2 * points
        o = prog.alloc(words)
        _whitened_log(prog, x, mean, m, n, points, rows, columns, student, df, 1 if method == _LOGPDF else 0, o)
    elif student:
        var side = min(m, n)
        var number: List[D64] = [dw(df)]
        var dfw = _words(prog, number)
        var constant = prog.work(2)
        prep_program_stage(prog.program, SZ_STUDENT_CONST, 1, m, n, dfw, rows.det, columns.det, constant)
        words = 2 * points
        o = prog.alloc(words)
        var room = prog.work(2 * points * (m * n + side * side))
        prep_program_stage(prog.program, SZ_STUDENT_LOG, points, x, mean, m, n, rows.at, columns.at, constant, dfw, room,
                           1 if method == _LOGPDF else 0, o)
    elif method == _RVS:
        var seeds: List[D64] = [_seed(q, "matrix_normal.rvs")]
        var none: List[D64] = [D64_ZERO]
        var each = m * n + 1  # (the normal draws' stride: their unit adds one word a sample)
        var z = prog.work(2 * points * each)
        prep_program_stage(prog.program, SH_NORMAL, points * each, m * n, _words(prog, none), _words(prog, seeds), z)
        prep_program_stage(prog.program, SZ_LOWER, m * m, rows.at, m)
        prep_program_stage(prog.program, SZ_LOWER, n * n, columns.at, n)
        words = 2 * points * m * n
        var half = prog.work(words)
        prep_program_stage(prog.program, SZ_PRODUCT, points * m * n, rows.at, 0, m, 1, z, each, n, 1, m, 0, 0, m, n, half)
        o = prog.alloc(words)
        prep_program_stage(prog.program, SZ_PRODUCT, points * m * n, half, m * n, n, 1, columns.at, 0, 1, n, n, mean, 1, m, n,
                           o)
    else:
        words = 2 * points
        o = prog.alloc(words)
        prep_program_stage(prog.program, SZ_NORMAL_LOG, points, x, mean, m, n, rows.at, columns.at, rows.det, columns.det,
                           prog.work(2 * points * m * n), 1 if method == _LOGPDF else 0, o)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if disnan(_read_d(arena, rows.det)) or disnan(_read_d(arena, columns.det)):
        raise Error(_NOT_DEFINITE)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _whitened_log(mut prog: EncProgram, x: Int, mean: Int, m: Int, n: Int, points: Int, rows: _Factor, columns: _Factor,
                  student: Bool, df: Float64, logarithm: Int, o: Int):
    """The stages of SZ_NORMAL_LOG or SZ_STUDENT_LOG for a matrix with a side above _POINT_UNIT (audit w1092b), point after
    point: ROWS^-1 (X - M), its n columns one unit each, then that turned about its diagonal and solved by COLUMNS the same way,
    m units; the normal law reads the squares of the second, Student's factors I + Z Z' or I + Z' Z, the smaller one, column by
    column."""
    var zeros = List[D64](length=max(m, n), fill=D64_ZERO)
    var none = _words(prog, zeros)
    var base = prog.work(2)
    var turned = prog.work(2 * m * n)
    var half = prog.work(2 * m * n)
    var z = prog.work(2 * m * n)
    var squares = prog.work(2 * max(m, n))
    var k = min(m, n)
    var power = 0
    var unit = 0
    var gram = 0
    var det = -1
    if student:
        var numbers: List[D64] = [
            dw(df), dmul(dneg(D64_HALF), dadd(dw(df), dfrom_int(m + n - 1))), D64_ONE,
        ]
        var numberw = _words(prog, numbers)
        power = numberw + 2
        prep_program_stage(prog.program, SZ_STUDENT_CONST, 1, m, n, numberw, rows.det, columns.det, base)
        unit = prog.work(2 * k * k)
        prep_program_stage(prog.program, SH_MATRIX, k * k, numberw + 4, 0, k, unit)
        gram = prog.work(2 * k * k)
        det = prog.work(4)
    else:
        prep_program_stage(prog.program, SZ_NORMAL_ENTROPY, 1, m, n, rows.det, columns.det, base)
    for t in range(points):  # driver-loop: over the points (each a matrix of the caller's; its elements in the units)
        prep_program_stage(prog.program, SZ_ACROSS, n * m, x + 2 * t * m * n, m, n, mean, 0, turned)
        prep_program_stage(prog.program, SH_SQUARE, n, turned, none, rows.at, m, half, squares)
        prep_program_stage(prog.program, SZ_ACROSS, m * n, half, n, m, -1, 0, turned)
        prep_program_stage(prog.program, SH_SQUARE, m, turned, none, columns.at, n, z, squares)
        if student:
            var across = n if m <= n else 1  # (the step from one row of the smaller side to the next, and along it)
            var along = 1 if m <= n else n
            prep_program_stage(prog.program, SZ_PRODUCT, k * k, z, 0, across, along, z, 0, along, across, max(m, n), unit, 1, k, k, gram)
            _columns(prog, gram, gram, 2, k, det, False)
            prep_program_stage(prog.program, SZ_LOG_SUM, 1, squares, 0, base, 0, det, power, logarithm, o + 2 * t, -1)
        else:
            prep_program_stage(prog.program, SZ_LOG_SUM, 1, squares, m, base, m * n, -1, 0, logarithm, o + 2 * t, -1)


# ---------------------------------------------------------------- wishart, invwishart


def _wishart_log(mut prog: EncProgram, x: Int, form: Int, d: Int, points: Int, factor: Int, inverse: Bool, constant: Int, df: Float64,
                 logarithm: Int, o: Int, flags: Int):
    """The stages of SZ_WISHART_LOG for a matrix of more than _POINT_UNIT dimensions (audit w1092b), point after point: the point's
    factor column by column, then the squares of the triangle solved for, one unit a column."""
    var zeros = List[D64](length=d, fill=D64_ZERO)
    var none = _words(prog, zeros)
    # (the log determinant SH_LOGDET answers is the whole one, `sz_wishart_log_unit`'s power stands for its half)
    var side = dfrom_int(d + 1)
    var whole = dneg(dadd(dw(df), side)) if inverse else dsub(dw(df), side)
    var numbers: List[D64] = [dmul(D64_HALF, whole)]
    var power = _words(prog, numbers)
    var k = prog.work(2 * d * d)
    var turned = prog.work(2 * d * d)
    var room = prog.work(2 * d * d)
    var squares = prog.work(2 * d)
    var det = prog.work(4)
    if inverse:
        prep_program_stage(prog.program, SZ_ACROSS, d * d, factor, d, d, -1, 1, turned)
    for t in range(points):  # driver-loop: over the points (each a matrix of the caller's; its elements in the units)
        prep_program_stage(prog.program, SZ_POINT, d * d, x, form, d, points, t, k)
        _columns(prog, k, k, 2, d, det, False)
        if not inverse:
            prep_program_stage(prog.program, SZ_ACROSS, d * d, k, d, d, -1, 1, turned)
        prep_program_stage(prog.program, SH_SQUARE, d, turned, none, k if inverse else factor, d, room, squares)
        prep_program_stage(prog.program, SZ_LOG_SUM, 1, squares, d, constant, 0, det, power, logarithm, o + 2 * t, flags + t)


def _wishart(mut lent: StatsLent, inverse: Bool, method: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.wishart and invwishart: pdf, logpdf, mode, rvs, entropy, mean, var."""
    var who = String("invwishart") if inverse else String("wishart")
    var xa = _first_array(a, q)
    var sa = fn_array(a, q, 2, _Q_THIRD, -1)
    if len(sa.dims) > 2:
        raise Error("ValueError: Array 'scale' must be at most two-dimensional, but scale.ndim = " + String(len(sa.dims)))
    var d = _square_side(sa, "scale", 1)
    var df = f[unsafe_offset=0]
    if not (df > Float64(d - 1)):
        raise Error("ValueError: Degrees of freedom must be greater than the dimension of scale matrix minus 1.")
    var shape: List[Int] = [d, d]
    var points = 1
    var form = 2
    if method <= _LOGPDF:
        shape = List[Int]()
        var rank = len(xa.dims)
        if rank > 3:
            raise Error("ValueError: Quantiles must be at most two-dimensional with an additional dimension for multiple "
                        + "components, but x.ndim = " + String(rank))
        if rank >= 2 and xa.dims[0] != xa.dims[1]:
            raise Error("ValueError: Quantiles must be square if they are two dimensional.")
        if rank == 0 or (rank == 1 and d > 1):
            form = rank
        if (rank >= 2 or form == 1) and xa.dims[0] != d:
            raise Error("ValueError: Quantiles have incompatible dimensions: should be (" + String(d) + ", " + String(d)
                        + "), got (" + String(xa.dims[0]) + ", " + String(xa.dims[0]) + ").")
        if rank == 3 or (rank == 1 and d == 1):
            points = xa.dims[rank - 1]
            shape.append(points)
    elif method == _RVS:
        shape = _draw_shape(a, q)
        points = _count(shape)
        shape.append(d)
        shape.append(d)
    elif method == _ENTROPY:
        shape = List[Int]()
    var fields = _one_field(FN_F64)
    # (SciPy: None where the moment does not exist)
    var past = df - Float64(d + 1)
    var defined = True
    if inverse:
        defined = not ((method == _MEAN and not past > 0.0) or (method == _MEAN + 1 and not past > 2.0))
    elif method == _MODE:
        defined = past >= 0.0
    if not defined:
        _mint(result, fields)
        return
    shape = _squeezed(shape)
    if points == 0:
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var scale = _lent(prog, owners, sa, D64_ONE)
    var numbers: List[D64] = [dw(df)]
    var dfw = _words(prog, numbers)
    var words = 2 * d * d * points
    var o: Int
    var det = -1
    var refused = -1
    if method == _MODE or method >= _MEAN:
        var which = SZM_MODE if method == _MODE else (SZM_MEAN if method == _MEAN else SZM_VAR)
        var full = prog.work(2 * d * d)
        prep_program_stage(prog.program, SH_MATRIX, d * d, scale, len(sa.dims), d, full)
        o = prog.alloc(words)
        prep_program_stage(prog.program, SZ_MOMENT, d * d, full, d, which + (SZM_INVERSE if inverse else 0), dfw, o)
    else:
        var part = _factored(prog, scale, len(sa.dims), d, False)
        det = part.det
        var turned = 1 if inverse else 0
        if method == _RVS:
            o = _wishart_draws(prog, turned, part.at, d, points, dfw, _seed(q, who + ".rvs"))
        elif method == _ENTROPY:
            words = 2
            o = prog.alloc(2)
            prep_program_stage(prog.program, SZ_CONST, 1, turned, dfw, d, det, o, 1)
        else:
            var x = _lent(prog, owners, xa, D64_ZERO)
            var constant = prog.work(2)
            prep_program_stage(prog.program, SZ_CONST, 1, turned, dfw, d, det, constant, 0)
            words = 2 * points
            o = prog.alloc(words)
            var flags = prog.work(points)
            var logarithm = 1 if method == _LOGPDF else 0
            if d > _POINT_UNIT:
                _wishart_log(prog, x, form, d, points, part.at, inverse, constant, df, logarithm, o, flags)
            else:
                prep_program_stage(prog.program, SZ_WISHART_LOG, points, x, form, d, points, part.at, turned, constant, dfw,
                                   prog.work(4 * points * d * d), logarithm, o, flags)
            refused = _fsum_tree(prog, flags, points)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if det >= 0 and disnan(_read_d(arena, det)):
        raise Error("LinAlgError: the scale matrix is not positive definite")
    if refused >= 0 and _w32(arena, refused) != 0.0:
        raise Error("LinAlgError: a quantile is not positive definite")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _bartlett_solved(mut prog: EncProgram, factor: Int, d: Int, points: Int, dfw: Int, seed: UInt64) -> Int:
    """C A^-1 of each sample, C the scale's factor and A Bartlett's triangle: a factor of an inverse Wishart draw."""
    var seeds: List[D64] = [seed]
    var seedw = _words(prog, seeds)
    var triangle = prog.work(2 * points * d * d)
    prep_program_stage(prog.program, SZ_BARTLETT, points * d * d, d, dfw, 1, seedw, triangle)
    prep_program_stage(prog.program, SZ_LOWER, d * d, factor, d)
    var half = prog.work(2 * points * d * d)
    prep_program_stage(prog.program, SZ_RIGHT_SOLVE, points * d, factor, triangle, d, half)
    return half


def _wishart_draws(mut prog: EncProgram, inverse: Int, factor: Int, d: Int, points: Int, dfw: Int, seed: UInt64) -> Int:
    """The draws' stages, and their host words: C A (C A)', or C A^-1 (C A^-1)'."""
    var size = d * d
    var half: Int
    if inverse != 0:
        half = _bartlett_solved(prog, factor, d, points, dfw, seed)
    else:
        var seeds: List[D64] = [seed]
        var triangle = prog.work(2 * points * size)
        prep_program_stage(prog.program, SZ_BARTLETT, points * size, d, dfw, 0, _words(prog, seeds), triangle)
        prep_program_stage(prog.program, SZ_LOWER, size, factor, d)
        half = prog.work(2 * points * size)
        prep_program_stage(prog.program, SZ_PRODUCT, points * size, factor, 0, d, 1, triangle, size, d, 1, d, 0, 0, d, d, half)
    var o = prog.alloc(2 * points * size)
    prep_program_stage(prog.program, SZ_PRODUCT, points * size, half, size, d, 1, half, size, 1, d, d, 0, 0, d, d, o)
    return o


# ---------------------------------------------------------------- the groups


def _group_draws(mut prog: EncProgram, samples: Int, n: Int, parts: Int, seed: UInt64) -> Int:
    """The stages of `samples` n x n matrices of the orthogonal (`parts` 1) or unitary (2) group: their words, n^2 parts + 1
    binary64 words apart."""
    var none: List[D64] = [D64_ZERO]
    var seeds: List[D64] = [seed]
    var each = n * n * parts + 1
    var z = prog.work(2 * samples * each)
    prep_program_stage(prog.program, SH_NORMAL, samples * each, each - 1, _words(prog, none), _words(prog, seeds), z)
    for _ in range(2):  # small-loop(the sweep, made twice)
        for k in range(n):  # driver-loop: over the columns (two stages each)
            prep_program_stage(prog.program, SZ_NORMALIZE, samples, z, each, n, parts, k)
            if k + 1 < n:
                prep_program_stage(prog.program, SZ_PROJECT, samples * (n - 1 - k), z, each, n, parts, k)
    return z


def _groups(mut lent: StatsLent, which: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.ortho_group, special_ortho_group and unitary_group: rvs."""
    var n = q[unsafe_offset=_Q_DIM]
    if n < 0:
        raise Error("ValueError: Dimension of rotation must be specified, and must be a scalar nonnegative integer.")
    var samples = _count(_draw_shape(a, q))
    var parts = 2 if which == 2 else 1
    var fields = _one_field(FN_C128 if parts == 2 else FN_F64)
    var shape = _sample_shape(a, q, n, n)
    if samples * n == 0:
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    lent.stay(q[unsafe_offset=_Q_KEEP])
    var who = String("ortho_group.rvs")
    if which == 1:
        who = String("special_ortho_group.rvs")
    elif which == 2:
        who = String("unitary_group.rvs")
    var prog = EncProgram(xprep_r3("work"))
    var z = _group_draws(prog, samples, n, parts, _seed(q, who))
    var size = n * n * parts
    var sign = 0
    if which == 1:
        # the determinant's sign, from a copy
        var copy = prog.work(2 * samples * size)
        sign = prog.work(2 * samples)
        prep_program_stage(prog.program, SZ_GROUP, samples * size, z, size + 1, size, 0, sign, copy)
        for k in range(n):  # driver-loop: over the columns (two stages each)
            prep_program_stage(prog.program, SZ_PIVOT, samples, copy, n, k, sign)
            if k + 1 < n:
                prep_program_stage(prog.program, SZ_ELIMINATE, samples * (n - 1 - k), copy, n, k)
    var o = prog.alloc(2 * samples * size)
    prep_program_stage(prog.program, SZ_GROUP, samples * size, z, size + 1, size, n if which == 1 else 0, sign, o)
    var owners = List[Int]()
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _mint(result, fields)


def _eigenvalues_refused(total: Float64, least: Float64, n: Int, tol: Float64) raises:
    """SciPy's two checks of the eigenvalues' sum and smallest one."""
    if not (abs(total - Float64(n)) <= tol):
        raise Error("ValueError: Sum of eigenvalues must equal dimensionality.")
    if least < -tol:
        raise Error("ValueError: All eigenvalues must be non-negative.")


def _random_correlation(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.random_correlation.rvs: one matrix of the given eigenvalues."""
    var ea = _second_array(a, q)
    var n = ea.count()
    if len(ea.dims) != 1 or n <= 1:
        raise Error("ValueError: Array 'eigs' must be a vector of length greater than 1.")
    var there = lent.lends()  # (eigenvalues on the device: the program sums and sorts them, and the host reads those two numbers)
    if not there:
        var given = fn_numbers(ea.address, n)
        var total = 0.0
        var least = given[0]
        for i in range(n):  # driver-loop: over the eigenvalues (the distribution's parameters)
            total += given[i]
            least = min(least, given[i])
        _eigenvalues_refused(total, least, n, f[unsafe_offset=1])
    var fields = _one_field(FN_F64)
    var shape: List[Int] = [n, n]
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var eigs = _lent(prog, owners, ea, D64_ONE)
    var total_at = 0
    var least_at = 0
    if there:
        total_at = told(prog, line_sums(prog, eigs, -1, -1, -1, n, 1, False, -1))
        least_at = told(prog, sorted_lines64(prog, eigs, n, 1))
    var z = _group_draws(prog, 1, n, 1, _seed(q, "random_correlation.rvs"))
    var scaled = prog.work(2 * n * n)
    prep_program_stage(prog.program, SZ_SCALE, n * n, z, n, eigs, scaled)
    var o = prog.alloc(2 * n * n)
    prep_program_stage(prog.program, SZ_PRODUCT, n * n, scaled, 0, n, 1, z, 0, 1, n, n, 0, 0, n, n, o)
    var far = prog.alloc(2)
    prep_program_stage(prog.program, SZ_CORRELATION, 1, o, n, far)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if there:
        _eigenvalues_refused(dv(_read_d(arena, total_at)), dv(_read_d(arena, least_at)), n, f[unsafe_offset=1])
    if not (dv(_read_d(arena, far)) <= f[unsafe_offset=2]):
        raise Error("RuntimeError: Failed to generate a valid correlation matrix")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_matrices_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.matrices.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SZ_FN_ADDRESSES or np != SZ_FN_INTS or nf != SZ_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats matrices entry: the request layout differs")
        if operation < 0 or operation >= SZ_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown stats matrices function " + String(operation))
        var r = _Request(aa, pp, ff)
        var lent = StatsLent()
        lend_arrays(lent, r.a, r.q, SZ_FN_ADDRESSES, _Q_DTYPES)
        var a = lent.words(r.a)
        if operation < 8:
            _matrix_normal(lent, False, operation, a, r.q, r.f, result)
        elif operation >= 28:
            _matrix_normal(lent, True, operation - 28, a, r.q, r.f, result)
        elif operation < 24:
            _wishart(lent, operation >= 16, operation % 8, a, r.q, r.f, result)
        elif operation < 27:
            _groups(lent, operation - 24, a, r.q, result)
        else:
            _random_correlation(lent, a, r.q, r.f, result)
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
