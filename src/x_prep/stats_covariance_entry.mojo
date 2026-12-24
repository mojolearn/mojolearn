# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF scipy.stats.Covariance (lane w805, 2026-12-23; SciPy 1.18.1's scipy/stats/_covariance.py) on the table
"mojolearn.stats.covariance.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the
distributions of vectors'). core/schema/functions/stats_covariance.json describes the functions and the object.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: the covariance estimators
(EmpiricalCovariance ..) fit one to a sample; linalg.cholesky and eigh take a matrix apart. Nothing held one by its factor.

THE OPERATIONS: 0 from_diagonal, 1 from_precision, 2 from_cholesky, 3 from_eigendecomposition answer the parts
(x_prep/stats_covariance.mojo THE PARTS); 4 whiten, 5 colorize a point or many; 6 the covariance, 7 the logarithm of the
pseudo-determinant, 8 the rank, 9 the shape.
THE REQUEST (descriptor; every array float64, borrowed for the call):
  addresses (CV_FN_ADDRESSES): 0 the diagonal, precision, factor, eigenvalues or parts, 1 the covariance, eigenvectors or x
  ints (CV_FN_INTS): 0 the first array's rank, 1 .. 8 its extents, 9 .. 17 the second's
  floats (CV_FN_FLOATS): 0 unused
THE RESULT: a RESULT this entry mints, the field "parts" or "result".

THE GPU PATH. One x_prep program a call on this library's x_prep transport, every loop over points and dimensions in its units.
CARE: everything here runs once per call. No state."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import disnan
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnF64Ptr, FnIntPtr, FnResult, FN_F64, FN_I64
from x_prep.axis_plan import _count
from x_prep.fn_prog_run import fn_prog_run, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_covariance import (
    CV_CHOLESKY, CV_DIAGONAL, CV_EIGEN, CV_LOG_PDET, CV_PRECISION, CV_ROWS, CVU_WORDS,
)
from x_prep.stats_covariance_program import (
    CovarianceParts, covariance_colorize, covariance_matrix, covariance_whiten, CV_MAX_DIM,
)
from x_prep.stats_measures_entry import _copy_words, _first_array, _mint, _read_d, _second_array, _Request
from x_prep.stats_summary_entry import _one_field
from x_prep.stats_vectors import SH_COVARIANCE
from x_prep.stats_vectors_entry import _factored

comptime CV_FN_ABI = "mojolearn.stats.covariance.v1"
comptime CV_FN_OPERATION_COUNT = 10
comptime CV_FN_OPERATIONS = "0 covariance_from_diagonal -;1 covariance_from_precision -;2 covariance_from_cholesky -;3 covariance_from_eigendecomposition -;4 covariance_whiten -;5 covariance_colorize -;6 covariance_matrix -;7 covariance_log_pdet -;8 covariance_rank -;9 covariance_shape -"
comptime CV_FN_ADDRESSES = 2
comptime CV_FN_INTS = 18
comptime CV_FN_FLOATS = 1

comptime _WHITEN = 4
comptime _COLORIZE = 5
comptime _MATRIX = 6
comptime _LOG = 7
comptime _RANK = 8
comptime _SHAPE = 9


def _vector(v: FnArray, name: String) raises -> Int:
    """The length of a vector or a number (SciPy's `_validate_vector`)."""
    if len(v.dims) > 1:
        raise Error("ValueError: The input `" + name + "` must be a one-dimensional array of real numbers.")
    return v.count()


def _square(m: FnArray, name: String) raises -> Int:
    """The dimensions of a square matrix, 1 for a number or one number (SciPy's `_validate_matrix`)."""
    var rank = len(m.dims)
    if rank > 2 or (rank == 2 and m.dims[0] != m.dims[1]) or (rank == 1 and m.dims[0] != 1):
        raise Error("ValueError: The input `" + name + "` must be a square, two-dimensional array of real numbers.")
    return m.dims[0] if rank > 0 else 1


def _made(form: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """The parts of a covariance given by one of its forms."""
    var first = _first_array(a, q)
    var second = _second_array(a, q)
    var n: Int
    if form == CV_DIAGONAL:
        n = _vector(first, "diagonal")
    elif form == CV_PRECISION:
        n = _square(first, "precision")
        if second.given() and _square(second, "covariance") != n:
            raise Error("ValueError: `precision.shape` must equal `covariance.shape`.")
    elif form == CV_CHOLESKY:
        n = _square(first, "cholesky")
    else:
        n = _vector(first, "eigenvalues")
        if _square(second, "eigenvectors") != n:
            raise Error("ValueError: The shapes of `eigenvalues` and `eigenvectors` must be compatible.")
    if n < 1 or n > CV_MAX_DIM:
        raise Error("ValueError: a covariance of " + String(n) + " dimensions is not served (at most " + String(CV_MAX_DIM)
                    + ")")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[0]]
    var matrix = form == CV_PRECISION or form == CV_CHOLESKY
    var source = enc_input(prog, 2 * (n * n if matrix else n), 0)
    var vectors = 0
    if form == CV_EIGEN:
        owners.append(a[1])
        vectors = enc_input(prog, 2 * n * n, 1)
    if form == CV_PRECISION:
        source = _factored(prog, source, 2, n, False).at
    var words = 2 * n * (3 * n + CV_ROWS)
    var o = prog.alloc(words)
    prep_program_stage(prog.program, SH_COVARIANCE + form, 3 * n * n, source, vectors, n, o)
    prep_program_stage(prog.program, SH_COVARIANCE + CVU_WORDS, 1, source, form, n, o + 6 * n * n)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    var arena = ran.address()
    if form == CV_PRECISION and disnan(_read_d(arena, o + 6 * n * n + 2 * CV_LOG_PDET)):
        raise Error("LinAlgError: Matrix is not positive definite")
    var given = form == CV_PRECISION and second.given()
    var shape: List[Int] = [(4 if given else 3) * n + CV_ROWS, 1, n]
    var names: List[String] = [String("parts")]
    var dtypes: List[Int] = [FN_F64]
    var fields = FnResult(names^, dtypes^)
    var dst = fields.alloc(0, shape)
    _copy_words(dst, arena, o, words)
    if given:
        _copy_words(dst + 4 * words, second.address, 0, 2 * n * n)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _asked(operation: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """What a covariance given by its parts answers."""
    var parts = CovarianceParts(_first_array(a, q))
    var n = parts.n
    var none = List[Int]()
    if operation == _LOG:
        var fields = _one_field(FN_F64)
        _copy_words(fields.alloc(0, none), parts.address + 24 * n * n, 2 * CV_LOG_PDET, 2)
        _mint(result, fields)
        return
    if operation == _RANK or operation == _SHAPE:
        var fields = _one_field(FN_I64)
        var numbers: List[Int64] = [Int64(parts.rank)]
        if operation == _SHAPE:
            numbers = [Int64(n), Int64(n)]
            none = [2]
        _copy_words(fields.alloc(0, none), Int(numbers.unsafe_ptr()), 0, 2 * len(numbers))
        _ = len(numbers)  # read above
        _mint(result, fields)
        return
    var fields = _one_field(FN_F64)
    var shape: List[Int] = [n, n]
    var points = n
    if operation != _MATRIX:
        shape = _second_array(a, q).dims.copy()
        if len(shape) == 0:
            shape = [1]
        if shape[len(shape) - 1] != n:
            raise Error("ValueError: the last axis of x must have the length " + String(n))
        points = _count(shape) // n
    var dst = fields.alloc(0, shape)
    if points == 0:
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[0]]
    parts.put(prog, 0)
    var words = 2 * points * n
    var x = 0
    if operation != _MATRIX:
        owners.append(a[1])
        x = enc_input(prog, words, 1)
    var o = prog.alloc(words)
    if operation == _WHITEN:
        covariance_whiten(prog, parts, x, n, -1, points, o)
    elif operation == _COLORIZE:
        covariance_colorize(prog, parts, x, n, points, o)
    else:
        if parts.given:  # (as from_precision was given it)
            _copy_words(dst, parts.address, 2 * n * (3 * n + CV_ROWS), words)
            _mint(result, fields)
            return
        o = covariance_matrix(prog, parts, o)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    _copy_words(dst, ran.address(), o, words)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def stats_covariance_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                           context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.covariance.v1" (module note): at most one program on this library's x_prep transport."""
    try:
        if (na != CV_FN_ADDRESSES or np != CV_FN_INTS or nf != CV_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats covariance entry: the request layout differs")
        if operation < 0 or operation >= CV_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown stats covariance function " + String(operation))
        var r = _Request(aa, pp, ff)
        if operation < _WHITEN:
            _made(operation, r.a, r.q, result)
        else:
            _asked(operation, r.a, r.q, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
