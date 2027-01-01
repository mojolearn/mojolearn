# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE DISTRIBUTIONS OF VECTORS (lane w765b, 2026-12-23): SciPy 1.18's `scipy.stats.multivariate_normal`,
`multivariate_t`, `dirichlet`, `multinomial`, `dirichlet_multinomial`, `multivariate_hypergeom` and `vonmises_fisher`, their
methods as functions of the parameters, on the table "mojolearn.stats.vectors.v1", one Python-free `NativeDescriptorCall`
(metricsfn/function_rows_f2a.mojo routes it beside the summary statistics' table). The files
core/schema/functions/stats_<distribution>.json describe the public functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: the distributions served
until now are of one number; RandomStream.multivariate_normal and .dirichlet are numpy's Generator methods (draws only, of a
stream object, float32); GaussianMixture's density is an estimator's.

THE OPERATIONS: 8 distribution + method: distribution 0 multivariate_normal, 1 multivariate_t, 2 dirichlet, 3 multinomial,
4 dirichlet_multinomial, 5 multivariate_hypergeom, 6 vonmises_fisher; method 0 pdf or pmf, 1 its logarithm, 2 cdf, 3 rvs,
4 entropy, 5 mean (vonmises_fisher: fit), 6 var, 7 cov; 54 uniform_direction.rvs (lane w808; dim is the float 0).
THE REQUEST (descriptor; every array float64, borrowed for the call):
  addresses (SH_FN_ADDRESSES): 0 x, 1 the mean, loc, alpha, p or m, 2 the covariance or shape (multivariate_normal: of three
    axes, the parts of a scipy.stats.Covariance, x_prep/stats_covariance.mojo), or n, the numbers of trials of the distributions 3 to 5
    (any shape; `_discrete_many` where it or address 1 holds more than one distribution, lane w816), 3 the size (elements), 4 the cdf's lower corner
  ints (SH_FN_INTS): 0 x's rank, 1 .. 8 its extents, 9 .. 17 the second array's, 18 .. 26 the third's, 27 .. 35 the lower
    corner's, 36 the count of the size's elements (0: one draw, no axis), 37 the seed, 38 the seed given, 39 allow_singular, 40 the cdf's
    maxpts (0: none given), 41 .. 44 the dtype words of the four arrays
  floats (SH_FN_FLOATS): 0 the degrees of freedom or kappa, 1 the cdf's abseps, 2 its releps
THE RESULT: a RESULT this entry mints, the field "result"; vonmises_fisher.fit's "mu" and "kappa".

THE SEED: the draws' and the normal integral's counter stream; none given is core/seed_none.mojo's sampler group, fixed.

THE GPU PATH. One x_prep program a call on this library's x_prep transport, every loop over points, draws and dimensions in
its units; the host reads flags and the answers, and checks the few parameters of a distribution on counts.
AN ARRAY THAT LIES ON THE DEVICE (lane w1279; x_prep/stats_lent.mojo): its address word is a hand-off word, which the program reads as
it reads an address, and every answer of the call stays there. What the host checks of a parameter array is then checked by the
program: a vector of counts or shares by the call of several distributions (`_discrete_many`), dirichlet's by the same unit, a mean
direction by the points' own. Of a Covariance's parts the four numbers that say its form come to the host.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_ONE, D64_ZERO, dabs, dadd, disnan, dle, dmul, dsqrt, dsub, dw
from core.device_lent import is_lent_word
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnF64Ptr, FnIntPtr, FnResult, FN_F64, fn_array, fn_numbers, fn_shape_text
from core.tails_operands import _broadcast
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from x_prep.axis_plan import _count
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER
from x_prep.stats_covariance import CV_LOG_PDET, CVU_MOVE
from x_prep.stats_covariance_program import CovarianceParts, covariance_colorize, covariance_matrix, covariance_squares
from x_prep.stats_ktests_entry import _fill, _nan64
from x_prep.stats_lent import StatsLent
from x_prep.stats_measures_entry import (
    _first_array, _fsum_tree, _mint, _read_d, _second_array, _w32, _words, _Request,
)
from x_prep.stats_nulls import SN_VECTORS
from x_prep.stats_summary_entry import _one_field
from x_prep.stats_vectors_many import (
    VM_BAD, VM_CHECK, VM_COUNT_DRAW, VM_ENTROPY, VM_ENTROPY_TERM, VM_MASS, VM_MOMENT, VM_PLANES, VM_TRIALS, VM_VECTOR,
)
from x_prep.stats_vectors import (
    SH_CHECK, SH_COLUMN, SH_COUNT_DRAW, SH_COVARIANCE, SH_COUNTS, SH_CUBE, SH_CUBE_ADD, SH_CUBE_MEAN, SH_CUBE_SINGULAR, SH_EIGEN, SH_ELLIPTIC, SH_ELLIPTIC_DRAW,
    SH_JACOBI, SHJ_CHECK, SHJ_COLUMNS, SHJ_END, SHJ_REACH, SHJ_ROWS, SHJ_START, SHJ_TURN,
    SH_ELLIPTIC_ENTROPY, SH_ENTROPY, SH_ENTROPY_TERM, SH_FISHER, SH_FISHER_DRAW, SH_FISHER_FIT, SH_FISHER_HEIGHT,
    SH_FISHER_NORM, SH_FISHER_SUM, SH_FISHER_UNIT, SH_FLAGS, SH_GAMMA_DRAW, SH_HELD, SH_LOGDET, SH_MASS, SH_MATRIX, SH_MOMENT,
    SH_NORMAL, SH_OWN, SH_PIVOT, SH_ROOTS, SH_ROWS, SH_RUN, SH_RUNS, SH_SHARE, SH_SHIFTS, SH_SQUARE,
    SH_SQUARE_SINGULAR, SHD_N, SHM_COV, SHM_MEAN, SHM_VAR,
)

comptime SH_FN_ABI = "mojolearn.stats.vectors.v1"
comptime SH_FN_OPERATION_COUNT = 55
comptime SH_FN_OPERATIONS = "0 multivariate_normal.pdf -;1 multivariate_normal.logpdf -;2 multivariate_normal.cdf -;3 multivariate_normal.rvs -;4 multivariate_normal.entropy -;8 multivariate_t.pdf df;9 multivariate_t.logpdf df;10 multivariate_t.cdf df;11 multivariate_t.rvs df;12 multivariate_t.entropy df;16 dirichlet.pdf -;17 dirichlet.logpdf -;19 dirichlet.rvs -;20 dirichlet.entropy -;21 dirichlet.mean -;22 dirichlet.var -;23 dirichlet.cov -;24 multinomial.pmf n;25 multinomial.logpmf n;27 multinomial.rvs n;28 multinomial.entropy n;29 multinomial.mean n;31 multinomial.cov n;32 dirichlet_multinomial.pmf n;33 dirichlet_multinomial.logpmf n;37 dirichlet_multinomial.mean n;38 dirichlet_multinomial.var n;39 dirichlet_multinomial.cov n;40 multivariate_hypergeom.pmf n;41 multivariate_hypergeom.logpmf n;43 multivariate_hypergeom.rvs n;45 multivariate_hypergeom.mean n;46 multivariate_hypergeom.var n;47 multivariate_hypergeom.cov n;48 vonmises_fisher.pdf kappa;49 vonmises_fisher.logpdf kappa;51 vonmises_fisher.rvs kappa;52 vonmises_fisher.entropy kappa;53 vonmises_fisher.fit -;54 uniform_direction.rvs dim"
comptime SH_FN_ADDRESSES = 5
comptime SH_FN_INTS = 45
comptime SH_FN_FLOATS = 3

comptime _A_SIZE = 3
comptime _A_LOWER = 4
comptime _Q_THIRD = 18
comptime _Q_LOWER = 27
comptime _Q_SIZE_COUNT = 36
comptime _Q_SEED = 37
comptime _Q_SEED_GIVEN = 38
comptime _Q_SINGULAR = 39
comptime _Q_MAXPTS = 40
comptime _Q_DTYPES = 41
comptime _Q_KEEP = 0  # (uniform_direction.rvs has no array: 1 for a caller that keeps the draws on the device)

comptime _PDF = 0
comptime _LOGPDF = 1
comptime _CDF = 2
comptime _RVS = 3
comptime _ENTROPY = 4
comptime _MEAN = 5
comptime _VAR = 6
comptime _COV = 7

comptime _DIRICHLET = 2
comptime _MULTINOMIAL = 3
comptime _HYPERGEOM = 5

#: WHAT BOUNDS A COVARIANCE'S DIMENSION is the program's 2^31 words alone (`EncProgram.check_bound`, which says so): the caps
#: that stood here (4,096; 128 with allow_singular; 256 in cdf) kept one unit's work short and are now the sizes above which
#: that work is cut into more stages (audit w1092b).
#: the most dimensions whose rotations are one unit, and the sweeps staged of a larger matrix's (a handful are taken)
comptime _EIGEN_UNIT = 128
comptime _EIGEN_SWEEPS = 20
#: the most dimensions of a normal integral whose units take SH_RUN points each, and the most stages one integral is
comptime _CUBE_UNIT = 256
comptime _CUBE_STAGES = 1048576
#: the most points of one box's integral (maxpts)
comptime _MAX_INTEGRAND = 4294967296
#: the largest number of components
comptime _MAX_COMPONENTS = 1048576
#: the most counts a multinomial entropy sums over
comptime _MAX_TRIALS = 1073741824.0


def lend_arrays(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, addresses: Int, dtypes: Int) raises:
    """The four arrays of a request of this layout (x_prep/stats_matrices_entry.mojo has it too) that lie on the device: x, the
    second, the third and the one at address 4, their dtype words from int `dtypes` on."""
    lent.array(a, q, addresses, 0, 0, dtypes, True)
    lent.array(a, q, addresses, 1, 9, dtypes + 1, True)
    lent.array(a, q, addresses, 2, _Q_THIRD, dtypes + 2, True)
    lent.array(a, q, addresses, _A_LOWER, _Q_LOWER, dtypes + 3, True)


def told(mut prog: EncProgram, at: Int) -> Int:
    """The float64 word at `at` once more in host words of its own: what a refusal reads of a program whose words stay on the device."""
    var words = prog.put_ints([1, 2, 1])
    var o = prog.alloc(2)
    prep_program_stage(prog.program, SP_ORDER_GATHER, 2, at, words, o)
    return o


def _seed(q: FnIntPtr, who: String) raises -> UInt64:
    if q[unsafe_offset=_Q_SEED_GIVEN] == 0:
        return seed_of_none(SEED_NONE_SAMPLER, who)
    return UInt64(q[unsafe_offset=_Q_SEED])


def _draw_shape(a: FnIntPtr, q: FnIntPtr) raises -> List[Int]:
    """The shape of the draws before a draw's own axes: size's (no axis for None)."""
    var shape = List[Int]()
    var given = fn_numbers(a[unsafe_offset=_A_SIZE], q[unsafe_offset=_Q_SIZE_COUNT])
    for i in range(len(given)):  # small-loop(the size's axes)
        if not (given[i] >= 0.0) or Float64(Int(given[i])) != given[i]:
            raise Error("ValueError: size must be made of non-negative integers")
        shape.append(Int(given[i]))
    return shape^


def _name(d: Int) -> String:
    if d == 0:
        return "multivariate_normal"
    if d == 1:
        return "multivariate_t"
    if d == _DIRICHLET:
        return "dirichlet"
    if d == _MULTINOMIAL:
        return "multinomial"
    if d == _HYPERGEOM:
        return "multivariate_hypergeom"
    return "dirichlet_multinomial"


# ---------------------------------------------------------------- multivariate_normal, multivariate_t


struct _Factor(Copyable, Movable):
    """The covariance taken apart: its factor or its vectors, (log determinant, rank) as host words, the scales of the
    vectors (0: a factor)."""
    var at: Int
    var det: Int
    var scale: Int

    def __init__(out self, at: Int, det: Int, scale: Int):
        self.at = at
        self.det = det
        self.scale = scale


def _factored(mut prog: EncProgram, src: Int, form: Int, n: Int, singular: Bool, semidefinite: Bool = False) -> _Factor:
    """The matrix taken apart: by its vectors (`singular`) or by its factor, whose pivots may be 0 (`semidefinite`)."""
    var matrix = prog.work(2 * n * n)
    prep_program_stage(prog.program, SH_MATRIX, n * n, src, form, n, matrix)
    var det = prog.alloc(4)
    if singular:
        var vectors = prog.work(2 * n * n)
        var scale = prog.work(2 * n)
        if n > _EIGEN_UNIT:
            _rotations(prog, matrix, n, vectors, det, scale)
        else:
            prep_program_stage(prog.program, SH_EIGEN, 1, matrix, n, vectors, det, scale)
        return _Factor(vectors, det, scale)
    _columns(prog, matrix, src, form, n, det, semidefinite)
    return _Factor(matrix, det, 0)


def _rotations(mut prog: EncProgram, matrix: Int, n: Int, vectors: Int, det: Int, scale: Int):
    """(audit w1092b) SH_EIGEN for a matrix of more than _EIGEN_UNIT dimensions: every sweep is the n - 1 rounds of a round robin,
    whose n / 2 rotations turn side by side, three stages a round. All the sweeps are staged; the units after the one that found
    nothing to turn return at once, so nothing is read between them."""
    var room = prog.work(4 * n)
    var done = prog.work(2)
    var pairs = (n + 1) // 2
    prep_program_stage(prog.program, SH_JACOBI, n * n, SHJ_START, matrix, n, vectors, room, done)
    for _ in range(_EIGEN_SWEEPS):  # driver-loop: over the sweeps
        prep_program_stage(prog.program, SH_JACOBI, n, SHJ_REACH, matrix, n, vectors, room, done)
        prep_program_stage(prog.program, SH_JACOBI, 1, SHJ_CHECK, matrix, n, vectors, room, done)
        for r in range(2 * pairs - 1):  # driver-loop: over the rounds of a sweep (three stages each)
            prep_program_stage(prog.program, SH_JACOBI, pairs, SHJ_TURN, matrix, n, vectors, room, done, r)
            prep_program_stage(prog.program, SH_JACOBI, pairs * n, SHJ_ROWS, matrix, n, vectors, room, done, r)
            prep_program_stage(prog.program, SH_JACOBI, 2 * pairs * n, SHJ_COLUMNS, matrix, n, vectors, room, done, r)
    prep_program_stage(prog.program, SH_JACOBI, 1, SHJ_END, matrix, n, vectors, room, done, 0, scale, det)


def _columns(mut prog: EncProgram, matrix: Int, src: Int, form: Int, n: Int, det: Int, semidefinite: Bool):
    """The stages that factor the n x n matrix at `matrix` (made of `src` and `form`) in place; `semidefinite`: pivots of 0 are
    kept."""
    for k in range(n):  # driver-loop: over the columns of the factor (two stages each)
        prep_program_stage(prog.program, SH_PIVOT, 1, matrix, n, k, 1 if semidefinite else 0)
        if k + 1 < n:
            prep_program_stage(prog.program, SH_COLUMN, n - k - 1, matrix, n, k, src, form)
    prep_program_stage(prog.program, SH_LOGDET, 1, matrix, n, det)


def _squeezed(shape: List[Int]) -> List[Int]:
    """The shape without its axes of one element (SciPy's answers of these distributions)."""
    var kept = List[Int]()
    for k in range(len(shape)):  # small-loop(the answer's axes)
        if shape[k] != 1:
            kept.append(shape[k])
    return kept^


def _points_shape(who: String, xa: FnArray, n: Int) raises -> List[Int]:
    """The points' shape: x's last axis is the vector; a vector alone is one point (many of one dimension for n = 1)."""
    var rank = len(xa.dims)
    if n == 1 and rank <= 1:
        return xa.dims.copy()
    if rank == 0 or xa.dims[rank - 1] != n:
        raise Error("ValueError: " + who + ": the last axis of x must have the length " + String(n))
    var shape = List[Int]()
    for k in range(rank - 1):  # small-loop(x's axes)
        shape.append(xa.dims[k])
    return shape^


def _density_of_squares(mut prog: EncProgram, squares: Int, det: Int, dfw: Int, points: Int, log: Bool, o: Int):
    """The density (or its logarithm) at each point's squared distance: what is the same at every point in a stage of one unit before."""
    var constants = prog.work(4)
    prep_program_stage(prog.program, SH_ELLIPTIC_ENTROPY, 1, det, dfw, constants, 1)
    prep_program_stage(prog.program, SH_ELLIPTIC, points, squares, constants, dfw, 1 if log else 0, o)


def _normal_by_parts(mut lent: StatsLent, method: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, var parts: CovarianceParts,
                     result: Int) raises:
    """lane w805: multivariate_normal of a covariance given by a factor (x_prep/stats_covariance.mojo): the points are whitened,
    and the draws colorized, by that factor; none is taken apart again but for the cdf, whose integral runs over a triangular
    one."""
    var who = _name(0)
    var n = parts.n
    var ma = _second_array(a, q)
    if ma.given() and (len(ma.dims) > 1 or (ma.count() != n and ma.count() != 1)):
        raise Error("ValueError: `cov` represents a covariance matrix in " + String(n) + " dimensions,and so `mean` must be "
                    + "broadcastable to shape (" + String(n) + ",)")
    var shape = List[Int]()
    var points = 0
    var fields = _one_field(FN_F64)
    if method == _RVS:
        shape = _draw_shape(a, q)
        points = _count(shape)
        shape.append(n)  # (SciPy keeps this form's axes of one)
    else:
        if method <= _CDF:
            shape = _points_shape(who, _first_array(a, q), n)
            points = _count(shape)
        shape = _squeezed(shape)
    if method <= _RVS and points == 0:
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=2]]
    parts.put(prog, 0)
    var mean: Int
    if ma.given() and ma.count() == n:
        owners.append(a[unsafe_offset=1])
        mean = enc_input(prog, 2 * n, len(owners) - 1)
    elif ma.given() and is_lent_word(ma.address):
        owners.append(ma.address)
        var each: List[Int] = [n]
        var single: List[Int] = [1]
        mean = _spread(prog, enc_input(prog, 2, len(owners) - 1), single, each, 2)
    else:
        var one = D64_ZERO
        if ma.given():
            one = dw(fn_numbers(a[unsafe_offset=1], 1)[0])
        var all = List[D64](length=n, fill=one)
        mean = _words(prog, all)
    var x = 0
    if method <= _CDF:
        owners.append(a[unsafe_offset=0])
        x = enc_input(prog, 2 * points * n, len(owners) - 1)
    var none: List[D64] = [D64_ZERO]
    var dfw = _words(prog, none)
    var words = 2 * points
    var o: Int
    var det = parts.number(CV_LOG_PDET)  # (the rank follows it)
    if method == _ENTROPY:
        words = 2
        o = prog.alloc(words)
        prep_program_stage(prog.program, SH_ELLIPTIC_ENTROPY, 1, det, dfw, o)
    elif method == _RVS:
        words = 2 * points * n
        o = prog.alloc(words)
        var seeds: List[D64] = [_seed(q, who + ".rvs")]
        var draws = prog.work(2 * points * (n + 1))
        var shifts = prog.work(words)
        prep_program_stage(prog.program, SH_NORMAL, points * (n + 1), n, dfw, _words(prog, seeds), draws)
        covariance_colorize(prog, parts, draws, n + 1, points, shifts)
        prep_program_stage(prog.program, SH_COVARIANCE + CVU_MOVE, points * n, shifts, mean, n, o)
    elif method == _CDF:
        o = prog.alloc(words)
        var cov = covariance_matrix(prog, parts, prog.work(2 * n * n))
        var part = _factored(prog, cov, 2, n, False, parts.singular())
        det = part.det
        var own = 0
        if parts.singular():
            own = prog.work(n)
            prep_program_stage(prog.program, SH_OWN, n, part.at, n, cov, 2, own)
        var most = q[unsafe_offset=_Q_MAXPTS] if q[unsafe_offset=_Q_MAXPTS] != 0 else 1000000 * n
        var close: List[D64] = [dw(f[unsafe_offset=1]), dw(f[unsafe_offset=2])]
        _cube(prog, a, q, owners, who, x, mean, part.at, parts.singular(), own, n, points, dfw, most, close, o)
    else:
        o = prog.alloc(words)
        var squares = prog.work(words)
        covariance_squares(prog, parts, x, mean, points, squares)
        _density_of_squares(prog, squares, det, dfw, points, method == _LOGPDF, o)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    if method == _CDF and disnan(_read_d(ran.address(), det)):
        raise Error("ValueError: The input matrix must be symmetric positive semidefinite.")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _elliptic(mut lent: StatsLent, d: Int, method: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.multivariate_normal and multivariate_t: pdf, logpdf, cdf, rvs, entropy."""
    var who = _name(d)
    var xa = _first_array(a, q)
    var ma = _second_array(a, q)
    var ca = fn_array(a, q, 2, _Q_THIRD, -1)
    if d == 0 and len(ca.dims) == 3:  # (a Covariance: scipy.stats.Covariance.from_diagonal .. answer its parts)
        _normal_by_parts(lent, method, a, q, f, CovarianceParts(ca), result)
        return
    var df = 0.0
    if d == 1:
        df = f[unsafe_offset=0]
        if df != df:
            raise Error("ValueError: 'df' is 'nan' but must be greater than zero or 'np.inf'.")
        if df <= 0.0:
            raise Error("ValueError: 'df' must be greater than zero.")
    # the dimension: the mean's, else the matrix's, 1 for a number
    var form = len(ca.dims)
    if form > 2:
        raise Error("ValueError: Array 'cov' must be at most two-dimensional, but cov.ndim = " + String(form))
    if form == 2 and ca.dims[0] != ca.dims[1]:
        raise Error("ValueError: Array 'cov' must be square if it is two dimensional, but cov.shape = ("
                    + String(ca.dims[0]) + ", " + String(ca.dims[1]) + ").")
    var n = 1
    if ma.given():
        n = ma.count()
        if n != 1 and len(ma.dims) != 1:
            raise Error("ValueError: Array '" + ("loc" if d == 1 else "mean") + "' must be a vector of length "
                        + String(n) + ".")
    elif form == 2:
        n = ca.dims[0]
    if form > 0 and ca.dims[0] != n:
        raise Error("ValueError: Dimension mismatch: array 'cov' has " + String(ca.dims[0]) + " rows, but '"
                    + ("loc" if d == 1 else "mean") + "' is a vector of length " + String(n) + ".")
    # (SciPy draws from, and takes the entropy and the t distribution's log density of, a singular matrix too)
    var singular = q[unsafe_offset=_Q_SINGULAR] != 0
    var tolerant = method == _RVS or method == _ENTROPY or (d == 1 and method == _LOGPDF)
    if n < 1:
        raise Error("ValueError: " + who + ": a covariance of 0 dimensions has no density")
    var shape = List[Int]()
    var points = 0
    if method <= _CDF:
        shape = _points_shape(who, xa, n)
        points = _count(shape)
    elif method == _RVS:
        shape = _draw_shape(a, q)
        points = _count(shape)
        shape.append(n)
    shape = _squeezed(shape)
    if method <= _RVS and points == 0:
        var fields = _one_field(FN_F64)
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    if not _elliptic_run(lent, d, method, a, q, f, df, form, n, points, singular, shape, result):
        if singular:
            raise Error("ValueError: The input matrix must be symmetric positive semidefinite.")
        if not tolerant:
            raise Error("LinAlgError: When `allow_singular is False`, the input matrix must be symmetric positive definite.")
        if not _elliptic_run(lent, d, method, a, q, f, df, form, n, points, True, shape, result):
            raise Error("ValueError: The input matrix must be symmetric positive semidefinite.")


def _elliptic_run(mut lent: StatsLent, d: Int, method: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, df: Float64, form: Int, n: Int,
                  points: Int, singular: Bool, shape: List[Int], result: Int) raises -> Bool:
    """One program: the matrix taken apart by its factor or (`singular`) by its vectors (for the cdf by a factor that may have
    pivots of 0), and the method's answer minted, of `shape`; False, and nothing answered, where the matrix does not allow it."""
    lent.again()  # (a second try is a program of its own: the first one's answer went with its fields)
    var who = _name(d)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var cov: Int
    if a[unsafe_offset=2] != 0:
        owners.append(a[unsafe_offset=2])
        cov = enc_input(prog, 2 * (1 if form == 0 else (n if form == 1 else n * n)), 0)
    else:
        var unit: List[D64] = [D64_ONE]
        cov = _words(prog, unit)
    var mean: Int
    if a[unsafe_offset=1] != 0:
        owners.append(a[unsafe_offset=1])
        mean = enc_input(prog, 2 * n, len(owners) - 1)
    else:
        var none = List[D64](length=n, fill=D64_ZERO)
        mean = _words(prog, none)
    var x = 0
    if method <= _CDF:
        owners.append(a[unsafe_offset=0])
        x = enc_input(prog, 2 * points * n, len(owners) - 1)
    var part = _factored(prog, cov, form, n, singular and method != _CDF, singular)
    var one: List[D64] = [dw(df)]
    var dfw = _words(prog, one)
    var o = 0
    var words = 2
    if method == _ENTROPY:
        o = prog.alloc(2)
        prep_program_stage(prog.program, SH_ELLIPTIC_ENTROPY, 1, part.det, dfw, o)
    elif method == _RVS:
        var seeds: List[D64] = [_seed(q, who + ".rvs")]
        words = 2 * points * n
        o = prog.alloc(words)
        var draws = prog.work(2 * points * (n + 1))
        prep_program_stage(prog.program, SH_NORMAL, points * (n + 1), n, dfw, _words(prog, seeds), draws)
        prep_program_stage(prog.program, SH_ELLIPTIC_DRAW, points * n, mean, part.at, n, draws, part.scale, o,
                           1 if singular else 0)
    elif method == _CDF:
        words = 2 * points
        o = prog.alloc(words)
        var own = 0
        if singular:
            own = prog.work(n)
            prep_program_stage(prog.program, SH_OWN, n, part.at, n, cov, form, own)
        # (multivariate_t takes no tolerances: it stops at the points it is given, 65,536 for none)
        var most = q[unsafe_offset=_Q_MAXPTS]
        var close: List[D64] = [D64_ZERO, D64_ZERO]
        if d == 0:
            close = [dw(f[unsafe_offset=1]), dw(f[unsafe_offset=2])]
        if most == 0:
            most = 1000000 * n if d == 0 else 65536
        _cube(prog, a, q, owners, who, x, mean, part.at, singular, own, n, points, dfw, most, close, o)
    else:
        words = 2 * points
        var squares = prog.work(words)
        if singular:
            prep_program_stage(prog.program, SH_SQUARE_SINGULAR, points, x, mean, part.at, n, part.scale, squares)
        else:
            prep_program_stage(prog.program, SH_SQUARE, points, x, mean, part.at, n, prog.work(2 * points * n), squares)
        o = prog.alloc(words)
        _density_of_squares(prog, squares, part.det, dfw, points, method == _LOGPDF, o)
    var fields = _one_field(FN_F64)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var sound = not disnan(_read_d(ran.address(), part.det))
    if sound:
        lent.land(ran)
        _mint(result, fields)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return sound


def _cube(mut prog: EncProgram, a: FnIntPtr, q: FnIntPtr, mut owners: List[Int], who: String, x: Int, mean: Int, factor: Int,
          singular: Bool, own: Int, n: Int, points: Int, dfw: Int, most: Int, close: List[D64], dst: Int) raises:
    """The stages of the integral of the density over the boxes from the lower corner to each point: at most `most` points a
    box (at least one of each run), fewer where its error is within `close` (absolute, relative) after 1, 2, 4 .. stages of
    points. All of them are staged; the units of a box that is done return at once, so nothing is read between them.
    `singular`: the factor is a semidefinite one, `own` the place of its rows (lane w790: a place in the scratch is below 0,
    and `own` below 0 stood for a positive definite factor, so no semidefinite one was ever read as such)."""
    if most > _MAX_INTEGRAND:
        raise Error("ValueError: " + who + ".cdf: maxpts may be at most " + String(_MAX_INTEGRAND))
    var la = fn_array(a, q, _A_LOWER, _Q_LOWER, -1)
    var sides = 0
    var lower = 0
    if la.given():
        if la.count() == n:
            sides = 1
        elif la.count() == n * points:
            sides = 2
        else:
            raise Error("ValueError: " + who + ".cdf: lower_limit must be one corner of " + String(n)
                        + " numbers or one a point")
        owners.append(a[unsafe_offset=_A_LOWER])
        lower = enc_input(prog, 2 * la.count(), len(owners) - 1)
    cube_stages(prog, x, mean, factor, singular, own, n, points, dfw, most, close, dst, sides, lower, _seed(q, who + ".cdf"))


def cube_stages(mut prog: EncProgram, x: Int, mean: Int, factor: Int, singular: Bool, own: Int, n: Int, points: Int, dfw: Int, most: Int,
                close: List[D64], dst: Int, sides: Int, lower: Int, seed: UInt64) raises:
    """`_cube`'s stages, the boxes' lower corners in the program's words at `lower`: none (`sides` 0), one for all (1) or one a box (2).
    (lane w810: gaussian_kde's integrate_box takes them too.)"""
    var up = prog.work(2 * points * n)
    var low = prog.work(2 * points * n)
    var sign = prog.work(2 * points)
    var done = prog.work(points)
    prep_program_stage(prog.program, SH_CHECK, points, up, low, x, mean, n, sides, sign, lower, done)
    var seeds: List[D64] = [seed]
    var table = (n + 1) * (1 + SH_SHIFTS)
    var roots = prog.work(2 * table)
    prep_program_stage(prog.program, SH_ROOTS, table, roots, n + 1, _words(prog, seeds))
    comptime units = SH_SHIFTS * SH_RUNS
    var runs = points * units
    var room = prog.work(2 * runs * n)
    var parts = prog.work(2 * runs)
    var sums = prog.work(2 * points * SH_SHIFTS)
    var closew = _words(prog, close)
    # a unit's work is its points times n^2 / 2 products: above _CUBE_UNIT dimensions its points grow fewer, so it stays as long
    var widest = SH_RUN if n <= _CUBE_UNIT else max(SH_RUN * _CUBE_UNIT * _CUBE_UNIT // (n * n), 1)
    var run = min(max(most // units, 1), widest)
    var stages = max(most // (units * widest), 1)
    if stages > _CUBE_STAGES:
        raise Error("ValueError: mojolearn: the integral over " + String(n) + " dimensions of " + String(most)
                    + " points is " + String(stages) + " stages of work, more than the " + String(_CUBE_STAGES)
                    + " one call takes; pass maxpts at most " + String(_CUBE_STAGES * units * widest))
    var op = SH_CUBE_SINGULAR if singular else SH_CUBE
    var check = 1
    for s in range(stages):  # driver-loop: over the stages of points
        var before = s * SH_RUNS * run
        prep_program_stage(prog.program, op, runs, low, up, factor, n, dfw, roots, room, parts, done, run, before, own)
        prep_program_stage(prog.program, SH_CUBE_ADD, points * SH_SHIFTS, parts, sums, done, s)
        if s + 1 == check or s + 1 == stages:
            prep_program_stage(prog.program, SH_CUBE_MEAN, points, sums, dst, sign, done, before + SH_RUNS * run, closew)
            check *= 2


# ---------------------------------------------------------------- the distributions on counts and shares


def _components(d: Int, pa: FnArray) raises -> Int:
    """How many components a distribution's one vector of parameters has."""
    var who = _name(d)
    if len(pa.dims) != 1:
        raise Error("ValueError: " + who + ": the parameters must be one vector, got an array of "
                    + String(len(pa.dims)) + " dimensions")
    var k = pa.count()
    if k < (2 if d == _DIRICHLET else 1) or k > _MAX_COMPONENTS:
        raise Error("ValueError: " + who + ": the vector of parameters has " + String(k) + " components")
    return k


comptime _SHARES = "ValueError: All parameters must be greater than 0"


def _parameters(d: Int, a: FnIntPtr, pa: FnArray, n: Float64, mut good: Bool) raises -> List[D64]:
    """The parameters of a distribution on k components, checked as SciPy's: `good` False where its answers are NaN."""
    var k = _components(d, pa)
    var given = fn_numbers(a[unsafe_offset=1], k)
    var words = List[D64](capacity=k)
    var total = 0.0
    var narrow = True
    for i in range(k):  # driver-loop: over the components (the distribution's parameters)
        var v = given[i]
        words.append(dw(v))
        total += v
        if d == _MULTINOMIAL:
            narrow = narrow and Float64(Float32(v)) == v
            if v < 0.0 or v > 1.0:
                good = False
        elif d == _HYPERGEOM:
            if not _whole(v):
                raise Error("TypeError: 'm' must an array of integers.")
            if v < 0.0:
                good = False
        elif v <= 0.0:
            raise Error(String(_SHARES) if d == _DIRICHLET else String("ValueError: `alpha` must contain only positive values."))
    if d == _MULTINOMIAL:
        # (SciPy: ten epsilon of p's own type; the call's cast to float64 leaves float32 probabilities recognizable)
        var slack = 1.1920928955078125e-06 if narrow else 2.220446049250313e-15
        if not (abs(1.0 - total) <= slack):
            good = False
    if d != _DIRICHLET:
        if not _whole(n):
            raise Error(_set_refusal(d, VM_TRIALS))
        if n < 0.0:
            if d != _MULTINOMIAL and d != _HYPERGEOM:
                raise Error("ValueError: `n` must be a non-negative integer.")
            good = False
        if d == _HYPERGEOM and n > total:
            good = False
    return words^


def _whole(v: Float64) -> Bool:
    """A whole number a double holds exactly."""
    return v >= -9007199254740992.0 and v <= 9007199254740992.0 and Float64(Int(v)) == v


def _refusal(d: Int, plane: Int) -> String:
    """The words a point's x is refused in (`SH_MASS`'s FLAGS)."""
    if d == _HYPERGEOM:
        return "TypeError: 'x' must an array of integers."
    if d != _DIRICHLET:
        return "ValueError: `x` must contain only non-negative integers."
    if plane == 1:
        return "ValueError: Each entry in 'x' must be greater than or equal to zero."
    if plane == 2:
        return "ValueError: Each entry in 'x' must be smaller or equal one."
    if plane == 0:
        return "ValueError: Each entry in 'x' must be greater than zero if its alpha is less than one."
    return "ValueError: The input vector 'x' must lie within the normal simplex."


def _discrete(mut lent: StatsLent, d: Int, method: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.dirichlet, multinomial, dirichlet_multinomial and multivariate_hypergeom."""
    var who = _name(d)
    var pa = _second_array(a, q)
    var good = True
    var number = 0.0
    if d != _DIRICHLET:
        var na = fn_array(a, q, 2, _Q_THIRD, -1)
        if len(na.dims) > 0 or len(pa.dims) > 1 or lent.lends():  # (its units check the parameters where they lie)
            _discrete_many(lent, d, method, a, q, pa, na, result)
            return
        number = fn_numbers(na.address, 1)[0]
        if d == _MULTINOMIAL and abs(number) <= 9007199254740992.0:
            number = Float64(Int(number))  # (SciPy's conversion to an integer)
    var there = is_lent_word(pa.address)  # (dirichlet's vector on the device: the program checks it)
    var words = List[D64]() if there else _parameters(d, a, pa, number, good)
    var k = _components(d, pa) if there else len(words)
    var which = d - _DIRICHLET  # (the units' SHD_* row, in the same order)
    var shape = List[Int]()
    var xa = _first_array(a, q)
    var points = 1
    var given = k
    if method <= _LOGPDF:
        var rank = len(xa.dims)
        if d == _DIRICHLET:
            # (its vectors stand along the first axis, and may leave the last component out)
            if rank == 0 or (xa.dims[0] != k and xa.dims[0] != k - 1):
                raise Error("ValueError: Vector 'x' must have either the same number of entries as, or one entry fewer than, "
                            + "parameter vector 'a', but alpha.shape = (" + String(k) + ",)")
            given = xa.dims[0]
            for u in range(1, rank):  # small-loop(x's axes)
                if xa.dims[u] != 1:  # (SciPy drops an axis of one)
                    shape.append(xa.dims[u])
        else:
            if rank == 0 or xa.dims[rank - 1] != k:
                raise Error("ValueError: " + who + ": the last axis of x must have the length " + String(k))
            for u in range(rank - 1):  # small-loop(x's axes)
                shape.append(xa.dims[u])
        points = _count(shape)
    elif method == _RVS:
        shape = _draw_shape(a, q)
        points = _count(shape)
        shape.append(k)
    elif method == _MEAN or method == _VAR:
        shape.append(k)
    elif method == _COV:
        shape.append(k)
        shape.append(k)
    var fields = _one_field(FN_F64)
    var total = _count(shape)
    if not good and method == _RVS:
        raise Error("ValueError: " + who + ".rvs: the parameters are outside the distribution's domain")
    if not good or total == 0:  # (no element, or the NaN of parameters the host checked: a call with no array on the device)
        _fill(fields.alloc(0, shape), total, _nan64())
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var par: Int
    if there:
        owners.append(pa.address)
        par = enc_input(prog, 2 * k, 0)
    else:
        par = _words(prog, words)
    var numbers: List[D64] = [dw(number)]
    var nw = _words(prog, numbers)
    var refused = -1
    if there:
        var checked = prog.work(VM_PLANES)
        prep_program_stage(prog.program, SN_VECTORS + VM_CHECK, 1, par, k, nw, which, checked, 1, prog.work(2))
        refused = _fsum_tree(prog, checked + VM_VECTOR, 1)
    var o = prog.alloc(2 * total)
    # the flags read, in the order of SciPy's checks, each summed over the points
    var planes = List[Int]()
    var sums = List[Int]()
    if method <= _LOGPDF:
        owners.append(a[unsafe_offset=0])
        var x = enc_input(prog, 2 * xa.count(), len(owners) - 1)
        if d == _DIRICHLET:
            planes = [1, 2, 0, 3]
        elif d == _HYPERGEOM:
            planes = [4]
        elif d != _MULTINOMIAL:
            planes = [1, 4]
        var flags = prog.work(SH_FLAGS * points)
        # what the parameters and the trials alone decide of every point's logarithm, once: k words, and one behind them
        var held = prog.work(2 * (k + 1))
        if d != _MULTINOMIAL:
            prep_program_stage(prog.program, SH_ENTROPY_TERM, k, par, 1, nw, SH_HELD + which, held)
        prep_program_stage(prog.program, SH_ENTROPY, 1, par, k, nw, SH_HELD + which, 0, 0, held + 2 * k)
        prep_program_stage(prog.program, SH_MASS + which, points, x, k, points if d == _DIRICHLET else 1,
                           1 if d == _DIRICHLET else k, par, nw, 1 if method == _LOGPDF else 0, o, flags, given,
                           0 if d == _MULTINOMIAL else points, held)
        for u in range(len(planes)):  # driver-loop: over the refusals
            sums.append(_fsum_tree(prog, flags + planes[u] * points, points))
    elif method == _ENTROPY:
        if d == _MULTINOMIAL and number * Float64(k) > _MAX_TRIALS:
            raise Error("ValueError: multinomial.entropy: n times the number of components may be at most "
                        + String(Int(Float64(_MAX_TRIALS))))
        var share = 1 if d == _DIRICHLET else 0
        var runs = 1 if share != 0 else max((Int(number) - 1 + SH_COUNTS - 1) // SH_COUNTS, 1)
        var terms = prog.work(2 * k * runs)
        prep_program_stage(prog.program, SH_ENTROPY_TERM, k * runs, par, runs, nw, share, terms)
        prep_program_stage(prog.program, SH_ENTROPY, 1, par, k, nw, share, terms, runs, o)
    elif method == _RVS:
        var seeds: List[D64] = [_seed(q, who + ".rvs")]
        var seedw = _words(prog, seeds)
        if d == _DIRICHLET:
            var draws = prog.work(2 * points * k)
            prep_program_stage(prog.program, SH_GAMMA_DRAW, points * k, par, k, seedw, draws)
            prep_program_stage(prog.program, SH_SHARE, points, draws, k, o)
        else:
            prep_program_stage(prog.program, SH_COUNT_DRAW, points, par, k, nw, 1 if d == _HYPERGEOM else 0, seedw, o)
    else:
        var moment = SHM_MEAN if method == _MEAN else (SHM_VAR if method == _VAR else SHM_COV)
        var sum_ = prog.work(2)
        prep_program_stage(prog.program, SH_ENTROPY, 1, par, k, nw, SH_HELD + SHD_N, 0, 0, sum_)
        prep_program_stage(prog.program, SH_MOMENT + which, total, par, k, nw, moment, o, sum_)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if refused >= 0 and _w32(arena, refused) != 0.0:
        raise Error(String(_SHARES))
    for u in range(len(planes)):  # driver-loop: over the refusals
        if _w32(arena, sums[u]) != 0.0:
            raise Error(_refusal(d, planes[u]))
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- several numbers of trials, several vectors (lane w816)


def _spread(mut prog: EncProgram, src: Int, dims: List[Int], shape: List[Int], words: Int) -> Int:
    """The items of `words` words each at `src`, an array of shape `dims`, one for each place of `shape` (NumPy's broadcasting)."""
    if _count(dims) == _count(shape):  # (the axes that differ are of one)
        return src
    var rank = len(shape)
    var desc: List[Int] = [rank + 1]
    for k in range(rank):  # small-loop(the axes)
        desc.append(shape[k])
    desc.append(words)
    var strides = List[Int](length=rank, fill=0)
    var stride = words
    for u in range(len(dims)):  # small-loop(the axes)
        var k = len(dims) - 1 - u
        if dims[k] != 1:
            strides[rank - 1 - u] = stride
        stride *= dims[k]
    for k in range(rank):  # small-loop(the axes)
        desc.append(strides[k])
    desc.append(1)
    var total = _count(shape) * words
    var spread = prog.work(total)
    prep_program_stage(prog.program, SP_ORDER_GATHER, total, src, prog.put_ints(desc), spread)
    return spread


def _leading(dims: List[Int]) -> List[Int]:
    """The axes before the last."""
    var kept = List[Int]()
    for k in range(len(dims) - 1):  # small-loop(the axes)
        kept.append(dims[k])
    return kept^


def _set_refusal(d: Int, plane: Int) -> String:
    """The words a set's vector (VM_VECTOR) or number of trials (VM_TRIALS) is refused in, `_parameters`'."""
    if plane == VM_VECTOR:
        return ("TypeError: 'm' must an array of integers." if d == _HYPERGEOM
                else "ValueError: `alpha` must contain only positive values.")
    return "TypeError: 'n' must an array of integers." if d == _HYPERGEOM else "ValueError: `n` must be a non-negative integer."


def _discrete_many(mut lent: StatsLent, d: Int, method: Int, a: FnIntPtr, q: FnIntPtr, pa: FnArray, na: FnArray, result: Int) raises:
    """multinomial, dirichlet_multinomial and multivariate_hypergeom of arrays of parameters: n of any shape, the vectors along the
    parameters' last axis, x's along x's, the axes before them broadcast together (SciPy's shapes). Every answer is that of the
    call with its own vector and its own n (x_prep/stats_vectors_many.mojo A SET)."""
    var who = _name(d)
    if len(pa.dims) == 0:
        raise Error("ValueError: " + who + ": the parameters must be one vector, got an array of 0 dimensions")
    var k = pa.dims[len(pa.dims) - 1]
    if k < 1 or k > _MAX_COMPONENTS:
        raise Error("ValueError: " + who + ": the vector of parameters has " + String(k) + " components")
    var vectors = _leading(pa.dims)
    var xa = _first_array(a, q)
    var points = List[Int]()
    var shapes: List[List[Int]] = [vectors.copy(), na.dims.copy()]
    if method <= _LOGPDF:
        if len(xa.dims) == 0 or xa.dims[len(xa.dims) - 1] != k:
            raise Error("ValueError: " + who + ": the last axis of x must have the length " + String(k))
        points = _leading(xa.dims)
        shapes.append(points.copy())
    var shape = _broadcast(shapes)
    if method == _RVS and q[unsafe_offset=_Q_SIZE_COUNT] != 0:
        var given = _draw_shape(a, q)
        var fits = len(shape) <= len(given)
        for u in range(min(len(shape), len(given))):  # small-loop(the axes)
            var e = shape[len(shape) - 1 - u]
            fits = fits and (e == 1 or e == given[len(given) - 1 - u])
        if not fits:
            raise Error("ValueError: Output size " + fn_shape_text(given) + " is not compatible with broadcast dimensions of inputs "
                        + fn_shape_text(shape) + ".")
        shape = given^
    var sets = _count(shape)
    var item = 1
    var answer = shape.copy()
    if method == _RVS or method == _MEAN or method == _VAR or method == _COV:
        item = k
        answer.append(k)
    if method == _COV:
        item = k * k
        answer.append(k)
    var total = sets * item
    var fields = _one_field(FN_F64)
    if total == 0:
        _ = fields.alloc(0, answer)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [pa.address, na.address]
    var par = _spread(prog, enc_input(prog, 2 * pa.count(), 0), vectors, shape, 2 * k)
    var given_n = _spread(prog, enc_input(prog, 2 * na.count(), 1), na.dims, shape, 2)
    var trials = prog.work(2 * sets)
    var flags = prog.work(VM_PLANES * sets)
    var which = d - _DIRICHLET  # (the units' SHD_* row, in the same order)
    prep_program_stage(prog.program, SN_VECTORS + VM_CHECK, sets, par, k, given_n, which, flags, sets, trials)
    var refused_vector = _fsum_tree(prog, flags + VM_VECTOR * sets, sets)
    var refused_trials = _fsum_tree(prog, flags + VM_TRIALS * sets, sets)
    var outside = _fsum_tree(prog, flags + VM_BAD * sets, sets)
    var o = prog.alloc(2 * total)
    # the flags of x read, in the order of SciPy's checks
    var planes = List[Int]()
    var sums = List[Int]()
    if method <= _LOGPDF:
        owners.append(xa.address)
        var x = _spread(prog, enc_input(prog, 2 * xa.count(), 2), points, shape, 2 * k)
        if d == _HYPERGEOM:
            planes = [4]
        elif d != _MULTINOMIAL:
            planes = [1, 4]
        var refused = prog.work(SH_FLAGS * sets)
        prep_program_stage(prog.program, SN_VECTORS + VM_MASS + which, sets, x, k, 1, k, par, trials, 1 if method == _LOGPDF else 0, o,
                           refused, k, sets, flags + VM_BAD * sets)
        for u in range(len(planes)):  # driver-loop: over the refusals
            sums.append(_fsum_tree(prog, refused + planes[u] * sets, sets))
    elif method == _ENTROPY:
        var each = fn_numbers(na.address, na.count())
        var most = 0.0
        for u in range(len(each)):  # driver-loop: over the numbers of trials (the length of the sums)
            if each[u] <= 9007199254740992.0:
                most = max(most, each[u])
        if most * Float64(k) * Float64(sets) > _MAX_TRIALS:
            raise Error("ValueError: multinomial.entropy: the largest n times the number of components, over all the distributions of "
                        + "the call, may be at most " + String(Int(Float64(_MAX_TRIALS))))
        var runs = max((Int(most) - 1 + SH_COUNTS - 1) // SH_COUNTS, 1)
        var terms = prog.work(2 * sets * k * runs)
        prep_program_stage(prog.program, SN_VECTORS + VM_ENTROPY_TERM, sets * k * runs, par, runs, trials, k, terms)
        prep_program_stage(prog.program, SN_VECTORS + VM_ENTROPY, sets, terms, k * runs, trials, o, flags + VM_BAD * sets)
    elif method == _RVS:
        var seeds: List[D64] = [_seed(q, who + ".rvs")]
        prep_program_stage(prog.program, SN_VECTORS + VM_COUNT_DRAW, sets, par, k, trials, 1 if d == _HYPERGEOM else 0, _words(prog, seeds), o)
    else:
        var moment = SHM_MEAN if method == _MEAN else (SHM_VAR if method == _VAR else SHM_COV)
        prep_program_stage(prog.program, SN_VECTORS + VM_MOMENT + which, total, par, k, trials, moment, o, flags + VM_BAD * sets, item)
    lent.put(fields, 0, answer, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, refused_vector) != 0.0:
        raise Error(_set_refusal(d, VM_VECTOR))
    if _w32(arena, refused_trials) != 0.0:
        raise Error(_set_refusal(d, VM_TRIALS))
    if method == _RVS and _w32(arena, outside) != 0.0:
        raise Error("ValueError: " + who + ".rvs: the parameters are outside the distribution's domain")
    for u in range(len(planes)):  # driver-loop: over the refusals
        if _w32(arena, sums[u]) != 0.0:
            raise Error(_refusal(d, planes[u]))
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- vonmises_fisher (lane w769)


def _fisher(mut lent: StatsLent, method: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.vonmises_fisher: pdf, logpdf, rvs, entropy."""
    var xa = _first_array(a, q)
    var ma = _second_array(a, q)
    if len(ma.dims) > 1:
        raise Error("ValueError: 'mu' must have one-dimensional shape.")
    var n = ma.count()
    var there = is_lent_word(ma.address)  # (a direction on the device: the program checks it, by the points' own unit)
    if not there:
        var mu = fn_numbers(a[unsafe_offset=1], n)
        var square = D64_ZERO
        for i in range(n):  # driver-loop: over the coordinates (the distribution's parameters)
            square = dadd(square, dmul(dw(mu[i]), dw(mu[i])))
        if not dle(dabs(dsub(dsqrt(square), D64_ONE)), dw(1.001e-5)):
            raise Error(String(_NO_DIRECTION))
    if n < 2:
        raise Error("ValueError: 'mu' must have at least two entries.")
    if n > _MAX_COMPONENTS:
        raise Error("ValueError: vonmises_fisher: 'mu' may have at most " + String(_MAX_COMPONENTS) + " entries")
    var kappa = f[unsafe_offset=0]
    if not (kappa >= 0.0) or kappa > 1.7976931348623157e308:
        raise Error("ValueError: 'kappa' must be a positive scalar.")
    if kappa == 0.0:
        raise Error("ValueError: For 'kappa=0' the von Mises-Fisher distribution becomes the uniform distribution on the "
                    + "sphere surface.")
    var shape = List[Int]()
    var points = 1
    if method <= _LOGPDF:
        var rank = len(xa.dims)
        if rank == 0 or xa.dims[rank - 1] != n:
            raise Error("ValueError: The dimensionality of the last axis of 'x' must match the dimensionality of the von Mises "
                        + "Fisher distribution.")
        for k in range(rank - 1):  # small-loop(x's axes)
            shape.append(xa.dims[k])
        points = _count(shape)
    elif method == _RVS:
        shape = _draw_shape(a, q)
        points = _count(shape)
        shape.append(n)
    var fields = _one_field(FN_F64)
    if points == 0:
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=1]]
    var center = enc_input(prog, 2 * n, 0)
    var refused = -1
    if there:
        var checked = prog.work(1)
        prep_program_stage(prog.program, SH_FISHER_UNIT, 1, center, n, checked, 0, 0)
        refused = _fsum_tree(prog, checked, 1)
    var numbers: List[D64] = [dw(kappa)]
    var kappaw = _words(prog, numbers)
    var words = 2 * _count(shape)
    var o: Int
    var bad = -1
    if method == _RVS:
        var seeds: List[D64] = [_seed(q, "vonmises_fisher.rvs")]
        var seedw = _words(prog, seeds)
        var none: List[D64] = [D64_ZERO]
        var draws = prog.work(words)
        # n - 1 normal draws a sample, and its n-th word for the height
        prep_program_stage(prog.program, SH_NORMAL, points * n, n - 1, _words(prog, none), seedw, draws)
        prep_program_stage(prog.program, SH_FISHER_HEIGHT, points, n, kappaw, seedw, draws)
        o = prog.alloc(words)
        prep_program_stage(prog.program, SH_FISHER_DRAW, points, center, n, draws, o)
    else:
        var norm = prog.alloc(4)
        prep_program_stage(prog.program, SH_FISHER_NORM, 1, kappaw, n, norm)
        o = norm + 2
        if method <= _LOGPDF:
            owners.append(a[unsafe_offset=0])
            var x = enc_input(prog, 2 * points * n, 1)
            var flags = prog.work(points)
            prep_program_stage(prog.program, SH_FISHER_UNIT, points, x, n, flags, 0, 0)
            bad = _fsum_tree(prog, flags, points)
            o = prog.alloc(words)
            prep_program_stage(prog.program, SH_FISHER, points, x, center, n, kappaw, norm, 1 if method == _LOGPDF else 0, o)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if refused >= 0 and _w32(arena, refused) != 0.0:
        raise Error(String(_NO_DIRECTION))
    if bad >= 0 and _w32(arena, bad) != 0.0:
        raise Error(String(_NOT_UNIT))
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


comptime _NOT_UNIT = "ValueError: 'x' must be unit vectors of norm 1 along last dimension."
comptime _NO_DIRECTION = "ValueError: 'mu' must be a unit vector of norm 1."


def _fisher_fit(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.vonmises_fisher.fit: the mean direction and the kappa of greatest likelihood."""
    var xa = _first_array(a, q)
    if len(xa.dims) != 2:
        raise Error("ValueError: 'x' must be two dimensional.")
    var rows = xa.dims[0]
    var n = xa.dims[1]
    if rows < 1 or n < 2:
        raise Error("ValueError: vonmises_fisher.fit: 'x' must hold at least one vector of at least two entries")
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, 2 * rows * n, 0)
    var flags = prog.work(rows)
    var units = prog.work(2 * rows * n)
    prep_program_stage(prog.program, SH_FISHER_UNIT, rows, x, n, flags, 1, units)
    var bad = _fsum_tree(prog, flags, rows)
    var left = rows
    while True:  # driver-loop: over the sum's levels (log_1024 of the rows)
        var blocks = (left + SH_ROWS - 1) // SH_ROWS
        var sums = prog.work(2 * blocks * n)
        prep_program_stage(prog.program, SH_FISHER_SUM, blocks * n, units, left, n, sums)
        units = sums
        left = blocks
        if blocks == 1:
            break
    var o = prog.alloc(2 * (n + 1))
    prep_program_stage(prog.program, SH_FISHER_FIT, 1, units, n, rows, o)
    var found = o + 2 * n
    if lent.lends():  # (the answers stay on the device: kappa's word again, for the host's refusal)
        found = told(prog, o + 2 * n)
    var names: List[String] = ["mu", "kappa"]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var fields = FnResult(names^, dtypes^)
    var along = List[Int](length=1, fill=n)
    lent.put(fields, 0, along, o)
    lent.put(fields, 1, List[Int](), o + 2 * n)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, bad) != 0.0:
        raise Error(String(_NOT_UNIT))
    if disnan(_read_d(arena, found)):
        # (brentq's words, where the resultant is 0 or 1: directions that cancel, or all of them the same)
        raise Error("ValueError: f(a) and f(b) must have different signs")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- uniform_direction (lane w808)


def _direction(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.uniform_direction.rvs: `dim` normal draws of the stream over their length, a point of the unit sphere (Marsaglia
    1972), a draw an index past size's axes."""
    var dim = f[unsafe_offset=0]
    if not (dim >= 1.0) or not _whole(dim):
        raise Error("ValueError: Dimension of vector must be specified, and must be an integer greater than 0.")
    if dim > Float64(_MAX_COMPONENTS):
        raise Error("ValueError: uniform_direction: 'dim' may be at most " + String(_MAX_COMPONENTS))
    var n = Int(dim)
    var shape = _draw_shape(a, q)
    var points = _count(shape)
    shape.append(n)
    var total = points * n
    var fields = _one_field(FN_F64)
    if total > 0:
        lent.stay(q[unsafe_offset=_Q_KEEP])
        var prog = EncProgram(xprep_r3("work"))
        var owners = List[Int]()
        var seeds: List[D64] = [_seed(q, "uniform_direction.rvs")]
        var seedw = _words(prog, seeds)
        var none: List[D64] = [D64_ZERO]
        var nonew = _words(prog, none)
        # every draw of the call from stream 0, one after another (the unit's one sample of `total` draws)
        var draws = prog.work(2 * total)
        prep_program_stage(prog.program, SH_NORMAL, total, total, nonew, seedw, draws)
        var flags = prog.work(points)
        var o = prog.alloc(2 * total)
        prep_program_stage(prog.program, SH_FISHER_UNIT, points, draws, n, flags, 1, o)
        lent.put(fields, 0, shape, o)
        var ran = lent.run(prog, owners, fields)
        lent.land(ran)
        _ = ran^  # read above
    else:
        _ = fields.alloc(0, shape)
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_vectors_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.vectors.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SH_FN_ADDRESSES or np != SH_FN_INTS or nf != SH_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats vectors entry: the request layout differs")
        if operation < 0 or operation >= SH_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown stats vectors function " + String(operation))
        var r = _Request(aa, pp, ff)
        var lent = StatsLent()
        lend_arrays(lent, r.a, r.q, SH_FN_ADDRESSES, _Q_DTYPES)
        var a = lent.words(r.a)
        if operation < 16:
            _elliptic(lent, operation // 8, operation % 8, a, r.q, r.f, result)
        elif operation == 54:
            _direction(lent, a, r.q, r.f, result)
        elif operation == 53:
            _fisher_fit(lent, a, r.q, result)
        elif operation >= 48:
            _fisher(lent, operation % 8, a, r.q, r.f, result)
        else:
            _discrete(lent, operation // 8, operation % 8, a, r.q, r.f, result)
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
