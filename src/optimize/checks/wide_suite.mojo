# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LEAST SQUARES OVER BINARY64 WORDS, its types one by one against answers worked by hand (the TestSuite entry is checks/native_tests/lsq_wide_check.mojo).
Every answer is asked to 1e-13 of its own size, which no float32 number reaches: a narrow step anywhere fails it.

THE PROBLEM of the passes: r_e(x) = b_e + x over three points, b = (1, 2, 3). At x = -1 the residuals are 0, 1, 2: the terms' sum is 5, the rows [1 | r_e],
and of their triangle R_00^2 = 3, R_00 R_01 = 3, R_01^2 + R_11^2 = 5.

THE MODEL: the rows (3, 5), (4, 10): R_00^2 = 25, R_00 R_01 = 55, R_01^2 + R_11^2 = 125. J^T r = 55, |J| = 5, the Gauss-Newton solve 55 / 25, with the
damping 25 it is 55 / 50, and so with a bounds' diagonal block of 25; the covariance is 1 / 25.

THE CHAIN: two nodes and a border, s_0 - s_1 = 0, q = 2, s_1 + q = 5: x = (q, s_0, s_1) = (2, 3, 3). z = R^-T x has |z| = |w|, A^T w = x: w = (3, -4, 6),
|w|^2 = 61."""
from checks.native_tests.testsuite_cases import require
from autograd.program_literals import ProgramLiterals
from core.d64_words import dv, dw
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.lsq_body import LsqForm, LsqProblem, LsqSettings
from optimize.lsq_cells import LOSS_LINEAR, LSQ_SCALED_R, WEIGHT_NONE
from optimize.lsq_chain import CH_D, CH_E, CH_TRIANGLE, CH_X, CH_Z, ChainFactor
from optimize.lsq_chain_cells import ChainShape
from optimize.lsq_drive import LsqDrive, lsq_dogbox, lsq_lm, lsq_trf
from optimize.lsq_drive_words import DH_COST, DH_STATUS, DV_D, DV_DIAG, DV_X, drive_words, dv_at
from optimize.lsq_grouped import grouped_host_rows
from optimize.lsq_lsmr_body import lsmr_defaults
from optimize.lsq_model import LsqModel, LsqWords, MH_GRADIENT, MH_NORMS, MH_STEP
from optimize.lsq_point import lsq_host_factor, lsq_host_levels, lsq_host_open, lsq_host_rows, lsq_host_sum
from optimize.lsq_triangle import triangle_host
from optimize.lsq_whole import lsq_lower_factor, whole_host_open, whole_host_rows, whole_host_terms
from optimize.width_vectors import word_at
from usermodel.checks.usermodel_suite import Rec
from usermodel.lower import um_lower_record, um_widen_plan
from usermodel.point import um_point_plan

comptime _W = DType.uint64
#: no bound
comptime FAR = Float64(1e300)


def near(got: UInt64, want: Float64, what: String) raises:
    """`got`'s number within 1e-13 of `want`'s size (or of 1)."""
    var off = abs(dv(got) - want)
    require(off <= 1e-13 * max(abs(want), 1.0), what + " is " + String(dv(got)) + ", not " + String(want))


def near_size(got: UInt64, want: Float64, what: String) raises:
    near(dw(abs(dv(got))), want, what)


def shifted_plan() raises -> List[Float32]:
    """The plan of r_e(x) = b_e + x, b = (1, 2, 3)."""
    var none = List[Int]()
    var no_numbers = List[Float32]()
    var q = Rec()
    q.put(1)
    q.shape1(1)
    q.put(1)
    q.shape1(3)
    q.put(1)
    var both: List[Int] = [-1, 0]
    q.node(2, both, none, no_numbers)
    q.put(1)
    q.put(1)
    q.shape1(3)
    var b: List[Float32] = [1.0, 2.0, 3.0]
    return um_lower_record(q.xi, q.xf, b, "shifted")


def _triangle_of(r: List[UInt64], a: Float64, b: Float64, c: Float64, what: String) raises:
    """A 2 x 2 triangle by the products that do not depend on its rows' signs."""
    near(dw(dv(r[0]) * dv(r[0])), a, what + ": R_00^2")
    near(dw(dv(r[0]) * dv(r[1])), b, what + ": R_00 R_01")
    near(dw(dv(r[1]) * dv(r[1]) + dv(r[3]) * dv(r[3])), c, what + ": the second column's square")
    require(r[2] == UInt64(0), what + ": a word below the diagonal")


def check_wide_passes() raises:
    """The point form's, the whole form's and the grouped form's terms, sums and rows (module note THE PROBLEM)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var plan = shifted_plan()
        var made = um_point_plan(plan)
        require(made.ok, "the shifted program has a point plan: " + made.why)
        var narrow = made.take()
        var nothing = ProgramLiterals()
        var pp = um_widen_plan(narrow, nothing)
        var x: List[UInt64] = [dw(-1.0)]
        var x_at = Int(x.unsafe_ptr())
        var terms = List[UInt64]()
        var scratch = List[UInt64]()
        var rows = List[UInt64]()
        lsq_host_open(pp, 3, 1, terms, scratch, rows)
        var sums = lsq_host_sum(pp, x_at, 3, x_at, x_at, 0, LOSS_LINEAR, dw(1.0), terms, scratch)
        near(dw(dv(sums[0]) + dv(sums[1]) + dv(sums[2])), 5.0, "the point form's sum")
        lsq_host_rows(pp, x_at, 3, 1, x_at, x_at, LSQ_SCALED_R, LOSS_LINEAR, dw(1.0), rows, scratch)
        var r = lsq_host_factor(rows, 3, 2)
        _triangle_of(r, 3.0, 3.0, 5.0, "the point form")
        var whole = um_widen_plan(plan, nothing)
        whole_host_open(whole, 3, 1, terms, scratch, rows)
        whole_host_terms(whole, x_at, 3, x_at, x_at, 0, LOSS_LINEAR, dw(1.0), terms, scratch)
        var levels = lsq_host_levels(terms)
        near(dw(dv(levels[0]) + dv(levels[1]) + dv(levels[2])), 5.0, "the whole form's sum")
        whole_host_rows(whole, x_at, 3, 1, x_at, x_at, LSQ_SCALED_R, LOSS_LINEAR, dw(1.0), rows, scratch)
        var w = lsq_host_factor(rows, 3, 2)
        _triangle_of(w, 3.0, 3.0, 5.0, "the whole form")
        var structure: List[UInt64] = [dw(1.0), dw(0.0), dw(1.0), dw(1.0), dw(1.0)]
        grouped_host_rows(whole, structure, x_at, 3, 1, x_at, x_at, LSQ_SCALED_R, LOSS_LINEAR, dw(1.0), rows, scratch)
        var g = lsq_host_factor(rows, 3, 2)
        _triangle_of(g, 3.0, 3.0, 5.0, "the grouped form")
        _ = len(x)
        # the covariance's factor: (4, 2; 2, 10) = L L^T, L = (2, 0; 1, 3)
        var sigma: List[UInt64] = [dw(4.0), dw(2.0), dw(2.0), dw(10.0)]
        require(lsq_lower_factor(sigma, 2), "a positive definite matrix has a factor")
        near(sigma[0], 2.0, "L_00")
        near(sigma[2], 1.0, "L_10")
        near(sigma[3], 3.0, "L_11")


def check_wide_triangle() raises:
    """optimize/lsq_triangle.mojo over more than one level: 33 rows (1, i), i = 0 .. 32, of 2 columns are five blocks of 8 rows, then nine rows are two blocks, then
    one of three rows: R_00^2 = 33, R_00 R_01 = 528, the second column's square 32 x 33 x 65 / 6 = 11440. And rows of zeros: a triangle of zeros."""
    var a = List[UInt64](length=66, fill=UInt64(0))
    for i in range(33):  # small-loop(the rows)
        a[2 * i] = dw(1.0)
        a[2 * i + 1] = dw(Float64(i))
    var r = triangle_host[_W](Int(a.unsafe_ptr()), 33, 2)
    _ = len(a)
    _triangle_of(r, 33.0, 528.0, 11440.0, "three levels")
    var zeros = List[UInt64](length=6, fill=UInt64(0))
    var none = triangle_host[_W](Int(zeros.unsafe_ptr()), 3, 2)
    _ = len(zeros)
    for k in range(4):  # small-loop(the triangle)
        require(none[k] == UInt64(0), "a matrix of zeros: word " + String(k))


def check_wide_model() raises:
    """`LsqModel` and `LsqWords` (module note THE MODEL)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var strip = List[UInt64](length=drive_words(1), fill=UInt64(0))
        strip[dv_at(1, DV_D)] = dw(1.0)
        strip[dv_at(1, DV_DIAG)] = dw(25.0)
        strip[dv_at(1, DV_X)] = dw(2.0)
        var words = LsqWords[_W](1, strip^)
        var model = LsqModel[_W]()
        model.open_host(1, 2, True, True)
        var rows: List[UInt64] = [dw(3.0), dw(5.0), dw(4.0), dw(10.0)]
        model.t = lsq_host_factor(rows, 2, 2)
        model.diagonal(words, dv_at(1, DV_D))
        model.measure(False, False, True)
        near(model.home[MH_GRADIENT], 55.0, "J^T r")
        near(model.home[MH_NORMS], 5.0, "the column's norm")
        near(model.home[MH_STEP], 55.0 / 25.0, "the Gauss-Newton solve")
        model.damped(dw(5.0))
        near(model.home[MH_STEP], 55.0 / 50.0, "the damped solve")
        model.reset(words, dv_at(1, DV_D), dv_at(1, DV_DIAG))
        near(model.home[MH_STEP], 55.0 / 50.0, "the solve with a bounds' diagonal block")
        model.curves(words, dv_at(1, DV_X), 1)
        near(model.work[model.pairs_at()], 100.0, "|J x|^2 at x = 2")
        model.newton(words, 1, dw(0.0))
        near(model.home[1], -55.0 / 25.0, "the free column's step")
        var inverse = List[UInt64](length=1, fill=UInt64(0))
        var diagonal = List[UInt64]()
        model.covariance(word_at[_W](Int(inverse.unsafe_ptr())), diagonal)
        near(inverse[0], 1.0 / 25.0, "the covariance")
        near_size(diagonal[0], 5.0, "R's diagonal")
        words.close()
        model.close()


def check_wide_chain() raises:
    """`ChainFactor` (module note THE CHAIN)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var chain = ChainFactor[_W](ChainShape(1, 1, 1, 2), False)
        chain.words[CH_TRIANGLE][0] = dw(1.0)
        chain.words[CH_TRIANGLE][1] = dw(-1.0)
        chain.words[CH_TRIANGLE][10] = dw(1.0)
        chain.words[CH_TRIANGLE][11] = dw(2.0)
        chain.words[CH_TRIANGLE][16] = dw(1.0)
        chain.words[CH_TRIANGLE][18] = dw(1.0)
        chain.words[CH_TRIANGLE][19] = dw(5.0)
        for a in range(3):  # small-loop(the unknowns)
            chain.words[CH_D][a] = dw(1.0)
            chain.words[CH_E][a] = dw(0.0)
        chain.factor()
        chain.solve()
        chain.turned()
        near(chain.words[CH_X][0], 2.0, "the border")
        near(chain.words[CH_X][1], 3.0, "the first node")
        near(chain.words[CH_X][2], 3.0, "the second node")
        var size = 0.0
        for a in range(3):  # small-loop(the unknowns)
            size += dv(chain.words[CH_Z][a]) * dv(chain.words[CH_Z][a])
        near(dw(size), 61.0, "|R^-T x|^2")
        chain.close()


def _solved(lsmr: Bool, which: Int, what: String) raises:
    """The problem of the passes by one method (0 trf, 1 lm, 2 dogbox) from x = 0: x = -2, where the residuals are -1, 0, 1 and the cost is 1. The
    first radius is 1, so the step that reaches x is the second."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var nothing = ProgramLiterals()
        var form = LsqForm(shifted_plan(), False)
        var problem = LsqProblem[_W](form, um_widen_plan(form.pp, nothing), List[UInt64](), List[UInt64](length=1, fill=dw(1.0)), WEIGHT_NONE, lsmr,
                                     List[UInt64]())
        var o = LsqSettings[_W](dw(1e-15), dw(1e-15), dw(1e-13), LOSS_LINEAR, dw(1.0), which == 1, 100)
        var inner = lsmr_defaults[_W](lsmr)
        var x: List[UInt64] = [dw(0.0)]
        var scale: List[UInt64] = [dw(1.0)]
        var bounds: List[UInt64] = [dw(-FAR), dw(FAR)]
        problem.open(o.loss, o.f_scale)
        var drive = LsqDrive[_W](1, 3, o, x, 0, scale, bounds, False, which == 1, dw(100.0), inner, which == 2)
        if which == 0:
            lsq_trf(problem, drive, o, inner, False)
        elif which == 1:
            lsq_lm(problem, drive, o)
        else:
            lsq_dogbox(problem, drive, o, inner)
        require(not drive.bad(), what + ": the solve starts")
        near(drive.words.words[dv_at(1, DV_X)], -2.0, what + ": x")
        near(drive.h(DH_COST).w, 1.0, what + ": the cost")
        require(drive.code(DH_STATUS) > 0, what + ": a test is met")
        drive.close()
        problem.close()


def check_wide_solves() raises:
    """`LsqProblem`, `LsqDrive` and the methods' stages, each method and both trust-region solvers."""
    _solved(False, 0, "trf")
    _solved(False, 1, "lm")
    _solved(False, 2, "dogbox")
    _solved(True, 0, "trf with lsmr")
    _solved(True, 2, "dogbox with lsmr")


def run_checks() raises:
    check_wide_solves()
    check_wide_passes()
    check_wide_triangle()
    check_wide_model()
    check_wide_chain()
