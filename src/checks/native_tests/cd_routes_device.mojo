# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native device checks of the coordinate descent's routes that no default fit of an identical library takes: the
fused / two-step row sweeps of selection='random' (solver/impl/cd.mojo `cd_random_step_sweep`, taken by a fit under
-D MOJOLEARN_CD_RANDOM_FUSED), the `fast` covariance form given a Gram matrix and its route rule (solver/impl/cd_fast.mojo,
taken on one device under -D MOJOLEARN_CD_FAST_GRAM_SWEEPS), its row sweeps over several devices (precompute=False
there, `cd_fast_rows_fit`; here several ranks of one device) and the `fast` LassoCV grid's random order
(x_linear/enetcv_fast.mojo). Each is a plain function, so this check calls it in every build, with the defines and
without; built with a define, `test_random_fit_routes_agree` and `test_one_device_route` cover the fit's own route.

Every expectation is worked by hand, or is the in-place form's own bits:
- x1 = [1, 1, -1, -1], x2 = [1, -1, 1, -1] (orthogonal, x_j . x_j = 4), y = [3, 1, -1, -3], so x1 . y = 8 and x2 . y =
  4; Lasso at l1 = alpha n = 2: w = (soft(8, 2) / 4, soft(4, 2) / 4) = (1.5, 0.5) in any order once each coordinate has
  been drawn, and the residual is y - 1.5 x1 - 0.5 x2 = [1, 0, 0, -1]. In the first epoch every drawn coordinate goes
  from 0 to its value, so the largest change and the largest coefficient are both the largest value drawn.
- the same X'y with the matrix diag(8, 8) given in place of X'X = diag(4, 4): w = ((8 - 2) / 8, (4 - 2) / 8) = (0.75,
  0.25), read from the given matrix only.
- LassoCV(alphas=[1/64], cv=2, fit_intercept=False, max_iter=1) on X = I (16 x 16), y = 1: the refit has G = I, X'y =
  1 and l1 = 16 / 64 = 1/4, so one epoch leaves w_j = 3/4 at every coordinate it visits and 0 at the others: all
  sixteen in the cyclic order, the epoch's draws (with replacement) in the random one.

The same bits: a drawn sweep of the fused / two-step form makes the in-place form's updates in the same order, so in
an identical build coefficients and residual agree word for word on a correlated design whose rows span several leaves
and blocks, with coordinates drawn twice in a row. A `fast` build forms the in-place dot with another kernel; there they
agree to 1e-4.

Light fixtures; a few fits of a few rows: nothing to split. The fault arms (tools/identity_lanes/native_faults.checks):
solver/sabotage/w964_cd_random_repeat.patch, solver/sabotage/w964_cd_fast_given_diagonal.patch,
solver/sabotage/w1099_cd_rows_first_rank.patch and x_linear/sabotage/w964_enetcv_fast_cyclic.patch.
"""
from std.memory import bitcast
from std.testing import TestSuite
from max.gpu.host import DeviceContext

from checks.native_tests.kit import download, upload
from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan, device_plan_current
from core.identity_trace import IdentityTrace
from gemm.checks.gemm_fold import contract_partition
from gemm.checks.gemm_identical import PLAN_SPLITK
from solver.checks.profile_dot import profile_dot_workspace_floats
from solver.impl.cd import CdLaunch, cd_fit_traced, cd_random_step_sweep
from solver.impl.cd_fast import CD_FAST_GRAM_SWEEPS, cd_fast_covariance_fit, cd_fast_covariance_route, cd_fast_rows_fit
from solver.impl.cd_gram_rule import CD_PRECOMPUTE_AUTO, CD_PRECOMPUTE_FALSE, CD_PRECOMPUTE_GIVEN, CD_PRECOMPUTE_TRUE
from solver.impl.cd_selection import cd_random_coordinate
from solver.impl.linalg.axpy import AXPY_TPB
from solver.impl.linalg.norm import col_norm_l2_squared
from solver.impl.solvers.params import LOSS_SQRD_LOSS
from solver.multi_gpu import DotShard
from x_linear.cd import ECV_IP_RANDOM, ECV_IP_WORDS
from x_linear.enetcv_fast import enetcv_fast


def _orthogonal_x() -> List[Float32]:
    """x1 then x2, column-major 4 x 2."""
    var x: List[Float32] = [1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    return x^


def _orthogonal_y() -> List[Float32]:
    var y: List[Float32] = [3.0, 1.0, -1.0, -3.0]
    return y^


def _drawn_sweeps(x: List[Float32], y: List[Float32], n: Int, d: Int, l1: Float32, epochs: Int,
                  seed: Int) raises -> List[Float32]:
    """`epochs` drawn sweeps from zero coefficients: the d coefficients, the n residual words, then the last sweep's
    (-r, largest coefficient, largest change). tol = -1: no sweep is a candidate stop, so every one runs."""
    var ctx = DeviceContext()
    var part = contract_partition(n)
    var dx = upload[DType.float32](ctx, x)
    var residual = upload[DType.float32](ctx, y)
    var coef = ctx.enqueue_create_buffer[DType.float32](d)
    var squared = ctx.enqueue_create_buffer[DType.float32](d)
    var conv = ctx.enqueue_create_buffer[DType.float32](3)
    var conv_b = ctx.enqueue_create_buffer[DType.float32](3)
    var ws_a = ctx.enqueue_create_buffer[DType.float32](max(part[1], 1))
    var ws_b = ctx.enqueue_create_buffer[DType.float32](max(part[1], 1))
    var ws_dot = ctx.enqueue_create_buffer[DType.float32](profile_dot_workspace_floats(n))
    var cst = ctx.enqueue_create_buffer[DType.float32](4)
    ctx.enqueue_memset(coef, Float32(0.0))
    ctx.enqueue_memset(cst, Float32(0.0))
    var held = List[DotShard]()
    col_norm_l2_squared(ctx, squared, dx, d, n, ws_dot, held)
    var order = List[Int](length=d, fill=0)
    for e in range(epochs):
        cd_random_step_sweep(ctx, dx, residual, coef, squared, conv, conv_b, ws_a, ws_b, cst, order, seed, e, n, d,
                             part[0], part[1], l1, -l1, Float32(-1.0))
    var words = download[DType.float32](ctx, coef, d)
    var rest = download[DType.float32](ctx, residual, n)
    var last = download[DType.float32](ctx, conv, 3)
    for i in range(n):
        words.append(rest[i])
    for i in range(3):
        words.append(last[i])
    _ = held^
    _ = dx^
    _ = residual^
    _ = coef^
    _ = squared^
    _ = conv^
    _ = conv_b^
    _ = ws_a^
    _ = ws_b^
    _ = ws_dot^
    _ = cst^
    return words^


def _random_fit(x: List[Float32], y: List[Float32], n: Int, d: Int, alpha: Float32, epochs: Int, seed: Int,
                launch: CdLaunch) raises -> List[Float32]:
    """A selection='random' Lasso fit by the row sweeps (the residual is asked for, which only they carry), every one of
    `epochs` sweeps run (tol = -1): the d coefficients, the n residual words, then the sweeps run."""
    var ctx = DeviceContext()
    var dx = upload[DType.float32](ctx, x)
    var dy = upload[DType.float32](ctx, y)
    var coef = ctx.enqueue_create_buffer[DType.float32](d)
    var residual = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_memset(coef, Float32(0.0))
    var trace = IdentityTrace.disabled()
    var fit = cd_fit_traced(ctx, dx, n, d, dy, coef, False, epochs, LOSS_SQRD_LOSS, alpha, Float32(1.0), True,
                            Float32(-1.0), False, trace, "cd", launch, residual, True, False, False,
                            CD_PRECOMPUTE_AUTO, False, seed)
    var words = download[DType.float32](ctx, coef, d)
    var rest = download[DType.float32](ctx, residual, n)
    for i in range(n):
        words.append(rest[i])
    words.append(Float32(fit[0]))
    _ = dx^
    _ = dy^
    _ = coef^
    _ = residual^
    return words^


def _in_place() -> CdLaunch:
    """The one-coordinate-at-a-time form: a named plan for the dot keeps every regrouped route out."""
    return CdLaunch(AXPY_TPB, False, PLAN_SPLITK)


def _same_words(got: List[Float32], want: List[Float32], count: Int, what: String) raises:
    """The first `count` words: bit for bit in an identical build, to 1e-4 in a `fast` one."""
    for i in range(count):
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            require(bitcast[DType.uint32](got[i]) == bitcast[DType.uint32](want[i]),
                    what + ": word " + String(i) + " is " + String(got[i]) + ", the in-place form's " + String(want[i]))
        else:
            require(abs(got[i] - want[i]) <= Float32(1e-4),
                    what + ": word " + String(i) + " is " + String(got[i]) + ", the in-place form's " + String(want[i]))


comptime _ROWS = 3000
comptime _COLS = 3
comptime _EPOCHS = 12
comptime _SEED = 7


def _correlated_x() -> List[Float32]:
    """_ROWS x _COLS column-major, the second and third columns leaning on the first: the order of the updates decides
    every word after a few epochs."""
    var x = List[Float32](capacity=_ROWS * _COLS)
    for j in range(_COLS):
        for i in range(_ROWS):
            var own = Float32((i * 7919 + j * 104729 + 13) % 1009) / Float32(613.0) - Float32(0.81)
            var first = Float32((i * 7919 + 13) % 1009) / Float32(613.0) - Float32(0.81)
            x.append(own + Float32(0.7) * first)
    return x^


def _correlated_y(x: List[Float32]) -> List[Float32]:
    """0.75 x1 - 0.5 x2 + 1.25 x3 and a remainder: every x_j . y is several times l1, so no coefficient stays at 0 (a
    target free of the columns leaves them all there, and two fits of zeros agree whatever the sweeps do)."""
    var y = List[Float32](capacity=_ROWS)
    for i in range(_ROWS):
        var rest = Float32((i * 3571 + 101) % 757) / Float32(311.0) - Float32(1.1)
        y.append(Float32(0.75) * x[i] - Float32(0.5) * x[_ROWS + i] + Float32(1.25) * x[2 * _ROWS + i] + rest)
    return y^


def _require_no_zero(words: List[Float32], what: String) raises:
    """Every one of the _COLS coefficients moved from 0: the comparison that follows compares updates."""
    for j in range(_COLS):
        require(words[j] != Float32(0.0), what + ": coefficient " + String(j) + " is 0, the fixture shows no update of it")


def test_random_sweeps_reach_the_worked_answer() raises:
    var x = _orthogonal_x()
    var y = _orthogonal_y()
    # one epoch: which of the two coordinates it drew says what its maxima are
    var one = _drawn_sweeps(x, y, 4, 2, Float32(2.0), 1, _SEED)
    var largest = Float32(0.0)
    for pos in range(2):
        var value = Float32(1.5) if cd_random_coordinate(_SEED, 0, 0, pos, 2) == 0 else Float32(0.5)
        largest = max(largest, value)
    require(one[7] == largest and one[8] == largest, "first drawn sweep: largest coefficient " + String(one[7])
            + ", largest change " + String(one[8]) + ", want " + String(largest) + " for both")
    var got = _drawn_sweeps(x, y, 4, 2, Float32(2.0), 24, _SEED)
    var want: List[Float32] = [1.5, 0.5, 1.0, 0.0, 0.0, -1.0]
    for i in range(6):
        require(got[i] == want[i], "drawn sweeps: word " + String(i) + " is " + String(got[i]) + ", want "
                + String(want[i]))


def test_random_sweeps_are_the_in_place_updates() raises:
    var repeats = 0
    for e in range(_EPOCHS):
        for pos in range(1, _COLS):
            if cd_random_coordinate(_SEED, 0, e, pos, _COLS) == cd_random_coordinate(_SEED, 0, e, pos - 1, _COLS):
                repeats += 1
    require(repeats > 0, "the fixture's seed draws no coordinate twice in a row: choose another")
    var x = _correlated_x()
    var y = _correlated_y(x)
    var alpha = Float32(0.015625)
    var got = _drawn_sweeps(x, y, _ROWS, _COLS, alpha * Float32(_ROWS), _EPOCHS, _SEED)
    var want = _random_fit(x, y, _ROWS, _COLS, alpha, _EPOCHS, _SEED, _in_place())
    require(want[_COLS + _ROWS] == Float32(_EPOCHS), "the in-place fit ran " + String(want[_COLS + _ROWS]) + " sweeps")
    _require_no_zero(want, "the in-place fit")
    _same_words(got, want, _COLS + _ROWS, "drawn sweeps")


def test_random_fit_routes_agree() raises:
    # the fit's own route (under MOJOLEARN_CD_RANDOM_FUSED the fused / two-step one, else the default) and the in-place one
    var x = _correlated_x()
    var y = _correlated_y(x)
    var alpha = Float32(0.015625)
    var got = _random_fit(x, y, _ROWS, _COLS, alpha, _EPOCHS, _SEED, CdLaunch.default())
    var want = _random_fit(x, y, _ROWS, _COLS, alpha, _EPOCHS, _SEED, _in_place())
    _require_no_zero(want, "the in-place fit")
    _same_words(got, want, _COLS + _ROWS + 1, "the random fit")


def _covariance(given: Bool, shuffle: Bool) raises -> List[Float32]:
    """The covariance form on the orthogonal design, with diag(8, 8) given in place of X'X or not: the coefficients and
    the epochs run."""
    var ctx = DeviceContext()
    var plan = device_plan_current("MOJOLEARN_SOLVER_DEVICE_COUNT")
    var dx = upload[DType.float32](ctx, _orthogonal_x())
    var dy = upload[DType.float32](ctx, _orthogonal_y())
    var norms: List[Float32] = [4.0, 4.0]
    var squared = upload[DType.float32](ctx, norms)
    var coef = ctx.enqueue_create_buffer[DType.float32](2)
    ctx.enqueue_memset(coef, Float32(0.0))
    var matrix: Optional[List[Float32]] = None
    if given:
        var words: List[Float32] = [8.0, 0.0, 0.0, 8.0]
        matrix = words^
    var fit = cd_fast_covariance_fit(plan, ctx, dx, 4, 2, dy, coef, squared, 200, Float32(2.0), Float32(1e-4),
                                     Float32(0.0), False, False, shuffle, _SEED, matrix)
    var answer = download[DType.float32](ctx, coef, 2)
    answer.append(Float32(fit[0]))
    _ = dx^
    _ = dy^
    _ = squared^
    _ = coef^
    return answer^


def test_covariance_form_reads_a_given_matrix() raises:
    var own = _covariance(False, False)
    require(own[0] == Float32(1.5) and own[1] == Float32(0.5) and own[2] == Float32(2.0), "covariance form: "
            + String(own[0]) + ", " + String(own[1]) + " after " + String(own[2]) + " epochs, want 1.5, 0.5 after 2")
    var given = _covariance(True, False)
    require(given[0] == Float32(0.75) and given[1] == Float32(0.25) and given[2] == Float32(2.0),
            "covariance form, the matrix given: " + String(given[0]) + ", " + String(given[1]) + " after "
            + String(given[2]) + " epochs, want 0.75, 0.25 after 2")
    var drawn = _covariance(True, True)
    require(drawn[0] == Float32(0.75) and drawn[1] == Float32(0.25), "covariance form, the matrix given, drawn order: "
            + String(drawn[0]) + ", " + String(drawn[1]) + ", want 0.75, 0.25")


def test_one_device_route() raises:
    # the route rule on one device: precompute=False and a fit that wants the residual never take the covariance form,
    # precompute=True and a given matrix (diag(8, 8), read in place of X'X) take it exactly in a build with the define
    var ctx = DeviceContext()
    var plan = device_plan_current("MOJOLEARN_SOLVER_DEVICE_COUNT")
    if not plan.single():
        return
    var words: List[Int] = [CD_PRECOMPUTE_FALSE, CD_PRECOMPUTE_TRUE, CD_PRECOMPUTE_TRUE, CD_PRECOMPUTE_GIVEN]
    var diagonal: List[Float32] = [8.0, 0.0, 0.0, 8.0]
    for which in range(4):
        var dx = upload[DType.float32](ctx, _orthogonal_x())
        var dy = upload[DType.float32](ctx, _orthogonal_y())
        var norms: List[Float32] = [4.0, 4.0]
        var squared = upload[DType.float32](ctx, norms)
        var coef = ctx.enqueue_create_buffer[DType.float32](2)
        ctx.enqueue_memset(coef, Float32(0.0))
        var matrix: Optional[List[Float32]] = None
        if which == 3:
            matrix = diagonal.copy()
        var rows_only = which == 2
        var fit = cd_fast_covariance_route(plan, ctx, dx, 4, 2, dy, coef, squared, 10, Float32(2.0), Float32(1e-4),
                                           Float32(0.0), False, False, False, 0, words[which], words[which], matrix,
                                           rows_only)
        var taken = (which == 1 or which == 3) and CD_FAST_GRAM_SWEEPS
        require(fit[0] == taken, "one device, request " + String(which) + ": the covariance form's answer is "
                + String(fit[0]) + ", want " + String(taken))
        var got = download[DType.float32](ctx, coef, 2)
        var first = Float32(0.0)
        if taken:
            first = Float32(0.75) if which == 3 else Float32(1.5)
        require(got[0] == first, "one device, request " + String(which) + ": the first coefficient is " + String(got[0])
                + ", want " + String(first))
        _ = dx^
        _ = dy^
        _ = squared^
        _ = coef^


def _rows_fit(ranks: Int, warm: Bool, shuffle: Bool) raises -> List[Float32]:
    """The row sweeps split over `ranks` ranks of device 0 on the orthogonal design, from zero coefficients or (`warm`)
    from the answer: the coefficients and the epochs run."""
    var ctx = DeviceContext()
    var devices = List[Int](length=ranks, fill=0)
    var plan = DevicePlan(String(ranks), ranks, 0, devices^, True)
    var dx = upload[DType.float32](ctx, _orthogonal_x())
    var dy = upload[DType.float32](ctx, _orthogonal_y())
    var norms: List[Float32] = [4.0, 4.0]
    var squared = upload[DType.float32](ctx, norms)
    var start: List[Float32] = [1.5, 0.5] if warm else [0.0, 0.0]
    var coef = upload[DType.float32](ctx, start)
    var fit = cd_fast_rows_fit(plan, ctx, dx, 4, 2, dy, coef, squared, 50, Float32(2.0), Float32(1e-4), Float32(0.0),
                               False, warm, shuffle, _SEED)
    var answer = download[DType.float32](ctx, coef, 2)
    answer.append(Float32(fit[0]))
    _ = dx^
    _ = dy^
    _ = squared^
    _ = coef^
    return answer^


def test_row_sweeps_over_several_ranks() raises:
    # precompute=False on several devices: three ranks hold 1, 1 and 2 of the four rows; the second epoch moves nothing,
    # so its candidate stop is the last, and a start at the answer runs none
    var cold = _rows_fit(3, False, False)
    require(cold[0] == Float32(1.5) and cold[1] == Float32(0.5) and cold[2] == Float32(2.0), "row sweeps of three ranks: "
            + String(cold[0]) + ", " + String(cold[1]) + " after " + String(cold[2]) + " epochs, want 1.5, 0.5 after 2")
    var again = _rows_fit(2, True, False)
    require(again[0] == Float32(1.5) and again[1] == Float32(0.5) and again[2] == Float32(0.0),
            "row sweeps of two ranks from the answer: " + String(again[0]) + ", " + String(again[1]) + " after "
            + String(again[2]) + " epochs, want 1.5, 0.5 after 0")
    var drawn = _rows_fit(2, False, True)
    require(drawn[0] == Float32(1.5) and drawn[1] == Float32(0.5), "row sweeps of two ranks, drawn order: "
            + String(drawn[0]) + ", " + String(drawn[1]) + ", want 1.5, 0.5")


def _one_epoch_lassocv(random: Bool) raises -> List[Float32]:
    """The fast grid's LassoCV of the module note after one epoch: the sixteen coefficients."""
    comptime n = 16
    var x = List[Float32](length=n * n, fill=Float32(0.0))
    var y = List[Float32](length=2 * n, fill=Float32(1.0))
    for i in range(n):
        x[i * n + i] = Float32(1.0)
        y[n + i] = Float32(i // 8)  # the fold ids after the targets: cv=2, contiguous
    var ip = List[Int32](length=ECV_IP_WORDS, fill=Int32(0))
    ip[0] = Int32(1)  # max_iter
    ip[2] = Int32(1)  # one alpha
    ip[3] = Int32(2)  # folds
    ip[4] = Int32(1)  # one l1_ratio
    ip[5] = Int32(1)  # the alpha is given
    ip[ECV_IP_RANDOM] = Int32(1) if random else Int32(0)
    var fp: List[Float32] = [0.001, 0.0001, 1.0, 0.015625]
    # coef 16 | intercept, alpha_, l1_ratio_, n_iter | the alpha | two fold errors | the gap
    var words = List[Float32](length=n + 4 + 1 + 2 + 1, fill=Float32(-1.0))
    var ctx = DeviceContext()
    var served = enetcv_fast(ctx, x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), len(x),
                             y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), len(y), n, n, ip, fp, len(words),
                             words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    _ = len(x)
    _ = len(y)
    require(served, "the fast LassoCV grid refused contiguous folds")
    return words^


def test_fast_lassocv_draws_its_coordinates() raises:
    var cyclic = _one_epoch_lassocv(False)
    var random = _one_epoch_lassocv(True)
    var visited = List[Bool](length=16, fill=False)
    for pos in range(16):
        visited[cd_random_coordinate(0, 0, 0, pos, 16)] = True
    var distinct = 0
    for j in range(16):
        require(cyclic[j] == Float32(0.75), "one cyclic epoch: coefficient " + String(j) + " is " + String(cyclic[j])
                + ", want 0.75")
        var want = Float32(0.75) if visited[j] else Float32(0.0)
        require(random[j] == want, "one drawn epoch: coefficient " + String(j) + " is " + String(random[j]) + ", want "
                + String(want))
        if visited[j]:
            distinct += 1
    require(distinct < 16, "sixteen draws with replacement were all distinct: choose another seed")


def main() raises:
    # The tests by name: the module reaches kernels, which discovery would build for the host.
    var suite = TestSuite()
    suite.test[test_random_sweeps_reach_the_worked_answer]()
    suite.test[test_random_sweeps_are_the_in_place_updates]()
    suite.test[test_random_fit_routes_agree]()
    suite.test[test_covariance_form_reads_a_given_matrix]()
    suite.test[test_one_device_route]()
    suite.test[test_row_sweeps_over_several_ranks]()
    suite.test[test_fast_lassocv_draws_its_coordinates]()
    suite^.run()
