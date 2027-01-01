# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize family's native checks (lane nf-lpqp, 2026-12-01) through the table "mojolearn.optimize.v1" of this
binary's column (optimize/host/native.mojo on the CPU build; on the GPU build optimize/native.mojo, whose words are
compared with the host table's bit for bit). The TestSuite entry checks/native_tests/optimize_check.mojo runs each
`check_*` as its own test (a module with `main()` cannot be imported, AGENTS.md part 6).

CLOSED FORMS AND HAND-SOLVED CASES (each worked in its check's comment; no external oracle):
  * osqp's documentation QP: x = (0.3, 0.7), objective 1.88 (the equality row leaves 2 x1^2 - x1 + 2 on x2 = 1 - x1,
    minimized at x1 = 0.25, where x2 = 0.75 > 0.7: so x2 = 0.7).
  * an unconstrained diagonal QP: x = -P^-1 q = (1, 2).
  * a box-constrained QP whose unconstrained minimum is outside: x = the projection of it (diagonal P).
  * the status words: P = -I is non-convex (-7), x1 + x2 >= 2 with x1 + x2 <= 1 is primal infeasible (-3), a
    linear cost unbounded on x >= 0 is dual infeasible (-4), seven iterations stop at -2.
  * scipy's documentation LP (min -x1 + 4 x2, -3 x1 + x2 <= 6, x1 + 2 x2 <= 4, x2 >= -3): x = (10, -3), fun -22,
    by the simplex method exactly (float64), by PDLP to its tolerance.
  * Beale's cycling LP: Bland's rule ends at fun -1.25 (x4 = 1, x6 = 1 in Beale's names).
  * an infeasible LP (status 2) and an unbounded one (status 3).
  * the batch invariant: a problem solved in a batch writes the words it writes alone (one thread or task per
    problem: the batch decides only who runs it).
  * Bland's leaving rule on a hand-built tie: equal ratios go to the smaller basic column.
  * the Rosenbrock function's minimum (1, 1) from (-1.2, 1) by L-BFGS and by Nelder-Mead; a quadratic's minimum
    A^-1 b (A = diag(2, 4), b = (2, 8): (1, 2)).
  * Nelder-Mead's stable order: equal values keep their previous order (M4).
"""
from std.memory import bitcast
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from optimize.words import (
    OPT_OP_QP, OPT_OP_PDLP, OPT_OP_SIMPLEX, QI_STATUS, QI_ITER, QI_OBJ, QI_LEN, LI_STATUS, LI_FUN, LI_LEN,
    QP_SOLVED, QP_MAX_ITER, QP_PRIMAL_INFEASIBLE, QP_DUAL_INFEASIBLE, QP_NON_CONVEX,
    LP_SUCCESS, LP_INFEASIBLE, LP_UNBOUNDED,
)
from optimize.words import (  # lane w747
    OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM, LI_ITER, LI_SOLVER, LP_SOLVER_DUAL_SIMPLEX, LP_SOLVER_IPM,
    OPT_OP_MILP, LI_RESTARTS, LP_SOLVER_MILP, opt_lp_spread,
)
from optimize.host.native import optimize_native_operation as host_operation
from optimize.native import optimize_native_operation as device_operation
from optimize.dual_simplex_body import ds_layout, opt_dual_simplex_iscratch
from optimize.primal_simplex_body import ps_leaves
from optimize.simplex_body import _layout_at
from optimize.linalg_body import PI
from core.d64_words import dw
from optimize.words import (
    OPT_OP_MINIMIZE, MI_STATUS, MI_FUN, MI_LEN, MIN_SUCCESS, MIN_LBFGS, MIN_NELDER_MEAD, OBJ_ROSENBROCK,
    OBJ_QUADRATIC,
)
from optimize.words import MIN_SLSQP  # lane nf-leftovers-2
from optimize.min_body import _nm_sort, opt_lbfgs_pair
from optimize.linalg_body import PF



def _inf32() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


def _inf64() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF0000000000000))


struct QpOut(Movable):
    var x: List[Float32]
    var y: List[Float32]
    var info: List[Float32]

    def __init__(out self, batch: Int, n: Int, m: Int):
        self.x = List[Float32](length=batch * n, fill=Float32(-7))
        self.y = List[Float32](length=max(batch * m, 1), fill=Float32(-7))
        self.info = List[Float32](length=batch * QI_LEN, fill=Float32(-7))


def _qp(P: List[Float32], q: List[Float32], A: List[Float32], l: List[Float32], u: List[Float32], n: Int, m: Int,
        batch: Int, shared_p: Bool, max_iter: Int, scaling: Int, adapt: Bool, check: Int) raises -> QpOut:
    """One QP operation on this binary's column (q per problem; P shared or per problem; A, l, u shared). On the
    GPU build the host table's words must be the device's."""
    var ints: List[Int] = [n, m, batch, max_iter, check, scaling, 1 if adapt else 0, 25,
                           0 if shared_p else n * n, n, 0, 0, 0, 0]
    var floats: List[Float64] = [0.1, 1e-6, 1.6, 1e-3, 1e-3, 1e-4, 1e-4, 5.0]
    var y_out = QpOut(batch, n, m)
    var a: List[Int] = [Int(P.unsafe_ptr()), Int(q.unsafe_ptr()), Int(A.unsafe_ptr()), Int(l.unsafe_ptr()),
                        Int(u.unsafe_ptr()), Int(y_out.x.unsafe_ptr()), Int(y_out.y.unsafe_ptr()),
                        Int(y_out.info.unsafe_ptr())]
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(OPT_OP_QP, a, ints, floats)
    else:
        _ = device_operation(OPT_OP_QP, a, ints, floats)
        var host = QpOut(batch, n, m)
        var b: List[Int] = [Int(P.unsafe_ptr()), Int(q.unsafe_ptr()), Int(A.unsafe_ptr()), Int(l.unsafe_ptr()),
                            Int(u.unsafe_ptr()), Int(host.x.unsafe_ptr()), Int(host.y.unsafe_ptr()),
                            Int(host.info.unsafe_ptr())]
        _ = host_operation(OPT_OP_QP, b, ints, floats)
        assert_same_words[DType.float32](y_out.x, host.x, "qp x: device vs host column")
        assert_same_words[DType.float32](y_out.y, host.y, "qp y: device vs host column")
        assert_same_words[DType.float32](y_out.info, host.info, "qp info: device vs host column")
    _ = P.copy()
    _ = q.copy()
    _ = A.copy()
    _ = l.copy()
    _ = u.copy()
    return y_out^


def _near(got: Float32, want: Float64, tol: Float64, what: String) raises:
    require(abs(Float64(got) - want) <= tol, what + ": got " + String(got) + ", want " + String(want))


def check_qp_doc() raises:
    """osqp's documentation problem: x = (0.3, 0.7), objective 1.88."""
    var P: List[Float32] = [4.0, 1.0, 1.0, 2.0]
    var q: List[Float32] = [1.0, 1.0]
    var A: List[Float32] = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    var l: List[Float32] = [1.0, 0.0, 0.0]
    var u: List[Float32] = [1.0, 0.7, 0.7]
    var r = _qp(P, q, A, l, u, 2, 3, 1, True, 4000, 10, True, 25)
    require(Int(r.info[QI_STATUS]) == QP_SOLVED, "qp doc: status " + String(r.info[QI_STATUS]))
    _near(r.x[0], 0.3, 5e-3, "qp doc x0")
    _near(r.x[1], 0.7, 5e-3, "qp doc x1")
    _near(r.info[QI_OBJ], 1.88, 1e-2, "qp doc objective")


def check_qp_unconstrained() raises:
    """diag(2, 4), q = (-2, -8): x = -P^-1 q = (1, 2); no rows (m = 0: the row inputs are never read)."""
    var P: List[Float32] = [2.0, 0.0, 0.0, 4.0]
    var q: List[Float32] = [-2.0, -8.0]
    var stub: List[Float32] = [0.0]
    var r = _qp(P, q, stub, stub, stub, 2, 0, 1, True, 4000, 10, True, 25)
    require(Int(r.info[QI_STATUS]) == QP_SOLVED, "qp unconstrained: status " + String(r.info[QI_STATUS]))
    _near(r.x[0], 1.0, 1e-3, "qp unconstrained x0")
    _near(r.x[1], 2.0, 1e-3, "qp unconstrained x1")


def check_qp_box() raises:
    """diag(1, 1), q = (-3, 1), 0 <= x <= 1: the unconstrained minimum (3, -1) projected, (1, 0)."""
    var P: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var q: List[Float32] = [-3.0, 1.0]
    var A: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var l: List[Float32] = [0.0, 0.0]
    var u: List[Float32] = [1.0, 1.0]
    var r = _qp(P, q, A, l, u, 2, 2, 1, True, 4000, 10, True, 25)
    require(Int(r.info[QI_STATUS]) == QP_SOLVED, "qp box: status " + String(r.info[QI_STATUS]))
    _near(r.x[0], 1.0, 2e-3, "qp box x0")
    _near(r.x[1], 0.0, 2e-3, "qp box x1")


def check_qp_status_words() raises:
    """-7 non-convex (P = -I), -3 primal infeasible, -4 dual infeasible, -2 after seven iterations."""
    var stub: List[Float32] = [0.0]
    var q: List[Float32] = [1.0, 1.0]
    var negI: List[Float32] = [-1.0, 0.0, 0.0, -1.0]
    var r1 = _qp(negI, q, stub, stub, stub, 2, 0, 1, True, 4000, 10, True, 25)
    require(Int(r1.info[QI_STATUS]) == QP_NON_CONVEX, "qp non-convex: status " + String(r1.info[QI_STATUS]))
    var I: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var Ai: List[Float32] = [1.0, 1.0, 1.0, 1.0]
    var li: List[Float32] = [2.0, -_inf32()]
    var ui: List[Float32] = [_inf32(), 1.0]
    var r2 = _qp(I, q, Ai, li, ui, 2, 2, 1, True, 4000, 10, True, 25)
    require(Int(r2.info[QI_STATUS]) == QP_PRIMAL_INFEASIBLE, "qp primal infeasible: status "
            + String(r2.info[QI_STATUS]))
    var Z: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    var qz: List[Float32] = [-1.0, 0.0]
    var lz: List[Float32] = [0.0, 0.0]
    var uz: List[Float32] = [_inf32(), _inf32()]
    var r3 = _qp(Z, qz, I, lz, uz, 2, 2, 1, True, 4000, 10, True, 25)
    require(Int(r3.info[QI_STATUS]) == QP_DUAL_INFEASIBLE, "qp dual infeasible: status " + String(r3.info[QI_STATUS]))
    var P: List[Float32] = [4.0, 1.0, 1.0, 2.0]
    var A: List[Float32] = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    var l: List[Float32] = [1.0, 0.0, 0.0]
    var u: List[Float32] = [1.0, 0.7, 0.7]
    var r4 = _qp(P, q, A, l, u, 2, 3, 1, True, 7, 10, True, 0)
    require(Int(r4.info[QI_STATUS]) == QP_MAX_ITER, "qp max_iter: status " + String(r4.info[QI_STATUS]))
    require(Int(r4.info[QI_ITER]) == 7, "qp max_iter: iterations " + String(r4.info[QI_ITER]))


def check_qp_batch_invariant() raises:
    """Three q with one shared P and A: each problem's words equal its own single solve."""
    var P: List[Float32] = [4.0, 1.0, 1.0, 2.0]
    var A: List[Float32] = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    var l: List[Float32] = [1.0, 0.0, 0.0]
    var u: List[Float32] = [1.0, 0.7, 0.7]
    var qs: List[Float32] = [1.0, 1.0, -2.0, 0.5, 0.25, -1.0]
    var together = _qp(P, qs, A, l, u, 2, 3, 3, True, 4000, 10, True, 25)
    for k in range(3):
        var qk: List[Float32] = [qs[2 * k], qs[2 * k + 1]]
        var one = _qp(P, qk, A, l, u, 2, 3, 1, True, 4000, 10, True, 25)
        var xs: List[Float32] = [together.x[2 * k], together.x[2 * k + 1]]
        assert_same_words[DType.float32](xs, one.x, "qp batch invariant x, problem " + String(k))
        var infos = List[Float32]()
        for t in range(QI_LEN):
            infos.append(together.info[k * QI_LEN + t])
        assert_same_words[DType.float32](infos, one.info, "qp batch invariant info, problem " + String(k))


struct LpOut(Movable):
    var x: List[Float64]
    var dual: List[Float64]
    var info: List[Float64]

    def __init__(out self, batch: Int, n: Int, m: Int):
        self.x = List[Float64](length=batch * n, fill=Float64(-7))
        # lane w641 (T1): the simplex writes the bounds' blocks (4 n a problem) after the row blocks (2 m a problem)
        self.dual = List[Float64](length=max(2 * batch * m + 4 * batch * n, 1), fill=Float64(-7))
        self.info = List[Float64](length=batch * LI_LEN, fill=Float64(-7))


def _simplex(c: List[Float64], aub: List[Float64], bub: List[Float64], aeq: List[Float64], beq: List[Float64],
             lb: List[Float64], ub: List[Float64], n: Int, mub: Int, meq: Int, maxiter: Int) raises -> LpOut:
    """One primal simplex operation on this binary's column (`_lp64`)."""
    var floats: List[Float64] = [1e-9, 1e-9, 0.0]
    return _lp64(OPT_OP_SIMPLEX, floats, c, aub, bub, aeq, beq, lb, ub, n, mub, meq, maxiter)


def _lp64(op: Int, floats: List[Float64], c: List[Float64], aub: List[Float64], bub: List[Float64],
          aeq: List[Float64], beq: List[Float64], lb: List[Float64], ub: List[Float64], n: Int, mub: Int, meq: Int,
          maxiter: Int) raises -> LpOut:
    """One operation of linprog's float64 methods (3 the primal simplex, 7 the dual simplex, 8 the interior-point
    method; lane w747) on this binary's column. On the GPU build the host table's words must be the device's (each
    method's one body over binary64 words: native on the host, soft arithmetic in the kernel)."""
    var ints: List[Int] = [n, mub, meq, 1, maxiter, 0, 0, 0, 0, 0, 0, 0]
    var y_out = LpOut(1, n, mub + meq)
    var a: List[Int] = [Int(c.unsafe_ptr()), Int(aub.unsafe_ptr()), Int(bub.unsafe_ptr()), Int(aeq.unsafe_ptr()),
                        Int(beq.unsafe_ptr()), Int(lb.unsafe_ptr()), Int(ub.unsafe_ptr()), Int(y_out.x.unsafe_ptr()),
                        Int(y_out.dual.unsafe_ptr()), Int(y_out.info.unsafe_ptr())]
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(op, a, ints, floats)
    else:
        _ = device_operation(op, a, ints, floats)
        var host = LpOut(1, n, mub + meq)
        var b: List[Int] = [Int(c.unsafe_ptr()), Int(aub.unsafe_ptr()), Int(bub.unsafe_ptr()), Int(aeq.unsafe_ptr()),
                            Int(beq.unsafe_ptr()), Int(lb.unsafe_ptr()), Int(ub.unsafe_ptr()), Int(host.x.unsafe_ptr()),
                            Int(host.dual.unsafe_ptr()), Int(host.info.unsafe_ptr())]
        _ = host_operation(op, b, ints, floats)
        assert_same_words[DType.float64](y_out.x, host.x, "linprog (float64 method) x: device vs host column")
        assert_same_words[DType.float64](y_out.dual, host.dual, "linprog (float64 method) dual: device vs host column")
        assert_same_words[DType.float64](y_out.info, host.info, "linprog (float64 method) info: device vs host column")
    _ = c.copy()
    _ = aub.copy()
    _ = bub.copy()
    _ = aeq.copy()
    _ = beq.copy()
    _ = lb.copy()
    _ = ub.copy()
    return y_out^


def check_simplex_doc() raises:
    """scipy's documentation LP: x = (10, -3), fun = -22 (float64, exact to 1e-9)."""
    var c: List[Float64] = [-1.0, 4.0]
    var aub: List[Float64] = [-3.0, 1.0, 1.0, 2.0]
    var bub: List[Float64] = [6.0, 4.0]
    var stub: List[Float64] = [0.0]
    var lb: List[Float64] = [-_inf64(), -3.0]
    var ub: List[Float64] = [_inf64(), _inf64()]
    var r = _simplex(c, aub, bub, stub, stub, lb, ub, 2, 2, 0, 5000)
    require(Int(r.info[LI_STATUS]) == LP_SUCCESS, "simplex doc: status " + String(r.info[LI_STATUS]))
    require(abs(r.x[0] - 10.0) <= 1e-9 and abs(r.x[1] + 3.0) <= 1e-9, "simplex doc: x " + String(r.x[0]) + ", "
            + String(r.x[1]))
    require(abs(r.info[LI_FUN] + 22.0) <= 1e-9, "simplex doc: fun " + String(r.info[LI_FUN]))


def check_simplex_beale() raises:
    """Beale's cycling LP: min -3/4 x4 + 20 x5 - 1/2 x6 + 6 x7 subject to 1/4 x4 - 8 x5 - x6 + 9 x7 <= 0,
    1/2 x4 - 12 x5 - 1/2 x6 + 3 x7 <= 0, x6 <= 1, x >= 0: fun -1.25 (x4 = 1, x6 = 1)."""
    var c: List[Float64] = [-0.75, 20.0, -0.5, 6.0]
    var aub: List[Float64] = [0.25, -8.0, -1.0, 9.0, 0.5, -12.0, -0.5, 3.0, 0.0, 0.0, 1.0, 0.0]
    var bub: List[Float64] = [0.0, 0.0, 1.0]
    var stub: List[Float64] = [0.0]
    var lb: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    var ub: List[Float64] = [_inf64(), _inf64(), _inf64(), _inf64()]
    var r = _simplex(c, aub, bub, stub, stub, lb, ub, 4, 3, 0, 5000)
    require(Int(r.info[LI_STATUS]) == LP_SUCCESS, "simplex beale: status " + String(r.info[LI_STATUS]))
    require(abs(r.info[LI_FUN] + 1.25) <= 1e-9, "simplex beale: fun " + String(r.info[LI_FUN]))


def check_simplex_rules_many_threads() raises:
    """min -x1 - 3 x2 with x1 + 2 x2 <= 4 and 255 rows x1 + x2 <= 10, x >= 0: x = (0, 2), fun -6, one problem above the
    cost rule (every stage across the workers or the device's threads), by both pivot rules. The pivots by hand: every
    row starts with an artificial of cost 1, so phase 1's reduced costs are -256 (x1), -257 (x2) and -1 (each slack).
    Bland: x1 enters and the first row leaves (4 against 10); x2's is then +255 and the first slack's +255, and the 255
    other slacks enter one after another: 256 pivots; phase 2 has d2 = -3 + 2 = -1 and x2 enters: 257. The most
    negative: x2 enters and the first row leaves (2 against 10); x1's is then -255 / 2 against the slacks' -1, so x1
    enters and the first row leaves again (4 against 16); from there as before: 258."""
    comptime ROWS = 256
    var c: List[Float64] = [-1.0, -3.0]
    var a = List[Float64](length=2 * ROWS, fill=1.0)
    a[1] = 2.0
    var b = List[Float64](length=ROWS, fill=10.0)
    b[0] = 4.0
    var stub: List[Float64] = [0.0]
    var lb: List[Float64] = [0.0, 0.0]
    var ub: List[Float64] = [_inf64(), _inf64()]
    require(opt_lp_spread(OPT_OP_SIMPLEX, 2, ROWS, 0, 1), "simplex rules: the program is not above the cost rule")
    for rule in range(2):  # small-loop(the two rules)
        var floats: List[Float64] = [1e-9, 1e-9, Float64(rule)]
        var r = _lp64(OPT_OP_SIMPLEX, floats, c, a, b, stub, stub, lb, ub, 2, ROWS, 0, 5000)
        require(Int(r.info[LI_STATUS]) == LP_SUCCESS, "simplex rules: status " + String(r.info[LI_STATUS]))
        require(abs(r.x[0]) <= 1e-9 and abs(r.x[1] - 2.0) <= 1e-9, "simplex rules: x " + String(r.x[0]) + ", "
                + String(r.x[1]))
        require(Int(r.info[LI_ITER]) == 257 + rule, "simplex rules: rule " + String(rule) + " took "
                + String(r.info[LI_ITER]) + " pivots")


def check_simplex_status_words() raises:
    """x1 + x2 <= -1 on x >= 0 is infeasible (2); min -x1 with x1 - x2 <= 1 on x >= 0 is unbounded (3)."""
    var stub: List[Float64] = [0.0]
    var lb: List[Float64] = [0.0, 0.0]
    var ub: List[Float64] = [_inf64(), _inf64()]
    var c1: List[Float64] = [1.0, 1.0]
    var a1: List[Float64] = [1.0, 1.0]
    var b1: List[Float64] = [-1.0]
    var r1 = _simplex(c1, a1, b1, stub, stub, lb, ub, 2, 1, 0, 5000)
    require(Int(r1.info[LI_STATUS]) == LP_INFEASIBLE, "simplex infeasible: status " + String(r1.info[LI_STATUS]))
    var c2: List[Float64] = [-1.0, 0.0]
    var a2: List[Float64] = [1.0, -1.0]
    var b2: List[Float64] = [1.0]
    var r2 = _simplex(c2, a2, b2, stub, stub, lb, ub, 2, 1, 0, 5000)
    require(Int(r2.info[LI_STATUS]) == LP_UNBOUNDED, "simplex unbounded: status " + String(r2.info[LI_STATUS]))


# ---- lane w747: linprog's dual simplex method (operation 7) and interior-point method (operation 8). Each answer
# is worked by hand in its check's docstring; on the GPU build `_lp64` also requires the device's words to be the
# host's, bit for bit.


def _lp_doc(op: Int, floats: List[Float64], maxiter: Int) raises -> LpOut:
    """scipy's documentation LP (min -x1 + 4 x2, -3 x1 + x2 <= 6, x1 + 2 x2 <= 4, x1 free, x2 >= -3)."""
    var c: List[Float64] = [-1.0, 4.0]
    var aub: List[Float64] = [-3.0, 1.0, 1.0, 2.0]
    var bub: List[Float64] = [6.0, 4.0]
    var stub: List[Float64] = [0.0]
    var lb: List[Float64] = [-_inf64(), -3.0]
    var ub: List[Float64] = [_inf64(), _inf64()]
    return _lp64(op, floats, c, aub, bub, stub, stub, lb, ub, 2, 2, 0, maxiter)


def _lp_status(op: Int, floats: List[Float64], unbounded: Bool) raises -> Int:
    """The status of x1 + x2 <= -1 on x >= 0 (no point: 2), or of min -x1 with x1 - x2 <= 1 on x >= 0 (no least
    value: 3)."""
    var stub: List[Float64] = [0.0]
    var lb: List[Float64] = [0.0, 0.0]
    var ub: List[Float64] = [_inf64(), _inf64()]
    var c: List[Float64] = [1.0, 1.0]
    var a: List[Float64] = [1.0, 1.0]
    var b: List[Float64] = [-1.0]
    if unbounded:
        c[0] = -1.0
        c[1] = 0.0
        a[1] = -1.0
        b[0] = 1.0
    var r = _lp64(op, floats, c, a, b, stub, stub, lb, ub, 2, 1, 0, 5000)
    return Int(r.info[LI_STATUS])


def check_dual_simplex_doc() raises:
    """The dual simplex method on scipy's documentation LP: x = (10, -3), fun = -22, exact to 1e-9. By hand: x1 is
    free with cost -1, so the logical basis is not dual feasible; the box subproblem takes two pivots (x1 enters
    for the first row's slack on the ratio 1/3, then that slack returns for the second row's on the ratio 1), its
    basis (x1, the first slack) is dual feasible, and with x2 at its bound -3 the basic values are x1 = 10 and the
    slack 39: within their bounds, so phase 2 takes no pivot. The info row names the dual simplex body."""
    var floats: List[Float64] = [1e-9, 1e-9]
    var r = _lp_doc(OPT_OP_DUAL_SIMPLEX, floats, 5000)
    require(Int(r.info[LI_STATUS]) == LP_SUCCESS, "dual simplex doc: status " + String(r.info[LI_STATUS]))
    require(abs(r.x[0] - 10.0) <= 1e-9 and abs(r.x[1] + 3.0) <= 1e-9, "dual simplex doc: x " + String(r.x[0]) + ", "
            + String(r.x[1]))
    require(abs(r.info[LI_FUN] + 22.0) <= 1e-9, "dual simplex doc: fun " + String(r.info[LI_FUN]))
    require(Int(r.info[LI_ITER]) == 2, "dual simplex doc: pivots " + String(r.info[LI_ITER]))
    require(Int(r.info[LI_SOLVER]) == LP_SOLVER_DUAL_SIMPLEX, "dual simplex doc: solver " + String(r.info[LI_SOLVER]))
    # the rows' marginals (0, -1): only the second row is tight, and one more unit of it moves x1 by 1 at cost -1
    require(abs(r.dual[0]) <= 1e-9 and abs(r.dual[1] + 1.0) <= 1e-9, "dual simplex doc: marginals "
            + String(r.dual[0]) + ", " + String(r.dual[1]))


def check_dual_simplex_beale() raises:
    """Beale's cycling LP (`check_simplex_beale`) by the dual simplex method: fun -1.25, the value the primal
    simplex method reaches; the optimum is degenerate, so the stall rule D3 is what must end it."""
    var c: List[Float64] = [-0.75, 20.0, -0.5, 6.0]
    var aub: List[Float64] = [0.25, -8.0, -1.0, 9.0, 0.5, -12.0, -0.5, 3.0, 0.0, 0.0, 1.0, 0.0]
    var bub: List[Float64] = [0.0, 0.0, 1.0]
    var stub: List[Float64] = [0.0]
    var lb: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    var ub: List[Float64] = [_inf64(), _inf64(), _inf64(), _inf64()]
    var floats: List[Float64] = [1e-9, 1e-9]
    var r = _lp64(OPT_OP_DUAL_SIMPLEX, floats, c, aub, bub, stub, stub, lb, ub, 4, 3, 0, 5000)
    require(Int(r.info[LI_STATUS]) == LP_SUCCESS, "dual simplex beale: status " + String(r.info[LI_STATUS]))
    require(abs(r.info[LI_FUN] + 1.25) <= 1e-9, "dual simplex beale: fun " + String(r.info[LI_FUN]))


def check_dual_simplex_status_words() raises:
    """The dual simplex method's statuses: infeasible (2: the row's slack is -1 and no column can enter), unbounded
    (3: dual infeasible after phase 1, and the zero-cost problem has the feasible point (1, 0))."""
    var floats: List[Float64] = [1e-9, 1e-9]
    var s1 = _lp_status(OPT_OP_DUAL_SIMPLEX, floats, False)
    require(s1 == LP_INFEASIBLE, "dual simplex infeasible: status " + String(s1))
    var s2 = _lp_status(OPT_OP_DUAL_SIMPLEX, floats, True)
    require(s2 == LP_UNBOUNDED, "dual simplex unbounded: status " + String(s2))


def check_ipm_doc() raises:
    """The interior-point method on scipy's documentation LP, without the crossover: the optimum is the one vertex
    (10, -3), fun -22; the interior answer is within 1e-5 of it at HiGHS's tolerances (1e-7, 1e-7, 1e-8), x1 a
    free column. The info row names the interior-point body. With the crossover the answer is the vertex itself
    (x2 at its bound -3 exactly: the face fixes it there)."""
    var crossed: List[Float64] = [1e-7, 1e-7, 1e-8, 1.0]
    var v = _lp_doc(OPT_OP_IPM, crossed, 1000)
    require(Int(v.info[LI_STATUS]) == LP_SUCCESS, "ipm doc, crossover: status " + String(v.info[LI_STATUS]))
    require(abs(v.x[0] - 10.0) <= 1e-9 and v.x[1] == -3.0, "ipm doc, crossover: x " + String(v.x[0]) + ", "
            + String(v.x[1]))
    var floats: List[Float64] = [1e-7, 1e-7, 1e-8, 0.0]
    var r = _lp_doc(OPT_OP_IPM, floats, 1000)
    require(Int(r.info[LI_STATUS]) == LP_SUCCESS, "ipm doc: status " + String(r.info[LI_STATUS]))
    require(abs(r.x[0] - 10.0) <= 1e-5 and abs(r.x[1] + 3.0) <= 1e-5, "ipm doc: x " + String(r.x[0]) + ", "
            + String(r.x[1]))
    require(abs(r.info[LI_FUN] + 22.0) <= 1e-5, "ipm doc: fun " + String(r.info[LI_FUN]))
    require(Int(r.info[LI_ITER]) < 100, "ipm doc: iterations " + String(r.info[LI_ITER]))
    require(Int(r.info[LI_SOLVER]) == LP_SOLVER_IPM, "ipm doc: solver " + String(r.info[LI_SOLVER]))
    require(abs(r.dual[0]) <= 1e-5 and abs(r.dual[1] + 1.0) <= 1e-5, "ipm doc: marginals " + String(r.dual[0])
            + ", " + String(r.dual[1]))


def check_ipm_status_words() raises:
    """The interior-point method's statuses, from the embedding's certificate: infeasible (2) and unbounded (3)."""
    var floats: List[Float64] = [1e-7, 1e-7, 1e-8, 1.0]
    var s1 = _lp_status(OPT_OP_IPM, floats, False)
    require(s1 == LP_INFEASIBLE, "ipm infeasible: status " + String(s1))
    var s2 = _lp_status(OPT_OP_IPM, floats, True)
    require(s2 == LP_UNBOUNDED, "ipm unbounded: status " + String(s2))


def check_milp_two_variables() raises:
    """Operation 9, branch and bound over the dual simplex body: min -5 x1 - 4 x2 with 6 x1 + 4 x2 <= 24,
    x1 + 2 x2 <= 6, x >= 0, both integers. By hand: the relaxation (3, 3/2), -21; x2 <= 1: (10/3, 1); x1 <= 3:
    (3, 1), -19, the first incumbent; x1 >= 4: (4, 0), -20, the answer; x2 >= 2: (2, 2), -18, not explored: five
    nodes, x = (4, 0), fun -20. On the GPU build the device's words must be the host's."""
    var c: List[Float64] = [-5.0, -4.0]
    var aub: List[Float64] = [6.0, 4.0, 1.0, 2.0]
    var bub: List[Float64] = [24.0, 6.0]
    var stub: List[Float64] = [0.0]
    var lb: List[Float64] = [0.0, 0.0]
    var ub: List[Float64] = [_inf64(), _inf64()]
    var ig: List[Float64] = [1.0, 1.0]
    # the simplex operation's words, then the node limit and the path's depth
    var ints: List[Int] = [2, 2, 0, 1, 5000, 0, 0, 0, 0, 0, 0, 0, 1000, 192]
    var floats: List[Float64] = [1e-9, 1e-9, 1e-4, 1e-6]
    var y_out = LpOut(1, 2, 2)
    var a: List[Int] = [Int(c.unsafe_ptr()), Int(aub.unsafe_ptr()), Int(bub.unsafe_ptr()), Int(stub.unsafe_ptr()),
                        Int(stub.unsafe_ptr()), Int(lb.unsafe_ptr()), Int(ub.unsafe_ptr()), Int(y_out.x.unsafe_ptr()),
                        Int(y_out.dual.unsafe_ptr()), Int(y_out.info.unsafe_ptr()), Int(ig.unsafe_ptr())]
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(OPT_OP_MILP, a, ints, floats)
    else:
        _ = device_operation(OPT_OP_MILP, a, ints, floats)
        var host = LpOut(1, 2, 2)
        var b: List[Int] = [Int(c.unsafe_ptr()), Int(aub.unsafe_ptr()), Int(bub.unsafe_ptr()), Int(stub.unsafe_ptr()),
                            Int(stub.unsafe_ptr()), Int(lb.unsafe_ptr()), Int(ub.unsafe_ptr()), Int(host.x.unsafe_ptr()),
                            Int(host.dual.unsafe_ptr()), Int(host.info.unsafe_ptr()), Int(ig.unsafe_ptr())]
        _ = host_operation(OPT_OP_MILP, b, ints, floats)
        assert_same_words[DType.float64](y_out.x, host.x, "integer program x: device vs host column")
        assert_same_words[DType.float64](y_out.dual, host.dual, "integer program dual: device vs host column")
        assert_same_words[DType.float64](y_out.info, host.info, "integer program info: device vs host column")
    _ = c.copy()
    _ = aub.copy()
    _ = bub.copy()
    _ = stub.copy()
    _ = lb.copy()
    _ = ub.copy()
    _ = ig.copy()
    require(Int(y_out.info[LI_STATUS]) == LP_SUCCESS, "integer program: status " + String(y_out.info[LI_STATUS]))
    require(abs(y_out.x[0] - 4.0) <= 1e-9 and abs(y_out.x[1]) <= 1e-9, "integer program: x " + String(y_out.x[0])
            + ", " + String(y_out.x[1]))
    require(abs(y_out.info[LI_FUN] + 20.0) <= 1e-9, "integer program: fun " + String(y_out.info[LI_FUN]))
    require(Int(y_out.info[LI_RESTARTS]) == 5, "integer program: nodes " + String(y_out.info[LI_RESTARTS]))
    require(Int(y_out.info[LI_SOLVER]) == LP_SOLVER_MILP, "integer program: solver " + String(y_out.info[LI_SOLVER]))


def check_bland_leaving_tie() raises:
    """S2: two rows of a basis with the same ratio; the row whose basic column index is smaller (3, row 1, beside 5, row
    0) leaves, whichever is met first; a smaller ratio leaves whatever its column."""
    var D = ds_layout(_layout_at(0, 2, 8), 0, 8, 0, 2)
    var words = List[Int32](length=opt_dual_simplex_iscratch(8, 0, 2), fill=Int32(0))
    words[D.ib] = Int32(5)
    words[D.ib + 1] = Int32(3)
    var wi = PI(unsafe_from_address=Int(words.unsafe_ptr()))
    require(ps_leaves(D, wi, -1, dw(0.0), 0, dw(0.0)), "bland: the first row stands")
    require(ps_leaves(D, wi, 0, dw(0.0), 1, dw(0.0)), "bland: the tie must go to the smaller basic column")
    require(not ps_leaves(D, wi, 1, dw(0.0), 0, dw(0.0)), "bland: the tie must stay with the smaller basic column")
    require(ps_leaves(D, wi, 1, dw(1.0), 0, dw(0.5)), "bland: the smaller ratio leaves")
    _ = words^


def check_pdlp_doc() raises:
    """scipy's documentation LP by PDLP: x within 1e-2 of (10, -3)."""
    var c: List[Float32] = [-1.0, 4.0]
    var aub: List[Float32] = [-3.0, 1.0, 1.0, 2.0]
    var bub: List[Float32] = [6.0, 4.0]
    var stub: List[Float32] = [0.0]
    var lb: List[Float32] = [-_inf32(), -3.0]
    var ub: List[Float32] = [_inf32(), _inf32()]
    var ints: List[Int] = [2, 2, 0, 1, 20000, 64, 10, 0, 0, 0, 0, 0, 0, 0]
    var floats: List[Float64] = [1e-4, 1e-4, 0.9, 0.2, 0.8, 0.36, 0.5]
    var x = List[Float32](length=2, fill=Float32(-7))
    var dual = List[Float32](length=4, fill=Float32(-7))
    var info = List[Float32](length=LI_LEN, fill=Float32(-7))
    var a: List[Int] = [Int(c.unsafe_ptr()), Int(aub.unsafe_ptr()), Int(bub.unsafe_ptr()), Int(stub.unsafe_ptr()),
                        Int(stub.unsafe_ptr()), Int(lb.unsafe_ptr()), Int(ub.unsafe_ptr()), Int(x.unsafe_ptr()),
                        Int(dual.unsafe_ptr()), Int(info.unsafe_ptr())]
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(OPT_OP_PDLP, a, ints, floats)
    else:
        _ = device_operation(OPT_OP_PDLP, a, ints, floats)
        var hx = List[Float32](length=2, fill=Float32(-9))
        var hd = List[Float32](length=4, fill=Float32(-9))
        var hi = List[Float32](length=LI_LEN, fill=Float32(-9))
        var b: List[Int] = [Int(c.unsafe_ptr()), Int(aub.unsafe_ptr()), Int(bub.unsafe_ptr()),
                            Int(stub.unsafe_ptr()), Int(stub.unsafe_ptr()), Int(lb.unsafe_ptr()), Int(ub.unsafe_ptr()),
                            Int(hx.unsafe_ptr()), Int(hd.unsafe_ptr()), Int(hi.unsafe_ptr())]
        _ = host_operation(OPT_OP_PDLP, b, ints, floats)
        assert_same_words[DType.float32](x, hx, "pdlp x: device vs host column")
        assert_same_words[DType.float32](dual, hd, "pdlp dual: device vs host column")
        assert_same_words[DType.float32](info, hi, "pdlp info: device vs host column")
    require(Int(info[LI_STATUS]) == LP_SUCCESS, "pdlp doc: status " + String(info[LI_STATUS]))
    _near(x[0], 10.0, 1e-2, "pdlp doc x0")
    _near(x[1], -3.0, 1e-2, "pdlp doc x1")
    _ = len(dual)  # written through `a`, never read on the host column (part 6 lifetimes; nfix 2026-12-06)
    _ = c^
    _ = aub^
    _ = bub^
    _ = stub^
    _ = lb^
    _ = ub^


def _minimize(x0: List[Float32], A: List[Float32], b: List[Float32], n: Int, method: Int, kind: Int,
              maxiter: Int) raises -> List[Float32]:
    """One problem of the minimize operation; returns x then the info row. On the GPU build the host table's words
    must be the device's."""
    var none: List[Float32] = [0.0]
    return _minimize_c(x0, A, b, n, method, kind, maxiter, none, 0, 0, 2.220446049250313e-09)


def _minimize_c(x0: List[Float32], A: List[Float32], b: List[Float32], n: Int, method: Int, kind: Int,
                maxiter: Int, cblock: List[Float32], meq: Int, mineq: Int, ftol: Float64) raises -> List[Float32]:
    """_minimize with SLSQP's constraint block (lane nf-leftovers-2): meq equality and mineq inequality rows."""
    # lane w641 (T1): MW_BOUNDED (0: these problems have no L-BFGS-B / Nelder-Mead bounds); the last words
    # MW_ADAPTIVE and MW_EACH (0)
    var ints: List[Int] = [n, 0, 1, method, kind, maxiter, 200 * n * 10, 10, 20, n, 0, 0, meq, mineq, 0, 0, 0]
    var floats: List[Float64] = [1e-5, ftol, 1e-4, 1e-4, 0.0]
    var x = List[Float32](length=n, fill=Float32(-7))
    var g = List[Float32](length=n, fill=Float32(-7))
    var info = List[Float32](length=MI_LEN, fill=Float32(-7))
    var a: List[Int] = [Int(x0.unsafe_ptr()), Int(A.unsafe_ptr()), Int(b.unsafe_ptr()), Int(x.unsafe_ptr()),
                        Int(g.unsafe_ptr()), Int(info.unsafe_ptr()), Int(cblock.unsafe_ptr())]
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(OPT_OP_MINIMIZE, a, ints, floats)
    else:
        _ = device_operation(OPT_OP_MINIMIZE, a, ints, floats)
        var hx = List[Float32](length=n, fill=Float32(-9))
        var hg = List[Float32](length=n, fill=Float32(-9))
        var hi = List[Float32](length=MI_LEN, fill=Float32(-9))
        var c: List[Int] = [Int(x0.unsafe_ptr()), Int(A.unsafe_ptr()), Int(b.unsafe_ptr()), Int(hx.unsafe_ptr()),
                            Int(hg.unsafe_ptr()), Int(hi.unsafe_ptr()), Int(cblock.unsafe_ptr())]
        _ = host_operation(OPT_OP_MINIMIZE, c, ints, floats)
        assert_same_words[DType.float32](x, hx, "minimize x: device vs host column")
        assert_same_words[DType.float32](g, hg, "minimize jac: device vs host column")
        assert_same_words[DType.float32](info, hi, "minimize info: device vs host column")
    # g is written through its address in `a` and never read on the host column: name it here so it outlives the
    # operation (AGENTS.md part 6: Mojo frees a local at its last named use; nfix 2026-12-06, the Linux CPU-column
    # run of 77389f4a07 crashed in test_minimize_slsqp, the jacobian written into freed storage)
    _ = len(g)
    for t in range(MI_LEN):
        x.append(info[t])
    return x^


def check_minimize_rosenbrock() raises:
    """rosen from (-1.2, 1): (1, 1) by L-BFGS and by Nelder-Mead."""
    var x0: List[Float32] = [-1.2, 1.0]
    var stub: List[Float32] = [0.0]
    var r = _minimize(x0, stub, stub, 2, MIN_LBFGS, OBJ_ROSENBROCK, 2000)
    require(Int(r[2 + MI_STATUS]) == MIN_SUCCESS, "lbfgs rosen: status " + String(r[2 + MI_STATUS]))
    _near(r[0], 1.0, 1e-2, "lbfgs rosen x0")
    _near(r[1], 1.0, 2e-2, "lbfgs rosen x1")
    var s = _minimize(x0, stub, stub, 2, MIN_NELDER_MEAD, OBJ_ROSENBROCK, 2000)
    require(Int(s[2 + MI_STATUS]) == MIN_SUCCESS, "nelder-mead rosen: status " + String(s[2 + MI_STATUS]))
    _near(s[0], 1.0, 1e-2, "nelder-mead rosen x0")
    _near(s[1], 1.0, 2e-2, "nelder-mead rosen x1")


def check_minimize_quadratic() raises:
    """1/2 x'Ax - b'x, A = diag(2, 4), b = (2, 8): x = (1, 2), f = -9."""
    var x0: List[Float32] = [0.0, 0.0]
    var A: List[Float32] = [2.0, 0.0, 0.0, 4.0]
    var b: List[Float32] = [2.0, 8.0]
    var r = _minimize(x0, A, b, 2, MIN_LBFGS, OBJ_QUADRATIC, 200)
    _near(r[0], 1.0, 1e-3, "lbfgs quadratic x0")
    _near(r[1], 2.0, 1e-3, "lbfgs quadratic x1")
    _near(r[2 + MI_FUN], -9.0, 1e-3, "lbfgs quadratic f")


def check_lbfgs_pair_not_taken() raises:
    """A full history of two pairs in one variable, s = y = 1 (rho 1), then s = y = 2 (rho 1/4); then a step of 1 whose
    gradient falls by 1: s'y = -1, no curvature, the pair is not taken. Every word of the history stands, the oldest
    pair's in the slot the next pair writes among them. A pair that is taken next (s = y = 4, rho 1/16) takes that slot."""
    var S: List[Float32] = [1.0, 2.0]
    var Y: List[Float32] = [1.0, 2.0]
    var rho: List[Float32] = [1.0, 0.25]
    var x: List[Float32] = [0.0]
    var g: List[Float32] = [0.0]
    var xn: List[Float32] = [1.0]
    var gn: List[Float32] = [-1.0]
    var head = 0
    var hist = 2
    var newest_yy = Float32(4)
    var ps = PF(unsafe_from_address=Int(S.unsafe_ptr()))
    var py = PF(unsafe_from_address=Int(Y.unsafe_ptr()))
    var pr = PF(unsafe_from_address=Int(rho.unsafe_ptr()))
    var px = PF(unsafe_from_address=Int(x.unsafe_ptr()))
    var pg = PF(unsafe_from_address=Int(g.unsafe_ptr()))
    var pxn = PF(unsafe_from_address=Int(xn.unsafe_ptr()))
    var pgn = PF(unsafe_from_address=Int(gn.unsafe_ptr()))
    var taken = opt_lbfgs_pair(pxn, px, pgn, pg, 1, 2, ps, py, pr, head, hist, newest_yy)
    require(not taken, "lbfgs: a pair without curvature was taken")
    require(head == 0 and hist == 2 and newest_yy == Float32(4), "lbfgs: a pair not taken moved the history")
    require(S[0] == Float32(1) and Y[0] == Float32(1) and rho[0] == Float32(1),
            "lbfgs: a pair not taken was written over the oldest pair")
    require(S[1] == Float32(2) and Y[1] == Float32(2) and rho[1] == Float32(0.25), "lbfgs: the newest pair was touched")
    xn[0] = Float32(4)
    gn[0] = Float32(4)
    taken = opt_lbfgs_pair(pxn, px, pgn, pg, 1, 2, ps, py, pr, head, hist, newest_yy)
    require(taken and head == 1 and hist == 2 and newest_yy == Float32(16), "lbfgs: the taken pair's place")
    require(S[0] == Float32(4) and Y[0] == Float32(4) and rho[0] == Float32(0.0625), "lbfgs: the taken pair's words")
    _ = S^
    _ = Y^
    _ = rho^
    _ = x^
    _ = g^
    _ = xn^
    _ = gn^


def check_minimize_slsqp() raises:
    """lane nf-leftovers-2: scipy's SLSQP tutorial problem, (x - 1)^2 + (y - 2.5)^2 (as 1/2 x'Ax - b'x with
    A = 2 I, b = (2, 5)) s.t. x - 2y + 2 >= 0, -x - 2y + 6 >= 0, -x + 2y + 2 >= 0, x, y >= 0, from (2, 0):
    x = (1.4, 1.7)."""
    var x0: List[Float32] = [2.0, 0.0]
    var A: List[Float32] = [2.0, 0.0, 0.0, 2.0]
    var b: List[Float32] = [2.0, 5.0]
    # rows [a | b] with fun = a'x - b >= 0, then lb, then ub (1e30: none)
    var cb: List[Float32] = [1.0, -2.0, -2.0, -1.0, -2.0, -6.0, -1.0, 2.0, -2.0, 0.0, 0.0, 1.0e30, 1.0e30]
    var r = _minimize_c(x0, A, b, 2, MIN_SLSQP, OBJ_QUADRATIC, 100, cb, 0, 3, 1e-6)
    require(Int(r[2 + MI_STATUS]) == MIN_SUCCESS, "slsqp tutorial: status " + String(r[2 + MI_STATUS]))
    _near(r[0], 1.4, 1e-3, "slsqp tutorial x0")
    _near(r[1], 1.7, 1e-3, "slsqp tutorial x1")
    # an equality: the same objective on the line x + y = 1: x = (-0.25, 1.25)
    var eq: List[Float32] = [1.0, 1.0, 1.0, -1.0e30, -1.0e30, 1.0e30, 1.0e30]
    var e = _minimize_c(x0, A, b, 2, MIN_SLSQP, OBJ_QUADRATIC, 100, eq, 1, 0, 1e-6)
    require(Int(e[2 + MI_STATUS]) == MIN_SUCCESS, "slsqp equality: status " + String(e[2 + MI_STATUS]))
    _near(e[0], -0.25, 1e-3, "slsqp equality x0")
    _near(e[1], 1.25, 1e-3, "slsqp equality x1")


def check_nelder_mead_stable_order() raises:
    """M4: vertices with f = (2, 1, 1) sort to (1, 1, 2) with the two equal ones in their previous order."""
    var sim: List[Float32] = [0.0, 0.0, 10.0, 10.0, 20.0, 20.0]
    var fsim: List[Float32] = [2.0, 1.0, 1.0]
    var row: List[Float32] = [0.0, 0.0]
    _nm_sort(PF(unsafe_from_address=Int(sim.unsafe_ptr())), PF(unsafe_from_address=Int(fsim.unsafe_ptr())), 2,
             PF(unsafe_from_address=Int(row.unsafe_ptr())))
    require(sim[0] == Float32(10) and sim[2] == Float32(20) and sim[4] == Float32(0),
            "nelder-mead order: equal values must keep their previous order")
    _ = fsim^
    _ = row^
