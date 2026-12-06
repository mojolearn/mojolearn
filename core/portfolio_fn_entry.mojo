# SPDX-License-Identifier: Apache-2.0
"""THE PORTFOLIO FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences"): the work bindings/portfolio_door.mojo does between its UNPACK and the table
"mojolearn.portfolio.v1", and its PACK of the info rows into PortfolioResult's fields, as typed Mojo the generic C
function call reaches through core/function_rows_f5.mojo. Python-free. The decisions are the door's core bodies,
CALLED (portfolio/door_run.mojo: the checks, the strides, the plan words, the info rows; core/opt_batch_run.mojo:
the batch rule the door imports from bindings/optimize_door.mojo, moved to core with its words); the door keeps its
UNPACK / PACK until the Python pass, which switches it to this file's `portfolio_fn_run`.

OPERATIONS: the door's PF_DOOR_* codes: 1 min_variance, 2 mean_variance, 3 max_sharpe, 4 risk_parity.

THE C FORM (core/schema/functions/portfolio.json): every array argument carries its LEADING BATCH AXIS: cov (B, n, n),
mu (B, n), weight_bounds (2, B, n) (lower then upper; B or n may be 1: one value shared; +-inf is Python's None
side; absent: Python's default (0, 1)), target_return (B,), risk_budget (B, n); a leading extent of 1 is the
unbatched argument the door shares by the batch (core/opt_batch_run.mojo `opt_lead_shape`). The result is a
PortfolioResult (a RESULT handle): weights and risk_contributions (B, n), status_val, iterations (int32),
expected_return, variance, volatility, sharpe_ratio (float32), each (B,) (B = 1 for one portfolio: the door's
unbatched result is the same words without the axis).

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (PORTFOLIO_FN_ADDRESSES): 0 cov, 1 mu (0: None), 2 weight_bounds (0: the default), 3 target_return /
    risk_budget (0: None), 4 weights, 5 risk_contributions, 6 status_val, 7 iterations, 8 expected_return,
    9 variance, 10 volatility, 11 sharpe_ratio, 12 the column's portfolio table (the route row's companion)
  ints (PORTFOLIO_FN_INTS): 0 1 2 cov's axes, 3 4 mu's, 5 6 7 weight_bounds', 8 9 target_return's / risk_budget's,
    10 max_iter, 11..18 the outputs' capacities
  floats (PORTFOLIO_FN_FLOATS): 0 budget, 1 risk_free_rate, 2 eps_abs, 3 eps_rel, 4 risk_aversion, 5 tol

CARE: once per call: the door's checks, one fill of n words for a scalar or absent vector (the door's `pf_fill`), one
table call, then the door's PACK of B info rows (one row per portfolio, as the door's driver loop). State: none."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.fn_f5_shared import f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr
from core.opt_batch_run import (
    OptCallBatch, opt_batched, opt_tail, opt_check_dim, opt_positive, opt_lead_shape,
)
from portfolio.words import PF_OP_QP, PF_OP_RISK_PARITY, PM_MIN_VARIANCE, PM_MEAN_VARIANCE, PM_MAX_SHARPE, PI_LEN
from portfolio.door_run import (
    pf_check_eps, pf_check_iters, pf_check_tolerances, pf_vec_stride, pf_cov_stride, pf_fill,
    pf_target_batch, pf_batch_count, pf_check_words, pf_qp_ints, pf_qp_floats, pf_rp_ints, pf_rp_floats,
    pf_info_row,
)

comptime PORTFOLIO_FN_ABI = "mojolearn.portfolio.functions.v1"
comptime PORTFOLIO_FN_OPERATION_COUNT = 5
comptime PORTFOLIO_FN_ADDRESSES = 13
comptime PORTFOLIO_FN_INTS = 19
comptime PORTFOLIO_FN_FLOATS = 6
comptime PORTFOLIO_FN_OPERATIONS = "1 min_variance -;2 mean_variance -;3 max_sharpe -;4 risk_parity -"

comptime _A_COV = 0
comptime _A_MU = 1
comptime _A_BOUNDS = 2
comptime _A_VEC = 3
comptime _A_OUT = 4
comptime _A_TABLE = 12
comptime _I_ITER = 10
comptime _I_CAP = 11
comptime _F_BUDGET = 0
comptime _F_RF = 1
comptime _F_EPS_ABS = 2
comptime _F_EPS_REL = 3
comptime _F_AVERSION = 4
comptime _F_TOL = 5


def _where(name: String) -> String:
    return "mojolearn.portfolio." + name


struct _PfVec(Movable):
    """An n-word input (a bound, a risk budget, a target) and its stride: the caller's words, or one block filled
    here (a scalar or an absent argument, shared by the batch: the door's `_filled`)."""
    var held: List[Float32]
    var address: Int
    var stride: Int

    def __init__(out self, var held: List[Float32], address: Int, stride: Int):
        self.held = held^
        self.address = address
        self.stride = stride


def _filled(n: Int, value: Float32) -> _PfVec:
    var held = List[Float32](length=max(n, 1), fill=Float32(0))
    pf_fill(Int(held.unsafe_ptr()), n, value)  # RUN: one shared word for each asset
    var address = Int(held.unsafe_ptr())
    return _PfVec(held^, address, 0)


def _vec(address: Int, lead: Int, width: Int, n: Int, mut batch: OptCallBatch, what: String,
         where: String) raises -> _PfVec:
    """The door's `_pf_vec` over the C form: (1, 1) is a number for every asset; (1, n) the shared vector; (B, n)
    one vector per portfolio (the door's batch and length refusals)."""
    if lead * width == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty")
    if lead == 1 and width == 1:
        return _filled(n, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[0])
    var shape = opt_lead_shape(lead, List[Int](length=1, fill=width))
    var bt = opt_batched(shape, 1, batch, what, where)
    opt_check_dim(opt_tail(shape, 0, bt), n, what, where)
    return _PfVec(List[Float32](), address, pf_vec_stride(n, bt))


@fieldwise_init
struct _PfCore(ImplicitlyCopyable, Movable):
    var n: Int
    var scov: Int
    var smu: Int
    var has_mu: Bool


def _core(a: F5IntPtr, q: F5IntPtr, mut batch: OptCallBatch, where: String) raises -> _PfCore:
    """The door's `_pf_core`: cov (n, n) or (B, n, n); mu (n,) or (B, n) (its absence for a method that needs it is
    the generic call's missing-argument refusal)."""
    if q[0] * q[1] * q[2] == 0:
        raise Error("ValueError: " + where + ": cov is empty")
    var cov = opt_lead_shape(q[0], [q[1], q[2]])
    var bc = opt_batched(cov, 2, batch, "cov", where)
    var n = opt_tail(cov, 0, bc)
    opt_check_dim(opt_tail(cov, 1, bc), n, "cov's columns", where)
    var has_mu = a[_A_MU] != 0
    var smu = 0
    if has_mu:
        if q[3] * q[4] == 0:
            raise Error("ValueError: " + where + ": mu is empty")
        var mu = opt_lead_shape(q[3], List[Int](length=1, fill=q[4]))
        var bm = opt_batched(mu, 1, batch, "mu", where)
        opt_check_dim(opt_tail(mu, 0, bm), n, "mu", where)
        smu = pf_vec_stride(n, bm)
    return _PfCore(n, pf_cov_stride(n, bc), smu, has_mu)


def _capacity(q: F5IntPtr, B: Int, n: Int, where: String) raises:
    """The generic call sized every output by the largest leading axis (the batch, when the shapes agree)."""
    for o in range(8):  # small-loop(the result's eight fields)
        var need = B * n if o < 2 else B
        if q[_I_CAP + o] < need:
            raise Error("RuntimeError: " + where + ": field " + String(o) + " holds " + String(q[_I_CAP + o])
                        + " words, the run writes " + String(need))


def _pack(a: F5IntPtr, info: List[Float32], B: Int):
    """The door's PACK of the info rows: row t into the result's fields (`pf_info_row`)."""
    var at = Int(info.unsafe_ptr())
    for t in range(B):  # driver-loop: over the portfolios of the batch (PACK of the info rows)
        _ = pf_info_row(at, t, a[_A_OUT + 2], a[_A_OUT + 3], a[_A_OUT + 4], a[_A_OUT + 5], a[_A_OUT + 6],
                        a[_A_OUT + 7])
    _ = len(info)


def _qp(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises:
    """The door's `_pf_qp`, in its order: the settings first, then the data."""
    var method = PM_MIN_VARIANCE
    var name = String("min_variance")
    if operation == 2:
        method = PM_MEAN_VARIANCE
        name = String("mean_variance")
    elif operation == 3:
        method = PM_MAX_SHARPE
        name = String("max_sharpe")
    var where = _where(name)
    var budget = f[_F_BUDGET]
    var rf = f[_F_RF]
    var eps_abs = pf_check_eps(f[_F_EPS_ABS], "eps_abs", where)
    var eps_rel = pf_check_eps(f[_F_EPS_REL], "eps_rel", where)
    var max_iter = pf_check_iters(q[_I_ITER], where)
    pf_check_tolerances(eps_abs, eps_rel, where)
    var aversion = Float64(1)
    if method == PM_MEAN_VARIANCE:
        aversion = f[_F_AVERSION]
        opt_positive(aversion, "risk_aversion", where)
    if method == PM_MAX_SHARPE:
        opt_positive(budget, "budget", where)
    if a[_A_BOUNDS] != 0 and q[5] != 2:
        raise Error("ValueError: " + where + ": weight_bounds is given to the C library as a (2, B, n) array, lower "
                    + "then upper; got " + String(q[5]) + " rows")
    # (a method that needs mu has it as a required array: its absence is the generic call's missing-argument refusal,
    # where the door's `pf_needs_mu` refused an explicit None)
    var batch = OptCallBatch()
    var core = _core(a, q, batch, where)
    var n = core.n
    var lo: _PfVec
    var hi: _PfVec
    if a[_A_BOUNDS] == 0:
        lo = _filled(n, Float32(0))
        hi = _filled(n, Float32(1))
    else:
        var side = q[6] * q[7] * 4
        lo = _vec(a[_A_BOUNDS], q[6], q[7], n, batch, "weight_bounds[0]", where)
        hi = _vec(a[_A_BOUNDS] + side, q[6], q[7], n, batch, "weight_bounds[1]", where)
    var has_t = method == PM_MEAN_VARIANCE and a[_A_VEC] != 0
    var stgt = 0
    var tgt = _filled(1, Float32(0))
    if has_t:
        if q[8] == 0:
            raise Error("ValueError: " + where + ": target_return is empty")
        if q[8] == 1:
            tgt = _filled(1, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[_A_VEC])[0])
        else:
            batch.size = pf_target_batch(List[Int](length=1, fill=q[8]), batch.size, where)
            tgt = _PfVec(List[Float32](), a[_A_VEC], 1)
            stgt = 1
    var B = pf_batch_count(batch.size, where)
    pf_check_words(B, n, core.scov, where)
    _capacity(q, B, n, where)
    var ints = pf_qp_ints(n, B, method, core.has_mu, has_t, core.smu, core.scov, lo.stride, hi.stride, stgt,
                          max_iter)
    var floats = pf_qp_floats(budget, aversion, rf, eps_abs, eps_rel)
    var info = List[Float32](length=B * PI_LEN, fill=Float32(0))
    var stub = List[Float32](length=1, fill=Float32(0))
    var mu_at = a[_A_MU] if core.has_mu else Int(stub.unsafe_ptr())
    var table = f5_companion(a[_A_TABLE])
    _ = native_descriptor_call(table, PF_OP_QP, [mu_at, a[_A_COV], lo.address, hi.address, tgt.address,
                                                 a[_A_OUT], a[_A_OUT + 1], Int(info.unsafe_ptr())], ints, floats)
    _pack(a, info, B)
    _ = len(stub)
    _ = len(lo.held)
    _ = len(hi.held)
    _ = len(tgt.held)


def _risk_parity(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises:
    """The door's `_pf_rp`."""
    var where = _where("risk_parity")
    var rf = f[_F_RF]
    var tol = pf_check_eps(f[_F_TOL], "tol", where)
    var max_iter = pf_check_iters(q[_I_ITER], where)
    var batch = OptCallBatch()
    var core = _core(a, q, batch, where)
    var n = core.n
    # None: equal budgets (any positive constant: the body normalizes them to sum 1)
    var bud = _filled(n, Float32(1))
    if a[_A_VEC] != 0:
        bud = _vec(a[_A_VEC], q[8], q[9], n, batch, "risk_budget", where)
    var B = pf_batch_count(batch.size, where)
    pf_check_words(B, n, core.scov, where)
    _capacity(q, B, n, where)
    var ints = pf_rp_ints(n, B, core.has_mu, core.scov, core.smu, bud.stride, max_iter)
    var floats = pf_rp_floats(tol, rf)
    var info = List[Float32](length=B * PI_LEN, fill=Float32(0))
    var stub = List[Float32](length=1, fill=Float32(0))
    var mu_at = a[_A_MU] if core.has_mu else Int(stub.unsafe_ptr())
    var table = f5_companion(a[_A_TABLE])
    _ = native_descriptor_call(table, PF_OP_RISK_PARITY, [a[_A_COV], mu_at, bud.address, a[_A_OUT], a[_A_OUT + 1],
                                                          Int(info.unsafe_ptr())], ints, floats)
    _pack(a, info, B)
    _ = len(stub)
    _ = len(bud.held)


def portfolio_fn_run(operation: Int, aa: Int, pp: Int, ff: Int) raises:
    """ONE public portfolio function (a PF_DOOR_* code) over the request's words (module note)."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation >= 1 and operation <= 3:
        _qp(operation, a, q, f)
    elif operation == 4:
        _risk_parity(a, q, f)
    else:
        raise Error("RuntimeError: mojolearn.portfolio: unknown operation " + String(operation))


def portfolio_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != PORTFOLIO_FN_ADDRESSES or np != PORTFOLIO_FN_INTS or nf != PORTFOLIO_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: portfolio function entry: the request layout differs")
        portfolio_fn_run(operation, aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
