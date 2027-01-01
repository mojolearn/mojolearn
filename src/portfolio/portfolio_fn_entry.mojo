# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PORTFOLIO FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; audit-p3-f5; docs/plans/
C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN the door sequences"): the work bindings/portfolio_door.mojo does between its UNPACK
and the table "mojolearn.portfolio.v1", and its PACK into PortfolioResult's fields, as typed Mojo the generic C
function call reaches through optimize/function_rows_optimize.mojo. Python-free. The decisions are the door's core bodies,
CALLED (portfolio/door_run.mojo: the checks, the strides, the plan words, the info rows; core/opt_batch_run.mojo:
the batch rule and the `_opt_admit` shape refusals the door imports from bindings/optimize_door.mojo, moved to core
with its words); the door keeps its UNPACK / PACK until the Python pass, which switches it to this file's
`portfolio_fn_run`.

OPERATIONS: the door's PF_DOOR_* codes: 1 min_variance, 2 mean_variance, 3 max_sharpe, 4 risk_parity.

THE C FORM (core/schema/functions/portfolio.json; audit-p3-f5): every array is given at the CALLER'S rank, as
Python takes it ("[...]" with "rank_pack" / "extents_pack"): cov (n, n) or (B, n, n), mu (n,) or (B, n); a
number-or-vector argument (each side of weight_bounds, risk_budget, target_return) is a rank-0 array for Python's
number, else (n,) / (B, n) (target_return (B,)); the door's batch rule then runs on those shapes, so a batch of one
(1, n, n) is a batch, answered (1, n), and an unbatched call is answered unbatched. Python's weight_bounds pair is the
two arrays weight_bounds_lower / weight_bounds_upper (Python's two sides, each a number or an array of its own
rank); a None side is -inf / +inf (the door's own fill value, bit for bit); an absent side is Python's default
(0, 1). The result is a RESULT the entry mints (audit-p3-f3b SN2 "entry_result"): weights and risk_contributions
float32 (n,) or (B, n); status TEXT (one str, or a list of B); status_val, iterations int32 and expected_return,
variance, volatility, sharpe_ratio float32, each a scalar (rank 0: Python's int / float of the same word) or (B,).

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (PORTFOLIO_FN_ADDRESSES): 0 cov, 1 mu (0: None), 2 weight_bounds_lower, 3 weight_bounds_upper (0: the
    default side), 4 target_return / risk_budget (0: None), 5 the column's portfolio table (the route row's
    companion)
  ints (PORTFOLIO_FN_INTS): 0..4 each array's rank, 5 + 8 k .. 12 + 8 k array k's extents, 45 max_iter, 46 + k array k's
    dtype word (float32, core/device_write.mojo DEVICE_ARRAY_BIT where the array is lent on the device: it is read there, and
    the weights and the risk contributions then stay there, lane w913; a side of the bounds, a budget or a target that is
    one number is read by the entry, and comes home when it is lent, counted)
  floats (PORTFOLIO_FN_FLOATS): 0 budget, 1 risk_free_rate, 2 eps_abs, 3 eps_rel, 4 risk_aversion, 5 tol

CARE: once per call: the door's checks, one fill of n words for a number or an absent side (the door's `pf_fill`),
one table call, then the door's PACK of B info rows straight into the RESULT's fields (the door's driver loop). The
outputs are allocated once at their real size (the door allocates them too). State: none."""
from core.device_lent import LentAnswers, lent_home
from core.device_write import on_device
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.result_store import ResultArray
from core.fn_f5_shared import (
    f5_companion, f5_ints, f5_floats, F5IntPtr, F5FloatPtr, f5_rank_shape, f5_field, f5_text_field, f5_addr, f5_mint,
)
from optimize.opt_batch_run import (
    OptCallBatch, opt_batched, opt_tail, opt_check_dim, opt_positive, opt_admit_shape, opt_out_shape,
)
from portfolio.words import PF_OP_QP, PF_OP_RISK_PARITY, PM_MIN_VARIANCE, PM_MEAN_VARIANCE, PM_MAX_SHARPE, PI_LEN
from portfolio.door_run import (
    pf_check_eps, pf_check_iters, pf_check_tolerances, pf_vec_stride, pf_cov_stride, pf_fill,
    pf_target_batch, pf_batch_count, pf_check_words, pf_qp_ints, pf_qp_floats, pf_rp_ints, pf_rp_floats,
    pf_info_row, pf_status_text,
)

comptime PORTFOLIO_FN_ABI = "mojolearn.portfolio.functions.v2"
comptime PORTFOLIO_FN_OPERATION_COUNT = 5
comptime PORTFOLIO_FN_ADDRESSES = 6
comptime PORTFOLIO_FN_INTS = 51
comptime PORTFOLIO_FN_FLOATS = 6
comptime PORTFOLIO_FN_OPERATIONS = "1 min_variance -;2 mean_variance -;3 max_sharpe -;4 risk_parity -"

comptime _A_COV = 0
comptime _A_MU = 1
comptime _A_LOWER = 2
comptime _A_UPPER = 3
comptime _A_VEC = 4
comptime _A_TABLE = 5
comptime _I_EXTENTS = 5
comptime _I_ITER = 45
comptime _I_DTYPE = 46  # + k: array k's dtype word
comptime _F_BUDGET = 0
comptime _F_RF = 1
comptime _F_EPS_ABS = 2
comptime _F_EPS_REL = 3
comptime _F_AVERSION = 4
comptime _F_TOL = 5


def _where(name: String) -> String:
    return "mojolearn.portfolio." + name


def _shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    """Array k's shape as the caller gave it (rank int k, extents from int 5 + 8 k)."""
    return f5_rank_shape(q, k, _I_EXTENTS + 8 * k)


struct _PfVec(Movable):
    """An n-word input (a bound side, a risk budget) and its stride: the caller's words (`lent`: on the device, where the run
    reads them), or one block filled here (a number or an absent argument, shared by the batch: the door's `_filled`)."""
    var held: List[Float32]
    var address: Int
    var stride: Int
    var lent: Bool

    def __init__(out self, var held: List[Float32], address: Int, stride: Int, lent: Bool = False):
        self.held = held^
        self.address = address
        self.stride = stride
        self.lent = lent

    def bit(self, slot: Int) -> Int:
        """Bit `slot` of an operation's lent word (portfolio/words.mojo) when the words lie on the device, else 0."""
        return 1 << slot if self.lent else 0


def _filled(n: Int, value: Float32) -> _PfVec:
    var held = List[Float32](length=max(n, 1), fill=Float32(0))
    pf_fill(Int(held.unsafe_ptr()), n, value)  # RUN: one shared word for each asset
    var address = Int(held.unsafe_ptr())
    return _PfVec(held^, address, 0)


def _number(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> Float32:
    """Array k of rank 0, one number: the host's word, or one lent on the device, which comes home, counted."""
    if on_device(q[unsafe_offset=_I_DTYPE + k]):
        return lent_home(a[unsafe_offset=k], 1)[0]
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=k])[unsafe_offset=0]


def _vec(a: F5IntPtr, q: F5IntPtr, k: Int, n: Int, absent: Float32, mut batch: OptCallBatch, what: String,
         where: String) raises -> _PfVec:
    """The door's `_pf_vec` (bindings/portfolio_door.mojo:111-122): absent is `absent` for every asset; a rank-0
    array (Python's number) that number for every asset; an array (n,) (shared) or (B, n), with `_opt_admit`'s,
    the batch's and the length's refusals."""
    if a[unsafe_offset=k] == 0:
        return _filled(n, absent)
    var shape = _shape(q, k)
    if len(shape) == 0:
        return _filled(n, _number(a, q, k))
    opt_admit_shape(shape, what, where)
    var bt = opt_batched(shape, 1, batch, what, where)
    opt_check_dim(opt_tail(shape, 0, bt), n, what, where)
    return _PfVec(List[Float32](), a[unsafe_offset=k], pf_vec_stride(n, bt), on_device(q[unsafe_offset=_I_DTYPE + k]))


@fieldwise_init
struct _PfCore(ImplicitlyCopyable, Movable):
    var n: Int
    var scov: Int
    var smu: Int
    var has_mu: Bool


def _core(a: F5IntPtr, q: F5IntPtr, mut batch: OptCallBatch, where: String) raises -> _PfCore:
    """The door's `_pf_core` (:143-164): cov (n, n) or (B, n, n); mu (n,) or (B, n) (a method that needs mu has it as
    a required array: its absence is the generic call's missing-argument refusal, Python's own for a missing
    positional argument)."""
    var cov = _shape(q, _A_COV)
    opt_admit_shape(cov, "cov", where)
    var bc = opt_batched(cov, 2, batch, "cov", where)
    var n = opt_tail(cov, 0, bc)
    opt_check_dim(opt_tail(cov, 1, bc), n, "cov's columns", where)
    var has_mu = a[unsafe_offset=_A_MU] != 0
    var smu = 0
    if has_mu:
        var mu = _shape(q, _A_MU)
        opt_admit_shape(mu, "mu", where)
        var bm = opt_batched(mu, 1, batch, "mu", where)
        opt_check_dim(opt_tail(mu, 0, bm), n, "mu", where)
        smu = pf_vec_stride(n, bm)
    return _PfCore(n, pf_cov_stride(n, bc), smu, has_mu)


@always_inline
def _lent_bit(q: F5IntPtr, k: Int, slot: Int) -> Int:
    """Bit `slot` of an operation's lent word (portfolio/words.mojo) when array k lies on the device, else 0."""
    return 1 << slot if on_device(q[unsafe_offset=_I_DTYPE + k]) else 0


struct _PfAnswer(Movable):
    """The two per-asset answers of a call, weights and risk_contributions: host fields, or device words when an input
    was lent there."""
    var shape: List[Int]
    var there: LentAnswers
    var host: List[ResultArray]
    #: where the run writes the weights and the shares
    var w: Int
    var rc: Int

    def __init__(out self, var shape: List[Int], count: Int, lent: Bool) raises:
        self.shape = shape^
        self.there = LentAnswers(lent)
        self.host = List[ResultArray]()
        if lent:
            self.w = self.there.alloc(4 * count)
            self.rc = self.there.alloc(4 * count)
        else:
            self.host.append(f5_field("weights", MEMBER_F32, self.shape, False))
            self.host.append(f5_field("risk_contributions", MEMBER_F32, self.shape, False))
            self.w = f5_addr(self.host[0])
            self.rc = f5_addr(self.host[1])

    def fields(mut self) raises -> List[ResultArray]:
        """Both, in the RESULT's order, after the run waited."""
        if self.there.there:
            self.host.append(self.there.field(0, String("weights"), MEMBER_F32, self.shape))
            self.host.append(self.there.field(1, String("risk_contributions"), MEMBER_F32, self.shape))
        var made = List[ResultArray]()
        swap(made, self.host)
        return made^


def _result(var fields: List[ResultArray], info: List[Float32], is_batch: Bool, B: Int, result: Int) raises:
    """The door's PACK (`_pack`, :175-208) into the RESULT: the info rows through `pf_info_row` into B-word columns
    (rank 0 when unbatched: Python's int / float of the same word), the status words through `pf_status_text`."""
    var rank = 1 if is_batch else 0
    var one = List[Int](length=1, fill=B) if is_batch else List[Int]()
    var codes = f5_field("status_val", MEMBER_I32, one, False)
    var iters = f5_field("iterations", MEMBER_I32, one, False)
    var rets = f5_field("expected_return", MEMBER_F32, one, False)
    var vrs = f5_field("variance", MEMBER_F32, one, False)
    var vols = f5_field("volatility", MEMBER_F32, one, False)
    var shs = f5_field("sharpe_ratio", MEMBER_F32, one, False)
    var texts = List[String]()
    var at = Int(info.unsafe_ptr())
    for t in range(B):  # driver-loop: over the portfolios of the batch (PACK of the info rows)
        var code = pf_info_row(at, t, f5_addr(codes), f5_addr(iters), f5_addr(rets), f5_addr(vrs), f5_addr(vols),
                               f5_addr(shs))
        texts.append(pf_status_text(code))
    _ = len(info)
    fields.append(f5_text_field("status", texts, rank))
    fields.append(codes^)
    fields.append(iters^)
    fields.append(rets^)
    fields.append(vrs^)
    fields.append(vols^)
    fields.append(shs^)
    f5_mint(fields^, result)


def _qp(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The door's `_pf_qp` (:237-298), in its order: the settings first, then cov, mu, the bounds, the target."""
    var method = PM_MIN_VARIANCE
    var name = String("min_variance")
    if operation == 2:
        method = PM_MEAN_VARIANCE
        name = String("mean_variance")
    elif operation == 3:
        method = PM_MAX_SHARPE
        name = String("max_sharpe")
    var where = _where(name)
    var budget = f[unsafe_offset=_F_BUDGET]
    var rf = f[unsafe_offset=_F_RF]
    var eps_abs = pf_check_eps(f[unsafe_offset=_F_EPS_ABS], "eps_abs", where)
    var eps_rel = pf_check_eps(f[unsafe_offset=_F_EPS_REL], "eps_rel", where)
    var max_iter = pf_check_iters(q[unsafe_offset=_I_ITER], where)
    pf_check_tolerances(eps_abs, eps_rel, where)
    var aversion = Float64(1)
    if method == PM_MEAN_VARIANCE:
        aversion = f[unsafe_offset=_F_AVERSION]
        opt_positive(aversion, "risk_aversion", where)
    if method == PM_MAX_SHARPE:
        opt_positive(budget, "budget", where)
    var batch = OptCallBatch()
    var core = _core(a, q, batch, where)
    var n = core.n
    # weight_bounds: Python's default (0, 1) side by side; a None side is -inf / +inf (the door's fill)
    var lo = _vec(a, q, _A_LOWER, n, Float32(0), batch, "weight_bounds[0]", where)
    var hi = _vec(a, q, _A_UPPER, n, Float32(1), batch, "weight_bounds[1]", where)
    var has_t = method == PM_MEAN_VARIANCE and a[unsafe_offset=_A_VEC] != 0
    var stgt = 0
    var tgt = _filled(1, Float32(0))
    if has_t:
        var ts = _shape(q, _A_VEC)
        if len(ts) == 0:
            tgt = _filled(1, _number(a, q, _A_VEC))
        else:
            opt_admit_shape(ts, "target_return", where)
            batch.size = pf_target_batch(ts, batch.size, where)
            tgt = _PfVec(List[Float32](), a[unsafe_offset=_A_VEC], 1, on_device(q[unsafe_offset=_I_DTYPE + _A_VEC]))
            stgt = 1
    var is_batch = batch.size >= 0
    var B = pf_batch_count(batch.size, where)
    pf_check_words(B, n, core.scov, where)
    var lent = _lent_bit(q, _A_MU, 0) | _lent_bit(q, _A_COV, 1) | lo.bit(2) | hi.bit(3) | tgt.bit(4)
    var answer = _PfAnswer(opt_out_shape(is_batch, B, n), B * n, lent != 0)
    if lent != 0:
        lent |= 1 << 5 | 1 << 6
    var ints = pf_qp_ints(n, B, method, core.has_mu, has_t, core.smu, core.scov, lo.stride, hi.stride, stgt,
                          max_iter, lent)
    var floats = pf_qp_floats(budget, aversion, rf, eps_abs, eps_rel)
    var info = List[Float32](length=B * PI_LEN, fill=Float32(0))
    var stub = List[Float32](length=1, fill=Float32(0))
    var mu_at = a[unsafe_offset=_A_MU] if core.has_mu else Int(stub.unsafe_ptr())
    var table = f5_companion(a[unsafe_offset=_A_TABLE])
    _ = native_descriptor_call(table, PF_OP_QP, [mu_at, a[unsafe_offset=_A_COV], lo.address, hi.address, tgt.address,
                                                 answer.w, answer.rc, Int(info.unsafe_ptr())], ints, floats)
    _ = len(stub)
    _ = len(lo.held)
    _ = len(hi.held)
    _ = len(tgt.held)
    _result(answer.fields(), info, is_batch, B, result)


def _risk_parity(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The door's `_pf_rp` (:304-330)."""
    var where = _where("risk_parity")
    var rf = f[unsafe_offset=_F_RF]
    var tol = pf_check_eps(f[unsafe_offset=_F_TOL], "tol", where)
    var max_iter = pf_check_iters(q[unsafe_offset=_I_ITER], where)
    var batch = OptCallBatch()
    var core = _core(a, q, batch, where)
    var n = core.n
    # None: equal budgets (any positive constant: the body normalizes them to sum 1)
    var bud = _vec(a, q, _A_VEC, n, Float32(1), batch, "risk_budget", where)
    var is_batch = batch.size >= 0
    var B = pf_batch_count(batch.size, where)
    pf_check_words(B, n, core.scov, where)
    var lent = _lent_bit(q, _A_COV, 0) | _lent_bit(q, _A_MU, 1) | bud.bit(2)
    var answer = _PfAnswer(opt_out_shape(is_batch, B, n), B * n, lent != 0)
    if lent != 0:
        lent |= 1 << 3 | 1 << 4
    var ints = pf_rp_ints(n, B, core.has_mu, core.scov, core.smu, bud.stride, max_iter, lent)
    var floats = pf_rp_floats(tol, rf)
    var info = List[Float32](length=B * PI_LEN, fill=Float32(0))
    var stub = List[Float32](length=1, fill=Float32(0))
    var mu_at = a[unsafe_offset=_A_MU] if core.has_mu else Int(stub.unsafe_ptr())
    var table = f5_companion(a[unsafe_offset=_A_TABLE])
    _ = native_descriptor_call(table, PF_OP_RISK_PARITY, [a[unsafe_offset=_A_COV], mu_at, bud.address, answer.w, answer.rc,
                                                          Int(info.unsafe_ptr())], ints, floats)
    _ = len(stub)
    _ = len(bud.held)
    _result(answer.fields(), info, is_batch, B, result)


def portfolio_fn_run(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """ONE public portfolio function (a PF_DOOR_* code) over the request's words (module note); its RESULT handle
    into `result`."""
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation >= 1 and operation <= 3:
        _qp(operation, a, q, f, result)
    elif operation == 4:
        _risk_parity(a, q, f, result)
    else:
        raise Error("RuntimeError: mojolearn.portfolio: unknown operation " + String(operation))


def portfolio_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != PORTFOLIO_FN_ADDRESSES or np != PORTFOLIO_FN_INTS or nf != PORTFOLIO_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: portfolio function entry: the request layout differs")
        portfolio_fn_run(operation, aa, pp, ff, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
