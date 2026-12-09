# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ADAPTER to the linear family's fits (lane nf-causal, 2026-12-01; rewritten by lane cov-nf-c-gpu-causal,
2026-12-01, the GPU-gap round): every nuisance model of the causal family (the propensity model, the outcome
regressions, the meta-learners' models, the final CATE model) is a MEMBER of the linear family, run through the one
member interface (core/member_abi.mojo): glm/logistic_member.mojo `logistic_member_v2` (LogisticRegression, kind 0)
and glm/linear_member.mojo `linear_member_v2` (LinearRegression kind 0, Ridge kind 1). The door admits each member
once (bindings/causal_members_unpack.mojo: the estimator's own checks, its own `DeviceRoute` from the causal call's
device word), so a fit runs where the call runs: the GPU image's solver on a device call, the host image's on the CPU
column. NO second copy of a solver: the causal binaries no longer compile the glm host oracles in (the earlier
`qn_fit_host_run` / `host_ols_fit` / `host_ridge_fit` calls and their column centring are deleted).

    logistic   FIT on the float32 0/1 labels (classes 2), then the EXPORT of the solver's weight block
               (MEMBER_BLOCK_FAMILY: d coefficients, then the intercept when fitted) and of the scalars (n_iter).
    linear     FIT, then the EXPORT of the coefficients (MEMBER_BLOCK_COEF, 1 x d) and of the scalars (the float64
               intercept, rounded once to float32 into word d; 0 without an intercept).
Predictions stay the causal family's (both columns): the pinned float32 decision of the fitted words (host
core/classical_host_predict.mojo `host_qn_decision_into`, device glm/qn_infer.mojo `qn_scores_resident`: the linear
family's own decision on each column) and causal/bodies.mojo `proba_word` for a probability.

BITS CHANGE (host column): the outcome models are the LinearRegression / Ridge member's own fit (its intercept
handling), and the propensity model the LogisticRegression member's, in place of the earlier direct solver calls.

STATE: none here; each fit mints a member state and frees it before returning.
"""
from std.memory import unsafe_memcpy
from core.classical_host_predict import host_qn_decision_into
from core.host_predict_threads import host_predict_task_count, host_predict_chunk
from core.host_parallel import host_parallelize
from core.member_abi import (
    MemberPlan, MemberMatrix, member_call, member_new, member_free, MEMBER_OP_FIT, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32, MEMBER_F64,
)
from causal.common import F32P, F64P, CAUSAL_CHUNK, chunks_of, tasks_for, ptr32, ptr64, mul
from causal.bodies import w64, proba_word

#: The regressor kinds of `LinearSpec.kind` (the linear member's kind words).
comptime REG_OLS = 0
comptime REG_RIDGE = 1


struct LogitSpec(Copyable, Movable):
    """A LogisticRegression's fit arguments as the door read them (l2 = 1 / C, 0 for penalty=None; tol; max_iter;
    fit_intercept) and its admitted member (`plan`; `parallel`: the member may run on host workers, MEMBER_GIL_FREE on the CPU route only;
    `release`: its calls run with the GIL released, MEMBER_GIL_FREE or MEMBER_GIL_DOOR)."""
    var l2: Float64
    var tol: Float64
    var max_iter: Int
    var intercept: Bool
    var plan: MemberPlan
    var parallel: Bool
    var release: Bool

    def __init__(out self, l2: Float64, tol: Float64, max_iter: Int, intercept: Bool):
        self.l2 = l2
        self.tol = tol
        self.max_iter = max_iter
        self.intercept = intercept
        self.plan = MemberPlan()
        self.parallel = False
        self.release = False


struct LinearSpec(Copyable, Movable):
    """A LinearRegression (kind REG_OLS) or Ridge (kind REG_RIDGE, `alpha`), its fit_intercept and its admitted
    member."""
    var kind: Int
    var alpha: Float64
    var intercept: Bool
    var plan: MemberPlan
    var parallel: Bool
    var release: Bool

    def __init__(out self, kind: Int, alpha: Float64, intercept: Bool):
        self.kind = kind
        self.alpha = alpha
        self.intercept = intercept
        self.plan = MemberPlan()
        self.parallel = False
        self.release = False


def _admitted(plan: MemberPlan, what: String) raises:
    if plan.family < 0:
        raise Error("RuntimeError: mojolearn.causal: the " + what + " member was not admitted")


def logit_fit(x: F32P, t: F32P, n: Int, d: Int, spec: LogitSpec, coef: F32P) raises -> Int:
    """The LogisticRegression member's fit of the 0/1 float32 labels t on the n x d float32 rows x: coef receives
    d coefficients then the intercept (word d, left as the caller set it when not fitted). Returns the iterations."""
    _admitted(spec.plan, "LogisticRegression")
    var call = member_new(spec.plan)
    var iterations = 0
    try:
        call.x = MemberMatrix(Int(x), n, d)
        call.y = MemberMatrix(Int(t), n, 1)
        call.classes = 2
        _ = member_call(spec.plan.member, MEMBER_OP_FIT, call)
        var words = d + (1 if spec.intercept else 0)
        call.block = MEMBER_BLOCK_FAMILY
        call.flags = 0
        _ = member_call(spec.plan.member, MEMBER_OP_EXPORT, call)
        var w = call.dst
        if w.rows * w.cols != words or not w.dense_host(MEMBER_F32):
            raise Error("RuntimeError: mojolearn.causal: the LogisticRegression member exported "
                        + String(w.rows * w.cols) + " weights, expected " + String(words))
        unsafe_memcpy(dest=coef, src=F32P(unsafe_from_address=w.data), count=words)
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(spec.plan.member, MEMBER_OP_EXPORT, call)
        if call.dst.given() and call.dst.dtype == MEMBER_F64:
            iterations = Int(F64P(unsafe_from_address=call.dst.data)[0])
    finally:
        member_free(spec.plan, call)
    return iterations


def logit_proba(x: F32P, coef: F32P, n: Int, d: Int, intercept: Bool, dst: F64P):
    """P(T = 1 | x) of each of the n rows (float64), LogisticRegression.predict_proba's second column."""
    if n <= 0:
        return
    var z = List[Float32](length=n, fill=0.0)
    var tasks = host_predict_task_count(n)
    host_qn_decision_into(x, coef, ptr32(z), n, d, intercept, tasks)
    var zp = ptr32(z)
    var dw_ = w64(Int(dst))
    var units = tasks_for(n, 20 * n)
    var chunk = host_predict_chunk(n, units)

    def pick(unit: Int) {imm chunk, imm n, imm zp, imm dw_}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            # causal/bodies.mojo proba_word: host_qn_sigmoid_into's 1 / (1 + exp(-z)), word for word, the body the
            # device column (causal/device.mojo k_proba) runs after the linear family's device decision
            dw_[i] = proba_word(zp[i])

    host_parallelize(pick, units)
    _ = len(z)


def linear_fit(x: F32P, y: F32P, n: Int, d: Int, spec: LinearSpec, coef: F32P) raises:
    """The LinearRegression or Ridge member's fit of the float32 target y on the n x d float32 rows x: coef
    receives d coefficients then the intercept (word d; 0 when not fitted)."""
    _admitted(spec.plan, "LinearRegression / Ridge")
    var call = member_new(spec.plan)
    try:
        call.x = MemberMatrix(Int(x), n, d)
        call.y = MemberMatrix(Int(y), n, 1)
        _ = member_call(spec.plan.member, MEMBER_OP_FIT, call)
        call.block = MEMBER_BLOCK_COEF
        call.flags = 0
        _ = member_call(spec.plan.member, MEMBER_OP_EXPORT, call)
        var w = call.dst
        if w.rows * w.cols != d or not w.dense_host(MEMBER_F32):
            raise Error("RuntimeError: mojolearn.causal: the linear member exported " + String(w.rows * w.cols)
                        + " coefficients, expected " + String(d))
        unsafe_memcpy(dest=coef, src=F32P(unsafe_from_address=w.data), count=d)
        coef[d] = Float32(0.0)
        if spec.intercept:
            call.block = MEMBER_BLOCK_SCALARS
            _ = member_call(spec.plan.member, MEMBER_OP_EXPORT, call)
            if call.dst.given() and call.dst.dtype == MEMBER_F64:
                coef[d] = Float32(F64P(unsafe_from_address=call.dst.data)[0])
    finally:
        member_free(spec.plan, call)


def linear_predict(x: F32P, coef: F32P, n: Int, d: Int, dst: F64P):
    """The linear model's prediction of each of the n rows (the float32 decision, widened to float64)."""
    if n <= 0:
        return
    var z = List[Float32](length=n, fill=0.0)
    var tasks = host_predict_task_count(n)
    host_qn_decision_into(x, coef, ptr32(z), n, d, True, tasks)
    var zp = ptr32(z)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def widen(unit: Int) {imm chunk, imm n, imm zp, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dst[i] = Float64(zp[i])

    host_parallelize(widen, units)
    _ = len(z)
