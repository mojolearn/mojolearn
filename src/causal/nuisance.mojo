# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from core.classical_host_predict import host_qn_decision_into, host_qn_decision_multi_into
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_parallel import host_parallelize
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, MEMBER_OP_FIT, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
)
from core.abi.abi_nested import member_fit_own
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_fit_work import member_fit_work
from causal.common import F32P, F64P, CAUSAL_CHUNK, chunks_of, tasks_for, ptr32, ptr64, mul
from causal.bodies import w64, proba_word
# the nuisance models' fit arguments (LogitSpec, LinearSpec, REG_OLS / REG_RIDGE) moved unchanged to
# causal/causal_words.mojo (lane layer-rest, 2026-12-10: a words leaf the meta admission reads)
from causal.causal_words import LogitSpec, LinearSpec


def _admitted(plan: MemberPlan, what: String) raises:
    if plan.family < 0:
        raise Error("RuntimeError: mojolearn.causal: the " + what + " member was not admitted")


@always_inline
def _exported(plan: MemberPlan, mut call: MemberCall, block: Int, count: Int, who: StaticString, noun: StaticString,
              dst: F32P) raises:
    """The `count` float32 words of a fitted member's fitted block `block` copied to `dst` (one EXPORT, one copy). The
    refusal's text is built only when it raises."""
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var w = call.dst
    if w.rows * w.cols != count or not w.dense_host(MEMBER_F32):
        raise Error("RuntimeError: mojolearn.causal: the " + String(who) + " member exported "
                    + String(w.rows * w.cols) + " " + String(noun) + ", expected " + String(count))
    unsafe_memcpy(dest=dst, src=F32P(unsafe_from_address=w.data), count=count)


@always_inline
def _exported_scalar(plan: MemberPlan, mut call: MemberCall, absent: Float64) raises -> Float64:
    """The first float64 word of a fitted member's scalars (one EXPORT), `absent` when it gives none."""
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    if call.dst.given() and call.dst.dtype == MEMBER_F64:
        return F64P(unsafe_from_address=call.dst.data)[unsafe_offset=0]
    return absent


def nuisance_fit_work(plan: MemberPlan, n: Int, d: Int) -> Int:
    """One `logit_fit` or `linear_fit` of the member `plan` on n x d rows, in scalar operations, with its own settings
    (core/member_fit_work.mojo, the one count)."""
    return member_fit_work(plan.family, plan.params, n, d)


def logit_fit(x: F32P, t: F32P, n: Int, d: Int, spec: LogitSpec, coef: F32P, weights: Int = 0, arms: Int = 2) raises -> Int:
    """The LogisticRegression member's fit of the float32 labels t, 0 .. `arms` - 1, on the n x d float32 rows x, with the
    rows' float32 sample weights at `weights` (0: none): coef receives
    d coefficients then the intercept (word d, left as the caller set it when not fitted); of more than two arms the
    multinomial model's, each feature's `arms` coefficients, then the `arms` intercepts. Returns the iterations."""
    return logit_fit_at(MemberMatrix(Int(x), n, d), MemberMatrix(Int(t), n, 1), spec, coef,
                        MemberMatrix(weights, n if weights != 0 else 0, 1), arms)


def logit_fit_at(x: MemberMatrix, t: MemberMatrix, spec: LogitSpec, coef: F32P, weights: MemberMatrix, arms: Int = 2) raises -> Int:
    """`logit_fit` of arrays where they lie: host views, or hand-off slots (the labels then int32); `weights` of no rows: none."""
    var d = x.cols
    _admitted(spec.plan, "LogisticRegression")
    var call = member_new(spec.plan)
    var iterations = 0
    try:
        call.x = x
        call.y = t
        call.classes = arms
        member_fit_own(spec.plan, call)  # a LogisticRegression given as itself: its fit options and class weights
        if weights.rows > 0:
            call.weights = weights
        _ = member_call(spec.plan.member, MEMBER_OP_FIT, call)
        var words = (d + (1 if spec.intercept else 0)) * propensity_rows(arms)
        _exported(spec.plan, call, MEMBER_BLOCK_FAMILY, words, "LogisticRegression", "weights", coef)
        iterations = Int(_exported_scalar(spec.plan, call, 0.0))
    finally:
        member_free(spec.plan, call)
    return iterations


@always_inline
def propensity_rows(arms: Int) -> Int:
    """The linear decisions of a propensity model of `arms` treatments: one for two, else one an arm."""
    return 1 if arms == 2 else arms


def logit_scores(x: F32P, coef: F32P, n: Int, d: Int, intercept: Bool, arms: Int, dst: F32P):
    """The propensity model's float32 decisions of each of the n rows, `propensity_rows(arms)` a row."""
    if n <= 0:
        return
    var tasks = host_predict_task_count_work(n, 2 * n * d * propensity_rows(arms))
    if arms == 2:
        host_qn_decision_into(x, coef, dst, n, d, intercept, tasks)
    else:
        host_qn_decision_multi_into(x, coef, dst, n, d, arms, intercept, tasks)


def logit_proba(x: F32P, coef: F32P, n: Int, d: Int, intercept: Bool, dst: F64P):
    """P(T = 1 | x) of each of the n rows (float64), LogisticRegression.predict_proba's second column."""
    if n <= 0:
        return
    var z = List[Float32](length=n, fill=0.0)
    var tasks = host_predict_task_count_work(n, 2 * n * d)
    host_qn_decision_into(x, coef, ptr32(z), n, d, intercept, tasks)
    var zp = ptr32(z)
    var dw_ = w64(Int(dst))
    var units = tasks_for(n, 20 * n)
    var chunk = host_predict_chunk(n, units)

    def pick(unit: Int) {imm chunk, imm n, imm zp, imm dw_}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            # causal/bodies.mojo proba_word: host_qn_sigmoid_into's 1 / (1 + exp(-z)), word for word, the body the
            # device column (causal/device.mojo k_proba) runs after the linear family's device decision
            dw_[unsafe_offset=i] = proba_word(zp[unsafe_offset=i])

    host_parallelize(pick, units)
    _ = len(z)


def linear_fit(x: F32P, y: F32P, n: Int, d: Int, spec: LinearSpec, coef: F32P, weights: Int = 0) raises:
    """The LinearRegression or Ridge member's fit of the float32 target y on the n x d float32 rows x, with the rows'
    float32 sample weights at `weights` (0: none): coef
    receives d coefficients then the intercept (word d; 0 when not fitted)."""
    linear_fit_at(MemberMatrix(Int(x), n, d), MemberMatrix(Int(y), n, 1), spec, coef,
                  MemberMatrix(weights, n if weights != 0 else 0, 1))


def linear_fit_at(x: MemberMatrix, y: MemberMatrix, spec: LinearSpec, coef: F32P, weights: MemberMatrix) raises:
    """`linear_fit` of arrays where they lie: host views, or hand-off slots; `weights` of no rows: none."""
    var d = x.cols
    _admitted(spec.plan, "LinearRegression / Ridge")
    var call = member_new(spec.plan)
    try:
        call.x = x
        call.y = y
        if weights.rows > 0:
            call.weights = weights
        _ = member_call(spec.plan.member, MEMBER_OP_FIT, call)
        _exported(spec.plan, call, MEMBER_BLOCK_COEF, d, "linear", "coefficients", coef)
        coef[unsafe_offset=d] = Float32(0.0)
        if spec.intercept:
            coef[unsafe_offset=d] = Float32(_exported_scalar(spec.plan, call, 0.0))
    finally:
        member_free(spec.plan, call)


def linear_predict(x: F32P, coef: F32P, n: Int, d: Int, dst: F64P):
    """The linear model's prediction of each of the n rows (the float32 decision, widened to float64)."""
    if n <= 0:
        return
    var z = List[Float32](length=n, fill=0.0)
    var tasks = host_predict_task_count_work(n, 2 * n * d)
    host_qn_decision_into(x, coef, ptr32(z), n, d, True, tasks)
    var zp = ptr32(z)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def widen(unit: Int) {imm chunk, imm n, imm zp, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dst[unsafe_offset=i] = Float64(zp[unsafe_offset=i])

    host_parallelize(widen, units)
    _ = len(z)
