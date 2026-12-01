# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ADAPTER to the tree's existing fits (lane nf-causal, 2026-12-01): every nuisance model of the causal
family (the propensity model, the outcome regressions, the meta-learners' models, the final CATE model) is one of
these calls. Nothing here re-derives a fit: the solvers are the ones LogisticRegression, LinearRegression and Ridge
run on the CPU column, called natively (compiled into this family's host binding, no Python between them).

    logistic   glm/estimators_host_impl.mojo `qn_fit_host_run` (glm/host/qn_oracle.mojo `host_qn_fit`): cuML's
               quasi-Newton solver, the L-BFGS arm, loss QN_LOSS_LOGISTIC, the penalty normalized by n (so the
               minimizer is scikit-learn's LogisticRegression(C)), l2 = 1 / C (0 for penalty=None), history 5,
               50 line-search steps, gradient tolerance `tol`, change tolerance `tol * 0.01`: the arguments
               python/mojolearn/linear_model.py LogisticRegression passes for a two-class fit.
               Its probabilities: core/classical_host_predict.mojo `host_qn_decision_into` (the pinned decision)
               then float64 `1 / (1 + exp(-z))` (causal/bodies.mojo `proba_word`, `host_qn_sigmoid_into`'s
               expression word for word), the predict_proba bodies of that class. The device column runs the
               linear family's device decision (glm/qn_infer.mojo `qn_scores_resident`) and the same `proba_word`.
    linear     glm/host/glm_oracle.mojo `host_ols_fit` (LinearRegression's least squares, eigen route, minimum norm
               when wide) or `host_ridge_fit` (Ridge's eigen route): both fit without an intercept, so with
               `fit_intercept` the columns and the target are centred first (float64 means in the fixed fold of
               causal/common.mojo, the centred words rounded once to float32) and the intercept is
               mean(y) - sum_j mean(x_j) w_j (float64, features ascending, products pinned), rounded to float32:
               scikit-learn's construction. Predictions are `host_qn_decision_into` (the same pinned gemv and bias
               epilogue) with the intercept stored in word d of the coefficient vector.

STATE: none. The fits keep no global, table or cache, so compiling them into this binary beside the estimators host
binding (a second copy of the same functions) shares nothing between the two images. The fits run serially inside
(no host split), so the family runs independent fits (folds, arms, stages) as tasks of one host split.
"""
from core.classical_host_predict import host_qn_decision_into
from core.host_predict_threads import host_predict_task_count, host_predict_chunk
from core.host_parallel import host_parallelize
from glm.estimators_host_impl import qn_fit_host_run
from glm.host.glm_oracle import host_ols_fit, host_ridge_fit
from glm.host.qn_oracle import QN_LOSS_LOGISTIC
from causal.common import F32P, F64P, CAUSAL_CHUNK, chunks_of, tasks_for, ptr32, ptr64, mul
from causal.bodies import w64, proba_word

#: The regressor kinds of `LinearSpec.kind`.
comptime REG_OLS = 0
comptime REG_RIDGE = 1

#: LogisticRegression's fixed solver arguments (python/mojolearn/linear_model.py: history 5, 50 line-search steps).
comptime LOGIT_MEMORY = 5
comptime LOGIT_LINESEARCH = 50


@fieldwise_init
struct LogitSpec(Copyable, Movable):
    """A LogisticRegression's fit arguments: l2 = 1 / C (0 for penalty=None), tol, max_iter, fit_intercept."""
    var l2: Float64
    var tol: Float64
    var max_iter: Int
    var intercept: Bool


@fieldwise_init
struct LinearSpec(Copyable, Movable):
    """A LinearRegression (kind REG_OLS) or Ridge (kind REG_RIDGE, `alpha`) and its fit_intercept."""
    var kind: Int
    var alpha: Float64
    var intercept: Bool


def logit_fit(x: F32P, t: F32P, n: Int, d: Int, spec: LogitSpec, coef: F32P) raises -> Int:
    """The tree's LogisticRegression fit of the 0/1 float32 labels t on the n x d float32 rows x: coef receives d
    coefficients then the intercept (word d, left as the caller set it when not fitted). Returns the iterations."""
    var info = List[Float32](length=2, fill=0.0)
    var iterations = qn_fit_host_run(Int(x), Int(t), coef, ptr32(info), n, d, 2, 0.0, spec.l2, spec.tol,
                                     spec.tol * 0.01, spec.max_iter, LOGIT_LINESEARCH, LOGIT_MEMORY, spec.intercept,
                                     True, False, QN_LOSS_LOGISTIC, 0, 0.0)
    _ = len(info)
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


def col_means(x: F32P, n: Int, d: Int) -> List[Float64]:
    """The float64 mean of each of the d columns: per-chunk column sums (chunks of CAUSAL_CHUNK rows, rows
    ascending), then the chunk sums folded in chunk order, divided by n."""
    var chunks = chunks_of(n)
    var parts = List[Float64](length=chunks * d, fill=0.0)
    var pp = ptr64(parts)
    var units = tasks_for(chunks, n * d)
    var per = host_predict_chunk(chunks, units)

    def fold(unit: Int) {imm x, imm pp, imm n, imm d, imm per, imm chunks}:
        for c in range(unit * per, min(chunks, (unit + 1) * per)):  # this task's chunks
            for i in range(c * CAUSAL_CHUNK, min(n, (c + 1) * CAUSAL_CHUNK)):  # the chunk's rows, ascending
                for j in range(d):  # the row's columns
                    pp[c * d + j] = pp[c * d + j] + Float64(x[i * d + j])

    host_parallelize(fold, units)
    var means = List[Float64](length=d, fill=0.0)
    for j in range(d):  # driver-loop: over the columns (the chunk totals of each, in chunk order)
        var acc = Float64(0.0)
        for c in range(chunks):  # small-loop(the chunk totals)
            acc += parts[c * d + j]
        means[j] = acc / Float64(n)
    _ = len(parts)
    return means^


def linear_fit(x: F32P, y: F32P, n: Int, d: Int, spec: LinearSpec, coef: F32P) raises:
    """The tree's LinearRegression or Ridge fit of the float32 target y on the n x d float32 rows x: coef receives
    d coefficients then the intercept (word d; 0 when not fitted)."""
    var xc = List[Float32](length=n * d, fill=0.0)
    var yc = List[Float32](length=n, fill=0.0)
    var xbar = List[Float64](length=d, fill=0.0)
    var ybar = Float64(0.0)
    if spec.intercept:
        xbar = col_means(x, n, d)
        var ym = col_means(y, n, 1)
        ybar = ym[0]
    var xcp = ptr32(xc)
    var ycp = ptr32(yc)
    var xbp = ptr64(xbar)
    var units = tasks_for(n, n * d)
    var chunk = host_predict_chunk(n, units)

    def centre(unit: Int) {imm chunk, imm n, imm d, imm x, imm y, imm xcp, imm ycp, imm xbp, imm ybar}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            for j in range(d):  # the row's columns
                xcp[i * d + j] = Float32(Float64(x[i * d + j]) - xbp[j])
            ycp[i] = Float32(Float64(y[i]) - ybar)

    host_parallelize(centre, units)
    var w = List[Float32]()
    if spec.kind == REG_RIDGE:
        w = host_ridge_fit(xc, yc, n, d, Float32(spec.alpha))
    else:
        w = host_ols_fit(xc, yc, n, d)
    var b = ybar
    for j in range(d):  # small-loop(the features, ascending: the intercept's sum)
        coef[j] = w[j]
        b = b - mul(xbar[j], Float64(w[j]))
    coef[d] = Float32(b) if spec.intercept else Float32(0.0)
    _ = len(xc)
    _ = len(yc)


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
