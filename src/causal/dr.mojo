# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The augmented inverse probability weighting (doubly robust) estimator with cross-fitting (lane nf-causal,
2026-12-01): econml's DRLearner with linear nuisance and final models.

CROSS-FITTING. The rows are split into k folds (causal/folds.mojo THE FOLDS: stratified by treatment, the order from
the counter-based stream under `random_state`). For each fold f, three nuisance models are fitted on the rows outside
f and predict the rows of f: the propensity e (the tree's LogisticRegression, causal/nuisance.mojo), the control
outcome mu0 (LinearRegression or Ridge on the control rows outside f) and the treated outcome mu1 (the same on the
treated rows outside f). econml fits one outcome model on (X, W, T); the two-model form here is the standard AIPW
nuisance (Chernozhukov et al. 2018, The Econometrics Journal 21(1), section 5.1) and is stated in the docstring.
The 3 k fits are the linear family's MEMBERS (causal/nuisance.mojo) on the call's column (the GPU image's solvers on
a device call), independent units (the tasks of one host split when the members allow it); each fold's predictions
are written to that fold's own rows. THE DEVICE COLUMN (lane cov-nf-c-gpu-causal): causal/device_dr.mojo predicts every
fold's rows with the linear family's device decision and runs the pseudo-outcome, the folds and the errors from the
bodies of causal/bodies.mojo that `dr_post` runs on the host.

THE ESTIMATE. e is clipped to [min_propensity, 1 - min_propensity] (THE CLIP RULE of causal/propensity.mojo). With
the out-of-fold nuisances, the pseudo-outcome is
    phi = mu1 - mu0 + T (Y - mu1) / e - (1 - T) (Y - mu0) / (1 - e),
the ATE is mean(phi) and its standard error sqrt(sum (phi - ATE)^2 / (n (n - 1))). The ATT is
    sum [T (Y - mu0) - (1 - T) e / (1 - e) (Y - mu0)] / n1,
with psi = (n / n1) (a - ATT T) and standard error sqrt(sum psi^2) / n. Every sum is the fixed fold of
causal/common.mojo; every product pinned.

THE FINAL MODEL. With covariates X, the CATE model is the least-squares fit of phi on X (econml's LinearDRLearner
final stage, here LinearRegression through causal/nuisance.mojo `linear_fit`); effect(X) is its prediction.

SAMPLE WEIGHTS (lane w1047; econml's fit(sample_weight=)). Every nuisance fit and the final fit take the rows' weights
as given. With w scaled to sum to n, the ATE is sum(w phi) / n and its error sqrt(sum (w (phi - ATE))^2 / (n (n - 1))),
which is the weighted least-squares intercept and its HC1 error (econml's StatsModelsLinearRegression without X); the
ATT and its error are those above of w a and w T. Unit weights give the unweighted answers. An unweighted fit runs the
statements it ran.

THE ITERATIONS (lane w1061; econml's mc_iters and mc_agg). With mc_iters = M the cross-fitting is made M times, each on folds of
its own seed (causal/folds.mojo `iteration_seed`), and every row's phi and ATT term, with its reported e, mu0 and mu1, are the
mean or the median of the M (causal/bootstrap.mojo `iterations_word`); the estimates and the final model read those. The 3 k M
nuisance fits are independent and are split over the host's cores together. One iteration is the fit without mc_iters.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from causal.common import (
    F32P, F64P, mul, fixed_sum, tasks_for, ptr32, ptr64, ptri, gather_rows_f32, Inference, inference,
    nan_word, copy64, to_f32,
)
from causal.bodies import (
    w64, dr_pseudo_row, dr_estimates, dr_spread_row, dr_spread_weighted_row, dr_weigh_row, dr_errors,
    DRS_PHI, DRS_N1, DRS_A, DRS_SQ, DRS_SQ2, DRS_ATE,
    DRS_ATT, DRS_ATE_SE, DRS_ATT_SE, DRS_COUNT,
)
from causal.bootstrap import dr_iterations_row
from core.step_words import StepUInt64s
from causal.causal_words import LogitSpec, LinearSpec, REG_OLS
from causal.nuisance import logit_fit, logit_proba, linear_fit, linear_predict, nuisance_fit_work
from causal.propensity import clip_into
from causal.folds import rows_matching


struct DrResult(Movable):
    """The doubly robust fit: the ATE and ATT with their inference, the out-of-fold nuisances, the pseudo-outcome,
    the folds and the final model's coefficients (df then the intercept; empty without covariates)."""
    var ate: Inference
    var att: Inference
    var e: List[Float64]
    var mu0: List[Float64]
    var mu1: List[Float64]
    var phi: List[Float64]
    var final: List[Float32]
    var stats: List[Float64]

    def __init__(out self, n: Int):
        self.ate = inference(0.0, 0.0, 0.05)
        self.att = inference(0.0, 0.0, 0.05)
        self.e = List[Float64](length=n, fill=0.0)
        self.mu0 = List[Float64](length=n, fill=0.0)
        self.mu1 = List[Float64](length=n, fill=0.0)
        self.phi = List[Float64](length=n, fill=0.0)
        self.final = List[Float32]()
        self.stats = List[Float64]()


def _y32(y: F64P, rows: List[Int]) -> List[Float32]:
    """The outcome of the given rows as float32 (the regressors' target words)."""
    var m = len(rows)
    var out = List[Float32](length=m, fill=0.0)
    var op = ptr32(out)
    var rp = ptri(rows)
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def run(unit: Int) {imm chunk, imm m, imm rp, imm y, imm op}:
        for r in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            op[unsafe_offset=r] = Float32(y[unsafe_offset=rp[unsafe_offset=r]])

    host_parallelize(run, units)
    return out^


def _scatter(src: F64P, rows: List[Int], dst: F64P):
    """dst[rows[r]] = src[r] (the rows are distinct)."""
    var m = len(rows)
    var rp = ptri(rows)
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def run(unit: Int) {imm chunk, imm m, imm rp, imm src, imm dst}:
        for r in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            dst[unsafe_offset=rp[unsafe_offset=r]] = src[unsafe_offset=r]

    host_parallelize(run, units)


def _unit_fit(u: Int, k: Int, x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], logit: LogitSpec,
              reg: LinearSpec, coef: F32P, weights: Int) raises:
    """One cross-fitting unit's member fit: unit u = 3 (k r + f) + which, model `which` (0 propensity, 1 control outcome, 2
    treated outcome) on the rows outside fold f of iteration r (whose n folds begin at r n), with their `weights` (n float64 at
    this address; 0: none); its d + 1 words to coef."""
    var which = u % 3
    var arm = -1 if which == 0 else (0 if which == 1 else 1)
    var train = rows_matching(folds, t, n, (u // 3) % k, False, arm, u // (3 * k) * n)
    var m = len(train)
    var wt = List[Float32]()
    if weights != 0:
        wt = _y32(F64P(unsafe_from_address=weights), train)
    var wt_at = Int(wt.unsafe_ptr()) if weights != 0 else 0
    var xt = List[Float32](length=m * d, fill=0.0)
    gather_rows_f32(x, d, train, ptr32(xt))
    if which == 0:
        var tt = List[Float32](length=m, fill=0.0)
        for r in range(m):  # the training rows' 0/1 labels, one word each (inside one task of the outer split)
            tt[r] = Float32(t[unsafe_offset=train[r]])
        _ = logit_fit(ptr32(xt), ptr32(tt), m, d, logit, coef, wt_at)
        _ = len(tt)
    else:
        var yt = _y32(y, train)
        linear_fit(ptr32(xt), ptr32(yt), m, d, reg, coef, wt_at)
        _ = len(yt)
    _ = len(xt)
    _ = len(wt)


def dr_nuisance_fits(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, logit: LogitSpec,
                     reg: LinearSpec, weights: Int = 0, iterations: Int = 1) raises -> List[Float32]:
    """The 3 k member fits of THE CROSS-FITTING (module docstring) of each iteration, whose folds follow each other in
    `folds`: `_unit_fit`'s units, d + 1 words each; `weights` the address of the rows' n float64 sample weights (0: none). The
    fits run where the members' route runs (the GPU image's solver on a device call). Independent units: the tasks
    of one host split when both members are MEMBER_GIL_FREE, else one after another on this thread (a member that
    is not safe on workers)."""
    var units = 3 * k * iterations
    var w = d + 1
    var coefs = List[Float32](length=units * w, fill=0.0)
    var cp = ptr32(coefs)
    if logit.parallel and reg.parallel:
        var failures = List[String](length=units, fill=String(""))
        var fail = failures.unsafe_ptr()
        var folds_view = folds.copy()

        def unit(u: Int) {imm x, imm d, imm y, imm t, imm n, imm folds_view, imm logit, imm reg, imm cp, imm w,
                          imm fail, imm weights, imm k}:
            try:
                _unit_fit(u, k, x, d, y, t, n, folds_view, logit, reg, cp.unsafe_offset(u * w), weights)
            except problem:
                fail[unsafe_offset=u] = String(problem)

        # a fold's three fits on its training rows, all but a k-th of the n; the two outcome fits share them by arm
        var m = n - n // max(k, 1)
        host_parallelize(unit, units, iterations * k * (nuisance_fit_work(logit.plan, m, d) + nuisance_fit_work(reg.plan, m, d)))
        for u in range(units):  # small-loop(one failure word per unit)
            if failures[u].byte_length() > 0:
                raise Error(failures[u])
        _ = len(failures)
    else:
        for u in range(units):  # driver-loop: over the 3 k member fits of each iteration (a member not safe on host workers)
            _unit_fit(u, k, x, d, y, t, n, folds, logit, reg, cp.unsafe_offset(u * w), weights)
    return coefs^


def _unit_predict(which: Int, f: Int, x: F32P, d: Int, t: F64P, n: Int, folds: List[Int], intercept: Bool,
                  coef: F32P, e: F64P, mu0: F64P, mu1: F64P, first: Int):
    """Unit (f, which)'s predictions of the rows of fold f, scattered to their rows (the folds begin at `folds[first]`)."""
    var test = rows_matching(folds, t, n, f, True, -1, first)
    var q = len(test)
    var xq = List[Float32](length=q * d, fill=0.0)
    gather_rows_f32(x, d, test, ptr32(xq))
    var pred = List[Float64](length=q, fill=0.0)
    if which == 0:
        logit_proba(ptr32(xq), coef, q, d, intercept, ptr64(pred))
        _scatter(ptr64(pred), test, e)
    else:
        linear_predict(ptr32(xq), coef, q, d, ptr64(pred))
        if which == 1:  # two calls, never a pointer ternary (AGENTS.md part 6 trap)
            _scatter(ptr64(pred), test, mu0)
        else:
            _scatter(ptr64(pred), test, mu1)
    _ = len(xq)
    _ = len(pred)


def _dr_columns(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, cp: F32P, logit_intercept: Bool,
                min_propensity: Float64, ep: F64P, m0p: F64P, m1p: F64P, cols: F64P, first: Int):
    """One iteration's columns from its 3 k fitted models at `cp` and its folds from `folds[first]` on: the out-of-fold
    nuisances, the clip, and the pseudo-outcome, the ATT terms and T (three vectors of n words at `cols`)."""
    var w = d + 1
    var units = 3 * k
    var folds_view = folds.copy()

    def unit(u: Int) {imm x, imm d, imm t, imm n, imm folds_view, imm logit_intercept, imm cp, imm w, imm ep,
                      imm m0p, imm m1p, imm first}:
        _unit_predict(u % 3, u // 3, x, d, t, n, folds_view, logit_intercept, cp.unsafe_offset(u * w), ep, m0p, m1p, first)

    # every unit tests the n rows' folds; the three models read each row once, copied and multiplied
    host_parallelize(unit, units, units * 4 * n + 3 * n * (10 * d + 32))
    clip_into(ep, n, min_propensity, 1.0 - min_propensity)
    var cw = w64(Int(cols))
    var yw = w64(Int(y))
    var tw = w64(Int(t))
    var ew = w64(Int(ep))
    var m0w = w64(Int(m0p))
    var m1w = w64(Int(m1p))
    var tasks = tasks_for(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def pseudo(unit: Int) {imm chunk, imm n, imm yw, imm tw, imm ew, imm m0w, imm m1w, imm cw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dr_pseudo_row(i, yw, tw, ew, m0w, m1w, n, cw)

    host_parallelize(pseudo, tasks)


def _dr_iterated(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, cp: F32P, logit_intercept: Bool,
                 min_propensity: Float64, iterations: Int, median: Bool, mut r: DrResult, cols: F64P):
    """THE ITERATIONS: each one's six vectors of n words (e, mu0, mu1, phi, the ATT terms, T), then every row's mean or median
    of each into the fit's own (T is the same in all)."""
    var table = List[Float64](length=iterations * 6 * n, fill=0.0)
    var tp = ptr64(table)
    for r_ in range(iterations):  # driver-loop: over the iterations (each one's rows split over the host's cores)
        var at = tp.unsafe_offset(r_ * 6 * n)
        _dr_columns(x, d, y, t, n, folds, k, cp.unsafe_offset(r_ * 3 * k * (d + 1)), logit_intercept, min_propensity, at,
                    at.unsafe_offset(n), at.unsafe_offset(2 * n), at.unsafe_offset(3 * n), r_ * n)
    var tw = StepUInt64s(w64(Int(tp)))
    var e = StepUInt64s(w64(Int(ptr64(r.e))))
    var m0 = StepUInt64s(w64(Int(ptr64(r.mu0))))
    var m1 = StepUInt64s(w64(Int(ptr64(r.mu1))))
    var cw = StepUInt64s(w64(Int(cols)))
    var tasks = tasks_for(n, 40 * n * iterations)
    var chunk = host_predict_chunk(n, tasks)

    def gather(unit: Int) {imm chunk, imm n, imm tw, imm e, imm m0, imm m1, imm cw, imm iterations, imm median}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dr_iterations_row(i, n, tw, iterations, median, e, m0, m1, cw)

    host_parallelize(gather, tasks)
    _ = len(table)


def dr_post(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, coefs: List[Float32],
            logit_intercept: Bool, min_propensity: Float64, mut r: DrResult, weights: Int = 0, iterations: Int = 1,
            median: Bool = False):
    """THE ESTIMATE (module docstring) on the host column from the fitted words: the out-of-fold nuisances, the
    clip, the pseudo-outcome, the ATE and ATT with their errors. Every row step is a body of causal/bodies.mojo,
    which the device column (causal/device_dr.mojo `op_dr`) runs too. `weights`: SAMPLE WEIGHTS (module docstring),
    the address of n float64 words summing to n, 0 none. `iterations`, `median`: THE ITERATIONS."""
    var cp = ptr32(coefs)
    var cols = List[Float64](length=3 * n, fill=0.0)  # phi, the ATT terms, T
    if iterations == 1:
        _dr_columns(x, d, y, t, n, folds, k, cp, logit_intercept, min_propensity, ptr64(r.e), ptr64(r.mu0), ptr64(r.mu1),
                    ptr64(cols), 0)
    else:
        _dr_iterated(x, d, y, t, n, folds, k, cp, logit_intercept, min_propensity, iterations, median, r, ptr64(cols))
    var cw = w64(Int(cols.unsafe_ptr()))
    var tasks = tasks_for(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var st = List[Float64](length=DRS_COUNT, fill=0.0)
    var sw = w64(Int(st.unsafe_ptr()))
    var colp = ptr64(cols)
    var phi_col = colp  # the pseudo-outcomes themselves, an answer
    var weighed = List[Float64](length=3 * n if weights != 0 else 0, fill=0.0)
    var given = w64(weights if weights != 0 else Int(cols.unsafe_ptr()))  # (read by a weighted fit alone)
    if weights != 0:
        var wc = w64(Int(weighed.unsafe_ptr()))

        def weigh(unit: Int) {imm chunk, imm n, imm cw, imm given, imm wc}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                dr_weigh_row(i, cw, given, n, wc)

        host_parallelize(weigh, tasks)
        cw = wc
        colp = ptr64(weighed)
    st[DRS_PHI] = fixed_sum(colp, n)
    st[DRS_N1] = fixed_sum(colp.unsafe_offset(2 * n), n)
    st[DRS_A] = fixed_sum(colp.unsafe_offset(n), n)
    dr_estimates(sw, n)
    var sq = List[Float64](length=2 * n, fill=0.0)
    var qw = w64(Int(sq.unsafe_ptr()))

    def spread(unit: Int) {imm chunk, imm n, imm cw, imm sw, imm qw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dr_spread_row(i, cw, n, sw, qw)

    def spread_weighted(unit: Int) {imm chunk, imm n, imm cw, imm given, imm sw, imm qw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dr_spread_weighted_row(i, cw, given, n, sw, qw)

    if weights != 0:
        host_parallelize(spread_weighted, tasks)
    else:
        host_parallelize(spread, tasks)
    st[DRS_SQ] = fixed_sum(ptr64(sq), n)
    st[DRS_SQ2] = fixed_sum(ptr64(sq).unsafe_offset(n), n)
    dr_errors(sw, n)
    var phip = ptr64(r.phi)
    copy64(phi_col, n, phip)
    r.stats = st.copy()
    _ = len(weighed)
    _ = len(cols)
    _ = len(sq)
    _ = len(st)


def dr_finish(mut r: DrResult, n: Int, alpha: Float64, xf: F32P, df: Int, final: LinearSpec, weights: Int = 0) raises:
    """The inference of the two estimates (from r.stats) and THE FINAL MODEL: the member least-squares fit of the
    pseudo-outcome (rounded once to float32) on X, on the members' column, with the rows' n float32 `weights` (0:
    none)."""
    r.ate = inference(r.stats[DRS_ATE], r.stats[DRS_ATE_SE], alpha)
    r.att = inference(r.stats[DRS_ATT], r.stats[DRS_ATT_SE], alpha)
    if df > 0:
        var phi32 = List[Float32](length=n, fill=0.0)
        to_f32(ptr64(r.phi), n, ptr32(phi32))
        r.final = List[Float32](length=df + 1, fill=0.0)
        linear_fit(xf, ptr32(phi32), n, df, final, ptr32(r.final), weights)
        _ = len(phi32)


def effect_rows(x: F32P, coef: F32P, n: Int, d: Int, dst: F64P):
    """The final model's effect of each of the n rows."""
    linear_predict(x, coef, n, d, dst)
