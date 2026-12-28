# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The augmented inverse probability weighting (doubly robust) estimator with cross-fitting (lane nf-causal,
2026-12-01): econml's DRLearner with linear nuisance and final models.

THE ARMS. The treatment has K >= 2 values, coded 0 .. K - 1, arm 0 the control's (causal/causal_member.mojo `_coded`); the K - 1
others are the treatments, each compared with the control. Everything below is one body for any K.

CROSS-FITTING. The rows are split into k folds (causal/folds.mojo THE FOLDS: stratified by treatment, the order from
the counter-based stream under `random_state`). For each fold f, K + 1 nuisance models are fitted on the rows outside
f and predict the rows of f: the propensities p_0 .. p_{K-1} (the tree's LogisticRegression, causal/nuisance.mojo,
multinomial for K > 2) and each arm's outcome mu_a (LinearRegression or Ridge on the arm's rows outside f). econml fits
one outcome model on (X, W, T); the form of one model an arm here is the standard AIPW
nuisance (Chernozhukov et al. 2018, The Econometrics Journal 21(1), section 5.1) and is stated in the docstring.
The (K + 1) k fits are the linear family's MEMBERS (causal/nuisance.mojo) on the call's column (the GPU image's solvers on
a device call), independent units (the tasks of one host split when the members allow it); each fold's predictions
are written to that fold's own rows. THE DEVICE COLUMN (lane cov-nf-c-gpu-causal): causal/device_dr.mojo predicts every
fold's rows with the linear family's device decision and runs the pseudo-outcome, the folds and the errors from the
bodies of causal/bodies.mojo that `dr_post` runs on the host.

THE ESTIMATE. Each p_a is clipped to [min_propensity, 1 - min_propensity] (THE CLIP RULE of causal/propensity.mojo) and not
scaled again, as econml's. With the out-of-fold nuisances, an arm's doubly robust outcome is
    y_a = mu_a + 1(T = a) (Y - mu_a) / p_a,
and THE CONTRASTS are the pseudo-outcomes phi_j = y_j - y_0 of the treatments j. A treatment's ATE is mean(phi_j) and its
standard error sqrt(sum (phi_j - ATE_j)^2 / (n (n - 1))); two treatments' covariance is the same sum of products
(`dr_covariance`), so the effect of one treatment over another has its error too. The ATT of j is
    sum [1(T = j) (Y - mu_0) - 1(T = 0) p_j / p_0 (Y - mu_0)] / n_j,
with psi = (n / n_j) (a - ATT 1(T = j)) and standard error sqrt(sum psi^2) / n. Every sum is the fixed fold of
causal/common.mojo; every product pinned. BITS CHANGE (audit w1061a): phi_j is the difference of two outcomes, where
mu1 - mu0 had the residual's term added.

THE FINAL MODEL. With covariates X, a treatment's CATE model is the least-squares fit of phi_j on X (econml's LinearDRLearner
final stage, one clone a treatment; here LinearRegression through causal/nuisance.mojo `linear_fit`); effect(X) is its
prediction.

SAMPLE WEIGHTS (lane w1047; econml's fit(sample_weight=)). Every nuisance fit and the final fit take the rows' weights
as given. With w scaled to sum to n, the ATE is sum(w phi) / n and its error sqrt(sum (w (phi - ATE))^2 / (n (n - 1))),
which is the weighted least-squares intercept and its HC1 error (econml's StatsModelsLinearRegression without X); the
ATT and its error are those above of w a and w T. Unit weights give the unweighted answers. An unweighted fit runs the
statements it ran.

THE ITERATIONS (lane w1061; econml's mc_iters and mc_agg). With mc_iters = M the cross-fitting is made M times, each on folds of
its own seed (causal/folds.mojo `iteration_seed`), and every row's outcomes y_a, with its propensities, predictions and ATT terms,
are the mean or the median of the M, each by itself (causal/bootstrap.mojo `iterations_word`; econml aggregates the finished
outcomes of the arms, so a median is taken before THE CONTRASTS, not of them); the estimates and the final model read those.
The (K + 1) k M nuisance fits are independent and are split over the host's cores together. One iteration is the fit without
mc_iters.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from std.memory import bitcast
from causal.common import (
    F32P, F64P, f64_at, fixed_sum, tasks_for, ptr32, ptr64, ptri, gather_rows_f32, Inference, inference,
    copy64, to_f32,
)
from causal.bodies import (
    w64, dr_vectors, dr_propensity_row, dr_arms_row, dr_cross_row, dr_estimates, dr_spread_row, dr_spread_weighted_row,
    dr_weigh_row, dr_errors, DRS_PHI, DRS_N1, DRS_A, DRS_SQ, DRS_SQ2, DRS_ATE,
    DRS_ATT, DRS_ATE_SE, DRS_ATT_SE, DRS_COUNT,
)
from causal.bootstrap import dr_combine_row
from core.step_words import StepUInt64s, StepWords
from causal.causal_words import LogitSpec, LinearSpec, REG_OLS
from causal.nuisance import logit_fit, logit_scores, linear_fit, linear_predict, nuisance_fit_work, propensity_rows
from causal.folds import rows_matching


struct DrResult(Movable):
    """The doubly robust fit of `arms` treatments, the control's first: per treatment (K - 1 of them, `treatments`) the ATE and
    ATT with their inference, its propensities, its outcome predictions, its pseudo-outcomes (n words each, one treatment after
    another), its DRS_COUNT statistics and its final model's coefficients (df then the intercept; empty without covariates);
    the control's predictions `mu0`; and `cross`, the folds of the products of two treatments' spreads, the pairs j < k in
    order."""
    var ate: List[Inference]
    var att: List[Inference]
    var treatments: Int
    var e: List[Float64]
    var mu0: List[Float64]
    var mu1: List[Float64]
    var phi: List[Float64]
    var final: List[Float32]
    var stats: List[Float64]
    var cross: List[Float64]

    def __init__(out self, n: Int, arms: Int = 2):
        var t = arms - 1
        self.treatments = t
        self.ate = List[Inference]()
        self.att = List[Inference]()
        self.e = List[Float64](length=t * n, fill=0.0)
        self.mu0 = List[Float64](length=n, fill=0.0)
        self.mu1 = List[Float64](length=t * n, fill=0.0)
        self.phi = List[Float64](length=t * n, fill=0.0)
        self.final = List[Float32]()
        self.stats = List[Float64](length=t * DRS_COUNT, fill=0.0)
        self.cross = List[Float64](length=t * (t - 1) // 2, fill=0.0)


def dr_fold_words(arms: Int, d: Int) -> Int:
    """The float32 words of one fold's fitted models: the propensity's, then each arm's outcome model's d + 1."""
    return (propensity_rows(arms) + arms) * (d + 1)


def dr_model_at(unit: Int, arms: Int, d: Int) -> Int:
    """Where the words of cross-fitting unit `unit` begin (its fold is unit // (arms + 1); the first of a fold is the
    propensity, then the arms)."""
    var which = unit % (arms + 1)
    var row = 0 if which == 0 else propensity_rows(arms) + which - 1
    return unit // (arms + 1) * dr_fold_words(arms, d) + row * (d + 1)


def rows_f32(y: F64P, rows: List[Int]) -> List[Float32]:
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
              reg: LinearSpec, coef: F32P, weights: Int, arms: Int) raises:
    """One cross-fitting unit's member fit: unit u = (arms + 1) (k r + f) + which, model `which` (0 the propensity, 1 + a the
    outcome of arm a) on the rows outside fold f of iteration r (whose n folds begin at r n), with their `weights` (n float64 at
    this address; 0: none); its words to coef."""
    var which = u % (arms + 1)
    var fold = u // (arms + 1)
    var train = rows_matching(folds, t, n, fold % k, False, which - 1, fold // k * n)
    var m = len(train)
    var wt = List[Float32]()
    if weights != 0:
        wt = rows_f32(F64P(unsafe_from_address=weights), train)
    var wt_at = Int(wt.unsafe_ptr()) if weights != 0 else 0
    var xt = List[Float32](length=m * d, fill=0.0)
    gather_rows_f32(x, d, train, ptr32(xt))
    if which == 0:
        var tt = List[Float32](length=m, fill=0.0)
        for r in range(m):  # the training rows' arms, one word each (inside one task of the outer split)
            tt[r] = Float32(t[unsafe_offset=train[r]])
        _ = logit_fit(ptr32(xt), ptr32(tt), m, d, logit, coef, wt_at, arms)
        _ = len(tt)
    else:
        var yt = rows_f32(y, train)
        linear_fit(ptr32(xt), ptr32(yt), m, d, reg, coef, wt_at)
        _ = len(yt)
    _ = len(xt)
    _ = len(wt)


def dr_nuisance_fits(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, logit: LogitSpec,
                     reg: LinearSpec, weights: Int = 0, iterations: Int = 1, arms: Int = 2) raises -> List[Float32]:
    """The (arms + 1) k member fits of THE CROSS-FITTING (module docstring) of each iteration, whose folds follow each other in
    `folds`: `_unit_fit`'s units, their words at `dr_model_at`; `weights` the address of the rows' n float64 sample weights (0:
    none). The fits run where the members' route runs (the GPU image's solver on a device call). Independent units: the tasks
    of one host split when both members are MEMBER_GIL_FREE, else one after another on this thread (a member that
    is not safe on workers)."""
    var units = (arms + 1) * k * iterations
    var coefs = List[Float32](length=k * iterations * dr_fold_words(arms, d), fill=0.0)
    var cp = ptr32(coefs)
    if logit.parallel and reg.parallel:
        var failures = List[String](length=units, fill=String(""))
        var fail = failures.unsafe_ptr()
        var folds_view = folds.copy()

        def unit(u: Int) {imm x, imm d, imm y, imm t, imm n, imm folds_view, imm logit, imm reg, imm cp,
                          imm fail, imm weights, imm k, imm arms}:
            try:
                _unit_fit(u, k, x, d, y, t, n, folds_view, logit, reg, cp.unsafe_offset(dr_model_at(u, arms, d)), weights, arms)
            except problem:
                fail[unsafe_offset=u] = String(problem)

        # a fold's fits on its training rows, all but a k-th of the n; the outcome fits share them by arm
        var m = n - n // max(k, 1)
        host_parallelize(unit, units, iterations * k * (propensity_rows(arms) * nuisance_fit_work(logit.plan, m, d)
                                                         + nuisance_fit_work(reg.plan, m, d)))
        for u in range(units):  # small-loop(one failure word per unit)
            if failures[u].byte_length() > 0:
                raise Error(failures[u])
        _ = len(failures)
    else:
        for u in range(units):  # driver-loop: over the member fits of each iteration (a member not safe on host workers)
            _unit_fit(u, k, x, d, y, t, n, folds, logit, reg, cp.unsafe_offset(dr_model_at(u, arms, d)), weights, arms)
    return coefs^


def _propensities[two: Bool](z: F32P, each: Int, test: List[Int], n: Int, arms: Int, lo: Float64, hi: Float64, table: F64P):
    """The clipped propensities of the rows `test` in THE TABLE from their `each` decisions a row at `z` (`two` arms or more)."""
    var q = len(test)
    var zw = StepWords[DType.float32](z)
    var tw = StepUInt64s(w64(Int(table)))
    var low = bitcast[DType.uint64](lo)
    var high = bitcast[DType.uint64](hi)
    var tasks = tasks_for(q, 40 * q * arms)
    var chunk = host_predict_chunk(q, tasks)

    def rows(unit: Int) {imm chunk, imm q, imm test, imm n, imm arms, imm zw, imm each, imm low, imm high, imm tw}:
        for r in range(unit * chunk, min((unit + 1) * chunk, q)):  # this task's rows
            dr_propensity_row[two](test[r], n, arms, zw, r * each, low, high, tw)

    host_parallelize(rows, tasks)


def _unit_predict(u: Int, x: F32P, d: Int, t: F64P, n: Int, folds: List[Int], intercept: Bool, coef: F32P, lo: Float64,
                  hi: Float64, arms: Int, table: F64P, first: Int):
    """Unit u's predictions (`_unit_fit`'s units) of the rows of its fold, at their rows' places in THE TABLE (causal/bodies.mojo
    `dr_vectors`; the folds begin at `folds[first]`)."""
    var which = u % (arms + 1)
    var test = rows_matching(folds, t, n, u // (arms + 1), True, -1, first)
    var q = len(test)
    var xq = List[Float32](length=q * d, fill=0.0)
    gather_rows_f32(x, d, test, ptr32(xq))
    if which == 0:
        var each = propensity_rows(arms)
        var z = List[Float32](length=q * each, fill=0.0)
        logit_scores(ptr32(xq), coef, q, d, intercept, arms, ptr32(z))
        if arms == 2:
            _propensities[True](ptr32(z), each, test, n, arms, lo, hi, table)
        else:
            _propensities[False](ptr32(z), each, test, n, arms, lo, hi, table)
        _ = len(z)
    else:
        var pred = List[Float64](length=q, fill=0.0)
        linear_predict(ptr32(xq), coef, q, d, ptr64(pred))
        _scatter(ptr64(pred), test, table.unsafe_offset((arms + which - 1) * n))
        _ = len(pred)
    _ = len(xq)


def _dr_table(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, cp: F32P, logit_intercept: Bool,
              min_propensity: Float64, arms: Int, table: F64P, first: Int):
    """One iteration's THE TABLE from its (arms + 1) k fitted models at `cp` and its folds from `folds[first]` on: the clipped
    out-of-fold propensities, the predictions, then the doubly robust outcomes and the ATT terms."""
    var units = (arms + 1) * k
    var folds_view = folds.copy()

    def unit(u: Int) {imm x, imm d, imm t, imm n, imm folds_view, imm logit_intercept, imm cp, imm min_propensity, imm arms,
                      imm table, imm first}:
        _unit_predict(u, x, d, t, n, folds_view, logit_intercept, cp.unsafe_offset(dr_model_at(u, arms, d)), min_propensity,
                      1.0 - min_propensity, arms, table, first)

    # every unit tests the n rows' folds; the models read each row once, copied and multiplied
    host_parallelize(unit, units, units * 4 * n + (arms + 1) * n * (10 * d + 32))
    dr_outcomes(y, t, n, arms, table)


def dr_outcomes(y: F64P, t: F64P, n: Int, arms: Int, table: F64P):
    """One iteration's doubly robust outcomes and ATT terms, from the propensities and predictions that THE TABLE holds."""
    var words = StepUInt64s(w64(Int(table)))
    var yw = StepUInt64s(w64(Int(y)))
    var tw = StepUInt64s(w64(Int(t)))
    var tasks = tasks_for(n, 4 * arms * n)
    var chunk = host_predict_chunk(n, tasks)

    def outcomes(unit: Int) {imm chunk, imm n, imm arms, imm yw, imm tw, imm words}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dr_arms_row(i, n, arms, yw, tw, words)

    host_parallelize(outcomes, tasks)


def _dr_cross(one: F64P, two: F64P, ate_one: Float64, ate_two: Float64, weights: Int, n: Int, scratch: F64P) -> Float64:
    """The fold of two treatments' `dr_cross_row` terms; `one` and `two` their (weighted) pseudo-outcomes."""
    var a = StepUInt64s(w64(Int(one)))
    var b = StepUInt64s(w64(Int(two)))
    var ea = bitcast[DType.uint64](ate_one)
    var eb = bitcast[DType.uint64](ate_two)
    var weighted = weights != 0
    var given = StepUInt64s(w64(weights if weighted else Int(one)))  # (read by a weighted fit alone)
    var into = StepUInt64s(w64(Int(scratch)))
    var tasks = tasks_for(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def term(unit: Int) {imm chunk, imm n, imm a, imm b, imm ea, imm eb, imm given, imm weighted, imm into}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dr_cross_row(i, a, b, ea, eb, given, weighted, into)

    host_parallelize(term, tasks)
    return fixed_sum(scratch, n)


def dr_post(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, coefs: List[Float32],
            logit_intercept: Bool, min_propensity: Float64, mut r: DrResult, weights: Int = 0, iterations: Int = 1,
            median: Bool = False):
    """THE ESTIMATE (module docstring) on the host column from the fitted words: the out-of-fold nuisances, the
    clip, the doubly robust outcomes and their contrasts, each treatment's ATE and ATT with their errors, and the products of
    two treatments' spreads. Every row step is a body of causal/bodies.mojo,
    which the device column (causal/device_dr.mojo `op_dr`) runs too. `weights`: SAMPLE WEIGHTS (module docstring),
    the address of n float64 words summing to n, 0 none. `iterations`, `median`: THE ITERATIONS. `r`: made for the arms."""
    var arms = r.treatments + 1
    var cp = ptr32(coefs)
    var vectors = dr_vectors(arms)
    var table = List[Float64](length=iterations * vectors * n, fill=0.0)
    var tp = ptr64(table)
    for m in range(iterations):  # driver-loop: over the iterations (each one's rows split over the host's cores)
        _dr_table(x, d, y, t, n, folds, k, cp.unsafe_offset(m * k * dr_fold_words(arms, d)), logit_intercept, min_propensity,
                  arms, tp.unsafe_offset(m * vectors * n), m * n)
    dr_from_table(t, n, tp, r, weights, iterations, median)
    _ = len(table)


def dr_from_table(t: F64P, n: Int, tp: F64P, mut r: DrResult, weights: Int, iterations: Int, median: Bool):
    """`dr_post` from each iteration's whole TABLE at `tp` on (`dr_outcomes` made its last vectors)."""
    var arms = r.treatments + 1
    var cols = List[Float64](length=3 * r.treatments * n, fill=0.0)  # each treatment's phi, ATT terms and 1(T = j)
    var tasks = tasks_for(n, 4 * arms * n * (1 if iterations == 1 else 10 * iterations))
    var chunk = host_predict_chunk(n, tasks)
    var words = StepUInt64s(w64(Int(tp)))
    var tw = StepUInt64s(w64(Int(t)))
    var into = StepUInt64s(w64(Int(ptr64(cols))))

    def combine(unit: Int) {imm chunk, imm n, imm arms, imm tw, imm words, imm iterations, imm median, imm into}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dr_combine_row(i, n, arms, tw, words, iterations, median, into)

    host_parallelize(combine, tasks)
    copy64(tp.unsafe_offset(n), r.treatments * n, ptr64(r.e))
    copy64(tp.unsafe_offset(arms * n), n, ptr64(r.mu0))
    copy64(tp.unsafe_offset((arms + 1) * n), r.treatments * n, ptr64(r.mu1))
    var weighed = List[Float64](length=3 * n * r.treatments if weights != 0 else 0, fill=0.0)
    var spread = List[Float64](length=2 * n, fill=0.0)
    var summed = ptr64(cols)
    if weights != 0:
        summed = ptr64(weighed)
    for j in range(r.treatments):  # driver-loop: over the treatments (each one's rows split over the host's cores)
        var own = ptr64(cols).unsafe_offset(3 * n * j)
        copy64(own, n, ptr64(r.phi).unsafe_offset(j * n))
        _dr_statistics(own, summed.unsafe_offset(3 * n * j), weights, n, ptr64(r.stats).unsafe_offset(j * DRS_COUNT),
                       ptr64(spread))
    var at = 0
    for j in range(r.treatments):  # driver-loop: over the pairs of treatments (each one's rows split over the host's cores)
        for l in range(j + 1, r.treatments):  # driver-loop: the later treatment
            r.cross[at] = _dr_cross(summed.unsafe_offset(3 * n * j), summed.unsafe_offset(3 * n * l),
                                    r.stats[j * DRS_COUNT + DRS_ATE], r.stats[l * DRS_COUNT + DRS_ATE], weights, n,
                                    ptr64(spread))
            at += 1
    _ = len(weighed)
    _ = len(cols)
    _ = len(spread)


def _dr_statistics(cols: F64P, summed: F64P, weights: Int, n: Int, stats: F64P, spreads: F64P):
    """One treatment's DRS_COUNT statistics from its three vectors at `cols`: its ATE and ATT and their errors. A fit with
    `weights` writes the vectors times them to `summed`, which is `cols` itself without; `spreads`: 2 n words to work in."""
    var cw = w64(Int(cols))
    var sw = w64(Int(stats))
    var qw = w64(Int(spreads))
    var given = w64(weights if weights != 0 else Int(cols))  # (read by a weighted fit alone)
    var tasks = tasks_for(n, n)
    var chunk = host_predict_chunk(n, tasks)
    if weights != 0:
        var wc = w64(Int(summed))

        def weigh(unit: Int) {imm chunk, imm n, imm cw, imm given, imm wc}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                dr_weigh_row(i, cw, given, n, wc)

        host_parallelize(weigh, tasks)
        cw = wc
    var st = StepWords[DType.float64](stats)
    st.store(DRS_PHI, fixed_sum(summed, n))
    st.store(DRS_N1, fixed_sum(summed.unsafe_offset(2 * n), n))
    st.store(DRS_A, fixed_sum(summed.unsafe_offset(n), n))
    dr_estimates(sw, n)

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
    st.store(DRS_SQ, fixed_sum(spreads, n))
    st.store(DRS_SQ2, fixed_sum(spreads.unsafe_offset(n), n))
    dr_errors(sw, n)


def dr_covariance(r: DrResult, n: Int) -> List[Float64]:
    """The covariances of the treatments' ATEs, one row a treatment: the diagonal the squares of their errors."""
    var t = r.treatments
    var made = List[Float64](length=t * t, fill=0.0)
    var at = 0
    for j in range(t):  # small-loop(the treatments)
        made[j * t + j] = r.stats[j * DRS_COUNT + DRS_SQ] / Float64(n - 1) / Float64(n)
        for l in range(j + 1, t):  # small-loop(the later treatments)
            made[j * t + l] = r.cross[at] / Float64(n - 1) / Float64(n)
            made[l * t + j] = made[j * t + l]
            at += 1
    return made^


def dr_final_fits(x: F32P, n: Int, d: Int, phi: F64P, treatments: Int, spec: LinearSpec, weights: Int) raises -> List[Float32]:
    """THE FINAL MODEL of each treatment, d + 1 words each: the member least-squares fit of its n pseudo-outcomes (rounded once
    to float32) on the n x d rows at `x`, on the members' column, with the rows' n float32 `weights` (0: none). Independent
    fits: over the host's cores when the member allows it."""
    var targets = List[Float32](length=treatments * n, fill=0.0)
    to_f32(phi, treatments * n, ptr32(targets))
    var coefs = List[Float32](length=treatments * (d + 1), fill=0.0)
    var tp = ptr32(targets)
    var cp = ptr32(coefs)
    if treatments == 1 or not spec.parallel:
        for j in range(treatments):  # driver-loop: over the treatments' fits (a member not safe on host workers)
            linear_fit(x, tp.unsafe_offset(j * n), n, d, spec, cp.unsafe_offset(j * (d + 1)), weights)
    else:
        var failures = List[String](length=treatments, fill=String(""))
        var fail = failures.unsafe_ptr()

        def fit(j: Int) {imm x, imm n, imm d, imm tp, imm cp, imm spec, imm weights, imm fail}:
            try:
                linear_fit(x, tp.unsafe_offset(j * n), n, d, spec, cp.unsafe_offset(j * (d + 1)), weights)
            except problem:
                fail[unsafe_offset=j] = String(problem)

        host_parallelize(fit, treatments, treatments * nuisance_fit_work(spec.plan, n, d))
        for j in range(treatments):  # small-loop(one failure word a treatment)
            if failures[j].byte_length() > 0:
                raise Error(failures[j])
    _ = len(targets)
    return coefs^


def dr_finish(mut r: DrResult, n: Int, alpha: Float64, xf: F32P, df: Int, final: LinearSpec, weights: Int = 0) raises:
    """The inference of each treatment's two estimates (from r.stats) and, with covariates, THE FINAL MODEL (`dr_final_fits`)."""
    r.ate.clear()
    r.att.clear()
    for j in range(r.treatments):  # small-loop(the treatments)
        var at = j * DRS_COUNT
        r.ate.append(inference(r.stats[at + DRS_ATE], r.stats[at + DRS_ATE_SE], alpha))
        r.att.append(inference(r.stats[at + DRS_ATT], r.stats[at + DRS_ATT_SE], alpha))
    if df > 0:
        r.final = dr_final_fits(xf, n, df, ptr64(r.phi), r.treatments, final, weights)


def effect_rows(x: F32P, coef: F32P, n: Int, d: Int, dst: F64P):
    """The final model's effect of each of the n rows."""
    linear_predict(x, coef, n, d, dst)
