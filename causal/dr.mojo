# SPDX-License-Identifier: Apache-2.0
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

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from causal.common import (
    F32P, F64P, mul, sqrtd, fixed_sum, tasks_for, ptr32, ptr64, ptri, gather_rows_f32, Inference, inference,
    nan_word, copy64, to_f32,
)
from causal.bodies import (
    w64, dr_pseudo_row, dr_estimates, dr_spread_row, dr_errors, DRS_PHI, DRS_N1, DRS_A, DRS_SQ, DRS_SQ2, DRS_ATE,
    DRS_ATT, DRS_ATE_SE, DRS_ATT_SE, DRS_COUNT,
)
from causal.nuisance import LogitSpec, LinearSpec, REG_OLS, logit_fit, logit_proba, linear_fit, linear_predict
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
            op[r] = Float32(y[rp[r]])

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
            dst[rp[r]] = src[r]

    host_parallelize(run, units)


def _unit_fit(which: Int, f: Int, x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], logit: LogitSpec,
              reg: LinearSpec, coef: F32P) raises:
    """One cross-fitting unit's member fit: model `which` (0 propensity, 1 control outcome, 2 treated outcome) on
    the rows outside fold f; its d + 1 words to coef."""
    var arm = -1 if which == 0 else (0 if which == 1 else 1)
    var train = rows_matching(folds, t, n, f, False, arm)
    var m = len(train)
    var xt = List[Float32](length=m * d, fill=0.0)
    gather_rows_f32(x, d, train, ptr32(xt))
    if which == 0:
        var tt = List[Float32](length=m, fill=0.0)
        for r in range(m):  # the training rows' 0/1 labels, one word each (inside one task of the outer split)
            tt[r] = Float32(t[train[r]])
        _ = logit_fit(ptr32(xt), ptr32(tt), m, d, logit, coef)
        _ = len(tt)
    else:
        var yt = _y32(y, train)
        linear_fit(ptr32(xt), ptr32(yt), m, d, reg, coef)
        _ = len(yt)
    _ = len(xt)


def dr_nuisance_fits(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, logit: LogitSpec,
                     reg: LinearSpec) raises -> List[Float32]:
    """The 3 k member fits of THE CROSS-FITTING (module docstring), unit u = 3 f + which, d + 1 words each. The
    fits run where the members' route runs (the GPU image's solver on a device call). Independent units: the tasks
    of one host split when both members are MEMBER_GIL_FREE, else one after another on this thread (a member that
    is not safe on workers)."""
    var units = 3 * k
    var w = d + 1
    var coefs = List[Float32](length=units * w, fill=0.0)
    var cp = ptr32(coefs)
    if logit.parallel and reg.parallel:
        var failures = List[String](length=units, fill=String(""))
        var fail = failures.unsafe_ptr()
        var folds_view = folds.copy()

        def unit(u: Int) {imm x, imm d, imm y, imm t, imm n, imm folds_view, imm logit, imm reg, imm cp, imm w,
                          imm fail}:
            try:
                _unit_fit(u % 3, u // 3, x, d, y, t, n, folds_view, logit, reg, cp + u * w)
            except problem:
                fail[u] = String(problem)

        host_parallelize(unit, units)
        for u in range(units):  # small-loop(one failure word per unit)
            if failures[u].byte_length() > 0:
                raise Error(failures[u])
        _ = len(failures)
    else:
        for u in range(units):  # driver-loop: over the 3 k member fits (a member not safe on host workers)
            _unit_fit(u % 3, u // 3, x, d, y, t, n, folds, logit, reg, cp + u * w)
    return coefs^


def _unit_predict(which: Int, f: Int, x: F32P, d: Int, t: F64P, n: Int, folds: List[Int], intercept: Bool,
                  coef: F32P, e: F64P, mu0: F64P, mu1: F64P):
    """Unit (f, which)'s predictions of the rows of fold f, scattered to their rows."""
    var test = rows_matching(folds, t, n, f, True, -1)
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


def dr_post(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, coefs: List[Float32],
            logit_intercept: Bool, min_propensity: Float64, mut r: DrResult):
    """THE ESTIMATE (module docstring) on the host column from the fitted words: the out-of-fold nuisances, the
    clip, the pseudo-outcome, the ATE and ATT with their errors. Every row step is a body of causal/bodies.mojo,
    which the device column (causal/device_dr.mojo `op_dr`) runs too."""
    var ep = ptr64(r.e)
    var m0p = ptr64(r.mu0)
    var m1p = ptr64(r.mu1)
    var w = d + 1
    var cp = ptr32(coefs)
    var units = 3 * k
    var folds_view = folds.copy()

    def unit(u: Int) {imm x, imm d, imm t, imm n, imm folds_view, imm logit_intercept, imm cp, imm w, imm ep,
                      imm m0p, imm m1p}:
        _unit_predict(u % 3, u // 3, x, d, t, n, folds_view, logit_intercept, cp + u * w, ep, m0p, m1p)

    host_parallelize(unit, units)
    clip_into(ep, n, min_propensity, 1.0 - min_propensity)
    var cols = List[Float64](length=3 * n, fill=0.0)  # phi, the ATT terms, T
    var cw = w64(Int(cols.unsafe_ptr()))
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
    var st = List[Float64](length=DRS_COUNT, fill=0.0)
    var sw = w64(Int(st.unsafe_ptr()))
    var colp = ptr64(cols)
    st[DRS_PHI] = fixed_sum(colp, n)
    st[DRS_N1] = fixed_sum(colp + 2 * n, n)
    st[DRS_A] = fixed_sum(colp + n, n)
    dr_estimates(sw, n)
    var sq = List[Float64](length=2 * n, fill=0.0)
    var qw = w64(Int(sq.unsafe_ptr()))

    def spread(unit: Int) {imm chunk, imm n, imm cw, imm sw, imm qw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dr_spread_row(i, cw, n, sw, qw)

    host_parallelize(spread, tasks)
    st[DRS_SQ] = fixed_sum(ptr64(sq), n)
    st[DRS_SQ2] = fixed_sum(ptr64(sq) + n, n)
    dr_errors(sw, n)
    var phip = ptr64(r.phi)
    copy64(colp, n, phip)
    r.stats = st.copy()
    _ = len(cols)
    _ = len(sq)
    _ = len(st)


def dr_finish(mut r: DrResult, n: Int, alpha: Float64, xf: F32P, df: Int, final: LinearSpec) raises:
    """The inference of the two estimates (from r.stats) and THE FINAL MODEL: the member least-squares fit of the
    pseudo-outcome (rounded once to float32) on X, on the members' column."""
    r.ate = inference(r.stats[DRS_ATE], r.stats[DRS_ATE_SE], alpha)
    r.att = inference(r.stats[DRS_ATT], r.stats[DRS_ATT_SE], alpha)
    if df > 0:
        var phi32 = List[Float32](length=n, fill=0.0)
        to_f32(ptr64(r.phi), n, ptr32(phi32))
        r.final = List[Float32](length=df + 1, fill=0.0)
        linear_fit(xf, ptr32(phi32), n, df, final, ptr32(r.final))
        _ = len(phi32)


def dr_fit(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, logit: LogitSpec,
           reg: LinearSpec, min_propensity: Float64, xf: F32P, df: Int, final: LinearSpec,
           alpha: Float64) raises -> DrResult:
    """The cross-fitted AIPW estimate on the host column (module docstring): x holds the n x d nuisance
    covariates, xf the n x df covariates of the final model (df = 0: no final model)."""
    var r = DrResult(n)
    var coefs = dr_nuisance_fits(x, d, y, t, n, folds, k, logit, reg)
    dr_post(x, d, y, t, n, folds, k, coefs, logit.intercept, min_propensity, r)
    dr_finish(r, n, alpha, xf, df, final)
    _ = len(coefs)
    return r^


def effect_rows(x: F32P, coef: F32P, n: Int, d: Int, dst: F64P):
    """The final model's effect of each of the n rows."""
    linear_predict(x, coef, n, d, dst)
