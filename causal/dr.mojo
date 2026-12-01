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
The 3 k fits are independent: they run as the tasks of one host split (each fit is serial inside), and each fold's
predictions are written to that fold's own rows.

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
    nan_word,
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

    def __init__(out self, n: Int):
        self.ate = inference(0.0, 0.0, 0.05)
        self.att = inference(0.0, 0.0, 0.05)
        self.e = List[Float64](length=n, fill=0.0)
        self.mu0 = List[Float64](length=n, fill=0.0)
        self.mu1 = List[Float64](length=n, fill=0.0)
        self.phi = List[Float64](length=n, fill=0.0)
        self.final = List[Float32]()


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


def _nuisance_unit(which: Int, f: Int, x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int],
                   logit: LogitSpec, reg: LinearSpec, e: F64P, mu0: F64P, mu1: F64P) raises:
    """One cross-fitting unit: model `which` (0 propensity, 1 control outcome, 2 treated outcome) fitted on the rows
    outside fold f and predicting the rows of fold f."""
    var arm = -1 if which == 0 else (0 if which == 1 else 1)
    var train = rows_matching(folds, t, n, f, False, arm)
    var test = rows_matching(folds, t, n, f, True, -1)
    var m = len(train)
    var q = len(test)
    var xt = List[Float32](length=m * d, fill=0.0)
    gather_rows_f32(x, d, train, ptr32(xt))
    var xq = List[Float32](length=q * d, fill=0.0)
    gather_rows_f32(x, d, test, ptr32(xq))
    var coef = List[Float32](length=d + 1, fill=0.0)
    var pred = List[Float64](length=q, fill=0.0)
    if which == 0:
        var tt = List[Float32](length=m, fill=0.0)
        for r in range(m):  # the training rows' 0/1 labels, one word each (this runs inside one task of the outer split)
            tt[r] = Float32(t[train[r]])
        _ = logit_fit(ptr32(xt), ptr32(tt), m, d, logit, ptr32(coef))
        logit_proba(ptr32(xq), ptr32(coef), q, d, logit.intercept, ptr64(pred))
        _scatter(ptr64(pred), test, e)
        _ = len(tt)
    else:
        var yt = _y32(y, train)
        linear_fit(ptr32(xt), ptr32(yt), m, d, reg, ptr32(coef))
        linear_predict(ptr32(xq), ptr32(coef), q, d, ptr64(pred))
        if which == 1:  # two calls, never a pointer ternary (AGENTS.md part 6 trap)
            _scatter(ptr64(pred), test, mu0)
        else:
            _scatter(ptr64(pred), test, mu1)
        _ = len(yt)
    _ = len(xt)
    _ = len(xq)
    _ = len(coef)
    _ = len(pred)


def dr_fit(x: F32P, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int, logit: LogitSpec,
           reg: LinearSpec, min_propensity: Float64, xf: F32P, df: Int, alpha: Float64) raises -> DrResult:
    """The cross-fitted AIPW estimate (module docstring): x holds the n x d nuisance covariates, xf the n x df
    covariates of the final model (df = 0: no final model)."""
    var r = DrResult(n)
    var ep = ptr64(r.e)
    var m0p = ptr64(r.mu0)
    var m1p = ptr64(r.mu1)
    var units = 3 * k
    var failures = List[String](length=units, fill=String(""))
    var fail = failures.unsafe_ptr()
    var folds_view = folds.copy()

    def unit(u: Int) {imm x, imm d, imm y, imm t, imm n, imm folds_view, imm logit, imm reg, imm ep, imm m0p,
                      imm m1p, imm fail}:
        try:
            _nuisance_unit(u % 3, u // 3, x, d, y, t, n, folds_view, logit, reg, ep, m0p, m1p)
        except problem:
            fail[u] = String(problem)

    host_parallelize(unit, units)
    for u in range(units):  # small-loop(one failure word per unit)
        if failures[u].byte_length() > 0:
            raise Error(failures[u])
    clip_into(ep, n, min_propensity, 1.0 - min_propensity)
    var phip = ptr64(r.phi)
    var att_terms = List[Float64](length=n, fill=0.0)
    var ap = ptr64(att_terms)
    var tt = List[Float64](length=n, fill=0.0)
    var ttp = ptr64(tt)
    var tasks = tasks_for(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def pseudo(unit: Int) {imm chunk, imm n, imm y, imm t, imm ep, imm m0p, imm m1p, imm phip, imm ap, imm ttp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var ei = ep[i]
            var base = m1p[i] - m0p[i]
            var r0 = y[i] - m0p[i]
            if t[i] == 1.0:
                phip[i] = base + (y[i] - m1p[i]) / ei
                ap[i] = r0
                ttp[i] = 1.0
            else:
                phip[i] = base - r0 / (1.0 - ei)
                ap[i] = -mul(ei / (1.0 - ei), r0)

    host_parallelize(pseudo, tasks)
    var nf = Float64(n)
    var ate = fixed_sum(phip, n) / nf
    var n1 = fixed_sum(ttp, n)
    var att = fixed_sum(ap, n) / n1
    var sq = List[Float64](length=n, fill=0.0)
    var sq2 = List[Float64](length=n, fill=0.0)
    var sqp = ptr64(sq)
    var sq2p = ptr64(sq2)

    def spread(unit: Int) {imm chunk, imm n, imm phip, imm ap, imm ttp, imm sqp, imm sq2p, imm ate, imm att,
                           imm nf, imm n1}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var dv = phip[i] - ate
            sqp[i] = mul(dv, dv)
            var psi = mul(nf / n1, ap[i] - mul(att, ttp[i]))
            sq2p[i] = mul(psi, psi)

    host_parallelize(spread, tasks)
    var ate_se = sqrtd(fixed_sum(sqp, n) / Float64(n - 1) / nf)
    var att_se = sqrtd(fixed_sum(sq2p, n)) / nf
    r.ate = inference(ate, ate_se, alpha)
    r.att = inference(att, att_se, alpha)
    if df > 0:
        var phi32 = List[Float32](length=n, fill=0.0)
        var p32 = ptr32(phi32)

        def narrow(unit: Int) {imm chunk, imm n, imm phip, imm p32}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                p32[i] = Float32(phip[i])

        host_parallelize(narrow, tasks)
        r.final = List[Float32](length=df + 1, fill=0.0)
        linear_fit(xf, p32, n, df, LinearSpec(REG_OLS, 0.0, True), ptr32(r.final))
        _ = len(phi32)
    _ = len(failures)
    _ = len(att_terms)
    _ = len(tt)
    _ = len(sq)
    _ = len(sq2)
    return r^


def effect_rows(x: F32P, coef: F32P, n: Int, d: Int, dst: F64P):
    """The final model's effect of each of the n rows."""
    linear_predict(x, coef, n, d, dst)
