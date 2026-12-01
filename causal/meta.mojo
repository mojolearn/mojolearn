# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The S-, T- and X-learner of heterogeneous treatment effects (lane nf-causal, 2026-12-01): econml's SLearner,
TLearner and XLearner (Kunzel, Sekhon, Bickel and Yu 2019, PNAS 116(10)) over the tree's regressors.

Every model is a LinearRegression or a Ridge (causal/nuisance.mojo `linear_fit`); the X-learner's propensity is the
tree's LogisticRegression. A fitted learner is its coefficient words: one row of (features, intercept) per model.

  S  one model of Y on [X, T]: rows = 1, width d + 2. effect(x) = f(x, 1) - f(x, 0), which for a linear model is
     the coefficient of T (the float32 word widened, the same for every row).
  T  mu0 on the control rows, mu1 on the treated rows (two fits, the tasks of one host split): rows 0 and 1, width
     d + 1. effect(x) = mu1(x) - mu0(x).
  X  stage 1: mu0, mu1 and the propensity g (three fits, one host split). Stage 2: on the treated rows
     D1 = Y - mu0(X), on the control rows D0 = mu1(X) - Y; tau1 fitted on (X1, D1) and tau0 on (X0, D0) (two fits,
     one host split). Rows mu0, mu1, tau0, tau1, g, width d + 1. effect(x) = g(x) tau0(x) + (1 - g(x)) tau1(x)
     (econml's combination: the propensity weights the control-arm CATE model), products pinned.

Predictions are float32 decisions widened to float64 (causal/nuisance.mojo); the effect's arithmetic is float64. The
mean effect (`ate`) is the fixed fold of causal/common.mojo.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from causal.common import (
    F32P, F64P, mul, tasks_for, ptr32, ptr64, ptri, gather_rows_f32, gather_f64, rows_where, to_f32, hstack_f32,
)
from causal.nuisance import LogitSpec, LinearSpec, linear_fit, linear_predict, logit_fit, logit_proba

comptime META_S = 0
comptime META_T = 1
comptime META_X = 2

#: The coefficient rows of a fitted X-learner.
comptime XL_MU0 = 0
comptime XL_MU1 = 1
comptime XL_TAU0 = 2
comptime XL_TAU1 = 3
comptime XL_G = 4


def meta_rows(kind: Int) -> Int:
    if kind == META_S:
        return 1
    if kind == META_T:
        return 2
    return 5


def meta_width(kind: Int, d: Int) -> Int:
    return d + 2 if kind == META_S else d + 1


def _fit_arm(x: F32P, d: Int, yv: F64P, rows: List[Int], spec: LinearSpec, coef: F32P) raises:
    """A linear model of the targets yv[rows] on x[rows]."""
    var m = len(rows)
    var xa = List[Float32](length=m * d, fill=0.0)
    gather_rows_f32(x, d, rows, ptr32(xa))
    var ya64 = List[Float64](length=m, fill=0.0)
    gather_f64(yv, rows, ptr64(ya64))
    var ya = List[Float32](length=m, fill=0.0)
    to_f32(ptr64(ya64), m, ptr32(ya))
    linear_fit(ptr32(xa), ptr32(ya), m, d, spec, coef)
    _ = len(xa)
    _ = len(ya64)
    _ = len(ya)


def _raise_first(failures: List[String]) raises:
    for u in range(len(failures)):  # small-loop(one failure word per unit)
        if failures[u].byte_length() > 0:
            raise Error(failures[u])


def meta_fit(kind: Int, x: F32P, d: Int, y: F64P, t: F64P, n: Int, spec0: LinearSpec, spec1: LinearSpec,
             cate0: LinearSpec, cate1: LinearSpec, logit: LogitSpec) raises -> List[Float32]:
    """The learner's coefficient words (module docstring): meta_rows(kind) rows of meta_width(kind, d) words."""
    var width = meta_width(kind, d)
    var coefs = List[Float32](length=meta_rows(kind) * width, fill=0.0)
    var cfp = ptr32(coefs)
    if kind == META_S:
        var t32 = List[Float32](length=n, fill=0.0)
        to_f32(t, n, ptr32(t32))
        var design = List[Float32](length=n * (d + 1), fill=0.0)
        hstack_f32(x, d, ptr32(t32), 1, n, ptr32(design))
        var y32 = List[Float32](length=n, fill=0.0)
        to_f32(y, n, ptr32(y32))
        linear_fit(ptr32(design), ptr32(y32), n, d + 1, spec0, cfp)
        _ = len(t32)
        _ = len(design)
        _ = len(y32)
        return coefs^
    var r0 = rows_where(t, n, 0.0)
    var r1 = rows_where(t, n, 1.0)
    var stage1 = 2 if kind == META_T else 3
    var failures = List[String](length=stage1, fill=String(""))
    var fail = failures.unsafe_ptr()
    var r0v = r0.copy()
    var r1v = r1.copy()

    def first(u: Int) {imm x, imm d, imm y, imm t, imm n, imm r0v, imm r1v, imm spec0, imm spec1, imm logit, imm cfp,
                       imm width, imm fail}:
        try:
            if u == 0:
                _fit_arm(x, d, y, r0v, spec0, cfp + XL_MU0 * width)
            elif u == 1:
                _fit_arm(x, d, y, r1v, spec1, cfp + XL_MU1 * width)
            else:
                var t32 = List[Float32](length=n, fill=0.0)
                to_f32(t, n, ptr32(t32))
                _ = logit_fit(x, ptr32(t32), n, d, logit, cfp + XL_G * width)
                _ = len(t32)
        except problem:
            fail[u] = String(problem)

    host_parallelize(first, stage1)
    _raise_first(failures)
    if kind == META_T:
        return coefs^
    # stage 2: the imputed effects of each arm, then tau0 and tau1
    var mu0 = List[Float64](length=n, fill=0.0)
    var mu1 = List[Float64](length=n, fill=0.0)
    linear_predict(x, cfp + XL_MU0 * width, n, d, ptr64(mu0))
    linear_predict(x, cfp + XL_MU1 * width, n, d, ptr64(mu1))
    var imputed = List[Float64](length=n, fill=0.0)
    var ip = ptr64(imputed)
    var m0p = ptr64(mu0)
    var m1p = ptr64(mu1)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def impute(unit: Int) {imm chunk, imm n, imm y, imm t, imm m0p, imm m1p, imm ip}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            ip[i] = y[i] - m0p[i] if t[i] == 1.0 else m1p[i] - y[i]

    host_parallelize(impute, units)
    var failures2 = List[String](length=2, fill=String(""))
    var fail2 = failures2.unsafe_ptr()

    def second(u: Int) {imm x, imm d, imm ip, imm r0v, imm r1v, imm cate0, imm cate1, imm cfp, imm width, imm fail2}:
        try:
            if u == 0:
                _fit_arm(x, d, ip, r0v, cate0, cfp + XL_TAU0 * width)
            else:
                _fit_arm(x, d, ip, r1v, cate1, cfp + XL_TAU1 * width)
        except problem:
            fail2[u] = String(problem)

    host_parallelize(second, 2)
    _raise_first(failures2)
    _ = len(mu0)
    _ = len(mu1)
    _ = len(imputed)
    _ = len(r0)
    _ = len(r1)
    return coefs^


def meta_effect(kind: Int, coefs: F32P, x: F32P, d: Int, n: Int, dst: F64P):
    """The learner's effect of each of the n rows (module docstring)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    if kind == META_S:
        var w = Float64(coefs[d])  # the coefficient of T (the design is [X, T])

        def fill(unit: Int) {imm chunk, imm n, imm dst, imm w}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                dst[i] = w

        host_parallelize(fill, units)
        return
    var width = d + 1
    var a = List[Float64](length=n, fill=0.0)
    var b = List[Float64](length=n, fill=0.0)
    var ap = ptr64(a)
    var bp = ptr64(b)
    if kind == META_T:
        linear_predict(x, coefs + XL_MU1 * width, n, d, ap)
        linear_predict(x, coefs + XL_MU0 * width, n, d, bp)

        def diff(unit: Int) {imm chunk, imm n, imm ap, imm bp, imm dst}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                dst[i] = ap[i] - bp[i]

        host_parallelize(diff, units)
    else:
        var g = List[Float64](length=n, fill=0.0)
        var gp = ptr64(g)
        linear_predict(x, coefs + XL_TAU0 * width, n, d, ap)
        linear_predict(x, coefs + XL_TAU1 * width, n, d, bp)
        logit_proba(x, coefs + XL_G * width, n, d, True, gp)

        def blend(unit: Int) {imm chunk, imm n, imm ap, imm bp, imm gp, imm dst}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                dst[i] = mul(gp[i], ap[i]) + mul(1.0 - gp[i], bp[i])

        host_parallelize(blend, units)
        _ = len(g)
    _ = len(a)
    _ = len(b)
