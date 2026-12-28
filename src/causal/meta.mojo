# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The S-, T- and X-learner of heterogeneous treatment effects (lane nf-causal, 2026-12-01): econml's SLearner,
TLearner and XLearner (Kunzel, Sekhon, Bickel and Yu 2019, PNAS 116(10)) over the tree's regressors.

Every model is a LinearRegression or a Ridge MEMBER (causal/nuisance.mojo `linear_fit`, the linear family's own fit on
the call's column: the GPU image's solver on a device call; the door runs `meta_fit_stage1`, the imputed effects
(`meta_impute` on the host, causal/device_dr.mojo `op_x_impute` on the device) and `meta_fit_stage2`); the X-learner's
propensity is the LogisticRegression
member. BITS CHANGE (host column, lane cov-nf-c-gpu-causal): the members' own fits replace the direct solver calls. A fitted learner is its coefficient words: one row of (features, intercept) per model.

  S  one model of Y on [X, 1(T = 0), 1(T = 1)], econml's features (the control has its column too, so a penalty shrinks both
     arms alike and a model without an intercept gives the control a level of its own): rows = 1, width d + 3.
     effect(x) = f(x, 1) - f(x, 0), which for a linear model is
     the difference of the two columns' coefficients (one float32 word, the same for every row). BITS CHANGE (audit w1061a):
     the design was [X, T].
  T  mu0 on the control rows, mu1 on the treated rows (two fits, the tasks of one host split): rows 0 and 1, width
     d + 1. effect(x) = mu1(x) - mu0(x).
  X  stage 1: mu0, mu1 and the propensity g (three fits, one host split). Stage 2: on the treated rows
     D1 = Y - mu0(X), on the control rows D0 = mu1(X) - Y; tau1 fitted on (X1, D1) and tau0 on (X0, D0) (two fits,
     one host split). Rows mu0, mu1, tau0, tau1, g, width d + 1. effect(x) = g(x) tau0(x) + (1 - g(x)) tau1(x)
     (econml's combination: the propensity weights the control-arm CATE model), products pinned.

THE ARMS (lane w1061). With K values of the treatment, arm 0 the control's:
  S  one model of Y on [X, 1(T = 0), .., 1(T = K - 1)], width d + K + 1; f(x, b) - f(x, a) is the difference of two of those
     coefficients, one float32 word.
  T  one model an arm, rows mu0 .. mu_{K-1}; the effect of b over a is mu_b(x) - mu_a(x).
  X  for each treatment j the five rows above, fitted on the rows of the control and of j alone (mu0 is fitted once); the
     effect of b over a is j = b's effect less j = a's.
`contrast_words` writes the two-arm learner (or, for two treatments of an X-learner, META_X_LESS's two tables) that answers the
effect of b over a (an S-learner's as one row [X's coefficients, the difference, the intercept]), so THE EFFECT has one body for
any K. Only treatment 1 over the control of a two-arm T- or X-learner reads the fitted words as they lie.

Predictions are float32 decisions widened to float64 (causal/nuisance.mojo); the effect's arithmetic is float64. The
mean effect (`ate`) is the fixed fold of causal/common.mojo.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from causal.common import (
    F32P, F64P, mul, tasks_for, ptr32, ptr64, ptri, gather_rows_f32, gather_f64, rows_where, to_f32, hstack_f32,
)
from causal.causal_words import LogitSpec, LinearSpec
from core.step_words import StepWords  # a word by its place: the raw pointer is touched there alone
from causal.nuisance import linear_fit, linear_predict, logit_fit, logit_proba, nuisance_fit_work
from causal.bodies import w64, wf32, x_impute_row, x_blend_word
from core.classical_host_predict import host_qn_decision_into
from core.host_predict_threads import host_predict_task_count_work

comptime META_S = 0
comptime META_T = 1
comptime META_X = 2
#: the effect of one treatment over another by an X-learner of several: two X tables (causal/device_dr.mojo EF_X_LESS)
comptime META_X_LESS = 6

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
    return 5 if kind == META_X else 10


def arms_words(kind: Int, d: Int, arms: Int) -> Int:
    """The float32 words of a learner fitted on `arms` >= 2 values of the treatment (THE ARMS, module docstring)."""
    if kind == META_S:
        return d + arms + 1
    return (arms if kind == META_T else 5 * (arms - 1)) * (d + 1)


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


def meta_fit_stage1(kind: Int, x: F32P, d: Int, y: F64P, t: F64P, n: Int, spec0: LinearSpec, spec1: LinearSpec,
                    logit: LogitSpec, coefs: F32P, control_fitted: Bool = False) raises:
    """The first stage's member fits of a T- or an X-learner's two arms into its coefficient rows: T mu0 and mu1; X mu0, mu1
    and g. Independent fits: the tasks of one host split when the members are MEMBER_GIL_FREE, else in turn.
    `control_fitted`: mu0's row is there already."""
    var width = meta_width(kind, d)
    var r0 = rows_where(t, n, 0.0)
    var r1 = rows_where(t, n, 1.0)
    var stage1 = 2 if kind == META_T else 3
    var failures = List[String](length=stage1, fill=String(""))
    var fail = failures.unsafe_ptr()
    var r0v = r0.copy()
    var r1v = r1.copy()

    def first(u: Int) {imm x, imm d, imm y, imm t, imm n, imm r0v, imm r1v, imm spec0, imm spec1, imm logit, imm coefs,
                       imm width, imm fail, imm control_fitted}:
        try:
            if u == 0:
                if not control_fitted:
                    _fit_arm(x, d, y, r0v, spec0, coefs.unsafe_offset(XL_MU0 * width))
            elif u == 1:
                _fit_arm(x, d, y, r1v, spec1, coefs.unsafe_offset(XL_MU1 * width))
            else:
                var t32 = List[Float32](length=n, fill=0.0)
                to_f32(t, n, ptr32(t32))
                _ = logit_fit(x, ptr32(t32), n, d, logit, coefs.unsafe_offset(XL_G * width))
                _ = len(t32)
        except problem:
            fail[unsafe_offset=u] = String(problem)

    if spec0.parallel and spec1.parallel and (stage1 == 2 or logit.parallel):
        # (the two arms hold the n rows between them)
        var work = nuisance_fit_work(spec0.plan, n, d) + (nuisance_fit_work(logit.plan, n, d) if stage1 == 3 else 0)
        host_parallelize(first, stage1, work)
    else:
        for u in range(stage1):  # driver-loop: over the stage's member fits (members not safe on host workers)
            first(u)
    _raise_first(failures)
    _ = len(r0)
    _ = len(r1)


def arms_design(x: F32P, d: Int, codes: F64P, n: Int, arms: Int) -> List[Float32]:
    """An S-learner's features: each row's X, then 1(T = 0), .., 1(T = K - 1) of its arm `codes`: n x (d + arms)."""
    var dummies = List[Float32](length=n * arms, fill=0.0)
    var marks = StepWords[DType.float32](ptr32(dummies))
    var given = StepWords[DType.float64](codes)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def mark(unit: Int) {imm chunk, imm n, imm given, imm marks, imm arms}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            marks.store(i * arms + Int(given.load(i)), 1.0)

    host_parallelize(mark, units)
    var design = List[Float32](length=n * (d + arms), fill=0.0)
    hstack_f32(x, d, ptr32(dummies), arms, n, ptr32(design))
    _ = len(dummies)
    return design^


def meta_fit_arms(kind: Int, x: F32P, d: Int, y: F64P, codes: F64P, n: Int, arms: Int, specs: List[LinearSpec], coefs: F32P) raises:
    """THE ARMS' fits of an S- or a T-learner: `codes` each row's arm, `specs` one an arm (S: the first alone)."""
    if kind == META_S:
        var design = arms_design(x, d, codes, n, arms)
        var y32 = List[Float32](length=n, fill=0.0)
        to_f32(y, n, ptr32(y32))
        linear_fit(ptr32(design), ptr32(y32), n, d + arms, specs[0], coefs)
        _ = len(design)
        _ = len(y32)
        return
    var failures = List[String](length=arms, fill=String(""))
    var fail = failures.unsafe_ptr()
    var together = True
    for a in range(arms):  # small-loop(the arms' models)
        together = together and specs[a].parallel

    def arm_fit(a: Int) {imm x, imm d, imm y, imm codes, imm n, imm specs, imm coefs, imm fail}:
        try:
            _fit_arm(x, d, y, rows_where(codes, n, Float64(a)), specs[a], coefs.unsafe_offset(a * (d + 1)))
        except problem:
            fail[unsafe_offset=a] = String(problem)

    if together:
        host_parallelize(arm_fit, arms, nuisance_fit_work(specs[0].plan, n, d))
    else:
        for a in range(arms):  # driver-loop: over the arms' member fits (members not safe on host workers)
            arm_fit(a)
    _raise_first(failures)


def contrast_kind(kind: Int, a: Int, b: Int) -> Int:
    """The effect kind of arm b over arm a of a learner of several arms."""
    return META_X_LESS if kind == META_X and a > 0 and b > 0 else kind


def contrast_words(table: F32P, kind: Int, d: Int, arms: Int, a: Int, b: Int, dst: F32P):
    """THE ARMS: the learner of `contrast_kind(kind, a, b)` that answers the effect of arm b over arm a (a != b), from the
    fitted `table`: meta_rows x meta_width float32 words. Model-sized. An X-learner's effect of the control over a treatment is
    the opposite of its table's: the two effect models' words negated."""
    var held = StepWords[DType.float32](table)
    var made = StepWords[DType.float32](dst)
    var w = d + 1
    if kind == META_S:
        for j in range(d):  # small-loop(a model's words)
            made.store(j, held.load(j))
        made.store(d, held.load(d + b) - held.load(d + a))
        made.store(d + 1, held.load(d + arms))
        return
    var rows = 1 if kind == META_T else 5  # each arm's
    var first = a
    var second = b
    if kind == META_X:
        first = (b if b > 0 else a) - 1
        second = a - 1  # (read when both are treatments)
    var tables = 1 if kind == META_X and (a == 0 or b == 0) else 2
    for t in range(tables):  # small-loop(one or two tables)
        var start = (first if t == 0 else second) * rows * w
        for j in range(rows * w):  # small-loop(a model's words)
            made.store(t * rows * w + j, held.load(start + j))
    if kind == META_X and b == 0:
        for j in range(XL_TAU0 * w, XL_G * w):  # small-loop(the two effect models' words)
            made.store(j, -made.load(j))


def meta_effect_less(coefs: F32P, x: F32P, d: Int, n: Int, dst: F64P):
    """META_X_LESS on the host column: the first table's effect less the second's."""
    var other = List[Float64](length=n, fill=0.0)
    var less = StepWords[DType.float64](ptr64(other))
    var into = StepWords[DType.float64](dst)
    meta_effect(META_X, coefs, x, d, n, dst)
    meta_effect(META_X, coefs.unsafe_offset(5 * (d + 1)), x, d, n, ptr64(other))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def take(unit: Int) {imm chunk, imm n, imm less, imm into}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            into.store(i, into.load(i) - less.load(i))

    host_parallelize(take, units)
    _ = len(other)


def meta_impute(x: F32P, d: Int, y: F64P, t: F64P, n: Int, coefs: F32P, dst: F64P):
    """The X-learner's imputed effects on the host column (causal/bodies.mojo `x_impute_row`, the device's
    `k_impute`), from the float32 decisions of mu0 and mu1."""
    var width = d + 1
    var z = List[Float32](length=2 * n, fill=0.0)
    var tasks = host_predict_task_count_work(n, 2 * n * d)
    host_qn_decision_into(x, coefs.unsafe_offset(XL_MU0 * width), ptr32(z), n, d, True, tasks)
    host_qn_decision_into(x, coefs.unsafe_offset(XL_MU1 * width), ptr32(z).unsafe_offset(n), n, d, True, tasks)
    impute_answers(ptr32(z), y, t, n, dst)
    _ = len(z)


def impute_answers(z: F32P, y: F64P, t: F64P, n: Int, dst: F64P):
    """The imputed effects from the n answers of mu0 (read of the treated rows) and then mu1's (of the control's) at `z`."""
    var zw = wf32(Int(z))
    var yw = w64(Int(y))
    var tw = w64(Int(t))
    var dw_ = w64(Int(dst))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def impute(unit: Int) {imm chunk, imm n, imm yw, imm tw, imm zw, imm dw_}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            x_impute_row(i, yw, tw, zw, zw.unsafe_offset(n), dw_)

    host_parallelize(impute, units)


def meta_fit_stage2(x: F32P, d: Int, t: F64P, n: Int, imputed: F64P, cate0: LinearSpec, cate1: LinearSpec,
                    coefs: F32P) raises:
    """The X-learner's second stage: tau0 on the control rows' imputed effects, tau1 on the treated rows'."""
    var width = d + 1
    var r0 = rows_where(t, n, 0.0)
    var r1 = rows_where(t, n, 1.0)
    var r0v = r0.copy()
    var r1v = r1.copy()
    var failures2 = List[String](length=2, fill=String(""))
    var fail2 = failures2.unsafe_ptr()

    def second(u: Int) {imm x, imm d, imm imputed, imm r0v, imm r1v, imm cate0, imm cate1, imm coefs, imm width,
                        imm fail2}:
        try:
            if u == 0:
                _fit_arm(x, d, imputed, r0v, cate0, coefs.unsafe_offset(XL_TAU0 * width))
            else:
                _fit_arm(x, d, imputed, r1v, cate1, coefs.unsafe_offset(XL_TAU1 * width))
        except problem:
            fail2[unsafe_offset=u] = String(problem)

    if cate0.parallel and cate1.parallel:
        host_parallelize(second, 2, nuisance_fit_work(cate0.plan, n, d))
    else:
        for u in range(2):  # driver-loop: over the two member fits (members not safe on host workers)
            second(u)
    _raise_first(failures2)
    _ = len(r0)
    _ = len(r1)


def meta_effect(kind: Int, coefs: F32P, x: F32P, d: Int, n: Int, dst: F64P):
    """The learner's effect of each of the n rows (module docstring) on the host column (the device's
    causal/device_dr.mojo `op_effect` runs the same words)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    if kind == META_S:
        var w = Float64(coefs[unsafe_offset=d])  # the difference of the two arms' coefficients (`contrast_words`)

        def fill(unit: Int) {imm chunk, imm n, imm dst, imm w}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                dst[unsafe_offset=i] = w

        host_parallelize(fill, units)
        return
    var width = d + 1
    var a = List[Float64](length=n, fill=0.0)
    var b = List[Float64](length=n, fill=0.0)
    var ap = ptr64(a)
    var bp = ptr64(b)
    if kind == META_T:
        linear_predict(x, coefs.unsafe_offset(XL_MU1 * width), n, d, ap)
        linear_predict(x, coefs.unsafe_offset(XL_MU0 * width), n, d, bp)

        def diff(unit: Int) {imm chunk, imm n, imm ap, imm bp, imm dst}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                dst[unsafe_offset=i] = ap[unsafe_offset=i] - bp[unsafe_offset=i]

        host_parallelize(diff, units)
    else:
        var g = List[Float64](length=n, fill=0.0)
        var gp = ptr64(g)
        linear_predict(x, coefs.unsafe_offset(XL_TAU0 * width), n, d, ap)
        linear_predict(x, coefs.unsafe_offset(XL_TAU1 * width), n, d, bp)
        logit_proba(x, coefs.unsafe_offset(XL_G * width), n, d, True, gp)
        var aw = w64(Int(ap))
        var bw = w64(Int(bp))
        var gw = w64(Int(gp))
        var dw_ = w64(Int(dst))

        def blend(unit: Int) {imm chunk, imm n, imm aw, imm bw, imm gw, imm dw_}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                dw_[unsafe_offset=i] = x_blend_word(gw[unsafe_offset=i], aw[unsafe_offset=i], bw[unsafe_offset=i])  # THE ONE BODY (causal/bodies.mojo)

        host_parallelize(blend, units)
        _ = len(g)
    _ = len(a)
    _ = len(b)
