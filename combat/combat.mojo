# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ComBat HARMONIZATION OF MULTISITE FEATURE MATRICES (lane NEW-BIOMED, 2026-12-06): neuroCombat (Fortin et al.)
as a fitted transformer. fit learns the site (batch) parameters from training subjects; transform applies the
FITTED parameters to any subjects of the training sites, held-out ones included. The arithmetic is
combat/combat_body.mojo (one body per step, host and device); this file holds the host column's driver, the table's
reading and the fitted model. combat/combat_device.mojo is the GPU column's driver over the same bodies.

THE TABLE. neuroCombat takes `dat` (features x samples) and a `covars` DataFrame naming the batch column and the
categorical and continuous covariate columns. The C form takes ONE row-major float32 table, one row per subject, and
names its columns by position: `batch_col`, the categorical columns, the continuous columns; every other column is a
feature to harmonize, in table order. The output is the harmonized features, rows x features (neuroCombat's `data`
transposed: samples as rows, the scikit-learn layout).

THE DESIGN (neuroCombat's `make_design_matrix`): the batch indicators (batches in ascending label order; with
ref_batch the reference batch's column is all ones), then each categorical column's indicators with its first level
dropped (levels in ascending label order), then each continuous column, the covariate columns in the order given.

FIT (`combat_fit`), neuroCombat's steps (combat/combat_body.mojo has every formula): B = (D'D)^-1 D'Y; the grand
mean; the pooled variance (a feature whose pooled variance is exactly 0 takes the median of the nonzero ones, the
step's documented intent: neuroCombat's code takes the median of the boolean mask `var_pooled != 0`, which is 1.0);
the standardized data; gamma_hat, delta_hat; the priors; the empirical Bayes estimates (parametric `it_sol` or
non-parametric `int_eprior`), or with eb=False the least-squares ones; with ref_batch the reference batch's
gamma* = 0 and delta* = 1 (eb only, as neuroCombat) and its rows are returned unchanged.
A batch with a single subject has no within-batch variance: neuroCombat (and R's sva ComBat) then set mean_only;
so does this fit (the fitted scalars record the mean_only that was used).

TRANSFORM (`combat_transform`): the held-out subjects' table in the fit's layout. Each row's batch must be one of the
fitted batches (refused otherwise, in neuroCombatFromTraining's words: a site never seen at fit has no fitted
parameters) and each categorical value one of the fitted levels. The row's covariates enter through the FITTED
coefficients (its own mod mean, neuroHarmonize's harmonizationApply; neuroCombatFromTraining instead adds the
training subjects' average covariate effect, which ignores the new subjects' covariates); then the row is
standardized with the fitted grand mean and pooled variance and adjusted with its site's fitted gamma* and delta*.
Transforming the training table gives the fit's own output word for word.

CONFOUNDING. When the sites and a covariate are confounded (a site holds only one level of a categorical covariate
that no other site holds, or a covariate is a combination of site indicators), the design is not of full rank and
the fit is refused in words: the site effect and the covariate effect cannot be told apart, and no harmonization can
preserve the covariate. Partial confounding (sites differing in age or diagnosis mix) is estimable, but the
estimates rest on the overlap between sites: a covariate range present at one site only is harmonized by
extrapolating the linear covariate model.

PARALLEL: every step is one cell per task item over (rows x features), (design columns x features), features or
(batches x features); the host steps are the q x q and b x b Cholesky factors and the d-sized median (each once per
fit) and the batches' convergence flags (once per iteration). No module state.
"""
from std.math import inf, pi
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dw, dv
from survival.common import F64P, I32P, WP, tasks_for
from survival.cox import stable_by_code, identity_ids, narrow_ids
from survival.cox_tv import encode_codes
from combat.combat_body import (
    DP, IP, FP, gram_body, cross_body, solve_body, grand_body, varpool_body, modmean_body, standardize_body,
    delta_body, prior_body, eb_step_body, eb_change_body, eb_mean_only_body, nonparam_body, adjust_body,
)
from combat.combat_work import (
    CombatSpec, CombatDesign, CombatWork, cw, ci, combat_factor, combat_fix_zero_variance, combat_varpool_rows,
    combat_batch_counts, COMBAT_MAX_ITERATIONS, COMBAT_CONFOUNDED_TEXT,
)
from combat.combat_device import combat_fit_device_steps, combat_transform_device_steps

#: the fitted scalars (EXPORT block SCALARS)
comptime COMBAT_SCALAR_WORDS = 11
comptime COMBAT_S_FEATURES = 0
comptime COMBAT_S_BATCHES = 1
comptime COMBAT_S_DESIGN = 2
comptime COMBAT_S_LEVELS = 3
comptime COMBAT_S_CONTINUOUS = 4
comptime COMBAT_S_ROWS = 5
comptime COMBAT_S_REF = 6
comptime COMBAT_S_EB = 7
comptime COMBAT_S_PARAMETRIC = 8
comptime COMBAT_S_MEAN_ONLY = 9
comptime COMBAT_S_ITERATIONS = 10


struct CombatModel(Movable):
    """A fitted ComBat (neuroCombat's estimates; the member's blocks, biomed/biomed_member.mojo `_combat_blocks`).
    Float64 values; matrices row-major."""
    var scalars: List[Float64]
    var d: Int
    var b: Int
    var q: Int
    var n: Int
    var batches: List[Float64]
    var var_pooled: List[Float64]
    var grand_mean: List[Float64]
    var b_hat: List[Float64]
    var gamma_star: List[Float64]
    var delta_star: List[Float64]
    var gamma_hat: List[Float64]
    var delta_hat: List[Float64]
    var gamma_bar: List[Float64]
    var t2: List[Float64]
    var a_prior: List[Float64]
    var b_prior: List[Float64]
    var features: List[Float64]
    var levels: List[Float64]
    var level_counts: List[Float64]
    var mod_mean: List[Float64]

    def __init__(out self):
        self.scalars = List[Float64](length=COMBAT_SCALAR_WORDS, fill=0.0)
        self.d = 0
        self.b = 0
        self.q = 0
        self.n = 0
        self.batches = List[Float64]()
        self.var_pooled = List[Float64]()
        self.grand_mean = List[Float64]()
        self.b_hat = List[Float64]()
        self.gamma_star = List[Float64]()
        self.delta_star = List[Float64]()
        self.gamma_hat = List[Float64]()
        self.delta_hat = List[Float64]()
        self.gamma_bar = List[Float64]()
        self.t2 = List[Float64]()
        self.a_prior = List[Float64]()
        self.b_prior = List[Float64]()
        self.features = List[Float64]()
        self.levels = List[Float64]()
        self.level_counts = List[Float64]()
        self.mod_mean = List[Float64]()


# ================================================================ the table


struct CombatLayout(Movable):
    """The table's columns by role (THE TABLE)."""
    var c: Int
    var batch_col: Int
    var categorical: List[Int]
    var continuous: List[Int]
    var features: List[Int]

    def __init__(out self):
        self.c = 0
        self.batch_col = 0
        self.categorical = List[Int]()
        self.continuous = List[Int]()
        self.features = List[Int]()


def combat_layout(spec: CombatSpec, c: Int) raises -> CombatLayout:
    """The roles of the table's c columns, refused in words when a role is out of range or given twice."""
    if spec.batch_col < 0 or spec.batch_col >= c:
        raise Error("KeyError: ComBat: batch_col " + String(spec.batch_col) + " is not a column of the table ("
            + String(c) + " columns, numbered from 0)")
    var out = CombatLayout()
    out.c = c
    out.batch_col = spec.batch_col
    var role = List[Int](length=c, fill=0)
    role[spec.batch_col] = 1
    for t in range(len(spec.categorical) + len(spec.continuous)):  # small-loop(the covariate columns, as given)
        var cat = t < len(spec.categorical)
        var col = spec.categorical[t] if cat else spec.continuous[t - len(spec.categorical)]
        if col < 0 or col >= c:
            raise Error("KeyError: ComBat: covariate column " + String(col) + " is not a column of the table ("
                + String(c) + " columns, numbered from 0)")
        if role[col] != 0:
            raise Error("ValueError: ComBat: column " + String(col) + " is given two roles (batch_col,"
                + " categorical_cols and continuous_cols name distinct columns)")
        role[col] = 2 if cat else 3
        if cat:
            out.categorical.append(col)
        else:
            out.continuous.append(col)
    for col in range(c):  # small-loop(the table's columns: the rest are the features, in table order)
        if role[col] == 0:
            out.features.append(col)
    if len(out.features) == 0:
        raise Error("ValueError: ComBat: the table has no feature column to harmonize (every column is the batch or a"
            + " covariate)")
    return out^


def _column(table: Int, n: Int, c: Int, col: Int) -> List[Float64]:
    """Column `col` of the float32 table as float64, across the host cores."""
    var out = List[Float64](length=max(n, 1), fill=0.0)
    var tp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=table)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def take(unit: Int) {imm n, imm c, imm col, imm chunk, imm tp, imm op}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            op[i] = Float64(tp[i * c + col])

    if n > 0:
        host_parallelize(take, units)
    return out^


def combat_check_finite(table: Int, n: Int, c: Int) raises:
    """A NaN or an infinity anywhere in the table is refused (missing features are not imputed here)."""
    var bad = List[Int](length=1, fill=0)
    var bp_ = WP(unsafe_from_address=Int(bad.unsafe_ptr()))
    var tp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=table)
    var total = n * c
    var units = tasks_for(total, total)
    var chunk = host_predict_chunk(total, units)

    def scan(unit: Int) {imm total, imm chunk, imm tp, imm bp_}:
        for i in range(unit * chunk, min((unit + 1) * chunk, total)):  # this task's cells
            var v = tp[i]
            if v != v or v == inf[DType.float32]() or v == -inf[DType.float32]():
                bp_[0] = 1

    if total > 0:
        host_parallelize(scan, units)
    if bad[0] != 0:
        raise Error("ValueError: ComBat: the table holds NaN or infinity; give complete features and covariates")


@always_inline
def _find(labels: F64P, count: Int, at: Int, v: Float64) -> Int:
    """The index of `v` among the ascending labels[at .. at + count), or -1 (a binary search)."""
    var lo = 0
    var hi = count
    while lo < hi:  # small-loop(log2 labels: a binary search)
        var mid = (lo + hi) // 2
        var x = labels[at + mid]
        if x == v:
            return mid
        if x < v:
            lo = mid + 1
        else:
            hi = mid
    return -1


def combat_design(table: Int, n: Int, layout: CombatLayout, batches: List[Float64], levels: List[Float64],
                  level_counts: List[Float64], has_ref: Bool, ref: Int) raises -> CombatDesign:
    """The design words of a table against KNOWN batches and levels (a fit passes the labels it just found, a
    transform the fitted ones): a batch or a level outside them is refused in words. Rows in parallel."""
    var c = layout.c
    var b = len(batches)
    var out = CombatDesign()
    out.n = n
    out.d = len(layout.features)
    out.b = b
    var n_cat = len(layout.categorical)
    var n_cont = len(layout.continuous)
    var q = b
    for t in range(n_cat):  # small-loop(categorical columns: each adds its levels but the first)
        q += Int(level_counts[t]) - 1
    q += n_cont
    out.q = q
    var d = out.d
    out.y = List[UInt64](length=max(n * d, 1), fill=0)
    out.design = List[UInt64](length=max(n * q, 1), fill=0)
    out.code = List[Int32](length=max(n, 1), fill=Int32(0))
    var level_at = List[Int](length=max(n_cat, 1), fill=0)
    var col_at = List[Int](length=max(n_cat, 1), fill=0)
    var lcount = List[Int](length=max(n_cat, 1), fill=0)
    var at = 0
    var col = b
    for t in range(n_cat):  # small-loop(categorical columns: where each one's labels and indicators start)
        level_at[t] = at
        col_at[t] = col
        lcount[t] = Int(level_counts[t])
        at += lcount[t]
        col += lcount[t] - 1
    var cont_at = col
    var bad = List[Int](length=2, fill=-1)
    var tp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=table)
    var yp = cw(out.y)
    var dp_ = cw(out.design)
    var cp = ci(out.code)
    var bdp = WP(unsafe_from_address=Int(bad.unsafe_ptr()))
    var feat = WP(unsafe_from_address=Int(layout.features.unsafe_ptr()))
    var cats = WP(unsafe_from_address=Int(layout.categorical.unsafe_ptr()))
    var conts = WP(unsafe_from_address=Int(layout.continuous.unsafe_ptr()))
    var blp = F64P(unsafe_from_address=Int(batches.unsafe_ptr()))
    var lvp = F64P(unsafe_from_address=Int(levels.unsafe_ptr()))
    var lap = WP(unsafe_from_address=Int(level_at.unsafe_ptr()))
    var cap_ = WP(unsafe_from_address=Int(col_at.unsafe_ptr()))
    var lcp = WP(unsafe_from_address=Int(lcount.unsafe_ptr()))
    var batch_col = layout.batch_col
    var units = tasks_for(n, n * c)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm n, imm c, imm d, imm q, imm b, imm chunk, imm tp, imm yp, imm dp_, imm cp, imm bdp,
                         imm feat, imm cats, imm conts, imm n_cat, imm n_cont, imm batch_col, imm has_ref, imm ref,
                         imm cont_at, imm blp, imm lvp, imm lap, imm cap_, imm lcp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var row = tp + i * c
            for f in range(d):  # the features, in table order: the exact widening of each float32
                yp[i * d + f] = dw(Float64(row[feat[f]]))
            for k in range(q):  # the row's design words start at 0
                dp_[i * q + k] = dw(0.0)
            var j = _find(blp, b, 0, Float64(row[batch_col]))
            if j < 0:
                bdp[0] = i
                continue
            cp[i] = Int32(j)
            dp_[i * q + j] = dw(1.0)
            if has_ref:
                dp_[i * q + ref] = dw(1.0)
            for t in range(n_cat):  # categorical columns: the indicator of the row's level, the first level none
                var lv = _find(lvp, lcp[t], lap[t], Float64(row[cats[t]]))
                if lv < 0:
                    bdp[1] = i
                elif lv > 0:
                    dp_[i * q + cap_[t] + lv - 1] = dw(1.0)
            for t in range(n_cont):  # continuous columns
                dp_[i * q + cont_at + t] = dw(Float64(row[conts[t]]))

    if n > 0:
        host_parallelize(rows, units)
    if bad[0] >= 0:
        raise Error("ValueError: The batches [" + String(Float64(tp[bad[0] * c + batch_col]))
            + "] are not part of the training dataset (ComBat applies the fitted sites' parameters only; a site"
            + " never seen at fit has none)")
    if bad[1] >= 0:
        raise Error("ValueError: ComBat: row " + String(bad[1]) + " holds a categorical covariate level that was not"
            + " seen at fit")
    # the rows grouped by batch, in row order within each batch (a stable counting sort across the host cores)
    out.order = narrow_ids(stable_by_code(identity_ids(n), I32P(unsafe_from_address=Int(out.code.unsafe_ptr())), b))
    out.bounds = List[Int32](length=b + 1, fill=Int32(0))
    var starts = List[Int](length=b + 1, fill=n)
    var sp = WP(unsafe_from_address=Int(starts.unsafe_ptr()))
    var op = ci(out.order)
    var o_units = tasks_for(n, n)
    var o_chunk = host_predict_chunk(n, o_units)

    def firsts(unit: Int) {imm n, imm o_chunk, imm op, imm cp, imm sp}:
        for t in range(unit * o_chunk, min((unit + 1) * o_chunk, n)):  # this task's grouped positions
            var j = Int(cp[Int(op[t])])
            if t == 0 or Int(cp[Int(op[t - 1])]) != j:
                sp[j] = t

    if n > 0:
        host_parallelize(firsts, o_units)
    for jj in range(b):  # small-loop(batches, from the last: an absent batch starts where the next one does)
        var j = b - 1 - jj
        if starts[j] == n and j + 1 <= b:
            starts[j] = starts[j + 1]
    for j in range(b + 1):  # small-loop(the b + 1 bounds)
        out.bounds[j] = Int32(starts[j])
    _ = len(level_at)
    _ = len(col_at)
    _ = len(lcount)
    _ = len(bad)
    _ = len(starts)
    return out^


def combat_labels(table: Int, n: Int, layout: CombatLayout) -> Tuple[List[Float64], List[Float64], List[Float64]]:
    """The fit's batch labels (ascending) and each categorical column's levels (ascending, concatenated in table
    order) with their counts."""
    var bcol = _column(table, n, layout.c, layout.batch_col)
    var coded = encode_codes(F64P(unsafe_from_address=Int(bcol.unsafe_ptr())), n)
    var batches = coded[1].copy()
    var levels = List[Float64]()
    var counts = List[Float64]()
    for t in range(len(layout.categorical)):  # small-loop(categorical columns: one parallel sort each)
        var ccol = _column(table, n, layout.c, layout.categorical[t])
        var cc = encode_codes(F64P(unsafe_from_address=Int(ccol.unsafe_ptr())), n)
        for v in range(len(cc[1])):  # small-loop(the column's levels)
            levels.append(cc[1][v])
        counts.append(Float64(len(cc[1])))
    return (batches^, levels^, counts^)


# ================================================================ the host column


def _par(count: Int, work: Int) -> Tuple[Int, Int]:
    var units = tasks_for(count, work)
    return (units, host_predict_chunk(count, units))


def _host_fit(des: CombatDesign, spec: CombatSpec, mean_only: Bool, ref: Int, mut work: CombatWork) raises:
    """Every fit step on the host cores (combat/combat_body.mojo), in the order of the module note."""
    var n = des.n
    var d = des.d
    var q = des.q
    var b = des.b
    var dp_ = cw(des.design)
    var yp = cw(des.y)
    # B = (D'D)^-1 D'Y
    var gram = List[UInt64](length=max(q * q, 1), fill=0)
    var cross = List[UInt64](length=max(q * d, 1), fill=0)
    var gp = cw(gram)
    var cp = cw(cross)
    var g_par = _par(q * q, q * q * n)
    var g_units = g_par[0]
    var g_chunk = g_par[1]

    def grams(unit: Int) {imm g_chunk, imm q, imm n, imm dp_, imm gp}:
        for cell in range(unit * g_chunk, min((unit + 1) * g_chunk, q * q)):  # this task's Gram cells
            gram_body(cell, dp_, n, q, q, gp)

    host_parallelize(grams, g_units)
    var c_par = _par(q * d, q * d * n)
    var c_units = c_par[0]
    var c_chunk = c_par[1]

    def crosses(unit: Int) {imm c_chunk, imm q, imm d, imm n, imm dp_, imm yp, imm cp}:
        for cell in range(unit * c_chunk, min((unit + 1) * c_chunk, q * d)):  # this task's (column, feature) cells
            cross_body(cell, dp_, yp, n, q, q, d, cp)

    host_parallelize(crosses, c_units)
    var lower = combat_factor(gram, q)
    var lp = cw(lower)
    var bp_ = cw(work.b_hat)
    var f_par = _par(d, d * q * q)
    var f_units = f_par[0]
    var f_chunk = f_par[1]

    def solves(unit: Int) {imm f_chunk, imm d, imm q, imm lp, imm cp, imm bp_}:
        for f in range(unit * f_chunk, min((unit + 1) * f_chunk, d)):  # this task's features
            solve_body(f, lp, cp, q, d, bp_)

    host_parallelize(solves, f_units)
    # the grand mean and the pooled variance
    var counts = combat_batch_counts(des)
    var cnp = cw(counts)
    var grp = cw(work.grand)
    var has_ref = spec.has_ref

    def grands(unit: Int) {imm f_chunk, imm d, imm b, imm bp_, imm cnp, imm n, imm has_ref, imm ref, imm grp}:
        for f in range(unit * f_chunk, min((unit + 1) * f_chunk, d)):  # this task's features
            grand_body(f, bp_, d, b, cnp, n, has_ref, ref, grp)

    host_parallelize(grands, f_units)
    var vrows = combat_varpool_rows(des, has_ref, ref)
    var vcount = (Int(des.bounds[ref + 1]) - Int(des.bounds[ref])) if has_ref else n
    var vrp = ci(vrows)
    var vpp = cw(work.var_pooled)

    def pools(unit: Int) {imm f_chunk, imm d, imm q, imm dp_, imm yp, imm bp_, imm vrp, imm vcount, imm vpp}:
        for f in range(unit * f_chunk, min((unit + 1) * f_chunk, d)):  # this task's features
            varpool_body(f, dp_, yp, bp_, q, d, vrp, vcount, vpp)

    host_parallelize(pools, f_units)
    combat_fix_zero_variance(work.var_pooled, d)
    _host_standardize(des, work)
    # gamma_hat = (Db'Db)^-1 Db'S over the batch columns
    var sp = cw(work.s)
    var bgram = List[UInt64](length=max(b * b, 1), fill=0)
    var bcross = List[UInt64](length=max(b * d, 1), fill=0)
    var bgp = cw(bgram)
    var bcp = cw(bcross)
    var bg_par = _par(b * b, b * b * n)
    var bg_units = bg_par[0]
    var bg_chunk = bg_par[1]

    def bgrams(unit: Int) {imm bg_chunk, imm b, imm q, imm n, imm dp_, imm bgp}:
        for cell in range(unit * bg_chunk, min((unit + 1) * bg_chunk, b * b)):  # this task's Gram cells
            gram_body(cell, dp_, n, q, b, bgp)

    host_parallelize(bgrams, bg_units)
    var bc_par = _par(b * d, b * d * n)
    var bc_units = bc_par[0]
    var bc_chunk = bc_par[1]

    def bcrosses(unit: Int) {imm bc_chunk, imm b, imm q, imm d, imm n, imm dp_, imm sp, imm bcp}:
        for cell in range(unit * bc_chunk, min((unit + 1) * bc_chunk, b * d)):  # this task's (batch, feature) cells
            cross_body(cell, dp_, sp, n, q, b, d, bcp)

    host_parallelize(bcrosses, bc_units)
    var blower = combat_factor(bgram, b)
    var blp = cw(blower)
    var ghp = cw(work.gamma_hat)

    def bsolves(unit: Int) {imm f_chunk, imm d, imm b, imm blp, imm bcp, imm ghp}:
        for f in range(unit * f_chunk, min((unit + 1) * f_chunk, d)):  # this task's features
            solve_body(f, blp, bcp, b, d, ghp)

    host_parallelize(bsolves, f_units)
    var dhp = cw(work.delta_hat)
    var op = ci(des.order)
    var bnp = ci(des.bounds)

    def deltas(unit: Int) {imm bc_chunk, imm b, imm d, imm sp, imm op, imm bnp, imm dhp, imm mean_only}:
        for cell in range(unit * bc_chunk, min((unit + 1) * bc_chunk, b * d)):  # this task's (batch, feature) cells
            if mean_only:
                dhp[cell] = dw(1.0)
            else:
                delta_body(cell, sp, op, bnp, d, dhp)

    host_parallelize(deltas, bc_units)
    var gbp = cw(work.gamma_bar)
    var t2p = cw(work.t2)
    var ap = cw(work.a_prior)
    var bpp = cw(work.b_prior)
    var j_par = _par(b, b * d)
    var j_units = j_par[0]
    var j_chunk = j_par[1]

    def priors(unit: Int) {imm j_chunk, imm b, imm d, imm ghp, imm dhp, imm mean_only, imm gbp, imm t2p, imm ap,
                           imm bpp}:
        for j in range(unit * j_chunk, min((unit + 1) * j_chunk, b)):  # this task's batches
            prior_body(j, ghp, dhp, d, mean_only, gbp, t2p, ap, bpp)

    host_parallelize(priors, j_units)
    # the empirical Bayes estimates
    var gsp = cw(work.gamma_star)
    var dsp = cw(work.delta_star)
    if not spec.eb:

        def copies(unit: Int) {imm bc_chunk, imm b, imm d, imm ghp, imm dhp, imm gsp, imm dsp}:
            for cell in range(unit * bc_chunk, min((unit + 1) * bc_chunk, b * d)):  # this task's cells
                gsp[cell] = ghp[cell]
                dsp[cell] = dhp[cell]

        host_parallelize(copies, bc_units)
    elif spec.parametric and mean_only:

        def means(unit: Int) {imm bc_chunk, imm b, imm d, imm ghp, imm gbp, imm t2p, imm gsp, imm dsp}:
            for cell in range(unit * bc_chunk, min((unit + 1) * bc_chunk, b * d)):  # this task's cells
                eb_mean_only_body(cell, d, ghp, gbp, t2p, gsp, dsp)

        host_parallelize(means, bc_units)
    elif spec.parametric:
        var g_old = work.gamma_hat.copy()
        var d_old = work.delta_hat.copy()
        var active = List[Int32](length=max(b, 1), fill=Int32(1))
        var iters = List[Int32](length=max(b, 1), fill=Int32(0))
        var gop = cw(g_old)
        var dop = cw(d_old)
        var acp = ci(active)
        var itp = ci(iters)
        var rounds = 0
        while True:  # driver-loop: over it_sol's iterations (every batch at once; a converged batch rests)
            var any_active = False
            for j in range(b):  # small-loop(batches: their flags)
                if active[j] != 0:
                    any_active = True
            if not any_active or rounds >= COMBAT_MAX_ITERATIONS:
                break

            def steps(unit: Int) {imm bc_chunk, imm b, imm d, imm sp, imm op, imm bnp, imm ghp, imm gbp, imm t2p,
                                  imm ap, imm bpp, imm dop, imm gsp, imm dsp, imm acp}:
                for cell in range(unit * bc_chunk, min((unit + 1) * bc_chunk, b * d)):  # this task's cells
                    eb_step_body(cell, sp, op, bnp, d, ghp, gbp, t2p, ap, bpp, dop, gsp, dsp, acp)

            host_parallelize(steps, bc_units)

            def changes(unit: Int) {imm j_chunk, imm b, imm d, imm gop, imm gsp, imm dop, imm dsp, imm acp, imm itp}:
                for j in range(unit * j_chunk, min((unit + 1) * j_chunk, b)):  # this task's batches
                    eb_change_body(j, gop, gsp, dop, dsp, d, acp, itp)

            host_parallelize(changes, j_units)
            rounds += 1
        work.iterations = rounds
        _ = len(g_old)
        _ = len(d_old)
        _ = len(active)
        _ = len(iters)
    else:
        var two_pi = dw(2.0 * pi)

        def nonparams(unit: Int) {imm bc_chunk, imm b, imm d, imm sp, imm op, imm bnp, imm ghp, imm dhp, imm two_pi,
                                  imm gsp, imm dsp}:
            for cell in range(unit * bc_chunk, min((unit + 1) * bc_chunk, b * d)):  # this task's cells
                nonparam_body(cell, sp, op, bnp, d, ghp, dhp, two_pi, gsp, dsp)

        host_parallelize(nonparams, bc_units)
    if spec.has_ref and spec.eb:
        for f in range(d):  # small-loop(d features: the reference batch's gamma* = 0, delta* = 1)
            work.gamma_star[ref * d + f] = dw(0.0)
            work.delta_star[ref * d + f] = dw(1.0)
    _ = len(gram)
    _ = len(cross)
    _ = len(lower)
    _ = len(counts)
    _ = len(vrows)
    _ = len(bgram)
    _ = len(bcross)
    _ = len(blower)


def _host_standardize(des: CombatDesign, mut work: CombatWork):
    """The covariates' mean and the standardized data with B, the grand mean and the pooled variance in `work` (a
    fit's own, or a transform's fitted ones), across the host cores."""
    var n = des.n
    var d = des.d
    var q = des.q
    var b = des.b
    var dp_ = cw(des.design)
    var yp = cw(des.y)
    var bp_ = cw(work.b_hat)
    var grp = cw(work.grand)
    var vpp = cw(work.var_pooled)
    var mdp = cw(work.mod_mean)
    var sp = cw(work.s)
    var nd_par = _par(n * d, n * d * q)
    var nd_units = nd_par[0]
    var nd_chunk = nd_par[1]

    def mods(unit: Int) {imm nd_chunk, imm n, imm d, imm q, imm b, imm dp_, imm bp_, imm mdp, imm yp, imm grp, imm vpp,
                         imm sp}:
        for cell in range(unit * nd_chunk, min((unit + 1) * nd_chunk, n * d)):  # this task's (row, feature) cells
            modmean_body(cell, dp_, bp_, q, d, b, mdp)
            standardize_body(cell, yp, grp, mdp, vpp, d, sp)

    if n * d > 0:
        host_parallelize(mods, nd_units)


def _host_adjust(des: CombatDesign, work: CombatWork, has_ref: Bool, ref: Int, dst: Int):
    """The harmonized features (float32, rows x features) into `dst`, across the host cores."""
    var n = des.n
    var d = des.d
    var q = des.q
    var b = des.b
    var sp = cw(work.s)
    var dp_ = cw(des.design)
    var gsp = cw(work.gamma_star)
    var dsp = cw(work.delta_star)
    var vpp = cw(work.var_pooled)
    var grp = cw(work.grand)
    var mdp = cw(work.mod_mean)
    var cp = ci(des.code)
    var yp = cw(des.y)
    var op = FP(unsafe_from_address=dst)
    var nd_par = _par(n * d, n * d * b)
    var nd_units = nd_par[0]
    var nd_chunk = nd_par[1]

    def adjust(unit: Int) {imm nd_chunk, imm n, imm d, imm q, imm b, imm sp, imm dp_, imm gsp, imm dsp, imm vpp,
                           imm grp, imm mdp, imm cp, imm has_ref, imm ref, imm yp, imm op}:
        for cell in range(unit * nd_chunk, min((unit + 1) * nd_chunk, n * d)):  # this task's cells
            adjust_body(cell, sp, dp_, q, b, d, gsp, dsp, vpp, grp, mdp, cp, has_ref, ref, yp, op)

    if n * d > 0:
        host_parallelize(adjust, nd_units)


# ================================================================ fit and transform


def _ref_index(spec: CombatSpec, batches: List[Float64]) raises -> Int:
    if not spec.has_ref:
        return -1
    for j in range(len(batches)):  # small-loop(batches)
        if batches[j] == spec.ref_label:
            return j
    raise Error("ValueError: ComBat: ref_batch is not one of the batches of the table")


def _f64_of(words: List[UInt64], count: Int) -> List[Float64]:
    """A fitted block's words as float64 values (the same bits), once per fit."""
    var out = List[Float64](length=max(count, 1), fill=0.0)
    var src = F64P(unsafe_from_address=Int(words.unsafe_ptr()))
    var dst = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)

    def copy(unit: Int) {imm count, imm chunk, imm src, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            dst[i] = src[i]

    if count > 0:
        host_parallelize(copy, units)
    return out^


def _words_of(values: List[Float64], count: Int) -> List[UInt64]:
    """A fitted block's float64 values as words (the same bits), once per transform."""
    var out = List[UInt64](length=max(count, 1), fill=0)
    var src = F64P(unsafe_from_address=Int(values.unsafe_ptr()))
    var dst = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)

    def copy(unit: Int) {imm count, imm chunk, imm src, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            dst[i] = src[i]

    if count > 0:
        host_parallelize(copy, units)
    return out^


def combat_fit(table: Int, n: Int, c: Int, spec: CombatSpec, host: Bool) raises -> CombatModel:
    """neuroCombat's fit on the table (module note), on the host column or the GPU column."""
    if n < 2:
        raise Error("ValueError: ComBat: at least two subjects are needed")
    combat_check_finite(table, n, c)
    var layout = combat_layout(spec, c)
    var labels = combat_labels(table, n, layout)
    var batches = labels[0].copy()
    var b = len(batches)
    if b < 2:
        raise Error("ValueError: ComBat: the table holds one batch; harmonization needs at least two")
    var ref = _ref_index(spec, batches)
    var des = combat_design(table, n, layout, batches, labels[1], labels[2], spec.has_ref, ref)
    # a batch of one subject has no within-batch variance: mean_only (neuroCombat's and R's rule)
    var mean_only = spec.mean_only
    for j in range(b):  # small-loop(batches)
        if Int(des.bounds[j + 1]) - Int(des.bounds[j]) < 2:
            mean_only = True
    if des.q > n:
        raise Error(COMBAT_CONFOUNDED_TEXT)
    var work = CombatWork(n, des.d, des.q, b)
    if host:
        _host_fit(des, spec, mean_only, ref, work)
    else:
        combat_fit_device_steps(des, spec, mean_only, ref, work)
    var m = CombatModel()
    var d = des.d
    m.d = d
    m.b = b
    m.q = des.q
    m.n = n
    m.scalars[COMBAT_S_FEATURES] = Float64(d)
    m.scalars[COMBAT_S_BATCHES] = Float64(b)
    m.scalars[COMBAT_S_DESIGN] = Float64(des.q)
    m.scalars[COMBAT_S_LEVELS] = Float64(len(labels[1]))
    m.scalars[COMBAT_S_CONTINUOUS] = Float64(len(layout.continuous))
    m.scalars[COMBAT_S_ROWS] = Float64(n)
    m.scalars[COMBAT_S_REF] = Float64(ref)
    m.scalars[COMBAT_S_EB] = 1.0 if spec.eb else 0.0
    m.scalars[COMBAT_S_PARAMETRIC] = 1.0 if spec.parametric else 0.0
    m.scalars[COMBAT_S_MEAN_ONLY] = 1.0 if mean_only else 0.0
    m.scalars[COMBAT_S_ITERATIONS] = Float64(work.iterations)
    m.batches = batches^
    m.var_pooled = _f64_of(work.var_pooled, d)
    m.grand_mean = _f64_of(work.grand, d)
    m.b_hat = _f64_of(work.b_hat, des.q * d)
    m.gamma_star = _f64_of(work.gamma_star, b * d)
    m.delta_star = _f64_of(work.delta_star, b * d)
    m.gamma_hat = _f64_of(work.gamma_hat, b * d)
    m.delta_hat = _f64_of(work.delta_hat, b * d)
    m.gamma_bar = _f64_of(work.gamma_bar, b)
    m.t2 = _f64_of(work.t2, b)
    m.a_prior = _f64_of(work.a_prior, b)
    m.b_prior = _f64_of(work.b_prior, b)
    m.features = List[Float64](length=max(d, 1), fill=0.0)
    for f in range(d):  # small-loop(d: the feature columns' positions)
        m.features[f] = Float64(layout.features[f])
    m.levels = labels[1].copy()
    m.level_counts = labels[2].copy()
    m.mod_mean = _f64_of(work.mod_mean, n * d)
    return m^


def combat_transform(model: CombatModel, spec: CombatSpec, table: Int, n: Int, c: Int, dst: Int, host: Bool) raises:
    """The fitted parameters applied to a table of the fit's layout (module note, TRANSFORM): rows x features
    float32 into `dst`."""
    combat_check_finite(table, n, c)
    var layout = combat_layout(spec, c)
    if len(layout.features) != model.d:
        raise Error("ValueError: ComBat: the table has " + String(len(layout.features)) + " feature columns; the fit"
            + " had " + String(model.d))
    var ref = Int(model.scalars[COMBAT_S_REF])
    var has_ref = ref >= 0
    var des = combat_design(table, n, layout, model.batches, model.levels, model.level_counts, has_ref, ref)
    if des.q != model.q:
        raise Error("ValueError: ComBat: the table's covariates do not match the fit's design")
    var d = model.d
    var work = CombatWork(n, d, model.q, model.b)
    work.b_hat = _words_of(model.b_hat, model.q * d)
    work.grand = _words_of(model.grand_mean, d)
    work.var_pooled = _words_of(model.var_pooled, d)
    work.gamma_star = _words_of(model.gamma_star, model.b * d)
    work.delta_star = _words_of(model.delta_star, model.b * d)
    if host:
        _host_standardize(des, work)
        _host_adjust(des, work, has_ref, ref, dst)
    else:
        combat_transform_device_steps(des, work, has_ref, ref, dst)
