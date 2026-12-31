# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
gamma* = 0 and delta* = 1 in every form (neuroCombat's three adjustment functions all set them) and its rows are
returned unchanged. A delta_hat of exactly 0 becomes 1 (neuroCombat's `convert_zeroes`). Empirical Bayes needs at
least two features (the priors are moments over the features; neuroCombat returns NaN with one): refused in words.
A batch with a single subject has no within-batch variance: R's sva ComBat then sets mean_only (neuroCombat has no
such rule and returns NaN variances); so does this fit (the fitted scalars record the mean_only that was used).

TRANSFORM (`combat_transform`): the held-out subjects' table in the fit's layout. Each row's batch must be one of the
fitted batches (refused otherwise, in neuroCombatFromTraining's words: a site never seen at fit has no fitted
parameters) and each categorical value one of the fitted levels. The row's covariates enter through the FITTED
coefficients (its own mod mean, neuroHarmonize's harmonizationApply; neuroCombatFromTraining instead adds the
training subjects' average covariate effect, which ignores the new subjects' covariates; without covariates the two
agree, and the oracle's held-out case is that one); then the row is standardized with the fitted grand mean and
pooled variance and adjusted with its site's fitted gamma* and delta*. Nothing is re-estimated from the new rows:
B_hat, the grand mean, var_pooled, gamma* and delta* are the fit's. A row's result depends on that row only, so
transforming the training table gives the fit's own output word for word, and one training row alone gives its row.

CONFOUNDING. When the sites and a covariate are confounded (a site holds only one level of a categorical covariate
that no other site holds, or a covariate is a combination of site indicators), the design is not of full rank and
the fit is refused in words: the site effect and the covariate effect cannot be told apart, and no harmonization can
preserve the covariate. The test (combat/combat_work.mojo `combat_rank_check`) is each covariate column's residual
after the site indicators and the covariates before it, relative to its spread, against a rounding-sized bound (an
exact deficiency leaves a pivot of ~1e-16, which a plain Cholesky accepts). Partial confounding (sites differing in
age or diagnosis mix) is estimable, but the estimates rest on the overlap between sites: a covariate range present
at one site only is harmonized by extrapolating the linear covariate model. It is not refused; the fit publishes
the largest share of a covariate explained by the sites (`site_covariate_r2_`, with its design column
`site_covariate_column_`): a value near 1 is the warning that the preserved covariate effect, and so the site
effect, rests on little overlap.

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
    CombatSpec, CombatDesign, CombatWork, cw, ci, combat_factor, combat_rank_check, combat_fix_zero_variance,
    combat_varpool_rows, combat_batch_counts, COMBAT_MAX_ITERATIONS, COMBAT_CONFOUNDED_TEXT,
)
from combat.combat_device import combat_fit_device_steps, combat_transform_device_steps
from std.sys.compile import is_defined

#: the CPU column's own define (tools/ops/capi_build.sh --target host): device arms are compiled out there
comptime _CPU_COLUMN = is_defined["MOJOLEARN_COLUMN_CPU"]()

comptime COMBAT_SUBJECTS_TEXT = "ValueError: ComBat: at least two subjects are needed"
comptime COMBAT_NONFINITE_TEXT = "ValueError: ComBat: the table holds NaN or infinity; give complete features and covariates"

#: the fitted scalars (EXPORT block SCALARS)
comptime COMBAT_SCALAR_WORDS = 13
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
#: combat/combat_work.mojo `combat_rank_check`: the largest share of a covariate explained by the sites, its design
#: column (-1: no covariate)
comptime COMBAT_S_OVERLAP = 11
comptime COMBAT_S_OVERLAP_COL = 12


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
            op[unsafe_offset=i] = Float64(tp[unsafe_offset=i * c + col])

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
            var v = tp[unsafe_offset=i]
            if v != v or v == inf[DType.float32]() or v == -inf[DType.float32]():
                bp_[unsafe_offset=0] = 1

    if total > 0:
        host_parallelize(scan, units)
    if bad[0] != 0:
        raise Error(COMBAT_NONFINITE_TEXT)


@always_inline
def combat_find(labels: F64P, count: Int, at: Int, v: Float64) -> Int:
    """The index of `v` among the ascending labels[at .. at + count), or -1 (a binary search)."""
    var lo = 0
    var hi = count
    while lo < hi:  # small-loop(log2 labels: a binary search)
        var mid = (lo + hi) // 2
        var x = labels[unsafe_offset=at + mid]
        if x == v:
            return mid
        if x < v:
            lo = mid + 1
        else:
            hi = mid
    return -1


def combat_design(table: Int, n: Int, layout: CombatLayout, batches: List[Float64], levels: List[Float64],
                  level_counts: List[Float64], has_ref: Bool, ref_i: Int) raises -> CombatDesign:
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
                         imm feat, imm cats, imm conts, imm n_cat, imm n_cont, imm batch_col, imm has_ref, imm ref_i,
                         imm cont_at, imm blp, imm lvp, imm lap, imm cap_, imm lcp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var row = tp.unsafe_offset(i * c)
            for f in range(d):  # the features, in table order: the exact widening of each float32
                yp[unsafe_offset=i * d + f] = dw(Float64(row[unsafe_offset=feat[unsafe_offset=f]]))
            # the row's design words are 0 already: `out.design` is made zero-filled above and dw(0.0) is the word 0
            # (care-signal: a second pass of q stores a row removed)
            var j = combat_find(blp, b, 0, Float64(row[unsafe_offset=batch_col]))
            if j < 0:
                bdp[unsafe_offset=0] = i
                continue
            cp[unsafe_offset=i] = Int32(j)
            dp_[unsafe_offset=i * q + j] = dw(1.0)
            if has_ref:
                dp_[unsafe_offset=i * q + ref_i] = dw(1.0)
            for t in range(n_cat):  # categorical columns: the indicator of the row's level, the first level none
                var lv = combat_find(lvp, lcp[unsafe_offset=t], lap[unsafe_offset=t], Float64(row[unsafe_offset=cats[unsafe_offset=t]]))
                if lv < 0:
                    bdp[unsafe_offset=1] = i
                elif lv > 0:
                    dp_[unsafe_offset=i * q + cap_[unsafe_offset=t] + lv - 1] = dw(1.0)
            for t in range(n_cont):  # continuous columns
                dp_[unsafe_offset=i * q + cont_at + t] = dw(Float64(row[unsafe_offset=conts[unsafe_offset=t]]))

    if n > 0:
        host_parallelize(rows, units)
    if bad[0] >= 0:
        raise Error("ValueError: The batches [" + String(Float64(tp[unsafe_offset=bad[0] * c + batch_col]))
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
            var j = Int(cp[unsafe_offset=Int(op[unsafe_offset=t])])
            if t == 0 or Int(cp[unsafe_offset=Int(op[unsafe_offset=t - 1])]) != j:
                sp[unsafe_offset=j] = t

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
        _ = len(ccol)  # the column is read through its address by encode_codes: alive past that call
        for v in range(len(cc[1])):  # small-loop(the column's levels)
            levels.append(cc[1][v])
        counts.append(Float64(len(cc[1])))
    # the batch column is read through its address by encode_codes: named again so it lives past that call (its last
    # named use was the address, so it was freed before the sort read it and the labels came from freed words; the
    # fit's own design then refused a training site: smoke_biomed.h:152)
    _ = len(bcol)
    return (batches^, levels^, counts^)


# ================================================================ the host column


def _par(count: Int, work: Int) -> Tuple[Int, Int]:
    """(tasks, units a task) of a split of `count` independent units that is `work` scalar operations in all. A split
    that reuses another's cut hands its own work to `host_parallelize`, which bounds its threads by it."""
    var units = tasks_for(count, work)
    return (units, host_predict_chunk(count, units))


def _host_fit(des: CombatDesign, spec: CombatSpec, mean_only: Bool, ref_i: Int, mut work: CombatWork) raises:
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
    var g_par = _par(q * q, 2 * q * q * n)
    var g_units = g_par[0]
    var g_chunk = g_par[1]

    def grams(unit: Int) {imm g_chunk, imm q, imm n, imm dp_, imm gp}:
        for cell in range(unit * g_chunk, min((unit + 1) * g_chunk, q * q)):  # this task's Gram cells
            gram_body(cell, dp_, n, q, q, gp)

    host_parallelize(grams, g_units)
    var c_par = _par(q * d, 2 * q * d * n)
    var c_units = c_par[0]
    var c_chunk = c_par[1]

    def crosses(unit: Int) {imm c_chunk, imm q, imm d, imm n, imm dp_, imm yp, imm cp}:
        for cell in range(unit * c_chunk, min((unit + 1) * c_chunk, q * d)):  # this task's (column, feature) cells
            cross_body(cell, dp_, yp, n, q, q, d, cp)

    host_parallelize(crosses, c_units)
    var lower = combat_factor(gram, q)
    var overlap = combat_rank_check(gram, lower, q, b, spec.has_ref, ref_i, n)
    work.overlap = overlap[0]
    work.overlap_col = overlap[1]
    var lp = cw(lower)
    var bp_ = cw(work.b_hat)
    var f_par = _par(d, 2 * d * n * q)  # the heaviest split over the features: the pooled variance, n rows of q terms
    var f_units = f_par[0]
    var f_chunk = f_par[1]

    def solves(unit: Int) {imm f_chunk, imm d, imm q, imm lp, imm cp, imm bp_}:
        for f in range(unit * f_chunk, min((unit + 1) * f_chunk, d)):  # this task's features
            solve_body(f, lp, cp, q, d, bp_)

    host_parallelize(solves, f_units, 2 * d * q * q)
    # the grand mean and the pooled variance
    var counts = combat_batch_counts(des)
    var cnp = cw(counts)
    var grp = cw(work.grand)
    var has_ref = spec.has_ref

    def grands(unit: Int) {imm f_chunk, imm d, imm b, imm bp_, imm cnp, imm n, imm has_ref, imm ref_i, imm grp}:
        for f in range(unit * f_chunk, min((unit + 1) * f_chunk, d)):  # this task's features
            grand_body(f, bp_, d, b, cnp, n, has_ref, ref_i, grp)

    host_parallelize(grands, f_units, 10 * d * b)
    var vrows = combat_varpool_rows(des, has_ref, ref_i)
    var vcount = (Int(des.bounds[ref_i + 1]) - Int(des.bounds[ref_i])) if has_ref else n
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
    var bg_par = _par(b * b, 2 * b * b * n)
    var bg_units = bg_par[0]
    var bg_chunk = bg_par[1]

    def bgrams(unit: Int) {imm bg_chunk, imm b, imm q, imm n, imm dp_, imm bgp}:
        for cell in range(unit * bg_chunk, min((unit + 1) * bg_chunk, b * b)):  # this task's Gram cells
            gram_body(cell, dp_, n, q, b, bgp)

    host_parallelize(bgrams, bg_units)
    var bc_par = _par(b * d, 2 * b * d * n)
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

    host_parallelize(bsolves, f_units, 2 * d * b * b)
    var dhp = cw(work.delta_hat)
    var op = ci(des.order)
    var bnp = ci(des.bounds)

    def deltas(unit: Int) {imm bc_chunk, imm b, imm d, imm sp, imm op, imm bnp, imm dhp, imm mean_only}:
        for cell in range(unit * bc_chunk, min((unit + 1) * bc_chunk, b * d)):  # this task's (batch, feature) cells
            if mean_only:
                dhp[unsafe_offset=cell] = dw(1.0)
            else:
                delta_body(cell, sp, op, bnp, d, dhp)

    # (a cell reads its own batch's rows, so a feature's b cells read the n rows once)
    host_parallelize(deltas, bc_units, b * d if mean_only else d * (6 * n + 20 * b))
    var gbp = cw(work.gamma_bar)
    var t2p = cw(work.t2)
    var ap = cw(work.a_prior)
    var bpp = cw(work.b_prior)
    var j_par = _par(b, 24 * b * d)  # the convergence test: two ratios a feature; the priors: two means and variances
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
                gsp[unsafe_offset=cell] = ghp[unsafe_offset=cell]
                dsp[unsafe_offset=cell] = dhp[unsafe_offset=cell]

        host_parallelize(copies, bc_units, 4 * b * d)
    elif spec.parametric and mean_only:

        def means(unit: Int) {imm bc_chunk, imm b, imm d, imm ghp, imm gbp, imm t2p, imm gsp, imm dsp}:
            for cell in range(unit * bc_chunk, min((unit + 1) * bc_chunk, b * d)):  # this task's cells
                eb_mean_only_body(cell, d, ghp, gbp, t2p, gsp, dsp)

        host_parallelize(means, bc_units, 16 * b * d)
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
        var step_work = d * (4 * n + 40 * b)  # one step: each batch's rows read once, two divisions a cell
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

            host_parallelize(steps, bc_units, step_work)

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
        # its own cut: a cell reads its batch's rows once for every other feature, twice over (the largest likelihood,
        # then the weights), with a logarithm or an exponential each: d times the work of the splits above, which
        # held 2000 features of 50 rows to one thread
        var np_par = _par(b * d, 2 * d * d * (4 * n + 64 * b))
        var np_units = np_par[0]
        var np_chunk = np_par[1]

        def nonparams(unit: Int) {imm np_chunk, imm b, imm d, imm sp, imm op, imm bnp, imm ghp, imm dhp, imm two_pi,
                                  imm gsp, imm dsp}:
            for cell in range(unit * np_chunk, min((unit + 1) * np_chunk, b * d)):  # this task's cells
                nonparam_body(cell, sp, op, bnp, d, ghp, dhp, two_pi, gsp, dsp)

        host_parallelize(nonparams, np_units)
    if spec.has_ref:
        # every form, eb=False included (neuroCombat's find_non_eb_adjustments sets them too): the reference column
        # is all ones, so a non-reference row's adjustment adds gamma*_ref, which must be 0
        for f in range(d):  # small-loop(d features: the reference batch's gamma* = 0, delta* = 1)
            work.gamma_star[ref_i * d + f] = dw(0.0)
            work.delta_star[ref_i * d + f] = dw(1.0)
    _ = len(gram)
    _ = len(cross)
    _ = len(lower)
    _ = len(counts)
    _ = len(vrows)
    _ = len(bgram)
    _ = len(bcross)
    _ = len(blower)


def _host_standardize(des: CombatDesign, mut work: CombatWork):
    """The fit's own standardization (B, the grand mean and the pooled variance in `work`)."""
    _host_standardize_at(des, work, cw(work.b_hat), cw(work.grand), cw(work.var_pooled))


def _host_standardize_at(des: CombatDesign, mut work: CombatWork, bp_: DP, grp: DP, vpp: DP):
    """The covariates' mean and the standardized data with B, the grand mean and the pooled variance at `bp_`, `grp`
    and `vpp` (a fit's own words, or a transform's fitted blocks read in place), into `work`, across the host cores."""
    var n = des.n
    var d = des.d
    var q = des.q
    var b = des.b
    var dp_ = cw(des.design)
    var yp = cw(des.y)
    var mdp = cw(work.mod_mean)
    var sp = cw(work.s)
    var nd_par = _par(n * d, n * d * (2 * (q - b) + 32))  # the covariates' terms; a root and a division
    var nd_units = nd_par[0]
    var nd_chunk = nd_par[1]

    def mods(unit: Int) {imm nd_chunk, imm n, imm d, imm q, imm b, imm dp_, imm bp_, imm mdp, imm yp, imm grp, imm vpp,
                         imm sp}:
        for cell in range(unit * nd_chunk, min((unit + 1) * nd_chunk, n * d)):  # this task's (row, feature) cells
            modmean_body(cell, dp_, bp_, q, d, b, mdp)
            standardize_body(cell, yp, grp, mdp, vpp, d, sp)

    if n * d > 0:
        host_parallelize(mods, nd_units)


def _host_adjust_at(des: CombatDesign, work: CombatWork, gsp: DP, dsp: DP, vpp: DP, grp: DP, has_ref: Bool,
                    ref_i: Int, dst: Int):
    """The harmonized features (float32, rows x features) into `dst`, across the host cores; gamma.star, delta.star,
    var.pooled and the grand mean at the given words (the fit's, or a transform's fitted blocks read in place)."""
    var n = des.n
    var d = des.d
    var q = des.q
    var b = des.b
    var sp = cw(work.s)
    var dp_ = cw(des.design)
    var mdp = cw(work.mod_mean)
    var cp = ci(des.code)
    var yp = cw(des.y)
    var op = FP(unsafe_from_address=dst)
    var nd_par = _par(n * d, n * d * (2 * b + 48))  # the batches' terms; two roots, a division, two integer ones
    var nd_units = nd_par[0]
    var nd_chunk = nd_par[1]

    def adjust(unit: Int) {imm nd_chunk, imm n, imm d, imm q, imm b, imm sp, imm dp_, imm gsp, imm dsp, imm vpp,
                           imm grp, imm mdp, imm cp, imm has_ref, imm ref_i, imm yp, imm op}:
        for cell in range(unit * nd_chunk, min((unit + 1) * nd_chunk, n * d)):  # this task's cells
            adjust_body(cell, sp, dp_, q, b, d, gsp, dsp, vpp, grp, mdp, cp, has_ref, ref_i, yp, op)

    if n * d > 0:
        host_parallelize(adjust, nd_units)


# ================================================================ fit and transform


def _ref_index(spec: CombatSpec, batches: List[Float64]) raises -> Int:
    if not spec.has_ref:
        return -1
    # the labels are the float32 table's values widened; the reference label is compared as the table holds it (a
    # ref_batch of 0.1 names the site column's float32(0.1), never refused for the rounding)
    var want = Float64(Float32(spec.ref_label))
    for j in range(len(batches)):  # small-loop(batches)
        if batches[j] == want:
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
            dst[unsafe_offset=i] = src[unsafe_offset=i]

    if count > 0:
        host_parallelize(copy, units)
    return out^


# `_words_of` (a fitted block copied into words at every transform call) is removed (lane design-choices, decision 5):
# the transform reads the fitted blocks in place (`combat_transform_on`, `_words_at`).


def combat_fit(table: Int, n: Int, c: Int, spec: CombatSpec, host: Bool) raises -> CombatModel:
    """neuroCombat's fit on the table (module note), on the host column or the GPU column. (A table in a slot of the
    device: combat/combat_there.mojo.)"""
    if n < 2:
        raise Error(COMBAT_SUBJECTS_TEXT)
    combat_check_finite(table, n, c)
    var layout = combat_layout(spec, c)
    var labels = combat_labels(table, n, layout)
    var ref_i = combat_reference(spec, layout, labels[0])
    var des = combat_design(table, n, layout, labels[0], labels[1], labels[2], spec.has_ref, ref_i)
    return combat_fit_design(des, spec, layout, labels[0], labels[1], labels[2], ref_i, host)


def combat_reference(spec: CombatSpec, layout: CombatLayout, batches: List[Float64]) raises -> Int:
    """The reference batch's number (-1: none), and a fit's refusals of a table by its batches and its features."""
    if len(batches) < 2:
        raise Error("ValueError: ComBat: the table holds one batch; harmonization needs at least two")
    var ref_i = _ref_index(spec, batches)
    if spec.eb and len(layout.features) < 2:
        raise Error("ValueError: ComBat: empirical Bayes pools each site's effects over the features and needs at least"
            + " two feature columns (the table has " + String(len(layout.features)) + "); use eb=False")
    return ref_i


def combat_fit_design(des: CombatDesign, spec: CombatSpec, layout: CombatLayout, batches: List[Float64],
                      levels: List[Float64], level_counts: List[Float64], ref_i: Int, host: Bool) raises -> CombatModel:
    """The fit of the design words `des` of a table whose labels are `batches`, `levels` and `level_counts`."""
    var n = des.n
    var b = des.b
    # a batch of one subject has no within-batch variance: mean_only (R sva ComBat's rule; neuroCombat has none and
    # returns NaN variances there)
    var mean_only = spec.mean_only
    for j in range(b):  # small-loop(batches)
        if Int(des.bounds[j + 1]) - Int(des.bounds[j]) < 2:
            mean_only = True
    if des.q > n:
        raise Error(COMBAT_CONFOUNDED_TEXT)
    var work = CombatWork(n, des.d, des.q, b)
    if host:
        _host_fit(des, spec, mean_only, ref_i, work)
    else:
        comptime if _CPU_COLUMN:  # the CPU library has no accelerator target: the device arm is not instantiated
            raise Error("RuntimeError: mojolearn core: the CPU column holds no device path")
        else:
            combat_fit_device_steps(des, spec, mean_only, ref_i, work)
    var m = CombatModel()
    var d = des.d
    m.d = d
    m.b = b
    m.q = des.q
    m.n = n
    m.scalars[COMBAT_S_FEATURES] = Float64(d)
    m.scalars[COMBAT_S_BATCHES] = Float64(b)
    m.scalars[COMBAT_S_DESIGN] = Float64(des.q)
    m.scalars[COMBAT_S_LEVELS] = Float64(len(levels))
    m.scalars[COMBAT_S_CONTINUOUS] = Float64(len(layout.continuous))
    m.scalars[COMBAT_S_ROWS] = Float64(n)
    m.scalars[COMBAT_S_REF] = Float64(ref_i)
    m.scalars[COMBAT_S_EB] = 1.0 if spec.eb else 0.0
    m.scalars[COMBAT_S_PARAMETRIC] = 1.0 if spec.parametric else 0.0
    m.scalars[COMBAT_S_MEAN_ONLY] = 1.0 if mean_only else 0.0
    m.scalars[COMBAT_S_ITERATIONS] = Float64(work.iterations)
    m.scalars[COMBAT_S_OVERLAP] = work.overlap
    m.scalars[COMBAT_S_OVERLAP_COL] = Float64(work.overlap_col)
    m.batches = batches.copy()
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
    m.levels = levels.copy()
    m.level_counts = level_counts.copy()
    m.mod_mean = _f64_of(work.mod_mean, n * d)
    return m^


@always_inline
def _words_at(values: List[Float64]) -> DP:
    """A fitted float64 block read in place as its words (the same bits: `_f64_of` stored them bit for bit)."""
    return DP(unsafe_from_address=Int(values.unsafe_ptr()))


def combat_transform(model: CombatModel, spec: CombatSpec, table: Int, n: Int, c: Int, dst: Int, host: Bool) raises:
    """The fitted parameters applied to a table of the fit's layout (module note, TRANSFORM): rows x features
    float32 into `dst`. The model's blocks are read in place (`combat_transform_blocks`)."""
    combat_transform_on(model.d, model.q, model.b, Int(model.scalars[COMBAT_S_REF]), model.batches, model.levels,
                        model.level_counts, model.b_hat, model.grand_mean, model.var_pooled, model.gamma_star,
                        model.delta_star, spec, table, n, c, dst, host)


def combat_transform_blocks(blocks: List[List[Float64]], spec: CombatSpec, table: Int, n: Int, c: Int, dst: Int,
                            host: Bool) raises:
    """`combat_transform` on a state's fitted blocks in EXPORT order (biomed/biomed_member.mojo `_combat_blocks`: 0
    the scalars, 1 batches, 2 var.pooled, 3 the grand mean, 4 B.hat, 5 gamma.star, 6 delta.star, 14 the levels, 15
    their counts), read in place. Lane design-choices (decision 5; care-signal design choice): every transform call
    copied eight blocks into a model and converted five of them to words; the blocks ARE the fitted words (kept with
    the state at the fit or the import), so nothing is copied or converted per call."""
    ref scalars = blocks[0]
    combat_transform_on(Int(scalars[COMBAT_S_FEATURES]), Int(scalars[COMBAT_S_DESIGN]),
                        Int(scalars[COMBAT_S_BATCHES]), Int(scalars[COMBAT_S_REF]), blocks[1], blocks[14], blocks[15],
                        blocks[4], blocks[3], blocks[2], blocks[5], blocks[6], spec, table, n, c, dst, host)


def combat_transform_on(d: Int, q: Int, b: Int, ref_i: Int, batches: List[Float64], levels: List[Float64],
                        level_counts: List[Float64], b_hat: List[Float64], grand_mean: List[Float64],
                        var_pooled: List[Float64], gamma_star: List[Float64], delta_star: List[Float64],
                        spec: CombatSpec, table: Int, n: Int, c: Int, dst: Int, host: Bool) raises:
    """The transform on fitted lists read in place (borrowed, never copied)."""
    combat_check_finite(table, n, c)
    var layout = combat_layout(spec, c)
    combat_same_features(layout, d)
    var des = combat_design(table, n, layout, batches, levels, level_counts, ref_i >= 0, ref_i)
    combat_transform_design(des, q, ref_i, b_hat, grand_mean, var_pooled, gamma_star, delta_star, dst, host)


def combat_same_features(layout: CombatLayout, d: Int) raises:
    if len(layout.features) != d:
        raise Error("ValueError: ComBat: the table has " + String(len(layout.features)) + " feature columns; the fit"
            + " had " + String(d))


def combat_transform_design(des: CombatDesign, q: Int, ref_i: Int, b_hat: List[Float64], grand_mean: List[Float64],
                            var_pooled: List[Float64], gamma_star: List[Float64], delta_star: List[Float64], dst: Int,
                            host: Bool) raises:
    """The fitted lists applied to the design words `des` of a table (`dst`: a host address, or a slot's word)."""
    var n = des.n
    var d = des.d
    var has_ref = ref_i >= 0
    if des.q != q:
        raise Error("ValueError: ComBat: the table's covariates do not match the fit's design")
    if host:
        # the transform's own words only (mod.mean and the standardized data, n x d); the fitted ones read in place
        var work = CombatWork(n, d, 0, 0)
        _host_standardize_at(des, work, _words_at(b_hat), _words_at(grand_mean), _words_at(var_pooled))
        _host_adjust_at(des, work, _words_at(gamma_star), _words_at(delta_star), _words_at(var_pooled),
                        _words_at(grand_mean), has_ref, ref_i, dst)
    else:
        comptime if _CPU_COLUMN:  # the CPU library has no accelerator target: the device arm is not instantiated
            raise Error("RuntimeError: mojolearn core: the CPU column holds no device path")
        else:
            combat_transform_device_steps(des, Int(b_hat.unsafe_ptr()), Int(grand_mean.unsafe_ptr()),
                                          Int(var_pooled.unsafe_ptr()), Int(gamma_star.unsafe_ptr()),
                                          Int(delta_star.unsafe_ptr()), has_ref, ref_i, dst)
    _ = len(b_hat)  # read in place through the words above
    _ = len(grand_mean)
    _ = len(var_pooled)
    _ = len(gamma_star)
    _ = len(delta_star)
