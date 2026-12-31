# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ComBat's settings and the words a fit or a transform runs on (lane NEW-BIOMED, 2026-12-06), shared by the host
driver (combat/combat.mojo) and the device driver (combat/combat_device.mojo) so neither imports the other; and the
fit's once-per-fit host steps both columns take: the Cholesky factors of the q x q and b x b Gram matrices and the
d-sized median of the nonzero pooled variances (combat/combat.mojo module note). No module state.
"""
from core.d64_words import dw, dv
from survival.common import F64P, I32P, sort_ids
from survival.cox import cholesky, identity_ids, narrow_ids
from combat.combat_body import DP, IP

#: `it_sol` has no iteration bound; this one only stops a batch that would never converge (a NaN-free cycle)
comptime COMBAT_MAX_ITERATIONS = 100000

#: `combat_rank_check`'s relative pivot bound: a covariate whose residual after the sites is at most this share of its
#: spread is confounded (float64 rounding leaves ~1e-16 of an exact deficiency; six orders of margin)
comptime COMBAT_RANK_TOL = 1.0e-10

comptime COMBAT_CONFOUNDED_TEXT = "ValueError: ComBat: the design is not of full rank: the batches are confounded with a covariate (a categorical covariate whose levels coincide with the sites, or a covariate that is a combination of the site indicators), so a site effect cannot be told apart from the covariate's effect; remove that covariate or the confounded sites"


struct CombatSpec(Copyable, Movable):
    """The constructor's settings (the NEW words)."""
    var batch_col: Int
    var eb: Bool
    var parametric: Bool
    var mean_only: Bool
    var has_ref: Bool
    var ref_label: Float64
    var categorical: List[Int]     # the categorical covariates' columns, in the order given (neuroCombat's list)
    var continuous: List[Int]      # the continuous covariates' columns, in the order given

    def __init__(out self):
        self.batch_col = 0
        self.eb = True
        self.parametric = True
        self.mean_only = False
        self.has_ref = False
        self.ref_label = 0.0
        self.categorical = List[Int]()
        self.continuous = List[Int]()


struct CombatTable(Movable):
    """A TABLE THAT LIES IN A SLOT OF THE DEVICE (combat/combat_there.mojo): what combat/combat_device.mojo makes Y, the
    design, the codes and the rows' grouping from where they lie. `word`: the table's address word (0: a host table, whose
    words `CombatDesign`'s lists hold)."""
    var word: Int
    var c: Int
    var features: List[Int32]
    var continuous: List[Int32]
    #: the batch column's int32 codes, then each categorical column's: the address words of their slots, and what each code
    #: means (the batch's number; the level's number among the column's)
    var codes: List[Int]
    var places: List[List[Int32]]
    #: the design column of each categorical column's second level, and of the first continuous column
    var level_at: List[Int]
    var continuous_at: Int

    def __init__(out self):
        self.word = 0
        self.c = 0
        self.features = List[Int32]()
        self.continuous = List[Int32]()
        self.codes = List[Int]()
        self.places = List[List[Int32]]()
        self.level_at = List[Int]()
        self.continuous_at = 0


struct CombatDesign(Movable):
    """The words a fit or a transform runs on: Y (n x d), the design (n x q), each row's batch code, the rows grouped
    by batch (`order`) with the batches' bounds (b + 1). `there`: a table in a slot, whose words but the bounds the device
    makes."""
    var there: CombatTable
    var n: Int
    var d: Int
    var q: Int
    var b: Int
    var y: List[UInt64]
    var design: List[UInt64]
    var code: List[Int32]
    var order: List[Int32]
    var bounds: List[Int32]

    def __init__(out self):
        self.there = CombatTable()
        self.n = 0
        self.d = 0
        self.q = 0
        self.b = 0
        self.y = List[UInt64]()
        self.design = List[UInt64]()
        self.code = List[Int32]()
        self.order = List[Int32]()
        self.bounds = List[Int32]()


struct CombatWork(Movable):
    """The fit's intermediate and fitted words on the host (the device column downloads its results into them)."""
    var b_hat: List[UInt64]
    var grand: List[UInt64]
    var var_pooled: List[UInt64]
    var mod_mean: List[UInt64]
    var s: List[UInt64]
    var gamma_hat: List[UInt64]
    var delta_hat: List[UInt64]
    var gamma_bar: List[UInt64]
    var t2: List[UInt64]
    var a_prior: List[UInt64]
    var b_prior: List[UInt64]
    var gamma_star: List[UInt64]
    var delta_star: List[UInt64]
    var iterations: Int
    #: `combat_rank_check`: the largest share of a covariate column explained by the sites (and the covariates before
    #: it), and that column's design index (-1: no covariate)
    var overlap: Float64
    var overlap_col: Int

    def __init__(out self, n: Int, d: Int, q: Int, b: Int):
        self.b_hat = List[UInt64](length=max(q * d, 1), fill=0)
        self.grand = List[UInt64](length=max(d, 1), fill=0)
        self.var_pooled = List[UInt64](length=max(d, 1), fill=0)
        self.mod_mean = List[UInt64](length=max(n * d, 1), fill=0)
        self.s = List[UInt64](length=max(n * d, 1), fill=0)
        self.gamma_hat = List[UInt64](length=max(b * d, 1), fill=0)
        self.delta_hat = List[UInt64](length=max(b * d, 1), fill=0)
        self.gamma_bar = List[UInt64](length=max(b, 1), fill=0)
        self.t2 = List[UInt64](length=max(b, 1), fill=0)
        self.a_prior = List[UInt64](length=max(b, 1), fill=0)
        self.b_prior = List[UInt64](length=max(b, 1), fill=0)
        self.gamma_star = List[UInt64](length=max(b * d, 1), fill=0)
        self.delta_star = List[UInt64](length=max(b * d, 1), fill=0)
        self.iterations = 0
        self.overlap = 0.0
        self.overlap_col = -1


@always_inline
def cw(values: List[UInt64]) -> DP:
    return DP(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def ci(values: List[Int32]) -> IP:
    return IP(unsafe_from_address=Int(values.unsafe_ptr()))


def combat_factor(gram: List[UInt64], m: Int) raises -> List[UInt64]:
    """The lower Cholesky factor of an m x m Gram matrix of words (float64 on the host, once per fit, the q x q and
    b x b solves' one serial step: the same factor for both columns), refused in the confounding words when the
    matrix is not positive definite."""
    var a = List[Float64](length=max(m * m, 1), fill=0.0)
    for i in range(m * m):  # small-loop(m x m words)
        a[i] = dv(gram[i])
    var lower = List[Float64]()
    try:
        lower = cholesky(a, m)
    except:
        raise Error(COMBAT_CONFOUNDED_TEXT)
    var out = List[UInt64](length=max(m * m, 1), fill=0)
    for i in range(m * m):  # small-loop(m x m words)
        out[i] = dw(lower[i])
    return out^


def combat_rank_check(gram: List[UInt64], lower: List[UInt64], q: Int, b: Int, has_ref: Bool, ref_i: Int,
                      n: Int) raises -> Tuple[Float64, Int]:
    """The design's confounding, from the q x q Gram matrix and its Cholesky factor (once per fit, q-sized; both
    columns call it on the same words). The batch columns come first and span the intercept (the indicators sum to
    one per row; with ref_batch the reference column is all ones), so for a covariate column k >= b the squared pivot
    L_kk^2 is its residual sum of squares after the site indicators and the covariates before it, and
    SS_k = G_kk - s_k^2 / n its sum of squares about its mean (s_k its column sum: G[k, ref] with ref_batch, else
    sum_{j < b} G[k, j]). r2_k = 1 - L_kk^2 / SS_k is the share of the covariate explained by the sites.

    REFUSED (COMBAT_CONFOUNDED_TEXT) when some covariate has L_kk^2 <= COMBAT_RANK_TOL SS_k (or SS_k is 0: a covariate
    constant over the table is the sum of the site indicators): full confounding. An exact rank deficiency leaves a
    pivot of float64 rounding size (on the order of 1e-16 SS_k; the plain Cholesky only refuses a pivot <= 0, and
    3 - (3 / sqrt 3)^2 is +4.4e-16), so the test is relative, with a margin of six orders over rounding.
    RETURNED otherwise: the largest r2_k and its design column (-1 and 0.0 without covariates): PARTIAL confounding,
    published as the fit's `site_covariate_r2_` diagnostic (a value near 1 means the covariate is nearly determined by
    the site and its preserved effect rests on little overlap between sites)."""
    var best = 0.0
    var best_col = -1
    for k in range(b, q):  # small-loop(the covariate columns of the design)
        var gkk = dv(gram[k * q + k])
        var s = 0.0
        if has_ref:
            s = dv(gram[k * q + ref_i])
        else:
            for j in range(b):  # small-loop(the batch columns)
                s += dv(gram[k * q + j])
        var ss = gkk - s * s / Float64(n)
        var piv = dv(lower[k * q + k])
        var resid = piv * piv
        if not (ss > 0.0) or resid <= COMBAT_RANK_TOL * ss:
            raise Error(COMBAT_CONFOUNDED_TEXT)
        var r2 = 1.0 - resid / ss
        if best_col < 0 or r2 > best:
            best = r2
            best_col = k
    return (max(best, 0.0), best_col)


def combat_fix_zero_variance(mut var_pooled: List[UInt64], d: Int):
    """A feature whose pooled variance is exactly 0 takes the median of the nonzero ones (combat/combat.mojo module
    note): a d-sized host step that sorts only when such a feature exists."""
    var any_zero = False
    var nonzero = List[Float64]()
    for f in range(d):  # small-loop(d features: one compare each)
        var v = dv(var_pooled[f])
        if v == 0.0:
            any_zero = True
        else:
            nonzero.append(v)
    if not any_zero or len(nonzero) == 0:
        return
    var m = len(nonzero)
    var ids = sort_ids(F64P(unsafe_from_address=Int(nonzero.unsafe_ptr())), m)
    var med = nonzero[ids[m // 2]] if m % 2 == 1 else (nonzero[ids[m // 2 - 1]] + nonzero[ids[m // 2]]) / 2.0
    for f in range(d):  # small-loop(d features)
        if dv(var_pooled[f]) == 0.0:
            var_pooled[f] = dw(med)


def combat_varpool_rows(des: CombatDesign, has_ref: Bool, ref_i: Int) -> List[Int32]:
    """The rows the pooled variance folds over: every row, or the reference batch's rows (in row order)."""
    if not has_ref:
        return narrow_ids(identity_ids(des.n))
    var lo = Int(des.bounds[ref_i])
    var hi = Int(des.bounds[ref_i + 1])
    var rows = List[Int32](length=max(hi - lo, 1), fill=Int32(0))
    for t in range(lo, hi):  # small-loop(the reference batch's rows: a copy of their indices)
        rows[t - lo] = des.order[t]
    return rows^


def combat_batch_counts(des: CombatDesign) -> List[UInt64]:
    """Each batch's row count as a word (the grand mean's weights)."""
    var counts = List[UInt64](length=max(des.b, 1), fill=0)
    for j in range(des.b):  # small-loop(batches)
        counts[j] = dw(Float64(Int(des.bounds[j + 1]) - Int(des.bounds[j])))
    return counts^
