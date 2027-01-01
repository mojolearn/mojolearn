# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""INSTRUMENTAL VARIABLES: y = X beta + e with X = [exog, endog], and Z = [exog, instruments] that e does not depend on (lane w1363,
2026-12-31). One solver for two-stage least squares, limited information maximum likelihood and the generalized method of moments;
with no endogenous column it is ordinary least squares.

Z = Q R with Q's columns orthonormal (causalx/steps.mojo cx_basis), A = Q'X, b = Q'y, E = X - Q A, f = y - Q b. Nothing but products
with Q and the factors of A is formed, so no square of Z or X loses half the digits.

  two-stage   the least squares of A beta = b: A = U S, beta = S^-1 U'b
  k-class     (A'A - (kappa - 1) E'E) beta = A'b - (kappa - 1) E'f. In the factors of A, with F = E S^-1 and T = I - (kappa - 1) F'F:
              beta = S^-1 T^-1 (U'b - (kappa - 1) F'f). kappa = 1 is two-stage least squares, 0 ordinary least squares
  LIML        kappa = the least eigenvalue of (Y' M_Z Y)^-1 (Y' M_exog Y), Y = [y, endog], less fuller / (n - columns of Z); exactly 1
              where there are as many instruments as endogenous columns
  GMM         the least squares of W^(1/2) A beta = W^(1/2) b with W^-1 = the sum of the products of the moments q_i e_i, e the residual
              of the step before, the first one two-stage least squares'

COVARIANCE. beta - beta_0 = P' Q'e for a (columns of Z, columns of X) matrix P, so row i's part is e_i q_i' P: the robust covariance is
the sum of the products of these parts, the clustered one that of their sums by cluster, the unadjusted one s2 (S^-1 T^-1 S^-T).
debiased takes n - k in the place of n.

TESTS. Of each endogenous column the partial F and R^2 of the instruments in the first stage; of all together Cragg and Donald's
statistic, the least eigenvalue of the same ratio; Sargan's n e'QQ'e / e'e and the J of the method of moments, both chi-squared of
the instruments beyond those needed.

THE HOST reads a few numbers a coefficient: the p-values are made there from them (core/tails64.mojo, one body on every column).
CARE: once a fit; the loop is the method of moments' own steps. State: none. Unsafe memory operations: none."""
from std.math import isfinite
from core.d64_words import dv, dw
from core.tails64 import chi2_sf, inf64, nan64, normal_sf2
from core.tails_d64 import d_fdtrc, d_student_sf2
from causalx.groups import CxGroups, cx_groups, cx_sums
from causalx.steps import (
    cx_basis, cx_errors, cx_factor, cx_field, cx_least_value, cx_number, cx_numbers, cx_ones, cx_outside, cx_product, cx_ratio, cx_refused,
    cx_root, cx_solved, cx_spread, cx_squares, cx_whole,
)
from decomposition.planar_kit import MxIntPtr
from decomposition.tri_wave_run import Planar
from dmd.steps import dm_words as cx_words
from x_decomp.cells import OP_SQRT
from x_decomp.linalg_ops_kit_run import LinKit, OP_DIV, OP_MUL, OP_SCALE, OP_SUB

comptime IV_TWO_STAGE = 0
comptime IV_LIML = 1
comptime IV_GMM = 2

comptime IV_UNADJUSTED = 0
comptime IV_ROBUST = 1
comptime IV_CLUSTERED = 2


struct IvAsk(Copyable, Movable):
    """The settings of one fit."""
    var who: String
    var method: Int
    #: of the two k-class fits: the kappa the caller gave, read where `kappa_given`
    var kappa: Float64
    var kappa_given: Bool
    var fuller: Float64
    var cov: Int
    var debiased: Bool
    var group_debias: Bool
    #: of the method of moments: how its weight is made, the most weights, and where the steps end
    var weight: Int
    var iter_limit: Int
    var tol: Float64

    def __init__(out self, var who: String):
        self.who = who^
        self.method = IV_TWO_STAGE
        self.kappa = 1.0
        self.kappa_given = True
        self.fuller = 0.0
        self.cov = IV_ROBUST
        self.debiased = False
        self.group_debias = False
        self.weight = IV_ROBUST
        self.iter_limit = 2
        self.tol = 1e-4


struct IvData(Movable):
    """The arrays of one fit on the kit, -1 for one that is not given."""
    var y: Int
    var exog: Int
    var endog: Int
    var instruments: Int
    var weights: Int
    var clusters: Int

    def __init__(out self, y: Int, exog: Int, endog: Int, instruments: Int, weights: Int, clusters: Int):
        self.y = y
        self.exog = exog
        self.endog = endog
        self.instruments = instruments
        self.weights = weights
        self.clusters = clusters


struct IvMade(Movable):
    """What a fit found. Matrices of the kit: params (k, 1), cov (k, k), errors (1, k), tstats (1, k), resids and fitted (n, 1)."""
    var params: Int
    var cov: Int
    var errors: Int
    var tstats: Int
    var resids: Int
    var fitted: Int
    var s2: Float64
    var kappa: Float64
    var rsquared: Float64
    var df_resid: Int
    var iterations: Int
    var overidentified: Int
    var overstat: Float64
    var partial: List[Float64]
    var first: List[Float64]
    var first_p: List[Float64]
    var weakest: Float64

    def __init__(out self):
        self.params = -1
        self.cov = -1
        self.errors = -1
        self.tstats = -1
        self.resids = -1
        self.fitted = -1
        self.s2 = 0.0
        self.kappa = nan64()
        self.rsquared = nan64()
        self.df_resid = 0
        self.iterations = 0
        self.overidentified = 0
        self.overstat = nan64()
        self.partial = List[Float64]()
        self.first = List[Float64]()
        self.first_p = List[Float64]()
        self.weakest = nan64()


def cx_f_sf(f: Float64, top: Float64, low: Float64) -> Float64:
    """P(F > f) of Fisher's F with `top` and `low` degrees of freedom."""
    if f != f or low <= 0.0:
        return nan64()
    if f == inf64():
        return 0.0
    return dv(d_fdtrc(dw(top), dw(low), dw(f)))


def cx_pvalues(tstats: List[Float32], dof: Int, student: Bool) -> List[Float64]:
    """The two-sided p-values of a few statistics: Student's with dof degrees of freedom, or the normal law's."""
    var made = List[Float64](capacity=len(tstats))
    for j in range(len(tstats)):  # small-loop(the coefficients)
        var t = Float64(tstats[j])
        made.append(dv(d_student_sf2(dw(Float64(dof)), dw(t))) if student else normal_sf2(t))
    return made^


def _beside(mut kit: LinKit, x: Int, y: Int) raises -> Int:
    """[x, y], either one absent."""
    if x < 0:
        return y
    return kit.hstack2(x, y) if y >= 0 else x


def _root_weights(mut kit: LinKit, w: Int, who: String) raises -> Int:
    """The square roots of the weights over their mean."""
    var least = -Float64(kit.max_word(kit.ew(OP_SCALE, w, scalar=-1.0)))
    if not (least > 0.0):
        raise cx_refused(who, "weights must be positive, got " + String(least))
    var mean = Float64(kit.total_word(w)) / Float64(kit.n(w))
    return kit.ew(OP_SQRT, kit.ew(OP_SCALE, w, scalar=1.0 / mean))


def _meat[DEVICE: Bool](mut kit: LinKit, parts: Int, groups: CxGroups, clustered: Bool, mut held: List[Planar]) raises -> Int:
    """The rows whose products are summed: the parts themselves, or their sums by cluster."""
    if not clustered:
        return parts
    return cx_sums[DEVICE](kit, groups, kit.take_rows(parts, groups.order), held)


def iv_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, data: IvData, ask: IvAsk, mut held: List[Planar]) raises -> IvMade:
    """The fit of the module note."""
    var who = ask.who
    var made = IvMade()
    var n = kit.r(data.y)
    var has_endog = data.endog >= 0
    if has_endog and data.instruments < 0:
        raise cx_refused(who, "endog needs instruments")
    if data.exog < 0 and not has_endog:
        raise cx_refused(who, "exog or endog is required")
    var y = data.y
    var exog = data.exog
    var endog = data.endog
    var instruments = data.instruments if has_endog else -1
    var root = -1
    if data.weights >= 0:
        root = _root_weights(kit, data.weights, who)
        y = kit.ew(OP_MUL, y, root)
        if exog >= 0:
            exog = kit.ew(OP_MUL, exog, root)
        if has_endog:
            endog = kit.ew(OP_MUL, endog, root)
            instruments = kit.ew(OP_MUL, instruments, root)
    var x = _beside(kit, exog, endog)
    var z = _beside(kit, exog, instruments)
    var k = kit.c(x)
    var l = kit.c(z)
    if l < k:
        raise cx_refused(who, String(kit.c(instruments)) + " instruments cannot identify " + String(kit.c(endog))
            + " endogenous columns: as many are needed")
    if n <= l:
        raise cx_refused(who, String(n) + " rows are too few for " + String(l) + " exogenous columns and instruments")
    made.df_resid = n - k
    var clustered = ask.cov == IV_CLUSTERED or (ask.method == IV_GMM and ask.weight == IV_CLUSTERED)
    if clustered and data.clusters < 0:
        raise cx_refused(who, "a clustered covariance needs clusters, a number a row")
    var groups = CxGroups(-1, -1, -1, 0, n)
    if clustered:
        groups = cx_groups[DEVICE](kit, data.clusters, held)
        if groups.count < 2:
            raise cx_refused(who, "clusters names one cluster: two or more are needed")
    var q = cx_basis[DEVICE](a, kit, z, who, String("[exog, instruments]"), held)
    var reduced = kit.mm(q.u, x, ta=True)  # A
    var seen = kit.mm(q.u, y, ta=True)  # b
    var own = cx_basis[DEVICE](a, kit, reduced, who, String("the part of [exog, endog] that the instruments explain"), held)
    # the first fit: two-stage least squares, or of the k-class
    var inner = kit.mm(own.u, seen, ta=True)
    var turn = own.back  # S^-1 T^-1
    var exog_own = -1  # exog's orthonormal columns, made where the fit first asks for them (`_exogenous`)
    made.kappa = 1.0
    if ask.method != IV_GMM:
        if not ask.kappa_given:
            made.kappa = _liml_kappa[DEVICE](a, kit, y, endog, exog, exog_own, q.u, l == k, n - l, who, held) if has_endog else 1.0
        else:
            made.kappa = ask.kappa
        if ask.fuller != 0.0:
            made.kappa -= ask.fuller / Float64(n - l)
    var excess = made.kappa - 1.0
    if excess != 0.0:
        var rest_x = kit.ew(OP_SUB, x, kit.mm(q.u, reduced))
        var rest_y = kit.ew(OP_SUB, y, kit.mm(q.u, seen))
        var f = kit.mm(rest_x, own.back)
        var less = kit.ew(OP_SCALE, kit.mm(f, f, ta=True), scalar=excess)
        var t = kit.ew(OP_SUB, kit.eye(k, k), less)
        inner = kit.ew(OP_SUB, inner, kit.ew(OP_SCALE, kit.mm(f, rest_y, ta=True), scalar=excess))
        # (T is symmetric: S^-1 T^-1 is the transpose of T^-1 S^-T)
        var side = cx_solved(kit, t, kit.transpose(own.back), who, String("kappa = ") + String(made.kappa) + " leaves no solution")
        turn = kit.transpose(side)
    var beta = kit.mm(turn, inner)
    var by = kit.mm(own.u, turn, tb=True)  # P
    var bread = kit.mm(turn, own.back, tb=True)  # S^-1 T^-1 S^-T
    var resid = kit.ew(OP_SUB, y, kit.mm(x, beta))
    if ask.method == IV_GMM:
        var steps = 0
        while steps + 1 < max(ask.iter_limit, 2):  # driver-loop: over the weights of the method of moments
            var parts = q.u
            var size = 1.0
            if ask.weight != IV_UNADJUSTED:
                parts = _meat[DEVICE](kit, kit.ew(OP_MUL, q.u, resid), groups, ask.weight == IV_CLUSTERED, held)
            else:
                size = Float64(kit.total_word(cx_squares(kit, resid))) / Float64(n)
            var w = cx_basis[DEVICE](a, kit, parts, who, String("the moments instruments x residual"), held)
            var left = kit.mm(w.back, reduced, ta=True)
            var right = kit.mm(w.back, seen, ta=True)
            var g = cx_basis[DEVICE](a, kit, left, who, String("the weighted moments of [exog, endog]"), held)
            var next = kit.mm(g.back, kit.mm(g.u, right, ta=True))
            var apart = kit.mm(left, kit.ew(OP_SUB, next, beta))
            beta = next
            steps += 1
            by = kit.mm(w.back, kit.mm(g.u, g.back, tb=True))
            bread = kit.mm(by, by, ta=True)
            resid = kit.ew(OP_SUB, y, kit.mm(x, beta))
            var miss = kit.ew(OP_SUB, right, kit.mm(left, beta))
            var said = kit.words_of([kit._sum(cx_squares(kit, miss), False), kit._sum(cx_squares(kit, apart), False)])
            made.overstat = Float64(said[0]) / size
            if Float64(said[1]) / size <= ask.tol:
                break
        made.iterations = steps + 1
        made.kappa = nan64()
    made.params = beta
    # the sums of squares the tests read, home together
    var rss = kit._sum(cx_squares(kit, resid), False)
    var through = kit._sum(cx_squares(kit, kit.mm(q.u, resid, ta=True)), False)
    var total = _total[DEVICE](a, kit, y, exog, exog_own, root, n, held)
    var sums = kit.words_of([rss, through, total])
    var square = Float64(sums[0])
    var freedom = Float64(n - k) if ask.debiased else Float64(n)
    made.s2 = square / freedom
    made.rsquared = 1.0 - cx_ratio(square, Float64(sums[2]))
    made.overidentified = l - k
    if has_endog and ask.method != IV_GMM and l > k:
        made.overstat = cx_ratio(Float64(n) * Float64(sums[1]), square)
    elif l == k:
        made.overstat = nan64()
    if ask.cov == IV_UNADJUSTED:
        made.cov = kit.ew(OP_SCALE, bread, scalar=made.s2)
    else:
        var factor = Float64(n) / Float64(n - k) if ask.debiased else 1.0
        if ask.cov == IV_CLUSTERED and ask.group_debias:
            factor *= Float64(groups.count) / Float64(groups.count - 1)
        var parts = _meat[DEVICE](kit, cx_spread(kit, q.u, resid, by), groups, ask.cov == IV_CLUSTERED, held)
        made.cov = cx_product(kit, parts, factor)
    made.errors = cx_errors(kit, made.cov)
    made.tstats = kit.ew(OP_DIV, kit.reshape(beta, 1, k), made.errors)
    made.resids = resid
    if root >= 0:  # (the residuals of the caller's own rows)
        made.resids = kit.ew(OP_DIV, resid, root)
    made.fitted = kit.ew(OP_SUB, data.y, made.resids)
    if has_endog:
        _first_stage[DEVICE](a, kit, made, endog, exog, exog_own, q.u, n, l, held)
    return made^


def _exogenous[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: Int, exog: Int, mut own: Int, mut held: List[Planar]) raises -> Int:
    """x less what the exogenous columns explain; x itself where there are none. (They are independent: [exog, instruments] is.) own: the
    orthonormal columns of exog, -1 until the first call of a fit makes them."""
    if exog < 0:
        return x
    if own < 0:
        var rank = 0
        own = cx_factor[DEVICE](a, kit, exog, rank, held).u
    return cx_outside(kit, x, own)


def _liml_kappa[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, y: Int, endog: Int, exog: Int, mut own: Int, q: Int, exact: Bool, freedom: Int,
                              who: String, mut held: List[Planar]) raises -> Float64:
    """The least eigenvalue of (Y' M_Z Y)^-1 (Y' M_exog Y): the square of the least singular value of M_exog Y S^-1, where M_Z Y = U S."""
    if exact:
        return 1.0
    var both = kit.hstack2(y, endog)
    var outside = cx_outside(kit, both, q)
    var factor = cx_basis[DEVICE](a, kit, outside, who, String("what the instruments leave of [dependent, endog]"), held)
    var wide = _exogenous[DEVICE](a, kit, both, exog, own, held)
    var value = cx_least_value[DEVICE](a, kit, kit.mm(wide, factor.back), held)
    return max(value * value, 1.0)


def _first_stage[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, mut made: IvMade, endog: Int, exog: Int, mut own: Int, q: Int, n: Int, l: Int,
                               mut held: List[Planar]) raises:
    """Each endogenous column on the instruments, beside the exogenous columns: partial R^2, F and its p-value, and the statistic of
    all of them together."""
    var m = kit.c(endog)
    var count = l - (kit.c(exog) if exog >= 0 else 0)
    var alone = _exogenous[DEVICE](a, kit, endog, exog, own, held)
    var explained = kit.mm(q, alone, ta=True)
    var left = cx_outside(kit, endog, q)
    var both = cx_words(kit, kit.hstack2(cx_squares(kit, explained), cx_squares(kit, left)))
    var scale = Float64(n - l) / Float64(count)
    var exact = False
    for j in range(m):  # small-loop(the endogenous columns)
        var top = Float64(both[j])
        var low = Float64(both[m + j])
        if not (low > 0.0):
            exact = True
        made.partial.append(cx_ratio(top, top + low))
        made.first.append(scale * top / low if low > 0.0 else inf64())
        made.first_p.append(cx_f_sf(made.first[j], Float64(count), Float64(n - l)))
    made.weakest = inf64()
    if not exact:
        var rank = 0
        var factor = cx_factor[DEVICE](a, kit, left, rank, held)
        if rank == m:
            var value = cx_least_value[DEVICE](a, kit, kit.mm(explained, factor.back), held)
            made.weakest = scale * value * value


def _total[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, y: Int, exog: Int, mut own: Int, root: Int, n: Int, mut held: List[Planar]) raises -> Int:
    """The total sum of squares R^2 is measured against, a 1 x 1 matrix: about the mean where the exogenous columns make a constant."""
    if exog >= 0:
        var one = root if root >= 0 else cx_ones(kit, n, 1)
        var rest = _exogenous[DEVICE](a, kit, one, exog, own, held)
        var size = Float64(kit.total_word(cx_squares(kit, rest)))
        if size <= 1e-8 * Float64(n):
            var unit = kit.ew(OP_SCALE, one, scalar=1.0 / cx_root(Float64(n)))
            return kit._sum(cx_squares(kit, cx_outside(kit, y, unit)), False)
    return kit._sum(cx_squares(kit, y), False)


def iv_answers(a: MxIntPtr, mut kit: LinKit, made: IvMade, n: Int, debiased: Bool, gmm: Bool) raises:
    """The fields of one fit (core/schema/functions/causalx.json)."""
    var k = kit.r(made.params)
    var m = len(made.first)
    cx_field(a, kit, String("params"), [k], made.params)
    cx_field(a, kit, String("cov"), [k, k], made.cov)
    cx_field(a, kit, String("std_errors"), [k], made.errors)
    cx_field(a, kit, String("tstats"), [k], made.tstats)
    cx_numbers(a, String("pvalues"), [k], cx_pvalues(cx_words(kit, made.tstats), made.df_resid, debiased))
    cx_field(a, kit, String("resids"), [n], made.resids)
    cx_field(a, kit, String("fitted_values"), [n], made.fitted)
    cx_number(a, String("s2"), made.s2)
    cx_number(a, String("rsquared"), made.rsquared)
    cx_whole(a, String("df_resid"), made.df_resid)
    cx_numbers(a, String("partial_rsquared"), [m], made.partial)
    cx_numbers(a, String("first_stage_f"), [m], made.first)
    cx_numbers(a, String("first_stage_pvalue"), [m], made.first_p)
    cx_number(a, String("weak_instrument"), made.weakest)
    var p = nan64()
    if made.overidentified > 0 and isfinite(made.overstat):
        p = chi2_sf(made.overstat, made.overidentified)
    if gmm:
        cx_number(a, String("j_stat"), made.overstat)
        cx_number(a, String("j_pvalue"), p)
        cx_whole(a, String("iterations"), made.iterations)
    else:
        cx_number(a, String("sargan"), made.overstat)
        cx_number(a, String("sargan_pvalue"), p)
        cx_number(a, String("kappa"), made.kappa)
