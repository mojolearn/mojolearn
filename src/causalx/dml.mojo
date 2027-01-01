# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DOUBLE MACHINE LEARNING (Chernozhukov et al. 2018; lane w1363, 2026-12-31): Y = theta(X) T + g(X, W) + e. What X and W say of Y and of T is
taken out of both (causalx/crossfit.mojo), and theta is a regression of the one residual on the other.

  linear          theta(x) = b'(1, x): least squares of y~ on t~ (1, X), with the covariance of causalx/iv.mojo's ordinary least squares
  sparse          the same by the lasso, freed of its shrinkage (Zhang and Zhang 2014, van de Geer et al. 2014):
                  b + M F'(y~ - F b) / n, F the columns t~ (1, X), M an approximate inverse of F'F / n whose row j is the lasso of column j
                  on the others; its covariance is s2 M (F'F / n) M' / n

THE LASSOS OF M run at once over the host's cores by causalx/crossfit.mojo's rule (WHICH RUN AT ONCE); on a GPU one after another, each
fit's launches filling the device. CARE: loops are over the coefficients and the treatments: the model's structure. State: none."""
from causal.common import f32_at
from causalx.crossfit import CxLaid, CxModel, DmlResiduals, cx_named, cx_said
from causalx.iv import IV_ROBUST, IV_UNADJUSTED, IvAsk, IvData, iv_fit
from causalx.steps import cx_ones, cx_refused, cx_squares
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_workers
from core.lent_call import LentCall
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SchemaValue
from core.nested_block import NestedHeld
from core.nested_start import nested_start_answer, nested_start_apart, nested_start_fit
from decomposition.planar_kit import KitPair, MxIntPtr, mx_cols, mx_lend
from decomposition.tri_wave_run import Planar
from dmd.steps import dm_joined, dm_words
from x_decomp.cells import OP_SQRT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_DIV, OP_MUL, OP_SCALE, OP_SUB


def cx_lasso(alpha: Float64, tried: Int, turns: Int, tol: Float64) raises -> Int:
    """A Lasso without an intercept, or for alpha 0 a LassoCV, which finds its own among `tried`; `turns` and `tol` end either."""
    var keys: List[String] = ["fit_intercept", "max_iter", "tol"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("False")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(turns), Int64(turns), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, tol, String(tol)))
    if alpha == 0.0:
        keys.append("alphas")
        values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(tried), Int64(tried), String("")))
        return cx_named(String("LassoCV"), keys, values)
    keys.append("alpha")
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, alpha, String(alpha)))
    return cx_named(String("Lasso"), keys, values)


# ---------------------------------------------------------------- the linear final stage


def dml_columns(mut kit: LinKit, t: Int, x: Int, intercept: Bool) raises -> Int:
    """t_a (1, X), treatment after treatment: (n, d (1 + p)). x -1: the treatments themselves."""
    var n = kit.r(t)
    var base = x
    if intercept or x < 0:
        var one = cx_ones(kit, n, 1)
        base = one if x < 0 else kit.hstack2(one, x)
    var made = -1
    for j in range(kit.c(t)):  # driver-loop: over the treatments
        var own = kit.ew(OP_MUL, base, mx_cols(kit, KitPair(t, -1), j, j + 1).re)
        made = own if made < 0 else kit.hstack2(made, own)
    return made


struct DmlMade(Movable):
    """params (q, 1) and their covariance (q, q), q = the treatments times (intercept + the features)."""
    var params: Int
    var cov: Int
    #: of the sparse final stage: the lasso's own coefficients b (q, 1) and M (q, q); else -1
    var lasso: Int
    var inverse: Int

    def __init__(out self, params: Int, cov: Int, lasso: Int = -1, inverse: Int = -1):
        self.params = params
        self.cov = cov
        self.lasso = lasso
        self.inverse = inverse


def dml_linear[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, r: DmlResiduals, x: Int, weights: Int, intercept: Bool, robust: Bool, who: String,
                             mut held: List[Planar]) raises -> DmlMade:
    """Least squares of the one residual on the other times (1, X)."""
    var ask = IvAsk(who)
    ask.cov = IV_ROBUST if robust else IV_UNADJUSTED
    ask.debiased = True
    var made = iv_fit[DEVICE](a, kit, IvData(r.y, dml_columns(kit, r.t, x, intercept), -1, -1, weights, -1), ask, held)
    return DmlMade(made.params, made.cov)


# ---------------------------------------------------------------- the sparse final stage


def _lasso[DEVICE: Bool](mut kit: LinKit, model: CxModel, x: Int, y: Int, mut units: CxLaid, mut words: LentCall,
                         mut held: List[Planar]) raises -> Int:
    """The coefficients (p, 1) of the model, a linear one without an intercept, fitted on x (n, p) and y (n, 1): its predictions of the
    unit vectors, `units` (p, p)."""
    var rows = CxLaid(x)
    var none = CxLaid(-1)
    return cx_said[DEVICE](kit, model, rows, y, List[Int32](), none, units, False, words, held)


def _node(handle: Int, f: Int, n: Int, q: Int, j: Int, table: Int) raises:
    """The coefficients of the lasso of column j of f (n, q; host words) on the others, into row j of `table` (q, q), 0 at j."""
    var others = List[Float32](length=n * (q - 1), fill=Float32(0.0))
    var own = List[Float32](length=n, fill=Float32(0.0))
    var src = f32_at(f)
    for i in range(n):  # native data loop (one lasso's rows; the lassos run in parallel)
        for c in range(q):  # the row's words
            if c == j:
                own[i] = src[unsafe_offset=i * q + c]
            else:
                others[i * (q - 1) + (c if c < j else c - 1)] = src[unsafe_offset=i * q + c]
    var unit = List[Float32](length=(q - 1) * (q - 1), fill=Float32(0.0))
    for c in range(q - 1):  # small-loop(the unit vectors)
        unit[c * q] = Float32(1.0)
    var answer = List[Float32](length=q - 1, fill=Float32(0.0))
    var fitted = NestedHeld(nested_start_fit(handle, Int(others.unsafe_ptr()), Int(own.unsafe_ptr()), 0, n, q - 1, 0))
    _ = nested_start_answer(fitted.fitted, Int(unit.unsafe_ptr()), q - 1, q - 1, 1, False, Int(answer.unsafe_ptr()))
    _ = fitted.fitted
    _ = len(others)  # read through their addresses by the fit and its answer above
    _ = len(own)
    _ = len(unit)
    var dst = f32_at(table)
    for c in range(q - 1):  # small-loop(the coefficients)
        dst[unsafe_offset=j * q + (c if c < j else c + 1)] = answer[c]


def _nodes_at_once(mut kit: LinKit, model: CxModel, f: Int, mut held: List[Planar]) raises -> Int:
    """(q, q): row j the lasso of column j of f (n, q) on the others, 0 at its own place: one fit a core, the CPU column's."""
    var n = kit.r(f)
    var q = kit.c(f)
    var src = kit.addr(kit.reshape(f, n, q))
    var handle = model.held.fitted
    var made = Planar(q, q, False)
    var table = made.at(0)
    var errors = List[String](length=q, fill=String(""))

    def unit(j: Int) {imm handle, imm src, imm n, imm q, imm table, mut errors}:
        try:
            _node(handle, src, n, q, j, table)
        except problem:
            errors[j] = String(problem)

    host_parallelize(unit, q)
    for j in range(q):  # small-loop(one failure word a lasso: the first in their order)
        if errors[j].byte_length() > 0:
            raise Error(errors[j])
    # (the diagonal: fresh host words are not zeros)
    var dst = f32_at(table)
    for j in range(q):  # small-loop(the coefficients)
        dst[unsafe_offset=j * (q + 1)] = Float32(0.0)
    held.append(made^)
    return mx_lend(kit, held[len(held) - 1]).re


def _nodes[DEVICE: Bool](mut kit: LinKit, model: CxModel, f: Int, mut words: LentCall, mut held: List[Planar]) raises -> Int:
    """`_nodes_at_once`, or one lasso after another (module note)."""
    var q = kit.c(f)
    comptime if not DEVICE:
        if 2 * q >= host_predict_workers() and nested_start_apart(model.held.fitted):
            return _nodes_at_once(kit, model, f, held)
    var zero = kit.constant(Float32(0.0), 1, 1)
    var lines = List[KitPair](capacity=q)
    var units = CxLaid(kit.eye(q - 1, q - 1))  # (what every lasso is asked)
    for j in range(q):  # driver-loop: over the coefficients, a lasso each
        var own = mx_cols(kit, KitPair(f, -1), j, j + 1).re
        var left = mx_cols(kit, KitPair(f, -1), 0, j).re if j > 0 else -1
        var right = mx_cols(kit, KitPair(f, -1), j + 1, q).re if j + 1 < q else -1
        var others = left if right < 0 else (right if left < 0 else kit.hstack2(left, right))
        var g = kit.reshape(_lasso[DEVICE](kit, model, others, own, units, words, held), 1, q - 1)
        var line = zero
        if j > 0:
            line = kit.hstack2(mx_cols(kit, KitPair(g, -1), 0, j).re, zero)
        if j + 1 < q:
            line = kit.hstack2(line, mx_cols(kit, KitPair(g, -1), j, q - 1).re)
        lines.append(KitPair(line, -1))
    return dm_joined(kit, lines^, False).re


def dml_sparse[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, r: DmlResiduals, x: Int, intercept: Bool, lasso: Int, lasso_cov: Int, who: String,
                             mut held: List[Planar]) raises -> DmlMade:
    """The lasso of the module note. lasso, lasso_cov: unfitted states of a linear model without an intercept, for the coefficients and
    for the rows of the approximate inverse."""
    var f = dml_columns(kit, r.t, x, intercept)
    var n = kit.r(f)
    var q = kit.c(f)
    var words = LentCall()
    var model = CxModel(lasso, False)
    var units = CxLaid(kit.eye(q, q))
    var b = _lasso[DEVICE](kit, model, f, r.y, units, words, held)
    var share = 1.0 / Float64(n)
    var gram = kit.ew(OP_SCALE, kit.mm(f, f, ta=True), scalar=share)
    var inverse: Int
    if q == 1:
        inverse = kit.ew(OP_DIV, kit.constant(Float32(1.0), 1, 1), gram)
    else:
        # row j of M: (1 at j, less the lasso's coefficients) over the mean product of column j with what the lasso leaves of it
        var g = _nodes[DEVICE](kit, CxModel(lasso_cov, False), f, words, held)
        var turned = kit.ew(OP_SUB, kit.eye(q, q), g)
        var rest = kit.mm(f, turned, tb=True)
        var size = kit.ew(OP_SCALE, kit._sum(kit.ew(OP_MUL, f, rest), True), scalar=share)
        inverse = kit.ew(OP_DIV, turned, kit.reshape(size, q, 1))
    var resid = kit.ew(OP_SUB, r.y, kit.mm(f, b))
    var move = kit.ew(OP_SCALE, kit.mm(inverse, kit.mm(f, resid, ta=True)), scalar=share)
    var params = kit.ew(OP_ADD, b, move)
    var seen = dm_words(kit, b)
    var nonzero = 0
    for j in range(q):  # small-loop(the coefficients)
        if seen[j] != Float32(0.0):
            nonzero += 1
    if nonzero >= n:
        raise cx_refused(who, "the lasso keeps as many coefficients as there are rows: take a larger alpha")
    var s2 = Float64(kit.total_word(cx_squares(kit, resid))) / Float64(n - nonzero)
    var wide = kit.mm(kit.mm(inverse, gram), inverse, tb=True)
    words.keep()
    return DmlMade(params, kit.ew(OP_SCALE, wide, scalar=s2 / Float64(n)), b, inverse)


# ---------------------------------------------------------------- what is asked of a fitted one


struct DmlEffects(Movable):
    """(m, 1) each: the effects and, where asked, their standard errors."""
    var effect: Int
    var error: Int

    def __init__(out self, effect: Int, error: Int):
        self.effect = effect
        self.error = error


def dml_effects(mut kit: LinKit, params: Int, cov: Int, x: Int, treatments: Int, rows: Int, move: Float64, mean: Bool, who: String) raises -> DmlEffects:
    """The effect of every treatment's moving by `move`, at each row of x (-1: no features, `rows` rows), or its mean over them. params (q, 1);
    cov (q, q), -1: no standard errors."""
    var q = kit.n(params)
    var per = q // treatments
    var width = kit.c(x) if x >= 0 else 0
    if per != width and per != width + 1:
        raise cx_refused(who, "X has " + String(width) + " columns and the fit was made with " + String(per - 1))
    var t = kit.ew(OP_SCALE, cx_ones(kit, rows, treatments), scalar=move)
    var columns = dml_columns(kit, t, x, per == width + 1)
    if mean:
        columns = kit.ew(OP_SCALE, kit._sum(columns, True), scalar=1.0 / Float64(rows))
    var effect = kit.mm(columns, params)
    if cov < 0:
        return DmlEffects(effect, -1)
    var square = kit._sum(kit.ew(OP_MUL, kit.mm(columns, cov), columns), False)
    return DmlEffects(effect, kit.ew(OP_SQRT, square))  # (0 of a number that rounding made negative)


def dml_marginal(mut kit: LinKit, params: Int, x: Int, treatments: Int, rows: Int, who: String) raises -> Int:
    """(rows, treatments): what one unit more of each treatment does at each row of x: (1, X) times the coefficients as a table."""
    var per = kit.n(params) // treatments
    var width = kit.c(x) if x >= 0 else 0
    if per != width and per != width + 1:
        raise cx_refused(who, "X has " + String(width) + " columns and the fit was made with " + String(per - 1))
    var base = x
    if per == width + 1:
        var one = cx_ones(kit, rows, 1)
        base = one if x < 0 else kit.hstack2(one, x)
    return kit.mm(base, kit.reshape(params, treatments, per), tb=True)
