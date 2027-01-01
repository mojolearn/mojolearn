# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DOUBLE MACHINE LEARNING (Chernozhukov et al. 2018; lane w1363, 2026-12-31): Y = theta(X) T + g(X, W) + e. What X and W say of Y and of T is
taken out of both by two models of any class, each row's by models that were fitted without it, and theta is a regression of the one
residual on the other.

  the residuals   the rows are dealt to cv folds by the library's stream words (causal/folds.mojo crossfit_folds; a binary treatment arm
                  by arm, a group never split), a copy of each model is fitted on the rows outside a fold (core/nested_start.mojo, the
                  one entry of an estimator fitted inside another's fit) and asked for the fold's. mc_iters cuts are averaged
  linear          theta(x) = b'(1, x): least squares of y~ on t~ (1, X), with the covariance of causalx/iv.mojo's ordinary least squares
  sparse          the same by the lasso, freed of its shrinkage (Zhang and Zhang 2014, van de Geer et al. 2014):
                  b + M F'(y~ - F b) / n, F the columns t~ (1, X), M an approximate inverse of F'F / n whose row j is the lasso of column j
                  on the others; its covariance is s2 M (F'F / n) M' / n

THE GPU. X and W go up once; a fold's rows are gathered there, a model that reads its rows on the device gets them there, and one
that leaves its answers there has them read there. THE HOST holds the folds, a number a row, and a binary treatment, which the folds of its
arms are made of. CARE: loops are over iterations, folds and coefficients: the model's structure. State: none."""
from core.abi.abi_core import MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from core.io.io_core import member_device_dst, member_device_x
from core.lent_call import LentCall
from core.member_host_params import member_host_named_state
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SchemaValue
from core.member_state_drop import member_state_mint_or_free
from core.nested_block import NestedHeld
from core.nested_start import (
    NESTED_LINEAR_LOGISTIC, NESTED_LINEAR_OLS, nested_start_answer, nested_start_fit, nested_start_linear, nested_start_mask,
    nested_start_open,
)
from causal.common import ptr64
from causal.folds import crossfit_folds, crossfit_group_folds, iteration_seed, rows_matching
from causalx.iv import IV_ROBUST, IV_UNADJUSTED, IvAsk, IvData, iv_fit
from causalx.steps import cx_ones, cx_refused, cx_squares
from core.neural_context import process_ctx
from decomposition.planar_kit import KitPair, MxIntPtr, mx_cols, mx_keep, mx_lend
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from dmd.steps import dm_joined, dm_words
from x_decomp.cells import OP_SQRT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_DIV, OP_MUL, OP_SCALE, OP_SUB


struct DmlAsk(Copyable, Movable):
    """The settings of the residuals. model_y, model_t: states of this library, 0 for the default linear ones."""
    var who: String
    var model_y: Int
    var model_t: Int
    var binary: Bool
    var folds: Int
    var iterations: Int
    var seed: UInt64

    def __init__(out self, var who: String):
        self.who = who^
        self.model_y = 0
        self.model_t = 0
        self.binary = False
        self.folds = 2
        self.iterations = 1
        self.seed = 0


struct DmlRows(Movable):
    """The rows of one fit on the kit: y (n, 1), t (n, d), the nuisance models' features (n, p), -1 none, and the weights, -1 none."""
    var y: Int
    var t: Int
    var features: Int
    var weights: Int
    var groups: Int

    def __init__(out self, y: Int, t: Int, features: Int, weights: Int, groups: Int):
        self.y = y
        self.t = t
        self.features = features
        self.weights = weights
        self.groups = groups


struct DmlResiduals(Movable):
    """y (n, 1) and t (n, d), each less what its model says of it."""
    var y: Int
    var t: Int

    def __init__(out self, y: Int, t: Int):
        self.y = y
        self.t = t


def cx_named(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """An unfitted state of the class `name` with these named values, every other its default, on this library's column: its handle, which
    the caller frees (`member_state_free_made`). One admission, as causal/fn_entry.mojo's default model."""
    var index = schema_find(name)
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named '" + name + "' in this library's schema")
    var made = member_host_named_state(index, keys, values)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    return member_state_mint_or_free(made.plan, made.state, record^)


def cx_lasso(alpha: Float64) raises -> Int:
    """A Lasso without an intercept, or for alpha 0 a LassoCV, which finds its own."""
    var keys: List[String] = ["fit_intercept"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("False")))
    if alpha == 0.0:
        return cx_named(String("LassoCV"), keys, values)
    keys.append("alpha")
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, alpha, String(alpha)))
    return cx_named(String("Lasso"), keys, values)


def _index(mut kit: LinKit, rows: List[Int]) raises -> Int:
    """Row numbers as the kit's index row."""
    var row = kit.zeros(1, len(rows))
    var p = kit.ptr(row)
    for i in range(len(rows)):  # small-loop(one index a row of a fold)
        p[unsafe_offset=i] = Float32(rows[i])
    return row


def cx_word[DEVICE: Bool](mut kit: LinKit, m: Int, there: Bool, mut words: LentCall, mut held: List[Planar]) raises -> Int:
    """What a nested fit takes for the matrix m: the hand-off word of its words on the device where the model reads them there
    (`there`), else the address of its host words, which the kit keeps to its end."""
    comptime if DEVICE:
        if there:
            held.append(mx_keep(kit, KitPair(m, -1)))
            return words.word(held[len(held) - 1].at(0), kit.n(m))
    return kit.addr(kit.reshape(m, kit.r(m), kit.c(m)))


def cx_asked[DEVICE: Bool](mut kit: LinKit, fitted: Int, mask: Int, x: Int, rows: Int, cols: Int, width: Int, shares: Bool,
                           mut words: LentCall, mut held: List[Planar]) raises -> Int:
    """The answers (rows, width) of a fitted copy of the rows at the word x: its predictions, or its probabilities (`shares`)."""
    var operation = MEMBER_OP_PREDICT_PROBA if shares else MEMBER_OP_PREDICT
    var made: Planar
    var at: Int
    comptime if DEVICE:
        if member_device_dst(mask, operation):
            made = planar_on(process_ctx[TD_CTX_SLOT](), rows, width, False, False)
            at = words.word(made.at(0), rows * width)
        else:
            made = Planar(rows, width, False)
            at = made.at(0)
    else:
        made = Planar(rows, width, False)
        at = made.at(0)
    _ = nested_start_answer(fitted, x, rows, cols, width, shares, at)
    held.append(made^)
    return mx_lend(kit, held[len(held) - 1]).re


struct _Model(Movable):
    """One nuisance model, unfitted, as the fit holds it."""
    var held: NestedHeld
    var mask: Int

    def __init__(out self, given: Int, logistic: Bool) raises:
        if given != 0:
            self.held = NestedHeld(nested_start_open(given))
        elif logistic:
            # LogisticRegression()'s own defaults: C, tol, max_iter, fit_intercept, l2
            self.held = NestedHeld(nested_start_linear(NESTED_LINEAR_LOGISTIC, [1.0, 1e-4, 100.0, 1.0, 2.0]))
        else:
            self.held = NestedHeld(nested_start_linear(NESTED_LINEAR_OLS, [1.0]))
        self.mask = nested_start_mask(self.held.fitted)

    def reads_there(self, shares: Bool) -> Bool:
        return member_device_x(self.mask, MEMBER_OP_FIT) and member_device_x(
            self.mask, MEMBER_OP_PREDICT_PROBA if shares else MEMBER_OP_PREDICT)


def _said[DEVICE: Bool](mut kit: LinKit, model: _Model, x: Int, target: Int, codes: List[Int32], weights: Int, asked: Int, shares: Bool,
                        mut words: LentCall, mut held: List[Planar]) raises -> Int:
    """A copy of the model fitted on x (m, p), the target (m, 1) or the codes 0 and 1, and the weights, asked of `asked`'s rows: its
    predictions (rows, 1), or the probabilities of the 1."""
    var there = model.reads_there(shares)
    var xw = cx_word[DEVICE](kit, x, there, words, held)
    var qw = cx_word[DEVICE](kit, asked, there, words, held)
    var ww = cx_word[DEVICE](kit, weights, there, words, held) if weights >= 0 else 0
    var yw = Int(codes.unsafe_ptr()) if shares else cx_word[DEVICE](kit, target, there, words, held)
    var fitted = NestedHeld(nested_start_fit(model.held.fitted, xw, yw, ww, kit.r(x), kit.c(x), 2 if shares else 0))
    _ = len(codes)  # read through its address by the fit above
    var made = cx_asked[DEVICE](kit, fitted.fitted, model.mask, qw, kit.r(asked), kit.c(asked), 2 if shares else 1, shares, words, held)
    _ = fitted.fitted
    return mx_cols(kit, KitPair(made, -1), 1, 2).re if shares else made


def dml_residuals[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, rows: DmlRows, ask: DmlAsk, mut held: List[Planar]) raises -> DmlResiduals:
    """The residuals of the module note."""
    var who = ask.who
    var n = kit.r(rows.y)
    var d = kit.c(rows.t)
    var k = ask.folds
    if k < 2 or k > n:
        raise cx_refused(who, "cv must be from 2 to the " + String(n) + " rows, got " + String(k))
    if ask.iterations < 1:
        raise cx_refused(who, "mc_iters must be at least 1, got " + String(ask.iterations))
    var arms = List[Float64](length=n, fill=0.0)
    if ask.binary:
        if d != 1:
            raise cx_refused(who, "a discrete treatment is one column, got " + String(d))
        var home = dm_words(kit, rows.t)
        var treated = 0
        for i in range(n):  # small-loop(the binary treatment, a number a row: the folds of its arms are the host's)
            if home[i] != Float32(0.0) and home[i] != Float32(1.0):
                raise cx_refused(who, "discrete_treatment = True takes a treatment of 0 and 1 (DRLearner takes one of more values)")
            arms[i] = Float64(home[i])
            treated += Int(home[i])
        if treated < k or n - treated < k:
            raise cx_refused(who, "each arm needs a row for each of the " + String(k) + " folds: " + String(treated) + " treated and "
                + String(n - treated) + " control rows")
    var features = rows.features
    if features < 0:
        features = cx_ones(kit, n, 1)  # (models without a feature say a mean: one column that is the same in every row)
    var outcome = _Model(ask.model_y, False)
    var treatment = _Model(ask.model_t, ask.binary)
    var sum_y = -1
    var sum_t = -1
    var words = LentCall()
    var names = List[Float64]()
    if rows.groups >= 0:
        var home = dm_words(kit, rows.groups)
        for i in range(n):  # small-loop(a group a row: the folds are the host's)
            names.append(Float64(home[i]))
    for m in range(ask.iterations):  # driver-loop: over the iterations
        var seed = iteration_seed(ask.seed, m)
        var folds: List[Int]
        if len(names) > 0:
            folds = crossfit_group_folds(ptr64(arms), ptr64(names), n, k, seed)
        else:
            folds = crossfit_folds(ptr64(arms), n, k, seed)
        var order = List[KitPair](capacity=k)
        var said_y = List[KitPair](capacity=k)
        var said_t = List[KitPair](capacity=k)
        for f in range(k):  # driver-loop: over the folds
            var test = rows_matching(folds, ptr64(arms), n, f, True, -1)
            if len(test) == 0:  # (groups can leave a fold empty)
                continue
            var train = rows_matching(folds, ptr64(arms), n, f, False, -1)
            var inside = _index(kit, train)
            var place = _index(kit, test)
            var x = kit.take_rows(features, inside)
            var asked = kit.take_rows(features, place)
            var weights = kit.take_rows(rows.weights, inside) if rows.weights >= 0 else -1
            var y = kit.take_rows(rows.y, inside)
            said_y.append(KitPair(_said[DEVICE](kit, outcome, x, y, List[Int32](), weights, asked, False, words, held), -1))
            if ask.binary:
                var codes = List[Int32](capacity=len(train))
                for i in range(len(train)):  # small-loop(the fold's arms, which the host has)
                    codes.append(Int32(arms[train[i]]))
                said_t.append(KitPair(_said[DEVICE](kit, treatment, x, -1, codes, weights, asked, True, words, held), -1))
            else:
                var t = kit.take_rows(rows.t, inside)
                var columns = -1
                for j in range(d):  # driver-loop: over the treatments, a model each
                    var own = _said[DEVICE](kit, treatment, x, mx_cols(kit, KitPair(t, -1), j, j + 1).re, List[Int32](), weights, asked,
                                            False, words, held)
                    columns = own if columns < 0 else kit.hstack2(columns, own)
                said_t.append(KitPair(columns, -1))
            order.append(KitPair(kit.reshape(place, len(test), 1), -1))
        # fold after fold, put back in the rows' own order
        var back = kit.order(dm_joined(kit, order^, False).re)
        var hat_y = kit.take_rows(dm_joined(kit, said_y^, False).re, back)
        var hat_t = kit.take_rows(dm_joined(kit, said_t^, False).re, back)
        sum_y = hat_y if sum_y < 0 else kit.ew(OP_ADD, sum_y, hat_y)
        sum_t = hat_t if sum_t < 0 else kit.ew(OP_ADD, sum_t, hat_t)
    _ = len(arms)  # read through its address by the folds above
    _ = len(names)
    if ask.iterations > 1:
        sum_y = kit.ew(OP_SCALE, sum_y, scalar=1.0 / Float64(ask.iterations))
        sum_t = kit.ew(OP_SCALE, sum_t, scalar=1.0 / Float64(ask.iterations))
    var made = DmlResiduals(kit.ew(OP_SUB, rows.y, sum_y), kit.ew(OP_SUB, rows.t, sum_t))
    words.keep()  # the device words the models read
    return made^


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

    def __init__(out self, params: Int, cov: Int):
        self.params = params
        self.cov = cov


def dml_linear[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, r: DmlResiduals, x: Int, weights: Int, intercept: Bool, robust: Bool, who: String,
                             mut held: List[Planar]) raises -> DmlMade:
    """Least squares of the one residual on the other times (1, X)."""
    var ask = IvAsk(who)
    ask.cov = IV_ROBUST if robust else IV_UNADJUSTED
    ask.debiased = True
    var made = iv_fit[DEVICE](a, kit, IvData(r.y, dml_columns(kit, r.t, x, intercept), -1, -1, weights, -1), ask, held)
    return DmlMade(made.params, made.cov)


def _lasso[DEVICE: Bool](mut kit: LinKit, model: _Model, x: Int, y: Int, mut words: LentCall, mut held: List[Planar]) raises -> Int:
    """The coefficients (p, 1) of the model, a linear one without an intercept, fitted on x (n, p) and y (n, 1): its predictions of the
    unit vectors."""
    var p = kit.c(x)
    return _said[DEVICE](kit, model, x, y, List[Int32](), -1, kit.eye(p, p), False, words, held)


def dml_sparse[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, r: DmlResiduals, x: Int, intercept: Bool, lasso: Int, lasso_cov: Int, who: String,
                             mut held: List[Planar]) raises -> DmlMade:
    """The lasso of the module note. lasso, lasso_cov: unfitted states of a linear model without an intercept, for the coefficients and
    for the rows of the approximate inverse."""
    var f = dml_columns(kit, r.t, x, intercept)
    var n = kit.r(f)
    var q = kit.c(f)
    var words = LentCall()
    var model = _Model(lasso, False)
    var b = _lasso[DEVICE](kit, model, f, r.y, words, held)
    var gram = kit.ew(OP_SCALE, kit.mm(f, f, ta=True), scalar=1.0 / Float64(n))
    var inverse: Int
    if q == 1:
        inverse = kit.ew(OP_DIV, kit.constant(Float32(1.0), 1, 1), gram)
    else:
        var nodes = _Model(lasso_cov, False)
        var lines = List[KitPair](capacity=q)
        for j in range(q):  # driver-loop: over the coefficients, a lasso each
            var own = mx_cols(kit, KitPair(f, -1), j, j + 1).re
            var left = mx_cols(kit, KitPair(f, -1), 0, j).re if j > 0 else -1
            var right = mx_cols(kit, KitPair(f, -1), j + 1, q).re if j + 1 < q else -1
            var others = left if right < 0 else (right if left < 0 else kit.hstack2(left, right))
            var g = _lasso[DEVICE](kit, nodes, others, own, words, held)
            var rest = kit.ew(OP_SUB, own, kit.mm(others, g))
            var size = kit.ew(OP_SCALE, kit.mm(own, rest, ta=True), scalar=1.0 / Float64(n))
            var less = kit.ew(OP_SCALE, kit.reshape(g, 1, q - 1), scalar=-1.0)
            var one = kit.constant(Float32(1.0), 1, 1)
            var line = one
            if j > 0:
                line = kit.hstack2(mx_cols(kit, KitPair(less, -1), 0, j).re, one)
            if j + 1 < q:
                line = kit.hstack2(line, mx_cols(kit, KitPair(less, -1), j, q - 1).re)
            lines.append(KitPair(kit.ew(OP_DIV, line, size), -1))
        inverse = dm_joined(kit, lines^, False).re
    var resid = kit.ew(OP_SUB, r.y, kit.mm(f, b))
    var move = kit.ew(OP_SCALE, kit.mm(inverse, kit.mm(f, resid, ta=True)), scalar=1.0 / Float64(n))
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
    return DmlMade(params, kit.ew(OP_SCALE, wide, scalar=s2 / Float64(n)))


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
