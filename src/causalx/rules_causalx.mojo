# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.causal's estimates of causalx/ (lane w1363, 2026-12-31) inside a recorded program, each its function's own
formula (autograd/function_rule_state.mojo), with the rows of the family for the rule door. A coefficient vector b that solves
r(b, data) = 0 is written as the known b plus H^-1 (r - its own value), H the still derivative of -r in b and r at the known b: its value
is the answer's and its derivative the implicit function theorem's. All numbers real.

  iv2sls_fit, ivliml_fit, ivgmm_fit, did_2x2
      r = X' e - kappa X' (e - P e), P the projection on Z, e = y - X b; of the method of moments r = X'Z S^-1 Z'e with S the sum of
      the products of z_i times the two-stage residual. LIML's kappa moves too: it is |M_exog w|^2 / |M_Z w|^2 at w = y - D b_D, whose
      derivative in w is 0 where it is least, so b_D stands still in it
  panel_ols_fit, event_study     r = X~' (y - X b) + (X - its value)' e, X~ the columns without the effects (causal.demean)
  demean                         a symmetric projection: its own adjoint
  att_gt                         a fixed sum of the outcomes a cell
  synthetic_control              the weights above 0 solve least squares with the sum 1; the others stay 0
  linear_dml_effect, ..          the formula itself

REFUSED in words: weights, clusters and V's other forms where a formula does not read them, more than two fits of the method of moments,
the fits of other estimators (linear_dml_fit, causal_forest_fit), and a forest's decisions.
CARE: once per node, output and set of shapes; the loops are over a call's arguments and treatments. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_implicit import implicit_solve
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LT, RULE_NE, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from core.normal_dist_helpers_run import normal_inv_cdf64

comptime CX_RULE_FIRST = 22960
comptime _TWO_STAGE = CX_RULE_FIRST
comptime _LIML = CX_RULE_FIRST + 1
comptime _GMM = CX_RULE_FIRST + 2
comptime _DID = CX_RULE_FIRST + 3
comptime _PANEL = CX_RULE_FIRST + 4
comptime _EVENT = CX_RULE_FIRST + 5
comptime _DEMEAN = CX_RULE_FIRST + 6
comptime _SYNTH = CX_RULE_FIRST + 7
comptime _EFFECT = CX_RULE_FIRST + 8
comptime _INTERVAL = CX_RULE_FIRST + 9
comptime _MEAN = CX_RULE_FIRST + 10
comptime _MEAN_INTERVAL = CX_RULE_FIRST + 11
comptime _MARGINAL = CX_RULE_FIRST + 12
comptime _STAGGERED = CX_RULE_FIRST + 13
comptime _LAST = _STAGGERED

#: below this a weight is one the program left at 0 (its solver ends within 1e-8 of the bound)
comptime _ON = Float32(1.0e-5)


# ---------------------------------------------------------------- pieces


def _table(mut s: RuleStatement, name: String) raises -> Int:
    """Array argument `name` as a matrix, a vector as one column; -1 where it was not given."""
    var v = s.arg(name)
    if v < 0 or s.p.rank(v) == 2:
        return v
    return s.p.reshape(v, [s.p.dim(v, 0), 1])


def _beside(mut s: RuleStatement, x: Int, y: Int) raises -> Int:
    if x < 0:
        return y
    return s.p.join([x, y], 1) if y >= 0 else x


def _solve(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """a^-1 b of matrices, either of them moving: the kit's one solve."""
    return implicit_solve(s.p, a, b, s.p.dim(b, 0), s.p.dim(b, 1))


def _turned(mut s: RuleStatement, x: Int, y: Int) raises -> Int:
    """x' y."""
    return s.p.matmul(s.p.transpose(x), y)


def _moved(mut s: RuleStatement, known: Int, h: Int, r: Int) raises -> Int:
    """known + h^-1 (r - its own value) (module note); known (k, 1), h still."""
    return s.p.add(known, _solve(s, h, s.p.sub(r, s.hold(r))))


def _outside(mut s: RuleStatement, z: Int, w: Int) raises -> Int:
    """w less its least squares on the columns of z."""
    return s.p.sub(w, s.p.matmul(z, _solve(s, _turned(s, z, z), _turned(s, z, w))))


def _known(mut s: RuleStatement, call: RuleCall, place: Int) raises -> Int:
    """The coefficients as the function answered them, (k, 1): this output where it is number `place`, else the one asked for beside it."""
    var v = s.answer if call.output == place else s.others[0]
    return s.hold(s.p.reshape(v, [s.p.dim(s.p.line(v), 0), 1]))


# ---------------------------------------------------------------- least squares and instruments


def _instrumented(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.array(String("weights")) >= 0:
        return -1
    var did = rule == _DID
    var y = _table(s, String("y") if did else String("dependent"))
    if y < 0:
        return -1
    var n = s.p.dim(y, 0)
    var place = 3 if did else 0
    var x: Int
    var z: Int
    var exog = _table(s, String("exog"))
    var endog = -1
    if did:
        var treated = s.hold(_table(s, String("treated")))
        var post = s.hold(_table(s, String("post")))
        x = s.p.join([s.p.full([n, 1], Float32(1)), treated, post, s.p.mul(treated, post)], 1)
        x = _beside(s, x, exog)
        z = x
    else:
        endog = _table(s, String("endog"))
        var instruments = _table(s, String("instruments")) if endog >= 0 else -1
        x = _beside(s, exog, endog)
        z = _beside(s, exog, instruments)
    if x < 0 or z < 0:
        return -1
    var b = _known(s, call, place)
    var e = s.p.sub(y, s.p.matmul(x, b))
    var seen = _turned(s, z, x)  # Z'X
    var v = _turned(s, z, e)
    var r: Int
    var h: Int
    if rule == _GMM:
        if call.whole("iter_limit", 2) > 2 or call.text("weight_type", "robust") == "clustered":
            return -1
        var inner = _turned(s, z, z)
        var s_of = inner
        var form = call.text("weight_type", "robust")
        if form != "unadjusted" and form != "homoskedastic":
            var mix = _solve(s, inner, seen)
            var first = _solve(s, _turned(s, seen, mix), _turned(s, mix, _turned(s, z, y)))
            var parts = s.p.mul(z, s.p.sub(y, s.p.matmul(x, first)))
            s_of = _turned(s, parts, parts)
        var weighted = _solve(s, s_of, seen)
        r = _turned(s, weighted, v)
        h = s.hold(_turned(s, seen, weighted))
    else:
        var mix = _solve(s, _turned(s, z, z), seen)
        r = _turned(s, mix, v)
        h = _turned(s, seen, mix)
        var kappa = call.real("kappa", 1.0)
        var spare = s.p.dim(z, 1) - s.p.dim(x, 1)
        var free = Float64(n - s.p.dim(z, 1))
        var fuller = call.real("fuller", 0.0) / free if not did else 0.0
        var found = rule == _LIML and call.at(String("kappa")) < 0  # (None, or not given: the function's own)
        if found and endog >= 0 and spare > 0:
            # kappa and its derivative, both by the ratio at the still coefficients
            var first = s.p.dim(x, 1) - s.p.dim(endog, 1)
            var w = s.p.sub(y, s.p.matmul(endog, s.p.narrow(b, 0, first, s.p.dim(endog, 1))))
            var wide = w if exog < 0 else _outside(s, exog, w)
            var less = _outside(s, z, w)
            var ratio = s.p.div(_turned(s, wide, wide), _turned(s, less, less))
            var k = s.p.sub(ratio, s.p.full([1, 1], Float32(fuller)))
            var one = s.p.full([1, 1], Float32(1))
            var rest = s.p.sub(one, k)
            r = s.p.add(s.p.mul(_turned(s, x, e), rest), s.p.mul(r, k))
            h = s.p.add(s.p.mul(_turned(s, x, x), rest), s.p.mul(h, k))
        else:
            if found:
                kappa = 1.0
            kappa -= fuller
            if kappa != 1.0:
                r = s.p.add(s.p.scale(_turned(s, x, e), Float32(1.0 - kappa)), s.p.scale(r, Float32(kappa)))
                h = s.p.add(s.p.scale(_turned(s, x, x), Float32(1.0 - kappa)), s.p.scale(h, Float32(kappa)))
        h = s.hold(h)
    var beta = _moved(s, b, h, r)
    if call.output == place:
        return s.p.reshape(beta, call.out_shape.dims())
    if did and call.output == 0:
        return s.p.reshape(s.p.narrow(beta, 0, 3, 1), call.out_shape.dims())
    var fitted = s.p.matmul(x, beta)
    if not did and call.output == 6:
        return s.p.reshape(fitted, [n])
    if call.output == 5:
        return s.p.reshape(s.p.sub(y, fitted), [n])
    return -1


# ---------------------------------------------------------------- panels


def _demeaned(mut s: RuleStatement, call: RuleCall, x: Int, entity: Bool, time: Bool) raises -> Int:
    """causal.demean of x (n, k) by the call's entity and time arrays: linear in x and its own adjoint."""
    var args = List[Int]()
    var members = String("")
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        var name = call.array_keys[k]
        if (name == "entity" and entity) or (name == "time" and time):
            members += rule_mark(name, len(args)) + ", "
            args.append(s.raw[k])
    if len(args) == 0:
        return x
    members += rule_mark(String("x"), len(args))
    args.append(x)
    return s.linear(String("causal.demean"), args, members, members, s.p.dims(x))


def _panel(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.array(String("weights")) >= 0:
        return -1
    var y = _table(s, String("dependent"))
    var x = _table(s, String("exog"))
    if y < 0 or x < 0:
        return -1
    var entity = call.truth("entity_effects", False)
    var time = call.truth("time_effects", False)
    var b = _known(s, call, 0)
    var still = s.hold(x)
    var without = s.hold(_demeaned(s, call, still, entity, time))
    var e = s.p.sub(y, s.p.matmul(x, b))
    var rest = s.hold(_demeaned(s, call, s.hold(e), entity, time))
    # (X less the effects)' e moves with e, and with X by the residual, in which no effect is left
    var r = s.p.add(_turned(s, without, e), _turned(s, s.p.sub(x, still), rest))
    var beta = _moved(s, b, s.hold(_turned(s, without, without)), r)
    if call.output == 0:
        return s.p.reshape(beta, call.out_shape.dims())
    if call.output == 5:
        var left = s.p.sub(y, s.p.matmul(x, beta))
        return s.p.reshape(_demeaned(s, call, left, entity, time), call.out_shape.dims())
    return -1


def _event(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """params, in y. The columns are made again from the times and the cohorts: the relative times from the least one on, without the
    reference, where none of them is missing between two that are there."""
    if call.array(String("weights")) >= 0 or call.output != 0:
        return -1
    var y = _table(s, String("y"))
    var time = _table(s, String("time"))
    var cohort = _table(s, String("cohort"))
    if y < 0 or time < 0 or cohort < 0:
        return -1
    var k = call.out_shape.d[0]
    var one = s.p.full([1, 1], Float32(1))
    var never = s.p.full([1, 1], Float32(call.real("never_treated", 0.0)))
    var reference = s.p.full([1, 1], Float32(call.whole("reference", -1)))
    var on = s.hold(s.p.compare(RULE_NE, cohort, never))
    var away = s.p.add(s.p.mul(on, s.p.sub(time, cohort)), s.p.mul(s.p.sub(one, on), reference))
    if call.at(String("leads")) >= 0:
        away = s.most_of(away, s.p.full([1, 1], Float32(-call.whole("leads", 0))))
    if call.at(String("lags")) >= 0:
        away = s.least_of(away, s.p.full([1, 1], Float32(call.whole("lags", 0))))
    away = s.hold(away)
    var low = s.p.scale(s.p.largest(s.p.scale(away, Float32(-1)), [0]), Float32(-1))
    var names = s.p.add(low, s.p.reshape(_counting(s.p, k), [1, k]))
    names = s.p.add(names, s.p.compare(RULE_GT, s.p.add(names, s.p.full([1, 1], Float32(0.5))), reference))
    var apart = s.p.sub(away, names)
    var columns = s.hold(s.p.mul(on, s.p.compare(RULE_LT, s.p.mul(apart, apart), s.p.full([1, 1], Float32(0.25)))))
    s.refuse(s.p.compare(RULE_EQ, s.p.sum(columns, [0]), s.p.full([1, 1], Float32(0))),
             String("a relative time between two others is missing, and the coefficients have no rule there"))
    var without = s.hold(_demeaned(s, call, columns, True, True))
    var r = _turned(s, without, y)
    var b = _known(s, call, 0)
    return s.p.reshape(_moved(s, b, s.hold(_turned(s, without, without)), r), [k])


def _demean(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = _table(s, String("x"))
    if x < 0:
        return -1
    return s.p.reshape(_demeaned(s, call, x, True, True), call.out_shape.dims())


def _staggered(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """att, in y: each cell's fixed sum of the outcomes (causalx/staggered.mojo), its weights made again from the times, the cohorts and
    the cells the function answered (`others`: group, time)."""
    if call.output != 2 or call.whole("anticipation", 0) != 0 or call.array(String("covariates")) >= 0:
        return -1
    var y = _table(s, String("y"))
    var time = _table(s, String("time"))
    var cohort = _table(s, String("cohort"))
    if y < 0 or time < 0 or cohort < 0:
        return -1
    time = s.hold(time)
    cohort = s.hold(cohort)
    var c = call.out_shape.d[0]
    var group = s.hold(s.p.reshape(s.others[0], [1, c]))
    var at = s.hold(s.p.reshape(s.others[1], [1, c]))
    var one = s.p.full([1, 1], Float32(1))
    var on = s.p.compare(RULE_NE, cohort, s.p.full([1, 1], Float32(call.real("never_treated", 0.0))))
    var member = s.p.mul(on, s.p.compare(RULE_EQ, cohort, group))
    # the time a cell is compared with: the last one below the treatment, or below the cell's own time before it
    var limit = group if call.text("base_period", "varying") == "universal" else s.least_of(group, at)
    var low = s.p.scale(s.p.largest(s.p.scale(time, Float32(-1)), [0]), Float32(-1))
    var top = s.p.largest(time, [0])
    var base = s.p.add(s.p.largest(s.p.mul(s.p.compare(RULE_LT, time, limit), s.p.sub(time, low)), [0]), low)
    # the controls: never treated, or not by the later of the two times; an entity never treated is one treated after every time
    var begun = s.p.add(s.p.mul(on, cohort), s.p.mul(s.p.sub(one, on), s.p.add(top, one)))
    var bound = s.most_of(at, base) if call.text("control_group", "never_treated") == "not_yet_treated" else top
    var controls = s.p.mul(s.p.compare(RULE_GT, begun, bound), s.p.sub(one, member))
    var here = s.p.compare(RULE_EQ, time, at)
    var ours = s.p.div(member, s.p.sum(s.p.mul(member, here), [0]))
    var theirs = s.p.div(controls, s.p.sum(s.p.mul(controls, here), [0]))
    var weights = s.hold(s.p.mul(s.p.sub(here, s.p.compare(RULE_EQ, time, base)), s.p.sub(ours, theirs)))
    return s.p.reshape(s.p.sum(s.p.mul(y, weights), [0]), [c])


# ---------------------------------------------------------------- synthetic control


def _synthetic(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """weights, synthetic and gap. Of the weights above 0, w, and the multiplier m of their sum:
    [X0'X0 1; 1' 0] (w, m) = (X0'x1, 1)."""
    if call.output > 2 or call.real("ridge", 0.0) != 0.0 or (call.at(String("V")) >= 0 and call.text("V", "") != "equal"):
        return -1
    var y1 = _table(s, String("Y1"))
    var y0 = _table(s, String("Y0"))
    if y1 < 0 or y0 < 0:
        return -1
    if s.p.dim(y1, 1) > 1:
        y1 = s.mean(y1, [1])
    var first = call.whole("n_pre", 1)
    var x1 = _table(s, String("X1"))
    var x0 = _table(s, String("X0"))
    if x0 < 0:
        x1 = s.p.narrow(y1, 0, 0, first)
        x0 = s.p.narrow(y0, 0, 0, first)
    elif s.p.dim(x1, 1) > 1:
        x1 = s.mean(x1, [1])
    var w = _known(s, call, 0)
    var n = s.p.dim(w, 0)
    var on = s.hold(s.p.compare(RULE_GT, w, s.p.full([n, 1], _ON)))
    var off = s.p.sub(s.p.full([n, 1], Float32(1)), on)
    var eye = s.p.pattern(n, RULE_EQ)
    var still = s.hold(x0)
    var both = s.p.mul(on, s.p.transpose(on))
    var square = s.p.add(s.p.mul(both, _turned(s, still, still)), s.p.mul(eye, off))
    var system = s.p.join([s.p.join([square, on], 1), s.p.join([s.p.transpose(on), s.p.full([1, 1], Float32(0))], 1)], 0)
    var r = s.p.mul(on, _turned(s, x0, s.p.sub(x1, s.p.matmul(x0, w))))
    var right = s.p.join([s.p.sub(r, s.hold(r)), s.p.full([1, 1], Float32(0))], 0)
    var moved = s.p.add(w, s.p.narrow(_solve(s, s.hold(system), right), 0, 0, n))
    if call.output == 0:
        return s.p.reshape(moved, call.out_shape.dims())
    var path = s.p.matmul(y0, moved)
    if call.output == 1:
        return s.p.reshape(path, call.out_shape.dims())
    return s.p.reshape(s.p.sub(y1, path), call.out_shape.dims())


# ---------------------------------------------------------------- the linear effects


def _effects(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """causalx/dml.mojo dml_effects, stated."""
    var params = s.arg(String("params"))
    if params < 0:
        return -1
    var q = s.p.dim(s.p.line(params), 0)
    var b = s.p.reshape(params, [q, 1])
    var x = _table(s, String("X"))
    var rows = s.p.dim(x, 0) if x >= 0 else 1
    var treatments = max(call.whole("n_treatments", 1), 1)
    var per = q // treatments
    var width = s.p.dim(x, 1) if x >= 0 else 0
    var base = x
    if per == width + 1:
        base = _beside(s, s.p.full([rows, 1], Float32(1)), x)
    if rule == _MARGINAL:
        var table = s.p.reshape(b, [treatments, per])
        return s.p.reshape(s.p.matmul(base, s.p.transpose(table)), call.out_shape.dims())
    var parts = List[Int]()
    for _ in range(treatments):  # small-loop(the treatments)
        parts.append(base)
    var columns = s.p.join(parts, 1) if treatments > 1 else base
    columns = s.p.scale(columns, Float32(call.real("T1", 1.0) - call.real("T0", 0.0)))
    if rule == _MEAN or rule == _MEAN_INTERVAL:
        columns = s.mean(columns, [0])
    var effect = s.p.matmul(columns, b)
    if rule == _EFFECT or rule == _MEAN:
        return s.p.reshape(effect, call.out_shape.dims())
    var cov = _table(s, String("cov"))
    if cov < 0 or call.output > 1:
        return -1
    var square = s.p.sum(s.p.mul(s.p.matmul(columns, cov), columns), [1])
    var z = normal_inv_cdf64(1.0 - 0.5 * call.real("alpha", 0.05))
    var half = s.p.scale(s.p.sqrt(square), Float32(-z) if call.output == 0 else Float32(z))
    return s.p.reshape(s.p.add(effect, half), call.out_shape.dims())


# ---------------------------------------------------------------- the rows


struct CausalxRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("causal."):
            return -1
        var names: List[String] = [
            String("causal.iv2sls_fit"), String("causal.ivliml_fit"), String("causal.ivgmm_fit"), String("causal.did_2x2"),
            String("causal.panel_ols_fit"), String("causal.event_study"), String("causal.demean"), String("causal.synthetic_control"),
            String("causal.linear_dml_effect"), String("causal.linear_dml_effect_interval"), String("causal.linear_dml_ate"),
            String("causal.linear_dml_ate_interval"), String("causal.linear_dml_const_marginal_effect"),
            String("causal.att_gt"),
        ]
        for k in range(len(names)):  # small-loop(the family's functions)
            if names[k] == name:
                return CX_RULE_FIRST + k
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= CX_RULE_FIRST and rule <= _LAST

    @staticmethod
    def words(name: String) raises -> String:
        # (tools/ops/rule_readers.py reads the arguments a rule serves out of these sentences)
        if name == "causal.iv2sls_fit" or name == "causal.ivliml_fit":
            return String(". Its rule serves params, resids and fitted_values in dependent, exog, endog and instruments, without weights")
        if name == "causal.ivgmm_fit":
            return String(". Its rule serves params, resids and fitted_values in dependent, exog, endog and instruments, without weights, for "
                          + "iter_limit 2 and a weight_type that is not 'clustered'")
        if name == "causal.did_2x2":
            return String(". Its rule serves att, params and resids in y and exog, without weights")
        if name == "causal.panel_ols_fit":
            return String(". Its rule serves params and resids in dependent and exog, without weights")
        if name == "causal.event_study":
            return String(". Its rule serves params in y, without weights")
        if name == "causal.demean":
            return String(". Its rule serves demeaned in x")
        if name == "causal.att_gt":
            return String(". Its rule serves att in y, without covariates, for anticipation 0")
        if name == "causal.synthetic_control":
            return String(". Its rule serves weights, synthetic and gap in Y1, Y0, X1 and X0, with V 'equal' and ridge 0")
        if name == "causal.linear_dml_effect" or name == "causal.linear_dml_ate" or name == "causal.linear_dml_const_marginal_effect":
            return String(". Its rule serves the effect in params and X")
        if name == "causal.linear_dml_effect_interval" or name == "causal.linear_dml_ate_interval":
            return String(". Its rule serves lower and upper in params, cov and X")
        return String("")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        # (the clusters decide the covariance, which no rule serves, and not the coefficients)
        var names = List[String]()
        names.append(String("clusters"))
        return names^

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        """The coefficients, where another output is differentiated; of att_gt the cells."""
        if rule == _STAGGERED:
            if call.output == 2:
                for k in range(2):  # small-loop(group and time)
                    outputs.append(k)
                    dims.append([call.out_shape.d[0]])
            return
        var place = 3 if rule == _DID else 0
        if rule > _SYNTH or rule == _DEMEAN or call.output == place:
            return
        var k = 0
        if rule == _SYNTH:
            var at = call.array(String("Y0"))
            if at < 0:
                return
            k = call.in_shapes[at].d[1]
        else:
            if rule == _DID:
                k = 4
            var columns: List[String] = [String("exog"), String("endog")]
            for c in range(len(columns)):  # small-loop(the two arrays of columns)
                var at = call.array(columns[c])
                if at >= 0:
                    k += call.in_shapes[at].d[1] if call.in_shapes[at].ndim == 2 else 1
        outputs.append(place)
        dims.append([k])

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule <= _DID:
            return _instrumented(rule, call, s)
        if rule == _PANEL:
            return _panel(call, s)
        if rule == _EVENT:
            return _event(call, s)
        if rule == _DEMEAN:
            return _demean(call, s)
        if rule == _SYNTH:
            return _synthetic(call, s)
        if rule == _STAGGERED:
            return _staggered(call, s)
        return _effects(rule, call, s)


def rule_rows_causalx(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of these rules to one question of the rule door (module note)."""
    return rule_rows_of[CausalxRules](operation, ask, made)
