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
  att_gt                         causal.att_gt_vjp: a sum of the outcomes a cell, whose weights move with the covariates through two models
  synthetic_control              the weights above 0 solve least squares with the sum 1; the others stay 0
  synthetic_did                  the same twice, each with its ridge, and the units' ridge moves with the donors
  linear_dml_effect, ..          the formula itself
  linear_dml_residuals           linear in its targets, and its own adjoint with adjoint = True; causal.linear_dml_residuals_vjp in the rest
  linear_dml_fit                 least squares of those residuals
  sparse_linear_dml_fit          the lasso's coefficients that are not 0 solve least squares with their signs held
  causal_forest_fit              a leaf's moments are means of the residuals' products over the rows drawn for it
  causal_forest_effect, ..       the system of the moments that the rows' leaves add to, written out

REFUSED in words: weights, clusters and V's other forms where a formula does not read them, more than two fits of the method of moments,
fits over given models, and a forest's decisions.
CARE: once per node, output and set of shapes; the loops are over a call's arguments and treatments. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_implicit import implicit_solve
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ, RULE_GT, RULE_LT, RULE_NE, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_state import STATED_WHOLE
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_text import rule_value_text
from core.d64_words import dsqrt64
from core.member_schema_types import SchemaValue
from core.normal_dist_helpers_run import normal_inv_cdf64

comptime CX_RULE_FIRST = 23040  # this family's: 23040 .. 23069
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
comptime _SYNTH_DID = CX_RULE_FIRST + 14
comptime _DML = CX_RULE_FIRST + 15
comptime _SPARSE = CX_RULE_FIRST + 16
comptime _RESIDUALS = CX_RULE_FIRST + 17
comptime _FOREST_FIT = CX_RULE_FIRST + 18
comptime _FOREST_EFFECT = CX_RULE_FIRST + 19
comptime _FOREST_INTERVAL = CX_RULE_FIRST + 20
comptime _FOREST_MEAN = CX_RULE_FIRST + 21
comptime _FOREST_MARGINAL = CX_RULE_FIRST + 22
comptime _STAGGERED_BACK = CX_RULE_FIRST + 23
comptime _LAST = _STAGGERED_BACK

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


def _kept_by_name(call: RuleCall, mut r: RuleBuild, names: List[String], mut kept: List[Int], mut members: String) raises -> Bool:
    """Those of the arguments `names` that were given, kept for the backward and named in its call; False where one was written into the call
    as numbers, where no backward finds it."""
    for k in range(len(names)):  # small-loop(the function's arrays)
        var at = call.array(names[k])
        if at < 0:
            if call.at(names[k]) >= 0:
                return False
            continue
        members += rule_mark(names[k], len(kept)) + ", "
        kept.append(r.keep_input(at))
    return True


def _settings(call: RuleCall, names: List[String]) raises -> String:
    """The call's own named values `names`, as members behind others."""
    var members = String("")
    for k in range(len(names)):  # small-loop(the function's settings)
        var at = call.at(names[k])
        if at >= 0:
            var fine = True
            members += String(", \"") + names[k] + "\": " + rule_value_text(call.values[at], fine)
    return members


def _panel_settings(call: RuleCall) raises -> String:
    return _settings(call, [String("never_treated"), String("control_group"), String("base_period"), String("anticipation"), String("est_method")])


def _staggered(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """att, in y and in the covariates: causal.att_gt_vjp. The entities, the times and the cohorts are names."""
    var y = call.array(String("y"))
    if call.output != 2 or y < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    if not _kept_by_name(call, r, [String("y"), String("entity"), String("time"), String("cohort"), String("covariates")], kept, members):
        return False
    members += rule_mark(String("grad_att"), len(kept)) + _panel_settings(call)
    kept.append(r.gradient())
    var made = r.backward.call(String("causal.att_gt_vjp"), kept, members, call.in_shapes[y].dims())
    r.give(y, made)
    var given = call.array(String("covariates"))
    if r.wants(given):
        var part = r.backward.output(made, 1, call.in_shapes[given].dims())
        r.give(given, part)
    r.refuse_answer(False, String("an effect is not finite, and has no derivative there"))
    return True


def _staggered_back(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """grad_y of att_gt_vjp, which is linear in grad_att: with h the gradient that reaches it, h . W grad_att = grad_att . (W' h), att_gt's effects of
    the outcomes h. It does not move with y."""
    var g = call.array(String("grad_att"))
    var y = call.array(String("y"))
    if call.output != 0 or g < 0 or y < 0 or r.wants(call.array(String("covariates"))):
        return False
    var kept = List[Int]()
    var members = String("")
    if not _kept_by_name(call, r, [String("entity"), String("time"), String("cohort"), String("covariates")], kept, members):
        return False
    members += rule_mark(String("y"), len(kept)) + _panel_settings(call)
    kept.append(r.gradient())
    var c = call.in_shapes[g].count()
    var made = r.backward.call(String("causal.att_gt"), kept, members, [c])
    var att = r.backward.reshape(r.backward.output(made, 2, [c]), call.in_shapes[g].dims())
    r.give(g, att)
    if r.wants(y):
        r.give_zero(y)
    return True


# ---------------------------------------------------------------- synthetic control


def _simplex(mut s: RuleStatement, w: Int, c: Int, d: Int, ridge: Int) raises -> Int:
    """The weights w (n, 1), known, of min |c w - d|^2 + ridge |w|^2 over weights of at least 0 that add to 1, moving with c (p, n), d (p, 1)
    and ridge ((1, 1), -1 none). Of the weights above 0 and the multiplier m of their sum: [c'c + ridge I, 1; 1', 0] (w, m) = (c'd, 1); the
    others stay 0."""
    var n = s.p.dim(w, 0)
    var on = s.hold(s.p.compare(RULE_GT, w, s.p.full([n, 1], _ON)))
    var off = s.p.sub(s.p.full([n, 1], Float32(1)), on)
    var eye = s.p.pattern(n, RULE_EQ)
    var still = s.hold(c)
    var both = s.p.mul(on, s.p.transpose(on))
    var square = s.p.add(s.p.mul(both, _turned(s, still, still)), s.p.mul(eye, off))
    var pull = _turned(s, c, s.p.sub(d, s.p.matmul(c, w)))
    if ridge >= 0:
        square = s.p.add(square, s.p.mul(s.p.mul(eye, on), s.hold(ridge)))
        pull = s.p.sub(pull, s.p.mul(ridge, w))
    var system = s.p.join([s.p.join([square, on], 1), s.p.join([s.p.transpose(on), s.p.full([1, 1], Float32(0))], 1)], 0)
    var r = s.p.mul(on, pull)
    var right = s.p.join([s.p.sub(r, s.hold(r)), s.p.full([1, 1], Float32(0))], 0)
    return s.p.add(w, s.p.narrow(_solve(s, s.hold(system), right), 0, 0, n))


def _synthetic(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """weights, synthetic and gap."""
    if call.output > 2 or call.real("lambda_", 0.0) != 0.0 or (call.at(String("V")) >= 0 and call.text("V", "") != "equal"):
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
    var moved = _simplex(s, _known(s, call, 0), x0, x1, -1)
    if call.output == 0:
        return s.p.reshape(moved, call.out_shape.dims())
    var path = s.p.matmul(y0, moved)
    if call.output == 1:
        return s.p.reshape(path, call.out_shape.dims())
    return s.p.reshape(s.p.sub(y1, path), call.out_shape.dims())


def _level_out(mut s: RuleStatement, x: Int) raises -> Int:
    """x less the mean of each column."""
    return s.p.sub(x, s.mean(x, [0]))


def _synthetic_did(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """unit_weights, time_weights and gap of causalx/synth.mojo synth_did_fit: two of `_simplex`, whose ridges move with the donors' changes
    before the treatment (`others`: the two weights as the function answered them)."""
    if call.output < 3 or call.output > 5:
        return -1
    var y1 = _table(s, String("Y1"))
    var y0 = _table(s, String("Y0"))
    if y1 < 0 or y0 < 0:
        return -1
    var treated = s.p.dim(y1, 1)
    if treated > 1:
        y1 = s.mean(y1, [1])
    var t = s.p.dim(y0, 0)
    var n = s.p.dim(y0, 1)
    var first = call.whole("n_pre", 1)
    var past0 = s.p.narrow(y0, 0, 0, first)
    var past1 = s.p.narrow(y1, 0, 0, first)
    # sigma^2, the variance of the donors' first differences before the treatment
    var count = (first - 1) * n
    var sigma = -1
    if count > 1:
        var steps = s.p.reshape(s.p.sub(s.p.narrow(past0, 0, 1, first - 1), s.p.narrow(past0, 0, 0, first - 1)), [count, 1])
        var apart = _level_out(s, steps)
        sigma = s.p.scale(s.p.sum(s.p.mul(apart, apart), [0]), Float32(1.0 / Float64(count - 1)))
    var ridge = -1
    if call.at(String("zeta")) >= 0:
        var zeta = call.real("zeta", 0.0)
        if zeta > 0.0:
            ridge = s.p.full([1, 1], Float32(zeta * zeta * Float64(first)))
    elif sigma >= 0:
        ridge = s.p.scale(sigma, Float32(dsqrt64(Float64(treated * (t - first))) * Float64(first)))
    var units = s.hold(s.p.reshape(s.answer if call.output == 3 else s.others[0], [n, 1]))
    var times = s.hold(s.p.reshape(s.answer if call.output == 4 else (s.others[1] if call.output == 5 else s.others[0]), [first, 1]))
    var moved = units
    if call.output != 4:
        moved = _simplex(s, units, _level_out(s, past0), _level_out(s, past1), ridge)
        if call.output == 3:
            return s.p.reshape(moved, [n])
    var later = s.p.transpose(s.mean(s.p.narrow(y0, 0, first, t - first), [0]))
    var small = s.p.scale(sigma, Float32(1e-12 * Float64(n))) if sigma >= 0 else -1
    times = _simplex(s, times, _level_out(s, s.p.transpose(past0)), _level_out(s, later), small)
    if call.output == 4:
        return s.p.reshape(times, [first])
    var own = s.p.sub(y1, _turned(s, times, past1))
    var theirs = s.p.sub(y0, _turned(s, times, past0))
    return s.p.reshape(s.p.sub(own, s.p.matmul(theirs, moved)), [t])


# ---------------------------------------------------------------- double machine learning


def _residuals(mut s: RuleStatement, call: RuleCall, y: Int) raises -> Int:
    """causal.linear_dml_residuals of y (n, k) with the call's X, W, weights, groups and folds: linear in y. Where a gradient is asked in X, W or
    the weights it is a call with a rule of its own (`_residuals_moved`)."""
    if s.wants(String("X")) or s.wants(String("W")) or s.wants(String("sample_weight")):
        var keys = List[String]()
        var given = List[Int]()
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            var name = call.array_keys[k]
            if name == "X" or name == "W" or name == "sample_weight" or name == "groups":
                keys.append(name.copy())
                given.append(s.raw[k])
        keys.append(String("Y"))
        given.append(y)
        var named = List[String]()
        var values = List[SchemaValue]()
        var folds: List[String] = [String("cv"), String("mc_iters"), String("random_state")]
        for k in range(len(folds)):  # small-loop(the folds' settings)
            var at = call.at(folds[k])
            if at >= 0:
                named.append(folds[k].copy())
                values.append(call.values[at].copy())
        return s.call_with(String("causal.linear_dml_residuals"), keys, given, named, values, s.p.dims(y))
    var args = List[Int]()
    var members = String("")
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        var name = call.array_keys[k]
        if name == "X" or name == "W" or name == "sample_weight" or name == "groups":
            members += rule_mark(name, len(args)) + ", "
            args.append(s.raw[k])
    members += rule_mark(String("Y"), len(args))
    args.append(y)
    var names: List[String] = [String("cv"), String("mc_iters"), String("random_state")]
    for k in range(len(names)):  # small-loop(the folds' settings)
        var at = call.at(names[k])
        if at >= 0:
            var fine = True
            members += String(", \"") + names[k] + "\": " + rule_value_text(call.values[at], fine)
    var other = members + ", \"adjoint\": true"
    return s.linear(String("causal.linear_dml_residuals"), args, members, other, s.p.dims(y))


def _residuals_moved(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """causal.linear_dml_residuals itself, R = A Y with A made of X, W and the weights: in Y its adjoint, and in the others
    causal.linear_dml_residuals_vjp. Of the adjoint, A' Y with the gradient h: h . A' Y = Y . A h, so in Y it is A h, and in the others the gradient
    of the residuals of h given Y as theirs."""
    var y = call.array(String("Y"))
    if y < 0:
        return False
    var models: List[String] = [String("X"), String("W"), String("sample_weight")]
    var moved = False
    for k in range(3):  # small-loop(what the models read)
        moved = moved or r.wants(call.array(models[k]))
    var kept = List[Int]()
    var members = String("")
    if not _kept_by_name(call, r, [String("X"), String("W"), String("sample_weight"), String("groups")], kept, members):
        return False
    var own = r.keep_input(y) if moved else -1
    var g = r.gradient()
    var turned = call.truth("adjoint", False)
    var folds = _settings(call, [String("cv"), String("mc_iters"), String("random_state")])
    var dims = call.in_shapes[y].dims()
    if turned or not moved:
        var args = kept.copy()
        args.append(g)
        var linear = members + rule_mark(String("Y"), len(kept)) + folds
        if not turned:
            linear += ", \"adjoint\": true"
        r.give(y, r.backward.call(String("causal.linear_dml_residuals"), args, linear, dims))
    if not moved:
        return True
    var args = kept.copy()
    args.append(g if turned else own)
    args.append(own if turned else g)
    var made = r.backward.call(String("causal.linear_dml_residuals_vjp"), args,
                               members + rule_mark(String("Y"), len(kept)) + ", " + rule_mark(String("grad_residuals"), len(kept) + 1) + folds, dims)
    if not turned:
        r.give(y, made)
    for k in range(3):  # small-loop(what the models read: outputs 1, 2 and 3)
        var at = call.array(models[k])
        if r.wants(at):
            var part = r.backward.output(made, k + 1, call.in_shapes[at].dims())
            r.give(at, part)
    return True


def _own_models(call: RuleCall, s: RuleStatement, treatment: Bool) raises -> Bool:
    """The fit's residuals are `_residuals`: default models, rows that are not dealt by a binary treatment. treatment: of T's too."""
    # ('auto' is the default linear model, as None is)
    return not ((call.at(String("model_y")) >= 0 and not call.is_text("model_y")) or call.truth("discrete_treatment", False) or (
        treatment and call.at(String("model_t")) >= 0 and not call.is_text("model_t")))


def _dml_columns(mut s: RuleStatement, call: RuleCall, t: Int) raises -> Int:
    """causalx/dml.mojo dml_columns of the residuals t (n, d)."""
    var n = s.p.dim(t, 0)
    var x = _table(s, String("X"))
    var base = x
    if x < 0 or call.truth("fit_cate_intercept", True):
        base = _beside(s, s.p.full([n, 1], Float32(1)), x)
    var parts = List[Int]()
    for j in range(s.p.dim(t, 1)):  # small-loop(the treatments)
        parts.append(s.p.mul(base, s.p.narrow(t, 1, j, 1)))
    return s.p.join(parts, 1) if len(parts) > 1 else parts[0]


def _coefficients(mut s: RuleStatement, call: RuleCall, b: Int, d: Int) raises -> Int:
    """params, intercept_ or coef_ of the coefficients b (q, 1)."""
    if call.output == 0:
        return s.p.reshape(b, call.out_shape.dims())
    var per = s.p.dim(b, 0) // d
    var table = s.p.reshape(b, [d, per])
    var level = call.truth("fit_cate_intercept", True)
    if call.output == 2 and level:
        return s.p.reshape(s.p.narrow(table, 1, 0, 1), call.out_shape.dims())
    if call.output == 3 and per > (1 if level else 0):
        var skip = 1 if level else 0
        return s.p.reshape(s.p.narrow(table, 1, skip, per - skip), call.out_shape.dims())
    return -1


def _dml(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """params, intercept_, coef_ and the residuals in Y and T: least squares of the one residual on the other times (1, X)."""
    var y = _table(s, String("Y"))
    var t = _table(s, String("T"))
    if y < 0 or t < 0 or not _own_models(call, s, True):
        return -1
    var d = s.p.dim(t, 1)
    var both = _residuals(s, call, s.p.join([y, t], 1))
    var ry = s.p.narrow(both, 1, 0, 1)
    var rt = s.p.narrow(both, 1, 1, d)
    if call.output == 6:
        return s.p.reshape(ry, call.out_shape.dims())
    if call.output == 7:
        return s.p.reshape(rt, call.out_shape.dims())
    var f = _dml_columns(s, call, rt)
    var weights = _table(s, String("sample_weight"))
    var wf = f if weights < 0 else s.p.mul(f, weights)
    return _coefficients(s, call, _solve(s, _turned(s, wf, f), _turned(s, wf, ry)), d)


def _sparse(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """params, intercept_, coef_, residuals_y and lasso_params in Y, for penalties that are given: the lasso's coefficients above 0 in size
    solve least squares with their signs held, and M, which Y does not enter, frees them (`others`: residuals_t, lasso_params, inverse).
    residuals_y in X and W too; M moves with them and with T, by lassos of its own, and no gradient is given of half of it."""
    var y = _table(s, String("Y"))
    var moved = s.wants(String("X")) or s.wants(String("W"))
    if y < 0 or not _own_models(call, s, False) or s.wants(String("T")) or (moved and call.output != 6):
        return -1
    var ry = _residuals(s, call, y)
    var n = s.p.dim(ry, 0)
    if call.output == 6:
        return s.p.reshape(ry, call.out_shape.dims())
    if call.real("alpha", 0.0) <= 0.0 or call.real("alpha_cov", 0.0) <= 0.0:
        return -1
    var f = s.hold(_dml_columns(s, call, s.others[0]))
    var q = s.p.dim(f, 1)
    var b = s.hold(s.p.reshape(s.answer if call.output == 8 else s.others[1], [q, 1]))
    var on = s.hold(s.p.compare(RULE_NE, b, s.p.full([q, 1], Float32(0))))
    var off = s.p.sub(s.p.full([q, 1], Float32(1)), on)
    var square = s.p.add(s.p.mul(s.p.mul(on, s.p.transpose(on)), _turned(s, f, f)), s.p.mul(s.p.pattern(q, RULE_EQ), off))
    b = _moved(s, b, s.hold(square), s.p.mul(on, _turned(s, f, ry)))
    if call.output == 8:
        return s.p.reshape(b, call.out_shape.dims())
    var left = s.p.sub(ry, s.p.matmul(f, b))
    var freed = s.p.scale(s.p.matmul(s.hold(s.others[2]), _turned(s, f, left)), Float32(1.0 / Float64(n)))
    return _coefficients(s, call, s.p.add(b, freed), s.p.dim(s.others[0], 1))


# ---------------------------------------------------------------- the causal forest


def _forest_width(d: Int) -> Int:
    return d * (d + 1) // 2 + 2 * d + 2


def _place(i: Int, j: Int, d: Int) -> Int:
    """causalx/forest.mojo cf_place: where the moment of i <= j stands, 0 the level, 1 .. d the treatments."""
    var squares = d * (d + 1) // 2
    if i > 0:
        return (i - 1) * d - (i - 1) * (i - 2) // 2 + (j - i)
    return squares + j - 1 if j > 0 else squares + 2 * d + 1


def _side(i: Int, d: Int) -> Int:
    var squares = d * (d + 1) // 2
    return squares + d + i - 1 if i > 0 else squares + 2 * d


def _leaves(mut s: RuleStatement, x: Int, arrays: List[Int], trees: Int) raises -> Int:
    """(rows of x, trees): the leaves, which no gradient passes. arrays: offsets, feature, threshold, left, as numbers."""
    var names: List[String] = [String("X"), String("offsets"), String("feature"), String("threshold"), String("left")]
    var args: List[Int] = [s.hold(x)]
    var members = rule_mark(names[0], 0)
    for k in range(4):  # small-loop(the trees' arrays)
        args.append(s.p.line(arrays[k]))
        members += ", " + rule_mark(names[k + 1], k + 1)
    return s.hold(s.p.call(String("causal.causal_forest_apply"), args, members, [s.p.dim(x, 0), trees]))


def _forest_fit(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """moments and the residuals in Y and T, the trees held: a leaf's moments are means over the rows drawn for it, which
    causal.causal_forest_rows says again (`others`: offsets, feature, threshold, left)."""
    var y = _table(s, String("Y"))
    var t = _table(s, String("T"))
    var x = _table(s, String("X"))
    if y < 0 or t < 0 or x < 0 or not _own_models(call, s, True):
        return -1
    var n = s.p.dim(y, 0)
    var d = s.p.dim(t, 1)
    var both = _residuals(s, call, s.p.join([y, t], 1))
    var ry = s.p.narrow(both, 1, 0, 1)
    var rt = s.p.narrow(both, 1, 1, d)
    if call.output == 5:
        return s.p.reshape(ry, call.out_shape.dims())
    if call.output == 6:
        return s.p.reshape(rt, call.out_shape.dims())
    if call.output != 4:
        return -1
    var trees = call.whole("n_estimators", 100)
    var size = Int(call.real("max_samples", 0.45) * Float64(n))
    var each = size - size // 2 if call.truth("honest", True) else size
    var nodes = call.out_shape.d[0]
    var leaves = _leaves(s, x, s.others.copy(), trees)
    var named = List[String]()
    var values = List[SchemaValue]()
    var names: List[String] = [String("n_estimators"), String("max_samples"), String("honest"), String("inference"), String("subforest_size"),
                               String("random_state")]
    for k in range(len(names)):  # small-loop(the draws' settings)
        var at = call.at(names[k])
        if at >= 0:
            named.append(names[k].copy())
            values.append(call.values[at].copy())
    var rows = s.hold(s.call_with(String("causal.causal_forest_rows"), [String("X")], [s.hold(x)], named, values, [trees, each]))
    var own = _spread(s.p, s.p.reshape(_counting(s.p, trees), [trees, 1]), [trees, each])
    var m = trees * each
    var at = s.hold(s.p.reshape(_index(s.p, leaves, [rows, own], [trees, each]), [m]))
    var line = s.p.reshape(rows, [m])
    var yy = _index(s.p, ry, [line], [m])
    var tt = _index(s.p, rt, [line], [m])
    var w = _table(s, String("sample_weight"))
    var ww = s.p.full([m, 1], Float32(1)) if w < 0 else _index(s.p, w, [line], [m])
    var wt = s.p.mul(tt, ww)
    var parts = List[Int]()
    for i in range(d):  # small-loop(the treatments)
        # the products of treatment i with itself and those behind it
        parts.append(s.p.mul(s.p.narrow(wt, 1, i, 1), s.p.narrow(tt, 1, i, d - i)))
    parts.append(wt)
    parts.append(s.p.mul(wt, yy))
    parts.append(s.p.mul(yy, ww))
    parts.append(ww)
    var width = _forest_width(d)
    var sums = _add_at(s.p, [nodes, width], [at], [m], s.p.join(parts, 1))
    var count = s.p.narrow(sums, 1, width - 1, 1)  # (the sum of the leaf's weights)
    var none = s.p.compare(RULE_EQ, count, s.p.full([1, 1], Float32(0)))
    return s.p.reshape(s.p.div(sums, s.p.add(count, none)), call.out_shape.dims())


struct _Factor(Movable):
    """causalx/forest.mojo's L D L' of one system a row, each number a column (m, 1); `first` 0: with a level."""
    var lower: List[Int]
    var pivot: List[Int]
    var first: Int
    var sides: Int

    def __init__(out self, mut s: RuleStatement, sums: List[Int], d: Int, first: Int) raises:
        self.first = first
        self.sides = d + 1
        self.lower = List[Int](length=self.sides * self.sides, fill=-1)
        self.pivot = List[Int](length=self.sides, fill=-1)
        var n = self.sides
        for j in range(first, n):  # small-loop(the system's sides)
            var own = sums[_place(j, j, d)]
            var rest = own
            for i in range(first, j):  # small-loop(the sides before it)
                var v = sums[_place(i, j, d)]
                for k in range(first, i):  # small-loop(the sides before that)
                    v = s.p.sub(v, s.p.mul(s.p.mul(self.lower[j * n + k], self.lower[i * n + k]), self.pivot[k]))
                var l = s.p.div(v, self.pivot[i])
                self.lower[j * n + i] = l
                rest = s.p.sub(rest, s.p.mul(s.p.mul(l, l), self.pivot[i]))
            self.pivot[j] = rest
            s.refuse(s.p.sub(s.p.full([1, 1], Float32(1)), s.p.compare(RULE_GT, rest, s.p.scale(own, Float32(1e-6)))),
                     String("a treatment is not told from the level or the others at a row's leaves"))

    def solve(self, mut s: RuleStatement, right: List[Int]) raises -> List[Int]:
        """The solution, side by side (`right`'s places before `first` are not read, and stay)."""
        var n = self.sides
        var b = right.copy()
        for i in range(self.first, n):  # small-loop(the system's sides)
            for k in range(self.first, i):  # small-loop(the sides before it)
                b[i] = s.p.sub(b[i], s.p.mul(self.lower[i * n + k], b[k]))
        for back in range(n - self.first):  # small-loop(the sides, from the last)
            var i = n - 1 - back
            b[i] = s.p.div(b[i], self.pivot[i])
            for k in range(i + 1, n):  # small-loop(the sides behind it)
                b[i] = s.p.sub(b[i], s.p.mul(self.lower[k * n + i], b[k]))
        return b^


def _forest_effects(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """causalx/forest.mojo cf_effect_cell in moments, the leaves held."""
    var x = _table(s, String("X"))
    var moments = _table(s, String("moments"))
    var arrays: List[Int] = [s.arg(String("offsets")), s.arg(String("feature")), s.arg(String("threshold")), s.arg(String("left"))]
    if x < 0 or moments < 0 or min(min(arrays[0], arrays[1]), min(arrays[2], arrays[3])) < 0 or s.wants(String("X")):
        return -1
    var m = s.p.dim(x, 0)
    var trees = s.p.dim(s.p.line(arrays[0]), 0) - 1
    var width = s.p.dim(moments, 1)
    var d = 1
    while _forest_width(d) < width:  # small-loop(the treatments: 8 at most)
        d += 1
    var first = 0 if call.truth("fit_intercept", True) else 1
    var at = s.p.reshape(_leaves(s, x, arrays, trees), [m * trees])
    var lines = s.p.reshape(_index(s.p, moments, [at], [m * trees]), [m, trees, width])
    var whole = s.p.reshape(s.p.sum(lines, [1]), [m, width])
    var sums = List[Int]()
    for k in range(width):  # small-loop(the moments)
        sums.append(s.p.narrow(whole, 1, k, 1))
    var factor = _Factor(s, sums, d, first)
    var right = List[Int]()
    for i in range(d + 1):  # small-loop(the system's sides)
        right.append(sums[_side(i, d)])
    var theta = factor.solve(s, right)
    if rule == _FOREST_MARGINAL:
        var each = List[Int]()
        for i in range(1, d + 1):  # small-loop(the treatments)
            each.append(theta[i])
        return s.p.reshape(s.p.join(each, 1) if d > 1 else each[0], call.out_shape.dims())
    var effect = theta[1]
    for i in range(2, d + 1):  # small-loop(the treatments)
        effect = s.p.add(effect, theta[i])
    var move = call.real("T1", 1.0) - call.real("T0", 0.0)
    effect = s.p.scale(effect, Float32(move))
    if rule == _FOREST_MEAN:
        effect = s.mean(effect, [0])
    if rule != _FOREST_INTERVAL:
        return s.p.reshape(effect, call.out_shape.dims())
    if call.output > 1:
        return -1
    # the influence of each tree, and the bags' spread less what one bag's trees differ by
    var one = s.p.full([m, 1], Float32(1))
    var units = List[Int](length=d + 1, fill=one)
    units[0] = s.p.full([m, 1], Float32(0))
    var turn = factor.solve(s, units)
    var psi = -1
    for i in range(first, d + 1):  # small-loop(the system's sides)
        var off = s.p.reshape(s.p.narrow(lines, 2, _side(i, d), 1), [m, trees])
        for j in range(first, d + 1):  # small-loop(the system's sides)
            var a = s.p.reshape(s.p.narrow(lines, 2, _place(min(i, j), max(i, j), d), 1), [m, trees])
            off = s.p.sub(off, s.p.mul(a, theta[j]))
        var part = s.p.mul(off, turn[i])
        psi = part if psi < 0 else s.p.add(psi, part)
    var bag = call.whole("subforest_size", 4)
    var bags = trees // bag
    var mean = s.p.reshape(s.mean(s.p.reshape(psi, [m, bags, bag]), [2]), [m, bags])
    var between = s.mean(s.p.mul(mean, mean), [1])
    var all = s.mean(s.p.mul(psi, psi), [1])
    var within = s.p.scale(s.p.sub(all, between), Float32(1.0 / Float64(bag - 1)))
    var wide = s.p.scale(s.most_of(between, within), Float32(dsqrt64(2.0 / Float64(bags))))
    s.refuse(s.p.sub(one, s.p.compare(RULE_GT, wide, s.p.full([1, 1], Float32(0)))), String("the trees all agree at a row, and the spread's root has no derivative there"))
    var variance = s.formula(String("g+e*0.3989422804014327*exp(0-0.5*(g/e)*(g/e))/ndtr(g/e)"), [String("g"), String("e")],
                             [s.p.sub(between, within), wide])
    var z = normal_inv_cdf64(1.0 - 0.5 * call.real("alpha", 0.05)) * (move if move >= 0.0 else -move) * Float64(trees)
    var half = s.p.scale(s.p.sqrt(variance), Float32(-z) if call.output == 0 else Float32(z))
    return s.p.reshape(s.p.add(effect, half), call.out_shape.dims())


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
            String("causal.att_gt"), String("causal.synthetic_did"), String("causal.linear_dml_fit"), String("causal.sparse_linear_dml_fit"),
            String("causal.linear_dml_residuals"), String("causal.causal_forest_fit"), String("causal.causal_forest_effect"),
            String("causal.causal_forest_effect_interval"), String("causal.causal_forest_ate"),
            String("causal.causal_forest_const_marginal_effect"), String("causal.att_gt_vjp"),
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
            return String(". Its rule serves att in y and covariates; the entities, the times and the cohorts are names")
        if name == "causal.att_gt_vjp":
            return String(". Its rule serves grad_y in grad_att and y, where covariates has no gradient; grad_covariates has none")
        if name == "causal.synthetic_control":
            return String(". Its rule serves weights, synthetic and gap in Y1, Y0, X1 and X0, with V 'equal' and lambda_ 0")
        if name == "causal.linear_dml_effect" or name == "causal.linear_dml_ate" or name == "causal.linear_dml_const_marginal_effect":
            return String(". Its rule serves the effect in params and X")
        if name == "causal.linear_dml_effect_interval" or name == "causal.linear_dml_ate_interval":
            return String(". Its rule serves lower and upper in params, cov and X")
        if name == "causal.synthetic_did":
            return String(". Its rule serves unit_weights, time_weights and gap in Y1 and Y0")
        if name == "causal.linear_dml_fit":
            return String(". Its rule serves params, intercept_, coef_, residuals_y and residuals_t in Y, T, X, W and sample_weight, with the default "
                          + "model_y and model_t and discrete_treatment False")
        if name == "causal.sparse_linear_dml_fit":
            return String(". Its rule serves params, intercept_, coef_, residuals_y and lasso_params in Y, and residuals_y in X and W too, with the "
                          + "default model_y, discrete_treatment False, and alpha and alpha_cov given")
        if name == "causal.linear_dml_residuals":
            return String(". Its rule serves residuals in Y, X, W and sample_weight; the folds are held")
        if name == "causal.causal_forest_fit":
            return String(". Its rule serves moments, residuals_y and residuals_t in Y, T, X, W and sample_weight, with the default model_y and "
                          + "model_t and discrete_treatment False; the trees' splits are held")
        if name == "causal.causal_forest_effect" or name == "causal.causal_forest_ate" or name == "causal.causal_forest_const_marginal_effect":
            return String(". Its rule serves the effect in moments")
        if name == "causal.causal_forest_effect_interval":
            return String(". Its rule serves lower and upper in moments")
        return String("")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        # (the clusters decide the covariance, which no rule serves, and not the coefficients)
        var names = List[String]()
        names.append(String("clusters"))
        return names^

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule != _RESIDUALS and rule != _STAGGERED and rule != _STAGGERED_BACK

    @staticmethod
    def inlines(rule: Int) -> Bool:
        # (the fits' statements call the residuals)
        return rule == _RESIDUALS

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == _RESIDUALS:
            return _residuals_moved(call, r)
        if rule == _STAGGERED_BACK:
            return _staggered_back(call, r)
        return _staggered(call, r)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        """The coefficients, where another output is differentiated; of att_gt the cells; of synthetic_did the weights; of the sparse fit
        and the forest's what their rules name `others`."""
        if rule == _SYNTH_DID:
            var at = call.array(String("Y0"))
            if at >= 0:
                if call.output != 3:
                    outputs.append(3)
                    dims.append([call.in_shapes[at].d[1]])
                if call.output != 4:
                    outputs.append(4)
                    dims.append([call.whole("n_pre", 1)])
            return
        if rule == _SPARSE:
            var at = call.array(String("T"))
            if at < 0 or call.output == 6:
                return
            var d = call.in_shapes[at].d[1] if call.in_shapes[at].ndim == 2 else 1
            var x = call.array(String("X"))
            var p = 0
            if x >= 0:
                p = call.in_shapes[x].d[1] if call.in_shapes[x].ndim == 2 else 1
            var q = d * (p + (1 if call.truth("fit_cate_intercept", True) else 0))
            outputs.append(7)
            dims.append([call.in_shapes[at].d[0], d])
            if call.output != 8:
                outputs.append(8)
                dims.append([q])
                outputs.append(9)
                dims.append([q, q])
            return
        if rule == _FOREST_FIT:
            if call.output == 4:
                var nodes = call.out_shape.d[0]
                for k in range(4):  # small-loop(offsets, feature, threshold and left)
                    outputs.append(k if k == 2 else k + STATED_WHOLE)
                    dims.append([call.whole("n_estimators", 100) + 1 if k == 0 else nodes])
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
        if rule == _SYNTH_DID:
            return _synthetic_did(call, s)
        if rule == _DML:
            return _dml(call, s)
        if rule == _SPARSE:
            return _sparse(call, s)
        if rule == _FOREST_FIT:
            return _forest_fit(call, s)
        if rule > _FOREST_FIT:
            return _forest_effects(rule, call, s)
        return _effects(rule, call, s)


def rule_rows_causalx(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of these rules to one question of the rule door (module note)."""
    return rule_rows_of[CausalxRules](operation, ask, made)
