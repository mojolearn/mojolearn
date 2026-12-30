# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE VARIOGRAM MODELS (lane w1097; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the class since lane w1110e, answered by
covariance/rule_rows_estimators.mojo; geostat/items.mojo `model_rho`, `hole_rho`, `unbounded_gamma` say each), s = h / r with r the
range, p the partial sill, c the nugget: variogram c + p (1 - rho(s)), covariance p rho(s). G is the gradient of the answer. With
q = -drho/ds,
  variogram   dh = G p q / r    dr = -G p q s / r    dp = G (1 - rho)    dc = G
  covariance  dh = -G p q / r   dr = G p q s / r     dp = G rho          dc = 0
  q: spherical 1.5 (1 - s^2) below the range, else 0 (AT THE RANGE both pieces have the slope 0, the one value they share);
     exponential 3 e^(-3s); gaussian 6.125 s e^(-(1.75 s)^2); matern e^-s, 3 s e^-a (a = sqrt(3) s), (5/3) s (1 + a) e^-a (a =
     sqrt(5) s) at nu 1/2, 3/2, 5/2; hole-effect 3 (2 - 3s) e^(-3s); nugget: no h, no range, c + p
  linear p h + c; power p h^e + c, e the range word: dh = G p e h^(e-1), de = G p h^e log h
AT h = 0 the slope is the one from the right, for no distance is below 0. A FITTED model has the same derivative in h, at the
parameters its fit found. rho itself is the class's own covariance at p = 1. psill,
range and nugget are inputs where the construction was given them as tensors (autograd/member_node.mojo).

CARE: built once per binding. A backward calls each function it needs once (the psill: one evaluation of the model). State: none.
Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: host numbers that enter the gradient's bits
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_LT
from autograd.member_rule_kit import member_keep, member_read, member_refuse, member_setting_refuse, MR_EXP, MR_LOG
from autograd.rankn import ShapeN


def _setting(call: RuleCall, name: String, first: Int) -> Int:
    """The input that is setting `name` given as a tensor, -1 for one that is a number; `first`: the first such input."""
    var at = call.at(String("@set:") + name)
    return -1 if at < 0 else first + Int(call.values[at].number)


def _as_one(mut r: RuleBuild, kept: Int, table: Int, k: Int, number: Float64, ones: List[Int]) raises -> Int:
    """A parameter as one value that broadcasts against h: the tensor given for it (`kept`), number k of a fit's (`table`),
    or the construction's."""
    if kept >= 0:
        return r.backward.reshape(kept, ones)
    if table >= 0:
        var one = r.backward.narrow(table, 0, k, 1)
        return r.backward.reshape(one, ones)
    return r.backward.full(ones, Float32(number))


def _give_one(mut r: RuleBuild, i: Int, v: Int) raises:
    """The sum of v's values as the gradient of input i, which holds one value (whatever its axes)."""
    var line = r.backward.line(v)
    var total = r.backward.sum(line, [0])
    var dims = r.forward.shapes[i].dims()
    var laid = r.backward.reshape(total, dims)
    r.give(i, laid)


def _unit_model(mut p: RuleProgram, model: String, nu: Float64, width: Int, h: Int) raises -> Int:
    """The model itself at a partial sill of 1 and no nugget, by the library's own class: its correlation rho(h), or h^e
    of 'power'."""
    var text = String("{\"@new\": {\"model\": \"") + model + "\", \"nu\": " + String(nu)
    text += ", \"psill\": 1.0, \"nugget\": 0.0, \"range\": {\"@value\": 0}}}"
    var made = p.node(OPS_FUNCTION, [width], fn_node_words(String("VariogramModel"), text), List[Float32](), ShapeN.of([1]))
    var path = String("VariogramModel.variogram") if model == "power" else String("VariogramModel.covariance")
    var words = fn_node_words(path, String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"))
    var shape = p.shapes[h]
    return p.node(OPS_FUNCTION, [made, h], words, List[Float32](), shape)


def _falling(mut p: RuleProgram, model: String, nu: Float64, s: Int) raises -> Int:
    """-drho/ds of a model at s = h / range >= 0 (module note)."""
    if model == "spherical":
        var one = p.number(s, Float32(1))
        var square = p.mul(s, s)
        var rest = p.sub(one, square)
        var inside = p.compare(RULE_LT, s, one)
        var kept = p.mul(rest, inside)
        return p.scale(kept, Float32(1.5))
    if model == "gaussian":
        var square = p.mul(s, s)
        var less = p.scale(square, Float32(-3.0625))
        var decay = p._unary(MR_EXP, less)
        var product = p.mul(s, decay)
        return p.scale(product, Float32(6.125))
    if model == "matern":
        var rate = 1.0 if nu == 0.5 else (dsqrt64(3.0) if nu == 1.5 else dsqrt64(5.0))
        var a = p.scale(s, Float32(rate))
        var less = p.scale(a, Float32(-1))
        var decay = p._unary(MR_EXP, less)
        if nu == 0.5:
            return decay
        var product = p.mul(s, decay)
        if nu == 1.5:
            return p.scale(product, Float32(3))
        var one = p.number(a, Float32(1))
        var up = p.add(a, one)
        var whole = p.mul(product, up)
        return p.scale(whole, Float32(5.0 / 3.0))
    # exponential and hole-effect: a decay of 3 s, the second times 2 - 3 s
    var t = p.scale(s, Float32(3))
    var less = p.scale(t, Float32(-1))
    var decay = p._unary(MR_EXP, less)
    if model == "hole-effect":
        var two = p.number(t, Float32(2))
        var turn = p.sub(two, t)
        decay = p.mul(decay, turn)
    return p.scale(decay, Float32(3))


def variogram_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """VariogramModel.variogram and .covariance (module note): h of any shape, and psill, range and nugget where the
    construction was given them as tensors."""
    var x = call.array("X")
    var state = call.array("@state")
    if x < 0 or state < 0 or call.output != 0 or call.in_ids[x]:
        return False
    var covariance = call.name.endswith(".covariance")
    var model = call.text("model", String("spherical"))
    var nu = call.real("nu", 1.5)
    if call.complex or (model != "nugget" and model != "spherical" and model != "exponential" and model != "gaussian"
                        and model != "matern" and model != "hole-effect" and model != "linear" and model != "power"):
        return False
    var named = 0
    for k in range(len(call.keys)):  # small-loop(the rule's values: a handful)
        if call.keys[k].startswith("@set:"):
            named += 1
    if call.named("@fit") and named == 0:
        # (a model fitted on tensors: its parameters are a robust fit's, solved by iterations. Its answers' derivative in the
        # distances is the one below, at the fitted parameters: a loss that needs no more has fitted on detached tensors)
        if not member_setting_refuse(call, r):
            member_refuse(r, String("the model was fitted on tensors that require a gradient, and no rule goes through its ")
                          + "fit, a robust one solved by iterations. Fitted on detached tensors it has a derivative in the "
                          + "distances")
        return True
    var first = len(call.in_shapes) - named
    if first != 2:
        return False
    var psill = _setting(call, String("psill"), first)
    var reach = _setting(call, String("range"), first)
    var nugget = _setting(call, String("nugget"), first)
    var fitted = call.whole("#variogram_model_parameters_", 0) > 0  # (no fit: no such attribute)
    var h = r.keep_input(x)
    var kept_psill = r.keep_input(psill) if psill >= 0 else -1
    var kept_reach = r.keep_input(reach) if reach >= 0 else -1
    var table = member_keep(r, call, state, String("variogram_model_parameters_"), [3]) if fitted else -1
    var g = r.gradient()
    var ones = List[Int](length=call.in_shapes[x].ndim, fill=1)
    if nugget >= 0:
        if covariance:
            r.give_zero(nugget)  # (the nugget lies on the variogram alone)
        else:
            _give_one(r, nugget, g)
    if model == "nugget":  # (nugget + psill at every h; its covariance is 0)
        r.give_zero(x)
        r.give_zero(reach)
        if covariance:
            r.give_zero(psill)
        elif psill >= 0:
            _give_one(r, psill, g)
        return True
    var scale = _as_one(r, kept_psill, table, 0, call.real("psill", 1.0), ones)
    if model == "linear":  # (psill h + nugget: the range is not read)
        r.give_zero(reach)
        if r.wants(x):
            var back = r.backward.mul(g, scale)
            r.give(x, back)
        if psill >= 0:
            var part = r.backward.mul(g, h)
            _give_one(r, psill, part)
        return True
    var width = _as_one(r, kept_reach, table, 1, call.real("range", 1.0), ones)
    var unit = -1
    if psill >= 0 or model == "power":
        unit = _unit_model(r.backward, model, nu, width, h)
    if model == "power":
        return _power_model(call, r, x, psill, reach, state, fitted, g, h, scale, width, unit, ones)
    ref p = r.backward
    if psill >= 0:
        var share = unit
        if not covariance:
            var one = p.number(unit, Float32(1))
            share = p.sub(one, unit)
        var part = p.mul(g, share)
        _give_one(r, psill, part)
    if r.wants(x) or reach >= 0:
        var s = r.backward.div(h, width)
        var fall = _falling(r.backward, model, nu, s)
        var steep = r.backward.mul(fall, scale)
        steep = r.backward.div(steep, width)
        var back = r.backward.mul(g, steep)
        if covariance:
            back = r.backward.scale(back, Float32(-1))
        r.give(x, back)
        if reach >= 0:
            var along = r.backward.mul(back, s)
            var less = r.backward.scale(along, Float32(-1))
            _give_one(r, reach, less)
    return True


def _power_model(call: RuleCall, mut r: RuleBuild, x: Int, psill: Int, reach: Int, state: Int, fitted: Bool, g: Int, h: Int,
                 scale: Int, exponent: Int, unit: Int, ones: List[Int]) raises -> Bool:
    """'power', psill h^e + nugget, `unit` h^e: in h psill e h^e / h (at h = 0 it is 0 for e > 1, psill for e = 1, and
    infinite below, which is refused), in e psill h^e log h (0 at h = 0), in psill h^e."""
    if psill >= 0:
        var part = r.backward.mul(g, unit)
        _give_one(r, psill, part)
    if not r.wants(x) and reach < 0:
        return True
    ref p = r.backward
    var none = p.number(h, Float32(0))
    var at_none = p.compare(RULE_EQ, h, none)
    var safe = p.add(h, at_none)
    var sized = p.mul(unit, scale)
    var weighed = p.mul(g, sized)
    if reach >= 0:
        var logs = p._unary(MR_LOG, safe)
        var part = p.mul(weighed, logs)
        _give_one(r, reach, part)
    if not r.wants(x):
        return True
    var over = r.backward.div(weighed, safe)
    var back = r.backward.mul(over, exponent)
    var one = r.backward.number(exponent, Float32(1))
    var straight = r.backward.compare(RULE_EQ, exponent, one)
    var there = r.backward.mul(at_none, straight)
    var slope = r.backward.mul(there, scale)
    var start = r.backward.mul(g, slope)
    back = r.backward.add(back, start)
    r.give(x, back)
    ref q = r.guard
    var e: Int
    if reach >= 0:
        e = q.reshape(reach, ones)
    elif fitted:
        var numbers = member_read(q, call, state, String("variogram_model_parameters_"), [3])
        var third = q.narrow(numbers, 0, 1, 1)
        e = q.reshape(third, ones)
    else:
        e = q.full(ones, Float32(call.real("range", 1.0)))
    var zero = q.number(x, Float32(0))
    var touch = q.compare(RULE_EQ, x, zero)
    var top = q.number(e, Float32(1))
    var under = q.compare(RULE_LT, e, top)
    var flag = q.mul(touch, under)
    r.refuse_if(flag, String("a distance of 0, where a power below 1 has an infinite slope"))
    return True
