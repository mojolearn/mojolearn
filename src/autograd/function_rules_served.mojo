# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES THE LIBRARY ALREADY HAS UNDER ANOTHER NAME (audit w1097a, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4). Each function here is a map whose gradient is another public function of the library, or a composition of
steps the other rules are made of. No kernel, no second body of a derivative the library has.

A FORWARD WITH A BACKWARD BESIDE IT (COMPANIONS, a line a function): neuralops.gcn_conv and gcn_conv_backward, a layer's
<name>_forward and <name>_backward. The backward function takes the incoming gradient, the forward's own arrays and settings, and
answers a gradient an argument. An argument it answers none for (an edge's weight) is refused by its name.
  training.embedding_forward   embedding_backward(G, ids, rows of the table)

OPTIONS (mcrisk/bs.mojo). A price's gradients are the Greeks, in their units: delta; vega and rho a percentage point (times 100);
theta a calendar day, of a time that runs down (times -365). In the strike and in the yield they are the Greeks too:
  dV/dK = -100 rho / (K t),   dV/dq = -t S delta
The Greeks' own are expressions of d1 and d2, read by autograd/function_rules_expr.mojo. The implied volatility s of a price P
solves V(s) = P, so by the implicit function theorem ds/dP = 1 / V_s and ds/dz = -V_z / V_s, V_s = 100 vega at the answer.
Refused where the time or the volatility is not positive (d1 is infinite), and where vega is 0.

ROSENBROCK'S FUNCTION   d rosen = G rosen_der(x);  d rosen_der = H G = rosen_hess_prod(x, G), H symmetric; and so is
rosen_hess_prod's in p (in x it has a third derivative, which no function answers: refused).

RUNNING SUMS AND PRODUCTS   cumsum: the running sum of G from the end. cumprod, y_t = x_0 .. x_t: dx_i = sum_(t >= i) G_t y_t / x_i,
refused where an element is 0.

SCALED BY THEIR OWN COLUMNS, over n rows, with Y the answer:
  scale, cluster.vq.whiten, StandardScaler.fit_transform    Y = (X - f) / s: dX = G / s - mean(G / s) - (X - f) sum(G Y) / (n s^2); whiten
                                             does not centre, so its second term is left out
  minmax_scale, MinMaxScaler.fit_transform   Y = a + c (X - m) / w, w = M - m: G c / w, and at the row of the least value
                                             c sum G (X - M) / w^2 more, at the row of the greatest c sum G (X - m) / w^2 less
  maxabs_scale, MaxAbsScaler.fit_transform   Y = X / w, w = max |X|: G / w, and at that row sign(X) sum(G X) / w^2 less
  normalize                                  autograd/member_rules_maps.mojo `_norm`, the class's own rule (each sample)
Refused in a column without a spread (which the functions divide by 1) and where two rows tie for an extreme.

COVARIANCES   empirical_covariance S = Xc^T Xc / n: dX = Xc (G + G^T) / n (the columns of Xc add up to 0, so the mean adds
nothing); shrunk_covariance (1 - a) S + a tr(S) / d I: dS = (1 - a) G + a tr(G) / d I.

metrics.auc is the trapezoid rule's sum, its sign that of the direction of x; metrics.kl_divergence sum P log(P / Q): log(P / Q) + 1
and -P / Q.

CARE: `fn_served_find` is a few compares and one pass over a table's text, once per function node per session; the programs are
built once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GT, RULE_NE
from autograd.function_rules_expr import rule_cut, rule_row
from autograd.function_rule_calls import _settings
from autograd.function_rule_steps import _formula, _spread
from autograd.rule_text import rule_value_text as _value_text
from autograd.member_rules_maps import _norm
from autograd.function_rules_stated import fn_stated_words  # lane w1106

#: the rules' numbers in the table of autograd/function_rules.mojo: 8960 .. 8966, between the quantiles' and the maps'
comptime FN_RULE_SERVED_FIRST = 8960
comptime _COMPANION = 8960
comptime _OPTION = 8961
comptime _ROSENBROCK = 8962
comptime _RUNNING = 8963
comptime _SCALED = 8964
comptime _COVARIANCE = 8965
comptime _ALONE = 8966  # embedding_forward, add_dummy_feature, auc, kl_divergence

comptime _OP_LOG = 10
comptime _OP_CUMSUM = 75

#: the forward | what its backward calls the incoming gradient | the arrays the backward takes too | argument:output of the
#: backward, a gradient each | the argument whose presence the backward's `bias` says (empty: it has no such setting)
comptime COMPANIONS: StaticString = """
neuralops.gcn_conv|grad_out|x,edge_index,weight,edge_weight|x:0,weight:1,bias:2|bias
neuralops.sage_conv|grad_out|x,edge_index,lin_l_weight,lin_r_weight|x:0,lin_l_weight:1,lin_l_bias:2,lin_r_weight:3|lin_l_bias
neuralops.gat_conv|grad_out|x,edge_index,weight,att_src,att_dst|x:0,weight:1,att_src:2,att_dst:3,bias:4|bias
neuralops.gin_conv|grad_out|x,edge_index,weight1,bias1,weight2|x:0,weight1:1,bias1:2,weight2:3,bias2:4|
neuralops.spectral_conv1d,neuralops.spectral_conv2d|grad_out|x,weight|x:0,weight:1|
training.linear_forward|dc|input,weight|input:0,weight:1|
training.rms_norm_forward|dy|input,weight|input:0,weight:1|
training.residual_dropout|gradient||values:0,residual:1|
layer_norm_forward|dy|input,weight,bias|input:0,weight:1,bias:2|
"""

#: a Greek as an expression of its arguments; w is 1 for a call and -1 for a put, E the parts they share
comptime _GREEK_PARTS = "V=sigma*sqrt(t);a=(log(S/K)+(r-q+0.5*sigma*sigma)*t)/V;b=a-V;X=S*exp(-q*t);Y=K*exp(-r*t);N=0.3989422804014327*exp(-0.5*a*a);"
comptime GREEKS: StaticString = """
mcrisk.delta|w*exp(-q*t)*ndtr(w*a)
mcrisk.gamma|exp(-q*t)*N/(S*V)
mcrisk.vega|0.01*X*N*sqrt(t)
mcrisk.theta|(w*q*X*ndtr(w*a)-w*r*Y*ndtr(w*b)-0.5*X*N*sigma/sqrt(t))/365
mcrisk.rho|0.01*w*t*Y*ndtr(w*b)
"""


def fn_served_find(name: String) raises -> Int:
    """The rule of function `name` here, -1 for none. Once per function node per session."""
    if name.startswith("mcrisk."):
        var row = String("")
        if (name == "mcrisk.black_scholes" or name == "mcrisk.black_scholes_merton" or name == "mcrisk.implied_volatility"
                or rule_row(GREEKS, name, row) >= 0):
            return _OPTION
        return -1
    if name == "optimize.rosen" or name == "optimize.rosen_der" or name == "optimize.rosen_hess_prod":
        return _ROSENBROCK
    if name == "cumsum" or name == "cumprod":
        return _RUNNING
    if (name == "preprocessing.scale" or name == "preprocessing.minmax_scale" or name == "preprocessing.maxabs_scale"
            or name == "preprocessing.normalize" or name == "cluster.vq.whiten"):
        return _SCALED
    if name == "covariance.empirical_covariance" or name == "covariance.shrunk_covariance":
        return _COVARIANCE
    if (name == "training.embedding_forward" or name == "preprocessing.add_dummy_feature" or name == "metrics.auc"
            or name == "metrics.kl_divergence"):
        return _ALONE
    var line = String("")
    return _COMPANION if rule_row(COMPANIONS, name, line) >= 0 else -1


def fn_served_words(name: String) raises -> String:
    """What the rule of `name` serves, for the refusal of what it does not; empty: nothing to add. Error path only."""
    var rule = fn_served_find(name)
    if rule == _OPTION:
        return String(". Its rule serves every number of the options, all calls or all puts (one flag)")
    if rule == _SCALED:
        return String(". Its rule serves a matrix (normalize: each sample to unit norm)")
    if name == "optimize.rosen_hess_prod":
        return String(". Its rule serves p")
    if name == "optimize.rosen_der":
        return String(". Its rule serves one point")
    return fn_stated_words(name)  # lane w1106: the functions whose rule is their own formula (each name has words in one place)


def fn_served_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if call.output != 0 or call.complex or call.array("out") >= 0:
        return False
    for k in range(len(call.values)):  # small-loop(the node's named values: each must be one the rule can hand on)
        var fine = True
        _ = _value_text(call.values[k], fine)
        if not fine:
            return False
    if rule == _COMPANION:
        return _companion(call, r)
    if rule == _OPTION:
        return _option(call, r)
    if rule == _ROSENBROCK:
        return _rosenbrock(call, r)
    if rule == _RUNNING:
        return _running(call, r)
    if rule == _SCALED:
        return _scaled(call, r)
    if rule == _COVARIANCE:
        return _covariance(call, r)
    if call.name == "training.embedding_forward":
        return _embedding(call, r)
    if call.name == "metrics.auc":
        return _area(call, r)
    if call.name == "metrics.kl_divergence":
        return _divergence(call, r)
    # add_dummy_feature: the first column is a number of the call
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2:
        return False
    var g = r.gradient()
    var own = r.backward.narrow(g, 1, 1, call.in_shapes[x].d[1])
    r.give(x, own)
    return True


# ------------------------------------------------------------------ a forward and its backward


def _companion(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var row = String("")
    _ = rule_row(COMPANIONS, call.name, row)
    var columns = rule_cut(row, ord("|"))
    var kept = List[Int]()
    var names = List[String]()
    var taken = rule_cut(columns[2], ord(","))
    for k in range(len(taken)):  # small-loop(a layer's arrays: at most five)
        var i = call.array(taken[k]) if taken[k].byte_length() > 0 else -1
        if i >= 0:
            kept.append(r.keep_input(i))
            names.append(taken[k].copy())
    var g = r.gradient()
    ref p = r.backward
    var members = rule_mark(columns[1], 0)
    var args: List[Int] = [g]
    for k in range(len(kept)):  # small-loop(as above)
        members += ", " + rule_mark(names[k], len(args))
        args.append(kept[k])
    var answers = rule_cut(columns[3], ord(","))
    # an argument that has a gradient and was given as None is no setting of the backward, whose `bias` says it
    var without: List[String] = [String("out")]
    for k in range(len(answers)):  # small-loop(as above)
        without.append(rule_cut(answers[k], ord(":"))[0].copy())
    members += _settings(call, without)
    if columns[4].byte_length() > 0:
        members += String(", \"bias\": ") + ("true" if call.array(columns[4]) >= 0 else "false")
    var cut = call.name.rfind("_forward")
    var path = (String(call.name[byte=:cut]) if cut > 0 else call.name.copy()) + "_backward"
    var called = -1
    for k in range(len(answers)):  # small-loop(as above)
        var parts = rule_cut(answers[k], ord(":"))
        var i = call.array(parts[0])
        if i < 0:
            if k == 0:
                return False
            continue
        var dims = call.in_shapes[i].dims()
        if k == 0:  # (the first argument's gradient is the call's first answer)
            called = p.call(path, args, members, dims)
            r.give(i, called)
        elif r.wants(i):
            var one = p.output(called, atol(parts[1]), dims)
            r.give(i, one)
    return True


def _embedding(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ids = call.array("input")
    var table = call.array("weight")
    if ids < 0 or table < 0 or not call.in_ids[ids] or call.in_shapes[table].ndim != 2:
        return False
    var count = call.in_shapes[ids].count()
    var width = call.in_shapes[table].d[1]
    var which = r.keep_input(ids)
    var g = r.gradient()
    ref p = r.backward
    var rows = p.reshape(g, [count, width])
    var line = p.reshape(which, [count])
    var made = p.call(String("training.embedding_backward"), [rows, line],
                      rule_mark(String("dy"), 0) + ", " + rule_mark(String("ids"), 1) + ", \"vocab\": "
                      + String(call.in_shapes[table].d[0]) + _settings(call, List[String]()), call.in_shapes[table].dims())
    r.give(table, made)
    return True


# ------------------------------------------------------------------ options


def _greek(mut p: RuleProgram, name: String, args: List[Int], members: String, dims: List[Int]) raises -> Int:
    return p.call(String("mcrisk.") + name, args, members, dims)


def _not_positive(mut q: RuleProgram, v: Int) raises -> Int:
    """One value, 1 where an element of v is not above 0 (a NaN included)."""
    var none = q.number(v, Float32(0))
    var above = q.compare(RULE_GT, v, none)
    var at = q.compare(RULE_EQ, above, none)
    return q.worst(at)


def _option(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var at = call.at("flag")
    if at < 0 or len(call.values[at].texts) > 0:
        return False  # (a flag an option)
    var flag = call.text("flag", String(""))
    if flag != "c" and flag != "p":
        return False
    var row = String("")
    var greek = rule_row(GREEKS, call.name, row) >= 0
    var implied = call.name == "mcrisk.implied_volatility"
    var names: List[String] = [String("S"), String("K"), String("t"), String("r"), String("sigma"), String("q")]
    var inputs = List[Int]()
    for k in range(6):  # small-loop(the numbers of an option)
        inputs.append(call.array(names[k]))
        if inputs[k] < 0 and k < 5 and not (implied and k == 4):
            return False
    var price = call.array("price")
    if implied and price < 0:
        return False
    # the guard: a time or a volatility that is not above 0, an answer that is no number
    var bad = r.bad_answer(False)
    var fails = r.guard.worst(bad)
    var time = r.guard.values(inputs[2], call.in_ids[inputs[2]])
    var no_time = _not_positive(r.guard, time)
    fails = r.guard.add(fails, no_time)
    var spread = r.n if implied else inputs[4]
    if not implied:
        spread = r.guard.values(spread, call.in_ids[spread])
    var no_spread = _not_positive(r.guard, spread)
    fails = r.guard.add(fails, no_spread)
    var members = String("\"flag\": \"") + flag + "\""
    if implied:
        # (an option no volatility fits answered NaN: it is refused above, and its vega is asked at 1)
        var itself = r.guard.compare(RULE_EQ, r.n, r.n)
        var one = r.guard.number(r.n, Float32(1))
        var known = r.guard.pick(itself, r.n, one)
        var asked = List[Int]()
        var said = members.copy()
        for k in range(6):  # small-loop(as above)
            if k != 4 and inputs[k] < 0:
                continue
            said += ", " + rule_mark(names[k], len(asked))
            asked.append(known if k == 4 else inputs[k])
        var steep = _greek(r.guard, String("vega"), asked, said, call.out_shape.dims())
        var flat = _not_positive(r.guard, steep)
        fails = r.guard.add(fails, flat)
    r.refuse_if(fails, String("a time or a volatility is not positive, the answer is not finite, or the price does not move with the ")
                + "volatility")
    var values = List[Int]()
    for k in range(6):  # small-loop(as above)
        if implied and k == 4:
            values.append(r.keep_answer())
        else:
            values.append(r.keep_input(inputs[k]) if inputs[k] >= 0 else -1)
    var g = r.gradient()
    ref p = r.backward
    var args = List[Int]()
    for k in range(6):  # small-loop(as above)
        if values[k] < 0:
            continue
        if not (implied and k == 4):
            values[k] = p.values(values[k], call.in_ids[inputs[k]])
        members += ", " + rule_mark(names[k], len(args))
        args.append(values[k])
    var dims = call.out_shape.dims()
    if greek:
        if values[5] < 0:
            var no_axes = List[Int]()
            values[5] = p.full(no_axes, Float32(0))
        names.append(String("G"))
        values.append(g)
        var by = List[String]()
        var to = List[Int]()
        for k in range(6):  # small-loop(as above)
            if r.wants(inputs[k]):
                by.append(names[k].copy())
                to.append(inputs[k])
        var text = String("w=1;" if flag == "c" else "w=-1;") + _GREEK_PARTS + "G*(" + rule_cut(row, ord("|"))[1] + ")"
        var made = _formula(p, text, names, values, by)
        for k in range(len(by)):  # small-loop(the numbers that need a gradient)
            var whole = _spread(p, made[k], dims)
            r.give(to[k], whole)
        return True
    # what each partial derivative of the price is multiplied by: G, or -G over the price's slope in the volatility
    var by_price = g
    if implied:
        var steep = _greek(p, String("vega"), args, members, dims)
        var slope = p.scale(steep, Float32(100))
        var share = p.div(g, slope)
        r.give(price, share)
        by_price = p.scale(share, Float32(-1))
    if r.wants(inputs[0]) or r.wants(inputs[5]):
        var delta = _greek(p, String("delta"), args, members, dims)
        var moved = p.mul(by_price, delta)
        r.give(inputs[0], moved)
        if r.wants(inputs[5]):
            var discount = p.mul(values[2], values[0])
            var part = p.mul(moved, discount)
            var less = p.scale(part, Float32(-1))
            r.give(inputs[5], less)
    if r.wants(inputs[1]) or r.wants(inputs[3]):
        var rho = _greek(p, String("rho"), args, members, dims)
        var unit = p.scale(rho, Float32(100))
        var moved = p.mul(by_price, unit)
        r.give(inputs[3], moved)
        if r.wants(inputs[1]):
            var both = p.mul(values[1], values[2])
            var part = p.div(moved, both)
            var less = p.scale(part, Float32(-1))
            r.give(inputs[1], less)
    if r.wants(inputs[2]):
        var theta = _greek(p, String("theta"), args, members, dims)
        var year = p.scale(theta, Float32(-365))
        var moved = p.mul(by_price, year)
        r.give(inputs[2], moved)
    if not implied and r.wants(inputs[4]):
        var vega = _greek(p, String("vega"), args, members, dims)
        var unit = p.scale(vega, Float32(100))
        var moved = p.mul(by_price, unit)
        r.give(inputs[4], moved)
    return True


# ------------------------------------------------------------------ Rosenbrock's function, running sums


def _rosenbrock(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var x = call.array("x")
    if x < 0 or call.in_ids[x]:
        return False
    var dims = call.in_shapes[x].dims()
    var held = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var none: List[String] = [String("out")]
    var mode = _settings(call, none)
    if call.name == "optimize.rosen":
        var slope = p.call(String("optimize.rosen_der"), [held], rule_mark(String("x"), 0) + mode, dims)
        var wide = List[Int](length=1, fill=1)
        for k in range(1, len(dims)):  # small-loop(the points' axes)
            wide.append(dims[k])
        var weights = p.reshape(g, wide)
        var back = p.mul(slope, weights)
        r.give(x, back)
        return True
    if len(dims) != 1:
        return False
    var turned = p.call(String("optimize.rosen_hess_prod"), [held, g],
                        rule_mark(String("x"), 0) + ", " + rule_mark(String("p"), 1) + mode, dims)
    r.give(x if call.name == "optimize.rosen_der" else call.array("p"), turned)
    return True


def _running(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var a = call.array("a")
    if a < 0 or call.in_ids[a]:
        return False
    var dims = call.in_shapes[a].dims()
    var axis = 0
    if call.at("axis") < 0:
        dims = [call.in_shapes[a].count()]
    else:
        axis = call.whole("axis", 0)
        if axis < 0:
            axis += len(dims)
        if axis < 0 or axis >= len(dims):
            return False
    var product = call.name == "cumprod"
    var x = -1
    var y = -1
    if product:
        var none = r.guard.number(a, Float32(0))
        var empty = r.guard.compare(RULE_EQ, a, none)
        r.refuse_if(empty, String("an element is 0, which the products after it cannot be divided by"))
        x = r.keep_input(a)
        y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var flow = p.reshape(g, dims)
    if product:
        var answers = p.reshape(y, dims)
        flow = p.mul(flow, answers)
    var shape = p.shapes[flow]
    var sums = p.node(_OP_CUMSUM, [flow], [axis, 0, 1], List[Float32](), shape)
    var back = p.reshape(sums, call.in_shapes[a].dims())
    if product:
        back = p.div(back, x)
    r.give(a, back)
    return True


# ------------------------------------------------------------------ scaled by their own columns


def _least(mut p: RuleProgram, x: Int) raises -> Int:
    """The least value of each column, (1, d)."""
    var turned = p.scale(x, Float32(-1))
    var most = p.largest(turned, [0])
    return p.scale(most, Float32(-1))


def _extreme_guard(mut r: RuleBuild, x: Int, turned: Bool, sizes: Bool) raises:
    """Refused where two rows tie for a column's greatest or least value (`sizes`: its greatest size), or the column has no
    spread (no size)."""
    ref q = r.guard
    var rows = q.transpose(x) if turned else x
    if sizes:
        rows = q.abs(rows)
    var most = q.largest(rows, [0])
    var at = q.compare(RULE_EQ, rows, most)
    var ties = q.sum(at, [0])
    var one = q.number(ties, Float32(1))
    var flag = q.compare(RULE_GT, ties, one)
    var none = q.number(most, Float32(0))
    var level = none
    if not sizes:
        level = _least(q, rows)
        var at_least = q.compare(RULE_EQ, rows, level)
        var low_ties = q.sum(at_least, [0])
        var several = q.compare(RULE_GT, low_ties, one)
        flag = q.add(flag, several)
    var flat = q.compare(RULE_EQ, most, level)
    flag = q.add(flag, flat)
    r.refuse_if(flag, String("two rows tie for an extreme of a column, where it has no derivative, or a column has no spread"))


def served_scale(call: RuleCall, mut r: RuleBuild, x: Int, what: String, turned: Bool) raises -> Bool:
    """A matrix scaled by its own columns (`turned`: its rows), module note: `what` is "standard" (with_mean, with_std),
    "range" (feature_range) or "largest". One body of the functions and of the classes' fit_transform."""
    if call.in_shapes[x].ndim != 2 or call.in_ids[x]:
        return False
    var n = call.in_shapes[x].d[1 if turned else 0]
    var centred = call.name != "cluster.vq.whiten" and call.truth("with_mean", True)
    var divided = call.truth("with_std", True)
    if what == "standard" and not divided:
        var g = r.gradient()
        if centred:
            var along: List[Int] = [1 if turned else 0]
            var total = r.backward.sum(g, along)
            var middle = r.backward.scale(total, Float32(1) / Float32(n))
            g = r.backward.sub(g, middle)
        r.give(x, g)
        return True
    var held = r.keep_input(x)
    var y = r.keep_answer() if what == "standard" else -1
    var g = r.gradient()
    ref p = r.backward
    if turned:
        held = p.transpose(held)
        g = p.transpose(g)
        if y >= 0:
            y = p.transpose(y)
    var back: Int
    if what == "standard":
        var total = p.sum(held, [0])
        var middle = p.scale(total, Float32(1) / Float32(n))
        var off = p.sub(held, middle)
        var squares = p.mul(off, off)
        var sums = p.sum(squares, [0])  # n s^2
        var variance = p.scale(sums, Float32(1) / Float32(n))
        var s = p.sqrt(variance)
        back = p.div(g, s)
        if centred:
            var flow = p.sum(back, [0])
            var level = p.scale(flow, Float32(1) / Float32(n))
            back = p.sub(back, level)
        var weighted = p.mul(g, y)
        var along = p.sum(weighted, [0])
        var share = p.div(along, sums)
        var part = p.mul(off, share)
        back = p.sub(back, part)
        ref q = r.guard
        var rows = q.transpose(x) if turned else x
        var most = q.largest(rows, [0])
        var level = _least(q, rows)
        var flat = q.compare(RULE_EQ, most, level)
        var itself = q.sub(most, most)
        var none = q.number(itself, Float32(0))
        var odd = q.compare(RULE_NE, itself, none)
        var flag = q.add(flat, odd)
        r.refuse_if(flag, String("a column has no spread, so it is not divided by its deviation, or holds a value that is not finite"))
    elif what == "range":
        var low = 0.0
        var high = 1.0
        var bounds = call.at("feature_range")
        if bounds >= 0:
            if len(call.values[bounds].numbers) != 2:
                return False
            low = call.values[bounds].numbers[0]
            high = call.values[bounds].numbers[1]
        var most = p.largest(held, [0])
        var least = _least(p, held)
        var width = p.sub(most, least)
        var each = p.scale(g, Float32(high - low))
        var over = p.div(each, width)
        var from_most = p.sub(held, most)
        var from_least = p.sub(held, least)
        var up = p.mul(over, from_most)
        var down = p.mul(over, from_least)
        var up_sum = p.sum(up, [0])
        var down_sum = p.sum(down, [0])
        var up_share = p.div(up_sum, width)
        var down_share = p.div(down_sum, width)
        var at_least = p.compare(RULE_EQ, held, least)
        var at_most = p.compare(RULE_EQ, held, most)
        var gained = p.mul(at_least, up_share)
        var lost = p.mul(at_most, down_share)
        back = p.add(over, gained)
        back = p.sub(back, lost)
        _extreme_guard(r, x, turned, False)
    else:
        var sizes = p.abs(held)
        var most = p.largest(sizes, [0])
        back = p.div(g, most)
        var weighted = p.mul(back, held)
        var total = p.sum(weighted, [0])
        var share = p.div(total, most)
        var at = p.compare(RULE_EQ, sizes, most)
        var side = p.sign(held)
        var where_at = p.mul(at, side)
        var part = p.mul(where_at, share)
        back = p.sub(back, part)
        _extreme_guard(r, x, turned, True)
    if turned:
        back = r.backward.transpose(back)
    r.give(x, back)
    return True


def _scaled(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var whiten = call.name == "cluster.vq.whiten"
    var x = call.array(String("obs") if whiten else String("X"))
    if x < 0 or call.in_shapes[x].ndim != 2 or call.in_ids[x]:
        return False
    if call.name == "preprocessing.normalize":
        return call.whole("axis", 1) == 1 and _norm(call, r, x)
    var axis = call.whole("axis", 0)
    if axis != 0 and axis != 1:
        return False
    var what = String("standard")
    if call.name == "preprocessing.minmax_scale":
        what = String("range")
    elif call.name == "preprocessing.maxabs_scale":
        what = String("largest")
    return served_scale(call, r, x, what, axis == 1)


# ------------------------------------------------------------------ covariances, an area, a divergence


def _covariance(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if call.name == "covariance.shrunk_covariance":
        var s = call.array("emp_cov")
        if s < 0 or call.in_shapes[s].ndim != 2 or call.in_ids[s]:
            return False
        var d = call.in_shapes[s].d[0]
        var share = call.real("shrinkage", 0.1)
        var g = r.gradient()
        ref p = r.backward
        var one = p.pattern(d, RULE_EQ)
        var kept = p.mul(g, one)
        var trace = p.sum(kept, [0, 1])
        var level = p.scale(trace, Float32(share / Float64(d)))
        var diagonal = p.mul(one, level)
        var rest = p.scale(g, Float32(1.0 - share))
        var back = p.add(rest, diagonal)
        r.give(s, back)
        return True
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2 or call.in_ids[x]:
        return False
    var n = call.in_shapes[x].d[0]
    var held = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    if not call.truth("assume_centered", False):
        var total = p.sum(held, [0])
        var middle = p.scale(total, Float32(1) / Float32(n))
        held = p.sub(held, middle)
    var turned = p.transpose(g)
    var both = p.add(g, turned)
    var pulled = p.matmul(held, both)
    var back = p.scale(pulled, Float32(1) / Float32(n))
    r.give(x, back)
    return True


def _area(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ix = call.array("x")
    var iy = call.array("y")
    if ix < 0 or iy < 0 or call.in_shapes[ix].ndim != 1 or call.in_shapes[iy].ndim != 1:
        return False
    var n = call.in_shapes[ix].d[0]
    if n < 2 or call.in_shapes[iy].d[0] != n:
        return False
    var x = r.keep_input(ix)
    var y = r.keep_input(iy)
    var g = r.gradient()
    ref p = r.backward
    x = p.values(x, call.in_ids[ix])
    y = p.values(y, call.in_ids[iy])
    var first = p.narrow(x, 0, 0, 1)
    var last = p.narrow(x, 0, n - 1, 1)
    var falls = p.compare(RULE_GT, first, last)
    var down = p.number(first, Float32(-1))
    var up = p.number(first, Float32(1))
    var side = p.pick(falls, down, up)
    var weight = p.reshape(g, [1])
    weight = p.mul(weight, side)
    weight = p.scale(weight, Float32(0.5))
    var x_later = p.narrow(x, 0, 1, n - 1)
    var x_earlier = p.narrow(x, 0, 0, n - 1)
    var y_later = p.narrow(y, 0, 1, n - 1)
    var y_earlier = p.narrow(y, 0, 0, n - 1)
    var widths = p.sub(x_later, x_earlier)
    var heights = p.add(y_later, y_earlier)
    widths = p.mul(widths, weight)
    heights = p.mul(heights, weight)
    var width_begins = p.pad(widths, 0, 0, 1)
    var width_ends = p.pad(widths, 0, 1, 0)
    var by_y = p.add(width_begins, width_ends)
    var height_begins = p.pad(heights, 0, 0, 1)
    var height_ends = p.pad(heights, 0, 1, 0)
    var by_x = p.sub(height_ends, height_begins)
    r.give(iy, by_y)
    r.give(ix, by_x)
    return True


def _divergence(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ip = call.array("P")
    var iq = call.array("Q")
    if (ip < 0 or iq < 0 or call.in_ids[ip] or call.in_ids[iq] or call.in_shapes[ip].ndim != 1
            or call.in_shapes[iq].ndim != 1):  # (a column beside a line would spread into a matrix)
        return False
    var flag = _not_positive(r.guard, iq)
    if r.wants(ip):
        var more = _not_positive(r.guard, ip)
        flag = r.guard.add(flag, more)
    r.refuse_if(flag, String("a probability is not above 0, where its logarithm has no derivative"))
    var a = r.keep_input(ip)
    var b = r.keep_input(iq)
    var g = r.gradient()
    ref p = r.backward
    var weight = p.reshape(g, List[Int](length=p.rank(a), fill=1))
    var ratio = p.div(a, b)
    if r.wants(ip):
        var logs = p._unary(_OP_LOG, ratio)
        var one = p.number(logs, Float32(1))
        var slope = p.add(logs, one)
        var back = p.mul(slope, weight)
        r.give(ip, back)
    if r.wants(iq):
        var pulled = p.mul(ratio, weight)
        var back = p.scale(pulled, Float32(-1))
        r.give(iq, back)
    return True
