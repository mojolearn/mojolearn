# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF POLYNOMIAL CHAOS EXPANSIONS inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g
the gradient of the answer:

  polynomial_value   pce.polynomial_value_backward(g, coef, expansion, x, wrt=): in the points g times the slopes, in the
                     coefficients the sums over the points of g phi_j(x)
  joint_inv,         pce.joint_inv_backward(g, joint, u) and pce.joint_fwd_backward(g, joint, x)
  joint_fwd
  fit_quadrature     pce.fit_quadrature_backward(g, orth, nodes, weights, solves, wrt=): linear in the solves and in the weights
  fit_regression     c = Phi^+ f of linalg.lstsq, so in f it is Z = (Phi^T)^+ g, that function again. In the points, with W = Phi^+ Z
                     and the residual r = f - Phi c: the slope of the polynomials with the coefficients W against r, less theirs with c
                     against Z. Of a fit by an estimator of the caller's none: which coefficients it leaves at 0 is a decision
  E .. Kurt          pce.statistic_backward(g, coef, expansion, statistic=)
  Perc               pce.Perc_backward(g, coef, expansion, q, sample=, seed=): the polynomials at the samples the percentile stands between
  make_polynomial    g
The expansion and the joint law are a model's structure: no rule serves a gradient in them (`_words`).

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

#: the rules' numbers: 22680 .. 22687, this family's alone (its block ends at 22699)
comptime PCE_FIRST = 22680
comptime _VALUE = 0
comptime _INVERSE = 1
comptime _FORWARD = 2
comptime _PROJECTION = 3
comptime _REGRESSION = 4
comptime _STATISTIC = 5
comptime _PERCENTILE = 6
comptime _POLYNOMIAL = 7
comptime _RULES = 8


def _rule_of(name: String) -> Int:
    if name == "pce.polynomial_value":
        return _VALUE
    if name == "pce.joint_inv":
        return _INVERSE
    if name == "pce.joint_fwd":
        return _FORWARD
    if name == "pce.fit_quadrature":
        return _PROJECTION
    if name == "pce.fit_regression":
        return _REGRESSION
    if (name == "pce.E" or name == "pce.Var" or name == "pce.Std" or name == "pce.Cov" or name == "pce.Corr" or name == "pce.Sens_m"
            or name == "pce.Sens_t" or name == "pce.Sens_m2" or name == "pce.Skew" or name == "pce.Kurt"):
        return _STATISTIC
    if name == "pce.Perc":
        return _PERCENTILE
    if name == "pce.make_polynomial":
        return _POLYNOMIAL
    return -1


def _words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "pce.polynomial_value":
        return String(". Its rule serves gradients with respect to x and coef; the expansion is the polynomials' structure")
    if name == "pce.joint_inv":
        return String(". Its rule serves gradients with respect to u; for a distribution's parameters use that distribution's ppf")
    if name == "pce.joint_fwd":
        return String(". Its rule serves gradients with respect to x; for a distribution's parameters use that distribution's cdf")
    if name == "pce.fit_quadrature":
        return String(". Its rule serves gradients of coef with respect to solves, weights and nodes")
    if name == "pce.fit_regression":
        return String(". Its rule serves gradients of coef with respect to evals, and to abscissas where there are as many points as "
                      + "polynomials, of the least-squares fit; a fit by a model of yours has none here: which coefficients it leaves at 0 is a "
                      + "decision")
    if name == "pce.generate_expansion" or name == "pce.generate_quadrature" or name == "pce.joint":
        return String(". Its answer is the structure of an expansion, made once from distributions and whole numbers")
    if name == "pce.joint_sample":
        return String(". Its answer is a random draw: draw u and take pce.joint_inv of it for a gradient through the points")
    var rule = _rule_of(name)
    if rule == _STATISTIC or rule == _PERCENTILE or rule == _POLYNOMIAL:
        return String(". Its rule serves gradients with respect to coef; the expansion is the polynomials' structure")
    if name == "pce.polynomial_value_backward":
        return String(". It is itself the gradient of pce.polynomial_value")
    if name == "pce.joint_inv_backward" or name == "pce.joint_fwd_backward":
        return String(". It is itself a gradient, of pce.joint_inv or pce.joint_fwd")
    if name == "pce.fit_quadrature_backward" or name == "pce.statistic_backward" or name == "pce.Perc_backward":
        return String(". It is itself a gradient, of pce.fit_quadrature, of a statistic or of pce.Perc")
    return String("")


def _value(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var e = call.array("expansion")
    var x = call.array("x")
    if e < 0 or x < 0:
        return False
    var kept_e = r.keep_input(e)
    var kept_x = r.keep_input(x)
    var kept_c = r.keep_input(c) if c >= 0 else -1
    var g = r.gradient()
    var args: List[Int] = [g, kept_e, kept_x]
    var members = rule_mark(String("grad_y"), 0) + ", " + rule_mark(String("expansion"), 1) + ", " + rule_mark(String("x"), 2)
    if c >= 0:
        args.append(kept_c)
        members += ", " + rule_mark(String("coef"), 3)
    var called = String("pce.polynomial_value_backward")
    if r.wants(x):
        var dims = r.forward.dims(x)
        var part = r.backward.call(called, args, members + ", \"wrt\": \"x\"", dims)
        r.give(x, part)
    if r.wants(c):
        var dims = r.forward.dims(c)
        var part = r.backward.call(called, args, members + ", \"wrt\": \"coef\"", dims)
        r.give(c, part)
    r.refuse_answer(False, String("a value of the polynomial is not finite, and has no derivative"))
    return True


def _map(call: RuleCall, mut r: RuleBuild, forward: Bool) raises -> Bool:
    var name = String("x") if forward else String("u")
    var at = call.array(name)
    var j = call.array("joint")
    if at < 0 or j < 0:
        return False
    var kept_j = r.keep_input(j)
    var kept = r.keep_input(at)
    var g = r.gradient()
    var dims = r.forward.dims(at)
    var called = String("pce.joint_fwd_backward") if forward else String("pce.joint_inv_backward")
    var pulled = String("grad_u") if forward else String("grad_x")
    var part = r.backward.call(called, [g, kept_j, kept], rule_mark(pulled, 0) + ", " + rule_mark(String("joint"), 1) + ", "
                               + rule_mark(name, 2), dims)
    r.give(at, part)
    r.refuse_answer(False, String("a point lies at the end of a distribution's support, where the map has no derivative"))
    return True


def _projection(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var o = call.array("orth")
    var x = call.array("nodes")
    var w = call.array("weights")
    var y = call.array("solves")
    if call.output != 0 or o < 0 or x < 0 or w < 0 or y < 0:
        return False
    var kept_o = r.keep_input(o)
    var kept_x = r.keep_input(x)
    var kept_w = r.keep_input(w)
    var kept_y = r.keep_input(y)
    var g = r.gradient()
    var args: List[Int] = [g, kept_o, kept_x, kept_w, kept_y]
    var members = (rule_mark(String("grad_coef"), 0) + ", " + rule_mark(String("orth"), 1) + ", " + rule_mark(String("nodes"), 2) + ", "
                   + rule_mark(String("weights"), 3) + ", " + rule_mark(String("solves"), 4))
    var called = String("pce.fit_quadrature_backward")
    var names: List[String] = [String("solves"), String("weights"), String("nodes")]
    var inputs: List[Int] = [y, w, x]
    for k in range(3):  # small-loop(the arguments served)
        if not r.wants(inputs[k]):
            continue
        var dims = r.forward.dims(inputs[k])
        var part = r.backward.call(called, args, members + ", \"wrt\": \"" + names[k] + "\"", dims)
        r.give(inputs[k], part)
    r.refuse_answer(False, String("a coefficient is not finite, and has no derivative"))
    return True


def _regression(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var e = call.array("polynomials")
    var x = call.array("abscissas")
    var y = call.array("evals")
    if call.output != 0 or e < 0 or x < 0 or y < 0 or call.at("model") >= 0:
        return False
    var n = r.forward.dim(y, 0)
    var many = call.out_shape.dims()[0]
    var line = r.forward.rank(y) == 1
    var outputs = 1 if line else r.forward.dim(y, 1)
    var in_points = r.wants(x)
    if in_points and n < many:
        return False
    var kept_e = r.keep_input(e)
    var kept_x = r.keep_input(x)
    var kept_y = r.keep_input(y) if in_points else -1
    var c = r.keep_answer() if in_points else -1
    var g = r.gradient()
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var at = rule_mark(String("expansion"), 0) + ", " + rule_mark(String("x"), 1)
    var held_dims: List[Int] = [many]
    if not _one_point(r.forward.dims(x), n):
        held_dims.append(n)
    var held = r.backward.call(String("pce.polynomial_value"), [kept_e, kept_x], at, held_dims)
    var turned = r.backward.reshape(held, [many, n])  # Phi^T
    var pulled = r.backward.reshape(g, [many, outputs])
    var z = r.backward.call(String("linalg.lstsq"), [turned, pulled], members, [n, outputs])
    if r.wants(y):
        var dims = r.forward.dims(y)
        var part = r.backward.reshape(z, dims)
        r.give(y, part)
    if in_points:
        var design = r.backward.transpose(turned)
        var w = r.backward.call(String("linalg.lstsq"), [design, z], members, [many, outputs])
        var found = r.backward.reshape(c, [many, outputs])
        var told = r.backward.values(kept_y, call.in_ids[y])
        var given = r.backward.reshape(told, [n, outputs])
        var fitted = r.backward.matmul(design, found)
        var left = r.backward.sub(given, fitted)
        var dims = r.forward.dims(x)
        var one = _slopes(r, left, w, kept_e, kept_x, dims)
        var two = _slopes(r, z, found, kept_e, kept_x, dims)
        var part = r.backward.sub(one, two)
        r.give(x, part)
    r.refuse_answer(False, String("a coefficient is not finite, and has no derivative"))
    return True


def _one_point(dims: List[Int], n: Int) -> Bool:
    """Whether points of this shape are one point, whose values have no axis for it (pce/pce_fn_entry.mojo `_Points`)."""
    return len(dims) == 0 or (len(dims) == 1 and n == 1 and dims[0] != 1)


def _slopes(mut r: RuleBuild, pull: Int, coef: Int, expansion: Int, x: Int, dims: List[Int]) raises -> Int:
    """The gradient in the points of the sum of `pull` (n, K) times the values with the coefficients `coef` (P, K)."""
    var turned = r.backward.transpose(pull)
    if _one_point(dims, r.backward.dim(pull, 0)):
        var outputs = r.backward.dim(turned, 0)
        turned = r.backward.reshape(turned, [outputs])
    var members = (rule_mark(String("grad_y"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("expansion"), 2) + ", "
                   + rule_mark(String("x"), 3) + ", \"wrt\": \"x\"")
    return r.backward.call(String("pce.polynomial_value_backward"), [turned, coef, expansion, x], members, dims)


def _statistic(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var e = call.array("expansion")
    if c < 0 or e < 0:
        return False
    var kept_c = r.keep_input(c)
    var kept_e = r.keep_input(e)
    var g = r.gradient()
    var dims = r.forward.dims(c)
    var part = r.backward.call(String("pce.statistic_backward"), [g, kept_c, kept_e], rule_mark(String("grad"), 0) + ", "
                               + rule_mark(String("coef"), 1) + ", " + rule_mark(String("expansion"), 2) + ", \"statistic\": \""
                               + String(call.name[byte=4:]) + "\"", dims)
    r.give(c, part)
    # a standard deviation, a correlation, an index or a standardized moment of a polynomial that does not vary
    var name = String(call.name[byte=4:])
    if name == "E" or name == "Var" or name == "Cov":
        r.refuse_answer(False, String("the statistic is not finite, and has no derivative"))
        return True
    var bad = r.bad_answer(False)
    var var_dims = List[Int]()
    if r.forward.rank(c) == 2:
        var_dims.append(r.forward.dim(c, 1))
    var there = r.guard.call(String("pce.Var"), [c, e], rule_mark(String("coef"), 0) + ", " + rule_mark(String("expansion"), 1), var_dims)
    var line = r.guard.line(there)
    var none = r.guard.number(line, Float32(0))
    var still = r.guard.compare(RULE_EQ, line, none)
    var one = r.guard.worst(bad)
    var two = r.guard.worst(still)
    var flag = r.guard.add(one, two)
    r.refuse_if(flag, String("the polynomial does not vary, and the statistic has no derivative there"))
    return True


def _percentile(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var e = call.array("expansion")
    var q = call.array("q")
    if c < 0 or e < 0 or q < 0:
        return False
    var kept_c = r.keep_input(c)
    var kept_e = r.keep_input(e)
    var kept_q = r.keep_input(q)
    var g = r.gradient()
    var dims = r.forward.dims(c)
    var members = (rule_mark(String("grad"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("expansion"), 2) + ", "
                   + rule_mark(String("q"), 3) + ", \"sample\": " + String(call.whole("sample", 10000)))
    if call.at("seed") >= 0:
        members += ", \"seed\": " + String(call.whole("seed", 0))
    var part = r.backward.call(String("pce.Perc_backward"), [g, kept_c, kept_e, kept_q], members, dims)
    r.give(c, part)
    r.refuse_answer(False, String("a percentile is not finite, and has no derivative"))
    return True


def _polynomial(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    if c < 0 or call.output != 0:
        return False
    var g = r.gradient()
    r.give(c, g)
    return True


struct PceRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = _rule_of(name)
        return PCE_FIRST + rule if rule >= 0 else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= PCE_FIRST and rule < PCE_FIRST + _RULES

    @staticmethod
    def words(name: String) raises -> String:
        return _words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        var which = rule - PCE_FIRST
        if which == _VALUE:
            return _value(call, r)
        if which == _INVERSE or which == _FORWARD:
            return _map(call, r, which == _FORWARD)
        if which == _PROJECTION:
            return _projection(call, r)
        if which == _REGRESSION:
            return _regression(call, r)
        if which == _STATISTIC:
            return _statistic(call, r)
        if which == _PERCENTILE:
            return _percentile(call, r)
        return _polynomial(call, r)


def rule_rows_pce(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the expansions' rules to one question of the rule door."""
    return rule_rows_of[PceRules](operation, ask, made)
