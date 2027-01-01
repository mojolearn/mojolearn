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
  joint              its own formula: the laws' words one after another behind the root of R (linalg.cholesky, whose rule it asks)
  generate_expansion pce.generate_expansion_backward(g, order, dist, of=): in the distributions' own words, which what made them (stats.
                     Normal, ..) takes on to their parameters
  generate_quadrature  pce.generate_quadrature_backward(g, order, dist, of=), the same
In an expansion, or a joint law beside its points, the same functions with wrt='expansion' ('orth', 'joint') answer the gradient in its
array (pce/structure_pulls.mojo), and the rule of what made the array takes it on: a polynomial's value, its fit and its statistics are
differentiated in the distributions' parameters. fit_regression's, by the two terms above in the polynomials' own numbers.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall, rule_axes_text, rule_mark, rule_number_text
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _formula
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from core.member_schema_types import SCHEMA_VALUE_BOOL, SchemaValue
from pce.words import JW_HEAD

#: the rules' numbers: 22680 .. 22690, this family's alone (its block ends at 22699)
comptime PCE_FIRST = 22680
comptime _VALUE = 0
comptime _INVERSE = 1
comptime _FORWARD = 2
comptime _PROJECTION = 3
comptime _REGRESSION = 4
comptime _STATISTIC = 5
comptime _PERCENTILE = 6
comptime _POLYNOMIAL = 7
comptime _JOINT = 8
comptime _EXPANSION = 9
comptime _QUADRATURE = 10
comptime _RULES = 11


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
    if name == "pce.joint":
        return _JOINT
    if name == "pce.generate_expansion":
        return _EXPANSION
    if name == "pce.generate_quadrature":
        return _QUADRATURE
    return -1


def _words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "pce.polynomial_value":
        return String(". Its rule serves gradients with respect to x, coef and expansion")
    if name == "pce.joint_inv":
        return String(". Its rule serves gradients with respect to u and joint")
    if name == "pce.joint_fwd":
        return String(". Its rule serves gradients with respect to x and joint")
    if name == "pce.fit_quadrature":
        return String(". Its rule serves gradients of coef with respect to solves, weights, nodes and orth")
    if name == "pce.fit_regression":
        return String(". Its rule serves gradients of coef with respect to evals, and to abscissas and polynomials where there are as many points as "
                      + "polynomials, of the least-squares fit; a fit by a model of yours has none here: which coefficients it leaves at 0 is a "
                      + "decision")
    if name == "pce.joint":
        return String(". Its rule serves gradients with respect to dists and R, where dists are single distributions given as tensors and "
                      + "R is not the unit matrix")
    if name == "pce.generate_expansion":
        return String(". Its rule serves gradients with respect to dist: of the norms and of the expansion's own array")
    if name == "pce.generate_quadrature":
        return String(". Its rule serves gradients with respect to dist: of the nodes and of the weights")
    if name == "pce.joint_sample":
        return String(". Its answer is a random draw: draw u and take pce.joint_inv of it for a gradient through the points")
    var rule = _rule_of(name)
    if rule == _POLYNOMIAL:
        return String(". Its rule serves gradients of coef with respect to coef, and of expansion with respect to expansion")
    if rule == _STATISTIC or rule == _PERCENTILE:
        return String(". Its rule serves gradients with respect to coef and expansion, of a polynomial with coefficients")
    if name == "pce.polynomial_value_backward":
        return String(". It is itself the gradient of pce.polynomial_value")
    if name == "pce.joint_inv_backward" or name == "pce.joint_fwd_backward":
        return String(". It is itself a gradient, of pce.joint_inv or pce.joint_fwd")
    if name == "pce.fit_quadrature_backward" or name == "pce.statistic_backward" or name == "pce.Perc_backward":
        return String(". It is itself a gradient, of pce.fit_quadrature, of a statistic or of pce.Perc")
    if name == "pce.generate_expansion_backward" or name == "pce.generate_quadrature_backward":
        return String(". It is itself a gradient, of pce.generate_expansion or pce.generate_quadrature")
    return String("")


def _value(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var e = call.array("expansion")
    var x = call.array("x")
    if e < 0 or x < 0:
        return False
    var lines = List[Int]()
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == "x":
            lines.append(call.array_inputs[k])
    if len(lines) > 1:
        return _value_of_lines(call, r, c, e, lines)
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
    if r.wants(e):
        var dims = r.forward.dims(e)
        var part = r.backward.call(called, args, members + ", \"wrt\": \"expansion\"", dims)
        r.give(e, part)
    r.refuse_answer(False, String("a value of the polynomial is not finite, and has no derivative"))
    return True


def _value_of_lines(call: RuleCall, mut r: RuleBuild, c: Int, e: Int, lines: List[Int]) raises -> Bool:
    """`_value` where x is an array a variable: they are the rows of one array of points, one number standing for a whole row."""
    var n = 1
    for d in range(len(lines)):  # small-loop(the variables)
        n = max(n, call.in_shapes[lines[d]].count())
    var line = False  # (a point alone has no axis in the answer, nor in its gradient)
    for d in range(len(lines)):  # small-loop(the variables)
        line = line or call.in_shapes[lines[d]].ndim > 0
    var kept_e = r.keep_input(e)
    var kept_c = r.keep_input(c) if c >= 0 else -1
    var kept = List[Int]()
    for d in range(len(lines)):  # small-loop(the variables)
        kept.append(r.keep_input(lines[d]))
    var g = r.gradient()
    var rows = List[Int]()
    for d in range(len(lines)):  # small-loop(the variables)
        var many = call.in_shapes[lines[d]].count()
        var row = r.backward.reshape(kept[d], [1, many])
        if many != n:
            row = r.backward.mul(r.backward.full([1, n], Float32(1)), row)
        rows.append(row)
    var points = r.backward.join(rows, 0)
    if not line:
        var lead = call.out_shape.dims()
        lead.append(1)
        g = r.backward.reshape(g, lead)
    var args: List[Int] = [g, kept_e, points]
    var members = rule_mark(String("grad_y"), 0) + ", " + rule_mark(String("expansion"), 1) + ", " + rule_mark(String("x"), 2)
    if c >= 0:
        args.append(kept_c)
        members += ", " + rule_mark(String("coef"), 3)
    var called = String("pce.polynomial_value_backward")
    var any_line = False
    for d in range(len(lines)):  # small-loop(the variables)
        any_line = any_line or r.wants(lines[d])
    if any_line:
        var part = r.backward.call(called, args, members + ", \"wrt\": \"x\"", [len(lines), n])
        for d in range(len(lines)):  # small-loop(the variables)
            if not r.wants(lines[d]):
                continue
            var own = r.backward.narrow(part, 0, d, 1)
            if call.in_shapes[lines[d]].count() != n:
                own = r.backward.sum(own, [0, 1])
            r.give(lines[d], r.backward.reshape(own, call.in_shapes[lines[d]].dims()))
    if r.wants(c):
        r.give(c, r.backward.call(called, args, members + ", \"wrt\": \"coef\"", r.forward.dims(c)))
    if r.wants(e):
        r.give(e, r.backward.call(called, args, members + ", \"wrt\": \"expansion\"", r.forward.dims(e)))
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
    var called = String("pce.joint_fwd_backward") if forward else String("pce.joint_inv_backward")
    var pulled = String("grad_u") if forward else String("grad_x")
    var members = rule_mark(pulled, 0) + ", " + rule_mark(String("joint"), 1) + ", " + rule_mark(name, 2)
    if r.wants(at):
        var dims = r.forward.dims(at)
        var part = r.backward.call(called, [g, kept_j, kept], members, dims)
        r.give(at, part)
    if r.wants(j):
        var dims = r.forward.dims(j)
        var part = r.backward.call(called, [g, kept_j, kept], members + ", \"wrt\": \"joint\"", dims)
        r.give(j, part)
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
    var names: List[String] = [String("solves"), String("weights"), String("nodes"), String("orth")]
    var inputs: List[Int] = [y, w, x, o]
    for k in range(4):  # small-loop(the arguments served)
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
    var in_points = r.wants(x) or r.wants(e)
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
        var at_dims = r.forward.dims(x)
        var asked: List[Int] = [x, e]
        for k in range(2):  # small-loop(the points, the polynomials)
            if not r.wants(asked[k]):
                continue
            var wrt = String("x") if k == 0 else String("expansion")
            var dims = r.forward.dims(asked[k])
            var one = _slopes(r, left, w, kept_e, kept_x, at_dims, wrt, dims)
            var two = _slopes(r, z, found, kept_e, kept_x, at_dims, wrt, dims)
            var part = r.backward.sub(one, two)
            r.give(asked[k], part)
    r.refuse_answer(False, String("a coefficient is not finite, and has no derivative"))
    return True


def _one_point(dims: List[Int], n: Int) -> Bool:
    """Whether points of this shape are one point, whose values have no axis for it (pce/pce_fn_entry.mojo `_Points`)."""
    return len(dims) == 0 or (len(dims) == 1 and n == 1 and dims[0] != 1)


def _slopes(mut r: RuleBuild, pull: Int, coef: Int, expansion: Int, x: Int, points: List[Int], wrt: String, dims: List[Int]) raises -> Int:
    """The gradient in the points, of the shape `points`, or in the expansion (`wrt`, whose shape is `dims`), of the sum of `pull` (n, K)
    times the values with the coefficients `coef` (P, K)."""
    var turned = r.backward.transpose(pull)
    if _one_point(points, r.backward.dim(pull, 0)):
        var outputs = r.backward.dim(turned, 0)
        turned = r.backward.reshape(turned, [outputs])
    var members = (rule_mark(String("grad_y"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("expansion"), 2) + ", "
                   + rule_mark(String("x"), 3) + ", \"wrt\": \"" + wrt + "\"")
    return r.backward.call(String("pce.polynomial_value_backward"), [turned, coef, expansion, x], members, dims)


def _statistic(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var c = call.array("coef")
    var e = call.array("expansion")
    if c < 0 or e < 0:
        return False
    var kept_c = r.keep_input(c)
    var kept_e = r.keep_input(e)
    var g = r.gradient()
    var members = (rule_mark(String("grad"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("expansion"), 2)
                   + ", \"statistic\": \"" + String(call.name[byte=4:]) + "\"")
    if r.wants(c):
        var dims = r.forward.dims(c)
        var part = r.backward.call(String("pce.statistic_backward"), [g, kept_c, kept_e], members, dims)
        r.give(c, part)
    if r.wants(e):
        var dims = r.forward.dims(e)
        var part = r.backward.call(String("pce.statistic_backward"), [g, kept_c, kept_e], members + ", \"wrt\": \"expansion\"", dims)
        r.give(e, part)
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
    var members = (rule_mark(String("grad"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("expansion"), 2) + ", "
                   + rule_mark(String("q"), 3) + ", \"sample\": " + String(call.whole("sample", 10000)))
    if call.at("seed") >= 0:
        members += ", \"seed\": " + String(call.whole("seed", 0))
    if r.wants(c):
        var dims = r.forward.dims(c)
        var part = r.backward.call(String("pce.Perc_backward"), [g, kept_c, kept_e, kept_q], members, dims)
        r.give(c, part)
    if r.wants(e):
        var dims = r.forward.dims(e)
        var part = r.backward.call(String("pce.Perc_backward"), [g, kept_c, kept_e, kept_q], members + ", \"wrt\": \"expansion\"", dims)
        r.give(e, part)
    r.refuse_answer(False, String("a percentile is not finite, and has no derivative"))
    return True


def _polynomial(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var held = call.array("coef") if call.output == 0 else call.array("expansion")
    if held < 0 or call.output > 1:
        return False
    var g = r.gradient()
    r.give(held, g)
    return True


def _joint_stated(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The joint law's array as its formula (pce/words.mojo A JOINT LAW): the head, the root of R row by row, the laws one after
    another. -1 where the count of words is not that of single laws."""
    var laws = s.items(String("dists"))
    var variables = len(laws)
    if call.output != 0 or variables < 1:
        return -1
    var known = s.hold(s.answer)
    var words = s.p.dim(known, 0)
    var held = JW_HEAD + variables
    for d in range(variables):  # small-loop(the variables)
        held += s.p.shapes[laws[d]].count()
    var dependent = words == held + variables * variables
    var r = s.arg(String("R"))
    if not dependent and words != held:
        return -1
    if r >= 0 and s.p.dim(r, 0) != variables:
        return -1
    # (a law written out in the call has no tensor here: the array says how many there are)
    var many = s.constant(Float64(variables))
    s.refuse(_formula(s.p, String("1-eq(a,n)"), [String("a"), String("n")], [s.p.narrow(known, 0, 1, 1), many], List[String]())[0],
             String("the joint law is not made of the distributions that were given as tensors"))
    s.loose = True  # (an end of an unbounded support is a word of a law)
    var parts: List[Int] = [s.p.narrow(known, 0, 0, JW_HEAD + variables)]
    if dependent:
        if r >= 0:
            var yes = SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String(""))
            var root = s.call_with(String("linalg.cholesky"), [String("a")], [r], [String("lower")], [yes^], [variables, variables])
            parts.append(s.p.line(root))
        else:
            parts.append(s.p.narrow(known, 0, JW_HEAD + variables, variables * variables))
    for d in range(variables):  # small-loop(the variables)
        parts.append(s.p.line(laws[d]))
    return s.p.join(parts, 0)


def _order_text(call: RuleCall) raises -> String:
    """The member `order` as the call gave it: a whole number, or a list."""
    var orders = call.whole_list("order")
    if len(orders) == 1:
        return String("\"order\": ") + String(orders[0])
    return String("\"order\": ") + rule_axes_text(orders)


def _truth_text(value: Bool) -> String:
    """A truth value as JSON."""
    return String("true") if value else String("false")


def _basis_pull(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var d = call.array("dist")
    if d < 0 or (call.output != 1 and call.output != 3) or call.at("order") < 0:
        return False
    var kept = r.keep_input(d)
    var g = r.gradient()
    var of = String("expansion") if call.output == 1 else String("norms")
    var members = (rule_mark(String("grad"), 0) + ", " + rule_mark(String("dist"), 1) + ", " + _order_text(call) + ", \"of\": \"" + of
                   + "\", \"normed\": " + _truth_text(call.truth("normed", False)))
    if call.at("cross_truncation") >= 0:
        members += String(", \"cross_truncation\": ") + rule_number_text(call.values[call.at("cross_truncation")])
    var dims = r.forward.dims(d)
    var part = r.backward.call(String("pce.generate_expansion_backward"), [g, kept], members, dims)
    r.give(d, part)
    return True


def _rule_pull(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var d = call.array("dist")
    if d < 0 or call.output > 1 or call.at("order") < 0:
        return False
    var kept = r.keep_input(d)
    var g = r.gradient()
    var of = String("nodes") if call.output == 0 else String("weights")
    var members = (rule_mark(String("grad"), 0) + ", " + rule_mark(String("dist"), 1) + ", " + _order_text(call) + ", \"of\": \"" + of
                   + "\", \"sparse\": " + _truth_text(call.truth("sparse", False)))
    if call.is_text("rule"):  # (None is the backward's default too)
        members += String(", \"rule\": \"") + call.text("rule", String("")) + "\""
    if call.at("growth") >= 0:
        members += String(", \"growth\": ") + _truth_text(call.truth("growth", False))
    var dims = r.forward.dims(d)
    var part = r.backward.call(String("pce.generate_quadrature_backward"), [g, kept], members, dims)
    r.give(d, part)
    r.refuse_answer(False, String("a node or a weight is not finite, and has no derivative"))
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
        if which == _EXPANSION:
            return _basis_pull(call, r)
        if which == _QUADRATURE:
            return _rule_pull(call, r)
        return _polynomial(call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == PCE_FIRST + _JOINT

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return True  # (`_joint_stated` counts what it is given: a law or an R written out in the call stands in the answer)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return _joint_stated(call, s)


def rule_rows_pce(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the expansions' rules to one question of the rule door."""
    return rule_rows_of[PceRules](operation, ask, made)
