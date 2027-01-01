# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE IDENTIFIABILITY FUNCTIONS (sensitivity/rules_sensitivity.mojo `SensitivityRules` numbers them and is their
one door). With g the gradient of the answer, J the rows jac / sigma (times x_scale), F the Fisher matrix and S its inverse:

  fisher_information     F = J'J: J (g + g') in J; in jac that over sigma, and in sigma - the row's sum of it times J, over sigma
  sensitivity_rank       the singular values s, J = U s V': U diag(g) V' in J, U = J V / s
  confidence_region      S moves by - S dF S. The covariance is S; a standard error is the root of its diagonal, an end x -+ z of it; a half
                         axis (q / l)^(1/2), whose eigenvalue l moves by v' dF v
  parameter_correlation  R_ij = S_ij / (S_ii S_jj)^(1/2), by S of confidence_region
  profile_likelihood     the rises in the grid: the other parameters are at their optimum, so each moves with its own held number alone,
                         by the answer `slope`; not with x, where the search begins
WITH func IN THE PLACE OF jac (`RowsGiven`) J is the program's Jacobian at x: the rows are asked again (sensitivity.evaluate), and what the rule
gives them goes on to x by the program's second derivatives (differentiate.difference_vjp of='jacobian', one sweep forward over reverse for
each variable; no step is taken).
Refused in words: directions, ranks, shares and verdicts; the program inside a profile.

CARE: once per node, output and set of shapes; the loops are over axes. State: none. Unsafe memory operations: none."""
from core.d64_words import D64_ONE, dsub, dv, dw
from core.native_json_value import JsonDoc, json_float_text
from core.special_d64 import sd_ndtri
from core.tails_d64 import d_chdtri
from autograd.function_rule_calls import _to_last
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall, RuleProgram, rule_mark
from autograd.function_rule_steps import _from_last
from optimize.program_answers import program_answers
from optimize.rule_arguments import rule_objective, rule_opened, rule_program_of


def identify_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "sensitivity.fisher_information":
        return String(". Its rule serves jac and sigma, and x with func")
    if name == "sensitivity.sensitivity_rank":
        return String(". Its rule serves singular_values in jac, sigma and x_scale, and in x with func; the rank, the directions and the shares "
                      + "have none")
    if name == "sensitivity.parameter_correlation":
        return String(". Its rule serves the correlation in fisher, where it has an inverse")
    if name == "sensitivity.confidence_region":
        return String(". Its rule serves conf_low, conf_high, standard_errors, covariance and lengths in fisher and x; directions have none")
    if name == "sensitivity.profile_likelihood":
        return String(". Its rule serves profile in grid, where one was given; the other answers have none, nor have the bounds")
    return String("")


def _axis_of(call: RuleCall, jac: Int) -> Int:
    """The parameters' axis of jac."""
    var axis = call.whole("axis", -1)
    return axis + call.in_shapes[jac].ndim if axis < 0 else axis


def _rows(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    """jac as a row an observation."""
    var d = p.dim(v, axis)
    var turned = _to_last(p, v, axis)
    return p.reshape(turned, [p.shapes[v].count() // d, d])


def _as_given(mut p: RuleProgram, v: Int, dims: List[Int], axis: Int) raises -> Int:
    """And back: rows as jac of extents `dims`."""
    var turned = List[Int]()
    for k in range(len(dims)):  # small-loop(jac's axes)
        if k != axis:
            turned.append(dims[k])
    turned.append(dims[axis])
    return _from_last(p, p.reshape(v, turned), axis)


def _column(mut p: RuleProgram, v: Int) raises -> Int:
    """A list of numbers, or one of any rank, as a column."""
    return p.reshape(v, [p.shapes[v].count(), 1])


struct RowsGiven(Movable):
    """Where a rule's rows of derivatives come from, n observations in d parameters: the array jac, or the program func at x."""
    var jac: Int
    var x: Int
    var axis: Int
    var n: Int
    var d: Int
    #: the input kept for the backward, jac or x; -1: neither is given in a form the rule reads
    var kept: Int
    #: func, as the JSON of its UserObjective
    var func: String

    def __init__(out self, call: RuleCall, mut r: RuleBuild, d: Int) raises:
        """Before the rule reads its gradient."""
        self.jac = call.array("jac")
        self.x = call.array("x")
        self.axis = -1
        self.n = 0
        self.d = d
        self.kept = -1
        self.func = String("")
        if self.jac >= 0:
            self.axis = _axis_of(call, self.jac)
            self.n = call.in_shapes[self.jac].count() // d
            self.kept = r.keep_input(self.jac)
            return
        var doc = JsonDoc()
        var root = rule_opened(call.arguments, doc)
        if self.x < 0 or root < 0:
            return
        var program = rule_program_of(doc, root, String("func"))
        if program.byte_length() == 0:
            return
        self.n = program_answers(program)
        if self.n < 1:
            return
        self.func = rule_objective(String(""), program)
        self.kept = r.keep_input(self.x)

    def rows(self, mut p: RuleProgram) raises -> Int:
        """The rows, (n, d), in the backward's program."""
        if self.jac >= 0:
            return _rows(p, self.kept, self.axis)
        var values: List[Int] = [1]
        var slopes: List[Int] = [1]
        if self.n > 1:
            values.append(self.n)
            slopes.append(self.n)
        slopes.append(self.d)
        var at = p.reshape(self.kept, [1, self.d])
        var made = p.call(String("sensitivity.evaluate"), [at], String("\"func\": ") + self.func + ", " + rule_mark(String("X"), 0)
                          + ", \"gradient\": true", values)
        return p.reshape(p.output(made, 1, slopes), [self.n, self.d])

    def give(self, call: RuleCall, mut r: RuleBuild, pulled: Int) raises:
        """The gradient in the rows, (n, d), handed to jac, or through the program's second derivatives to x."""
        if self.jac >= 0:
            var made = _as_given(r.backward, pulled, call.in_shapes[self.jac].dims(), self.axis)
            r.give(self.jac, made)
            return
        if not r.wants(self.x):
            return
        var slopes = List[Int]()  # (a program of one value answers a gradient, not a matrix of one row)
        if self.n > 1:
            slopes.append(self.n)
        slopes.append(self.d)
        ref p = r.backward
        var at = p.line(self.kept)
        var weights = p.reshape(pulled, slopes)
        var made = p.call(String("differentiate.difference_vjp"), [at, weights], String("\"f\": ") + self.func + ", " + rule_mark(String("x"), 0)
                          + ", " + rule_mark(String("grad"), 1) + ", \"of\": \"jacobian\"", [self.d])
        var to_x = p.reshape(made, call.in_shapes[self.x].dims())
        r.give(self.x, to_x)


def _to_deviations(mut r: RuleBuild, call: RuleCall, sigma: Int, row_sums: Int, deviations: Int) raises:
    """sigma's gradient from each row's sum of J times the gradient in it: J falls as its row's deviation grows."""
    if not r.wants(sigma):
        return
    ref p = r.backward
    var each = p.scale(p.div(row_sums, deviations), Float32(-1))
    if call.in_shapes[sigma].count() == 1:
        each = p.sum(each, [0])
    r.give(sigma, r.backward.reshape(each, call.in_shapes[sigma].dims()))


def rule_fisher(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var sigma = call.array("sigma")
    if call.output != 0:
        return False
    var given = RowsGiven(call, r, call.out_shape.d[0])
    if given.kept < 0:
        return False
    var kept_sigma = r.keep_input(sigma) if sigma >= 0 else -1
    var g = r.gradient()
    ref p = r.backward
    var rows = given.rows(p)
    var deviations = -1
    if sigma >= 0:
        deviations = _column(p, kept_sigma)
        rows = p.div(rows, deviations)
    var pulled = p.matmul(rows, p.add(g, p.transpose(g)))
    if sigma >= 0:
        var sums = p.sum(p.mul(pulled, rows), [1])
        _to_deviations(r, call, sigma, sums, deviations)
        pulled = r.backward.div(pulled, deviations)
    given.give(call, r, pulled)
    r.refuse_answer(False, String("a number of the matrix is not finite, and has no derivative"))
    return True


def rule_rank(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var sigma = call.array("sigma")
    var scale = call.array("x_scale")
    if call.output != 0:
        return False
    var d = call.out_shape.d[0]
    var given = RowsGiven(call, r, d)
    if given.kept < 0:
        return False
    var kept_sigma = r.keep_input(sigma) if sigma >= 0 else -1
    var kept_scale = r.keep_input(scale) if scale >= 0 else -1
    var sizes = r.keep_answer()
    var turned = r.keep_output(1, [d, d])
    var g = r.gradient()
    ref p = r.backward
    var rows = given.rows(p)
    var deviations = -1
    var scales = -1
    if sigma >= 0:
        deviations = _column(p, kept_sigma)
        rows = p.div(rows, deviations)
    if scale >= 0:
        scales = p.reshape(kept_scale, [1, d])
        rows = p.mul(rows, scales)
    var line: List[Int] = [1, d]
    var along = p.matmul(rows, p.transpose(turned))  # U diag(s)
    var weighed = p.mul(along, p.div(p.reshape(g, line), p.reshape(sizes, line)))
    var pulled = p.matmul(weighed, turned)
    if sigma >= 0 or scale >= 0:
        var both = p.mul(pulled, rows)
        if sigma >= 0:
            var sums = p.sum(both, [1])
            _to_deviations(r, call, sigma, sums, deviations)
        if scale >= 0:
            var sums = r.backward.sum(both, [0])
            r.give(scale, r.backward.reshape(r.backward.div(sums, scales), [d]))
            pulled = r.backward.mul(pulled, scales)
        if sigma >= 0:
            pulled = r.backward.div(pulled, deviations)
    given.give(call, r, pulled)
    r.refuse_answer(True, String("a singular value is 0 or not finite, and has no derivative"))
    return True


def _through_inverse(mut p: RuleProgram, inverse: Int, pulled: Int) raises -> Int:
    """The gradient in F of a number whose gradient in S = F^-1 is `pulled`: - S (pulled) S, made symmetric."""
    var half = p.scale(p.add(pulled, p.transpose(pulled)), Float32(-0.5))
    return p.matmul(p.matmul(inverse, half), inverse)


def rule_correlation(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var fisher = call.array("fisher")
    if fisher < 0:
        return False
    var d = call.out_shape.d[0]
    var kept = r.keep_input(fisher)
    var ratio = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var centre = p.full([d], Float32(0))
    var said = rule_mark(String("fisher"), 0) + ", " + rule_mark(String("x"), 1) + ", \"rtol\": " + json_float_text(call.real("rtol", 1e-6))
    var region = p.call(String("sensitivity.confidence_region"), [kept, centre], said, [d])
    var inverse = p.output(region, 3, [d, d])
    var own = p.pattern(d, RULE_EQ)
    var variances = p.sum(p.mul(inverse, own), [1])  # a column
    var roots = p.sqrt(variances)
    var pulled = p.div(p.div(g, roots), p.transpose(roots))
    # each variance divides its parameter's row and its column
    var shares = p.sum(p.mul(p.add(g, p.transpose(g)), ratio), [1])
    var fall = p.scale(p.div(shares, variances), Float32(0.5))
    pulled = p.sub(pulled, p.mul(own, fall))
    r.give(fisher, _through_inverse(r.backward, inverse, pulled))
    r.refuse_answer(False, String("the matrix holds a number that is not finite, and the correlation has no derivative"))
    return True


def rule_region(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of conf_low (output 0), conf_high (1), standard_errors (2), covariance (3) or lengths (5)."""
    var fisher = call.array("fisher")
    var x = call.array("x")
    var which = call.output
    if fisher < 0 or x < 0 or which == 4:
        return False
    var d = call.in_shapes[x].count()
    var level = call.real("conf_level", 0.95)
    if which == 5:
        var lengths = r.keep_answer()
        var turned = r.keep_output(4, [d, d])
        var g = r.gradient()
        ref p = r.backward
        var bound = dv(d_chdtri(dw(Float64(d)), dsub(D64_ONE, dw(level))))
        var cubes = p.mul(p.mul(lengths, lengths), lengths)
        var weights = p.reshape(p.scale(p.mul(g, cubes), Float32(-0.5 / bound)), [d, 1])
        var made = p.matmul(p.transpose(turned), p.mul(turned, weights))
        r.give(fisher, made)
        r.give_zero(x)
    else:
        var inverse = r.keep_output(3, [d, d]) if which != 3 else r.keep_answer()
        var g = r.gradient()
        ref p = r.backward
        var pulled = g
        if which != 3:
            var own = p.pattern(d, RULE_EQ)
            var roots = p.sqrt(p.sum(p.mul(inverse, own), [1]))
            var signed = p.div(p.reshape(g, [d, 1]), roots)
            var factor = Float64(0.5)
            if which != 2:
                factor = 0.5 * dv(sd_ndtri(dw(0.5 + level / 2.0))) * (-1.0 if which == 0 else 1.0)
            pulled = p.mul(own, p.scale(signed, Float32(factor)))
        var made = _through_inverse(p, inverse, pulled)
        r.give(fisher, made)
        if which < 2:
            r.give(x, g)
        else:
            r.give_zero(x)
    r.refuse_answer(False, String("the observations do not determine every parameter (fisher has no inverse), and an infinite number has no "
                                  + "derivative"))
    return True


def rule_profile(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var grid = call.array("grid")
    if grid < 0 or call.output != 1 or r.wants(call.array("bounds_lower")) or r.wants(call.array("bounds_upper")):
        return False
    var slopes = r.keep_output(4, call.out_shape.dims())
    var g = r.gradient()
    var made = r.backward.mul(g, slopes)
    r.give(grid, r.backward.reshape(made, call.in_shapes[grid].dims()))
    r.give_zero(call.array("x"))
    r.refuse_answer(False, String("a point of the profile has no finite number, and no derivative"))
    return True
