# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE IDENTIFICATION inside a recorded program, with the rows of the family for the rule door (autograd/rule_door.mojo).

ONE CALL EACH, of the function's own product with the node's arguments and the gradient that reached the answer (docs/families/sindy.md
derives them):
  library_transform    library_transform_vjp    the features in x and u
  sparse_regression    sparse_regression_vjp    the coefficients in the features and the targets, the choice of features standing still
  fit_model            fit_model_vjp            the coefficients in x (through the features and through the derivative), x_dot and u
  predict_model        predict_model_vjp        the prediction in x, u and the coefficients
  score_model          score_model_vjp          the score in x, x_dot, u and the coefficients
  refine_model         refine_model_vjp         the refined coefficients in x, at the solution of multiple shooting
  integrate.universal_fit       universal_fit_vjp       the numbers a fit that reached a solution ends at, in y, sigma and a given y0
  integrate.universal_predict   universal_predict_vjp   the solution in y0 and args, by the solver's own adjoint
  differentiate        differentiate(transpose=True): a derivative is linear in x (a trend filter's between two changes of its bends: samples=x)
The backward keeps the tensors the call was given and, of a fit, the coefficients: a fit's rule makes the features and their normal matrix
again and one factor a target, not the fit; of an ensemble the fits too, since it keeps no model's own coefficients.

THE COEFFICIENTS A MODEL HOLDS (model_coefficients) are the ones it was given.

A SIMULATION (simulate_model), in x0, the coefficients and the controls. Of a continuous model by the adjoint equations,
  a' = -(df/dx)' a,   q' = -(df/dc)' a,
integrated from each answered time back to the one before by integrate.solve_ivp with the simulation's own integrator and tolerances, the
gradient of a row added to a where it stands (R. Chen et al., Neural ordinary differential equations, 2018): the right-hand side is the
model's program in its adjoint form (usermodel/lower.mojo). It is the derivative of the solution, right to the tolerances. Of a
discrete-time model by predict_model_vjp, a step at a time, exact. The controls stand among the program's inputs beside the coefficients, so
q has their part too: of a held row it is their gradient; of controls u_i linear between the times t_i the program of an interval reads
u_i and the slope (u_(i+1) - u_i) / (t_(i+1) - t_i), and what reaches those two goes on to u_i and u_(i+1).

CARE: once per node, output and set of shapes; the loops are over a call's arguments, and of a simulation over its times. A call that asks no
gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.json_schema_value import json_schema_value
from core.native_json_value import JSON_OBJECT, JSON_STRING, JsonDoc, json_count, json_item, json_kind, json_member, json_string
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rule_arguments import rule_absent, rule_handed, rule_line, rule_numbers, rule_objective, rule_opened, rule_option, rule_truth
from sindy.library import library_expand, pack_op, pack_open, packed_checked
from sindy.program import CONTROL_HELD, CONTROL_LINEAR, CONTROL_NONE, model_record
from sindy.session_calls import record_text
from sindy.words import DF_TREND, LB_POLYNOMIAL, PK_LEN, PK_LIBRARY

comptime SINDY_FEATURES_RULE = 22580
comptime SINDY_REGRESSION_RULE = 22581
comptime SINDY_FIT_RULE = 22582
comptime SINDY_PREDICT_RULE = 22583
comptime SINDY_SCORE_RULE = 22584
comptime SINDY_SLOPE_RULE = 22585
comptime SINDY_HELD_RULE = 22586
comptime SINDY_SIMULATE_RULE = 22587
comptime SINDY_REFINE_RULE = 22588
comptime UNIVERSAL_FIT_RULE = 22589
comptime UNIVERSAL_PREDICT_RULE = 22590
comptime _FEATURES = "sindy.library_transform"
comptime _REGRESSION = "sindy.sparse_regression"
comptime _FIT = "sindy.fit_model"
comptime _PREDICT = "sindy.predict_model"
comptime _SCORE = "sindy.score_model"
comptime _SLOPE = "sindy.differentiate"
comptime _HELD = "sindy.model_coefficients"
comptime _SIMULATE = "sindy.simulate_model"
comptime _REFINE = "sindy.refine_model"
comptime _LEARN = "integrate.universal_fit"
comptime _LEARNED = "integrate.universal_predict"
comptime _NOT_FINITE = "the answer is not finite, and has no derivative there"
comptime _STOPPED = "its derivative is the adjoint equations integrated backward in time, and that integration did not reach the time before: the model is unstable backward in time there; ask more times"
#: integrate.solve_ivp's `y` among its answers
comptime _SOLVED = 1


def sindy_product_rule(call: RuleCall, mut r: RuleBuild, arguments: String, product: String, names: List[String],
                       held: Bool) raises -> Bool:
    """The answer 0 of a function in the arguments `names`, by its own product, whose answers are their gradients in that order (`held`: it
    takes the answer too, as `coef`). False: none for these arguments."""
    if call.output != 0:
        return False
    var places = List[Int]()
    var some = False
    for k in range(len(names)):  # small-loop(the arguments with a gradient)
        places.append(call.array(names[k]))
        some = some or r.wants(places[k])
    if not some:
        return True  # (another argument alone asks for a gradient: refused by its name)
    if places[0] < 0:
        return False  # (its gradient's shape is not known here: the words say to give it as a tensor)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var kept = List[Int]()
    var members = String("")
    var left: List[String] = [String("feature_names")]  # (a fit's: no number depends on them)
    if not rule_handed(call, r, doc, root, left, List[String](), False, kept, members):
        return False
    if held:
        members += rule_mark(String("coef"), len(kept)) + ", "
        kept.append(r.keep_answer())
    var given = r.gradient()
    members += rule_mark(String("grad"), len(kept))
    kept.append(given)
    ref p = r.backward
    var called = p.call(product, kept, members, call.in_shapes[places[0]].dims())
    var bars = List[Int]()
    for k in range(len(names)):  # small-loop(as above)
        if not r.wants(places[k]):
            bars.append(-1)
        else:
            bars.append(called if k == 0 else p.output(called, k, call.in_shapes[places[k]].dims()))
    for k in range(len(names)):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def sindy_slope_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """differentiate's x_dot in x. False: the smoothed state, and what the transposed product was asked for."""
    if call.output != 0:
        return False
    var x_at = call.array("x")
    if not r.wants(x_at):
        return True
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var kept = List[Int]()
    var left: List[String] = [String("x"), String("transpose")]
    var members = String("")
    if not rule_handed(call, r, doc, root, left, List[String](), False, kept, members):
        return False
    var method = List[Float64]()
    if rule_numbers(doc, root, "differentiation_method", method) and len(method) > PK_LEN and Int(method[PK_LEN]) == DF_TREND:
        # (a trend filter's transposed product depends on the samples, and has no gradient in them itself)
        if rule_truth(doc, root, "transpose"):
            return False
        members += rule_mark(String("samples"), len(kept)) + ", "
        kept.append(r.keep_input(x_at))
    var given = r.gradient()
    members += rule_mark(String("x"), len(kept)) + ", \"transpose\": " + ("false" if rule_truth(doc, root, "transpose") else "true")
    kept.append(given)
    var called = r.backward.call(String(_SLOPE), kept, members, call.in_shapes[x_at].dims())
    r.give(x_at, called)
    return True


def _library_text(doc: JsonDoc, root: Int, states: Int, controls: Int, control: Int, features: Int) raises -> String:
    """The model's program (`control`: how it takes its controls, sindy/program.mojo CONTROL_*) as the words of a node, over the call's own
    library; "" where the library is no array of the call."""
    var words = List[UInt32]()
    if rule_absent(doc, root, "feature_library"):
        words = pack_open(PK_LIBRARY)
        var fields: List[UInt32] = [UInt32(0), UInt32(2), UInt32(1), UInt32(0), UInt32(1)]  # (PolynomialLibrary())
        pack_op(words, LB_POLYNOMIAL, fields)
    else:
        var numbers = List[Float64]()
        if not rule_numbers(doc, root, "feature_library", numbers):
            return String("")
        for k in range(len(numbers)):  # driver-loop: over a library's words
            words.append(UInt32(Int(numbers[k])))
        words = packed_checked(words^, PK_LIBRARY, "mojolearn.sindy.SINDy.simulate: feature_library holds no library")
    var names = List[String]()
    for k in range(states + controls):  # small-loop(the inputs: their names stand in no program)
        names.append("x" + String(k))
    var lib = library_expand(words, names, states, controls, "mojolearn.sindy.SINDy.simulate")
    if lib.spatial or len(lib.features) != features:
        return String("")
    return record_text(model_record(lib, List[Float32](), states, control))


struct _Controls(Movable):
    """The controls of a simulation, `rows` rows of `count`: a tensor of the node (its number `at`), or numbers of the call."""

    var at: Int
    var rows: Int
    var count: Int
    var numbers: List[Float64]
    var known: Bool

    def __init__(out self, call: RuleCall, doc: JsonDoc, root: Int) raises:
        self.at = call.array("u")
        self.rows = 0
        self.count = 0
        self.numbers = List[Float64]()
        self.known = True
        var dims = List[Int]()
        if self.at >= 0:
            dims = call.in_shapes[self.at].dims()
        elif rule_absent(doc, root, "u"):
            return
        elif not rule_numbers(doc, root, "u", self.numbers):
            self.known = False
            return
        else:
            var given = json_member(doc, root, "u")
            var shape = json_member(doc, given, "@shape") if json_kind(doc, given) == JSON_OBJECT else -1
            if shape < 0:
                dims.append(len(self.numbers))
            else:
                for k in range(json_count(doc, shape)):  # small-loop(one or two axes)
                    dims.append(Int(json_schema_value(doc, json_item(doc, shape, k), String("Session.function"), String("u")).number))
        if len(dims) < 1 or len(dims) > 2:
            self.known = False
            return
        self.count = dims[len(dims) - 1]
        self.rows = dims[0] if len(dims) == 2 else 1

    def table(self, mut p: RuleProgram, kept: Int) raises -> Int:
        """Them as (rows, count): the tensor kept as `kept`, or the numbers."""
        var flat = kept if self.at >= 0 else rule_line(p, self.numbers)
        return p.reshape(flat, [self.rows, self.count])


def _more(mut p: RuleProgram, mut parts: List[Int], k: Int, v: Int) raises:
    """v added to part k of a gradient, of which nothing (-1) may stand yet."""
    parts[k] = v if parts[k] < 0 else p.add(parts[k], v)


def _rows_of(mut p: RuleProgram, mut parts: List[Int], count: Int, dims: List[Int]) raises -> Int:
    """Rows of `count` numbers, those of which nothing stands 0, as one array of `dims`."""
    var rows = List[Int]()
    for k in range(len(parts)):  # small-loop(the rows of controls)
        rows.append(p.full([1, count], Float32(0)) if parts[k] < 0 else p.reshape(parts[k], [1, count]))
    var whole = p.join(rows, 0)
    return p.reshape(whole, dims)


def sindy_simulate_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """A simulation in x0, coef and the controls (module note). False: none for these arguments."""
    var x0_at = call.array("x0")
    var coef_at = call.array("coef")
    if call.output != 0 or x0_at < 0 or coef_at < 0 or call.out_shape.ndim != 2:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var u = _Controls(call, doc, root)
    if not u.known:
        return False
    if not (r.wants(x0_at) or r.wants(coef_at) or (u.at >= 0 and r.wants(u.at))):
        return True
    var m = call.out_shape.d[0]
    var d = call.out_shape.d[1]
    var coef_dims = call.in_shapes[coef_at].dims()
    if len(coef_dims) != 2 or coef_dims[0] != d:
        return False
    var p_count = coef_dims[1]
    var k_total = d * p_count
    var states = r.keep_answer()
    var coef = r.keep_input(coef_at)
    var u_kept = r.keep_input(u.at) if u.at >= 0 else -1
    var u_bars = List[Int](length=u.rows, fill=-1)
    if rule_truth(doc, root, "discrete_time"):
        var kept = List[Int]()
        var left: List[String] = [String("x0"), String("t"), String("u"), String("coef"), String("discrete_time"), String("integrator"), String("rtol"), String("atol"),
                                  String("feature_names")]
        var members = String("")
        if not rule_handed(call, r, doc, root, left, List[String](), False, kept, members) or len(kept) > 0:
            return False
        members += rule_mark(String("x"), 0) + ", " + rule_mark(String("coef"), 1) + ", " + rule_mark(String("grad"), 2)
        if u.count > 0:
            members += ", " + rule_mark(String("u"), 3)
        var g = r.gradient()
        ref p = r.backward
        var table = u.table(p, u_kept) if u.count > 0 else -1
        var a = p.narrow(g, 0, m - 1, 1)  # (1, d)
        var q = p.full(coef_dims, Float32(0))
        for back in range(m - 1):  # driver-loop: over the steps, the last first (program building, once per binding)
            var s = m - 2 - back
            var given: List[Int] = [p.narrow(states, 0, s, 1), coef, a]
            if u.count > 0:
                given.append(p.narrow(table, 0, s, 1))
            var called = p.call(String("sindy.predict_model_vjp"), given, members, [1, d])
            if u.at >= 0:
                u_bars[s] = p.output(called, 1, [1, u.count])
            q = p.add(q, p.output(called, 2, coef_dims))
            a = p.add(called, p.narrow(g, 0, s, 1))
        var x0_bar = p.reshape(a, call.in_shapes[x0_at].dims())
        var u_bar = _rows_of(p, u_bars, u.count, call.in_shapes[u.at].dims()) if u.at >= 0 else -1
        r.give(x0_at, x0_bar)
        r.give(coef_at, q)
        if u.at >= 0:
            r.give(u.at, u_bar)
        r.refuse_answer(False, String(_NOT_FINITE))
        return True
    # the program's inputs behind the state are args: the controls held; or, linear between two times, their value, their slope and the time of
    # the value, others for each interval; then the coefficients
    var linear = u.rows > 1
    var ahead = 0 if u.count == 0 else (2 * u.count + 1 if linear else u.count)
    var program = _library_text(doc, root, d, u.count, CONTROL_NONE if u.count == 0 else (CONTROL_LINEAR if linear else CONTROL_HELD), p_count)
    if program.byte_length() == 0 or (linear and u.rows != m):
        return False
    var t_at = call.array("t")
    var numbers = List[Float64]()
    var times: Int
    if t_at >= 0:
        times = r.keep_input(t_at)
    elif rule_numbers(doc, root, "t", numbers) and len(numbers) == m:
        times = -1
    else:
        return False
    var method = String("LSODA")
    if not rule_absent(doc, root, "integrator"):
        var at = json_member(doc, root, "integrator")
        if json_kind(doc, at) != JSON_STRING:
            return False
        method = json_string(doc, at)
    var options = String("")
    if not rule_option(doc, root, "rtol", options) or not rule_option(doc, root, "atol", options):
        return False
    if options.find("\"rtol\"") < 0:
        options += ", \"rtol\": 1.2e-05"
    if options.find("\"atol\"") < 0:
        options += ", \"atol\": 1e-06"
    var members = (String("\"fun\": ") + rule_objective("adjoint", program) + ", " + rule_mark(String("t_span"), 0) + ", " + rule_mark(String("y0"), 1)
                   + ", " + rule_mark(String("t_eval"), 2) + ", " + rule_mark(String("args"), 3) + ", \"method\": \"" + method + "\"" + options)
    r.failed = String(_STOPPED)
    var g = r.gradient()
    ref p = r.backward
    if times < 0:
        times = rule_line(p, numbers)
    else:
        times = p.line(times)
    var line = p.line(coef)
    var theta = line
    var table = u.table(p, u_kept) if u.count > 0 else -1
    if u.count > 0 and not linear:
        theta = p.join([p.line(table), line], 0)
    var all = ahead + k_total
    var big = 2 * d + all
    var a = p.reshape(p.narrow(g, 0, m - 1, 1), [d])
    var none = p.full([all], Float32(0))
    var q = none
    var coef_line = -1  # the coefficients' gradient of the intervals whose args are their own
    for back in range(m - 1):  # driver-loop: over the intervals, the last first (program building, once per binding)
        var i = m - 1 - back
        var before = p.narrow(times, 0, i - 1, 1)
        var end = p.narrow(times, 0, i, 1)
        var span = p.join([end, before], 0)
        var step = -1
        if linear:
            step = p.sub(end, before)
            var here = p.reshape(p.narrow(table, 0, i - 1, 1), [u.count])
            var next_row = p.reshape(p.narrow(table, 0, i, 1), [u.count])
            theta = p.join([here, p.div(p.sub(next_row, here), step), before, line], 0)
            q = none
        var z = p.join([p.reshape(p.narrow(states, 0, i, 1), [d]), a, q], 0)
        var called = p.call(String("integrate.solve_ivp"), [span, z, before, theta], members, [1])
        var flat = p.reshape(p.output(called, _SOLVED, [big, 1]), [big])
        a = p.add(p.narrow(flat, 0, d, d), p.reshape(p.narrow(g, 0, i - 1, 1), [d]))
        q = p.narrow(flat, 0, 2 * d, all)
        if linear:
            var by_slope = p.div(p.narrow(q, 0, u.count, u.count), step)
            _more(p, u_bars, i, by_slope)
            var by_value = p.sub(p.narrow(q, 0, 0, u.count), by_slope)
            _more(p, u_bars, i - 1, by_value)
            var part = p.narrow(q, 0, ahead, k_total)
            coef_line = part if coef_line < 0 else p.add(coef_line, part)
    if not linear:
        coef_line = p.narrow(q, 0, ahead, k_total)
        if u.count > 0:
            u_bars[0] = p.narrow(q, 0, 0, u.count)
    var x0_bar = p.reshape(a, call.in_shapes[x0_at].dims())
    var coef_bar = p.reshape(coef_line, coef_dims)
    var u_bar = _rows_of(p, u_bars, u.count, call.in_shapes[u.at].dims()) if u.at >= 0 else -1
    r.give(x0_at, x0_bar)
    r.give(coef_at, coef_bar)
    if u.at >= 0:
        r.give(u.at, u_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


struct SindyRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        # (a name of another family is asked how it begins, twice, and none of the ten names)
        if name.startswith("integrate.universal_"):
            if name == _LEARN:
                return UNIVERSAL_FIT_RULE
            return UNIVERSAL_PREDICT_RULE if name == _LEARNED else -1
        if not name.startswith("sindy."):
            return -1
        if name == _FEATURES:
            return SINDY_FEATURES_RULE
        if name == _REGRESSION:
            return SINDY_REGRESSION_RULE
        if name == _FIT:
            return SINDY_FIT_RULE
        if name == _PREDICT:
            return SINDY_PREDICT_RULE
        if name == _SCORE:
            return SINDY_SCORE_RULE
        if name == _SLOPE:
            return SINDY_SLOPE_RULE
        if name == _HELD:
            return SINDY_HELD_RULE
        if name == _SIMULATE:
            return SINDY_SIMULATE_RULE
        return SINDY_REFINE_RULE if name == _REFINE else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= SINDY_FEATURES_RULE and rule <= UNIVERSAL_PREDICT_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if name == _FEATURES:
            return String(". Its rule serves x and u, x given as a tensor; a library is whole-number words")
        if name == _REGRESSION:
            return String(". Its rule serves the answer coef in theta and y, theta given as a tensor, where the choice of features stands still; "
                          + "initial_guess chooses and has no gradient")
        if name == _FIT:
            return String(". Its rule serves the answer coef in x, x_dot and u, x given as a tensor, where the choice of features stands still; t, "
                          + "initial_guess and the settings have no gradient")
        if name == _PREDICT:
            return String(". Its rule serves x, u and coef, x given as a tensor")
        if name == _SCORE:
            return String(". Its rule serves x, x_dot, u and coef, x given as a tensor; t has no gradient")
        if name == _SLOPE:
            return String(". Its rule serves the answer x_dot in x, of every method but SINDyDerivative's spline; the times t have no gradient")
        if name == _HELD:
            return String(". Its rule serves coef")
        if name == _SIMULATE:
            return String(". Its rule serves x0, coef and u, x0 and coef given as tensors, u as one or as numbers; t has no gradient")
        if name == _REFINE:
            return String(". Its rule serves the answer coef in x, x given as a tensor, where the fit converged; the coefficients it begins from, t and u "
                          + "have no gradient")
        if name == _LEARN:
            return String(". Its rule serves the answer args in y, sigma and y0, y given as a tensor, of an ordinary equation's fit that ended at a solution: by "
                          + "training='multiple_shooting' where it converged, by 'adjoint' where tol was given and ended it")
        if name == _LEARNED:
            return String(". Its rule serves y0 and args, y0 given as a tensor; t has no gradient")
        if name == "integrate.universal_fit_vjp" or name == "integrate.universal_predict_vjp":
            return String(". It is itself a gradient, and a second derivative is not offered")
        if name.startswith("integrate.universal_"):
            return String(". Its answer is an equation's or a program's words")
        if name.startswith("sindy.") and name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative is not offered")
        if name == "sindy.model_program":
            return String(". Its answer is a program's words: with coefficients_as_args=True the coefficients are an input of the program, and every "
                          + "solver that takes it differentiates in them")
        if name.startswith("sindy."):
            return String(". Its answer is text, or whole-number words")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == SINDY_FEATURES_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.library_transform_vjp"), [String("x"), String("u")], False)
        if rule == SINDY_REGRESSION_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.sparse_regression_vjp"), [String("theta"), String("y")], True)
        if rule == SINDY_FIT_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.fit_model_vjp"), [String("x"), String("x_dot"), String("u")], True)
        if rule == SINDY_PREDICT_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.predict_model_vjp"), [String("x"), String("u"), String("coef")], False)
        if rule == SINDY_SCORE_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.score_model_vjp"), [String("x"), String("x_dot"), String("u"), String("coef")],
                                      False)
        if rule == SINDY_REFINE_RULE:
            return sindy_product_rule(call, r, arguments, String("sindy.refine_model_vjp"), [String("x")], False)
        if rule == UNIVERSAL_FIT_RULE:
            return sindy_product_rule(call, r, arguments, String("integrate.universal_fit_vjp"), [String("y"), String("y0"), String("sigma")], False)
        if rule == UNIVERSAL_PREDICT_RULE:
            return sindy_product_rule(call, r, arguments, String("integrate.universal_predict_vjp"), [String("y0"), String("args")], False)
        if rule == SINDY_SLOPE_RULE:
            return sindy_slope_rule(call, r, arguments)
        if rule == SINDY_HELD_RULE:
            var at = call.array("coef")
            if call.output != 0 or at < 0:
                return False
            if r.wants(at):
                var g = r.gradient()
                r.give(at, r.backward.reshape(g, call.in_shapes[at].dims()))
            return True
        return sindy_simulate_rule(call, r, arguments)


def rule_rows_sindy(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the identification's rules to one question of the rule door (module note)."""
    return rule_rows_of[SindyRules](operation, ask, made)
