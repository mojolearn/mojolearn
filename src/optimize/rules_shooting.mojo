# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF integrate.multiple_shooting (22874), of `args` and of `states`, by the implicit function theorem at the fit. There the cost's
gradient F(x, y, sigma) = J' r is 0 in every unknown that is free, r = (model(x) - y) / sigma and J its derivative, both with the errors in
them; so, H the cost's own second derivative, dx = H^-1 (J' dy / sigma + 2 J' (r dsigma / sigma)) and a gradient g in x gives

    v = H^-1 g,        y: (J v) / sigma,        sigma: 2 r (J v) / sigma        over the observations' rows.

AN UNKNOWN THAT IS HELD: a number of args on its bound (the active set, as least_squares' rule finds it: optimize/rules_solvers.mojo, module
note BOUNDS), and the first state where it is given (fit_y0=False). It is no unknown of the theorem: H is taken on the free ones, v is 0 there,
and what it is held at, the bound or y0, has the gradient g - H v, in its place: what g gives it itself, and what the free ones do as it
moves. So the question is always asked with the first state among the unknowns.

H AND J ARE NEVER MADE. The function itself is asked once at the fitted numbers (max_nfev=1) with hess_rhs the gradient g and hess_held the unknowns that
are held: it answers J v, H v and r by one integration of the segments and their second sensitivities, and eliminates the segments by pairs
(optimize/shooting_hessian.mojo), so the words and the work of a backward grow as the segments do. An observation that was not made has a row of zeros, and no
gradient.

WITH 'constraint' the joined segments are one trajectory, so the unknowns are args and the first state, and the question is asked of one segment.
The other states move with those as the closed gaps say: C dx = 0 for the gaps' rows C = [C_f | C_s] of the segments' Jacobian, a second
question, so what g gives them goes to the first ones as -C_f' C_s'^-1 g_s.

SEVERAL TRAJECTORIES: the unknowns are args, the trajectories' first states, then the other starts (shooting_cells.mojo), so what is said of the
first state holds of all of them side by side, and C stays square. WHAT IS OBSERVED through a program stands in H, J and r as the function answers
them; the observations' rows are then as many as the numbers it answers.

NOT SERVED: t and the segments' times. CARE: once per node, output and set of shapes; of a fit with bounds the gradient and the lengths of J's columns, which
say what a bound holds, are asked first, without second derivatives (return_grad=True), and once more by the guard, which refuses an active set that is not
certain. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_LE, RuleBuild, RuleCall, RuleProgram, rule_mark
from core.native_json_value import JsonDoc, json_count
from core.verify_c import verify_c_function_describe, verify_c_function_find
from optimize.rule_arguments import rule_absent, rule_handed, rule_line, rule_numbers, rule_opened, rule_truth
from optimize.rules_solvers import DEGENERATE, _Box, _DEGENERATE_WORDS, _Cost, _box_flag, _on_bound, _output_named
from optimize.sensitivity_program import SENSITIVITY_MOST

comptime SHOOTING_RULE = 22874

comptime _NAME = "integrate.multiple_shooting"
comptime _UNMET = "the fit did not converge, and its gradient is that of the solution: raise max_nfev, or start nearer"
comptime _FAILED = ("the second derivative of the cost at the fit is singular, or the integration there is not finite: the observations do not "
                    "determine every number that was fitted")


def _solved(mut p: RuleProgram, a: Int, b: Int, size: Int) raises -> Int:
    return p.call(String("linalg.solve"), [a, b], rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1), [size, 1])


def _count(call: RuleCall, doc: JsonDoc, root: Int, name: String) raises -> Int:
    """How many numbers argument `name` holds, a tensor or written into the arguments; -1 where it is neither."""
    var at = call.array(name)
    if at >= 0:
        return call.in_shapes[at].count()
    var numbers = List[Float64]()
    return len(numbers) if rule_numbers(doc, root, name, numbers) else -1


struct _Side(Movable):
    """One side of the bounds: a tensor of the call (`at`), or the numbers it was written with."""

    var given: Bool
    var at: Int
    var numbers: List[Float64]

    def __init__(out self, call: RuleCall, doc: JsonDoc, root: Int, name: String, count: Int, mut fits: Bool) raises:
        """`fits` falls to False where the side is neither, or holds another count than args."""
        self.given = not rule_absent(doc, root, name)
        self.at = call.array(name)
        self.numbers = List[Float64]()
        if not self.given:
            self.at = -1
            return
        if self.at >= 0:
            fits = fits and call.in_shapes[self.at].count() == count
        elif not rule_numbers(doc, root, name, self.numbers) or len(self.numbers) != count:
            fits = False

    def line(self, mut p: RuleProgram, tensor: Int) raises -> Int:
        """Its numbers as a line of `p`'s values, `tensor` the value of its tensor there; -1: no such side."""
        if not self.given:
            return -1
        return p.line(tensor) if self.at >= 0 else rule_line(p, self.numbers)


def _judged(mut p: RuleProgram, asked: Int, function: Int, fitted: Int, low: Int, high: Int, rows: Int, size: Int, numbers: Int,
            mut cost: _Cost) raises -> _Box:
    """Which bound holds each of args (`_on_bound`), from the question's residuals, gradient and lengths of the Jacobian's columns at the fit: the three
    numbers optimize/rules_solvers.mojo `_fit_cost` makes of a Jacobian, which is not asked for here."""
    var gradient = p.output(asked, _output_named(function, String("grad")), [size])
    var lengths = p.output(asked, _output_named(function, String("jac_norms")), [size])
    var residuals = p.output(asked, _output_named(function, String("fun")), [rows])
    var own = p.narrow(lengths, 0, 0, numbers)
    var squares = p.mul(residuals, residuals)
    var total = p.sum(squares, [0])
    var most = p.mul(own, p.sqrt(total))
    cost.gradient = p.narrow(gradient, 0, 0, numbers)
    cost.curve = p.mul(own, own)
    cost.floor = p.scale(most, DEGENERATE)
    return _on_bound(p, fitted, low, high, cost, True)


def shooting_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The backward's program (module note). False: none for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    var y_at = call.array("y")
    var start_at = call.array("y0")
    if root < 0 or y_at < 0 or call.in_shapes[y_at].ndim < 2 or call.in_shapes[y_at].ndim > 3:
        return False
    var function = verify_c_function_find(String(_NAME))
    var of_args = _output_named(function, String("args"))
    var of_states = _output_named(function, String("states"))
    if call.output != of_args and call.output != of_states:
        return False
    var y_dims = call.in_shapes[y_at].dims()
    var axis = len(y_dims) - 2  # (1 where y0 has an axis of trajectories: the segments' axis of states)
    var B = y_dims[0] if axis == 1 else 1
    var q = y_dims[axis]
    var m = y_dims[axis + 1]
    var n = q
    if not rule_absent(doc, root, "observe"):
        n = _count(call, doc, root, String("y0")) // B
        if n < 1:
            return False
    var fits_y0 = rule_absent(doc, root, "fit_y0") or rule_truth(doc, root, "fit_y0")
    if r.wants(call.array("t")) or r.wants(call.array("segment_times")):
        return False
    if r.wants(call.array("hess_rhs")) or r.wants(call.array("hess_held")):  # (of the system beside the fit, whose answers have no rule)
        return False
    var numbers = 0 if rule_absent(doc, root, "args") else _count(call, doc, root, String("args"))
    if numbers < 0 or (numbers == 0 and call.output == of_args):
        return False
    var fits = True
    var lower = _Side(call, doc, root, String("args_lower"), numbers, fits)
    var upper = _Side(call, doc, root, String("args_upper"), numbers, fits)
    if not fits:
        return False
    var bounded = (lower.given or upper.given) and numbers > 0
    var s_at = call.array("sigma")
    if s_at >= 0 and call.in_shapes[s_at].ndim > 1 and call.in_shapes[s_at].ndim != len(y_dims):
        return False
    var of_bounds = r.wants(lower.at) or r.wants(upper.at)
    var of_start = not fits_y0 and r.wants(start_at)
    if not (r.wants(y_at) or r.wants(s_at) or of_bounds or of_start):
        return True
    # the segments, as the entry cuts them (optimize/shooting_entry.mojo `_cut`)
    var K = min(8, m - 1)
    if not rule_absent(doc, root, "segment_times"):
        K = 1 + _count(call, doc, root, String("segment_times"))
    elif call.at("n_segments") >= 0:
        K = call.whole("n_segments", 1)
    if K < 1:
        return False
    var wide = n * (1 + n + numbers)
    if max(wide, q * (1 + n + numbers)) * (1 + wide + numbers) > SENSITIVITY_MOST:
        return False
    var constrained = call.text("continuity", "penalty") == "constraint" and K > 1
    # FORWARD: what the question is asked with, and the two answers
    var kept = List[Int]()
    var members = String("")
    var left: List[String] = [String("args"), String("states0"), String("y0"), String("fit_y0"), String("n_segments"), String("segment_times"),
                              String("continuity"), String("max_nfev"), String("hessian"), String("constraint_tol"), String("return_jac"),
                              String("args_lower"), String("args_upper"), String("return_grad"), String("hess_rhs"), String("hess_held")]
    if not rule_handed(call, r, doc, root, left, List[String](), False, kept, members):
        return False
    var mine = r.keep_answer()
    var firsts = B * n       # the numbers of the first states, of the other starts, and of the observations
    var others = (K - 1) * firsts
    var data = B * q * m
    var states_dims: List[Int] = [K, n]
    var start_dims: List[Int] = [n]
    if axis == 1:
        states_dims.insert(0, B)
        start_dims.insert(0, B)
    var args_dims: List[Int] = [numbers]
    var fitted = -1
    if numbers > 0:
        fitted = mine if call.output == of_args else r.keep_output(of_args, args_dims)
    var states = mine if call.output == of_states else r.keep_output(of_states, states_dims)
    var tensors = len(kept)  # (the call's own among `kept`: behind them args, where there is one, and y0)
    if numbers > 0:
        members += rule_mark(String("args"), len(kept)) + ", "
        kept.append(fitted)
    var first_place = len(kept)
    members += rule_mark(String("y0"), first_place)
    kept.append(states)  # (a place until the backward's first operation makes y0)
    members += String(", \"fit_y0\": true, \"max_nfev\": 1")
    var whole_args = kept.copy()  # of the question about all the segments
    var states_place = len(whole_args)
    whole_args.append(states)
    var cuts = rule_mark(String("states0"), states_place) + ", "
    if rule_absent(doc, root, "segment_times"):
        cuts += String("\"n_segments\": ") + String(K) + ", "
    else:
        var rest_of = List[String]()
        for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
            if doc.names[root][k] != "segment_times":
                rest_of.append(doc.names[root][k].copy())
        if not rule_handed(call, r, doc, root, rest_of, List[String](), False, whole_args, cuts):
            return False
    var sigma = r.keep_input(s_at) if s_at >= 0 else -1
    var errors = List[Float64]()  # (errors written into the arguments as numbers)
    if s_at < 0 and not rule_absent(doc, root, "sigma"):
        if not rule_numbers(doc, root, String("sigma"), errors) or (len(errors) != 1 and len(errors) != q):
            return False
    var low_tensor = r.keep_input(lower.at) if lower.at >= 0 else -1
    var high_tensor = r.keep_input(upper.at) if upper.at >= 0 else -1
    var g = r.gradient()
    r.failed = String(_FAILED)
    ref p = r.backward
    # the questions: everything as the call gave it, at the fitted numbers
    var size = numbers + firsts + (0 if constrained else others)
    var rows = data + (0 if constrained else others)
    var main_members = (String("\"n_segments\": 1, ") if constrained else cuts.copy()) + members
    var judge_members = main_members + String(", \"return_grad\": true")
    var states_line = p.narrow(states, axis, 0, 1)
    var first = p.reshape(states_line, start_dims)
    kept[first_place] = first
    whole_args[first_place] = first
    var asked_dims = states_dims.copy()  # (the states' shape: a fit without args answers none, and they come first)
    if constrained:
        asked_dims[axis] = 1
    if numbers > 0:
        asked_dims = args_dims.copy()
    var tensors_asked = kept.copy() if constrained else whole_args.copy()
    # g in the unknowns
    var given = -1
    if call.output == of_args:
        var column = p.reshape(g, [numbers, 1])
        given = p.fit(column, 0, size)
    else:
        var line = -1
        if B == 1 or K == 1:
            line = p.reshape(g, [firsts + others, 1])
        else:  # (the trajectories' first starts, then the others)
            var table = p.reshape(g, [B, K, n])
            var ahead = p.narrow(table, 1, 0, 1)
            var after = p.narrow(table, 1, 1, K - 1)
            var parts: List[Int] = [p.reshape(ahead, [firsts, 1]), p.reshape(after, [others, 1])]
            line = p.join(parts, 0)
        if not constrained:
            given = p.pad(line, 0, numbers, 0)
        else:
            var second_dims = args_dims.copy() if numbers > 0 else states_dims.copy()
            var second = p.call(String(_NAME), whole_args, cuts + members + String(", \"return_jac\": true"), second_dims)
            var every = numbers + firsts + others
            var whole = p.output(second, _output_named(function, String("jac")), [data + others, every])
            var gap_rows = p.narrow(whole, 0, data, others)
            var turned = p.transpose(gap_rows)
            var behind = p.narrow(line, 0, firsts, others)
            var of_others = p.narrow(turned, 0, size, others)
            var through = _solved(p, of_others, behind, others)
            var of_first = p.narrow(turned, 0, 0, size)
            var moved = p.matmul(of_first, through)
            var back = p.scale(moved, Float32(-1))
            var own = p.narrow(line, 0, 0, firsts)
            var placed = p.pad(own, 0, numbers, 0)
            given = p.add(back, placed)
    given = p.reshape(given, [size])
    # the unknowns that are held
    var box = _Box()
    main_members += ", " + rule_mark(String("hess_rhs"), len(tensors_asked))
    if bounded or not fits_y0:
        var parts = List[Int]()
        if bounded:
            var low = lower.line(p, low_tensor)
            var high = upper.line(p, high_tensor)
            var cost = _Cost()
            var judge = p.call(String(_NAME), tensors_asked, judge_members, asked_dims)
            box = _judged(p, judge, function, fitted, low, high, rows, size, numbers, cost)
            parts.append(box.on)
        elif numbers > 0:
            parts.append(p.full([numbers], Float32(0)))
        parts.append(p.full([firsts], Float32(0) if fits_y0 else Float32(1)))
        if size > numbers + firsts:
            parts.append(p.full([size - numbers - firsts], Float32(0)))
        var on = p.join(parts, 0)
        tensors_asked.append(given)
        main_members += ", " + rule_mark(String("hess_held"), len(tensors_asked))
        tensors_asked.append(on)
    else:
        tensors_asked.append(given)
    var asked = p.call(String(_NAME), tensors_asked, main_members, asked_dims)
    var product = p.output(asked, _output_named(function, String("jac_product")), [rows])
    var along = p.reshape(p.narrow(product, 0, 0, data), y_dims)
    if len(errors) > 0:
        var errors_line = rule_line(p, errors)
        along = p.div(along, p.reshape(errors_line, [len(errors), 1]))
    elif sigma >= 0 and p.rank(sigma) < 2:  # (one error, or one a component)
        along = p.div(along, p.reshape(sigma, [call.in_shapes[s_at].count(), 1]))
    elif sigma >= 0:
        along = p.div(along, sigma)
    if r.wants(s_at):
        var residuals = p.output(asked, _output_named(function, String("fun")), [rows])
        var table = p.reshape(p.narrow(residuals, 0, 0, data), y_dims)
        var each = p.mul(table, along)
        var of_sigma = p.scale(each, Float32(2))
        if call.in_shapes[s_at].ndim == 1:  # (one a component: its row's sum, over the trajectories)
            var over: List[Int] = [axis + 1]
            if axis == 1:
                over.insert(0, 0)
            var sums = p.sum(of_sigma, over)
            of_sigma = p.reshape(sums, [q])
        r.give(s_at, of_sigma)
    if of_bounds or of_start:
        var pushed = p.output(asked, _output_named(function, String("hess_product")), [size])
        var held = p.sub(given, pushed)
        if of_start:
            var of_y0 = p.narrow(held, 0, numbers, firsts)
            r.give(start_at, p.reshape(of_y0, start_dims))
        if of_bounds:
            var bars = p.narrow(held, 0, 0, numbers)
            if box.low >= 0 and r.wants(lower.at):
                r.give(lower.at, p.mul(bars, box.low))
            if box.high >= 0 and r.wants(upper.at):
                r.give(upper.at, p.mul(bars, box.high))
    r.give(y_at, along)
    # the guard: the solve that made the answer converged, and with bounds it is certain which of them hold a number
    ref c = r.guard
    var status = c.values(c.output(r.n, _output_named(function, String("status")), List[Int]()), True)
    var flag = c.compare(RULE_LE, status, c.number(status, Float32(0)))
    if not bounded:
        r.refuse_if(flag, String(_UNMET))
        return True
    var again = List[Int]()  # the question's tensors among the guard's own values
    var guard_states = r.n if call.output == of_states else c.output(r.n, of_states, states_dims)
    var guard_fitted = r.n if call.output == of_args else c.output(r.n, of_args, args_dims)
    var guard_line = c.narrow(guard_states, axis, 0, 1)
    var guard_first = c.reshape(guard_line, start_dims)
    for k in range(first_place + 1 if constrained else len(whole_args)):  # small-loop(the question's tensors)
        if k == first_place:
            again.append(guard_first)
        elif k == tensors:
            again.append(guard_fitted)
        elif k == states_place:
            again.append(guard_states)
        else:  # (a tensor of the call: the backward's input, which the forward answered of the node's own)
            again.append(r.forward.p.outs[r.saved[whole_args[k]]])
    var guard_asked = c.call(String(_NAME), again, judge_members, args_dims)
    var guard_cost = _Cost()
    var guard_low = lower.line(c, lower.at)
    var guard_high = upper.line(c, upper.at)
    var guard_box = _judged(c, guard_asked, function, guard_fitted, guard_low, guard_high, rows, size, numbers, guard_cost)
    var loose = _box_flag(c, guard_box, guard_cost.gradient, guard_cost.floor, of_bounds)
    var flag_line = c.reshape(flag, [1])
    r.refuse_if(c.add(flag_line, loose), String(_UNMET) + "; or " + String(_DEGENERATE_WORDS))
    return True


def shooting_constants(call: RuleCall) -> List[String]:
    """Where a fit started is no part of its answer."""
    var names: List[String] = [String("args"), String("states0")]
    if call.truth("fit_y0", True):
        names.append(String("y0"))
    return names^


def shooting_words() -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves y, sigma, a given y0 (fit_y0=False) and the bounds, of args and of states, "
                  + "where the second derivatives of the segments are at most 16384 values (hessian=True's limit)")
