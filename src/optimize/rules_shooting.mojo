# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF integrate.multiple_shooting (22874), of `args` and of `states`, in the observations y and in their errors sigma: the implicit
function theorem at the fit. There the cost's gradient F(x, y, sigma) = J' r is 0, r = (model(x) - y) / sigma and J its derivative, both with the
errors in them; so dx = H^-1 (J' dy / sigma + 2 J' (r dsigma / sigma)) with H the cost's own second derivative, and a gradient g in x gives

    v = H^-1 g,        y: (J v) / sigma,        sigma: 2 r (J v) / sigma        over the observations' rows.

H, J and r are answers of the function itself, asked once at the fitted numbers (max_nfev=1, hessian=True): one integration of the segments and
their second sensitivities. An observation that was not made has a row of zeros, and no gradient.

WITH 'constraint' the joined segments are one trajectory, so the unknowns that are free are args and the first state, and the question is asked
of one segment. The other states move with those as the closed gaps say: C dx = 0 for the gaps' rows C = [C_f | C_s] of the segments'
Jacobian, a second question, so what g gives them goes to the free ones as -C_f' C_s'^-1 g_s.

NOT SERVED: a fit with bounds, which may hold a number; sigma of another shape than y's; y0 where it is given (fit_y0=False); t and the
segments' times; a fit without args. CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_LE, RuleBuild, RuleCall, RuleProgram, rule_mark
from core.native_json_value import JsonDoc
from core.verify_c import verify_c_function_describe, verify_c_function_find
from optimize.rule_arguments import rule_absent, rule_handed, rule_line, rule_numbers, rule_opened, rule_truth
from optimize.rules_solvers import _output_named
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


def shooting_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The backward's program (module note). False: none for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    var y_at = call.array("y")
    var start_at = call.array("y0")
    if root < 0 or y_at < 0 or call.in_shapes[y_at].ndim != 2 or rule_absent(doc, root, "args"):
        return False
    if not rule_absent(doc, root, "args_lower") or not rule_absent(doc, root, "args_upper"):
        return False
    var function = verify_c_function_find(String(_NAME))
    var of_args = _output_named(function, String("args"))
    var of_states = _output_named(function, String("states"))
    if call.output != of_args and call.output != of_states:
        return False
    var n = call.in_shapes[y_at].d[0]
    var m = call.in_shapes[y_at].d[1]
    var fits_y0 = rule_absent(doc, root, "fit_y0") or rule_truth(doc, root, "fit_y0")
    if r.wants(call.array("t")) or r.wants(call.array("segment_times")) or (not fits_y0 and r.wants(start_at)):
        return False
    var s_at = call.array("sigma")
    if r.wants(s_at) and (call.in_shapes[s_at].ndim != 2 or call.in_shapes[s_at].count() != n * m):
        return False
    if not (r.wants(y_at) or r.wants(s_at)):
        return True
    # the segments, as the entry cuts them (optimize/shooting_entry.mojo `_cut`), and the numbers fitted
    var K = min(8, m - 1)
    if not rule_absent(doc, root, "segment_times"):
        K = 1 + _count(call, doc, root, String("segment_times"))
    elif call.at("n_segments") >= 0:
        K = call.whole("n_segments", 1)
    var numbers = _count(call, doc, root, String("args"))
    if numbers < 1 or K < 1:
        return False
    var wide = n * (1 + n + numbers)
    if wide * (1 + wide + numbers) > SENSITIVITY_MOST:
        return False
    var constrained = call.text("continuity", "penalty") == "constraint" and K > 1
    var skip = 0 if fits_y0 else 1
    # FORWARD: what the question is asked with, and the two answers
    var kept = List[Int]()
    var members = String("")
    var left: List[String] = [String("args"), String("states0"), String("y0"), String("fit_y0"), String("n_segments"), String("segment_times"),
                              String("continuity"), String("max_nfev"), String("hessian"), String("constraint_tol")]
    if not rule_handed(call, r, doc, root, left, List[String](), False, kept, members):
        return False
    var mine = r.keep_answer()
    var states_dims: List[Int] = [K, n]
    var args_dims: List[Int] = [numbers]
    var fitted = mine if call.output == of_args else r.keep_output(of_args, args_dims)
    var states = mine if call.output == of_states else r.keep_output(of_states, states_dims)
    var start = len(kept)  # (args there, and behind them y0: a place until the backward's first operation makes it)
    kept.append(fitted)
    kept.append(fitted)
    members += rule_mark(String("args"), start) + ", " + rule_mark(String("y0"), start + 1)
    members += String(", \"fit_y0\": ") + ("true" if fits_y0 else "false") + ", \"max_nfev\": 1"
    var whole_args = kept.copy()  # of the question about all the segments
    whole_args.append(states)
    var cuts = rule_mark(String("states0"), len(whole_args) - 1) + ", "
    if rule_absent(doc, root, "segment_times"):
        cuts += String("\"n_segments\": ") + String(K) + ", "
    else:
        var others: List[String] = [String("t"), String("y"), String("sigma"), String("fun"), String("continuity_weight"), String("method"),
                                    String("rtol"), String("atol"), String("solver"), String("tr_solver"), String("ftol"), String("xtol"),
                                    String("gtol")]
        for k in range(len(left)):  # small-loop(the arguments above)
            if left[k] != "segment_times":
                others.append(left[k].copy())
        if not rule_handed(call, r, doc, root, others, List[String](), False, whole_args, cuts):
            return False
    var sigma = r.keep_input(s_at) if s_at >= 0 else -1
    var errors = List[Float64]()  # (errors written into the arguments as numbers)
    if s_at < 0 and not rule_absent(doc, root, "sigma"):
        if not rule_numbers(doc, root, String("sigma"), errors) or (len(errors) != 1 and len(errors) != n):
            return False
    var g = r.gradient()
    r.failed = String(_FAILED)
    ref p = r.backward
    # the questions: everything as the call gave it, at the fitted numbers
    var first = p.reshape(p.narrow(states, 0, 0, 1), [n])
    kept[start + 1] = first
    whole_args[start + 1] = first
    var joined = cuts + members
    var free = numbers + (1 - skip) * n
    var every = numbers + (K - skip) * n
    var size = free if constrained else every
    var rows = n * m + (0 if constrained else (K - 1) * n)
    var asked = -1
    if constrained:
        asked = p.call(String(_NAME), kept, String("\"n_segments\": 1, \"hessian\": true, ") + members, args_dims)
    else:
        asked = p.call(String(_NAME), whole_args, String("\"hessian\": true, ") + joined, args_dims)
    var hess = p.output(asked, _output_named(function, String("hess")), [size, size])
    var jac = p.narrow(p.output(asked, _output_named(function, String("jac")), [rows, size]), 0, 0, n * m)
    var rest = p.narrow(p.output(asked, _output_named(function, String("fun")), [rows]), 0, 0, n * m)
    # g in the unknowns
    var given = -1
    if call.output == of_args:
        given = p.fit(p.reshape(g, [numbers, 1]), 0, size)
    else:
        var line = p.reshape(g, [K * n, 1])
        var fitted_states = p.narrow(line, 0, skip * n, (K - skip) * n)
        if not constrained:
            given = p.pad(fitted_states, 0, numbers, 0)
        else:
            var second = p.call(String(_NAME), whole_args, joined, args_dims)
            var whole = p.output(second, _output_named(function, String("jac")), [n * m + (K - 1) * n, every])
            var turned = p.transpose(p.narrow(whole, 0, n * m, (K - 1) * n))
            var behind = p.narrow(line, 0, n, (K - 1) * n)
            var through = _solved(p, p.narrow(turned, 0, free, (K - 1) * n), behind, (K - 1) * n)
            given = p.scale(p.matmul(p.narrow(turned, 0, 0, free), through), Float32(-1))
            if skip == 0:
                given = p.add(given, p.pad(p.narrow(line, 0, 0, n), 0, numbers, 0))
    var v = _solved(p, hess, given, size)
    var along = p.reshape(p.matmul(jac, v), [n, m])
    if len(errors) > 0:
        along = p.div(along, p.reshape(rule_line(p, errors), [len(errors), 1]))
    elif sigma >= 0 and p.rank(sigma) < 2:  # (one error, or one a component)
        along = p.div(along, p.reshape(sigma, [call.in_shapes[s_at].count(), 1]))
    elif sigma >= 0:
        along = p.div(along, sigma)
    var of_sigma = p.scale(p.mul(p.reshape(rest, [n, m]), along), Float32(2)) if r.wants(s_at) else -1
    r.give(y_at, along)
    if r.wants(s_at):
        r.give(s_at, of_sigma)
    # the guard: the solve that made the answer converged
    ref c = r.guard
    var status = c.values(c.output(r.n, _output_named(function, String("status")), List[Int]()), True)
    var flag = c.compare(RULE_LE, status, c.number(status, Float32(0)))
    r.refuse_if(flag, String(_UNMET))
    return True


def shooting_constants(call: RuleCall) -> List[String]:
    """Where a fit started is no part of its answer."""
    var names: List[String] = [String("args"), String("states0")]
    if call.truth("fit_y0", True):
        names.append(String("y0"))
    return names^


def shooting_words() -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves y, and sigma of y's shape, of args and of states, for a fit with args and without bounds, "
                  + "where the second derivatives of the segments are at most 1024 values (hessian=True's limit)")
