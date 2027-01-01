# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF integrate.forward_sensitivity (22872), in y0 and args: of `y` and of `dy`, so a loss may hold second derivatives of a solution. The
function solves ONE equation, that of z = [y | S] (optimize/sensitivity_program.mojo), whose program is at hand; its gradient is the continuous adjoint
of that equation, by the sweep integrate.solve_ivp's own rule makes (optimize/rules_adjoint_ivp.mojo `_back_over`): one backward integration between two
answered times, with the forward's method and tolerances. z at a time is y's column and dy's, both answers of the call. S(t0) is constant, so the part of
the adjoint that reaches it is dropped.

NOT SERVED: a call without t_eval; t_span and t_eval, which are read as they stand. CARE: once per node, output and set of shapes. State: none. Unsafe
memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from core.native_json_value import JsonDoc
from core.verify_c import verify_c_function_find
from optimize.program_slopes import program_loaded, program_words
from optimize.rule_arguments import rule_opened, rule_program_of
from optimize.rules_adjoint_ivp import _STOPPED_WORDS, _augmented_form, _back_over, _backward_members, _carried, _plain_options
from optimize.rules_solvers import _Asks, _made, _output_named
from optimize.sensitivity_program import sensitivity_record

comptime SENSITIVITY_RULE = 22872


def sensitivity_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The backward's program (module note). False: none for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    if root < 0:
        return False
    var program = rule_program_of(doc, root, String("fun"))
    var start_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    var times_at = call.array("t_eval")
    var method = String("")
    var options = String("")
    if (program.byte_length() == 0 or call.output < 1 or call.output > 2 or start_at < 0 or span_at < 0 or times_at < 0
            or not _plain_options(doc, root, method, options)):
        return False
    if r.wants(span_at) or r.wants(times_at):
        return False
    var of_args = r.wants(args_at)
    if not (r.wants(start_at) or of_args):
        return True
    var n = call.in_shapes[start_at].count()
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    var points = call.out_shape.d[call.out_shape.ndim - 1]
    if call.in_shapes[times_at].count() != points or points < 1:
        return False
    var wrt = call.text("wrt", "")
    var of_y0 = wrt != "args"
    var of_numbers = wrt != "y0" and k > 0
    var columns = (n if of_y0 else 0) + (k if of_numbers else 0)
    var wide = n * (1 + columns)
    var joined = program_words(sensitivity_record(program_loaded(program), n, k, of_y0, of_numbers, String("mojolearn.") + call.name))
    # FORWARD: the two answers, the times and args
    var own = r.keep_answer()
    var other: List[Int] = [n, points]
    if call.output == 1:
        other = [n, columns, points]
    var beside = r.keep_output(3 - call.output, other)
    var times_kept = r.keep_input(times_at)
    var span_kept = r.keep_input(span_at)
    var args_kept = r.keep_input(args_at) if args_at >= 0 else -1
    var g = r.gradient()
    r.failed = String(_STOPPED_WORDS)
    var carried = _carried(k, of_args)
    var members = _backward_members(_made(_augmented_form(k, carried, True), joined), method, options, k)
    ref p = r.backward
    var rest = wide - n
    var y = p.reshape(own if call.output == 1 else beside, [n, points])
    var dy = p.reshape(beside if call.output == 1 else own, [rest, points])
    var states = p.transpose(p.join([y, dy], 0))  # (points, N)
    var seed = p.reshape(g, [n if call.output == 1 else rest, points])
    var none = p.full([rest if call.output == 1 else n, points], Float32(0))
    var parts: List[Int] = [seed, none]
    if call.output == 2:
        parts = [none, seed]
    var seeds = p.transpose(p.join(parts, 0))
    var times = p.line(times_kept)
    var t_first = p.narrow(p.line(span_kept), 0, 0, 1)
    var theta = p.line(args_kept) if k > 0 else -1
    var q = -1
    var slopes = List[Int]()
    var y_at = _output_named(verify_c_function_find(String("integrate.solve_ivp")), String("y"))
    var a = _back_over(p, members, String(""), _Asks(), states, seeds, times, t_first, theta, wide, carried, points, True, y_at, q, slopes)
    var to_start = p.reshape(p.narrow(a, 0, 0, n), call.in_shapes[start_at].dims())
    var to_args = p.reshape(q, call.in_shapes[args_at].dims()) if of_args and k > 0 else -1
    r.give(start_at, to_start)
    if to_args >= 0:
        r.give(args_at, to_args)
    r.refuse_answer(False, String("the integration did not reach every time of t_eval, or a value is not finite"))
    return True


def sensitivity_words() -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves y0 and args, of y and of dy at the times of t_eval, with rtol, atol and max_step given as numbers; "
                  + "the events' fields have none")
