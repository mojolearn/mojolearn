# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF integrate.solve_ivp's y FOR ONE LARGE STATE inside a recorded program (lane S11, 2027-01-01), in y0 and args: ONE call of
integrate.solve_ivp_vjp with the node's own arguments and the gradient that reached y (dae/rules_dae.mojo's form). The product integrates
forward again and then the continuous adjoint (stiff/adjoint.mojo); the rule keeps the tensors the call was given and nothing of its steps.

WHICH CALLS: those that only a spread integration answers (optimize/stiff_call.mojo `stiff_named`), and a sparse jac_sparsity. A dense
jac_sparsity that solve_ivp takes there by its size keeps the rule of its method, which asks for no matrix the program does not make.

linear, mass, M and jac_sparsity are constants here: a stored number that asks for a gradient is refused (rule_handed), as the times are.

CARE: `stiff_rule_asked` is seven member reads, once per node, output and set of shapes of a solve_ivp that names one of these words (the
caller's substring test). State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from core.native_json_value import JSON_OBJECT, JsonDoc, json_kind, json_member
from optimize.rule_arguments import rule_absent, rule_handed, rule_named_only, rule_text_is

comptime _NOT_FINITE = "the solve did not reach every time with finite states, and has no derivative there"
comptime _Y = 1  # the place of y among solve_ivp's answers


def stiff_rule_words(arguments: String) -> Bool:
    """Whether the arguments' text may name one of a spread integration's words: a substring test, no parse."""
    return (arguments.find("\"linear") >= 0 or arguments.find("\"mass\"") >= 0 or arguments.find("\"fun_implicit\"") >= 0
            or arguments.find("\"preconditioner\"") >= 0 or arguments.find("\"M\"") >= 0 or arguments.find("\"@sparse\"") >= 0
            or arguments.find("\"ARK324L2SA\"") >= 0 or arguments.find("\"ExponentialEuler\"") >= 0 or arguments.find("\"ETDRK4\"") >= 0)


def stiff_rule_asked(doc: JsonDoc, root: Int) raises -> Bool:
    """Whether the call is one of the module note's."""
    var words: List[String] = ["linear", "mass", "M", "fun_implicit", "linear_solver", "preconditioner"]
    for k in range(len(words)):  # small-loop(the six words)
        if not rule_absent(doc, root, words[k]):
            return True
    var methods: List[String] = ["ARK324L2SA", "ExponentialEuler", "ETDRK4"]
    for k in range(len(methods)):  # small-loop(the three methods)
        if rule_text_is(doc, root, "method", methods[k]):
            return True
    var places = json_member(doc, root, "jac_sparsity")
    return places >= 0 and json_kind(doc, places) == JSON_OBJECT and json_member(doc, places, "@sparse") >= 0


def stiff_ivp_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """The rule's programs. False: none for these arguments."""
    var allowed: List[String] = ["t_span", "y0", "t_eval", "args", "linear", "mass", "M", "jac_sparsity"]
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    if call.output != _Y or y0_at < 0 or not rule_named_only(call, allowed):
        return False
    if not (r.wants(y0_at) or r.wants(args_at)):
        return True  # (a time alone asks for a gradient: refused by its name)
    var times = call.array("t_eval")
    var dims = call.out_shape.dims()
    if times >= 0 and dims[len(dims) - 1] != call.in_shapes[times].count():
        return False  # (the solve ended before the last time)
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    var left: List[String] = ["events", "terminal", "direction", "dense_output", "adjoint", "vectorized", "lband", "uband", "min_step", "jac"]
    if not rule_handed(call, r, doc, root, left, List[String](), False, kept, members):
        return False
    var given = r.gradient()
    members += rule_mark(String("grad_y"), len(kept))
    kept.append(given)
    var y0_dims = call.in_shapes[y0_at].dims()
    var args_bar = -1
    ref p = r.backward
    var y0_bar = p.call(String("integrate.solve_ivp_vjp"), kept, members, y0_dims)
    if r.wants(args_at):
        args_bar = p.reshape(p.output(y0_bar, 1, [call.in_shapes[args_at].count()]), call.in_shapes[args_at].dims())
    r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True
