# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF integrate.solve_ivp's y FOR ONE LARGE STATE, and of integrate.forward_sensitivity's y and dy in that form, inside a recorded
program (lanes S11 and S11a, 2027-01-01): ONE call of integrate.solve_ivp_vjp with the node's own arguments and the gradient that reached its answer
(dae/rules_dae.mojo's form). The product integrates forward again and then the continuous adjoint (stiff/adjoint.mojo); the rule keeps the
tensors the call was given and nothing of its steps.

WHICH CALLS: those that only a spread integration answers (optimize/stiff_call.mojo `stiff_named`), and a sparse jac_sparsity; of
forward_sensitivity a dense one too, which has that form alone. solve_ivp with a dense jac_sparsity keeps the rule of its method.

IN WHAT: y0, args, and the numbers that linear and mass store, as tensors (a dense matrix, or the data of a sparse one), which the product answers
where one of them asks (matrix_gradients). M and jac_sparsity do not change the answer beyond the tolerance: constants, as the times are.

THE DERIVATIVES. The gradient in dy is the product's grad_dy beside a grad_y of zeros. y alone needs no derivative beside it where the times are
given; without t_eval its columns are the joined integration's own steps, which the product takes again only with the derivatives in it.

adjoint='discrete' has no rule here: no step of these integrations is kept to be replayed.

CARE: `stiff_rule_asked` is seven member reads, once per node, output and set of shapes of a solve_ivp that names one of these words (the
caller's substring test). State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from core.native_json_value import JSON_OBJECT, JsonDoc, json_kind, json_member
from optimize.rule_arguments import rule_absent, rule_handed, rule_named_only, rule_text_is

comptime _NOT_FINITE = "the solve did not reach every time with finite states, and has no derivative there"
comptime _Y = 1  # the place of y among solve_ivp's answers and forward_sensitivity's
comptime _DY = 2  # and of dy among the latter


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


def _stored_at(call: RuleCall, name: String) -> Int:
    """The node's input that holds matrix argument `name`'s numbers: the dense array, or a sparse one's data. -1: it is no tensor."""
    var at = call.array(name)
    return at if at >= 0 else call.array(name + ".data")


def _with_parts(names: List[String], matrices: List[String]) -> List[String]:
    """The array arguments a rule reads: `names`, and the matrices whole or by the three arrays of a sparse one (autograd/function_node.mojo)."""
    var found = names.copy()
    for k in range(len(matrices)):  # small-loop(the matrix arguments: at most four)
        found.append(matrices[k].copy())
        found.append(matrices[k] + ".data")
        found.append(matrices[k] + ".indices")
        found.append(matrices[k] + ".indptr")
    return found^


def _product(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, left: List[String], slopes: Int) raises -> Bool:
    """The one call, the gradient of the node's answer in it. `slopes`: how many derivatives stand beside the state in it (0: none), and the
    node's answer is y, or dy where it is output _DY."""
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var linear_at = _stored_at(call, String("linear"))
    var mass_at = _stored_at(call, String("mass"))
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    if not rule_handed(call, r, doc, root, left, List[String](), False, kept, members, True):
        return False
    var stored = r.wants(linear_at) or r.wants(mass_at)
    if stored:
        members += "\"matrix_gradients\": true, "
    var given = r.gradient()
    ref p = r.backward
    var of_slopes = call.name == "integrate.forward_sensitivity" and call.output == _DY
    if slopes > 0:
        # the other of the two answers has the gradient 0
        var dims = call.out_shape.dims()
        var axis = len(dims) - 2 if of_slopes else len(dims) - 1
        if of_slopes:
            _ = dims.pop(axis)
        else:
            dims.insert(axis, slopes)
        var none = p.full(dims, Float32(0))
        members += rule_mark(String("grad_dy"), len(kept)) + ", "
        kept.append(given if of_slopes else none)
        given = none if of_slopes else given
    members += rule_mark(String("grad_y"), len(kept))
    kept.append(given)
    var y0_bar = p.call(String("integrate.solve_ivp_vjp"), kept, members, call.in_shapes[y0_at].dims())
    var args_bar = -1
    if r.wants(args_at):
        args_bar = p.reshape(p.output(y0_bar, 1, [call.in_shapes[args_at].count()]), call.in_shapes[args_at].dims())
    var linear_bar = -1
    if r.wants(linear_at):
        linear_bar = p.reshape(p.output(y0_bar, 2, [call.in_shapes[linear_at].count()]), call.in_shapes[linear_at].dims())
    var mass_bar = -1
    if r.wants(mass_at):
        mass_bar = p.reshape(p.output(y0_bar, 3, [call.in_shapes[mass_at].count()]), call.in_shapes[mass_at].dims())
    r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    if linear_bar >= 0:
        r.give(linear_at, linear_bar)
    if mass_bar >= 0:
        r.give(mass_at, mass_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _asks_nothing(call: RuleCall, r: RuleBuild) -> Bool:
    """Whether no argument the product answers for asks a gradient (a time alone may: refused by its name)."""
    return not (r.wants(call.array("y0")) or r.wants(call.array("args")) or r.wants(_stored_at(call, String("linear")))
                or r.wants(_stored_at(call, String("mass"))))


def _reached(call: RuleCall) -> Bool:
    """Whether the answer has every time of t_eval: a solve that ended before the last has no gradient."""
    var times = call.array("t_eval")
    return times < 0 or call.out_shape.d[call.out_shape.ndim - 1] == call.in_shapes[times].count()


def stiff_ivp_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """solve_ivp's programs. False: none for these arguments."""
    var allowed = _with_parts(["t_span", "y0", "t_eval", "args"], ["linear", "mass", "M", "jac_sparsity"])
    if call.output != _Y or call.array("y0") < 0 or not rule_named_only(call, allowed) or rule_text_is(doc, root, "adjoint", "discrete"):
        return False
    if _asks_nothing(call, r):
        return True
    if not _reached(call):
        return False
    var left: List[String] = ["events", "terminal", "direction", "dense_output", "adjoint", "vectorized", "lband", "uband", "min_step", "jac",
                              "reset", "event_times", "dtype"]  # (the last three: the forward has refused what is not their default)
    return _product(call, r, doc, root, left, 0)


def stiff_slopes_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """forward_sensitivity's, of its form for large states."""
    var allowed = _with_parts(["t_span", "y0", "t_eval", "args"], ["linear", "jac_sparsity"])
    var y0_at = call.array("y0")
    if (call.output != _Y and call.output != _DY) or y0_at < 0 or not rule_named_only(call, allowed):
        return False
    if _asks_nothing(call, r):
        return True
    if not _reached(call):
        return False
    var left: List[String] = ["events", "terminal", "direction", "reset", "event_times"]
    if call.output == _Y and call.array("t_eval") >= 0:  # (module note THE DERIVATIVES)
        left.append("wrt")
        return _product(call, r, doc, root, left, 0)
    ref start = call.in_shapes[y0_at]
    var args_at = call.array("args")
    var slopes = 0 if rule_text_is(doc, root, "wrt", "args") else start.d[start.ndim - 1]
    if args_at >= 0 and not rule_text_is(doc, root, "wrt", "y0"):
        slopes += call.in_shapes[args_at].count()
    return _product(call, r, doc, root, left, slopes)
