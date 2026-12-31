# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A LINEAR SYSTEM'S INPUT (audit w1100b, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), task T5;
beside the systems since lane w1110b, out of the module it shared with pde's steppers): lsim, dlsim and system_output are
linear in the input, so the derivative is the map's transpose, and that is THE FUNCTION ITSELF called again on the incoming
gradient G (autograd/rule_again.mojo): there is no second kernel here, and no step is unrolled.

THE SYSTEMS, of one input and one output, U of N values (signal/lti_fn.mojo):
  dlsim, system_output with a dt   y_k = D u_k + sum_(j < k) C A^(k-1-j) B u_j: y = H u with H constant along its diagonals and
             0 above, so H^T G is the system's own response to G read backwards, read backwards.
  lsim, system_output without one  the input is a line between two times (or held): the coefficient of u_j in y_k is
             c(k - j) for j >= 1, and that of u_0 is another, h(k), since no line ends there. c is the answer to an input
             of 1 at the second time alone, from there on, and h that to one at the first. With Z the response to G read
             backwards, the gradient of u_(N-1-m), m < N - 1, is Z_m + (c(m) - h(m)) G_(N-1), and that of u_0 is h . G.
The first state adds what does not depend on u. More inputs or outputs need the transposed system, and a `t` of dlsim that
is not its own steps resamples u: False. The system's own coefficients take no gradient here (refused by name).

CARE: bound once per node and set of shapes; nothing here runs per call or per element, and a call that asks no gradient
never enters this module. State: none. UNSAFE MEMORY OPERATIONS: none."""
from core.native_json_value import (
    JsonDoc, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_TRUE, json_kind, json_member, json_parse,
)
from core.json_schema_value import json_schema_value
from autograd.function_rule_kit import RuleCall, RuleBuild
from autograd.rule_again import rule_again as _again, rule_run_again as _run

#: the rule's number, in this family's hundred (signal/rules_systems.mojo SYSTEMS_FIRST is 20400)
comptime FN_RULE_SYSTEM_INPUT = 20450


def fn_system_input_find(name: String) -> Int:
    """The rule of function `name` here, -1 for none. Once per function node per session."""
    if name == "signal.lsim" or name == "signal.dlsim" or name == "signal.system_output":
        return FN_RULE_SYSTEM_INPUT
    return -1


def fn_system_input_words(name: String) -> String:
    """What the rule of `name` serves, for the refusal of what it does not. Error path only."""
    if fn_system_input_find(name) < 0:
        return String("")
    return String(". Its rule serves the input of a system of one input and one output given at the output's own times, "
                  + "three or more, and the answer yout: gradients with respect to whichever of u and U it takes")


def fn_system_input_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of the rule for this node into `r`; False: no rule for these arguments (module note)."""
    if call.complex:
        return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(call.arguments.byte_length(), 1))
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        return False
    var small = call.name == "signal.dlsim"
    var field = String("u") if small else String("U")
    var first_state = String("x0") if small else String("X0")
    var times = String("t") if small else String("T")
    var u = call.array(field)
    if u < 0 or call.output != 1 or call.in_ids[u]:
        return False  # (the outputs, `yout`; the times do not move with u, and the states have no rule)
    var steps = call.in_shapes[u].count()
    if call.out_shape.count() != steps or call.in_shapes[u].d[0] != steps or call.out_shape.d[0] != steps or steps < 3:
        return False  # (one input and one output, a value a time)
    var discrete = small
    if call.name == "signal.system_output":
        var dt = json_member(doc, root, "dt")
        if json_member(doc, dt, "@array") >= 0:
            dt = json_member(doc, dt, "@array")
        var kind = json_kind(doc, dt)
        if kind == JSON_NUMBER:
            var value = json_schema_value(doc, dt, String("Session.function"), String("dt"))
            discrete = value.number != 0.0
        elif kind == JSON_TRUE:
            discrete = True
        elif kind != JSON_NULL and kind != JSON_FALSE:
            return False  # (a step given as an array or a tensor)
    if discrete and json_kind(doc, json_member(doc, root, times)) != JSON_NULL:
        return False  # (times of its own: u is resampled)
    var again = _again(r, doc, root, [field.copy(), first_state.copy()])
    if not again.fine:
        return False
    var g_in = r.gradient()
    ref p = r.backward
    var line = p.reshape(g_in, [steps])
    var shape = call.in_shapes[u].dims()
    var answer = call.out_shape.dims()
    var names: List[String] = [field.copy()]
    var backwards = p.flip(line, [0])
    var fed = p.reshape(backwards, shape)
    var called = _run(p, call.name, again, [fed], names, String(""), [steps])
    var response = p.output(called, 1, answer)
    var z = p.reshape(response, [steps])
    if discrete:
        var ordered = p.flip(z, [0])
        var bar = p.reshape(ordered, shape)
        r.give(u, bar)
        return True
    # the answers to an input of 1 at the first time alone (h) and at the second (c, from there on)
    var one = p.full([1], Float32(1))
    var at_first = p.pad(one, 0, 0, steps - 1)
    var at_second = p.pad(one, 0, 1, steps - 2)
    var fed_first = p.reshape(at_first, shape)
    var fed_second = p.reshape(at_second, shape)
    var called_first = _run(p, call.name, again, [fed_first], names, String(""), [steps])
    var called_second = _run(p, call.name, again, [fed_second], names, String(""), [steps])
    var out_first = p.output(called_first, 1, answer)
    var out_second = p.output(called_second, 1, answer)
    var h = p.reshape(out_first, [steps])
    var c_late = p.reshape(out_second, [steps])
    var c = p.narrow(c_late, 0, 1, steps - 1)
    var h_part = p.narrow(h, 0, 0, steps - 1)
    var apart = p.sub(c, h_part)
    var last = p.narrow(line, 0, steps - 1, 1)
    var more = p.mul(apart, last)
    var z_part = p.narrow(z, 0, 0, steps - 1)
    var late = p.add(z_part, more)               # the gradients of u_(N-1) .. u_1
    var ordered = p.flip(late, [0])
    var products = p.mul(h, line)
    var start_bar = p.sum(products, [0])
    var all = p.join([start_bar, ordered], 0)
    var bar = p.reshape(all, shape)
    r.give(u, bar)
    return True
