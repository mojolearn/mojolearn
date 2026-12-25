# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF FUNCTION NODES (lane w877, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (b),
"backward meets a function node"). A table keyed by the function's public path. A rule is the vector-Jacobian product
of the function written as a PROGRAM of the session's own operations, and it is carried by the mechanism that already
differentiates a user's operation: a custom operation (autograd/nn_cbw.mojo: a forward program, a backward program,
one tape node, CbwRules). So a function node adds no tape tag, no BackwardRules implementation and no branch to any
backward entry.

HOW A RECORDING SESSION USES IT (autograd/ops_api.mojo `_function_graph`). The function runs once, as in an inference
session (the single call). When one of its inputs requires a gradient and its output holds float values, the output is
passed through ONE custom operation whose forward program answers that output unchanged (and the inputs the rule
reads, saved) and whose backward program is:
  - the function's RULE, when the table has one for these arguments (`fn_rule_programs` answers True), or
  - ONE node that REFUSES in words naming the function (OPS_FUNCTION_OUTPUT with the words of
    autograd/function_node.mojo `fn_refusal_words`). The refusal a caller meets comes earlier: the session lists such a
    tensor and asks, before a backward writes any gradient, whether the loss depends on it through a differentiable
    input (autograd/ops_api.mojo `_function_refuse`), so it is raised exactly when a backward would have needed the
    missing derivative, and never for a function whose result is used as a constant or not used at all.

THE RULES (each bound once per node and input shapes; float32, the session's width; the same operations on every
vendor and the host column, so the same bits):
  special.logsumexp(a, axis=None | an int, keepdims)        d/da = g * softmax(a) along the reduced axis (every
                                                            element for axis None); `b` and return_sign have no rule
  the elementwise functions of special, softmax and         autograd/function_rules_special.mojo, a row a function
  log_softmax
  logpdf, pdf, cdf, logcdf, sf and logsf of the             autograd/function_rules_laws.mojo, one rule and a row a law
  continuous distributions of stats
The last two are read by autograd/function_rules_expr.mojo, with arrays of any shapes that broadcast.
  linear algebra by adjoints                                autograd/function_rules_linalg.mojo
  the Fourier family and the linear filters                 autograd/function_rules_linear.mojo
  the summary statistics                                    autograd/function_rules_stats.mojo
  the solvers over a saved program (root, minimize,          autograd/function_rules_solvers.mojo (lane w883), which
  least_squares, curve_fit, solve_ivp)                      derives them: the implicit function theorem at the
                                                            solution, the sensitivity of the solver's own steps
These (lanes w882, w883) are written with autograd/function_rule_kit.mojo: they answer any visible output of their
function, only the gradients that are needed, and a GUARD where the derivative exists under a condition on the numbers.
A FAMILY LANE ADDS A RULE by adding its path to `fn_rule_find` and its programs to `fn_rule_programs`, each a call into
a module of its own; nothing else changes (the conversion list of SCIENTIFIC_COMPOSITION.md part (d), group C3). A
rule that serves only some arguments, or only the function's first output, answers False for the others: `needs` says
which inputs require a gradient, `output` which output this is.

CARE: `fn_rule_find` is a few string compares and one pass over a table's text, once per function node per session;
`fn_rule_programs` runs once per node and set of input shapes (the session keeps the bound operation). Nothing here
runs per call or per element. State: none."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from autograd.program import OpsProgram
from autograd.rankn import ShapeN
from autograd.function_node import OPS_FUNCTION_OUTPUT, FnGuard, fn_refusal_words
from autograd.function_rules_build import (
    rule_unary as _unary, rule_binary as _binary, rule_scale as _scale, rule_input as _input, rule_output as _output,
)
from autograd.function_rules_expr import (
    fn_special_rule, fn_special_programs, fn_law_rule, fn_law_programs,
)
# lane w882: the rules of linear algebra, the linear transforms and the summary statistics
from autograd.nn_cbw import _split_nodes
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rules_linalg import FN_RULE_LINALG_FIRST, fn_linalg_find, fn_linalg_rule
from autograd.function_rules_linear import FN_RULE_LINEAR_FIRST, fn_linear_find, fn_linear_rule
from autograd.function_rules_stats import FN_RULE_STATS_FIRST, FN_RULE_STATS_LAST, fn_stats_find, fn_stats_rule
# lane w883: the solvers' rules (the numbers after the statistics')
from autograd.function_rules_solvers import FN_RULE_SOLVERS, FN_RULE_SOLVERS_LAST, fn_solver_rule_find, fn_solver_rule

comptime FN_RULE_NONE = -1
comptime FN_RULE_LOGSUMEXP = 0
#: the special functions' rows from here, the distributions' from FN_RULE_LAW (lane w881)
comptime FN_RULE_SPECIAL = 1000000
comptime FN_RULE_LAW = 2000000

# the session operation codes the rules' programs hold (autograd/ops_api.mojo OPS_*; not imported: ops_api imports
# this module)
comptime _OPS_MUL = 4
comptime _OPS_RESHAPE_N = 33
comptime _OPS_SOFTMAX_N = 42


def fn_rule_find(name: String) raises -> Int:
    """The rule of function `name`, FN_RULE_NONE when the table has none. Once per function node per session."""
    if name == "special.logsumexp":
        return FN_RULE_LOGSUMEXP
    if name.startswith("special."):
        var row = fn_special_rule(name)
        if row >= 0:
            return FN_RULE_SPECIAL + row
    if name.startswith("stats."):
        var row = fn_law_rule(name)
        if row >= 0:
            return FN_RULE_LAW + row
    return _built_find(name)  # lane w882: the rules written with autograd/function_rule_kit.mojo


def _value_of(keys: List[String], name: String) -> Int:
    for k in range(len(keys)):  # small-loop(the node's named values)
        if keys[k] == name:
            return k
    return -1


def fn_rule_programs(rule: Int, name: String, arguments: String, keys: List[String], values: List[SchemaValue],
                     array_keys: List[String],
                     array_inputs: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool], needs: List[Bool],
                     output: Int, out_dtype: Int, out_shape: ShapeN, extent: Int, mut forward: OpsProgram,
                     mut backward: OpsProgram, mut saved: List[Int], mut guard: FnGuard) raises -> Bool:
    """The custom operation that carries the gradient of one function node (module note): its forward program over
    (the node's inputs in order, then the function's output), its backward program and the forward outputs it saves.
    `arguments` (lane w883): the node's arguments as their JSON text, for a rule that asks the library about the same
    saved program again; `extent` (lane w883): an extent of the call that no shape here holds and the rule's program
    is built from (autograd/function_rules_solvers.mojo `fn_solver_extent`: solve_ivp's own step count; 0 for every
    other rule); `needs`: which inputs require a gradient; `output`: which visible output of the function this one is; `out_dtype`:
    its dtype word (a complex answer is a tensor with a last axis of 2); `guard`: the rule's condition on the numbers
    (lane w882: autograd/function_rule_kit.mojo, THE GUARD), left empty by a rule without one. True: the backward is the
    function's rule. False: it is the refusal (no rule for this function, or none for these arguments). Once per node
    and set of shapes."""
    forward = OpsProgram()
    backward = OpsProgram()
    saved.clear()
    var n = len(in_shapes)
    for i in range(n):  # small-loop(the node's inputs)
        _input(forward, in_shapes[i], in_ids[i])
    _input(forward, out_shape, False)
    _output(forward, n, out_shape)
    var ruled = False
    if rule == FN_RULE_LOGSUMEXP:
        if output == 0 and out_dtype != MEMBER_C64 and out_dtype != MEMBER_C128:
            ruled = _logsumexp(keys, values, array_keys, in_shapes, in_ids, out_shape, forward, backward, saved)
    elif rule >= FN_RULE_LAW:
        ruled = fn_law_programs(name, array_keys, array_inputs, in_shapes, in_ids, needs, out_shape, forward, backward, saved)
    elif rule >= FN_RULE_SPECIAL:
        ruled = fn_special_programs(name, keys, values, array_keys, array_inputs, in_shapes, in_ids, needs, output,
                                    out_dtype, out_shape, forward, backward, saved)
    elif rule >= FN_RULE_LINALG_FIRST and rule <= FN_RULE_SOLVERS_LAST:  # lanes w882, w883
        var complex = out_dtype == MEMBER_C64 or out_dtype == MEMBER_C128
        var call = RuleCall(name, keys, values, array_keys, array_inputs, in_shapes, in_ids, out_shape, output, complex)
        ruled = _built(rule, call, needs, arguments, extent, forward, backward, saved, guard)
    if ruled:
        return True
    # THE REFUSAL (a rule that answers False has written nothing to `forward`): the backward's one node raises, naming
    # the function, when the tape runs this node's rule
    backward = OpsProgram()
    saved.clear()
    _input(backward, out_shape, False)
    var refuse = _unary(backward, OPS_FUNCTION_OUTPUT, 0, fn_refusal_words(name))
    for i in range(n):  # small-loop(the node's inputs)
        if not in_ids[i]:
            _output(backward, refuse, in_shapes[i])
    _output(backward, refuse, out_shape)
    return False


def _built_find(name: String) -> Int:
    """The rule of `name` among those written with autograd/function_rule_kit.mojo, FN_RULE_NONE when none has it."""
    var rule = fn_linalg_find(name)
    if rule < 0:
        rule = fn_linear_find(name)
    if rule < 0:
        rule = fn_stats_find(name)
    if rule < 0:
        rule = fn_solver_rule_find(name)  # lane w883
    return rule


def _built(rule: Int, call: RuleCall, needs: List[Bool], arguments: String, extent: Int, mut forward: OpsProgram,
           mut backward: OpsProgram, mut saved: List[Int], mut guard: FnGuard) raises -> Bool:
    """One rule of autograd/function_rule_kit.mojo: its three programs into `forward`, `backward`, `saved` and `guard`,
    which keep what they hold when the rule has none for these arguments (False)."""
    if call.has_empty_list():
        return False
    var build = RuleBuild(call, needs)
    var ruled: Bool
    if rule >= FN_RULE_SOLVERS:  # lane w883
        ruled = fn_solver_rule(rule, call, build, arguments, extent)
    elif rule >= FN_RULE_STATS_FIRST:
        ruled = fn_stats_rule(rule, call, build)
    elif rule >= FN_RULE_LINEAR_FIRST:
        ruled = fn_linear_rule(rule, call, build)
    else:
        ruled = fn_linalg_rule(rule, call, build)
    if not ruled:
        return False
    build.finish()
    swap(forward, build.forward.p)
    swap(backward, build.backward.p)
    swap(saved, build.saved)
    guard = FnGuard()
    if build.guard_text.byte_length() > 0:
        guard.text = build.guard_text.copy()
        swap(guard.program, build.guard.p)
        _split_nodes(guard.program, guard.ints, guard.fs)
    return True


def _logsumexp(keys: List[String], values: List[SchemaValue], array_keys: List[String], in_shapes: List[ShapeN],
               in_ids: List[Bool], out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram,
               mut saved: List[Int]) raises -> Bool:
    """special.logsumexp(a, axis, keepdims): the gradient of a is g (given the reduced shape with the reduced axes as
    1) times softmax(a) along the reduced axis. No rule (False): weights `b`, return_sign, several axes, a scalar a."""
    if len(in_shapes) != 1 or len(array_keys) != 1 or array_keys[0] != "a" or in_ids[0]:
        return False
    var sign = _value_of(keys, "return_sign")
    if sign >= 0 and values[sign].kind != SCHEMA_VALUE_NONE and values[sign].integer != 0:
        return False
    var shape = in_shapes[0]
    var rank = shape.ndim
    if rank < 1:
        return False
    var axis = -1
    var at = _value_of(keys, "axis")
    if at >= 0 and values[at].kind != SCHEMA_VALUE_NONE:
        if values[at].kind != SCHEMA_VALUE_INT:
            return False
        axis = Int(values[at].integer)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            return False
    # forward: (a, y) -> (y, a): a is saved for the rule
    _output(forward, 0, shape)
    saved.append(1)
    _input(backward, shape, False)      # ref 0: a
    _input(backward, out_shape, False)  # ref 1: g
    var soft: Int
    var ones: List[Int] = [0]
    if axis < 0:
        var flat: List[Int] = [0, 1, shape.count()]
        var row = _unary(backward, _OPS_RESHAPE_N, 0, flat)
        var along: List[Int] = [1]
        var soft_row = _unary(backward, _OPS_SOFTMAX_N, row, along)
        var back: List[Int] = [0]
        for k in range(rank):  # small-loop(the tensor's axes: at most 8)
            back.append(shape.d[k])
            ones.append(1)
        soft = _unary(backward, _OPS_RESHAPE_N, soft_row, back)
    else:
        var along: List[Int] = [axis]
        soft = _unary(backward, _OPS_SOFTMAX_N, 0, along)
        for k in range(rank):  # small-loop(the tensor's axes: at most 8)
            ones.append(1 if k == axis else shape.d[k])
    var g = _unary(backward, _OPS_RESHAPE_N, 1, ones)
    var grad_a = _binary(backward, _OPS_MUL, soft, g)
    var grad_y = _scale(backward, 1, Float32(0.0))
    _output(backward, grad_a, shape)
    _output(backward, grad_y, out_shape)
    return True
