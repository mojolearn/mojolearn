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
  stats.norm.logpdf(x, loc, scale)                          z = (x - loc) / scale: d/dx = -g z / scale,
                                                            d/dloc = g z / scale, d/dscale = g (z^2 - 1) / scale;
                                                            x, loc and scale (those given) of one shape
  linear algebra by adjoints                                autograd/function_rules_linalg.mojo
  the Fourier family and the linear filters                 autograd/function_rules_linear.mojo
  the summary statistics                                    autograd/function_rules_stats.mojo
The last three are written with autograd/function_rule_kit.mojo: they answer any visible output of their function, only
the gradients that are needed, and a GUARD where the derivative exists under a condition on the numbers.
A FAMILY LANE ADDS A RULE by adding its path to `fn_rule_find` and its programs to `fn_rule_programs`; nothing else
changes (the conversion list of SCIENTIFIC_COMPOSITION.md part (d), group C3).

CARE: `fn_rule_find` is a few string compares once per function node per session; `fn_rule_programs` runs once per
node and set of input shapes (the session keeps the bound operation). Nothing here runs per call or per element.
State: none."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NONE
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT, PROGRAM_IN_IDS, same_shape
from autograd.rankn import ShapeN
from autograd.function_node import OPS_FUNCTION_OUTPUT, FnGuard, fn_refusal_words
from autograd.nn_cbw import _split_nodes
# lane w882: the rules of linear algebra, the linear transforms and the summary statistics
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rules_linalg import FN_RULE_LINALG_FIRST, fn_linalg_find, fn_linalg_rule
from autograd.function_rules_linear import FN_RULE_LINEAR_FIRST, fn_linear_find, fn_linear_rule
from autograd.function_rules_stats import FN_RULE_STATS_FIRST, FN_RULE_STATS_LAST, fn_stats_find, fn_stats_rule

comptime FN_RULE_NONE = -1
comptime FN_RULE_LOGSUMEXP = 0
comptime FN_RULE_NORM_LOGPDF = 1

# the session operation codes the rules' programs hold (autograd/ops_api.mojo OPS_*; not imported: ops_api imports
# this module)
comptime _OPS_SUB = 3
comptime _OPS_MUL = 4
comptime _OPS_DIV = 5
comptime _OPS_SCALE = 12
comptime _OPS_RESHAPE_N = 33
comptime _OPS_SOFTMAX_N = 42
#: no second argument (a ref is an input, a node or, negative, a parameter: never this)
comptime _NO_ARG = 1152921504606846976


def fn_rule_find(name: String) -> Int:
    """The rule of function `name`, FN_RULE_NONE when the table has none. Once per function node per session."""
    if name == "special.logsumexp":
        return FN_RULE_LOGSUMEXP
    if name == "stats.norm.logpdf":
        return FN_RULE_NORM_LOGPDF
    return _built_find(name)  # lane w882: the rules written with autograd/function_rule_kit.mojo


def _node(mut p: OpsProgram, code: Int, a0: Int, a1: Int, ints: List[Int], fs: List[Float32]) -> Int:
    """One more node of `p`; its value ref."""
    p.code.append(code)
    p.args.append(a0)
    if a1 != _NO_ARG:
        p.args.append(a1)
    for k in range(len(ints)):  # small-loop(a node's integer arguments: description words)
        p.ints.append(ints[k])
    for k in range(len(fs)):  # small-loop(a node's float arguments: description words)
        p.fs.append(fs[k])
    p.end_node()
    return p.n_in + p.n_nodes() - 1


def _unary(mut p: OpsProgram, code: Int, a0: Int, ints: List[Int]) -> Int:
    return _node(p, code, a0, _NO_ARG, ints, List[Float32]())


def _binary(mut p: OpsProgram, code: Int, a0: Int, a1: Int) -> Int:
    return _node(p, code, a0, a1, List[Int](), List[Float32]())


def _scale(mut p: OpsProgram, a0: Int, factor: Float32) -> Int:
    var fs = List[Float32]()
    fs.append(factor)
    return _node(p, _OPS_SCALE, a0, _NO_ARG, List[Int](), fs)


def _input(mut p: OpsProgram, shape: ShapeN, ids: Bool):
    p.n_in += 1
    p.in_shapes.append(shape)
    p.in_kinds.append(PROGRAM_IN_IDS if ids else PROGRAM_IN_FLOAT)


def _output(mut p: OpsProgram, at: Int, shape: ShapeN):
    p.outs.append(at)
    p.out_shapes.append(shape)


def _value_of(keys: List[String], name: String) -> Int:
    for k in range(len(keys)):  # small-loop(the node's named values)
        if keys[k] == name:
            return k
    return -1


def _array_of(array_keys: List[String], name: String) -> Int:
    for k in range(len(array_keys)):  # small-loop(the node's array arguments)
        if array_keys[k] == name:
            return k
    return -1


def fn_rule_programs(rule: Int, name: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                     array_inputs: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool], out_shape: ShapeN,
                     mut forward: OpsProgram, mut backward: OpsProgram, mut saved: List[Int], output: Int,
                     complex: Bool, needs: List[Bool], mut guard: FnGuard) raises -> Bool:
    """The custom operation that carries the gradient of one function node (module note): its forward program over
    (the node's inputs in order, then the function's output), its backward program and the forward outputs it saves.
    True: the backward is the function's rule. False: it is the refusal (no rule for this function, or none for these
    arguments). `output`: which visible output of the function this is; `complex`: the function answered it as complex
    numbers; `needs`: the inputs that require a gradient (a rule may answer zeros for the others); `guard`: the rule's
    condition on the numbers (autograd/function_rule_kit.mojo, THE GUARD), empty when it has none. Once per node, output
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
        ruled = _logsumexp(keys, values, array_keys, in_shapes, in_ids, out_shape, forward, backward, saved)
    elif rule == FN_RULE_NORM_LOGPDF:
        ruled = _norm_logpdf(array_keys, array_inputs, in_shapes, in_ids, out_shape, forward, backward, saved)
    elif rule >= FN_RULE_LINALG_FIRST and rule <= FN_RULE_STATS_LAST:  # lane w882
        var call = RuleCall(name, keys, values, array_keys, array_inputs, in_shapes, in_ids, out_shape, output, complex)
        ruled = _built(rule, call, needs, forward, backward, saved, guard)
    if ruled:
        return True
    # THE REFUSAL: the backward's one node raises, naming the function, when the tape runs this node's rule
    backward = OpsProgram()
    saved.clear()
    _input(backward, out_shape, False)
    var refuse = _unary(backward, OPS_FUNCTION_OUTPUT, 0, fn_refusal_words(name))
    for i in range(n):  # small-loop(the node's inputs)
        if not in_ids[i]:
            _output(backward, refuse, in_shapes[i])
    _output(backward, refuse, out_shape)
    return False


def fn_rule_of_output(rule: Int) -> Int:
    """The rule of a further visible output of a function whose first output's rule is `rule`: the rules that read which
    output they are asked for (`RuleCall.output`), FN_RULE_NONE for the others."""
    return rule if rule >= FN_RULE_LINALG_FIRST and rule <= FN_RULE_STATS_LAST else FN_RULE_NONE


def _built_find(name: String) -> Int:
    """The rule of `name` among those written with autograd/function_rule_kit.mojo, FN_RULE_NONE when none has it."""
    var rule = fn_linalg_find(name)
    if rule < 0:
        rule = fn_linear_find(name)
    if rule < 0:
        rule = fn_stats_find(name)
    return rule


def _built(rule: Int, call: RuleCall, needs: List[Bool], mut forward: OpsProgram, mut backward: OpsProgram,
           mut saved: List[Int], mut guard: FnGuard) raises -> Bool:
    """One rule of autograd/function_rule_kit.mojo: its three programs into `forward`, `backward`, `saved` and `guard`,
    which keep what they hold when the rule has none for these arguments (False)."""
    if call.has_empty_list():
        return False
    var build = RuleBuild(call, needs)
    var ruled: Bool
    if rule >= FN_RULE_STATS_FIRST:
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


def _norm_logpdf(array_keys: List[String], array_inputs: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool],
                 out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram,
                 mut saved: List[Int]) raises -> Bool:
    """stats.norm.logpdf(x, loc, scale), z = (x - loc) / scale: d/dx = -g z / scale, d/dloc = g z / scale,
    d/dscale = g (z^2 - 1) / scale = z (g z / scale) - g / scale. No rule (False): an array argument beside x, loc and
    scale, one of them given twice or as integers, or shapes that differ (broadcast them first with Session.expand)."""
    var n = len(in_shapes)
    var x_at = _array_of(array_keys, "x")
    var loc_at = _array_of(array_keys, "loc")
    var scale_at = _array_of(array_keys, "scale")
    var given = 1 + (1 if loc_at >= 0 else 0) + (1 if scale_at >= 0 else 0)
    if x_at < 0 or len(array_keys) != given or n != given:
        return False
    for i in range(n):  # small-loop(the node's inputs: one to three)
        if in_ids[i] or not same_shape(in_shapes[i], out_shape):
            return False
    var x = array_inputs[x_at]
    var loc = array_inputs[loc_at] if loc_at >= 0 else -1
    var scale = array_inputs[scale_at] if scale_at >= 0 else -1
    if x == loc or x == scale or (loc >= 0 and loc == scale):
        return False
    # forward: (inputs.., y) -> (y, inputs..): every input is saved for the rule
    for i in range(n):  # small-loop(the node's inputs)
        _output(forward, i, in_shapes[i])
        saved.append(1 + i)
        _input(backward, in_shapes[i], False)   # ref i: input i
    _input(backward, out_shape, False)          # ref n: g
    var g = n
    var d = x
    if loc >= 0:
        d = _binary(backward, _OPS_SUB, x, loc)
    var z = d
    var w = d
    if scale >= 0:
        z = _binary(backward, _OPS_DIV, d, scale)
        w = _binary(backward, _OPS_DIV, z, scale)
    var grad_loc = _binary(backward, _OPS_MUL, w, g)
    var grad_x = _scale(backward, grad_loc, Float32(-1.0))
    var grad_scale = -1
    if scale >= 0:
        var t = _binary(backward, _OPS_MUL, z, grad_loc)
        var u = _binary(backward, _OPS_DIV, g, scale)
        grad_scale = _binary(backward, _OPS_SUB, t, u)
    var grad_y = _scale(backward, g, Float32(0.0))
    for i in range(n):  # small-loop(the node's inputs, in the forward's order)
        if i == x:
            _output(backward, grad_x, in_shapes[i])
        elif i == loc:
            _output(backward, grad_loc, in_shapes[i])
        else:
            _output(backward, grad_scale, in_shapes[i])
    _output(backward, grad_y, out_shape)
    return True
