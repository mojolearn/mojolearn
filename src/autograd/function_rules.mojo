# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SESSION'S SIDE OF THE RULE DOOR (lane w1110, 2026-12-30; AGENTS.md "Where a body lives": "The engine imports no
family's rules; adding a differentiable function does not change the engine"; autograd/rule_door.mojo THE RULE INTERFACE).
Everything the session (autograd/ops_api.mojo) asks about a derivative rule, each one question through the door, and the
one thing that is the session's own: the REFUSAL, the backward program of a node without a rule.

THIS MODULE IMPORTS NO RULE. Before lane w1110 it was the table of every rule (lane w877's `fn_rule_find` and
`fn_rule_programs` over thirteen families' modules), compiled with the session into every library unit that holds one, so
that a statistics rule's change rebuilt the neural session's unit. That table is gone (lane w1110e):
each family's rules are its own rows, in the unit of the operations they differentiate (autograd/rule_rows.mojo lists them). What is left here changes when the INTERFACE changes, never when a rule is added.

HOW A RECORDING SESSION USES IT (autograd/ops_api.mojo `_function_graph`; lane w877's words, unchanged). The function runs
once, as in an inference session (the single call). When one of its inputs requires a gradient and its output holds float
values, the output is passed through ONE custom operation whose forward program answers that output unchanged (and the
inputs the rule reads, saved) and whose backward program is:
  - the function's RULE, when its family has one for these arguments (`fn_rule_programs` answers True), or
  - ONE node that REFUSES in words naming the function (OPS_FUNCTION_OUTPUT with the words of
    autograd/function_node_words.mojo `fn_refusal_words`). The refusal a caller meets comes earlier: the session lists
    such a tensor and asks, before a backward writes any gradient, whether the loss depends on it through a
    differentiable input (autograd/ops_api.mojo `_function_refuse`), so it is raised exactly when a backward would have
    needed the missing derivative, and never for a function whose result is used as a constant or not used at all.

CARE (the door's own note says how often each operation runs). `fn_rule_find` once per function path per session and
`fn_rule_member` once per estimator node per session, and once more for one that a gradient is asked of; `fn_rule_programs`, `fn_rule_fit_keys` and `fn_rule_theta_text` once per binding; `fn_rule_call_extent`
and `fn_rule_unmet` once per recorded call of a node whose rule asks for them (the session tests one word of the plan,
`FnPlan.rule_traits`, where it compared the rule's number with a family's range); the rest on a refusal's path. Each is
ONE indirect call where there was one direct call. A call that records no gradient reaches none of it. State: none.
Unsafe memory operations: the addresses of a record's four lists, taken for one question and read by the rule's family
while the door is open (`_asked_of`: no list is copied; the split library's own form, core/split_unit.mojo
`split_unit_words`); the door's own address is taken in autograd/rule_rows.mojo."""
from std.memory import bitcast
from core.member_schema_types import SchemaValue
from autograd.program import OpsProgram
from autograd.rankn import ShapeN
from autograd.function_node_words import OPS_FUNCTION_OUTPUT, FnGuard, FnOut, fn_refusal_words
from autograd.function_rules_build import (
    rule_unary as _unary, rule_input as _input, rule_output as _output,
)
from autograd.nn_cbw import _fnv, _split_nodes
from autograd.rule_duplicates import RULE_VALUES_ONCE, rule_values_once
from autograd.rule_door import (
    RuleAsk, RuleMade, RULE_OP_FIND, RULE_OP_BUILD, RULE_OP_EXTENT, RULE_OP_UNMET, RULE_OP_FAILED, RULE_OP_WORDS,
    RULE_COMPOSED_COLUMNS, RULE_COMPOSED_PROGRAM, RULE_COMPOSED_SHARES, RULE_OP_COMPOSED, RULE_OP_MEMBER, RULE_OP_FIT_KEYS, RULE_OP_STATE, RULE_OP_TAPE, RULE_STATE_THETA, RULE_WORDS_NET_MOVED,
    rule_door_call,
)
from autograd.rule_door import RULE_T_WIDE  # lane w1456: the programs a BUILD answered are the float64 ones
from autograd.rule_rows import rule_rows_address

comptime FN_RULE_NONE = -1

#: lane w1456: why a backward through a FLOAT64 call is refused where its function's rule does not serve one
#: (autograd/rule_door.mojo RULE_T_WIDE; autograd/ops_api.mojo `_function_bound` says it where the rule is not asked)
comptime FLOAT64_RULE_WORDS = "the call is float64 (dtype='float64', or a float64 tensor among its arguments) and this function's derivative rule computes in float32, fewer digits than were asked for: to differentiate it leave dtype to its default and give float32 tensors (Session.to(x, 'float32') casts one)"
#: audit w1465a: why a backward through a float64 call is refused whose rule is float64 but reads no setting given as a tensor
comptime FLOAT64_VALUE_WORDS = "the call is float64 and a setting of it that is a number is given as a tensor, which this function's float64 derivative rule does not read: give that setting as a number, or leave dtype to its default and give float32 tensors (Session.to(x, 'float32') casts one)"


def fn_rule_door() -> Int:
    """The rule door's address (autograd/rule_rows.mojo `rule_rows_door`: the single library's, or the split library's
    form staged over it), which every question below goes through and which the member node is handed
    (autograd/member_node.mojo `member_rule_values`). The address of a function of this image: no state, no lookup."""
    return rule_rows_address()


def fn_rule_find(name: String, mut traits: Int, mut extent_kind: Int) raises -> Int:
    """The handle of the rule of function `name`, FN_RULE_NONE when no family has one; into `traits` what the rule is
    beside its programs (autograd/rule_door.mojo RULE_T_*) and into `extent_kind` what its binding depends on beside its
    shapes (autograd/function_node_words.mojo FN_EXTENT_*). Once per path per session: the session keeps it (`FnNodes.rules`)."""
    var made = rule_door_call(RULE_OP_FIND, RuleAsk(fn_rule_door(), name))
    traits = made.traits if made.rule >= 0 else 0
    extent_kind = made.number if made.rule >= 0 else 0
    return made.rule


def fn_rule_programs(rule: Int, name: String, arguments: String, keys: List[String], values: List[SchemaValue],
                     array_keys: List[String],
                     array_inputs: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool], needs: List[Bool],
                     output: Int, out_dtype: Int, out_shape: ShapeN, extent: Int, mut forward: OpsProgram,
                     mut backward: OpsProgram, mut saved: List[Int], mut guard: FnGuard) raises -> Bool:
    """The custom operation that carries the gradient of one function node (module note): its forward program over
    (the node's inputs in order, then the function's output), its backward program and the forward outputs it saves.
    `rule`: the handle `fn_rule_find` answered (-1: none). `arguments` (lane w883): the node's arguments as their JSON
    text, for a rule that asks the library about the same saved program again; `extent` (lane w883): an extent of the
    call that no shape here holds and the rule's program is built from (`fn_rule_call_extent`; 0 for most rules);
    `needs`: which inputs require a gradient; `output`: which visible output of the function this one is; `out_dtype`:
    its dtype word (a complex answer is a tensor with a last axis of 2); `guard`: the rule's condition on the numbers
    (lane w882: autograd/function_rule_kit.mojo, THE GUARD), left empty by a rule without one. True: the backward is the
    function's rule, written by the family that owns it (autograd/rule_door.mojo RULE_OP_BUILD). False: it is the
    refusal (no rule for this function, or none for these arguments), and `guard.text` says why where the rule itself
    does (lane w906: an argument it gives no gradient for). Once per node and set of shapes."""
    return fn_rule_programs_of(rule, name, arguments, keys, values, array_keys, array_inputs, in_shapes, in_ids, needs,
                               output, out_dtype, out_shape, extent, List[Bool](), False, forward, backward, saved, guard)


def fn_rule_programs_of(rule: Int, name: String, arguments: String, keys: List[String], values: List[SchemaValue],
                        array_keys: List[String],
                        array_inputs: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool], needs: List[Bool],
                        output: Int, out_dtype: Int, out_shape: ShapeN, extent: Int, in_wide: List[Bool], out_wide: Bool,
                        mut forward: OpsProgram, mut backward: OpsProgram, mut saved: List[Int],
                        mut guard: FnGuard) raises -> Bool:
    """`fn_rule_programs` (its statements, unchanged), told the widths of a FLOAT64 call (lane w1456; autograd/rule_door.mojo
    RULE_T_WIDE): `out_wide`, the output is a float64 tensor of the session; `in_wide`, by input, whether its tensor
    holds float64 numbers (empty: none, and then `out_wide` is False: every call in float32). The shapes are the arrays'
    in both widths. A rule that is asked about a float64 call and answers programs that are not the float64 ones is not
    taken (its programs would read a float64 tensor's halves): the refusal, in `FLOAT64_RULE_WORDS`. Once per node and
    set of shapes."""
    saved.clear()
    var n = len(in_shapes)
    var float64_call = out_wide or len(in_wide) > 0
    if rule >= 0:
        var ask = RuleAsk(fn_rule_door(), name)
        ask.rule = rule
        if float64_call:
            ask.in_wide = in_wide.copy()
            ask.out_wide = out_wide
        ask.arguments = arguments.copy()
        ask.keys = keys.copy()
        ask.values = values.copy()
        ask.array_keys = array_keys.copy()
        ask.array_inputs = array_inputs.copy()
        ask.in_shapes = in_shapes.copy()
        ask.in_ids = in_ids.copy()
        ask.needs = needs.copy()
        ask.output = output
        ask.out_dtype = out_dtype
        ask.out_shape = out_shape
        ask.extent = extent
        var made = rule_door_call(RULE_OP_BUILD, ask^)
        # (lane w1456: float32 programs answered for a float64 call are never taken: one Bool test a binding)
        var float32_programs = made.ruled and float64_call and (made.traits & RULE_T_WIDE) == 0
        if made.ruled and not float32_programs:
            swap(forward, made.forward)
            swap(backward, made.backward)
            swap(saved, made.saved)
            guard = made.guard.copy()
            comptime if RULE_VALUES_ONCE:
                # lane w1194 (the default; autograd/rule_duplicates.mojo): a value the rule states twice is computed once
                _ = rule_values_once(backward)
                if rule_values_once(guard.program) > 0:
                    _split_nodes(guard.program, guard.ints, guard.fs)
            return True
        if float32_programs:
            guard.text = String(FLOAT64_RULE_WORDS)
        elif made.guard.text.byte_length() > 0:
            guard.text = made.guard.text.copy()  # (why the rule has none for these arguments, where it says so)
    # THE REFUSAL: the forward answers the function's output as it is, and the backward's one node raises, naming the
    # function, when the tape runs this node's rule
    forward = OpsProgram()
    for i in range(n):  # small-loop(the node's inputs)
        _input(forward, in_shapes[i], in_ids[i])
    _input(forward, out_shape, False)
    _output(forward, n, out_shape)
    backward = OpsProgram()
    _input(backward, out_shape, False)
    var refuse = _unary(backward, OPS_FUNCTION_OUTPUT, 0, fn_refusal_words(name))
    for i in range(n):  # small-loop(the node's inputs)
        if not in_ids[i]:
            _output(backward, refuse, in_shapes[i])
    _output(backward, refuse, out_shape)
    return False


def _asked_of(operation: Int, rule: Int, names: List[String], outs: List[FnOut], numbers: List[Int],
              notices: List[String]) raises -> RuleMade:
    """One question about rule `rule` and one call, whose record's four lists the family reads IN PLACE: their addresses
    go with the question (autograd/rule_door.mojo `RuleAsk.record_*`), nothing is copied, and the lists are the caller's,
    alive until this returns."""
    var ask = RuleAsk(fn_rule_door(), String(""))
    ask.rule = rule
    ask.record_names = Int(Pointer(to=names))
    ask.record_outs = Int(Pointer(to=outs))
    ask.record_numbers = Int(Pointer(to=numbers))
    ask.record_notices = Int(Pointer(to=notices))
    var made = rule_door_call(operation, ask^)
    _ = len(names)  # (read through their addresses during the call: named again after it, AGENTS.md part 6)
    _ = len(outs)
    _ = len(numbers)
    _ = len(notices)
    return made^


def fn_rule_call_extent(rule: Int, names: List[String], outs: List[FnOut], numbers: List[Int],
                        notices: List[String]) raises -> Int:
    """What the binding of `rule` depends on that no shape holds, read from the call's record (its outputs' names, where
    they lie, their numbers, its warnings) by the family that owns the rule: a solver's own step count, the form of a
    determinant's cofactors. Once per recorded call of a node whose rule is a solver's (RULE_T_SOLVER) or a
    determinant's (FN_EXTENT_DET)."""
    return _asked_of(RULE_OP_EXTENT, rule, names, outs, numbers, notices).number


def fn_rule_unmet(rule: Int, names: List[String], outs: List[FnOut], numbers: List[Int],
                  notices: List[String]) raises -> String:
    """The condition of `rule` that the call of this record did not meet, in words; "" when it meets it (a solve that did
    not converge; a matrix equation whose own call warned that it moved the coefficients). Once per recorded call of a
    solver's node, and of a RULE_T_WARNED node whose call left a warning."""
    return _asked_of(RULE_OP_UNMET, rule, names, outs, numbers, notices).text.copy()


def fn_rule_failed(rule: Int, error: String) raises -> String:
    """What the error `error` of the forward program of solver rule `rule` means at this call, in the family's words."""
    var ask = RuleAsk(fn_rule_door(), String(""))
    ask.rule = rule
    ask.text = error.copy()
    return rule_door_call(RULE_OP_FAILED, ask^).text.copy()


def fn_rule_words(name: String) raises -> String:
    """What the refusal of a backward through `name` adds: which arguments its rule serves, or why it has none (the words
    of every family that has some for this name, joined). Error path only."""
    return rule_door_call(RULE_OP_WORDS, RuleAsk(fn_rule_door(), name)).text.copy()


def fn_rule_net_moved() -> String:
    """Why a backward through a call of a layer whose kept values are gone is refused (the layers' family's words; a
    fixed sentence where the door cannot be asked). Error path only."""
    try:
        return rule_door_call(RULE_OP_WORDS, RuleAsk(fn_rule_door(), String(RULE_WORDS_NET_MOVED))).text.copy()
    except:
        return String("the layer was called again, or its weights or mode were changed, after this forward")


def fn_rule_member(rule: Int, name: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                   saved_layer: Bool) raises -> RuleMade:
    """What an estimator node's plan needs of its class's family, one question (autograd/rule_door.mojo RULE_OP_MEMBER):
    `.names` the construction parameters rule `rule` reads; `.ruled` whether the call's named values leave the map the
    rule differentiates; `.number` what the method has to do with a layer's kept values (RULE_NET_*). `saved_layer`: the
    node names a saved layer, of which `.traits & RULE_T_MOVES` is asked too (whether a forward moves what it holds).
    Once per estimator node per session without a rule (-1: what the layers' family says of the method), and once more with its
    rule when a gradient is first asked of the node."""
    var ask = RuleAsk(fn_rule_door(), name)
    ask.rule = rule
    ask.keys = keys.copy()
    ask.values = values.copy()
    ask.array_keys = array_keys.copy()
    ask.table = 1 if saved_layer else 0
    return rule_door_call(RULE_OP_MEMBER, ask^)


def fn_rule_fit_keys(name: String) raises -> List[String]:
    """The construction parameters a rule THROUGH the fit of `name`'s class reads (none for a class without one). Once
    per node per session, at its first recorded call whose state was fitted on a tensor that requires a gradient."""
    var made = rule_door_call(RULE_OP_FIT_KEYS, RuleAsk(fn_rule_door(), name))
    return made.names.copy()


def fn_rule_composed(name: String) raises -> String:
    """The line that says how the answers of class `name` are made of its members' (autograd/member_compose.mojo THE LINE), ""
    for a class that is made of none. Once per class per session: the session keeps it (`FnNodes.composed`)."""
    return rule_door_call(RULE_OP_COMPOSED, RuleAsk(fn_rule_door(), name)).text.copy()


def fn_rule_explained(name: String, rows: Int, features: Int, asked: Int, seed: Int, most: Int) raises -> RuleMade:
    """The coalitions by which explainer class `name` asks its model, and what each one's answer gives each feature
    (autograd/rule_door.mojo RULE_COMPOSED_SHARES), made in the unit that holds the explainers' draws; `.text` why there are
    none. Once per recorded call of an explainer whose X requires a gradient."""
    var ask = RuleAsk(fn_rule_door(), name)
    ask.table = RULE_COMPOSED_SHARES
    ask.extent = rows
    ask.output = features
    ask.array_inputs = [asked, seed, most]
    return rule_door_call(RULE_OP_COMPOSED, ask^)


def fn_rule_entries(name: String, state: Int, columns: Int) raises -> List[Float64]:
    """Which of X's `columns` columns each entry of `state`, of class `name`, reads (autograd/rule_door.mojo RULE_COMPOSED_COLUMNS). Once
    per recorded call of such a class whose X requires a gradient."""
    var ask = RuleAsk(fn_rule_door(), name)
    ask.table = RULE_COMPOSED_COLUMNS
    ask.state = state
    ask.extent = columns
    return rule_door_call(RULE_OP_COMPOSED, ask^).value.numbers.copy()


def fn_rule_ready_program(name: String, arguments: String, extent: Int) raises -> RuleMade:
    """The ready model function `name` answers when it is called with `arguments`, as a saved program over observations of `extent`
    numbers (autograd/rule_door.mojo RULE_COMPOSED_PROGRAM). Once per recorded fit of packed data that require a gradient."""
    var ask = RuleAsk(fn_rule_door(), name)
    ask.table = RULE_COMPOSED_PROGRAM
    ask.arguments = arguments.copy()
    ask.extent = extent
    return rule_door_call(RULE_OP_COMPOSED, ask^)


def fn_rule_theta_text(state: Int) raises -> String:
    """The construction of the kernel object `state` with every free number as its place in theta (the kernels' family's
    answer: autograd/rule_door.mojo RULE_STATE_THETA). Once per recorded call whose rows require a gradient beside the
    theta."""
    var ask = RuleAsk(fn_rule_door(), String(""))
    ask.state = state
    ask.table = RULE_STATE_THETA
    return rule_door_call(RULE_OP_STATE, ask^).text.copy()


def fn_rule_fft_words() raises -> List[Float32]:
    """What the backward of a recorded Fourier transform is made of: the FFT family's numbers (x_fft/fft_rule.mojo), for
    `Tape.fft_rule`. Once per tape, at the first transform it records of a value that requires a gradient."""
    var made = rule_door_call(RULE_OP_TAPE, RuleAsk(fn_rule_door(), String("fft.fft")))
    var words = List[Float32](capacity=len(made.value.numbers))
    for k in range(len(made.value.numbers)):  # small-loop(the rule's nine numbers)
        words.append(Float32(made.value.numbers[k]))
    if len(words) == 0:
        raise Error("RuntimeError: mojolearn: internal error: no family answers for the derivative of a Fourier transform")
    return words^


def member_rule_word(values: List[SchemaValue]) -> Int:
    """One word that tells two sets of a rule's parameters apart, above the bits an output and its dtype take in a
    binding's signature (autograd/ops_api.mojo `_function_graph`): it hashes whatever values a rule is bound with and knows no
    class."""
    var h = UInt64(0xCBF29CE484222325)
    for k in range(len(values)):  # small-loop(a rule's parameters: one or two)
        h = _fnv(h, UInt64(values[k].kind + 1))
        h = _fnv(h, bitcast[DType.uint64](values[k].number))
        var view = values[k].text.as_bytes()
        for i in range(len(view)):  # small-loop(a parameter's word)
            h = _fnv(h, UInt64(view[i]))
        for i in range(len(values[k].numbers)):  # small-loop(a pair of bounds)
            h = _fnv(h, bitcast[DType.uint64](values[k].numbers[i]))
    return Int(h & UInt64(0xFFFFFFFF)) << 20
