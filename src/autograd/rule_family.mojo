# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FAMILY'S RULE ROWS HAVE IN COMMON, ONCE (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives", "No duplicates";
autograd/rule_door.mojo THE RULE INTERFACE): `RuleFamily`, what one family says of its derivative rules, and `rule_rows_of`,
which answers the rule door's questions from it. A family's rows (`<family>/rule_rows_<name>.mojo`) are one struct of this
trait, in the family's directory, and one function that calls `rule_rows_of` with it. This module imports no family: it is
part of the kit a rule is written with.

A FAMILY SAYS
  find          its rule's number for a function's name, -1 for none (numbers of its own ranges only)
  holds         whether a number is one of its own
  words         what a refusal adds for a name, "" for another's
and, where it has them (each has a default: "none"),
  traits        RULE_T_* of a rule (it serves complex arrays as pairs, reads sparse arguments by their parts, ..)
  first_alone   whether a NAME's rule holds on a surface or at a choice alone: no second derivative through it (RULE_T_ONCE)
  extent_kind   FN_EXTENT_*: what a rule's binding depends on beside the shapes (a kept output, a determinant's form, ..)
  constants     the arguments an answer does not depend on (autograd/function_rule_kit.mojo `rule_constants_of`)
  inlines       whether a statement of another family may call the function (`s.call("signal.lfilter", ..)`)
  written       the programs of a rule the family writes itself, into a `RuleBuild`
  stated        whether a rule is instead its function's OWN FORMULA (autograd/function_rule_state.mojo HOW A FAMILY USES IT):
                then `admits` (the arguments it serves), `outputs` (the function's other outputs it reads, with their extents)
                and `state` (the formula, once for the backward and once for the guard)
A family with a question of its own (a solver's extent, a matrix equation that warned) answers it before it calls
`rule_rows_of`.

CARE: each question as often as autograd/rule_door.mojo says (once per function node, or once per binding); the family is a
compile-time parameter, so every call here is the direct call the family's own ladder made. Nothing per element. State: none.
Unsafe memory operations: none."""
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from autograd.function_node_words import FnGuard, FN_EXTENT_NONE, FN_EXTENT_DET, FN_EXTENT_KEPT, FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_built, rule_inline_made
from autograd.function_rule_state import RuleStatement, STATED_NO_RULE, stated_close, stated_open, stated_reads_all
from autograd.function_rules_build import rule_input, rule_output
from autograd.program import OpsProgram
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_FIND, RULE_OP_BUILD, RULE_OP_INLINE, RULE_OP_WORDS, RULE_T_ONCE
from autograd.rule_door import RULE_T_WIDE  # lane w1456: a rule that serves a float64 call


trait RuleFamily:
    @staticmethod
    def find(name: String) raises -> Int:
        """The rule of function `name`, -1 for none. Once per function node per session."""
        ...

    @staticmethod
    def holds(rule: Int) -> Bool:
        """Whether `rule` is a number of this family."""
        ...

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds for `name`. Error path only."""
        ...

    @staticmethod
    def traits(rule: Int) -> Int:
        """RULE_T_* of `rule`."""
        return 0

    @staticmethod
    def first_alone(name: String) raises -> Bool:
        """Whether the rule of function `name` is its derivative on a surface or at a choice of its arguments alone (or
        a sum or an integral cut short whose own derivative nothing bounds), so that a derivative of the rule is not
        the function's second derivative (autograd/rule_door.mojo RULE_T_ONCE): the session then refuses a second
        derivative through it in words. Once per function node per session, with `find`."""
        return False

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        """FN_EXTENT_* of `rule`."""
        return FN_EXTENT_NONE

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        """The arguments of `call` that its answer does not depend on."""
        return List[String]()

    @staticmethod
    def reads_empty() -> StaticString:
        """The argument whose empty list the family's rules read (a perceptron's hidden_layer_sizes=(): no hidden layer); "":
        none, and a call given an empty list has no rule."""
        return ""

    @staticmethod
    def inlines(rule: Int) -> Bool:
        """Whether a statement of another family may call the function of `rule`."""
        return False

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        """The programs of a rule that is not `stated`, into `r`; False: none for these arguments."""
        return False

    @staticmethod
    def stated(rule: Int) -> Bool:
        """Whether `rule` is its function's own formula."""
        return False

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        """Whether a stated rule serves these arguments, asked before anything is written: every one stands where a
        statement reads it."""
        return stated_reads_all(call, True)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        """The function's other outputs that a stated rule reads, and their extents (none: one number)."""
        pass

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        """A stated rule's formula; -1: none for these arguments."""
        return -1


def family_stated[F: RuleFamily](rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a stated rule into `r`: the function's formula differentiated, then its guard's. False: no rule for
    these arguments. Once per binding."""
    if not F.admits(rule, call):
        return False
    var outputs = List[Int]()
    var dims = List[List[Int]]()
    F.outputs(rule, call, outputs, dims)
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = stated_open(call, r, side, outputs, dims)
        var y = F.state(rule, call, s)
        if y < 0:
            return False
        try:
            stated_close(call, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False  # (a function the formula calls has no derivative in what moves here)
            raise e^
    return True


def _programs[F: RuleFamily](rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
    if F.stated(rule):
        return family_stated[F](rule, call, r)
    return F.written(rule, call, r, arguments, extent)


def family_opened(ask: RuleAsk, mut forward: OpsProgram):
    """The forward program a rule starts from that writes its programs itself and not into a `RuleBuild` (the laws, the
    elementwise special functions): the node's inputs in order, then the function's output, which it answers. Once per
    binding."""
    var n = len(ask.in_shapes)
    for i in range(n):  # small-loop(the node's inputs)
        rule_input(forward, ask.in_shapes[i], ask.in_ids[i])
    rule_input(forward, ask.out_shape, False)
    rule_output(forward, n, ask.out_shape)


def family_call(ask: RuleAsk, complex: Bool) -> RuleCall:
    """The call a BUILD or an INLINE question describes, with the door a statement of the rule asks another family's rule
    through."""
    var call = RuleCall(ask.name, ask.keys, ask.values, ask.array_keys, ask.array_inputs, ask.in_shapes, ask.in_ids,
                        ask.out_shape, ask.output, complex)
    call.door = ask.door
    # lane w1456: a float64 call (`RuleAsk.out_wide`, `in_wide`; both unset for every call in float32: one Bool and one
    # length test, once per binding)
    call.wide = ask.out_wide
    for i in range(min(len(ask.in_wide), len(call.in_wide))):  # small-loop(the node's inputs, of a float64 call alone)
        call.in_wide[i] = ask.in_wide[i]
    return call^


def family_build[F: RuleFamily](ask: RuleAsk, mut made: RuleMade) raises:
    """RULE_OP_BUILD of a rule of family `F`."""
    var complex = ask.out_dtype == MEMBER_C64 or ask.out_dtype == MEMBER_C128
    var call = family_call(ask, complex)
    call.arguments = ask.arguments.copy()  # lane w937: once per binding
    if ask.extent != 0:  # lane w1026
        call.extent = ask.extent
        var kind = F.extent_kind(ask.rule)
        if kind == FN_EXTENT_KEPT:  # (1 where the call kept its function's kept output)
            call.kept = True
        elif kind == FN_EXTENT_PAIRS:  # (bit i for an input that holds complex numbers as pairs; `RuleCall.in_complex`)
            for i in range(min(len(ask.in_shapes), 62)):  # small-loop(the node's inputs)
                call.in_complex[i] = ((ask.extent >> i) & 1) != 0
    made.ruled = False
    if call.has_empty_list(F.reads_empty()):
        return
    var build = RuleBuild(call, ask.needs)
    # lane w1456: a float64 call is served by a rule that says so, and only where the answer itself holds float64 numbers
    # (a float32 answer of float64 tensors has a float32 gradient no rule writes). The engine does not ask another
    # (autograd/ops_api.mojo `_function_bound`); tested here too, so that no float32 program is ever written for one
    var float64_call = ask.out_wide or len(ask.in_wide) > 0
    if float64_call and (not ask.out_wide or (F.traits(ask.rule) & RULE_T_WIDE) == 0):
        return
    if not _programs[F](ask.rule, call, build, ask.arguments, ask.extent):
        return
    if float64_call:
        made.traits = RULE_T_WIDE  # (the programs below are the float64 ones: `RuleBuild` wrote them so)
    # (the four are locals, handed to `made` whole at the end: one mutable borrow of `made` at a time)
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var guard = FnGuard()
    var ruled = rule_built(call, build, F.constants(call), ask.arguments, forward, backward, saved, guard)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = ruled


def family_inline[F: RuleFamily](ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """RULE_OP_INLINE of a function of family `F` that a statement of another rule calls. True: this family has a rule for
    the name (ruled, or not for an array that moves: `made.text` names it)."""
    var rule = F.find(ask.name)
    if rule < 0 or not F.inlines(rule):
        return False
    var call = family_call(ask, False)
    var build = RuleBuild(call, ask.needs)
    build.backward.tail = ask.tail.copy()
    build.guard.tail = ask.tail.copy()  # (a guard that calls a function runs it where the node's call ran)
    made.ruled = False
    # (no call has been made, so no record holds an extent: a determinant's rule takes the form that holds at every matrix, 1)
    var extent = 1 if F.extent_kind(rule) == FN_EXTENT_DET else 0
    if not _programs[F](rule, call, build, String(""), extent):
        return False
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var condition = OpsProgram()
    var condition_words = String("")
    var left_out = String("")
    if not rule_inline_made(call, build, forward, backward, saved, condition, condition_words, left_out):
        made.text = String(" in '") + left_out + "'"
        return True
    var guard = FnGuard()
    guard.text = condition_words^
    swap(guard.program, condition)
    made.forward = forward^
    made.backward = backward^
    made.saved = saved^
    made.guard = guard^
    made.ruled = True
    return True


def rule_rows_of[F: RuleFamily](operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of family `F` to one question of the rule door. True: the question was this family's; False: another's
    (and always for RULE_OP_WORDS, which every family appends to)."""
    if operation == RULE_OP_FIND:
        var rule = F.find(ask.name)
        if rule < 0:
            return False
        made.rule = rule
        made.traits = F.traits(rule)
        if F.first_alone(ask.name):  # lane w1439: the default answers False at compile time (a family without one pays nothing)
            made.traits |= RULE_T_ONCE
        made.number = F.extent_kind(rule)
        return True
    if operation == RULE_OP_BUILD:
        if not F.holds(ask.rule):
            return False
        family_build[F](ask, made)
        return True
    if operation == RULE_OP_INLINE:
        return family_inline[F](ask, made)
    if operation == RULE_OP_WORDS:
        made.text += F.words(ask.name)
    return False
