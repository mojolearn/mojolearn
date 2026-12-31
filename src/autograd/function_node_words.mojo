# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A FUNCTION NODE THAT A DERIVATIVE RULE IS WRITTEN WITH (lane w1110, 2026-12-30; AGENTS.md "Where a body lives";
docs/ARCHITECTURE.md): moved here unchanged from autograd/function_node.mojo, which imports them back, so that the modules a
rule is written against (autograd/function_rule_kit.mojo, function_rule_state.mojo, function_rules_expr.mojo, rule_door.mojo)
compile these few words and not the node's runtime (the session's records, the member node, the tape). A rule's family
unit therefore holds no line of autograd/function_node.mojo for their sake.

  OPS_FUNCTION, OPS_FUNCTION_OUTPUT   the two session operation codes of a function node
  fn_node_words, fn_words_of          the integer words of the node that calls a function with its arguments' JSON text
  fn_refusal_words                    the words of the node that refuses a backward by the function's name
  FN_KEPT_NUMBER                      the number a rule reads its function's kept output by
  FN_EXTENT_*                         what the binding of a node's gradient depends on beside its shapes
  FnGuard                             a rule's condition on the numbers: a program, its nodes' arguments, its words
  FnOut                               where one visible output of a call is, in the call's RESULT

CARE: `fn_words_of` runs once per call of a function in a session and once per function a rule names when the rule is bound;
nothing here runs per element. State: none. Unsafe memory operations: none."""
from std.memory import bitcast
from autograd.nn_cbw import _fnv
from autograd.program import OpsProgram

#: The session operation codes (autograd/ops_api.mojo OPS_*; autograd/program.mojo PROGRAM_MAX_CODE admits them in a
#: version 3 record): a function call, and one more visible output of the call a function node made.
comptime OPS_FUNCTION = 310
comptime OPS_FUNCTION_OUTPUT = 311
comptime FN_NODE_FORMAT = 1
#: lane w1026: the number (autograd/function_node.mojo `fn_outputs` THE NUMBERS) a rule reads its function's KEPT OUTPUT by
#: (autograd/function_rule_kit.mojo `RuleBuild.keep_kept`; the module note of function_node.mojo, FN_KEEPS_OUTPUT)
comptime FN_KEPT_NUMBER = 1073741825
#: lane w1026: what the binding of a node's gradient depends on beside its shapes (`FnPlan.extent_kind`, decided once with
#: the node's rule: autograd/function_rules.mojo `fn_rule_find`): nothing; the form of the determinant's cofactors (lane
#: w921); whether the call kept the function's kept output; which inputs hold complex numbers as pairs
comptime FN_EXTENT_NONE = 0
#: ... and the kind of every rule whose family reads a number of the call's own record (RULE_OP_EXTENT, `RuleCall.extent`,
#: autograd/rule_record.mojo): beside the determinant's form, how many groups a test told apart, how many evaluations a search made
comptime FN_EXTENT_DET = 1
comptime FN_EXTENT_KEPT = 2
comptime FN_EXTENT_PAIRS = 3
#: lane w1106e: the shapes of the node's sparse arguments, which no tensor of the binding shows (`FnRecord.part_shapes`)
comptime FN_EXTENT_PARTS = 4


def fn_node_words(name: String, arguments: String) -> List[Int]:
    """The integer words of the node that calls `name` with the JSON object text `arguments` (autograd/function_node.mojo,
    THE WORDS OF A NODE): a derivative rule's own function nodes (autograd/function_rule_kit.mojo)."""
    return fn_words_of(name, List[UInt8](arguments.as_bytes()))


def fn_words_of(name: String, arguments: List[UInt8]) -> List[Int]:
    """The integer words of the node that calls `name` with the JSON object whose bytes are `arguments`. Once per call of
    a function in a session; a replay reads the words it already holds."""
    var words = List[Int]()
    words.append(FN_NODE_FORMAT)
    words.append(0)
    words.append(0)
    var nb = name.as_bytes()
    words.reserve(5 + len(nb) + len(arguments))
    words.append(len(nb))
    for i in range(len(nb)):  # small-loop(the function path's bytes)
        words.append(Int(nb[i]))
    words.append(len(arguments))
    for i in range(len(arguments)):  # small-loop(the arguments' JSON bytes: description words, no data)
        words.append(Int(arguments[i]))
    var key = fn_words_key(words)
    words[1] = key & 0xFFFFFFFF
    words[2] = (key >> 32) & 0xFFFFFFFF
    return words^


def fn_words_key(words: List[Int]) -> Int:
    """FNV-1a over every word after the first three (autograd/nn_cbw.mojo's form): the key a node's words carry."""
    var h = UInt64(0xCBF29CE484222325)
    for j in range(3, len(words)):  # small-loop(a node's description words, once per node made or bound)
        h = _fnv(h, bitcast[DType.uint64](Int64(words[j])))
    return Int(bitcast[DType.int64](h))


def fn_key_of(ints: List[Int]) -> Int:
    """The key a node's words carry (words 1 and 2)."""
    return (ints[1] & 0xFFFFFFFF) | ((ints[2] & 0xFFFFFFFF) << 32)


def fn_refusal_words(name: String) -> List[Int]:
    """The integer words of the OPS_FUNCTION_OUTPUT node that refuses a backward through `name` (the backward program
    of a function node with no derivative rule, autograd/function_rules.mojo): [-1, n, the n bytes of the name]."""
    var words = List[Int]()
    words.append(-1)
    var nb = name.as_bytes()
    words.append(len(nb))
    for i in range(len(nb)):  # small-loop(the function path's bytes)
        words.append(Int(nb[i]))
    return words^


struct FnOut(ImplicitlyCopyable, Movable):
    """Where one visible output of a call is: field `field` of RESULT `result` (0: not in this call)."""
    var result: Int
    var field: Int

    def __init__(out self, result: Int, field: Int):
        self.result = result
        self.field = field


struct FnGuard(Copyable, Movable):
    """A derivative rule's condition on the numbers (lane w882; autograd/function_rule_kit.mojo, THE GUARD): a program
    over (the node's inputs, the function's output) that answers one value, not 0 where the derivative does not exist,
    each node's arguments split once, and the words of the refusal. No node: the rule has no condition. `failed` (audit
    w1100b): what an error of the rule's backward program means, "" for most (autograd/nn_cbw.mojo `CbwOp.failed`)."""
    var program: OpsProgram
    var ints: List[List[Int]]
    var fs: List[List[Float32]]
    var text: String
    var failed: String

    def __init__(out self):
        self.failed = String("")
        self.program = OpsProgram()
        self.ints = List[List[Int]]()
        self.fs = List[List[Float32]]()
        self.text = String("")
