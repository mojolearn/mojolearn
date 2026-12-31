# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A MULTIGRID SOLVE (lane w1204, 2026-12-31) inside a recorded program: sparse.linalg.multigrid_solve in b and in
A's stored values, with the rows of the family for the rule door (autograd/rule_door.mojo).

A x = b gives dA x + A dx = db. With g the gradient in x and A^T l = g:  g . dx = l . (db - dA x), so

  b     l
  A     -l_i x_j for each stored entry (i, j), its pattern fixed; of a dense A for every cell

l is ONE call of the same function: A turned, the hierarchy turned (operators/words.mojo `operator_turned`: the cycle's own
transpose, so an unsymmetric system converges as the forward one did), the same tolerance and accelerator. Without a
hierarchy the backward makes one of A^T. No matrix is formed.

THE SETUP IS NOT DIFFERENTIATED, and need not be: which points are coarse is a choice among whole numbers, and the solution does
not depend on it, nor on x0. The functions that make a hierarchy refuse a gradient in words.
REFUSED: a solve that did not converge. A backward's own solve that stops short answers no number, never a wrong one.

CARE: once per node, output and set of shapes; the loops are over a call's arguments and, once a binding, the hierarchy's words.
State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.function_rule_parts import SPARSE_FIRST, SPARSE_NUMBERS, sparse_marker, sparse_turned
from autograd.function_rule_steps import _index, solve_reached, solve_status
from autograd.rule_door import RULE_T_PARTS, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_sparse import SPARSE_MOST, program_lines
from autograd.rule_text import rule_value_text
from core.c_array_block import C_SPARSE_COO, C_SPARSE_CSC
from core.native_json_value import JsonDoc, json_member
from operators.argument import operator_read, operator_there, operator_written
from operators.words import operator_admit, operator_turned
from optimize.rule_arguments import rule_absent, rule_opened

comptime MULTIGRID_RULE = SPARSE_FIRST + 2
comptime _SOLVE = "sparse.linalg.multigrid_solve"

#: the settings of the call that the backward's own solve takes over
comptime _SETTINGS: StaticString = ",tol,maxiter,cycle,accel,method,"


def _settings(call: RuleCall) raises -> String:
    var words = String("")
    var taken = String(_SETTINGS)
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if taken.find(String(",") + call.keys[k] + ",") < 0:
            continue
        var fine = True
        var text = rule_value_text(call.values[k], fine)
        if fine and text.byte_length() > 0:
            words += String(", \"") + call.keys[k] + "\": " + text
    return words^


def multigrid_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    var b_at = call.array("b")
    if call.output != 0 or b_at < 0:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var hierarchy = String("")
    if not rule_absent(doc, root, String("hierarchy")):
        var node = json_member(doc, root, "hierarchy")
        if not operator_there(doc, node):
            return False  # (a hierarchy given as a tensor of the session: its words are not here to turn)
        var words = operator_read(doc, node)
        var turned = operator_turned(operator_admit(Int(words.unsafe_ptr()), len(words), String("multigrid_solve"), String("hierarchy")))
        _ = len(words)  # read through its address above
        hierarchy = String(", \"hierarchy\": ") + operator_written(turned)
    # A: a dense array, or a sparse matrix' values, minor indices and pointers, which follow one another
    var dense_at = call.array("A")
    var data_at = call.array("A.data")
    var moving = dense_at if dense_at >= 0 else data_at
    var parts = List[Int]()
    var whole = List[Bool]()  # which of them are whole numbers
    var layout = 0
    var rows = 0
    var cols = 0
    if data_at >= 0:
        var told = call.at(SPARSE_NUMBERS)
        if told < 0:
            return False
        ref numbers = call.values[told].numbers
        layout = Int(numbers[0])
        rows = Int(numbers[1])
        cols = Int(numbers[2])
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            if call.array_keys[k] == "A.data":
                for j in range(3):  # small-loop(the matrix' three arrays)
                    parts.append(r.keep_input(call.array_inputs[k + j]))
                    whole.append(call.in_ids[call.array_inputs[k + j]])
                break
        var most = max(max(rows, cols), call.in_shapes[data_at].count())
        if r.wants(data_at) and most >= SPARSE_MOST:
            return False  # (places beyond the whole numbers a float32 holds)
    elif dense_at >= 0:
        parts.append(r.keep_input(dense_at))
    var x = r.keep_answer() if r.wants(moving) else -1
    var n = call.out_shape.count()
    var g = r.gradient()
    ref p = r.backward
    var feeds = List[Int]()
    var words = String("")
    if len(parts) == 1:
        feeds.append(p.transpose(parts[0]))
        words = rule_mark(String("A"), 0) + ", "
    elif len(parts) == 3:
        var swapped = layout == C_SPARSE_COO  # (a coordinate matrix is turned by exchanging its rows and columns)
        feeds = [parts[0], parts[2] if swapped else parts[1], parts[1] if swapped else parts[2]]
        words = String("\"A\": ") + sparse_marker(sparse_turned(layout), cols, rows, 0) + ", "
    feeds.append(p.reshape(g, [n]))
    words += rule_mark(String("b"), len(feeds) - 1) + hierarchy + _settings(call)
    var solved = p.call(String(_SOLVE), feeds, words, [n])
    var prices = solve_reached(p, solved, String("1-eq(i,0)"))
    var back = p.reshape(prices, call.in_shapes[b_at].dims())
    var pulled = -1
    if x >= 0 and data_at < 0:
        pulled = p.scale(p.matmul(p.reshape(prices, [n, 1]), p.reshape(x, [1, n])), Float32(-1))
    elif x >= 0:
        var count = call.in_shapes[data_at].count()
        var minor = p.values(parts[1], whole[1])
        var major = p.values(parts[2], whole[2])
        if layout != C_SPARSE_COO:
            major = program_lines(p, major, count)
        var down = _index(p, prices, [minor if layout == C_SPARSE_CSC else major], [count])
        var across = _index(p, x, [major if layout == C_SPARSE_CSC else minor], [count])
        pulled = p.scale(p.mul(down, across), Float32(-1))
    r.give(b_at, back)
    if pulled >= 0:
        r.give(moving, pulled)
    r.refuse_if(solve_status(r, String("1-eq(i,0)")), String("the solver did not converge"))
    return True


struct MultigridRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return MULTIGRID_RULE if name == _SOLVE else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == MULTIGRID_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if name == _SOLVE:
            return String(". Its rule serves the solution in b and in the stored values of A, given as A beside the hierarchy or alone; "
                          + "a hierarchy is words of the call and has no gradient")
        if name.endswith("_hierarchy") or name.startswith("sparse.linalg.multigrid_"):
            return String(". The setup of a hierarchy chooses which unknowns are coarse, which no derivative describes, and a solution "
                          + "does not depend on the choice: take the gradient of multigrid_solve(A, b, hierarchy=...) in A and b")
        return String("")

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PARTS

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PARTS

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return [String("x0")]

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return multigrid_rule(call, r, arguments)


def rule_rows_multigrid(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of multigrid's rules to one question of the rule door (module note)."""
    return rule_rows_of[MultigridRules](operation, ask, made)
