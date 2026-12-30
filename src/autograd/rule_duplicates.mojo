# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RULE'S PROGRAM COMPUTES EACH VALUE ONCE (lane w1194, 2026-12-30; ~/mojolearn-evidence/w1194/higher_order.md). A
derivative rule is a program of session operations, and one that is written by differentiating (autograd/
function_rule_state.mojo `rule_pull`; twice for the mixed derivatives a rule through a fit needs) states the same
intermediate again wherever a term needs it: the function's own inner values, an expression's under each of its partial
derivatives, a constant beside every use. `rule_values_once` leaves the first of equal nodes and reads it for the others.

AN EXPERIMENT, DEFAULT OFF: -D MOJOLEARN_GRAPH_RULE_VALUES_ONCE=1 (docs/apple-fast/EXPERIMENTS.md, "written, A/B owed"; an
`identical` build takes the define). THE WORDS ARE THE SAME: two nodes of one operation, one set of argument words and one
set of inputs, of an operation that declares OPD_REPEATABLE (autograd/op_declared.mojo: the same inputs give the same
output words, and it reads and writes nothing else), hold the same words; no node is moved, no sum is written in another
order, and nothing differentiates a rule's program, so no gradient's sum has other terms.

WHAT WRITES A VALUE. The graph passes keep off every value an operation may write in place (autograd/program_optimize.mojo
`_written_values`). In a rule's program the only such operations are public functions and estimators' methods as nodes, and
the arrays the library writes in place are the parameters and gradients an optimizer is given, which no rule calls; a
program that holds any other operation of undeclared lifetime is left as it is. Functions and methods themselves are never
made one: what they read beside their inputs (an estimator's state) is not in their words.

WHY NOT THE GRAPH PASS ITSELF. It lives with the passes of captured programs, which the session's own unit does not compile
(autograd/program_inference_metadata.mojo: an edit of a pass rebuilds the program units and no other); the key and the
comparison of two nodes are the one pair there is (autograd/program_tools.mojo `_node_key`, `_same_node`).

CARE: once per binding of a rule (a node, an output and a set of shapes), one look-up a node; nothing per backward and
nothing per element. State: none. Unsafe memory operations: none."""
from std.sys.compile import is_defined
from autograd.program import OpsProgram, PROGRAM_IN_IDS
from autograd.function_node_words import OPS_FUNCTION, OPS_FUNCTION_OUTPUT
from autograd.function_rules_build import rule_input, rule_node, rule_output
from autograd.op_declared import op_declares, op_lifetime, OPD_REPEATABLE, OPL_UNDECLARED
from autograd.program_tools import _node_key, _same_node

comptime RULE_VALUES_ONCE = is_defined["MOJOLEARN_GRAPH_RULE_VALUES_ONCE"]()


def _is_call(code: Int) -> Bool:
    return code == OPS_FUNCTION or code == OPS_FUNCTION_OUTPUT


def rule_values_once(mut p: OpsProgram) -> Int:
    """`p`, a rule's program, with each repeated value computed once; how many nodes went (0: `p` is as it was)."""
    var count = p.n_nodes()
    for k in range(count):  # small-loop(the program's nodes)
        var first = p.ints[p.i_at[k]] if p.i_at[k + 1] > p.i_at[k] else 0
        if (not _is_call(p.code[k]) and op_lifetime(p.code[k], p.a_at[k + 1] - p.a_at[k], p.f_at[k + 1] - p.f_at[k], first)
                == OPL_UNDECLARED):
            return 0
    var kept = OpsProgram()
    var refs = List[Int](capacity=p.n_in + count)
    for i in range(p.n_in):  # small-loop(the program's inputs)
        rule_input(kept, p.in_shapes[i], p.in_kinds[i] == PROGRAM_IN_IDS)
        refs.append(i)
    var newest = Dict[Int, Int]()  # a key: the last kept node that has it
    var older = List[Int]()  # a kept node: the kept node before it of the same key (-1: none)
    for k in range(count):  # small-loop(the program's nodes, in their order)
        var args = List[Int]()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(one node's operands)
            args.append(refs[p.args[j]])
        var found = -1
        var same_key = -1
        if (op_declares(p.code[k]) & OPD_REPEATABLE) != 0:
            var key = _node_key(p, k, args)
            same_key = newest.get(key, -1)
            found = same_key
            while found >= 0 and not _same_node(p, k, kept, found, args):  # small-loop(kept nodes of one key)
                found = older[found]
            if found < 0:
                newest[key] = kept.n_nodes()
        if found >= 0:
            refs.append(kept.n_in + found)
            continue
        older.append(same_key)
        var ints = List[Int]()
        for j in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(one node's words)
            ints.append(p.ints[j])
        var fs = List[Float32]()
        for j in range(p.f_at[k], p.f_at[k + 1]):  # small-loop(one node's words)
            fs.append(p.fs[j])
        refs.append(rule_node(kept, p.code[k], args, ints, fs))
    var gone = count - kept.n_nodes()
    if gone == 0:
        return 0
    for k in range(len(p.outs)):  # small-loop(the program's outputs)
        rule_output(kept, refs[p.outs[k]], p.out_shapes[k])
    swap(p, kept)
    return gone
