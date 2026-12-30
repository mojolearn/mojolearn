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
order, and nothing differentiates a rule's program, so no gradient's sum has other terms. Two equal values that ONE
operation reads stay two (`_read_together`), but for the four elementwise pairs.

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
from autograd.op_declared import op_declares, op_lifetime, OPD_CHAIN_PAIR, OPD_REPEATABLE, OPL_SHARES, OPL_UNDECLARED
from autograd.program_tools import _node_key, _same_node

comptime RULE_VALUES_ONCE = is_defined["MOJOLEARN_GRAPH_RULE_VALUES_ONCE"]()


def _is_call(code: Int) -> Bool:
    return code == OPS_FUNCTION or code == OPS_FUNCTION_OUTPUT


def _life(p: OpsProgram, k: Int) -> Int:
    """What node k declares of its operands' storage (autograd/op_declared.mojo `op_lifetime`)."""
    var first = p.ints[p.i_at[k]] if p.i_at[k + 1] > p.i_at[k] else 0
    return op_lifetime(p.code[k], p.a_at[k + 1] - p.a_at[k], p.f_at[k + 1] - p.f_at[k], first)


def _beneath(p: OpsProgram, value: Int) -> Int:
    """The value whose words node value `value` may share (a view's operand), -1 for none."""
    var node = value - p.n_in
    if p.a_at[node + 1] == p.a_at[node] or _life(p, node) != OPL_SHARES:
        return -1
    return p.args[p.a_at[node]]


def _read_together(p: OpsProgram, refs: List[Int]) -> Int:
    """A node of `p` that may not go, -1 for none: an operation that read two storages does not read one twice (a loss
    copies a target that is its prediction's own words, cross entropy refuses codes that are its logits). The four
    elementwise pairs bind one buffer once and may. Two operands meet where one value stands for two different ones of
    what each may share the words of; the later of the two is answered. `refs`: by value, the value that stands for it."""
    for k in range(p.n_nodes()):  # small-loop(the program's nodes)
        if (op_declares(p.code[k]) & OPD_CHAIN_PAIR) != 0:
            continue
        for i in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(one node's operands)
            for j in range(p.a_at[k], i):  # small-loop(the operands before it)
                var u = p.args[i]
                while u >= p.n_in:  # small-loop(a chain of views)
                    var v = p.args[j]
                    while v >= p.n_in:  # small-loop(a chain of views)
                        if u != v and refs[u] == refs[v]:
                            return max(u, v) - p.n_in
                        v = _beneath(p, v)
                    u = _beneath(p, u)
    return -1


def rule_values_once(mut p: OpsProgram) -> Int:
    """`p`, a rule's program, with each repeated value computed once; how many nodes went (0: `p` is as it was). Where one
    operation would then read one storage for two (`_read_together`), the later value stays and the merge is made again:
    each turn keeps one node more, and a program without such an operation takes one."""
    var count = p.n_nodes()
    for k in range(count):  # small-loop(the program's nodes)
        if not _is_call(p.code[k]) and _life(p, k) == OPL_UNDECLARED:
            return 0
    var stays = List[Bool](length=count, fill=False)
    for _ in range(count + 1):  # small-loop(a turn a node that stays: none for most programs)
        var refs = List[Int](capacity=p.n_in + count)
        var kept = _merged(p, stays, refs)
        var gone = count - kept.n_nodes()
        if gone == 0:
            return 0
        var apart = _read_together(p, refs)
        if apart >= 0:
            stays[apart] = True
            continue
        swap(p, kept)
        return gone
    return 0


def _merged(p: OpsProgram, stays: List[Bool], mut refs: List[Int]) -> OpsProgram:
    """`p` with each node that equals an earlier one gone, but the ones `stays` marks; `refs` (empty at the call): by value
    of `p`, its value here."""
    var count = p.n_nodes()
    var kept = OpsProgram()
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
        if (op_declares(p.code[k]) & OPD_REPEATABLE) != 0 and not stays[k]:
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
    for k in range(len(p.outs)):  # small-loop(the program's outputs)
        rule_output(kept, refs[p.outs[k]], p.out_shapes[k])
    return kept^
