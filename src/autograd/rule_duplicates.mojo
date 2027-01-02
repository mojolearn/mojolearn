# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RULE'S PROGRAM COMPUTES EACH VALUE ONCE (lane w1194, 2026-12-30; ~/mojolearn-evidence/w1194/higher_order.md). A
derivative rule is a program of session operations, and one that is written by differentiating (autograd/
function_rule_state.mojo `rule_pull`; twice for the mixed derivatives a rule through a fit needs) states the same
intermediate again wherever a term needs it: the function's own inner values, an expression's under each of its partial
derivatives, a constant beside every use. `rule_values_once` leaves the first of equal nodes and reads it for the others.

THE DEFAULT in every build (it removes work only; the off switch is -D MOJOLEARN_GRAPH_RULE_VALUES_ONCE_OFF=1:
docs/apple-fast/EXPERIMENTS.md). WHY WITHOUT A MEASUREMENT (the read of lane w1201; class R of the graph passes, as the
captured programs' own duplicate pass is): (1) a node goes only where an earlier node is the same OPD_REPEATABLE operation
(autograd/op_declared.mojo: the same inputs give the same output words, and it reads and writes nothing else) on the same
argument words and the same inputs, none of them words anything may write in place: its words are the earlier node's.
(2) The nodes left are the program's own, unchanged, in their order; none is added, no kernel is new, no sum is written in
another order, and nothing differentiates a rule's program, so no gradient's sum has other terms. (3) No operation comes
to read one storage for two (`_read_together`), but the four elementwise pairs, which bind one buffer once.

WHAT WRITES A VALUE. The graph passes keep off every value an operation may write in place (autograd/program_optimize.mojo
`_written_values`). In a rule's program the only operations of undeclared lifetime that are let through are public
functions and estimators' methods as nodes; the arrays the library writes in place are the parameters and gradients an
optimizer is given, which no rule calls, but the pass does not lean on that: every operand of such a node, what it is a
view of, every view of those words and every node that reads any of them stays as it is (`rule_values_once`, the walk
before the merge). A program that holds any other operation of undeclared lifetime, or a STATE parameter, is left as it
is. Functions and methods themselves are never made one: what they read beside their inputs (an estimator's state) is not
in their words.

PARAMETERS AND 64-BIT LITERALS (lane w1453, 2027-01-02; lane S13a's tasks 1 and 2; ON with the pass, no switch of its own).
A captured program with constant tensors (its parameters) or with numbers float32 does not hold was returned as it was,
so a saved program that is lowered outside a session (usermodel/lower.mojo) computed its repeated values again. WHY
THEY ARE SERVED WITHOUT A MEASUREMENT, the same three reasons as the pass itself: a WEIGHT parameter is a value nothing
in the program writes unless a call of undeclared lifetime is given it, which the walk before the merge follows for a
parameter as for an input (`written`, by value with the parameters first); the merged program carries the same
parameters under the same references; and two nodes are one only where their float words AND the numbers kept beside
them are equal (`_same_numbers`), so a 64-bit evaluation reads what it read. The nodes left are the program's own, in
their order; a kept node's numbers move with its float words (ascending still).

LANE w1251 (Fable, 2026-12-31), THE THIRD READING, AND WHAT IT CUT AND GAVE. The second judge left this pass on "not
re-read"; read through against its counter-examples (~/mojolearn-evidence/w1251/rule_values_once.md):
  A RULE'S PROGRAM IS RUN WITHOUT A GRAPH AND HANDS NO STORAGE BACK. autograd/ops_api.mojo `_cbw_apply` runs it on the
    session's scratch tape under no_grad, every node's handle held to the end of the call (`_drop_temps`), and a recorded
    backward through a custom rule is refused by name (`cbw_first_order`): so no gradient's sum, no second backward, no
    retained graph and no lifetime can see a merge (a merged program holds one value fewer, never one longer). The guard's
    program is run the same way (`_function_guard`). Which inputs a rule differentiates (`needs`) is a part of the
    binding's signature (`_function_bound`), so a merged program is never read for another set of asked gradients.
  THE HOLE (a counter-example by reading, closed here). A call may answer an operand ITSELF (autograd/op_declared.mojo,
    codes 310 and 311): v = F(x) is then x's words. Of e1 = exp(v), a call that writes x in place, and e2 = exp(v), the
    walk before the merge marked x written (an operand of both calls) but not v (a call's value is no view by the
    operations' table), so e1 and e2 were made one across the write. Now the merge starts anew behind every call that may
    write (`_merged`: the planner's own rule, autograd/program_optimize.mojo `_merge_equal`): no node behind such a call
    is one before it, whatever shares whose words.
  ONE STATEMENT OF WHAT A CALL DECLARES. A call's lifetime is read from its own words (autograd/op_declared.mojo
    `op_function_lifetime`, the planner's source and the catalog's): one that marks no tensor "@inplace" and takes no
    "@state" writes no operand, so its operands are no longer counted as written and the nodes that read them may be
    made one, as the planner makes them one around such a call. -D MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF=1 (the planner's
    switch, read here too: the two are one switch) reads every call as a writer again.

WHY NOT THE GRAPH PASS ITSELF. It lives with the passes of captured programs, which the session's own unit does not compile
(autograd/program_inference_metadata.mojo: an edit of a pass rebuilds the program units and no other); the key and the
comparison of two nodes are the one pair there is (autograd/program_tools.mojo `_node_key`, `_same_node`).

CARE: once per binding of a rule (a node, an output and a set of shapes), one look-up a node; nothing per backward and
nothing per element. State: none. Unsafe memory operations: none."""
from std.sys.compile import is_defined
from autograd.program import OpsProgram, PROGRAM_IN_IDS, PROGRAM_PARAM_WEIGHT
from autograd.function_node_words import OPS_FUNCTION, OPS_FUNCTION_OUTPUT
from autograd.function_rules_build import rule_input, rule_node, rule_output
from autograd.op_declared import op_declares, op_lifetime, OPD_CHAIN_PAIR, OPD_REPEATABLE, OPL_SHARES, OPL_UNDECLARED
# lane w1251: what a call declares, from its own words (the module note, ONE STATEMENT OF WHAT A CALL DECLARES)
from autograd.op_declared import op_function_lifetime, OPL_LENDS
from autograd.program_tools import _node_key, _same_node

comptime RULE_VALUES_ONCE = not is_defined["MOJOLEARN_GRAPH_RULE_VALUES_ONCE_OFF"]()
#: the planner's switch (autograd/program_optimize.mojo GRAPH_FUNCTION_DECLARED: the same define, read here because the
#: session's unit does not compile the passes): a call's lifetime is read from its own words
comptime RULE_CALLS_DECLARED = not is_defined["MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF"]()


def _is_call(code: Int) -> Bool:
    return code == OPS_FUNCTION or code == OPS_FUNCTION_OUTPUT


def _life(p: OpsProgram, k: Int) -> Int:
    """What node k declares of its operands' storage (autograd/op_declared.mojo `op_lifetime`; a call: its own words,
    `op_function_lifetime`; one more output of a call writes nothing and is held with the call)."""
    comptime if RULE_CALLS_DECLARED:
        if p.code[k] == OPS_FUNCTION:
            return op_function_lifetime(p.ints, p.i_at[k], p.i_at[k + 1])
        if p.code[k] == OPS_FUNCTION_OUTPUT:
            return OPL_LENDS
    var first = p.ints[p.i_at[k]] if p.i_at[k + 1] > p.i_at[k] else 0
    return op_lifetime(p.code[k], p.a_at[k + 1] - p.a_at[k], p.f_at[k + 1] - p.f_at[k], first)


#: no value: below every reference (a parameter's is negative, -(j + 1): lane w1453, -1 was "none" while a program
#: with a parameter was left as it was)
comptime _NO_VALUE = -(1 << 40)


def _beneath(p: OpsProgram, value: Int) -> Int:
    """The value whose words node value `value` may share (a view's operand; a parameter's reference where it is a view
    of one), `_NO_VALUE` for none."""
    var node = value - p.n_in
    if p.a_at[node + 1] == p.a_at[node] or _life(p, node) != OPL_SHARES:
        return _NO_VALUE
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
    # lane w1453 (lane S13a's tasks 1 and 2): A PROGRAM WITH PARAMETERS AND WITH 64-BIT LITERALS IS SERVED (it was left
    # as it was). A parameter is a value like an input: its reference is negative, kept as it is by the merge, and the
    # merged program carries the parameters themselves (`_merged`). Two nodes whose float words are equal are one only
    # where the numbers those words were rounded from are equal too (`_same_numbers`), and a kept node's numbers stand at
    # its float words' new places. STILL LEFT AS IT IS: a program that carries a STATE parameter (a step writes it in
    # place between two reads that look the same).
    var n_params = len(p.params)
    for j in range(n_params):  # small-loop(the program's parameters)
        if p.param_kind(j) != PROGRAM_PARAM_WEIGHT:
            return 0
    for k in range(count):  # small-loop(the program's nodes)
        if not _is_call(p.code[k]) and _life(p, k) == OPL_UNDECLARED:
            return 0
    var stays = List[Bool](length=count, fill=False)
    # by value, a parameter's first (value v stands at v + n_params; parameter j, whose reference is -(j + 1), at
    # n_params - 1 - j): words a function or a method as a node may write in place (its operands, and what they are
    # views of)
    var written = List[Bool](length=n_params + p.n_in + count, fill=False)
    for k in range(count):  # small-loop(the program's nodes)
        if _life(p, k) != OPL_UNDECLARED:
            continue
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(one node's operands)
            var u = p.args[j]
            while u >= -n_params:  # small-loop(a chain of views; it ends at an input, a parameter or `_NO_VALUE`)
                written[u + n_params] = True
                u = _beneath(p, u) if u >= p.n_in else _NO_VALUE
    # a view of such words holds them too; a node that reads them is not the node that read them before the write
    for k in range(count):  # small-loop(the program's nodes, in their order)
        var reads = written[n_params + p.n_in + k]
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(one node's operands)
            if written[p.args[j] + n_params]:
                reads = True
                if j == p.a_at[k] and _life(p, k) == OPL_SHARES:
                    written[n_params + p.n_in + k] = True
        if reads:
            stays[k] = True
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
    kept.live = p.live
    kept.out_ids = p.out_ids.copy()  # (per output, and the outputs stay the outputs)
    # lane w1453: the parameters are the merged program's too, and a reference to one (negative) is kept as it is
    kept.params = p.params.copy()
    kept.param_shapes = p.param_shapes.copy()
    kept.param_kinds = p.param_kinds.copy()
    for i in range(p.n_in):  # small-loop(the program's inputs)
        rule_input(kept, p.in_shapes[i], p.in_kinds[i] == PROGRAM_IN_IDS)
        refs.append(i)
    var newest = Dict[Int, Int]()  # a key: the last kept node that has it
    var older = List[Int]()  # a kept node: the kept node before it of the same key (-1: none)
    var number = 0  # the first of p's kept numbers not yet passed (`p.literals`: by float word, ascending)
    var numbers = len(p.literals.at)
    # lane w1456 (lane S10c's doubt): the numbers kept beside the CONSTANTS (autograd/program_literals.mojo: indices under
    # 0, counted over the parameters, which are the merged program's in p's order) are carried as they are, first.
    # Before, the walk below passed them by and a merged program read its constants' float32 words
    while number < numbers and p.literals.at[number] < 0:  # small-loop(the constants' kept numbers)
        kept.literals.at.append(p.literals.at[number])
        kept.literals.value.append(p.literals.value[number])
        number += 1
    for k in range(count):  # small-loop(the program's nodes, in their order)
        var args = List[Int]()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(one node's operands)
            var rf = p.args[j]
            args.append(refs[rf] if rf >= 0 else rf)
        # node k's own numbers: p.literals[first_number .. number)
        while number < numbers and p.literals.at[number] < p.f_at[k]:  # small-loop(the program's numbers)
            number += 1
        var first_number = number
        while number < numbers and p.literals.at[number] < p.f_at[k + 1]:  # small-loop(the same)
            number += 1
        var found = -1
        var same_key = -1
        # lane w1251 (the module note, THE HOLE): a call that may write in place: no node behind it is one of those
        # before it (a call's own value may be its operand's words, which the walk before the merge does not follow).
        # One declaration read a node, once a binding; every other operation of undeclared lifetime left the program
        # as it was before this is reached
        if _is_call(p.code[k]) and _life(p, k) == OPL_UNDECLARED:
            newest.clear()
        if (op_declares(p.code[k]) & OPD_REPEATABLE) != 0 and not stays[k]:
            var key = _node_key(p, k, args)
            same_key = newest.get(key, -1)
            found = same_key
            while found >= 0 and not (_same_node(p, k, kept, found, args)
                                      and _same_numbers(p, k, first_number, number, kept, found)):  # small-loop(kept nodes of one key)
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
        # (its numbers at its float words' new places: ascending, as the nodes are kept in their order)
        var moved = len(kept.fs) - p.f_at[k]
        for e in range(first_number, number):  # small-loop(one node's numbers)
            kept.literals.at.append(p.literals.at[e] + moved)
            kept.literals.value.append(p.literals.value[e])
        refs.append(rule_node(kept, p.code[k], args, ints, fs))
    for k in range(len(p.outs)):  # small-loop(the program's outputs)
        var answer = p.outs[k]
        rule_output(kept, refs[answer] if answer >= 0 else answer, p.out_shapes[k])
    return kept^


def _same_numbers(p: OpsProgram, k: Int, first: Int, stop: Int, kept: OpsProgram, found: Int) -> Bool:
    """Whether node k of `p`, whose kept numbers are p.literals[first .. stop), and node `found` of `kept`, whose float
    WORDS are equal (`_same_node`), were rounded from the same numbers: each float word of the one that has a number
    beside it has the same number beside the other's (lane w1453: 0.1 and float32's 0.1 given as itself are one word
    and two numbers, and a 64-bit evaluation reads the numbers). One test where neither program keeps a number; else a
    walk of `kept`'s few numbers a compared pair, once a binding or a transform."""
    var kept_numbers = len(kept.literals.at)
    if stop == first and kept_numbers == 0:
        return True
    var from_word = kept.f_at[found]
    var to_word = kept.f_at[found + 1]
    var own = 0
    for e in range(kept_numbers):  # small-loop(the kept program's numbers: a handful)
        var at = kept.literals.at[e]
        if at < from_word or at >= to_word:
            continue
        # the same word of node k must hold the same number
        var matched = False
        for i in range(first, stop):  # small-loop(one node's numbers)
            if p.literals.at[i] - p.f_at[k] == at - from_word:
                matched = p.literals.value[i] == kept.literals.value[e]
        if not matched:
            return False
        own += 1
    return own == stop - first
