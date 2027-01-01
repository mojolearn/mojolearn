# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PULL OF A GRAPH THAT HOLDS CUSTOM NODES, RECORDED (lane w1261, 2026-12-31: these statements stood in
autograd/program_slots_push.mojo; lane w1401 moved them here unchanged but for BOUND, so that a Session's own second-order
operations (autograd/session_second.mojo, unit nnrt) and the doors on lent slots (autograd/program_slots_push.mojo and
program_slots_second.mojo, unit nnprogram) read one body, and neither unit's key follows the other's files).

WHY. No function of the library has a forward rule: a function node's derivative is its backward program
(autograd/nn_cbw.mojo: one custom node, CUSTOM + NN_CBW_TAG, whose rule is a captured program of session operations).
The tape's recorded backward (autograd/higher.mojo) knows tape kinds alone. What is here is the missing piece: a custom
node's rule RUN AS RECORDED OPERATIONS (`_rule_recorded`), where the first-order backward runs it unrecorded on a scratch
tape (`OpsSession._cbw_apply`).

  _pull_recorded[E, BOUND]   the pull of a seed through the graph of an output, every VJP a recorded operation
  _rule_recorded[E, BOUND]   one custom node's rule in it

BOUND, a compile-time word:
  False   a rule's saved tensors are CONSTANTS (leaves over the saved words). All a product J v needs: the pull is then
          differentiated in its SEED alone (the double pull). The statements lane w1261 wrote.
  True    A TRUE SECOND DERIVATIVE (lane w1401): each saved tensor is the tensor of the graph it is (`_saved_of_graph`:
          the node's own answer, or one of its inputs), so the recorded pull moves with the graph's inputs, and a
          backward of it is the derivative of the gradient: a Hessian's product, the gradient of a gradient.

WHAT IS SERVED: a graph every differentiated node of which is a tape kind the recorded backward knows
(autograd/higher.mojo `lower_vjp`: the arithmetic, the elementary maps, matmul, the sums, reshape, transpose, clamp) or a
function node whose rule's backward program is built of such operations and of function nodes that have a rule (a
function node inside a rule is bound with its own rule here, so a second backward passes through it).
WHAT IS REFUSED, in the engine's own words: a node of a kind with a first-order rule only
(autograd/higher_ops.mojo `higher_refusal`), a function without a rule (its backward program's one node raises, naming
it), a custom operation of several outputs, a rule that reads a layer's state; and with BOUND a rule that reads a
further output of its call (`_saved_of_graph`, naming the function).

THE WALK IS autograd/higher.mojo `backward_recorded_to`'s (reverse creation order, the first contribution a node's
gradient and each later one added to it: the canonical order), with the custom node's case; every tape kind goes to
that module's `lower_vjp`. It writes no leaf's stored gradient.

CARE: reached by a call that asks a product J v or a second derivative, never by a first-order backward. Once a call:
a copy of each custom node's record and bound operation (host words, once a node). STATE: none beyond the session's.
UNSAFE MEMORY OPERATIONS: the pointers made from a record's saved storage (tape storage of the call's graph; BOUND
makes none: it takes the graph's own tensors), none kept after the call."""
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.higher import lower_vjp
from autograd.higher_import import import_recorded  # lane w1301
from autograd.higher_rankn import rankn_recorded  # lane w1301c
from autograd.higher_ops import higher_refusal
from autograd.layers import LAYER_NORM
from autograd.nn_cbw import NN_CBW_TAG, CbwOp, CbwRecord
from autograd.ops import CUSTOM, LEAF
from autograd.ops_api import OpsSession
from autograd.program import same_shape, shape_text
from autograd.tape import Tensor


def _node_function[E: Exec & Movable & Deinitable](s: OpsSession[E], node: Int) -> String:
    """The public function whose answer the custom node `node` of the recorded graph carries, "a custom operation" where
    the node is none's (Session.custom_op). On the way to a refusal alone: one walk of the session's live tensors."""
    for slot in range(len(s.live)):  # small-loop(the session's tensors, on the way to an error)
        if not s.live[slot] or s.tensors[slot]._index != node or s.tensors[slot]._generation != s.tape._generation:
            continue
        var ri = s.fnn.record_of(slot, s.generation[slot])
        if ri >= 0:
            return String("the function '") + s.fnn.records[ri].name + "'"
    return String("a custom operation")


def _saved_of_graph[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], node: Int, op: CbwOp, rec: CbwRecord, j: Int,
) raises -> Int:
    """SAVED TENSOR j OF A CUSTOM NODE AS THE TENSOR OF THE GRAPH IT IS (lane w1401; module note, BOUND): a temporary
    handle of
      the node's own tensor     where the rule kept the operation's answer (`RuleBuild.keep_answer`: saved entry 0, or
                                the forward output that is the answer's own reference)
      the node's input i        where the rule kept that input unchanged (`RuleBuild.keep_input`: a forward output that
                                is the forward's input i)
      a constant leaf           where the saved words are whole numbers (a place, a count, a mask: nothing moves with
                                the inputs between their jumps)
    so the recorded backward program moves with the node's inputs, and a backward of it is a second derivative. REFUSED
    in words, naming the function: a saved tensor the FORWARD PROGRAM computed (another output of the same call:
    `RuleBuild.keep_output`, `keep_kept`): it depends on the inputs through the function, and the rule that keeps it
    states no derivative of it; as a constant it would drop a term of the second derivative without a word. Once a
    saved tensor of a custom node of a call that asks a second derivative."""
    if rec.saved_words[j]:
        return s._leaf(FP(unsafe_from_address=rec.saved[j]), rec.saved_shapes[j], True)
    var which = op.saved[j]
    var origin = op.forward.outs[which]
    var here = s.tape._nodes[node]
    var bound_to = -1
    if which < op.n_out or origin == op.forward.outs[0]:
        bound_to = node
    elif origin >= 0 and origin < op.forward.n_in and origin < here.count:
        bound_to = s.tape._parents[here.start + origin]
    if bound_to < 0:
        raise Error("ValueError: a second derivative through " + _node_function(s, node)
                    + " is not served: its derivative rule reads a further output of the same call (saved tensor "
                    + String(j) + "), which moves with the inputs and whose own derivative the rule does not state, so "
                    + "the rule's derivative is not known. The first derivative and products J v are served; take the "
                    + "second derivative by differences of the gradient (differentiate.jacobian of the gradient's "
                    + "program)")
    var t = s.tape._handle(bound_to)
    if not s.tape.shape_of(t).same(rec.saved_shapes[j]):
        t = s.tape.view_nd(s.ex, t, rec.saved_shapes[j])
    return s._add(t, 0, False, 0)


def _rule_recorded[E: Exec & Movable & Deinitable, BOUND: Bool = False](
    mut s: OpsSession[E], node: Int, ri: Int, upstream: Tensor, mut temps: List[Int], mut edges: List[Int],
    mut made: List[Tensor],
) raises:
    """The rule of custom node `node` (record `ri`) as RECORDED operations of the session's tape: its backward program
    over the saved tensors and the incoming gradient `upstream` (a tensor of the graph), each node through
    `_program_op` with recording on. Into `edges` and `made`: the node's input of each gradient and that gradient as a
    tensor of the graph. The statements of `OpsSession._cbw_run_backward`, less its scratch tape and its copies out.
    The record and the bound operation are COPIED: a function node of the backward program may bind and run a custom
    operation of its own while this runs, which appends to both lists. Once a custom node of a call.
    BOUND (module note): False, the saved tensors are constants; True, each is the tensor of the graph it is
    (`_saved_of_graph`). The False form compiles to the statements it had."""
    if ri < 0 or ri >= len(s.cbw.records) or s.cbw.records[ri].node != node:
        raise Error("ValueError: custom: the recorded graph no longer holds this custom operation's saved "
                    + "tensors; run its forward again")
    var rec = s.cbw.records[ri].copy()
    var op = s.cbw.ops[rec.op].copy()
    if op.n_out != 1:
        comptime if BOUND:
            raise Error("ValueError: a second derivative through a custom operation of " + String(op.n_out)
                        + " outputs is not served: its rule is run again for a second derivative only where it "
                        + "answers one output")
        else:
            raise Error("ValueError: a product with the Jacobian of a program (J v) through a custom operation of "
                        + String(op.n_out) + " outputs is not served: its rule is run again for a second derivative only "
                        + "where it answers one output; ask the Jacobian by rows")
    if rec.state_record >= 0:
        comptime if BOUND:
            raise Error("ValueError: a second derivative through a layer whose rule reads its state is not served")
        else:
            raise Error("ValueError: a product with the Jacobian of a program (J v) through a layer whose rule reads its "
                        + "state is not served; ask the Jacobian by rows")
    var values = List[Int](capacity=op.backward.n_in + op.backward.n_nodes())
    for j in range(len(rec.saved)):  # driver-loop: over the saved tensors (a leaf each, no data; BOUND: a handle each)
        var h: Int
        comptime if BOUND:
            h = _saved_of_graph(s, node, op, rec, j)
        else:
            h = s._leaf(FP(unsafe_from_address=rec.saved[j]), rec.saved_shapes[j], rec.saved_words[j])
        temps.append(h)
        values.append(h)
    var g = upstream
    if not s.tape.shape_of(g).same(rec.out_shapes[0]):
        g = s.tape.view_nd(s.ex, g, rec.out_shapes[0])
    var hg = s._add(g, 0, False, 0)
    temps.append(hg)
    values.append(hg)
    var args = List[Int]()
    for k in range(op.backward.n_nodes()):  # driver-loop: over the backward program's nodes
        args.clear()
        for j in range(op.backward.a_at[k], op.backward.a_at[k + 1]):  # small-loop(args: a node's input refs)
            args.append(values[op.backward.args[j]])
        var h = s._program_op(k, op.backward.code[k], args, op.b_ints[k], op.b_fs[k])
        temps.append(h)
        values.append(h)
    for j in range(len(op.grad_inputs)):  # driver-loop: over the differentiable inputs
        var i = op.grad_inputs[j]
        var h = values[op.backward.outs[j]]
        var sh = s.shape_nd(h)
        if not same_shape(sh, rec.in_shapes[i]):
            raise Error("ValueError: custom: the backward program's gradient " + String(j) + " has shape "
                        + shape_text(sh) + " at run time; input " + String(i) + " has shape "
                        + shape_text(rec.in_shapes[i]))
        if s.int_words[s._slot(h)]:
            raise Error("ValueError: custom: the backward program's gradient " + String(j)
                        + " holds integer words, not float values")
        edges.append(i)
        made.append(s.tensor(h))


def _pull_recorded[E: Exec & Movable & Deinitable, BOUND: Bool = False](
    mut s: OpsSession[E], output: Tensor, seed: Tensor, mut temps: List[Int],
) raises -> List[Int]:
    """The pull of `seed` (the output's shape) through the graph of `output`, RECORDED: by node of the graph as it stood
    at the call, the node that holds its gradient (-1: none reaches it). Module note THE WALK. BOUND: `_rule_recorded`'s
    (a custom node's saved tensors are the graph's own: the recorded pull is a function of the inputs too)."""
    var root = s.tape._check(output)
    var s_at = s.tape._check(seed)
    var active = List[Bool]()
    var consumers = List[Int]()
    s.tape._mark_active(root, active, consumers)
    # the refusals of a kind before any launch (a tape kind below CUSTOM without a recorded rule is `lower_vjp`'s)
    for i in range(root + 1):  # driver-loop: over graph nodes
        if not active[i]:
            continue
        var kind = s.tape._nodes[i].op
        if kind >= CUSTOM and kind != CUSTOM + NN_CBW_TAG and kind != CUSTOM + LAYER_NORM:
            # lane w1301: an import-family elementwise node with a recorded form goes to `lower_vjp` as a tape kind does
            # (lane w1301c: and so does a node of the rank-N family, autograd/higher_rankn.mojo)
            if not import_recorded(kind, s.tape._nodes[i].saved) and not rankn_recorded(kind):
                raise Error(higher_refusal(kind))
    var grad_node = List[Int](length=len(s.tape._nodes), fill=-1)
    grad_node[root] = s_at
    var edges = List[Int]()
    var made = List[Tensor]()
    for reverse in range(root + 1):  # driver-loop: over graph nodes, reverse creation order
        var i = root - reverse
        if not active[i]:
            continue
        var n = s.tape._nodes[i]
        if n.op == LEAF:
            continue
        if grad_node[i] < 0:
            raise Error("autograd: internal: an active node has no recorded gradient")
        var upstream = s.tape._handle(grad_node[i])
        edges.clear()
        made.clear()
        if n.op == CUSTOM + NN_CBW_TAG:
            _rule_recorded[E, BOUND](s, i, n.saved.i0, upstream, temps, edges, made)
        else:
            for edge in range(n.count):  # driver-loop: over node inputs
                if not active[s.tape._parents[n.start + edge]]:
                    continue
                edges.append(edge)
                made.append(lower_vjp(s.tape, s.ex, i, upstream, edge))
        for j in range(len(edges)):  # driver-loop: over the node's contributions
            if edges[j] >= n.count:
                continue
            var parent = s.tape._parents[n.start + edges[j]]
            if not active[parent]:
                continue
            var c = made[j]
            var parent_shape = s.tape._shapes[parent]
            if not s.tape.shape_of(c).same(parent_shape):
                c = s.tape.view_nd(s.ex, c, parent_shape)
            # the canonical order: the first contribution is the gradient, later ones are added to it
            if grad_node[parent] < 0:
                grad_node[parent] = c._index
            else:
                grad_node[parent] = s.tape.add(s.ex, s.tape._handle(grad_node[parent]), c)._index
    return grad_node^
