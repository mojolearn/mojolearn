# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""J v OF A PROGRAM REPLAYED ON LENT SLOTS (lane w1261, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): the
product of a program's Jacobian with a direction in its variables, for the solvers that need that product and not the
matrix (a Krylov solve's products; a Jacobian by columns where the variables are few and the outputs many).

WHY IT IS A DOUBLE PULL. No function of the library has a forward rule: a function node's derivative is its backward
program (autograd/nn_cbw.mojo: one custom node, CUSTOM + NN_CBW_TAG, whose rule is a captured program of session
operations). The pull u -> J^T u is linear in u, so J v is the gradient in u of sum(J^T u * v): a pull of the pull
(Session.jvp's identity, autograd/ops_api.mojo). Session.jvp refuses a graph that holds a custom node, because the
tape's recorded backward (autograd/higher.mojo) knows tape kinds alone. What is added here is the one missing piece: a
custom node's rule RUN AS RECORDED OPERATIONS (`_rule_recorded`), where the first-order backward runs it unrecorded on a
scratch tape (`OpsSession._cbw_apply`).

  program_slots_push   one recorded replay of the program at the lent inputs; the pull of a seed w recorded
                       (`_pull_recorded`); then, a direction, one first-order backward of sum(J^T w * v) asked about w
                       alone, whose gradient in w is J v, copied into its lent destination

WHAT IS SERVED: a program every differentiated node of which is a tape kind the recorded backward knows
(autograd/higher.mojo `lower_vjp`: the arithmetic, the elementary maps, matmul, the sums, reshape, transpose, clamp) or a
function node whose rule's backward program is built of such operations and of function nodes that have a rule (a
function node inside a rule that reads the incoming gradient is bound with its own rule here, so the second backward
passes through it).
WHAT IS REFUSED, in the engine's own words: a node of a kind with a first-order rule only
(autograd/higher_ops.mojo `higher_refusal`), a function without a rule (its backward program's one node raises, naming
it), a custom operation of several outputs, a rule that reads a layer's state. A caller that can take the matrix by rows
then pulls it (usermodel/jacobian.mojo decides once a solve).

A TRUE SECOND DERIVATIVE (lane w1401; autograd/program_slots_second.mojo is its caller). J v differentiates the pull in
its SEED, so a rule's saved tensors may stand as constants. The derivative of the pull in the program's INPUTS (a
Hessian's product, the gradient of a gradient) needs the recorded rule to move with them: `_rule_recorded[E, True]` binds
each saved tensor to the tensor of the graph it is (`_saved_of_graph`: the node's own answer, or one of its inputs). A
first-order pull and a product J v take the False form, which is the statements they ran: nothing is bound, tested or
allocated for them.

THE WALK IS autograd/higher.mojo `backward_recorded_to`'s (reverse creation order, the first contribution a node's
gradient and each later one added to it: the canonical order), with the custom node's case; every tape kind goes to
that module's `lower_vjp`. It writes no leaf's stored gradient: the graph is this call's own scratch tape.

THE SAME BITS FOR A DIRECTION WHATEVER THE OTHERS ARE: the recorded pull is made once and reads no direction; each
direction is copied into the one buffer the product sum(g * v) reads and one backward is run from nothing
(accumulate False), so direction p's answer is the words a call with that direction alone writes.

CARE: reached only by a VJP on the library's own slots whose seed record carries OWN_PUSHES (one bit test more a VJP on
lent slots: autograd/session_program_member.mojo `_program_slots_vjp`; a caller's vjp_if on host arrays tests nothing).
Once a call: the replay, the recorded pull (a copy of each custom node's record and bound operation: host words, once a
node), and a direction: one device copy an asked input, one backward, one copy out. STATE: none beyond the session's.
UNSAFE MEMORY OPERATIONS: the pointers made from the lent addresses and from a record's saved storage (tape storage of
this call's graph), none kept after the call."""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_FILL
from autograd.asked_gradients import AskedOnly
from autograd.control_replay_metadata import ControlReplay
from autograd.higher import lower_vjp
from autograd.higher_import import import_recorded  # lane w1301
from autograd.higher_rankn import rankn_recorded  # lane w1301c
from autograd.higher_ops import higher_refusal
from autograd.import_rules import ImportRules
from autograd.layers import LAYER_NORM
from autograd.nn_cbw import NN_CBW_TAG, CbwOp, CbwRecord
from autograd.ops import CUSTOM, LEAF
from autograd.ops_api import OpsSession, ops_session
from autograd.program import same_shape, shape_text
from autograd.program_control_grad import ControlVjpState, control_vjp_release, replay_handles
from autograd.program_slots import (
    LentSlot, _slot_copy, _slot_publish, _slots_back, _slots_inputs, _slots_name, slots_lend,
)
from autograd.session_layer_rules import LayerRules
from autograd.tape import Tape, Tensor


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
    """SAVED TENSOR j OF A CUSTOM NODE AS THE TENSOR OF THE GRAPH IT IS (lane w1401; module note A TRUE SECOND
    DERIVATIVE): a temporary handle of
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
        raise Error("ValueError: a second derivative of a program through " + _node_function(s, node)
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
    BOUND (a compile-time word; lane w1401): False, the saved tensors are CONSTANTS (leaves over the saved words), which
    is all a product J v needs: the pull is differentiated in its seed alone. True, each saved tensor is the tensor of
    the graph it is (`_saved_of_graph`), for a derivative of the pull in the node's inputs. The False form compiles to
    the statements it had."""
    if ri < 0 or ri >= len(s.cbw.records) or s.cbw.records[ri].node != node:
        raise Error("ValueError: custom: the recorded graph no longer holds this custom operation's saved "
                    + "tensors; run its forward again")
    var rec = s.cbw.records[ri].copy()
    var op = s.cbw.ops[rec.op].copy()
    if op.n_out != 1:
        comptime if BOUND:
            raise Error("ValueError: a second derivative of a program through a custom operation of "
                        + String(op.n_out) + " outputs is not served: its rule is run again for a second derivative "
                        + "only where it answers one output")
        else:
            raise Error("ValueError: a product with the Jacobian of a program (J v) through a custom operation of "
                        + String(op.n_out) + " outputs is not served: its rule is run again for a second derivative only "
                        + "where it answers one output; ask the Jacobian by rows")
    if rec.state_record >= 0:
        comptime if BOUND:
            raise Error("ValueError: a second derivative of a program through a layer whose rule reads its state is "
                        + "not served")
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


def _fill_slot[E: Exec](mut ex: E, address: Int, n: Int, value: Float32) raises:
    """n float32 words at `address` made `value` where the executor runs, queued."""
    if n <= 0:
        return
    var a = Args()
    a.p0 = FP(unsafe_from_address=address)
    a.f0 = value
    ex.launch[OP_FILL](a, n)


def program_slots_push[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, inputs: List[LentSlot], direction: LentSlot, value: LentSlot, gradients: List[LentSlot],
    pushes: Int, step: Int, stride: Int,
) raises:
    """`pushes` products J v of program `pid` (one output) at the lent `inputs` (module note). The variables are the
    inputs whose `gradients[k].count` is above 0; direction p is their words, one input behind another, read 4-byte
    words `p * step` behind `direction.address`; answer p, the output's count of words, is written `p * stride` words
    behind the FIRST asked gradient's address; the output goes to `value`. Written when this returns (one wait)."""
    var s = ops_session[E, KIND](sid)
    if s[].tape.is_recording():
        raise Error("ValueError: captured control flow requires an inference session")
    var pi = s[]._program_index(pid)
    var body = s[].program(pid)
    var lends = slots_lend(s[], pi)
    var given = _slots_inputs(s[], pi, body, inputs)
    if len(gradients) != len(inputs):
        raise Error("ValueError: a product with a program's Jacobian on lent slots takes one gradient destination per "
                    + "input (of no element where the input is no variable): " + String(len(inputs)) + " inputs, "
                    + String(len(gradients)) + " destinations")
    if pushes < 1:
        raise Error("ValueError: a product with a program's Jacobian is asked once or more, got " + String(pushes))
    var answers = 0
    for k in range(len(gradients)):  # small-loop(a program's inputs: a handful)
        if gradients[k].count > 0:
            answers = gradients[k].address
            break
    if answers == 0:
        raise Error("ValueError: a product with a program's Jacobian needs a variable: no input's gradient is asked")
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    var st = ControlVjpState(held^, List[Int](), False)
    var named = List[Int]()
    var only = AskedOnly()
    try:
        s[].tape.reset()
        s[].tape.record()
        if lends:
            _slots_name(s[].ex, inputs, named)
        for k in range(len(inputs)):  # driver-loop: over the program's inputs (a leaf each, or one device copy)
            var buf = FP(unsafe_from_address=inputs[k].address)
            if not lends:
                buf = s[].tape.reserve(s[].ex, max(inputs[k].count, 1))
                _slot_copy(s[].ex, buf, FP(unsafe_from_address=inputs[k].address), inputs[k].count)
            var wanted = gradients[k].count > 0
            var t = s[].tape.variable_nd(s[].ex, buf, given[k], wanted)
            var h = s[]._add(t, 0, wanted, 0)
            s[].int_words[s[]._slot(h)] = False
            st.temps.append(h)
            st.initial.append(h)
        for j in range(len(body.params)):  # driver-loop: over the program's parameters (leaves without a gradient)
            var slot = s[]._slot(body.params[j])
            if s[].owned[slot] == 0:
                raise Error("ValueError: control-flow parameters must be uploaded tensors")
            var t = s[].tape.variable_nd(s[].ex, FP(unsafe_from_address=s[].owned[slot]), s[].shapes[slot], False)
            var h = s[]._add(t, 0, False, 0)
            s[].int_words[s[]._slot(h)] = s[].int_words[slot]
            st.temps.append(h)
            st.leaves[body.params[j]] = h
        var body_replay = ControlReplay()
        var outputs = replay_handles(s[], body, body_replay, st.initial, st.leaves, st.temps, True)
        if len(outputs) != 1:
            raise Error("ValueError: a product with a program's Jacobian is asked of a program of one output; this one "
                        + "answers " + String(len(outputs)))
        var h = outputs[0]
        var shape = s[].shape_nd(h)
        var m = shape.count()
        if value.count != m:
            raise Error("ValueError: the output has shape " + shape_text(shape) + "; its lent slot holds "
                        + String(value.count) + " values")
        if s[].int_words[s[]._slot(h)]:
            raise Error("TypeError: the output of the program holds integer words; a lent slot takes float32 values")
        var answered = s[].tensor(h)
        if m > 0:
            s[]._settle_steps()
            var words = s[].tape.value_of(s[].ex, answered)
            _slot_copy(s[].ex, FP(unsafe_from_address=value.address), words, m)
            _slot_publish(s[].ex, value.address, m)
        var flows = m > 0 and s[].tape.requires_grad(answered)
        var product: Tensor = answered
        var seed: Tensor = answered
        var one = FP(unsafe_from_address=value.address)
        var places = List[FP]()    # each asked input's direction buffer (the one the product reads)
        var counts = List[Int]()
        if flows:
            if len(s[].fnn.refusals) > 0:
                s[]._function_refuse(answered)  # (a function without a rule the output depends on: named before a launch)
            # the seed w: zeros (the pull is linear in it, so its value is no part of the answer)
            var wbuf = s[].tape.reserve(s[].ex, m)
            _fill_slot(s[].ex, Int(wbuf), m, Float32(0))
            seed = s[].tape.variable_nd(s[].ex, wbuf, shape, True)
            var grad_node = _pull_recorded(s[], answered, seed, st.temps)
            var gs = List[Tensor]()
            var vs = List[Int]()
            var first = 0
            for k in range(len(inputs)):  # driver-loop: over the program's inputs (a direction buffer an asked one)
                if gradients[k].count == 0:
                    continue
                var n = given[k].count()
                var at = s[].tensor(st.initial[k])._index
                if grad_node[at] >= 0 and n > 0:
                    var vbuf = s[].tape.reserve(s[].ex, n)
                    # direction 0 before the product is recorded, so that its forward reads numbers
                    _slot_copy(s[].ex, vbuf, FP(unsafe_from_address=direction.address + 4 * first), n)
                    var hv = s[]._leaf(vbuf, given[k])
                    st.temps.append(hv)
                    gs.append(s[].tape._handle(grad_node[at]))
                    vs.append(hv)
                    places.append(vbuf)
                    counts.append(n)
                else:
                    # (the output does not depend on this input: no term; its negative count says the place is never read: the
                    # direction's own address stands there, since a pointer is never null)
                    places.append(FP(unsafe_from_address=direction.address))
                    counts.append(-n)
                first += n
            if len(gs) > 0:
                product = s[]._directional(gs, vs)
                flows = s[].tape.requires_grad(product)
            else:
                flows = False
        if flows:
            one = s[].tape.reserve(s[].ex, 1)
            # the product's seed, 1: the backward's own word (it may add into it), written again before each backward
            var one_t = s[].tape.variable_nd(s[].ex, one, s[].tape.shape_of(product), False)
            var asked: List[Tensor] = [seed]
            only.narrow(s[].tape, product, asked)
            for p in range(pushes):  # driver-loop: over the directions (one first-order backward each)
                if p > 0:
                    var first = 0
                    for k in range(len(places)):  # small-loop(the asked inputs: one device copy each)
                        var n = counts[k] if counts[k] > 0 else -counts[k]
                        if counts[k] > 0:
                            _slot_copy(s[].ex, places[k], FP(unsafe_from_address=direction.address + 4 * (p * step + first)), n)
                        first += n
                _fill_slot(s[].ex, Int(one), 1, Float32(1))
                if s[].cbw.holds_rules():
                    s[].cbw_backward_seeded(product, one_t, False)
                elif s[].layer_nodes:
                    s[].tape.backward_with_rules(s[].ex, product, one_t, LayerRules[ImportRules](ImportRules()), False)
                else:
                    s[].tape.backward_with_rules(s[].ex, product, one_t, ImportRules(), False)
                var at = answers + 4 * p * stride
                _slot_copy(s[].ex, FP(unsafe_from_address=at), s[].tape.gradient(seed), m)
                _slot_publish(s[].ex, at, m)
        else:
            for p in range(pushes):  # driver-loop: over the directions (the output depends on no variable: zeros)
                _fill_slot(s[].ex, answers + 4 * p * stride, m, Float32(0))
        s[].ex.sync()  # the answers are written, and the lenders' buffers may be forgotten, when this returns
        s[].steps.release_parked()
        s[]._code_check()
    except error:
        try:
            s[].ex.sync()  # no queued launch reads or writes a lent word after the refusal
        except:
            pass  # the refusal below is the error the caller sees
        only.give_back(s[].tape)
        control_vjp_release(s[], st)
        _slots_back(s[].ex, named)
        raise error
    only.give_back(s[].tape)
    control_vjp_release(s[], st)
    _slots_back(s[].ex, named)
