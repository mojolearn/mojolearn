# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Session.hvp THROUGH A FUNCTION OF THE LIBRARY (lane w1401, 2026-12-31; docs/plans/OPEN_WORK_0.9.2.md "second order:
WHAT THE READING FOUND", task 2): the Hessian's product of a recorded loss whose graph holds a custom node: a function
node's derivative rule, or an operation of Session.custom_op. `OpsSession.hvp` refuses such a graph
(`cbw_first_order`: the tape's recorded backward knows tape kinds alone); the member sends it here instead
(autograd/session_member.mojo, one test of the word `holds_rules` reads, for a graph that holds one).

HOW. The pull of the loss's seed 1 is RECORDED with each custom node's rule run as recorded operations whose saved
tensors are the graph's own (autograd/pull_recorded.mojo `_pull_recorded[E, True]`): the gradients g_i are then tensors
that move with the inputs; d = sum_i sum(g_i * v_i) is recorded from them, and the session's ordinary first-order
backward of d gives H v, through every custom node by its own rule. The statements of `OpsSession.hvp` with the one
recorded backward exchanged.

WHAT IS REFUSED, in words that name the function: what autograd/pull_recorded.mojo refuses with BOUND (a rule that reads
a further output of its call; a custom operation of several outputs; a layer's state), a function inside a rule whose
own rule gives no gradient in an argument that moves, a checkpointed segment (a kind without a recorded rule).

THE SAME BITS ON EVERY COLUMN: session operations and their first-order rules alone; no kernel of its own.

CARE: a graph without a custom node never comes here. Once a call: the recorded pull, one backward, one copy an input.
STATE: none beyond the session's. UNSAFE MEMORY OPERATIONS: none of its own (the tape's buffers by its own pointers)."""
from sequence.exec_trait import Exec
from sequence.ops import Args, OP_FILL
from autograd.asked_gradients import AskedOnly, StoredGradients
from autograd.ops_api import OpsSession
from autograd.pull_recorded import _pull_recorded
from autograd.rules_step_ops import StepOpRules
from autograd.tape import Tensor


def session_hvp_bound[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], loss_h: Int, hs: List[Int], vs: List[Int],
) raises -> List[Int]:
    """`OpsSession.hvp(loss_h, hs, vs)` for a graph that holds a custom node (module note): one new constant handle per
    input, H v in it; zeros where no gradient moves with that input."""
    if not s.tape.is_recording():
        raise Error("ops: hvp needs a recording session (Session(record=True))")
    var xs = s._wrt(hs, "hvp")
    s._same_shapes(hs, vs, "hvp")
    var t = s.tensor(loss_h)
    var shape = s.tape.shape_of(t)
    if shape.count() != 1:
        raise Error("non-scalar backward requires an explicit seed tensor")
    s._settle_steps()
    if len(s.fnn.refusals) > 0:
        s._function_refuse(t)  # (a function without a rule the loss depends on: named before a launch)
    var res = List[Int](capacity=len(hs))
    var stored = StoredGradients()
    var only = AskedOnly()
    var temps = List[Int]()
    only.narrow(s.tape, t, xs)
    try:
        stored.put_aside(s.tape, s.ex)
        # the seed of the pull: the number 1, a constant leaf of the graph
        var wbuf = s.tape.reserve(s.ex, 1)
        var one = Args()
        one.p0 = wbuf
        one.f0 = Float32(1)
        s.ex.launch[OP_FILL](one, 1)
        var seed = s.tape.variable_nd(s.ex, wbuf, shape, False)
        var grad_node = _pull_recorded[E, True](s, t, seed, temps)
        var gs = List[Tensor](capacity=len(xs))
        var directions = List[Int](capacity=len(xs))
        for i in range(len(xs)):  # driver-loop: over the call's input handles
            var at = xs[i]._index
            if grad_node[at] >= 0:
                gs.append(s.tape._handle(grad_node[at]))
                directions.append(vs[i])
        var curved = False
        if len(gs) > 0:
            var d = s._directional(gs, directions)
            curved = s.tape.requires_grad(d)
            if curved:
                # the session's own scalar backward of a graph with custom nodes (`OpsSession.backward`'s statement); it
                # names a function inside a rule that has no gradient in an argument that moves, before it writes
                s.cbw_backward_scalar(d, StepOpRules(s.steps_address()), False)
        for i in range(len(xs)):  # driver-loop: over the call's input handles
            var x = xs[i]
            # (an input that d does not depend on has no gradient after that backward: its product is 0)
            if not curved or not s.tape._nodes[x._index].grad_ready:
                res.append(s._zeros_nd(s.shape_nd(hs[i])))
                continue
            res.append(s._copy_constant_nd(s.tape.gradient(x), s.shape_nd(hs[i])))
    finally:
        stored.give_back(s.tape)
        only.give_back(s.tape)
        s._drop_temps(temps)
    return res^


def session_jvp_rules[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], out_h: Int, hs: List[Int], us: List[Int],
) raises -> Int:
    """`OpsSession.jvp(out_h, hs, us)` for a graph that holds a custom node (lane w1418, task T6; `OpsSession.jvp`
    refuses such a graph: `cbw_first_order`): a new constant handle of the output's shape that holds sum_i J_i u_i.
    THE DOUBLE PULL, its statements those of `OpsSession.jvp` with the one recorded backward exchanged (as
    autograd/program_slots_push.mojo does on lent slots): a seed w of the output's shape, a leaf that requires a
    gradient (zeros: the pull is linear in it, so its value is no part of the answer); the pull of w RECORDED, each
    custom node's rule run as recorded operations over its saved tensors as CONSTANTS (`_pull_recorded[E, False]`: the
    product differentiates the pull in its seed alone); d = sum_i sum((J_i^T w) * u_i) recorded from the gradients;
    the session's first-order backward of d, asked about w alone, whose gradient in w is the answer. Zeros where the
    output moves with no input of `hs`.
    REFUSED in the engine's words: what the recorded pull refuses (a node of a kind with a first-order rule only, a
    checkpointed segment, a custom operation of several outputs, a rule that reads a layer's state) and a function
    without a rule that the output depends on, by its name.
    CARE: reached by a jvp of a graph that holds a custom node alone (one Bool read a call of jvp: autograd/
    session_member.mojo). Once a call: the recorded pull, one backward, one copy."""
    if not s.tape.is_recording():
        raise Error("ops: jvp needs a recording session (Session(record=True))")
    var xs = s._wrt(hs, "jvp")
    s._same_shapes(hs, us, "jvp")
    var t = s.tensor(out_h)
    var oshape = s.shape_nd(out_h)
    var m = oshape.count()
    var wbuf = s.tape.reserve(s.ex, m)
    var zero = Args()
    zero.p0 = wbuf
    zero.f0 = Float32(0)
    s.ex.launch[OP_FILL](zero, m)
    var w = s.tape.variable_nd(s.ex, wbuf, oshape, True)
    s._settle_steps()
    var made = 0
    var stored = StoredGradients()
    var only = AskedOnly()
    var temps = List[Int]()
    var asked = xs.copy()
    asked.append(w)
    only.narrow(s.tape, t, asked)
    try:
        if len(s.fnn.refusals) > 0:
            s._function_refuse(t)  # (a function without a rule the output depends on: named before a launch)
        stored.put_aside(s.tape, s.ex)
        var grad_node = _pull_recorded[E, False](s, t, w, temps)
        var gs = List[Tensor](capacity=len(xs))
        var directions = List[Int](capacity=len(xs))
        for i in range(len(xs)):  # driver-loop: over the call's input handles
            var at = xs[i]._index
            if grad_node[at] >= 0:
                gs.append(s.tape._handle(grad_node[at]))
                directions.append(us[i])
        var moves = False
        if len(gs) > 0:
            var d = s._directional(gs, directions)
            moves = s.tape.requires_grad(d)
            if moves:
                var seeds: List[Tensor] = [w]
                only.narrow(s.tape, d, seeds)
                s.cbw_backward_scalar(d, StepOpRules(s.steps_address()), False)
                moves = s.tape._nodes[w._index].grad_ready
        if moves:
            made = s._copy_constant_nd(s.tape.gradient(w), oshape)
        else:
            made = s._zeros_nd(oshape)
    finally:
        stored.give_back(s.tape)
        only.give_back(s.tape)
        s._drop_temps(temps)
        # (the seed was this call's leaf: a later backward of the graph would fill its gradient with zeros)
        s.tape._nodes[w._index].requires_grad = False
    return made
