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

WHERE THE RECORDED PULL IS (lane w1401): `_rule_recorded` and `_pull_recorded` stand in autograd/pull_recorded.mojo,
moved there unchanged, with a compile-time word BOUND that this module leaves False (the saved tensors of a rule are
constants: J v differentiates the pull in its SEED). The derivative of the pull in the program's INPUTS, a Hessian's
product, is autograd/program_slots_second.mojo's, which binds them. A first-order pull and a product J v run the
statements they ran: nothing is bound, tested or allocated for them.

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
from autograd.import_rules import ImportRules
from autograd.ops_api import OpsSession, ops_session
from autograd.program import shape_text
from autograd.program_control_grad import ControlVjpState, control_vjp_release, replay_handles
from autograd.pull_recorded import _pull_recorded  # lane w1401: the recorded pull, moved to a leaf of its own
from autograd.no_second import no_second_text, says_no_second
from autograd.program_slots import (
    LentSlot, _slot_copy, _slot_publish, _slots_back, _slots_inputs, _slots_name, slots_lend,
)
from autograd.program_slots import slots_weighed  # lane w1418: the output weighed (the 'dot' form)
from autograd.session_layer_rules import LayerRules
from autograd.tape import Tape, Tensor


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
    pushes: Int, step: Int, stride: Int, weights: LentSlot,
) raises:
    """`pushes` products J v of program `pid` (one output) at the lent `inputs` (module note). The variables are the
    inputs whose `gradients[k].count` is above 0; direction p is their words, one input behind another, read 4-byte
    words `p * step` behind `direction.address`; answer p, the output's count of words, is written `p * stride` words
    behind the FIRST asked gradient's address; the output goes to `value`. Written when this returns (one wait).
    `weights` (lane w1418; a count of 0: none): the output weighed, sum(u * output), ONE word: the value and each
    answer are then that number's (autograd/program_slots.mojo `slots_weighed`)."""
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
        if weights.count > 0:
            # lane w1418: the output WEIGHED (the 'dot' form: usermodel/replay.mojo): the products are those of the one
            # number sum(u * output), J v of which is one word, u J v
            h = slots_weighed(s[], h, weights, st.temps)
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
            var grad_node = _pull_recorded[E, False](s[], answered, seed, st.temps)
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
        # (audit w1408: the refusal a caller may answer by the matrix's rows is named, no other error is:
        # autograd/no_second.mojo)
        var told = String(error)
        if says_no_second(told):
            raise Error(no_second_text(told))
        raise error
    only.give_back(s[].tape)
    control_vjp_release(s[], st)
    _slots_back(s[].ex, named)
