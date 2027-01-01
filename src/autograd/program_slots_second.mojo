# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""H v OF A PROGRAM REPLAYED ON LENT SLOTS (lane w1401, 2026-12-31; docs/plans/OPEN_WORK_0.9.2.md "second order: WHAT THE
READING FOUND", task 2): the product of the SECOND derivative of a program's one number with a direction in its
variables, through every node of it, a function of the library included. What minimize's hessp, the trust-region
methods and a check of a gradient's own gradient ask of a program that calls the library.

WHAT WAS MISSING. A function node's derivative is its rule, a backward program over tensors the forward SAVED
(autograd/nn_cbw.mojo). The double pull (autograd/program_slots_push.mojo) runs that program as recorded operations over
the saved tensors as CONSTANTS, which gives the pull's derivative in its seed, J v, and nothing else: the pull's
derivative in the program's inputs was two gradient asks apart (optimize/difference_body.mojo), about four digits.
Here the recorded rule's saved tensors are the tensors of the graph they are (`_rule_recorded[E, True]`,
`_saved_of_graph`: the node's own answer, or one of its inputs), so the recorded pull g(x) = J(x)^T 1 is a function of the
inputs, and H v is the gradient in x of sum(g(x) * v): one more first-order backward, exact but for rounding.

  program_slots_second   one recorded replay of the program at the lent inputs; the pull of the seed 1 RECORDED AND
                         BOUND (`_pull_recorded[E, True]`); then, a direction, one first-order backward of
                         sum(g * v) asked about the variables, whose gradient in each asked input is H v there,
                         copied into that input's lent destination

WHAT IS SERVED: a program of ONE number (its output holds one word) every differentiated node of which is a tape kind
the recorded backward knows (autograd/higher.mojo `lower_vjp`) or a function node whose rule (a) keeps its inputs and
its answer alone, and (b) is a backward program of operations with a derivative and of function nodes whose own rule
gives a gradient in every argument that now moves.
WHAT IS REFUSED, in words that name the function, never answered 0: a rule that reads a further output of its call
(`_saved_of_graph`); a function inside a rule whose own rule gives no gradient in an argument that moves (the
session's refusal of that node: "the rule gives no gradient with respect to ..."), or that has no rule; a node of a kind
with a first-order rule only (autograd/higher_ops.mojo `higher_refusal`); a custom operation of several outputs; a
rule that reads a layer's state; an output of more than one word (sum it in the program). A KINK (abs, relu, a maximum,
a sort's places) is not refused: between its jumps the second derivative exists and is what this answers; AT a kink
the first derivative is already a choice, as everywhere in the library.
EVERY REFUSAL OF A DERIVATIVE begins "no second derivative here" (autograd/no_second.mojo), and no other error does.

THE SAME BITS FOR A DIRECTION WHATEVER THE OTHERS ARE: the recorded pull is made once and reads no direction; each
direction is copied into the one buffer the product reads and one backward is run from nothing (accumulate False).

CARE: reached only by a VJP on the library's own slots whose seed record carries OWN_SECOND: the test is the one
masked test of OWN_PUSHES (autograd/session_program_member.mojo `_program_slots_vjp`), so a first-order pull and a
product J v pay what they paid. Once a call: the replay, the recorded pull; a direction: one device copy an asked
input, one backward, one copy out an asked input. STATE: none beyond the session's. UNSAFE MEMORY OPERATIONS: the
pointers made from the lent addresses (the caller keeps the words alive past the call's wait), none kept after the
call."""
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.control_replay_metadata import ControlReplay
from autograd.import_rules import ImportRules
from autograd.no_second import no_second_text, says_no_second
from autograd.ops_api import OpsSession, ops_session
from autograd.program import shape_text
from autograd.program_control_grad import ControlVjpState, control_vjp_release, replay_handles
from autograd.program_slots import (
    LentSlot, _slot_copy, _slot_publish, _slots_back, _slots_gradients, _slots_inputs, _slots_name, slots_lend,
)
from autograd.program_slots import slots_weighed  # lane w1418: the output weighed (the 'dot' form)
from autograd.program_slots_push import _fill_slot
from autograd.pull_recorded import _pull_recorded
from autograd.session_layer_rules import LayerRules
from autograd.tape import Tape, Tensor


def program_slots_second[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, inputs: List[LentSlot], direction: LentSlot, value: LentSlot, gradients: List[LentSlot],
    products: Int, step: Int, stride: Int, weights: LentSlot,
) raises:
    """`weights` (lane w1418; a count of 0: none): the program's one output weighed, sum(u * output): the number the
    second derivative is of where the output holds more than one word (autograd/program_slots.mojo `slots_weighed`).
    `products` products H v of program `pid` (one output of one word) at the lent `inputs` (module note). The
    variables are the inputs whose `gradients[k].count` is above 0; direction p is their words, one input behind
    another, read 4-byte words `p * step` behind `direction.address`; answer p is written, each asked input's part
    (its count of words) `p * stride` words behind that input's gradient address; the output goes to `value`. An input
    the second derivative does not reach takes zeros. Written when this returns (one wait)."""
    var s = ops_session[E, KIND](sid)
    if s[].tape.is_recording():
        raise Error("ValueError: captured control flow requires an inference session")
    var pi = s[]._program_index(pid)
    var body = s[].program(pid)
    var lends = slots_lend(s[], pi)
    var given = _slots_inputs(s[], pi, body, inputs)
    if len(gradients) != len(inputs):
        raise Error("ValueError: a product with a program's second derivative on lent slots takes one gradient "
                    + "destination per input (of no element where the input is no variable): " + String(len(inputs))
                    + " inputs, " + String(len(gradients)) + " destinations")
    if products < 1:
        raise Error("ValueError: a product with a program's second derivative is asked once or more, got "
                    + String(products))
    var any_asked = False
    for k in range(len(gradients)):  # small-loop(a program's inputs: a handful)
        if gradients[k].count > 0:
            any_asked = True
            break
    if not any_asked:
        raise Error("ValueError: a product with a program's second derivative needs a variable: no input's gradient "
                    + "is asked")
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    var st = ControlVjpState(held^, List[Int](), False)
    var named = List[Int]()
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
            raise Error("ValueError: a product with a program's second derivative is asked of a program of one output; "
                        + "this one answers " + String(len(outputs)))
        var h = outputs[0]
        if weights.count > 0:
            # lane w1418: the output WEIGHED (the 'dot' form: usermodel/replay.mojo): the one number is sum(u * output),
            # two recorded operations behind the replay, and its second derivative is sum_i u_i H_i: the recorded pull
            # below goes through them as through any operation of the program
            h = slots_weighed(s[], h, weights, st.temps)
        var shape = s[].shape_nd(h)
        var m = shape.count()
        if m != 1:
            raise Error("ValueError: a second derivative is of one number; the program's output has shape "
                        + shape_text(shape) + ": sum it, or weigh and sum it, inside the program")
        if value.count != m:
            raise Error("ValueError: the output has shape " + shape_text(shape) + "; its lent slot holds "
                        + String(value.count) + " values")
        if s[].int_words[s[]._slot(h)]:
            raise Error("TypeError: the output of the program holds integer words; a lent slot takes float32 values")
        var answered = s[].tensor(h)
        s[]._settle_steps()
        var words = s[].tape.value_of(s[].ex, answered)
        _slot_copy(s[].ex, FP(unsafe_from_address=value.address), words, m)
        _slot_publish(s[].ex, value.address, m)
        var flows = s[].tape.requires_grad(answered)
        var product: Tensor = answered
        var one = FP(unsafe_from_address=value.address)
        var places = List[FP]()    # each asked input's direction buffer (the one the product reads)
        var counts = List[Int]()
        if flows:
            if len(s[].fnn.refusals) > 0:
                s[]._function_refuse(answered)  # (a function without a rule the output depends on: named before a launch)
            # the pull's seed: the number 1, a constant (the gradient itself is differentiated, not its seed)
            var wbuf = s[].tape.reserve(s[].ex, m)
            _fill_slot(s[].ex, Int(wbuf), m, Float32(1))
            var seed = s[].tape.variable_nd(s[].ex, wbuf, shape, False)
            var grad_node = _pull_recorded[E, True](s[], answered, seed, st.temps)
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
                    # (the output does not depend on this input: no term; its negative count says the place is never
                    # read: the direction's own address stands there, since a pointer is never null)
                    places.append(FP(unsafe_from_address=direction.address))
                    counts.append(-n)
                first += n
            if len(gs) > 0:
                product = s[]._directional(gs, vs)
                flows = s[].tape.requires_grad(product)  # (False: the gradient does not move with a variable: H is 0)
            else:
                flows = False
        if flows:
            one = s[].tape.reserve(s[].ex, 1)
            # the product's seed, 1: the backward's own word (it may add into it), written again before each backward
            var one_t = s[].tape.variable_nd(s[].ex, one, s[].tape.shape_of(product), False)
            # (nothing is narrowed: every value that requires a gradient here depends on a variable, the only leaves that
            # do. A function inside a recorded rule whose own rule gives no gradient in an argument that now moves is
            # refused by name by the backward below, before it writes: `cbw_backward_seeded`'s own test)
            for p in range(products):  # driver-loop: over the directions (one first-order backward each)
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
                # each asked input's H v, copied out (queued) before the next backward writes the same words again; an
                # input the product does not reach: zeros (autograd/program_slots.mojo `_slots_gradients`)
                _slots_gradients(s[], st.initial, body, gradients, p * stride)
        else:
            for p in range(products):  # driver-loop: over the directions (the gradient moves with no variable: zeros)
                for k in range(len(gradients)):  # small-loop(a program's inputs: a handful)
                    if gradients[k].count > 0:
                        _fill_slot(s[].ex, gradients[k].address + 4 * p * stride, gradients[k].count, Float32(0))
        s[].ex.sync()  # the answers are written, and the lenders' buffers may be forgotten, when this returns
        s[].steps.release_parked()
        s[]._code_check()
    except error:
        try:
            s[].ex.sync()  # no queued launch reads or writes a lent word after the refusal
        except:
            pass  # the refusal below is the error the caller sees
        control_vjp_release(s[], st)
        _slots_back(s[].ex, named)
        # (audit w1408: "no second derivative here" is NAMED, so that a caller that can take the product another way does so
        # for this refusal and for no other error: autograd/no_second.mojo)
        var told = String(error)
        if says_no_second(told):
            raise Error(no_second_text(told))
        raise error
    control_vjp_release(s[], st)
    _slots_back(s[].ex, named)
