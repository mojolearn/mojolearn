# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM REPLAYED ON SLOTS THE LIBRARY ITSELF LENDS (lane w1252, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part
(g)): the run and the gradient of a session's program whose inputs are words another part of the library keeps where the
session runs, and whose answers go where that part reads them next. A solver that stops at an evaluation of a program
that calls the library is the caller (usermodel/replay.mojo): its pending point lies in its own state, and the row of
its tape that the answer belongs in is the destination. Nothing comes to the host.

  program_slots_run   the outputs of the program at the lent inputs, each copied into its lent destination
  program_slots_vjp   the same with the program's backward: one seed an output, then each asked input's gradient into
                      its destination. Where the condition and the otherwise are the program itself (what a solver
                      gives: a choice between one program and itself) the decision is not run: one recorded replay
  slots_lend          whether a program's inputs may be read where they lie, asked once a program

ONE BODY, EVERY COLUMN. Generic over the executor: on a GPU library the slots are device words of the session's own
context (core/session_context.mojo; NVIDIA, AMD and Apple alike), on the CPU library host words. No vendor is tested.
This is why a run on Apple is served here and refused in autograd/program_device_execution.mojo: that function reads a
CALLER's tensor, which arrives as DLPack, and DLPack hands out no Metal address; these words are the library's own.

NO COPY IN. An input's leaf is the lent words themselves. A device executor names the lender's buffer for the call
(`DeviceExec.adopt` of its BASE over offset + count words: the view core/device_lent.mojo `device_view` makes, so no
view is made of an address inside a buffer) and forgets it after the call's wait (`DeviceExec.lend_back`). Two things
make that safe: the memory plan hands back only storage the tape holds (autograd/program_inference_metadata.mojo
`SlotPlacement.begin`), so a lent input is never taken for another value; and a program one of whose operations may
write an operand in place (autograd/op_declared.mojo OPL_UNDECLARED) is not lent to: its inputs are copied, device to
device, into the scratch tape (`slots_lend`).

ONE COPY OUT, ON THE DEVICE. An answer is a value in the session's scratch tape or a RESULT's field, which a later
node's storage takes, so it cannot stay where it was made: it is copied once into its destination by a launch of the
executor (OP_COPY, queued behind the node that writes it; a launch takes its pointers as they are, so the destination
needs no name). In `identical` the publishing pass follows it (core/nan_canon.mojo), on both columns.

WHAT IS REFUSED, in words: an input or an output of integer words (a slot holds float32 values), a count that is not the
captured shape's (but MANY POINTS), a recording session.

MANY POINTS (lane w1261; usermodel/replay.mojo `ProgramReplay(path, where, points)`). An input the program captured as ONE
number may be lent P numbers, and the program is then replayed once over all of them, where EVERY node of it is elementwise
in its arrays (`slots_points`: autograd/program_calls.mojo `program_elementwise`, the session's own maps and pairs by
their declaration, a call by its function's own, "elementwise": true in its schema row). THE SAME BITS FOR A POINT WHATEVER
THE OTHERS ARE, from the declaration's meaning: word t of every node's value is a function of word t of each operand
alone (an operand of one number is every point's), so by induction over the nodes word t of the output is the chain of
operations the program applies to point t, each a thread a word (a map, a pair) or a function that declares the same; no
node reads another word, and none reduces. The gradient asked with a seed of ones is the same statement of the backward:
a map's and a pair's VJP writes word t from word t, a declared function's rule is its derivative at each element, and an
operand of one number takes no gradient here (it is no variable), so no fold over the points is run. Any other program is
refused in words and its caller replays a point a call.

CARE: reached only by a call given the library's own records (autograd/session_program_member.mojo: one bit test a
call on device arrays). Once a call: one copy of the program's head (the gradient: of the program), the replay, one
launch an output, one wait. `slots_lend`'s walk of the nodes is once a program. STATE: none beyond the session's.
UNSAFE MEMORY OPERATIONS: the pointers made from the lent addresses, which the caller keeps alive past the call's wait
(usermodel/replay.mojo WHAT A FAMILY KEEPS ALIVE); none is kept after the call."""
from core.device_nan_words import device_nan_words
from core.member_dtypes import MEMBER_F32
from core.nan_canon import NAN_CANON_ON, nan_canon_words
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_COPY, OP_FILL, OP_SCALE
from autograd.control_replay_metadata import ControlReplay
from autograd.import_rules import ImportRules
from autograd.op_declared import OPL_UNDECLARED
from autograd.ops_api import OpsSession, ops_session
from autograd.program import OpsProgram, PROGRAM_IN_IDS, shape_text
from autograd.program_control import _signature
from autograd.program_calls import program_elementwise  # lane w1261: MANY POINTS
from autograd.program_control_grad import ControlVjpState, control_decision, control_vjp_release, replay_handles
from autograd.program_entries import program_execute_prepare
from autograd.program_kept import _keep_owner, replay_kept
from autograd.program_kept import plan_refused  # lane w1390
from autograd.program_optimize import _life
from autograd.program_runtime import parameter_buffers
from autograd.rankn import ShapeN
from autograd.session_layer_rules import LayerRules
from autograd.tape import Tape, Tensor


struct LentSlot(ImplicitlyCopyable, Movable):
    """One array of 4-byte float words the library lends: where it begins, how many words of its lender's buffer stand
    before it (0: it begins the buffer), and its words. A count of 0 in a gradient's place: not asked."""

    var address: Int
    var offset: Int
    var count: Int

    def __init__(out self, address: Int, offset: Int, count: Int):
        self.address = address
        self.offset = offset
        self.count = count


def slots_lend[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pi: Int) -> Bool:
    """Whether program `pi` (an index) may read its inputs where a lender keeps them: no operation of it may write an
    operand in place (module note). The walk of its nodes is made once and kept with the program."""
    _keep_owner(s, pi)
    if (s.program_replays[pi][0].lends & 3) == 0:
        var writes = False
        for k in range(s.programs[pi].n_nodes()):  # driver-loop: over the program's operations, once a program
            if _life(s.programs[pi], k) == OPL_UNDECLARED:
                writes = True
                break
        s.program_replays[pi][0].lends |= 2 if writes else 1
    return (s.program_replays[pi][0].lends & 3) == 1


#: lane w1261: bits 2 and 3 of the kept word `lends` (bits 0 and 1 are `slots_lend`'s): program_elementwise was asked,
#: and its answer
comptime _POINTS_ASKED = 4
comptime _POINTS_YES = 8


def slots_points[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pi: Int) -> Bool:
    """Whether program `pi` may be replayed over MANY POINTS in one run (module note, MANY POINTS): every node of it is
    elementwise in its arrays (autograd/program_calls.mojo `program_elementwise`: the session's own maps and pairs, and
    the calls whose function declares it). Asked once a program and kept with it."""
    _keep_owner(s, pi)
    if (s.program_replays[pi][0].lends & _POINTS_ASKED) == 0:
        var each = program_elementwise(s.programs[pi])
        s.program_replays[pi][0].lends |= _POINTS_ASKED | (_POINTS_YES if each else 0)
    return (s.program_replays[pi][0].lends & _POINTS_YES) != 0


def _slots_name[E: Exec](mut ex: E, slots: List[LentSlot], mut named: List[Int]) raises:
    """The lenders' buffers of `slots` named as buffers of a device executor for this call, each once, over the words
    up to its last lent one; their bases into `named`. Nothing on the CPU library, whose executor reads any host word."""
    comptime if E.IS_DEVICE:
        var extents = List[Int]()
        for k in range(len(slots)):  # small-loop(a program's inputs: a handful)
            if slots[k].count <= 0:
                continue
            var base = slots[k].address - 4 * slots[k].offset
            var need = slots[k].offset + slots[k].count
            var at = -1
            for j in range(len(named)):  # small-loop(the lenders' buffers: one to three)
                if named[j] == base:
                    at = j
            if at < 0:
                named.append(base)
                extents.append(need)
            elif extents[at] < need:
                extents[at] = need
        for j in range(len(named)):  # small-loop(the lenders' buffers)
            rebind[DeviceExec](ex).adopt(FP(unsafe_from_address=named[j]), extents[j])


def _slots_back[E: Exec](mut ex: E, named: List[Int]):
    """`_slots_name`'s buffers forgotten, the last named first, after the call's wait. Never raises (a way out)."""
    comptime if E.IS_DEVICE:
        var j = len(named) - 1
        while j >= 0:  # small-loop(the lenders' buffers)
            try:
                rebind[DeviceExec](ex).lend_back(FP(unsafe_from_address=named[j]))
            except:
                pass  # (a buffer `adopt` refused: it was never named)
            j -= 1


def _slot_copy[E: Exec](mut ex: E, dst: FP, src: FP, n: Int) raises:
    """n float32 words from `src` to `dst` where the executor runs, queued."""
    if n <= 0:
        return
    var a = Args()
    a.p0 = src
    a.p1 = dst
    ex.launch[OP_COPY](a, n)


def _slot_publish[E: Exec](mut ex: E, address: Int, n: Int) raises:
    """The publishing pass over n float32 words an answer's copy wrote at `address`, behind that copy; `identical` only."""
    comptime if NAN_CANON_ON:
        if n > 0:
            comptime if E.IS_DEVICE:
                device_nan_words(rebind[DeviceExec](ex).ctx, address, n)
            else:
                _ = nan_canon_words(address, MEMBER_F32, n)


def _slots_inputs[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pi: Int, p: OpsProgram, inputs: List[LentSlot],
) raises -> List[ShapeN]:
    """The lent inputs against the program's captured ones: their number, float words, each count its shape's; the
    shape each is replayed with. MANY POINTS (lane w1261): an input captured as ONE number may be lent P of them, where
    the program is elementwise (`slots_points`): its shape is then the captured one with P for its first extent ((P,)
    for a number without an axis). A call whose every count is the captured one runs the statements it ran (one more
    list of the shapes it already read)."""
    if len(inputs) != p.n_in:
        raise Error("ValueError: this program takes " + String(p.n_in) + " input arrays, got " + String(len(inputs)))
    var shapes = List[ShapeN](capacity=len(inputs))
    var over = False
    for k in range(len(inputs)):  # small-loop(a program's inputs: a handful)
        if p.in_kinds[k] == PROGRAM_IN_IDS:
            raise Error("TypeError: input " + String(k) + " of the program holds integer ids; a program evaluated on "
                        + "lent slots takes float32 values")
        if inputs[k].count == p.in_shapes[k].count():
            if p.in_shapes[k].ndim == 0 and slots_points(s, pi):
                # audit w1260a's note for this lane: A NUMBER WITHOUT AN AXIS beside a call's Python number is computed
                # by the function in float64, an ARRAY of float32 in float32: one point alone and the same point among
                # many would differ in their last bits. A program that may be replayed over many points therefore takes
                # its point as the array the many-point form uses, (1,), ALSO WHEN IT IS ONE: the same kind of operand,
                # the same width, the same bits. (Bits change for the one-point replay of such a program; a program
                # that is not elementwise is never batched and is replayed as it was captured.)
                var one_point: List[Int] = [1]
                shapes.append(ShapeN.of(one_point))
                continue
            shapes.append(p.in_shapes[k])
            continue
        if p.in_shapes[k].count() != 1 or inputs[k].count < 1:
            raise Error("ValueError: input " + String(k) + " must keep its captured shape "
                        + shape_text(p.in_shapes[k]) + "; the lent slot holds " + String(inputs[k].count) + " values")
        over = True
        var dims = List[Int](capacity=max(p.in_shapes[k].ndim, 1))
        dims.append(inputs[k].count)
        for axis in range(1, p.in_shapes[k].ndim):  # small-loop(a shape's axes: at most 8)
            dims.append(p.in_shapes[k].d[axis])
        shapes.append(ShapeN.of(dims))
    if over and not slots_points(s, pi):
        raise Error("ValueError: one replay of this program over many points is served where every operation of it "
                    + "treats each element of its arrays by itself, and every function it calls declares that it "
                    + "does; this one holds an operation or a call that does not, so a point's answer is not known "
                    + "to be the one it has alone: replay it one point a call")
    return shapes^


def program_slots_run[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, inputs: List[LentSlot], outputs: List[LentSlot],
) raises:
    """Program `pid` of session `sid` at the lent `inputs`; output k copied into `outputs[k]` (module note). The
    outputs are written when this returns (one wait). The statements of autograd/program_device_execution.mojo
    `program_device_execute` around the same replay (`replay_kept`), less its copies in and its vendor."""
    var plan = program_execute_prepare[E, KIND](sid, pid, sid, False, False)
    var s = ops_session[E, KIND](sid)
    var pi = s[]._program_index(pid)
    var given = _slots_inputs(s[], pi, plan.program, inputs)
    if len(outputs) != len(plan.program.out_shapes):
        raise Error("ValueError: the program answers " + String(len(plan.program.out_shapes)) + " outputs; "
                    + String(len(outputs)) + " destinations were lent")
    var params = parameter_buffers(s[], plan.program)
    s[]._code_check()
    var lends = slots_lend(s[], pi)
    var kept = s[].program_replays[pi][0].take_plan(False)
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    var temps = List[Int]()
    var phs = List[Int]()
    var buffers = List[FP]()
    var shapes = List[ShapeN]()
    var named = List[Int]()
    try:
        comptime if E.IS_DEVICE:
            if kept.refusal.byte_length() > 0:
                # lane w1390: the device cannot hold this plan at the captured shapes: a replay at those shapes is
                # refused in words made once with the plan, before its first launch (one length test otherwise)
                plan_refused(kept, given)
        s[].tape.no_grad()
        s[].tape.reset()
        if lends:
            _slots_name(s[].ex, inputs, named)
        for k in range(len(inputs)):  # driver-loop: over the program's inputs (no data: a leaf each, or one device copy)
            var there = FP(unsafe_from_address=inputs[k].address)
            if lends:
                buffers.append(there)
            else:
                var buf = s[].tape.reserve(s[].ex, max(inputs[k].count, 1))
                _slot_copy(s[].ex, buf, there, inputs[k].count)
                buffers.append(buf)
            shapes.append(given[k])
        var outs = replay_kept(s[], kept, buffers, shapes, params, temps, phs)
        if len(outs) != len(outputs):
            raise Error("ValueError: the program returned " + String(len(outs)) + " outputs; " + String(len(outputs))
                        + " destinations were lent")
        for k in range(len(outs)):  # driver-loop: over the program's outputs (one queued device copy each)
            var slot = s[]._slot(outs[k])
            var sh = s[].shapes[slot]
            if s[].int_words[slot]:
                raise Error("TypeError: output " + String(k) + " of the program holds integer words; a lent slot takes "
                            + "float32 values")
            if outputs[k].count != sh.count():
                raise Error("ValueError: output " + String(k) + " has shape " + shape_text(sh) + "; its lent slot holds "
                            + String(outputs[k].count) + " values")
            if sh.count() == 0:
                continue
            var src = s[].tape.value_of(s[].ex, s[].tensors[slot])
            _slot_copy(s[].ex, FP(unsafe_from_address=outputs[k].address), src, sh.count())
            _slot_publish(s[].ex, outputs[k].address, sh.count())
        s[].ex.sync()  # the answers are written, and the lenders' buffers may be forgotten, when this returns
        s[]._code_check()
    except err:
        s[]._drop_temps(temps)
        kept.placement.finish(s[].tape)
        swap(held, s[].tape)
        swap(held, s[].prog_tape)
        s[].program_replays[pi][0].give_plan(False, kept^)
        try:
            s[].ex.sync()  # no queued launch reads a lent word after the refusal
        except:
            pass  # the refusal below is the error the caller sees
        _slots_back(s[].ex, named)
        raise err
    s[]._drop_temps(temps)
    kept.placement.finish(s[].tape)
    swap(held, s[].tape)
    swap(held, s[].prog_tape)
    s[].program_replays[pi][0].give_plan(False, kept^)
    _slots_back(s[].ex, named)


def _slots_gradients[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], leaves: List[Int], body: OpsProgram, gradients: List[LentSlot], shift: Int,
    negated: Bool = False,
) raises:
    """Each asked input's gradient of the backward just queued, copied into its lent destination `shift` words on (a
    count of 0: not asked; an input the output does not depend on: zeros). One queued launch an asked input, behind the
    backward that wrote the gradient and before the next one, which writes the same words again."""
    for k in range(len(leaves)):  # driver-loop: over the inputs (one queued device copy an asked gradient)
        if gradients[k].count == 0:
            continue
        var lent_shape = s.shape_nd(leaves[k])  # (the shape the input was replayed with: the captured one, or over points)
        var n = lent_shape.count()
        if gradients[k].count != n:
            raise Error("ValueError: the gradient of input " + String(k) + " has shape "
                        + shape_text(lent_shape) + "; its lent slot holds " + String(gradients[k].count)
                        + " values")
        var at = gradients[k].address + 4 * shift
        var dst = FP(unsafe_from_address=at)
        var gradient = dst
        var connected = True
        try:
            gradient = s.tape.gradient(s.tensor(leaves[k]))
        except missing:
            # A disconnected leaf has the exact zero VJP; do not hide other failures (`_gradient_queue`'s rule)
            if not String(missing).startswith("tensor has no gradient:"):
                raise missing
            connected = False
        if connected:
            _slot_copy(s.ex, dst, gradient, n)
            if negated:
                # lane w1261 (the adjoint form: -(df/dy)^T a): the copy's words times -1, the exact negation, one launch
                # behind the copy; a plain VJP tests one Bool an asked gradient
                var turned = Args()
                turned.p0 = dst
                turned.f0 = Float32(-1)
                s.ex.launch[OP_SCALE](turned, n)
            _slot_publish(s.ex, at, n)
        else:
            var zero = Args()
            zero.p0 = dst
            zero.f0 = Float32(0)
            s.ex.launch[OP_FILL](zero, n)


def slots_weighed[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], y: Int, weights: LentSlot, mut temps: List[Int],
) raises -> Int:
    """Lane w1418 (usermodel/replay.mojo, what is served of 'dot'): the handle of sum(u * y), ONE word, y a replayed
    output (a handle) and u the lent `weights`: the contraction `program_slots_vjp` writes for the 'dot' form's own
    gradient (the same two recorded operations over a copy of the weights), for the products J v and H v of that number
    (autograd/program_slots_push.mojo, program_slots_second.mojo). The copy is a constant of the graph: the products
    are taken in the program's inputs. Once a call that carries OWN_WEIGHTS; no other call reaches it."""
    var y_shape = s.shape_nd(y)
    var m = y_shape.count()
    if weights.count != m or m < 1:
        raise Error("ValueError: the weights of a program's output have the output's shape " + shape_text(y_shape)
                    + "; the lent slot holds " + String(weights.count) + " values")
    if s.int_words[s._slot(y)]:
        raise Error("TypeError: the output of the program holds integer words; a lent slot takes float32 values")
    var ubuf = s.tape.reserve(s.ex, m)
    _slot_copy(s.ex, ubuf, FP(unsafe_from_address=weights.address), m)
    var hu = s._leaf(ubuf, y_shape)
    temps.append(hu)
    var ys: List[Tensor] = [s.tensor(y)]
    var us: List[Int] = [hu]
    var contracted = s._directional(ys, us)
    var hd = s._add(contracted, 0, False, 0)
    temps.append(hd)
    return hd


def program_slots_vjp[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, condition: Int, other: Int, inputs: List[LentSlot], seeds: List[LentSlot],
    values: List[LentSlot], gradients: List[LentSlot], pulls: Int = 1, step: Int = 0, stride: Int = 0,
    contract: Bool = False, negated: Bool = False, weights_at: Int = 0, weights_count: Int = 0,
) raises:
    """The executed-path VJP of program `pid` (autograd/program_control_grad.mojo `control_vjp_forward` and
    `control_vjp_finish`, their statements) on lent slots: `condition` chooses between the program and `other`, the
    branch taken is recorded, `seeds[k]` is the gradient flowing into output k, output k goes to `values[k]` and the
    gradient in input k to `gradients[k]` (a count of 0: not asked; an input no output depends on: zeros). Written when
    this returns (one wait).

    WHERE THE THREE ARE ONE PROGRAM the decision is not run: it chooses between a program and itself. One recorded
    replay, and an output that is not finite is answered as the number it is.

    SEVERAL PRODUCTS ON ONE REPLAY (audit w1252a; `pulls` above 1, a program of one output): the path is recorded once
    and seeded `pulls` times, pull p with the output's count of words `p * step` words behind `seeds[0]` (the seeds may
    overlap: they are only read, each copied into the one seed buffer of the tape), its gradients written `p * stride`
    words behind `gradients[k]`. Each backward begins from nothing (accumulate False: every node back on its own
    gradient words, autograd/tape.mojo `_backward`), and its leaves' gradients are copied out, queued, before the next
    backward's launches write them again: the same words as `pulls` calls, with one forward. A Jacobian by rows is
    this with unit seeds.

    AN INPUT WHOSE GRADIENT IS NOT ASKED (a count of 0: an arg, curve_fit's data) is a leaf without a gradient: no
    backward goes into it, so a function that has no rule in such an argument is no refusal, and nothing is computed
    for it (before the audit every input was a leaf with one).

    THE PARAMETERS are leaves that take no gradient (this form answers none of theirs), so a backward computes nothing
    for them; a function node's rule is bound for the inputs that do (autograd/ops_api.mojo `_function_graph`), and the
    backward takes the custom rules where the replay recorded one, as `control_vjp_finish` does."""
    var s = ops_session[E, KIND](sid)
    if s[].tape.is_recording():
        raise Error("ValueError: captured control flow requires an inference session")
    var pi = s[]._program_index(pid)
    var body = s[].program(pid)
    var same = condition == pid and other == pid
    var chooser = OpsProgram()
    var otherwise = OpsProgram()
    var lends = slots_lend(s[], pi)
    if not same:
        chooser = s[].program(condition)
        otherwise = s[].program(other)
        _signature(body, chooser)
        _signature(body, otherwise)
        # the three read the same leaves: none of them may write one
        var ci = s[]._program_index(condition)
        var oi = s[]._program_index(other)
        var others = slots_lend(s[], ci)
        others = slots_lend(s[], oi) and others
        lends = lends and others
    var given = _slots_inputs(s[], pi, body, inputs)
    if len(gradients) != len(inputs):
        raise Error("ValueError: a VJP on lent slots takes one gradient destination per input (of no element where "
                    + "none is asked): " + String(len(inputs)) + " inputs, " + String(len(gradients)) + " destinations")
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    var st = ControlVjpState(held^, List[Int](), False)
    var named = List[Int]()
    # lane w1261: THE BODY'S REPLAY INVENTORY IS THE PROGRAM'S KEPT ONE (a copy of every node's words:
    # autograd/program_replay_metadata.mojo), made when the program was first kept (`_keep_owner`, in `slots_lend` above)
    # and LENT to this call, where every gradient ask of a solve made it again. It is given back on every way out. A
    # solver's session trains nothing, so no random key of it has moved
    var body_replay = ControlReplay()
    swap(body_replay.graph, s[].program_replays[pi][0].replay)
    body_replay.ready = True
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
        var outputs = List[Int]()
        if same:
            outputs = replay_handles(s[], body, body_replay, st.initial, st.leaves, st.temps, True)
        else:
            var choice_replay = ControlReplay()
            if control_decision(s[], chooser, choice_replay, st.initial, st.leaves, st.temps):
                outputs = replay_handles(s[], body, body_replay, st.initial, st.leaves, st.temps, True)
            else:
                var other_replay = ControlReplay()  # (another program's nodes: its own inventory, made here)
                outputs = replay_handles(s[], otherwise, other_replay, st.initial, st.leaves, st.temps, True)
        if len(seeds) != len(outputs):
            raise Error("ValueError: control VJP needs one seed per output")
        var seeds_used = seeds.copy()
        if contract:
            # lane w1261, THE 'dot' FORM (usermodel/replay.mojo THE DERIVED FORMS; usermodel/lower.mojo `_derive_record`'s
            # two nodes): the program's one output times the seed's words, summed: two recorded operations behind the
            # replay, whose one word is the value and whose gradient, seeded with 1, is J^T seed
            # lane w1418: WEIGHTS GIVEN APART (`weights_count` above 0; autograd/session_op_admit.mojo OWN_WEIGHTS): the
            # weights are that array and the seed's slot holds the cotangents of the one number, one word a pull, so
            # pull p is c_p J^T u: the same recorded replay and contraction, its backward seeded with c_p where the
            # form's own gradient seeds it with 1
            var apart = weights_count > 0
            if not same or len(outputs) != 1 or (pulls != 1 and not apart):
                raise Error("ValueError: the contraction of a program's output with its seed is asked of one program "
                            + "of one output, once")
            var y = outputs[0]
            var y_shape = s[].shape_nd(y)
            var m = y_shape.count()
            var weights_given = weights_count if apart else seeds[0].count
            if weights_given != m or m < 1:
                raise Error("ValueError: the weights of the contraction have the output's shape " + shape_text(y_shape)
                            + "; the lent slot holds " + String(weights_given) + " values")
            if s[].int_words[s[]._slot(y)]:
                raise Error("TypeError: the output of the program holds integer words; a lent slot takes float32 values")
            var ubuf = s[].tape.reserve(s[].ex, m)
            _slot_copy(s[].ex, ubuf, FP(unsafe_from_address=weights_at if apart else seeds[0].address), m)
            var hu = s[]._leaf(ubuf, y_shape)
            st.temps.append(hu)
            var ys: List[Tensor] = [s[].tensor(y)]
            var us: List[Int] = [hu]
            var contracted = s[]._directional(ys, us)
            var hd = s[]._add(contracted, 0, False, 0)
            st.temps.append(hd)
            outputs[0] = hd
            if apart:
                seeds_used[0] = LentSlot(seeds[0].address, seeds[0].offset, 1)  # (a cotangent: one word a pull)
            else:
                var unit = s[].tape.reserve(s[].ex, 1)
                var one = Args()
                one.p0 = unit
                one.f0 = Float32(1)
                s[].ex.launch[OP_FILL](one, 1)
                seeds_used[0] = LentSlot(Int(unit), 0, 1)
        if len(values) != len(outputs):
            raise Error("ValueError: a VJP on lent slots takes one destination per output: " + String(len(outputs))
                        + " outputs, " + String(len(values)) + " destinations")
        if pulls < 1 or (pulls > 1 and len(outputs) != 1):
            raise Error("ValueError: several products with J^T on one replay are asked of a program of one output, "
                        + "once or more: " + String(len(outputs)) + " outputs, " + String(pulls) + " products")
        var accumulated = False
        for k in range(len(outputs)):  # driver-loop: over the outputs (its value's copy, then its seeded backward)
            var h = outputs[k]
            var shape = s[].shape_nd(h)
            var n = shape.count()
            if seeds_used[k].count != n:
                raise Error("ValueError: control VJP seed must have its output's shape")
            if values[k].count != n:
                raise Error("ValueError: output " + String(k) + " has shape " + shape_text(shape) + "; its lent slot "
                            + "holds " + String(values[k].count) + " values")
            if s[].int_words[s[]._slot(h)]:
                raise Error("TypeError: output " + String(k) + " of the program holds integer words; a lent slot takes "
                            + "float32 values")
            var answered = s[].tensor(h)
            if n > 0:
                # (a recorded value is never written again by a backward: the copy is queued before it)
                s[]._settle_steps()
                var words = s[].tape.value_of(s[].ex, answered)
                _slot_copy(s[].ex, FP(unsafe_from_address=values[k].address), words, n)
                _slot_publish(s[].ex, values[k].address, n)
            var flows = s[].tape.requires_grad(answered)
            # the seed is the backward's own words (it may add into them): ONE buffer and one leaf of the output's count
            # for every pull, each pull's seed copied into it, device to device, behind the backward before it
            var seed = FP(unsafe_from_address=seeds_used[k].address)
            var seed_tensor = answered
            if flows:
                seed = s[].tape.reserve(s[].ex, max(n, 1))
                seed_tensor = s[].tape.variable_nd(s[].ex, seed, shape, False)
            for p in range(pulls):  # driver-loop: over the pulls (one seeded backward each; one for a single gradient)
                if flows:
                    _slot_copy(s[].ex, seed, FP(unsafe_from_address=seeds_used[k].address + 4 * p * step), n)
                    if s[].cbw.holds_rules():
                        s[].cbw_backward_seeded(answered, seed_tensor, accumulated)
                    elif s[].layer_nodes:
                        s[].tape.backward_with_rules(s[].ex, answered, seed_tensor,
                                                     LayerRules[ImportRules](ImportRules()), accumulated)
                    else:
                        s[].tape.backward_with_rules(s[].ex, answered, seed_tensor, ImportRules(), accumulated)
                if pulls > 1:
                    _slots_gradients(s[], st.initial, body, gradients, p * stride, negated)
            if flows:
                accumulated = True
        if pulls == 1:
            _slots_gradients(s[], st.initial, body, gradients, 0, negated)
        s[].ex.sync()  # the answers are written, and the lenders' buffers may be forgotten, when this returns
        s[].steps.release_parked()
        s[]._code_check()
    except error:
        try:
            s[].ex.sync()  # no queued launch reads or writes a lent word after the refusal
        except:
            pass  # the refusal below is the error the caller sees
        swap(body_replay.graph, s[].program_replays[pi][0].replay)
        control_vjp_release(s[], st)
        _slots_back(s[].ex, named)
        raise error
    swap(body_replay.graph, s[].program_replays[pi][0].replay)
    control_vjp_release(s[], st)
    _slots_back(s[].ex, named)
