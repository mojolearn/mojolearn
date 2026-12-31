# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Executed-path control-flow VJPs. Branch decisions are discrete: predicates
# run without recording, while selected operations and loop-carried state use
# one recording tape. No state copy or reset severs an iteration's parents.
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.ops_api import OpsSession, ops_session
from autograd.program import OpsProgram, PROGRAM_IN_IDS, same_shape
from autograd.program_control import _signature
from autograd.op_declared import OPR_INTS, op_result_ints  # lane w1131
from autograd.control_replay_metadata import ControlReplay
from autograd.cast_ops import upload_cast, upload_cast_i32
from autograd.tape import Tape
from autograd.session_layer_rules import LayerRules  # session-ops
from autograd.import_rules import ImportRules
from autograd.program_io import ProgramInput, HostArray
from autograd.rankn import ShapeN


def _parameter_leaf[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], handle: Int, mut leaves: Dict[Int, Int], mut temps: List[Int],
) raises -> Int:
    if handle in leaves:
        return leaves[handle]
    var slot = s._slot(handle)
    if s.owned[slot] == 0:
        raise Error("ValueError: control-flow parameters must be uploaded tensors")
    var grad = not s.int_words[slot]
    var t = s.tape.variable_nd(s.ex, FP(unsafe_from_address=s.owned[slot]), s.shapes[slot], grad)
    var h = s._add(t, 0, grad, 0)
    s.int_words[s._slot(h)] = not grad
    temps.append(h)
    leaves[handle] = h
    return h


def replay_handles[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, mut replay: ControlReplay,
    inputs: List[Int], mut leaves: Dict[Int, Int],
    mut temps: List[Int], recording: Bool,
) raises -> List[Int]:
    if len(inputs) != p.n_in:
        raise Error("ValueError: control-flow state has the wrong number of tensors")
    s.tape.record()
    replay.parameters.clear()
    for j in range(len(p.params)):  # driver-loop: over parameter references
        var slot = s._slot(p.params[j])
        if not same_shape(s.shapes[slot], p.param_shapes[j]):
            raise Error("ValueError: control-flow parameter changed shape")
        replay.parameters.append(_parameter_leaf(s, p.params[j], leaves, temps))
    if not recording:
        s.tape.no_grad()
    replay.prepare(p)
    ref params = replay.parameters
    ref values = replay.graph.values
    values.clear()
    for h in inputs:  # driver-loop: over current loop-state handles, not tensor data
        values.append(h)
    ref args = replay.graph.handles
    for k in range(p.n_nodes()):  # driver-loop: over the executed graph nodes
        args.clear()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over node references
            var value_ref = p.args[j]
            args.append(params[-value_ref - 1] if value_ref < 0 else values[value_ref])
        ref node = replay.graph.nodes[k]
        # VJP control replay uses the captured dropout key unchanged, exactly as
        # before; this operation-local inventory never receives training offsets.
        var h = s._program_op(k, p.code[k], args, node.ints, node.fs)
        temps.append(h)
        values.append(h)
    var outputs = List[Int]()
    for j in range(len(p.outs)):  # driver-loop: over output references
        var value_ref = p.outs[j]
        outputs.append(params[-value_ref - 1] if value_ref < 0 else values[value_ref])
    s.tape.record()
    return outputs^


def control_decision[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], condition: OpsProgram, mut replay: ControlReplay, state: List[Int],
    mut leaves: Dict[Int, Int], mut temps: List[Int],
) raises -> Bool:
    var outs = replay_handles(s, condition, replay, state, leaves, temps, False)
    if len(outs) != 1 or s.shape_nd(outs[0]).count() != 1:
        raise Error("ValueError: control-flow condition must return one scalar")
    var value = s.scalar(outs[0])
    if (bitcast[DType.uint32](value) & UInt32(0x7fffffff)) >= UInt32(0x7f800000):
        raise Error("ValueError: control-flow condition must be finite")
    return value != 0


# ---------------------------------------------------------------- entries
# The typed entries behind program_control_grad_pyapi.mojo, in the old
# order: control_vjp_prepare checks the programs, the door converts the
# inputs, control_vjp_forward records the executed path, the door converts
# one seed per output, and control_vjp_finish runs the seeded backward and
# downloads values and gradients to the host. control_vjp_abort releases a
# recorded path when the seeds cannot be converted.
struct ControlVjpPlan(Movable):
    var body: OpsProgram
    var condition: OpsProgram
    var other: OpsProgram
    var is_loop: Bool
    var maximum: Int

    def __init__(out self, var body: OpsProgram, var condition: OpsProgram, var other: OpsProgram,
                 is_loop: Bool, maximum: Int):
        self.body = body^
        self.condition = condition^
        self.other = other^
        self.is_loop = is_loop
        self.maximum = maximum


struct ControlVjpState(Movable):
    var held: Tape
    var buffers: List[FP]
    var temps: List[Int]
    var initial: List[Int]
    var leaves: Dict[Int, Int]
    var outputs: List[Int]
    var parameters: List[Int]
    var explicit_parameters: Bool
    var iterations: Int
    var stopped: Bool

    def __init__(out self, var held: Tape, var parameters: List[Int], explicit_parameters: Bool):
        self.held = held^
        self.buffers = List[FP]()
        self.temps = List[Int]()
        self.initial = List[Int]()
        self.leaves = Dict[Int, Int]()
        self.outputs = List[Int]()
        self.parameters = parameters^
        self.explicit_parameters = explicit_parameters
        self.iterations = 0
        self.stopped = False


struct ControlVjpResult(Movable):
    """Output values, then per initial input and per parameter (in
    `parameters` order) its gradient; `*_present` is False where the tensor
    holds int32 ids (no gradient)."""
    var values: List[HostArray]
    var input_gradients: List[HostArray]
    var input_present: List[Bool]
    var parameters: List[Int]
    var parameter_gradients: List[HostArray]
    var parameter_present: List[Bool]
    var iterations: Int
    var stopped: Bool

    def __init__(out self):
        self.values = List[HostArray]()
        self.input_gradients = List[HostArray]()
        self.input_present = List[Bool]()
        self.parameters = List[Int]()
        self.parameter_gradients = List[HostArray]()
        self.parameter_present = List[Bool]()
        self.iterations = 0
        self.stopped = False


def _gradient_queue[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], h: Int, mut arrays: List[HostArray], mut present: List[Bool], mut queued: Bool,
) raises:
    """Tensor h's gradient as one more host array of `arrays`, its copy QUEUED (lane w1131: the words are there after the
    caller's one `sync`; `queued` says that one is owed). The array's words stay where they are when `arrays` grows."""
    if s.int_words[s._slot(h)]:
        arrays.append(HostArray(ShapeN.of([1])))
        present.append(False)
        return
    var shape = s.shape_nd(h)
    var a = HostArray(shape)
    try:
        var gradient = s.tape.gradient(s.tensor(h))
        queued = True
        s.ex.download_async(FP(unsafe_from_address=Int(a.data.unsafe_ptr())), gradient, shape.count())
    except error:
        # A disconnected leaf has the exact zero VJP. HostArray's zero fill
        # supplies zero bits; do not hide other failures. (`Tape.gradient` says it before any copy is queued.)
        if not String(error).startswith("tensor has no gradient:"):
            raise error
    arrays.append(a^)
    present.append(True)


def control_vjp_prepare[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, body_id: Int, programs: List[Int], maximum: Int,
) raises -> ControlVjpPlan:
    """programs = [condition sid, condition id, other sid, other id (0 for a
    while loop)]."""
    if programs[0] != sid or programs[2] != sid:
        raise Error("ValueError: control-flow programs must belong to the same session")
    var s = ops_session[E, KIND](sid)
    if s[].tape.is_recording():
        raise Error("ValueError: captured control flow requires an inference session")
    var body = s[].program(body_id)
    var condition = s[].program(programs[1])
    var is_loop = programs[3] == 0
    var other = body.copy() if is_loop else s[].program(programs[3])
    _signature(body, condition)
    _signature(body, other)
    if is_loop and len(body.outs) != body.n_in:
        raise Error("ValueError: while_loop body must return one tensor per input")
    if is_loop:
        for k in range(body.n_in):  # driver-loop: over loop state input kinds
            if body.in_kinds[k] == PROGRAM_IN_IDS:
                raise Error("ValueError: while_loop state inputs must hold floating-point values")
        for k in range(len(body.outs)):  # driver-loop: over loop state output metadata
            var value_ref = body.outs[k]
            if value_ref >= body.n_in:
                var node = value_ref - body.n_in
                var at = body.i_at[node]
                var picked = body.ints[at + 2] if body.i_at[node + 1] - at > 2 else 0
                if op_result_ints(body.code[node], picked) == OPR_INTS:
                    raise Error("ValueError: while_loop state outputs must hold floating-point values")
    return ControlVjpPlan(body^, condition^, other^, is_loop, maximum)


def control_vjp_release[E: Exec & Movable & Deinitable](mut s: OpsSession[E], mut st: ControlVjpState) raises:
    s._drop_temps(st.temps)
    s.tape.no_grad()
    swap(st.held, s.tape)
    swap(st.held, s.prog_tape)
    for k in range(len(st.buffers)):  # driver-loop: over input and seed owners
        s.ex.free(st.buffers[k])


def control_vjp_forward[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, plan: ControlVjpPlan, var prepared: List[ProgramInput], requested: List[Int],
    explicit_parameters: Bool,
) raises -> ControlVjpState:
    var s = ops_session[E, KIND](sid)
    var body = plan.body.copy()
    var parameters = List[Int]()
    if explicit_parameters:
        for j in range(len(requested)):  # driver-loop: over requested VJP parameters
            var h = requested[j]
            for old in parameters:  # driver-loop: over previous requested parameters
                if h == old:
                    raise Error("ValueError: control VJP lists a parameter twice")
            parameters.append(h)
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    var st = ControlVjpState(held^, parameters^, explicit_parameters)
    var body_replay = ControlReplay()
    var condition_replay = ControlReplay()
    var other_replay = ControlReplay()
    try:
        s[].tape.reset()
        s[].tape.record()
        for k in range(len(prepared)):  # driver-loop: over initial state inputs
            var shape = prepared[k].shape
            var buf = s[].ex.alloc(shape.count())
            st.buffers.append(buf)
            var ids = body.in_kinds[k] == PROGRAM_IN_IDS
            if ids:
                upload_cast_i32(s[].ex, buf, prepared[k].src, "control-flow ids")
            else:
                upload_cast(s[].ex, buf, prepared[k].src)
            var t = s[].tape.variable_nd(s[].ex, buf, shape, not ids)
            var h = s[]._add(t, 0, not ids, 0)
            s[].int_words[s[]._slot(h)] = ids
            st.temps.append(h)
            st.initial.append(h)
        _ = prepared^  # retain scalar-list owners through every upload
        for j in range(len(st.parameters)):  # driver-loop: over requested parameter leaves
            _ = _parameter_leaf(s[], st.parameters[j], st.leaves, st.temps)
        var outputs = st.initial.copy()
        if plan.is_loop:
            while True:  # driver-loop: over graph iterations bounded by max_iterations
                if not control_decision(s[], plan.condition, condition_replay, outputs, st.leaves, st.temps):
                    st.stopped = True
                    break
                if st.iterations == plan.maximum:
                    break
                outputs = replay_handles(s[], body, body_replay, outputs, st.leaves, st.temps, True)
                for k in range(len(outputs)):  # driver-loop: over loop state output kinds
                    if s[].shape_nd(outputs[k]).ndim != body.in_shapes[k].ndim:
                        raise Error("ValueError: while_loop body must preserve each state tensor's rank")
                    if s[].int_words[s[]._slot(outputs[k])]:
                        raise Error("ValueError: while_loop state outputs must hold floating-point values")
                st.iterations += 1
        elif control_decision(s[], plan.condition, condition_replay, st.initial, st.leaves, st.temps):
            outputs = replay_handles(s[], body, body_replay, st.initial, st.leaves, st.temps, True)
        else:
            outputs = replay_handles(s[], plan.other, other_replay, st.initial, st.leaves, st.temps, True)
        st.outputs = outputs^
    except error:
        control_vjp_release(s[], st)
        raise error
    return st^


def control_vjp_abort[E: Exec & Movable & Deinitable, KIND: Int](sid: Int, var st: ControlVjpState) raises:
    var s = ops_session[E, KIND](sid)
    control_vjp_release(s[], st)


def control_vjp_finish[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, var st: ControlVjpState, var seeds: List[ProgramInput],
) raises -> ControlVjpResult:
    var s = ops_session[E, KIND](sid)
    var result = ControlVjpResult()
    # ONE WAIT (lane w1131): every output's value, every input's and every parameter's gradient is copied behind the work
    # that writes it (`Exec.download_async`) and one `sync` lands them all; each had a wait of its own. A recorded value
    # is never written again by a backward, so its copy reads the words the read-back between two backwards read.
    # `queued`: copies into `result` are owed a wait. `unchecked`: an output's value was queued and the deferred check of
    # the class losses' codes, which stood after the first read-back, has not been made.
    var queued = False
    var unchecked = False
    try:
        var accumulated = False
        for k in range(len(st.outputs)):  # driver-loop: over seeded output VJPs
            var h = st.outputs[k]
            var shape = s[].shape_nd(h)
            if not same_shape(shape, seeds[k].shape):
                raise Error("ValueError: control VJP seed must have its output's shape")
            var buf = s[].ex.alloc(shape.count())
            st.buffers.append(buf)
            upload_cast(s[].ex, buf, seeds[k].src)
            var value = HostArray(shape)
            var out = s[].tensor(h)
            if shape.count() > 0:  # (OpsSession.download's own rule: nothing is copied for a tensor of no element)
                s[]._settle_steps()
                var words = s[].tape.value_of(s[].ex, out)
                queued = True
                s[].ex.download_async(FP(unsafe_from_address=Int(value.data.unsafe_ptr())), words, shape.count())
                unchecked = True
            result.values.append(value^)
            if s[].tape.requires_grad(out):
                var seed_tensor = s[].tape.variable_nd(s[].ex, buf, shape, False)
                if s[].cbw.holds_rules():
                    # lane w878: the replay recorded a custom node (a custom operation, or a function node's rule), whose
                    # backward ended in "custom backward rule not registered" (one Bool read per output)
                    s[].cbw_backward_seeded(out, seed_tensor, accumulated)
                elif s[].layer_nodes:
                    # session-ops: the replay recorded a Sequential layer node (one Bool test per output)
                    s[].tape.backward_with_rules(s[].ex, out, seed_tensor, LayerRules[ImportRules](ImportRules()),
                                                 accumulated)
                else:
                    s[].tape.backward_with_rules(s[].ex, out, seed_tensor, ImportRules(), accumulated)
                accumulated = True
        _ = seeds^  # retain scalar-list owners through every seed upload
        for k in range(len(st.initial)):  # driver-loop: over initial input VJPs
            _gradient_queue(s[], st.initial[k], result.input_gradients, result.input_present, queued)
        if not st.explicit_parameters:
            var executed = List[Int]()
            for item in st.leaves.items():  # driver-loop: over executed parameter leaves
                executed.append(item.key)
            for k in range(len(executed)):  # driver-loop: over executed parameter leaves
                st.parameters.append(executed[k])
        for k in range(len(st.parameters)):  # driver-loop: over requested parameter VJPs
            result.parameters.append(st.parameters[k])
            _gradient_queue(s[], st.leaves[st.parameters[k]], result.parameter_gradients, result.parameter_present,
                            queued)
        if queued:
            s[].ex.sync()
            queued = False
            s[].steps.release_parked()  # (as `OpsSession.download`, after the wait: the step ops' parked stages)
            if unchecked:
                unchecked = False
                s[]._code_check()  # (as `OpsSession.download`: nothing when no class loss is listed)
        result.iterations = st.iterations
        result.stopped = st.stopped
    except error:
        if queued:
            # no queued copy writes a host array of `result` after it is gone (a wait that fails lands nothing and forgets
            # the copies' addresses: sequence/exec_device.mojo `DeviceExec.sync`)
            try:
                s[].ex.sync()
            except:
                unchecked = False  # (the device's failure: no flag of its can be read, and the failure below is the one
                # the caller sees)
        _ = len(result.values) + len(result.input_gradients) + len(result.parameter_gradients)  # (alive to the wait)
        if unchecked:
            # a class code outside the classes was refused after the first output's read-back, before anything that can
            # fail later: it is still the refusal the caller sees
            try:
                s[].steps.release_parked()
                s[]._code_check()
            except refused:
                control_vjp_release(s[], st)
                raise refused^
        control_vjp_release(s[], st)
        raise error
    control_vjp_release(s[], st)
    return result^
