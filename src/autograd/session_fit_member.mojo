# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROGRAM'S FITS OF THE NN_SESSION MEMBER (audit w981a, 2026-12-28: moved unchanged out of
autograd/session_member.mojo; autograd/session_parts.mojo THE CALL OF A PART): Program.fit in its forms (arrays, a
BatchSource, a schedule, a validation set, a grad scaler, periodic checkpoints) and fit_if. One entry,
`session_fit_v1`, the state's `route.third`: once per fit call; the training loops of autograd/program_runtime.mojo run
inside it, so nothing crosses a unit per epoch or batch.

ONE BODY, THE COLUMN, THE STORE: autograd/session_member.mojo's module note. No state."""
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_state_entry import member_state_find
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.amp_scaler import AmpScaler, amp_scaler_at  # lane mixed-precision2: Program.fit(grad_scaler=)
from autograd.amp_scaler import amp_scaler_saved, amp_scaler_restore  # lane w1065: its state in a checkpoint
from autograd.autograd_program_run import program_fit_loss_kind
from autograd.batch_source import ProgramTrainingSource, batch_source_part_of
from autograd.ops_api import OpsSession, OPS_HOST, OPS_DEVICE
from autograd.program_entries import (
    program_fit_parameters, program_fit_native, program_fit_extras, program_fit_source,
)
from autograd.program_io import ProgramInput
from autograd.program_runtime import FitExtras
from autograd.program_runtime import ProgramFitPeriod  # lane driver-gaps
from autograd.program_training_checkpoint import program_training_save_at, ProgramArrayPosition  # lane driver-gaps
from autograd.amp_words import ProgramScalerState  # lane w1065: a checkpoint's scaler
from autograd.session_op_admit import SessionArgs, SessionArrays, SessionSink
from autograd.session_parts import (
    SESSION_Q_PROGRAM_FIT, SESSION_Q_PROGRAM_FIT_IF, session_part_open, session_call_arrays, session_call_sink,
    session_call_answer, _session_ptr, _owner_slot, _program_component, _source_of_handle, _need_sealed, _source_open,
    _fit_parameters, _program_inputs, _sized_alone,
)
from autograd.session_store import _SlotPtr

comptime _F64P = Pointer[Float64, MutUntrackedOrigin]


@always_inline
def _scaler_at(address: Int) -> MutPointer[AmpScaler, MutUntrackedOrigin]:
    """The GradScaler at a registry address (autograd/amp_scaler.mojo THE REGISTRY; its member state keeps it)."""
    return MutPointer[AmpScaler, MutUntrackedOrigin](unsafe_from_address=address)


def _fit_grad_scaler(handle: Int) raises -> Int:
    """lane mixed-precision2: Program.fit's grad_scaler value: the address of an ENABLED nn.GradScaler's state
    (autograd/amp_scaler.mojo THE REGISTRY), 0 for a disabled one (torch's pass-through); anything else refused."""
    var address = 0
    if handle != 0:
        address = amp_scaler_at(member_state_find(handle)[].state)
    if address == 0:
        raise Error("TypeError: Program.fit(grad_scaler=) takes a mojolearn.nn.GradScaler")
    if not _scaler_at(address)[].enabled:
        return 0
    return address


def _scaler_state(address: Int) -> ProgramScalerState:
    """Lane w1065: the state a checkpoint of this fit keeps of the enabled GradScaler at `address` (0: none)."""
    if address == 0:
        return ProgramScalerState()
    return amp_scaler_saved(_scaler_at(address)[])


def _program_fit[E: Exec & Movable & Deinitable, KIND: Int](
    slot: _SlotPtr, s: Pointer[OpsSession[E], MutUntrackedOrigin], sid: Int, query: Int, a: SessionArgs,
    arrays: SessionArrays, mut sink: SessionSink,
) raises:
    """Program.fit (*arrays, targets, optimizer, parameters, loss, epochs, batch_size, shuffle, seed, huber_delta,
    tol, n_iter_no_change, source, steps, schedule, validation, validation_targets, validation_program,
    check_val_every_n_epoch) and fit_if (condition, otherwise, *arrays, targets, optimizer, parameters, loss, epochs,
    batch_size, shuffle, seed, huber_delta, tol, n_iter_no_change): bindings/autograd_program_public_dispatch_pyapi_
    pack.mojo's FIT branch and bindings/autograd_program_pyapi_door.mojo `ops_program_fit_native_py` /
    `_extras_py` / `_source_py` over typed values. The finals hold the keyword parameters (fit: 0 optimizer,
    1 parameters, 2 loss, 3 epochs, 4 batch_size, 5 shuffle, 6 seed, 7 huber_delta, 8 tol, 9 n_iter_no_change,
    10 source, 11 steps, 12 schedule, 13 validation (its array count: C has no list of arrays as a value),
    14 validation_program, 15 check_val_every_n_epoch, 16 targets given (a bool: the array after the inputs);
    fit_if: 0 condition, 1 otherwise, then the fit's 0 .. 9 shifted by two, 12 targets given). The array block:
    the inputs, then targets when given, then the validation inputs, then validation_targets when given. The
    attributes `loss_curve_`, `n_iter_`, `branch_counts_`, `validation_curve_` are kept on the state."""
    var pid = slot[].pid
    var p = s[].program(pid)
    var if_form = query == SESSION_Q_PROGRAM_FIT_IF
    var o = 2 if if_form else 0
    var condition = 0
    var otherwise = 0
    if if_form:
        condition = _program_component(a.handle_of(0), slot[].owner, "condition")
        otherwise = _program_component(a.handle_of(1), slot[].owner, "otherwise")
    if not a.is_text(o + 2):
        raise Error("TypeError: Program loss requires an exact native string")
    var kind = program_fit_loss_kind(a.text(o + 2))
    var targets_given = a.truthy(12 if if_form else 16)
    var count = a.integer(o + 3, "epochs", 1)
    var opt = a.integer(o + 0, "optimizer", 1)
    var explicit = _fit_parameters(a, o + 1)
    var tol_given = not a.nil(o + 8)
    var streamed = (not if_form) and not a.nil(10)
    # lane mixed-precision2: grad_scaler (fit's final 19, after lane dist-train's 17 and 18; fit_if takes none): an
    # enabled nn.GradScaler's state, the loop's SCALED instance (a disabled scaler passes through: the plain fit)
    var scaler_address = 0
    var scaler_given = not if_form and not a.nil(19)
    if scaler_given:
        scaler_address = _fit_grad_scaler(a.handle_of(19))
    # lane w1065: a program loaded from a checkpoint a scaled fit wrote gives the saved state to the scaler of its next
    # fit, once (one Bool test a fit for every other program); torch's user loads scaler.state_dict() beside the model's
    if slot[].array_at.scaler.present:
        if not scaler_given:
            raise Error("ValueError: Program.fit: the training checkpoint was written by a fit with grad_scaler=; give "
                        + "grad_scaler= a mojolearn.nn.GradScaler, which takes the saved scale and growth count (or a "
                        + "disabled one to train unscaled from here)")
        if scaler_address != 0:
            amp_scaler_restore(_scaler_at(scaler_address)[], slot[].array_at.scaler)
    # lane w1223: recompute_every (fit's final 20; fit_if takes none): activation checkpointing of the step
    # (autograd/program_kept.mojo `keep_training`): None (-1) keeps every activation, 0 is the count rule, k the caller's
    # stride. Read once a fit; the fit's entries hand it to `keep_training`, which makes the step's description for it.
    var recompute = -1
    if not if_form and not a.nil(20):
        recompute = a.integer(20, "recompute_every", 0)
    var curve = List[Float32](length=count, fill=Float32(0))
    if streamed:
        # ops_program_fit_source_py (bindings/autograd_program_pyapi_door.mojo:655)
        if not a.nil(12) or a.integer(13, "validation", 0) > 0:
            raise Error("ValueError: Program.fit(source=) does not take schedule= or validation=")
        if arrays.count != 0:
            raise Error("ValueError: Program.fit(source=) takes no arrays: the source supplies every input")
        if targets_given:
            raise Error("ValueError: Program.fit(source=) takes its targets from the source (target='targets'); omit targets")
        if tol_given:
            raise Error("ValueError: Program.fit(source=) does not take tol: pass tol=None")
        var max_steps = 0 if a.nil(11) else a.integer(11, "steps", 1)
        var params = program_fit_parameters[E, KIND](sid, pid, otherwise, explicit[0], explicit[1])
        var source = _source_of_handle(a.handle_of(10), "Program.fit(source=)")
        var fit_batch = a.integer(4, "batch_size", 1)
        if fit_batch != 32 and fit_batch != source[].spec.batch:
            raise Error("ValueError: Program.fit(source=) trains the source's batches (BatchSource(batch_size="
                        + String(source[].spec.batch) + ")); omit batch_size or open the source with batch_size="
                        + String(fit_batch))
        if not a.truthy(5) and source[].spec.shuffle:
            raise Error("ValueError: Program.fit(source=) trains in the source's order (BatchSource(shuffle=True)); "
                        + "omit shuffle or open the source with shuffle=False")
        var fit_seed = a.seed64(6, "seed")
        if fit_seed != 0 and fit_seed != source[].spec.seed:
            raise Error("ValueError: Program.fit(source=) draws its order from the source's seed (BatchSource(seed="
                        + String(source[].spec.seed) + ")); omit seed or open the source with that seed")
        var src = _source_open(source)
        # lane dist-train (2026-12-07): fit(source=, checkpoint_every=k, checkpoint_path=p) (finals 17, 18): the same
        # fit in chunks of k batches, save_training's file written after each (the source's consumed position with
        # its binding words: Session.load_training and fit(source=) continue at the next batch, no step lost or
        # repeated). Each chunk is one program_fit_source call over the rest of the run (the streamed instance's own
        # cap, `max_steps`); its iterations' loss words are appended in order. Nothing changes without the keyword.
        var every = 0 if a.nil(17) else a.integer(17, "checkpoint_every", 1)
        if every > 0:
            var path = a.text(18)
            if path.byte_length() == 0:
                raise Error("ValueError: Program.fit: checkpoint_every needs checkpoint_path, the file each period "
                            + "replaces")
            _need_sealed(source[].spec, "a training checkpoint with source=")
            var delta = a.f32(7, "huber_delta")
            var nb = src[].n_batches
            var at = src[].pending()
            var end_epoch = at[0] + count
            var words = List[Float32]()
            var ran = 0
            var taken = 0
            while True:  # driver-loop: over the checkpoint periods (each a program_fit_source call)
                at = src[].pending()
                var left = end_epoch - at[0]
                var cap = every
                if max_steps > 0:
                    cap = min(every, max_steps - taken)
                if left <= 0 or cap <= 0:
                    break
                var part = List[Float32](length=left, fill=Float32(0))
                var r = program_fit_source[E, KIND](sid, pid, src[], kind, delta, opt, params, left, cap,
                                                    FP(unsafe_from_address=Int(part.unsafe_ptr())), 0, 0,
                                                    scaler_address, recompute)
                for k in range(r.branches[2]):  # driver-loop: over this period's loss words
                    words.append(part[k])
                ran += r.branches[2]
                var moved = (r.epoch - at[0]) * nb + r.consumed - at[1]
                taken += moved
                source[].spec.epoch = r.epoch
                source[].spec.consumed = r.consumed
                var state = ProgramArrayPosition()  # (no array position: the source part holds the fit's)
                state.scaler = _scaler_state(scaler_address)  # lane w1065: each period's fit left the scaler at its end
                _ = program_training_save_at[E, KIND](sid, pid, opt, path, batch_source_part_of(source[].spec), state)
                if moved <= 0:
                    # audit-dist (2026-12-07): a period that consumed no batch (a source with no batches) would
                    # repeat forever, rewriting the file each time; the position cannot move, so the fit ends here
                    break
            slot[].array_at.scaler = ProgramScalerState()  # lane w1065: a loaded scaler state was taken
            _fit_kept(slot, words, ran, False, 0, 0)
            _fit_out(slot, sink)
            return
        var result = program_fit_source[E, KIND](sid, pid, src[], kind, a.f32(7, "huber_delta"), opt, params, count,
                                                 max_steps, FP(unsafe_from_address=Int(curve.unsafe_ptr())), 0, 0,
                                                 scaler_address, recompute)
        source[].spec.epoch = result.epoch
        source[].spec.consumed = result.consumed
        slot[].array_at.scaler = ProgramScalerState()  # lane w1065: as above
        _fit_kept(slot, curve, result.branches[2], False, 0, 0)
        _fit_out(slot, sink)
        return
    if not a.nil(11) and not if_form:
        raise Error("ValueError: Program.fit steps applies to a source (source=)")
    # lane driver-gaps (2026-12-08): fit(arrays, checkpoint_every=k, checkpoint_path=p) (finals 17, 18): the
    # training checkpoint (save_training's file, THE ARRAY POSITION: autograd/program_training_checkpoint.mojo) every
    # k batches, at a batch boundary, written from inside the loop (the PERIODIC instance, autograd/program_runtime.
    # mojo); Session.load_training and fit on the same arrays continue at the next batch, no step lost or repeated
    var every = 0
    var ck_path = String("")
    if not if_form and not a.nil(17):
        every = a.integer(17, "checkpoint_every", 1)
        ck_path = a.text(18)
        if ck_path.byte_length() == 0:
            raise Error("ValueError: Program.fit: checkpoint_every needs checkpoint_path, the file each period "
                        + "replaces")
        if tol_given or not a.nil(12) or a.integer(13, "validation", 0) > 0:
            raise Error("ValueError: Program.fit(checkpoint_every=) on arrays takes no tol= (a stop may undo epochs "
                        + "after a checkpoint), schedule= or validation=")
    if (kind == 0) == targets_given:
        raise Error("ValueError: omit targets only when loss='output'")
    var tol = Float32(0)
    var patience = 0
    if tol_given:
        tol = a.f32(o + 8, "tol")
        patience = a.integer(o + 9, "n_iter_no_change", 1)
    var batch = a.integer(o + 4, "batch_size", 1)
    var seed_word = a.seed64(o + 6, "seed")
    var n_in = p.n_in
    var owners = _program_inputs(p, arrays, 0, n_in, True, List[Int]())
    var target_owners = List[ProgramInput]()
    var at = n_in
    if kind != 0:
        var made = arrays.input(at, "targets", False)
        target_owners.append(ProgramInput(made[0], made[1], List[Float64](), List[Int64]()))
        at += 1
    var extras_wanted = (not if_form) and (not a.nil(12) or a.integer(13, "validation", 0) > 0)
    # lane driver-gaps: a program loaded from a checkpoint taken inside an epoch continues at its batch (one Bool
    # test a fit for every other program); the position is used once
    var array_first = 0
    if slot[].array_at.present:
        if if_form or extras_wanted:
            raise Error("ValueError: Program.fit continues a checkpoint taken inside an epoch as a plain fit on "
                        + "arrays: no condition, schedule= or validation=")
        var rows = owners[0].shape.d[0] if len(owners) > 0 else 0
        slot[].array_at.refuse(rows, batch, a.truthy(o + 5), seed_word, _optimizer_epoch[E](s, opt))
        array_first = slot[].array_at.batch
    if not extras_wanted:
        var params = program_fit_parameters[E, KIND](sid, pid, otherwise, explicit[0], explicit[1])
        var period = ProgramFitPeriod()
        var period_at = 0
        if every > 0:
            period.call.append(_program_period_write[E, KIND])
            period.every = every
            period.sid = sid
            period.pid = pid
            period.optimizer = opt
            period.path = ck_path.copy()
            period.rows = owners[0].shape.d[0] if len(owners) > 0 else 0
            period.batch_size = batch
            period.shuffle = a.truthy(o + 5)
            period.seed = seed_word
            period.scaler = scaler_address  # lane w1065: saved with the training state (0: none)
            period_at = Int(Pointer(to=period))
        var branches = program_fit_native[E, KIND](sid, pid, owners^, target_owners^, kind, a.f32(o + 7,
            "huber_delta"), opt, params, count, batch, a.truthy(o + 5), seed_word,
            FP(unsafe_from_address=Int(curve.unsafe_ptr())), condition, otherwise, tol, patience, scaler_address,
            period_at, array_first, recompute)
        _ = period.written  # read through its address by the loop's periods
        slot[].array_at = ProgramArrayPosition()  # the position was continued (lane driver-gaps)
        _fit_kept(slot, curve, branches[2], if_form, branches[0], branches[1])
        _fit_out(slot, sink)
        return
    # ops_program_fit_extras_py (bindings/autograd_program_pyapi_door.mojo:559): schedule and / or validation
    var params = program_fit_parameters[E, KIND](sid, pid, 0, explicit[0], explicit[1])
    var extras = FitExtras()
    if not a.nil(12):
        if a.count(12) != 5:
            raise Error("ValueError: Program.fit schedule must be (parameter, start, end, warmup, 'epoch' or 'step')")
        # the schedule (parameter, start, end, warmup, unit): a NUMBERS value of four numbers and the unit's code
        # (0 'epoch', 1 'step') as its fifth: a C tuple holds numbers only
        var text = String("TypeError: schedule values must be numbers")
        extras.schedule_param = a.item(12, 0, "schedule parameter", 1)
        extras.schedule_start = a.real_item(12, 1, text)
        extras.schedule_end = a.real_item(12, 2, text)
        extras.schedule_warmup = a.item(12, 3, "schedule warmup", 0)
        var unit = a.item(12, 4, "schedule unit", 0)
        if unit != 0 and unit != 1:
            raise Error("ValueError: Program.fit schedule unit must be 'epoch' or 'step'")
        extras.schedule_steps = unit == 1
        if not explicit[0]:
            var kept = List[Int]()
            for k in range(len(params)):  # small-loop(params: the program's parameter handles): admission, no data
                if params[k] != extras.schedule_param:
                    kept.append(params[k])
            params = kept^
    var val_owners = List[ProgramInput]()
    var val_target_owners = List[ProgramInput]()
    var val_curve = List[Float32]()
    var has_validation = a.integer(13, "validation", 0) > 0
    if has_validation:
        val_owners = _program_inputs(p, arrays, at, a.integer(13, "validation", 0), True, List[Int]())
        at += n_in
        if kind != 0:
            if at >= arrays.count:
                raise Error("ValueError: Program.fit validation with a named loss needs validation_targets")
            var made = arrays.input(at, "validation_targets", False)
            val_target_owners.append(ProgramInput(made[0], made[1], List[Float64](), List[Int64]()))
        extras.val_program = 0 if a.nil(14) else _program_component(a.handle_of(14), slot[].owner,
                                                                     "validation_program")
        extras.val_every = a.integer(15, "check_val_every_n_epoch", 1)
        val_curve = List[Float32](length=count, fill=Float32(0))
        extras.val_curve = Int(val_curve.unsafe_ptr())
    var ran = program_fit_extras[E, KIND](sid, pid, owners^, target_owners^, val_owners^, val_target_owners^, kind,
        a.f32(7, "huber_delta"), opt, params, count, batch, a.truthy(5), seed_word,
        FP(unsafe_from_address=Int(curve.unsafe_ptr())), tol, patience, extras, scaler_address, recompute)
    slot[].array_at.scaler = ProgramScalerState()  # lane w1065: a loaded scaler state was taken
    _fit_kept(slot, curve, ran[2], False, 0, 0)
    if has_validation:
        slot[].has_validation = True
        slot[].validation_curve.clear()
        for k in range(ran[2]):  # small-loop(the epochs run: one word each, PACK)
            slot[].validation_curve.append(Float64(val_curve[k]))
    _fit_out(slot, sink)
    _ = len(val_curve)  # written by the fit through extras.val_curve


def _optimizer_epoch[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], optimizer: Int
) raises -> Int:
    """Lane driver-gaps: the optimizer's schedule epoch (the epoch whose row order a fit on arrays draws)."""
    return s[].opts[s[]._opt_index(optimizer)].epoch


def _program_period_write[E: Exec & Movable & Deinitable, KIND: Int](address: Int) abi("C") -> Int:
    """Lane driver-gaps: Program.fit(arrays, checkpoint_every=)'s writer (autograd/program_runtime.mojo
    ProgramFitPeriod): save_training's one builder with THE ARRAY POSITION the loop set (batch 0: an epoch
    boundary, no position). 0 written; 1 refused, the words in the period's `error`."""
    var per = Pointer[ProgramFitPeriod, MutUntrackedOrigin](unsafe_from_address=address)
    try:
        var position = ProgramArrayPosition()
        if per[].batch > 0:
            position.present = True
            position.epoch = per[].epoch
            position.batch = per[].batch
            position.rows = per[].rows
            position.batch_size = per[].batch_size
            position.shuffle = per[].shuffle
            position.seed = per[].seed
        position.scaler = _scaler_state(per[].scaler)  # lane w1065 (the loop brought it to the period's step)
        var no_source = ProgramTrainingSource()
        _ = program_training_save_at[E, KIND](per[].sid, per[].pid, per[].optimizer, per[].path, no_source,
                                              position)
        per[].written += 1
        return 0
    except error:
        per[].error = String(error)
        return 1


def _fit_kept(slot: _SlotPtr, curve: List[Float32], ran: Int, branches: Bool, yes: Int, no: Int):
    """The fit's attributes on the state: `loss_curve_` (the epochs that ran), `n_iter_`, `branch_counts_`."""
    slot[].loss_curve.clear()
    for k in range(ran):  # small-loop(the epochs run: one word each, PACK)
        slot[].loss_curve.append(Float64(curve[k]))
    slot[].n_iter = ran
    slot[].has_branches = branches
    slot[].branch_true = yes
    slot[].branch_false = no
    slot[].has_validation = False
    slot[].fitted = True


def _fit_out(slot: _SlotPtr, sink: SessionSink) raises:
    """Program.fit returns the Program (C55 "self"); its curve also as RESULT fields for one-call readers. A fit given
    held-out rows answers their curve too (the schema's output `validation_curve_`, its "when" the param validation)."""
    _curve_out(slot[].loss_curve, "loss_curve_", sink)
    sink.put_int(2, "n_iter_", slot[].n_iter)  # schema output 2 (self, loss_curve_, n_iter_): a caller's dst is there
    if slot[].has_validation:
        _curve_out(slot[].validation_curve, "validation_curve_", sink)


def _curve_out(curve: List[Float64], name: String, sink: SessionSink) raises:
    """One curve of a fit as a float64 RESULT vector `name`. Once or twice a fit."""
    var data = List[UInt8](length=8 * len(curve), fill=0)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(curve)):  # small-loop(the epochs run, PACK)
        dst[unsafe_offset=k] = curve[k]
    sink.put_field(ResultArray(name.copy(), MEMBER_F64, 1, len(curve), 0, data^))


# ---------------------------------------------------------------- the entry


def _fit_part[E: Exec & Movable & Deinitable, KIND: Int](operation: Int, aa: Int, na: Int, np: Int, nf: Int) raises:
    if operation != SESSION_Q_PROGRAM_FIT and operation != SESSION_Q_PROGRAM_FIT_IF:
        raise Error("NotImplementedError: mojolearn core: Program method number " + String(operation) + " is not a fit")
    var request = session_part_open(aa, na, np, nf)
    var call = request[0]
    var slot = request[1]
    var a = SessionArgs(call[].values, call[].value_count)
    var arrays = session_call_arrays(call)
    var sink = session_call_sink(call)
    var owner = _owner_slot(slot)
    _sized_alone(slot, "Program.fit")
    var s = _session_ptr[E](owner)
    _program_fit[E, KIND](slot, s, owner[].sid, operation, a, arrays, sink)
    session_call_answer(call, sink)


def session_fit_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                   result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The Program fits' part of the NN_SESSION member (module note), on this library's column: `operation` the
    method's number, addresses [the caller's MemberCall, the state's slot] (autograd/session_parts.mojo)."""
    try:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _fit_part[HostExec, OPS_HOST](operation, aa, na, np, nf)
        else:
            _fit_part[DeviceExec, OPS_DEVICE](operation, aa, na, np, nf)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
