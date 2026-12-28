# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STANDALONE GRADSCALER (lane mixed-precision2, 2026-12-07): `torch.amp.GradScaler` for the standalone optimizer
objects (the NN_OPTIM family's kind 11, training/optim_member.mojo; schema core/schema/nn_optim.json `GradScaler`).

ONE IMPLEMENTATION. The scaler's numbers are autograd/amp_ops.mojo's element bodies, the ones Sequential's fit runs
on the device (autograd/amp.mojo): `op_amp_unscale` (torch's _amp_foreach_non_finite_check_and_unscale_: the flag
set by a non-finite word, then the word times 1 / scale) and `op_amp_update` (torch's _amp_update_scale_), over the
same cell layout (AMP_CELL_*). The refusals are autograd/amp_words.mojo `amp_scaler_admit`. Here the cell is host
memory. A caller's host gradients are written in place on the host (each gradient's words split across the host's
cores, `host_parallelize`); a caller's CUDA / ROCm gradients where they lie (lanes w605, w703b:
sequence/grad_unscale.mojo, one launch a tensor), their one flag word read back: the skip is decided on the host, as
torch's `if not sum(v.item() for v in found_inf_per_device.values()): optimizer.step()` does.

TORCH'S PROTOCOL (torch/amp/grad_scaler.py, kept per optimizer): `scale(outputs)` returns outputs times the scale;
`unscale_(optimizer)` once per optimizer between updates ("unscale_() has already been called on this optimizer since
the last update()." / "unscale_() is being called after step()."); `step(optimizer)` unscales if not yet done and
runs the optimizer's step unless a gradient was not finite ("step() has already been called since the last
update()."); `update(new_scale=None)` applies the growth / backoff rule to the combined flag of every optimizer
unscaled since the last update ("No inf checks were recorded prior to update.") or sets the scale, then forgets the
optimizers. A disabled scaler (enabled=False) passes everything through: scale returns its input, step steps,
get_scale is 1.0, state_dict is empty.

An optimizer is known by its C handle (the estimator value the call hands over). Per call: one scan of the scaler's
optimizers (a handful), the bodies over the given words; no allocation after the first unscale (the scratch cell and
the lists keep their capacity).
"""
from sequence.ops import FP, Args, ld, st, mul
from checks.numerics import ftz, identical_div
from core.host_parallel import host_parallelize
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from autograd.amp_ops import (
    op_amp_unscale, op_amp_update, AMP_CELL_SCALE, AMP_CELL_FOUND, AMP_CELL_TRACKER, AMP_CELL_WORDS, AMP_CELL_SKIPPED,
)
from autograd.program_array_position import ProgramScalerState
from autograd.amp_words import (
    amp_scaler_admit, AMP_INIT_SCALE, AMP_GROWTH_FACTOR, AMP_BACKOFF_FACTOR, AMP_GROWTH_INTERVAL,
)

#: torch's OptState (per optimizer, between updates)
comptime AMP_STAGE_READY = 0
comptime AMP_STAGE_UNSCALED = 1
comptime AMP_STAGE_STEPPED = 2


struct AmpScaler(Movable, Defaultable):
    """One GradScaler: torch's _scale, _growth_tracker (the cell's words), its factors and interval, and its
    per-optimizer states (stage and found_inf) since the last update."""

    var enabled: Bool
    var cell: List[Float32]
    var growth_factor: Float32
    var backoff_factor: Float32
    var growth_interval: Int
    var opt_handles: List[Int]
    var opt_stage: List[Int]
    var opt_found: List[Bool]
    var scratch: List[Float32]

    def __init__(out self):
        self.enabled = False
        self.cell = List[Float32](length=AMP_CELL_WORDS, fill=Float32(0.0))
        self.cell[AMP_CELL_SCALE] = Float32(AMP_INIT_SCALE)
        self.growth_factor = Float32(AMP_GROWTH_FACTOR)
        self.backoff_factor = Float32(AMP_BACKOFF_FACTOR)
        self.growth_interval = AMP_GROWTH_INTERVAL
        self.opt_handles = List[Int]()
        self.opt_stage = List[Int]()
        self.opt_found = List[Bool]()
        self.scratch = List[Float32](length=AMP_CELL_WORDS, fill=Float32(0.0))


def amp_scaler_open(mut s: AmpScaler, init_scale: Float64, growth_factor: Float64, backoff_factor: Float64,
                    growth_interval: Float64, enabled: Bool) raises:
    """GradScaler.__init__: torch asserts its factors only when enabled."""
    s.enabled = enabled
    if enabled:
        amp_scaler_admit(init_scale, growth_factor, backoff_factor, growth_interval)
    s.cell[AMP_CELL_SCALE] = Float32(init_scale)
    s.cell[AMP_CELL_TRACKER] = Float32(0.0)
    s.growth_factor = Float32(growth_factor)
    s.backoff_factor = Float32(backoff_factor)
    s.growth_interval = Int(growth_interval)


def amp_scaler_scale_value(s: AmpScaler) -> Float64:
    """get_scale(): the scale, 1.0 when disabled."""
    if not s.enabled:
        return 1.0
    return Float64(s.cell[AMP_CELL_SCALE])


def _split(n: Int) -> Tuple[Int, Int]:
    """(tasks, chunk) of an element-wise pass over n words on the host's cores (the grain floor applied)."""
    var tasks = max(host_predict_task_count_work(n, n), 1)
    return (tasks, host_predict_chunk(n, tasks))


def amp_scaler_scale_into(s: AmpScaler, src: Int, dst: Int, n: Int):
    """scale(outputs): dst[t] = src[t] times the scale (float32, the identical product), or a copy when disabled.
    `dst` may be `src`."""
    var factor = Float32(amp_scaler_scale_value(s))
    var sp = FP(unsafe_from_address=src)
    var dp = FP(unsafe_from_address=dst)
    var split = _split(n)
    var chunk = split[1]

    def _task(c: Int) {imm sp, imm dp, imm factor, imm chunk, imm n}:
        for t in range(c * chunk, min((c + 1) * chunk, n)):  # this task's words
            st(dp, t, mul(ld(sp, t), factor))

    host_parallelize(_task, split[0])


def _unscale_words(mut s: AmpScaler, grads: List[Int], counts: List[Int]) raises -> Bool:
    """op_amp_unscale over every given gradient (in place) against a scratch copy of the cell whose flag starts
    clear: True when a word was not finite."""
    for k in range(AMP_CELL_WORDS):  # small-loop(the cell's eleven words)
        s.scratch[k] = s.cell[k]
    s.scratch[AMP_CELL_FOUND] = Float32(0.0)
    var cell = FP(unsafe_from_address=Int(s.scratch.unsafe_ptr()))
    # audit-amp: 1 / scale once a call (op_amp_unscale's own expression), not once a word
    var inv = ftz(identical_div(Float32(1.0), s.scratch[AMP_CELL_SCALE]))
    for j in range(len(grads)):  # driver-loop: over the optimizer's gradient tensors
        var n = counts[j]
        if n <= 0:
            continue
        var a = Args()
        a.p0 = FP(unsafe_from_address=grads[j])
        a.p1 = cell
        a.f0 = inv
        a.i1 = 1
        var split = _split(n)
        var chunk = split[1]

        def _task(c: Int) {imm a, imm chunk, imm n}:
            for t in range(c * chunk, min((c + 1) * chunk, n)):  # this task's words
                op_amp_unscale(t, a)

        host_parallelize(_task, split[0])
    var found = s.scratch[AMP_CELL_FOUND] != Float32(0.0)
    _ = len(s.scratch)  # read through `cell` above
    return found


def _opt_index(mut s: AmpScaler, opt: Int) -> Int:
    for k in range(len(s.opt_handles)):  # small-loop(the optimizers this scaler saw since its last update)
        if s.opt_handles[k] == opt:
            return k
    s.opt_handles.append(opt)
    s.opt_stage.append(AMP_STAGE_READY)
    s.opt_found.append(False)
    return len(s.opt_handles) - 1


def amp_scaler_unscale_begin(mut s: AmpScaler, opt: Int) raises -> Bool:
    """unscale_(optimizer)'s first half, before any gradient word is written: False when the scaler is disabled (nothing
    is unscaled), torch's refusals of a second unscale_ and of one after step(), else True: the caller unscales where
    the gradients lie and records the flag (`amp_scaler_unscaled`). Lane w703b: a device gradient was unscaled first and
    refused after it (a second unscale_ divided it twice), and unscaled by a disabled scaler too."""
    if not s.enabled:
        return False
    var stage = s.opt_stage[_opt_index(s, opt)]
    if stage == AMP_STAGE_UNSCALED:
        raise Error("RuntimeError: unscale_() has already been called on this optimizer since the last update().")
    if stage == AMP_STAGE_STEPPED:
        raise Error("RuntimeError: unscale_() is being called after step().")
    return True


def amp_scaler_unscaled(mut s: AmpScaler, opt: Int, found: Bool):
    """unscale_(optimizer)'s second half: the found_inf of the optimizer's gradients recorded, its stage UNSCALED."""
    var k = _opt_index(s, opt)
    s.opt_found[k] = found
    s.opt_stage[k] = AMP_STAGE_UNSCALED


def amp_scaler_unscale(mut s: AmpScaler, opt: Int, grads: List[Int], counts: List[Int]) raises:
    """unscale_(optimizer): the optimizer's gradients (host words) divided by the scale in place, its found_inf
    recorded."""
    if amp_scaler_unscale_begin(s, opt):
        var found = _unscale_words(s, grads, counts)
        amp_scaler_unscaled(s, opt, found)


def amp_scaler_step_begin(mut s: AmpScaler, opt: Int, grads: List[Int], counts: List[Int]) raises -> Bool:
    """step(optimizer)'s first half: the refusal, the unscale when not yet done. True: run the optimizer's step
    (no gradient was inf / nan, or the scaler is disabled); the caller then calls `amp_scaler_step_end`."""
    if not s.enabled:
        return True
    var k = _opt_index(s, opt)
    if s.opt_stage[k] == AMP_STAGE_STEPPED:
        raise Error("RuntimeError: step() has already been called since the last update().")
    if s.opt_stage[k] == AMP_STAGE_READY:
        amp_scaler_unscale(s, opt, grads, counts)
    return not s.opt_found[_opt_index(s, opt)]


def amp_scaler_inv_scale(s: AmpScaler) -> Float32:
    """lane w605: 1 / scale as `_unscale_words` makes it (op_amp_unscale's own expression, once a call), for an
    unscale run where the gradient lives (a caller's device gradient, of a model's optimizer or of one over arrays:
    sequence/grad_unscale.mojo, the same body on the same words)."""
    return ftz(identical_div(Float32(1.0), s.cell[AMP_CELL_SCALE]))


def amp_scaler_device_begin(mut s: AmpScaler, opt: Int) raises -> Int:
    """lane w605: step(optimizer)'s first half for a gradient the host cannot read (a device gradient): torch's
    refusal, then 0 when the scaler is disabled (the step runs, nothing unscaled), 1 when the gradient must be
    unscaled first (the optimizer's stage is READY: the caller unscales where the gradient lives and records the
    flag with `amp_scaler_unscaled`), 2 when unscale_ already ran (the step runs unless it found a non-finite
    word: `amp_scaler_step_begin`'s answer), 3 when it ran and found one (the step is skipped)."""
    if not s.enabled:
        return 0
    var k = _opt_index(s, opt)
    if s.opt_stage[k] == AMP_STAGE_STEPPED:
        raise Error("RuntimeError: step() has already been called since the last update().")
    if s.opt_stage[k] == AMP_STAGE_READY:
        return 1
    return 3 if s.opt_found[k] else 2


def amp_scaler_step_end(mut s: AmpScaler, opt: Int):
    """step(optimizer)'s last statement: the optimizer's stage is STEPPED (taken or skipped)."""
    if not s.enabled:
        return
    s.opt_stage[_opt_index(s, opt)] = AMP_STAGE_STEPPED


def amp_scaler_update(mut s: AmpScaler, has_new: Bool, new_scale: Float64) raises:
    """update(new_scale=None): the scale set, or torch's _amp_update_scale_ (op_amp_update, the fit's body) over the
    combined flag of the optimizers unscaled since the last update; then those optimizers are forgotten."""
    if not s.enabled:
        return
    if has_new:
        s.cell[AMP_CELL_SCALE] = Float32(new_scale)
    else:
        var checked = False
        var found = False
        for k in range(len(s.opt_handles)):  # small-loop(the optimizers this scaler saw since its last update)
            if s.opt_stage[k] != AMP_STAGE_READY:
                checked = True
                found = found or s.opt_found[k]
        if not checked:
            raise Error("AssertionError: No inf checks were recorded prior to update.")
        s.cell[AMP_CELL_FOUND] = Float32(1.0) if found else Float32(0.0)
        var a = Args()
        a.p0 = FP(unsafe_from_address=Int(s.cell.unsafe_ptr()))
        a.f0 = s.growth_factor
        a.f1 = s.backoff_factor
        a.i0 = s.growth_interval
        op_amp_update(0, a)
        _ = len(s.cell)  # written through a.p0 above
    s.opt_handles.clear()
    s.opt_stage.clear()
    s.opt_found.clear()


def amp_scaler_tracker(s: AmpScaler) -> Int:
    """_growth_tracker (a float32 value of the cell, exact to 2^24)."""
    return Int(s.cell[AMP_CELL_TRACKER])


# ---------------------------------------------------------------- the registry (a session program's GradScaler)
# A GradScaler handed to a session's Program.fit (autograd/session_member.mojo) is found by its member state word:
# the optimizer member registers its scaler's address at NEW and drops it at FREE (training/optim_member.mojo). The
# session module cannot import the optimizer member (that member imports the session's tensor table), so the two
# meet here, in a leaf. One short locked scan a fit, never a step.
struct AmpScalerRegistry(Defaultable, Movable):
    var synchronization: List[Int64]
    var states: List[Int]
    var addresses: List[Int]

    def __init__(out self):
        self.synchronization = List[Int64](length=2, fill=0)
        self.states = List[Int]()
        self.addresses = List[Int]()


comptime _REGISTRY = SharedSlot[AmpScalerRegistry, "MojolearnAmpScalerRegistryV1", 1]


def amp_scaler_register(state: Int, address: Int) raises:
    var r = _REGISTRY.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](r[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    r[].states.append(state)
    r[].addresses.append(address)
    shared_slot_unlock(lock)


def amp_scaler_unregister(state: Int) raises:
    var r = _REGISTRY.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](r[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    for k in range(len(r[].states)):  # small-loop(the live GradScalers of the process)
        if r[].states[k] == state:
            _ = r[].states.pop(k)
            _ = r[].addresses.pop(k)
            break
    shared_slot_unlock(lock)


def amp_scaler_at(state: Int) raises -> Int:
    """The address of the live GradScaler whose member state word is `state` (0: none)."""
    var r = _REGISTRY.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](r[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    var found = 0
    for k in range(len(r[].states)):  # small-loop(the live GradScalers of the process)
        if r[].states[k] == state:
            found = r[].addresses[k]
    shared_slot_unlock(lock)
    return found


def amp_scaler_saved(s: AmpScaler) -> ProgramScalerState:
    """Lane w1065: the state a training checkpoint keeps (autograd/program_training_checkpoint.mojo THE SCALER STATE):
    state_dict's five values and the skipped steps; not `present` for a disabled scaler."""
    var out = ProgramScalerState()
    if not s.enabled:
        return out
    out.present = True
    out.scale = s.cell[AMP_CELL_SCALE]
    out.growth_factor = s.growth_factor
    out.backoff_factor = s.backoff_factor
    out.growth_interval = s.growth_interval
    out.tracker = amp_scaler_tracker(s)
    out.skipped = Int(s.cell[AMP_CELL_SKIPPED])
    return out


def amp_scaler_restore(mut s: AmpScaler, saved: ProgramScalerState):
    """Lane w1065: the scaler takes a training checkpoint's state, as load_state_dict takes the caller's."""
    s.cell[AMP_CELL_SCALE] = saved.scale
    s.growth_factor = saved.growth_factor
    s.backoff_factor = saved.backoff_factor
    s.growth_interval = saved.growth_interval
    s.cell[AMP_CELL_TRACKER] = Float32(saved.tracker)
    s.cell[AMP_CELL_SKIPPED] = Float32(saved.skipped)


def amp_scaler_load(mut s: AmpScaler, scale: Float64, growth_factor: Float64, backoff_factor: Float64,
                    growth_interval: Float64, tracker: Float64) raises:
    """load_state_dict's assignments (the caller checked the keys): torch sets the five without new checks."""
    s.cell[AMP_CELL_SCALE] = Float32(scale)
    s.growth_factor = Float32(growth_factor)
    s.backoff_factor = Float32(backoff_factor)
    s.growth_interval = Int(growth_interval)
    s.cell[AMP_CELL_TRACKER] = Float32(Int(tracker))
