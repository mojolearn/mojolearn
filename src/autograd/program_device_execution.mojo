# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Exact existing ImportedProgram device copies/replay/cleanup, shared by the
# public packed door and the framework provider. This owner has no Python ABI.
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host import DeviceEvent, DeviceStream  # lane w687a: the caller's stream wait held for the call (COMPILE RISK: names as max 26.7.0's gpu.host exports them)
from sequence.ops import FP, Args
from sequence.exec_device import DeviceExec
from core.cast_in import CastIn, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from autograd.rankn import ShapeN
from autograd.tape import Tape
from autograd.ops_api import ops_session
from autograd.program import PROGRAM_IN_IDS, same_shape, shape_text
from autograd.program_entries import program_execute_prepare
from autograd.program_kept import replay_kept
from autograd.program_kept import plan_refused  # lane w1390
from autograd.program_runtime import parameter_buffers
from autograd.cast_ops import OP_CAST_F32, OP_CAST_I32
from core.nan_canon import NAN_CANON_ON  # lane w451a-audit: a caller's device output, one NaN word
from core.device_nan_words import device_nan_words  # lane w701a: the pass's one kernel, shared with nn.init
from core.device_result import device_result_alloc, device_result_free  # lane w683 (moved there by lane w880)

# ---- lane w683 (ABI 17; task L3 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 1 item 2): OUTPUTS
# THE CORE ALLOCATES. A run on device arrays given no output arrays allocates each output on the inputs' device, on the
# library's own DeviceContext (the allocator its kernels use), as an OWNING DeviceBuffer held in one heap block (the
# OWNER word), and hands it to the RESULT (core/device_result.mojo: the allocation, the free, the field). The buffer
# keeps its context alive, so the program's session may be freed first.

# WHY ONE DEVICE COPY IN AND ONE OUT STAY (audit w683a, item 3 of the brief: "zero copy if the API allows"). The
# toolchain DOES allow a non-owning view of a foreign device address: `DeviceBuffer(ctx, ptr, n, owning=False)`
# (`_foreign_words` below, and the copies of `_device_input` read the caller's words through exactly such views). What
# keeps the copies is THIS library's executor, not the API: (in) the replay's kernels take addresses the executor
# allocated, and the executor resolves every buffer it reads or frees through its own registry (sequence/exec_device.mojo
# `DeviceExec._find`: "a copy names no buffer this device Exec allocated", `free`: "free names no buffer this device Exec
# allocated"), so a caller's address handed to `replay_kept` as an input slot is refused at the first view the ops
# take of it; (out) a replay output is a sub-range of the executor's pool (`_sub`, pooled mode) or a tape temp the
# next reset reuses, so it cannot be handed to the RESULT as an owning buffer. Feeding the caller's view straight to
# the kernels, and writing the outputs straight into a caller's MOJOLEARN_ARRAY_INOUT array, needs the executor to admit
# foreign (non-owning) slots: a change to sequence/exec_device.mojo's registry, measured by L6 (docs/plans/
# CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md item 3) against these copies on the NVIDIA box.
# (Lane w880: the executor names a RESULT's device field as a buffer of its own for a Session's function node,
# `DeviceExec.adopt`; a Program's run keeps the two copies above until L6 measures them.)


def program_device_outputs_release(owners: List[Int]):
    """The owners a refused run allocated, freed (no RESULT took them). Never raises."""
    for k in range(len(owners)):  # driver-loop: over the run's outputs (refusal path)
        device_result_free(owners[k])


def _words_view(ex: DeviceExec, p: FP, n: Int) raises -> DeviceBuffer[DType.float32]:
    """The view of n words at p, a buffer this executor allocated."""
    var found = ex._find(p, n)
    return ex._sub(found[0], found[1], n)


def _foreign_words(ctx: DeviceContext, addr: Int, n: Int) -> DeviceBuffer[DType.float32]:
    """A non-owning view of n words at a caller's device address."""
    return DeviceBuffer[DType.float32](ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=addr), n, owning=False)


def _device_input(mut tape: Tape, mut ex: DeviceExec, dst: FP, src: CastIn, ids: Bool) raises:
    """dst = the caller's device array `src` as the program reads it: the
    host path's upload_cast (ids: upload_cast_i32) with the upload as one
    device-to-device copy. `tape`: the scratch tape in use, whose kept
    storage a cast's staging words take."""
    var n = src.count()
    if ids:
        if src.kind != CAST_KIND_SIGNED and src.kind != CAST_KIND_UNSIGNED:
            raise Error("TypeError: program input holds ids and must be integers (an integer tensor)")
    var plain = (src.kind == CAST_KIND_SIGNED and src.itemsize == 4) if ids else src.is_f32_c()
    if plain:
        var view = _words_view(ex, dst, n)
        ex.ctx.enqueue_copy(dst_buf=view, src_buf=_foreign_words(ex.ctx, src.addr, n))
        _ = view^
        return
    # the span's bytes, then one cast. Lane w1130: into the scratch tape's kept words (before, a buffer an input a run,
    # filled with zeros by a launch of its own and freed at once). The words after the span's last byte are whatever the
    # storage held; the cast reads the bytes of the span's own elements and no other (autograd/cast_ops.mojo `op_cast_f32`)
    var raw = tape.reserve(ex, max(src.words(), 1))
    var nbytes = src.nbytes()
    var bytes_dst = DeviceBuffer[DType.uint8](
        ex.ctx, MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(raw)), nbytes, owning=False)
    var bytes_src = DeviceBuffer[DType.uint8](
        ex.ctx, MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=src.start()), nbytes, owning=False)
    ex.ctx.enqueue_copy(dst_buf=bytes_dst, src_buf=bytes_src)
    _ = bytes_dst^
    _ = bytes_src^
    var a = Args()
    a.p0 = raw
    a.p1 = dst
    a.i0 = src.kind
    a.i1 = src.itemsize
    a.i2 = src.cols
    a.i3 = src.s0
    a.i4 = src.s1
    a.i5 = src.origin()
    if ids:
        ex.launch[OP_CAST_I32](a, n)
    else:
        ex.launch[OP_CAST_F32](a, n)


def program_device_execute[KIND: Int](sid: Int, pid: Int, srcs: List[CastIn],
    shapes: List[ShapeN], out_counts: List[Int], mut out_addrs: List[Int], out_texts: List[String],
    out_floats: List[Bool], allocate: Bool, mut owners: List[Int], stream: Int = 0,
) raises:
    """`out_floats[k]`: output k's caller array holds float32 words (False: int32 words, never read as floats). In
    `identical` each float output gets the publishing pass on the device after its copy (`_nan_word_kernel`, one
    launch per float output, in the copy's queue order); `fast` launches nothing.
    Lane w683: `allocate` True (no output arrays given): `out_addrs` comes in empty and each output is allocated here,
    `out_counts[k]` 4-byte words on the session's device context (`device_result_alloc`), its address appended to
    `out_addrs` and its owner to `owners` (the caller makes them RESULT device fields); a refused run frees them before
    it raises (`owners` left empty). False: the caller's arrays, as before (`owners` untouched). The same copies and
    publishing pass either way: only where the outputs live differs.
    Lane w687 (ABI 17), THE CALLER'S STREAM: `stream` is the caller framework's stream handle (a CUstream / hipStream_t
    as an integer: the run's `stream` keyword), 0 for none. Given one, the library's queue WAITS ON IT before its first
    read of the borrowed inputs: ONE event per call, recorded on the caller's stream (wrapped, not owned:
    DeviceContext.create_external_stream) and waited on by the library's default stream (DeviceStream.enqueue_wait_for),
    so the caller does not synchronize its framework first. 0: NO WAIT; the caller has synchronized the stream that
    wrote the inputs before the call, the rule of ABI 15 (lane w687a: 0 is NOT read as "the legacy default stream":
    whether the library's own stream is a blocking stream that the legacy stream orders is not stated by Mojo's API, so
    nothing here relies on that implicit order. The adapter whose framework writes on a stream with the handle 0,
    PyTorch's legacy default stream, synchronizes that one stream itself and passes 0: python_capi `_torch_stream`;
    no null pointer is ever made here). THE END OF THE CALL is unchanged on both paths:
    the executor's one `sync()` after the last output copy, because the caller may free its inputs and read its outputs
    as soon as the call returns; after it
    the outputs are complete, so the caller's stream needs no event of ours to wait on (the condition under which a
    second event becomes required is written beside the sync). A refused run drains the queue too (lane w687a), so no
    queued copy reads a borrowed input after the call returns. The verify tests of a foreign stream: sequence/
    verify_late_writer.mojo."""
    comptime if TARGET_HAS_APPLE_GPU:
        raise Error("ValueError: ops_imported_run_device takes CUDA or ROCm device buffers; on Apple GPUs "
                    + "pass host arrays to ops_imported_run")
    var plan = program_execute_prepare[DeviceExec, KIND](sid, pid, sid, False, False)
    if len(srcs) != plan.program.n_in:
        raise Error("ValueError: this program takes " + String(plan.program.n_in) + " input arrays, got " + String(len(srcs)))
    for k in range(len(shapes)):  # driver-loop: over the model's declared inputs
        if not same_shape(shapes[k], plan.program.in_shapes[k]):
            raise Error("ValueError: input " + String(k) + " must keep its captured shape "
                        + shape_text(plan.program.in_shapes[k]) + "; got " + shape_text(shapes[k]))
    var s = ops_session[DeviceExec, KIND](sid)
    var pi = s[]._program_index(pid)
    var params = parameter_buffers(s[], plan.program)
    s[]._code_check()  # lane w1130a: the losses of the session's own graph are searched on its own tape, which steps aside below
    var buffers = List[FP]()
    # lane w687a: the caller's stream wrapper and the event, held at function scope and named again after the call's
    # last sync on every path (below), so neither is destroyed while the library's queue still holds the wait
    # (AGENTS.md part 6: a value is freed at its last named use). Empty for a run given no stream: nothing allocated.
    var caller_hold = Optional[DeviceStream](None)
    var wait_hold = Optional[DeviceEvent](None)
    comptime if not TARGET_HAS_APPLE_GPU:
        if stream != 0:
            # lane w687: the library's queue waits for the caller's stream (its writes to the inputs) before the first
            # copy below: once per call, never per input or launch. (A handle of 0 is never made a pointer.)
            # COMPILE RISK (lane w687a, never compiled): the argument form. The tree's precedent for an optional pointer
            # argument is `Optional(_NP(unsafe_from_address=a))` into an `Optional[MutPointer[Float32, MutAnyOrigin]]`
            # parameter (autograd/block_step_ops.mojo next_norm_*); the NoneType pointee here has none. If the
            # compiler refuses it, the alternative is `OpaquePointer[MutAnyOrigin](unsafe_from_address=stream)` wrapped
            # the same way (the signature's `OptionalPointer[mut=True, NoneType, _]`).
            var caller = s[].ex.ctx.create_external_stream(
                Optional(MutPointer[NoneType, MutAnyOrigin](unsafe_from_address=stream)))
            var inputs_written = s[].ex.ctx.create_event()
            caller.record_event(inputs_written)
            s[].ex.ctx.stream().enqueue_wait_for(inputs_written)
            wait_hold = Optional(inputs_written^)
            caller_hold = Optional(caller^)
    var kept = s[].program_replays[pi][0].take_plan(False)  # lane w1130: given back on both ways out, below
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    var temps = List[Int]()
    var phs = List[Int]()
    try:
        if kept.refusal.byte_length() > 0:
            # lane w1390: the device cannot hold this plan at the captured shapes, which are this run's (checked above):
            # refused in words made once with the plan, before the first copy. One length test a run that is not refused
            plan_refused(kept, shapes)
        s[].tape.no_grad()
        s[].tape.reset()
        # lane w1130: THE INPUT COPIES LIE IN THE SCRATCH TAPE'S STORAGE, which the session keeps from run to run, as a
        # host run's inputs do (autograd/program_entries.mojo `program_execute_run`). Before, every run took a buffer an
        # input, filled with zeros by a launch of its own, and freed it. The copy writes every word before a node reads it
        for k in range(len(srcs)):  # driver-loop: over the model's declared inputs (device copies)
            var buf = s[].tape.reserve(s[].ex, max(shapes[k].count(), 1))
            buffers.append(buf)
            _device_input(s[].tape, s[].ex, buf, srcs[k], plan.program.in_kinds[k] == PROGRAM_IN_IDS)
        var outs = replay_kept(s[], kept, buffers, shapes, params, temps, phs)
        if allocate:
            # lane w683: the outputs on the inputs' device, allocated once per output of this run (the counts the
            # caller took from the program's declared output shapes; checked against the replay below)
            for k in range(len(out_counts)):  # driver-loop: over the program's declared outputs (one allocation each)
                out_addrs.append(device_result_alloc(s[].ex.ctx, 4 * out_counts[k], owners))
        if len(outs) != len(out_addrs):
            raise Error("ValueError: the program returned " + String(len(outs)) + " outputs, the model declares "
                        + String(len(out_addrs)))
        for k in range(len(outs)):  # driver-loop: over the program's outputs (device copies, no data on the host)
            var slot = s[]._slot(outs[k])
            var sh = s[].shapes[slot]
            if out_counts[k] != sh.count():
                raise Error("ValueError: cannot reshape output " + String(k) + " of shape " + shape_text(sh)
                            + " into shape " + out_texts[k])
            if out_counts[k] == 0:
                continue
            var src = s[].tape.value_of(s[].ex, s[].tensors[slot])
            var view = _words_view(s[].ex, src, out_counts[k])
            s[].ex.ctx.enqueue_copy(dst_buf=_foreign_words(s[].ex.ctx, out_addrs[k], out_counts[k]), src_buf=view)
            _ = view^
            comptime if NAN_CANON_ON:
                if k < len(out_floats) and out_floats[k]:
                    device_nan_words(s[].ex.ctx, out_addrs[k], out_counts[k])
        # the outputs are written when this returns. Lane w687a, WHY NO SECOND EVENT: this sync blocks the calling
        # thread until the library's queue has finished every copy and every write of this call, so when the call
        # returns the outputs (the caller's INOUT arrays or the core's) are complete and any later work the caller
        # queues on its own stream reads finished words: an event for the caller's stream to wait on would order
        # nothing more. CONDITION: if this sync is ever removed (a stream-ordered release in DeviceExec), an event
        # recorded on the library's stream after the last write and waited on by the caller's stream
        # (`caller.enqueue_wait_for`) becomes REQUIRED in the same change, and a run given stream 0 keeps the sync.
        s[].ex.sync()
        s[]._code_check()  # lane w1130a: the class losses' codes, after the wait, as `OpsSession.download` (one length test)
    except err:
        s[]._drop_temps(temps)
        kept.placement.finish(s[].tape)
        swap(held, s[].tape)
        swap(held, s[].prog_tape)
        s[].program_replays[pi][0].give_plan(False, kept^)
        # lane w683: no RESULT takes a refused run's outputs; lane w687a: the queue is drained on EVERY refused run
        # (was: only when the core allocated): a queued copy may still read the caller's borrowed inputs or write its
        # INOUT outputs, which the caller may free as soon as the call returns. The error path only. (The input copies are
        # the scratch tape's: a refused run holds nothing of its own to give back.)
        try:
            s[].ex.sync()
        except:
            pass  # the refusal below is the error the caller sees
        if allocate:
            program_device_outputs_release(owners)
            owners.clear()
        _ = caller_hold^  # (named after the drain)
        _ = wait_hold^
        raise err
    s[]._drop_temps(temps)
    kept.placement.finish(s[].tape)
    swap(held, s[].tape)
    swap(held, s[].prog_tape)
    s[].program_replays[pi][0].give_plan(False, kept^)
    _ = caller_hold^  # lane w687a: named after the end-of-call sync (the wait it queued completed before that sync)
    _ = wait_hold^

# (`program_device_request`, the descriptor form of the model table's PROGRAM_DEVICE_RUN, went with that operation:
# audit w981a, 2026-12-28; the one caller of `program_device_execute` is autograd/session_program_member.mojo)
