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
from autograd.ops_api import ops_session, ops_session_registry_token, OPS_DEVICE
from autograd.program import PROGRAM_IN_IDS, same_shape, shape_text
from autograd.program_entries import program_execute_prepare
from autograd.program_runtime import replay_values, parameter_buffers
from autograd.cast_ops import OP_CAST_F32, OP_CAST_I32
from max.gpu import block_dim, block_idx, thread_idx
from core.nan_canon import NAN_CANON_ON, NAN_CANON_BITS  # lane w451a-audit: a caller's device output, one NaN word
from std.memory import alloc
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0  # lane w683: a device output's free

comptime _NAN_TPB = 256
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]

# ---- lane w683 (ABI 17; task L3 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 1 item 2): OUTPUTS
# THE CORE ALLOCATES. A run on device arrays given no output arrays allocates each output on the inputs' device, on the
# library's own DeviceContext (the allocator its kernels use), as an OWNING DeviceBuffer held in one heap block (the
# OWNER word). The RESULT holds the owner and `program_device_output_free` (core/result_array.mojo
# `result_device_field`, header words 3 and 4); the RESULT's last holder calls it once (core/result_store.mojo
# `result_drop`: mojolearn_result_free, or the last DLPack export's deleter, on any thread), which destroys the buffer
# under the device-work lock. The buffer keeps its context alive, so the program's session may be freed first.

# WHY ONE DEVICE COPY IN AND ONE OUT STAY (audit w683a, item 3 of the brief: "zero copy if the API allows"). The
# toolchain DOES allow a non-owning view of a foreign device address: `DeviceBuffer(ctx, ptr, n, owning=False)`
# (`_foreign_words` below, and the copies of `_device_input` read the caller's words through exactly such views). What
# keeps the copies is THIS library's executor, not the API: (in) the replay's kernels take addresses the executor
# allocated, and the executor resolves every buffer it reads or frees through its own registry (sequence/exec_device.mojo
# `DeviceExec._find`: "a copy names no buffer this device Exec allocated", `free`: "free names no buffer this device Exec
# allocated"), so a caller's address handed to `replay_values` as an input slot is refused at the first view the ops
# take of it; (out) a replay output is a sub-range of the executor's pool (`_sub`, pooled mode) or a tape temp the
# next reset reuses, so it cannot be handed to the RESULT as an owning buffer. Feeding the caller's view straight to
# the kernels, and writing the outputs straight into a caller's MOJOLEARN_ARRAY_INOUT array, needs the executor to admit
# foreign (non-owning) slots: a change to sequence/exec_device.mojo's registry, measured by L6 (docs/plans/
# CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md item 3) against these copies on the NVIDIA box.
comptime _OwnedBytes = DeviceBuffer[DType.uint8]
comptime _OwnedPtr = MutPointer[_OwnedBytes, MutUntrackedOrigin]


def program_device_output_free(owner: Int) abi("C") -> NoneType:
    """A core-allocated device output's free (the RESULT's callback): the owning DeviceBuffer in the heap block at
    `owner` destroyed (its device words freed) and the block freed, once, under the device-work lock (a deleter may run
    on any thread). Never raises; 0 does nothing."""
    if owner == 0:
        return None
    var hold = DeviceWorkHold(device_work_entry_root0())
    var p = _OwnedPtr(unsafe_from_address=owner)
    p.unsafe_deinit_pointee()
    p.free()
    hold.give()
    return None


def program_device_output_free_word() -> Int:
    """The address of `program_device_output_free` as the word a device field's header keeps."""
    var callback: def(Int) thin abi("C") -> NoneType = program_device_output_free
    var code = UnsafePointer(to=callback).bitcast[Int]()[]
    _ = callback
    return code


def _device_output_alloc(ctx: DeviceContext, nbytes: Int, mut owners: List[Int]) raises -> Int:
    """One output's owning device bytes on `ctx` (at least one byte), held in a new heap block whose address is appended
    to `owners`; answers the device address. Once per output of a run that asked the core to allocate."""
    var buf = ctx.enqueue_create_buffer[DType.uint8](max(nbytes, 1))
    var address = Int(buf.unsafe_ptr())
    var block = alloc[_OwnedBytes](1)
    block.unsafe_write(buf^)
    owners.append(Int(block))
    return address


def program_device_outputs_release(owners: List[Int]):
    """The owners a refused run allocated, freed (no RESULT took them). Never raises."""
    for k in range(len(owners)):  # driver-loop: over the run's outputs (refusal path)
        program_device_output_free(owners[k])


def _nan_word_kernel(words: _U32P, count: Int64):
    """THE PUBLISHING PASS (core/nan_canon.mojo) over a float32 output in the CALLER'S device array: a word whose bits
    are a NaN of any payload becomes 0x7FC00000; every other word is untouched. An integer test and an integer store,
    so no float arithmetic touches the word (NVIDIA rewrites any NaN an arithmetic op returns to 0x7FFFFFFF)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    var w = words.unsafe_load(i)
    if (w & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
        words.unsafe_store(i, NAN_CANON_BITS)


def device_nan_words(ctx: DeviceContext, address: Int, count: Int) raises:
    """`_nan_word_kernel` over `count` float32 words at device `address`, enqueued on `ctx` (in its queue order: after
    the copy that wrote them). One thread a word; nothing for `count` <= 0. The one launch of the kernel (the device
    run below and its native check, checks/native_tests/publish_nan_words.mojo)."""
    if count <= 0:
        return
    ctx.enqueue_function[_nan_word_kernel](
        _U32P(unsafe_from_address=address), Int64(count),
        grid_dim=((count + _NAN_TPB - 1) // _NAN_TPB, 1, 1), block_dim=(_NAN_TPB, 1, 1),
    )


def _words_view(ex: DeviceExec, p: FP, n: Int) raises -> DeviceBuffer[DType.float32]:
    """The view of n words at p, a buffer this executor allocated."""
    var found = ex._find(p, n)
    return ex._sub(found[0], found[1], n)


def _foreign_words(ctx: DeviceContext, addr: Int, n: Int) -> DeviceBuffer[DType.float32]:
    """A non-owning view of n words at a caller's device address."""
    return DeviceBuffer[DType.float32](ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=addr), n, owning=False)


def _device_input(mut ex: DeviceExec, dst: FP, src: CastIn, ids: Bool) raises:
    """dst = the caller's device array `src` as the program reads it: the
    host path's upload_cast (ids: upload_cast_i32) with the upload as one
    device-to-device copy."""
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
    # the span's bytes into zero-filled words (alloc zero-fills before the copy, in queue order)
    var raw = ex.alloc(src.words())
    try:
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
    except error:
        ex.free(raw)
        raise error
    ex.free(raw)


def program_device_execute[KIND: Int](sid: Int, pid: Int, srcs: List[CastIn],
    shapes: List[ShapeN], out_counts: List[Int], mut out_addrs: List[Int], out_texts: List[String],
    out_floats: List[Bool], allocate: Bool, mut owners: List[Int], stream: Int = 0,
) raises:
    """`out_floats[k]`: output k's caller array holds float32 words (False: int32 words, never read as floats). In
    `identical` each float output gets the publishing pass on the device after its copy (`_nan_word_kernel`, one
    launch per float output, in the copy's queue order); `fast` launches nothing.
    Lane w683: `allocate` True (no output arrays given): `out_addrs` comes in empty and each output is allocated here,
    `out_counts[k]` 4-byte words on the session's device context (`_device_output_alloc`), its address appended to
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
    the executor's one `sync()` after the last output copy, because DeviceExec releases a call's input copies and
    temporaries only at a sync (sequence/exec_device.mojo `free`: "the storage itself goes at the next sync"); after it
    the outputs are complete, so the caller's stream needs no event of ours to wait on (the condition under which a
    second event becomes required is written beside the sync). A refused run drains the queue too (lane w687a), so no
    queued copy reads a borrowed input after the call returns.
    NEVER RUN ON A GPU: RUN OWED at the first GPU round (the L5 device-run lane with a foreign stream)."""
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
    var p = plan.program.copy()
    var params = parameter_buffers(s[], p)
    var trainable = List[Bool](length=len(params), fill=False)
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
    try:
        for k in range(len(srcs)):  # driver-loop: over the model's declared inputs (device copies)
            var buf = s[].ex.alloc(shapes[k].count())
            buffers.append(buf)
            _device_input(s[].ex, buf, srcs[k], p.in_kinds[k] == PROGRAM_IN_IDS)
    except err:
        # lane w687a: the copies already queued read the CALLER's borrowed inputs: drained before the refusal returns
        # (the caller may free its tensors as soon as the call returns); the error path only, nothing on success
        try:
            s[].ex.sync()
        except:
            pass  # the refusal below is the error the caller sees
        for k in range(len(buffers)):  # driver-loop: over owners acquired before a failed copy
            s[].ex.free(buffers[k])
        _ = caller_hold^  # (named after the drain: the wait it queued is done)
        _ = wait_hold^
        raise err
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    var temps = List[Int]()
    var phs = List[Int]()
    try:
        s[].tape.no_grad()
        s[].tape.reset()
        var outs = replay_values(s[], p, buffers, shapes, params, trainable, temps, phs)
        if allocate:
            # lane w683: the outputs on the inputs' device, allocated once per output of this run (the counts the
            # caller took from the program's declared output shapes; checked against the replay below)
            for k in range(len(out_counts)):  # driver-loop: over the program's declared outputs (one allocation each)
                out_addrs.append(_device_output_alloc(s[].ex.ctx, 4 * out_counts[k], owners))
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
    except err:
        s[]._drop_temps(temps)
        swap(held, s[].tape)
        swap(held, s[].prog_tape)
        for k in range(len(buffers)):  # driver-loop: over input owners
            s[].ex.free(buffers[k])
        # lane w683: no RESULT takes a refused run's outputs; lane w687a: the queue is drained on EVERY refused run
        # (was: only when the core allocated): a queued copy may still read the caller's borrowed inputs or write its
        # INOUT outputs, which the caller may free as soon as the call returns. The error path only.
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
    swap(held, s[].tape)
    swap(held, s[].prog_tape)
    for k in range(len(buffers)):  # driver-loop: over input owners
        s[].ex.free(buffers[k])
    _ = caller_hold^  # lane w687a: named after the end-of-call sync (the wait it queued completed before that sync)
    _ = wait_hold^


def _descriptor_word(words: List[Int], mut cursor: Int) raises -> Int:
    if cursor >= len(words):
        raise Error("native program: truncated device descriptor")
    var result = words[cursor]
    cursor += 1
    return result


def _descriptor_dims(words: List[Int], mut cursor: Int) raises -> List[Int]:
    var rank = _descriptor_word(words, cursor)
    if rank < 0 or rank > 8:
        raise Error("native program: descriptor rank must be between zero and eight")
    var dims = List[Int]()
    for _ in range(rank):  # driver-loop: over admitted tensor rank metadata, at most eight axes
        dims.append(_descriptor_word(words, cursor))
    return dims^


def program_device_request(addresses: List[Int], words: List[Int]) raises -> Int:
    if len(words) < 6:
        raise Error("native program: missing device descriptor header")
    if words[0] != ops_session_registry_token() or words[1] != OPS_DEVICE:
        raise Error("native program: resource belongs to another registry or executor")
    var sid = words[2]
    var pid = words[3]
    var inputs = words[4]
    var outputs = words[5]
    if inputs < 0 or outputs < 0 or inputs > len(addresses) or outputs != len(addresses) - inputs:
        raise Error("native program: invalid input/output address counts")
    var cursor = 6
    var srcs = List[CastIn]()
    var shapes = List[ShapeN]()
    for k in range(inputs):  # driver-loop: over admitted input descriptors
        var kind = _descriptor_word(words, cursor)
        var itemsize = _descriptor_word(words, cursor)
        var dims = _descriptor_dims(words, cursor)
        var padded = List[Int]()
        for _ in range(2 - len(dims)):  # driver-loop: over at most two leading shape metadata axes
            padded.append(1)
        for width in dims:  # driver-loop: over admitted shape metadata, at most eight axes
            padded.append(width)
        var shape = ShapeN.of(padded)
        if shape.count() == 0:
            raise Error("ValueError: input must not be empty")
        var src = CastIn(addresses[k], kind, itemsize, shape.rows(), shape.cols(), shape.cols() * itemsize, itemsize)
        src.check("numeric program input")
        srcs.append(src)
        shapes.append(shape)
    var counts = List[Int]()
    var destinations = List[Int]()
    var texts = List[String]()
    for k in range(outputs):  # driver-loop: over admitted output descriptors
        var dims = _descriptor_dims(words, cursor)
        var count = 1
        var text = String("(")
        for axis in range(len(dims)):  # driver-loop: over admitted output shape metadata, at most eight axes
            count *= dims[axis]
            if axis > 0:
                text += ", "
            text += String(dims[axis])
        if len(dims) == 1:
            text += ","
        text += ")"
        var address = addresses[inputs + k]
        if count > 0 and address == 0:
            raise Error("ValueError: output buffer " + String(k) + " has a null device address")
        counts.append(count)
        destinations.append(address)
        texts.append(text^)
    if cursor != len(words):
        raise Error("native program: unexpected trailing device descriptor words")
    # (lane w451a-audit: this request's output descriptors carry no dtype, so no output is read as float32 words here;
    # the C library's device run, autograd/session_member.mojo `_program_device_run`, passes each output's kind)
    var floats = List[Bool](length=len(counts), fill=False)
    var owners = List[Int]()  # (lane w683: this request writes the caller's addresses; nothing is allocated)
    program_device_execute[OPS_DEVICE](sid, pid, srcs, shapes, counts, destinations, texts, floats, False, owners)
    return 0
