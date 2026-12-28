# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Internal native descriptor interface to the SAME public training primitives.
# No arithmetic is respelled and no precision, cache or synchronization changes.
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError, PRIMITIVE_ABI_NAME
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.hostptr import f32_ptr, i32_ptr
from core.neural_context import neural_ctx
from core.science_ctx_slots import TRAINING_CTX_SLOT
from core.session_queue import on_session_queue
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.philox_neural import neural_rng_host
from training.estimator import identical_ce_loss_host
from training.accumulate_multi_gpu import parallel_accumulate_host
from training.chunked_lm_head_v2 import chunked_lm_head_v2_loss_host, chunked_lm_head_v2_train_host
from training.native_resident_dispatch import native_resident_arity, native_resident_operation
from training.samba_ops import (
    samba_embedding_forward_host, samba_embedding_backward_host,
    samba_rms_norm_forward_host, samba_rms_norm_backward_host,
    samba_linear_forward_host, samba_linear_backward_host,
)
from core.shared_slot import SharedSlot
from core.device_work_lock import DeviceWorkHold, device_work_entry

comptime PRIMITIVE_CONTEXT = TRAINING_CTX_SLOT


def native_primitive_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): the core body the training binding's
    primitive exports call directly holds the device's lock (re-entrant under `native_primitive_v1`'s); given back on
    the raising path by the hold's destructor."""
    var hold = DeviceWorkHold(device_work_entry())
    var result = _native_primitive_operation_body(op, a, p, f)
    hold.give()
    return result


def _native_primitive_operation_body(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    # TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
    # (operation 24, the resident Samba step's enabled flag)
    if op == 28:
        # TOMBSTONE: MOJOLEARN_IDN_CHUNKED_LM_HEAD_V2 (opt-in chunked head, never measured) deleted 2026-11-15 by lane/expdel2-32-neural; code recoverable at 2ea7c618fc.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_CHUNKED_LM_HEAD_V2.patch
        return 0
    # (lane w923) the layer operations read a session's tensor where it lies (core/device_lent.mojo): one queue
    comptime assert on_session_queue(PRIMITIVE_CONTEXT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    var ctx = neural_ctx[PRIMITIVE_CONTEXT]()
    if op >= 12:
        return native_resident_operation(ctx, op, a, p, f)
    if op == 0:
        return samba_embedding_forward_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), i32_ptr(a[2]), p[0], p[1], p[2])
    if op == 1:
        return samba_embedding_backward_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), i32_ptr(a[2]), p[0], p[1], p[2])
    if op == 2:
        return samba_rms_norm_forward_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), f32_ptr(a[2]), p[0], p[1], Float32(f[0]))
    if op == 3:
        return samba_rms_norm_backward_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), f32_ptr(a[2]), f32_ptr(a[3]), f32_ptr(a[4]), p[0], p[1], Float32(f[0]))
    if op == 4:
        return samba_linear_forward_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), f32_ptr(a[2]), p[0], p[1], p[2])
    if op == 5:
        return samba_linear_backward_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), f32_ptr(a[2]), f32_ptr(a[3]), f32_ptr(a[4]), p[0], p[1], p[2])
    if op == 6:
        return neural_rng_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]),
            p[0], p[1], p[2], p[3], p[4], p[5], Float32(f[0]), Float32(f[1]))
    # TOMBSTONE: SAMBA_HEAD_LOSS (training.samba_head_loss and its entries: no caller after SambaStack left) deleted 2026-12-01 by lane/p090n-sambafix; code recoverable at ff77a6d90c.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA_LEFTOVERS.patch
    # (operation 7, the fused head loss; its slot is refused as an unknown operation)
    if op == 8:
        # lane typed-core-L8 wave 4f: the row-buffer word. Address 0 under SUM / MEAN is "no rows" (None: the rows
        # are not written or downloaded, the by-name `ce_loss` entry's `_ce_row_ptr`); under NONE the rows are the
        # result and a null address is refused.
        var rows = Optional[MutPointer[Float32, MutUntrackedOrigin]](None)
        if a[1] != 0:
            rows = f32_ptr(a[1])
        elif p[3] == 0:
            raise Error("ce_loss: null row address under reduction none")
        return identical_ce_loss_host(ctx, f32_ptr(a[0]), rows, f32_ptr(a[2]), f32_ptr(a[3]),
            i32_ptr(a[4]), p[0], p[1], p[2], p[3], p[4], p[5], Float32(f[0]))
    if op == 9:
        return parallel_accumulate_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), p[0], p[1], p[2])
    if op == 10:
        return chunked_lm_head_v2_loss_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), f32_ptr(a[2]),
            f32_ptr(a[3]), f32_ptr(a[4]), i32_ptr(a[5]), p[0], p[1], p[2])
    if op == 11:
        return chunked_lm_head_v2_train_host(ctx, f32_ptr(a[0]), f32_ptr(a[1]), f32_ptr(a[2]), f32_ptr(a[3]),
            f32_ptr(a[4]), f32_ptr(a[5]), f32_ptr(a[6]), i32_ptr(a[7]), p[0], p[1], p[2])
    raise Error("neural primitive ABI: unknown operation")


# The arity of operation op (0-11) is the 4-bit word `(T >> (4 * op)) & 15` (op 0 in the low bits), so a check
# is a shift and a mask and no table is materialized at run time (a comptime `Array` cannot be indexed by a
# runtime op: it is not ImplicitlyCopyable, first -O0 compile). Per op 0..11:
#   addresses [3, 3, 3, 5, 3, 5, 2, 7, 5, 2, 6, 8]
#   integers  [3, 3, 2, 2, 3, 3, 6, 6, 6, 3, 3, 3]
#   floats    [0, 0, 1, 1, 0, 0, 2, 1, 1, 0, 0, 0]
comptime _PRIM_ADDRESSES: Int = 0x862572535333
comptime _PRIM_INTEGERS: Int = 0x333666332233
comptime _PRIM_FLOATS: Int = 0x000112001100


def _prim_name(op: Int) -> String:
    """The operation's name in a refusal (never built on the success path)."""
    if op >= 12:
        return String("resident")
    var names: List[String] = ["embedding_forward", "embedding_backward", "rms_norm_forward", "rms_norm_backward",
                               "linear_forward", "linear_backward", "neural_rng", "samba_head_loss", "ce_loss",
                               "accumulate", "chunked_lm_head_v2_loss", "chunked_lm_head_v2_train"]
    return names[op]


def native_primitive_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body in a GPU binary (0,
    nothing, in a host one), for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _native_primitive_v1_body(op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _native_primitive_v1_body(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        # lane typed-core-L8 wave 4e: the arity words are read from fixed tables and the operation's name is built
        # only on a refusal (was: a twelve-String list and three Int lists built on every call, now that the host
        # training doors call this table on each layer call).
        if op < 0 or op >= 29:
            raise Error("neural primitive ABI: unknown operation")
        if op >= 12:
            native_resident_arity(op, na, np, nf)
        elif (na != ((_PRIM_ADDRESSES >> (4 * op)) & 15) or np != ((_PRIM_INTEGERS >> (4 * op)) & 15)
                or nf != ((_PRIM_FLOATS >> (4 * op)) & 15)):
            raise Error(_prim_name(op) + ": invalid native descriptor arity")
        var a = native_descriptor_words(aa, na)
        for i in range(na):  # small-loop(the admitted primitive's fixed buffer addresses)
            # op 8 slot 1: the optional row buffer (judged by op 8 itself, lane typed-core-L8 wave 4f).
            if a[i] == 0 and op != 22 and op != 23 and not (op == 8 and i == 1):
                raise Error(_prim_name(op) + ": null buffer address at slot " + String(i))
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        if nf != 0 and ff == 0:
            raise Error("neural primitive ABI: null scalar span")
        var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # small-loop(zero, one or two admitted primitive floats)
            f.append(fp[unsafe_offset=i])
        if result == 0:
            raise Error("neural primitive ABI: null result")
        # LOOP-NEURAL (2026-12-06): the body itself, not `native_primitive_operation`: `native_primitive_v1` already
        # holds the device's lock, so the second level (one more named-slot lookup and a nested take on every
        # primitive call, i.e. every layer call of a host-driven training step) is not paid.
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = _native_primitive_operation_body(
            op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct NativePrimitiveAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PRIMITIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(native_primitive_v1)


comptime NATIVE_PRIMITIVE_API = SharedSlot[NativePrimitiveAPI, ("MojolearnNeuralPrimitiveNativeAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnNeuralPrimitiveNativeAPIFastV3")]
