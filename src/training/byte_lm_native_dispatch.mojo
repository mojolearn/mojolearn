# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Typed ByteLM engine table over the common native descriptor provider.
# Session handles are minted only by its compiled boundary and retain their
# exact ByteLMSession owner there; no CPython object layout enters this file.
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from training.byte_lm_binding_impl import ByteLMSession
from training.byte_lm_native_status import byte_lm_status
from training.byte_lm_session_ops import byte_owner_step, byte_owner_logits, byte_owner_export_state, byte_owner_export_gradients, byte_scatter_named
from training.byte_lm_binding_impl import _validate_slot_table
from training.byte_lm_stateless_run import byte_lm_run_native, byte_lm_run_finalize
from training.byte_lm_config import ByteConfig
from training.byte_lm_stateless_logits import byte_lm_stateless_logits_native
from checks.vendor import COMPILED_VENDOR
from training.byte_lm_afn import BYTE_LM_FAST_APPLE
from training.checks.optimizer_contract import OptimizerConfig
from training.byte_lm import byte_validate_optimizer
from training.byte_lm_logits import BYTE_LOGITS_MAX_BATCH, BYTE_LOGITS_MAX_CELLS
from core.shared_slot import SharedSlot
from training.byte_lm_glue_abi import (
    BYTE_LM_TRAINER_OPS, BYTE_LM_OP_INFER_OPEN, BYTE_LM_OP_INFER_LOGITS, BYTE_LM_OP_INFER_LOSS, BYTE_LM_OP_INFER_CLOSE,
    BYTE_LM_OP_INFER_OPEN_PACKED, BYTE_LM_OP_INFER_PARAMETERS,
)
from training.byte_lm_inference import (
    byte_inference_open, byte_inference_open_packed, byte_inference_logits, byte_inference_loss, byte_inference_close,
    byte_inference_parameters,
)

comptime BYTE_LM_NATIVE_ABI_NAME = "mojolearn.training.byte_lm.v1"
# Operation 12 (2026-11-07, plan section 2C): `n_steps` training steps on an
# open session from its admitted configuration; a = [session, ids, losses,
# flags], p = [n_steps, completed], no scalars.
comptime BYTE_LM_OPERATION_STEPS = 12
# 2026-12-17: operations 13 to 18, an inference model's parameters kept on the device (training/byte_lm_inference.mojo;
# training/byte_lm_glue_abi.mojo BYTE_LM_OP_INFER_*)
comptime BYTE_LM_NATIVE_OPERATION_COUNT = BYTE_LM_TRAINER_OPS


def byte_lm_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == 0:
        return 1 if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else 0
    # fast-kernels (2026-12-07): every GPU build of both modes (the `fast` refusal off Apple is deleted; see
    # training/byte_lm.mojo `_require_profile`).
    if String(COMPILED_VENDOR) != "cuda" and String(COMPILED_VENDOR) != "hip" and String(COMPILED_VENDOR) != "metal":
        raise Error("byte LM binding requires CUDA, HIP or Metal")
    if op != 7 and (len(a) < 1 or a[0] == 0):
        raise Error("byte LM native ABI: missing admitted session")
    var owner = MutPointer[ByteLMSession, MutUntrackedOrigin](unsafe_from_address=a[0] if len(a) > 0 else 0)
    if op == 9:
        byte_lm_run_finalize(owner[])
        return 0
    if op == 4:
        owner[].close()
        return 0
    if op == BYTE_LM_OP_INFER_CLOSE:
        if len(a) != 1:
            raise Error("byte LM native ABI: close takes one inference session")
        byte_inference_close(a[0])
        return 0
    if op == 11:
        if len(a) != 2 or a[1] == 0 or len(p) != 1 or len(f) != 0:
            raise Error("byte LM native ABI: invalid attention status descriptor")
        var values = byte_lm_status(owner[])
        if p[0] < len(values):
            raise Error("byte LM native ABI: attention status output is too short")
        var out = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[1])
        for i in range(len(values)):  # driver-loop: over one captured native stage metadata snapshot
            out[unsafe_offset=i] = values[i]
        return len(values)
    if op == 5:
        if len(a) != 2 or a[1] == 0:
            raise Error("byte LM native ABI: missing native status output")
        var out = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[1])
        out[unsafe_offset=0] = owner[].trainer.value().completed_steps if owner[].trainer else -1
        out[unsafe_offset=1] = owner[].trainer.value().grad_step if owner[].trainer else -1
        out[unsafe_offset=2] = Int(owner[].usable)
        out[unsafe_offset=3] = Int(Bool(owner[].trainer))
        return 4
    # TOMBSTONE: operation 12 (BYTE_LM_OPERATION_STEPS, byte_owner_steps) deleted 2026-11-09 by lane x7-byte-lm-on-executor: operation 1 takes n_steps (p[14]) and runs them as one Program.fit; code recoverable at the deletion commit's parent.
    # Restore: git apply experiments/removed/BYTE_LM_HAND_STEP.patch
    if op == BYTE_LM_OPERATION_STEPS:
        raise Error("byte LM native ABI: operation 12 was removed; operation 1 takes n_steps")
    if len(p) != 17 or len(f) != 8:
        raise Error("byte LM native ABI: invalid configuration descriptor")
    if p[9] != 0 and p[9] != 1:
        raise Error("byte LM: chunked head selector must be 0 or 1")
    var shape = ByteConfig(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9] == 1)
    shape.validate()
    if op == 2 or op == 6 or op == 7 or op == BYTE_LM_OP_INFER_LOGITS:
        var batch = p[14]
        var length = p[15]
        if batch < 1 or batch > BYTE_LOGITS_MAX_BATCH or length < 1 or length > shape.length:
            raise Error("byte LM logits: batch or length outside admitted bounds")
        if batch * length > BYTE_LOGITS_MAX_CELLS // shape.vocab_size:
            raise Error("byte LM logits: batch * length * vocab exceeds the admitted span")
    if op == 7:
        return byte_lm_stateless_logits_native(a, p[14], p[15], shape)
    if op == BYTE_LM_OP_INFER_OPEN:
        if len(a) != 1:
            raise Error("byte LM native ABI: open takes the parameters")
        return byte_inference_open(a[0], shape)
    if op == BYTE_LM_OP_INFER_LOGITS:
        if len(a) != 5:
            raise Error("byte LM native ABI: inference logits take [session, ids, out, lengths, answer]")
        return byte_inference_logits(a[0], a[1], a[2], a[3], a[4], p[14], p[15], shape)
    if op == BYTE_LM_OP_INFER_LOSS:
        if len(a) != 3:
            raise Error("byte LM native ABI: the inference loss takes [session, ids, loss]")
        return byte_inference_loss(a[0], a[1], a[2], shape)
    if op == BYTE_LM_OP_INFER_OPEN_PACKED:
        if len(a) != 3:
            raise Error("byte LM native ABI: a packed open takes [payload, bytes, table]")
        return byte_inference_open_packed(a[0], a[1], a[2], shape)
    if op == BYTE_LM_OP_INFER_PARAMETERS:
        if len(a) != 2:
            raise Error("byte LM native ABI: the parameters' read takes [session, out]")
        return byte_inference_parameters(a[0], a[1], shape)
    var action = p[10]
    var completed = p[11]
    if action != 0 and action != 1 or p[13] != 0 and p[13] != 1:
        raise Error("byte LM: action/nesterov must be 0 or 1")
    if completed < 0 or completed >= 1000000:
        raise Error("byte LM: completed step outside admitted bound")
    var cfg = OptimizerConfig(p[12], Float32(f[0]), Float32(f[1]), Float32(f[2]), Float32(f[3]), Float32(f[4]),
        Float32(f[5]), Float32(f[6]), p[13] == 1, Float32(f[7]))
    byte_validate_optimizer(cfg)
    var addresses = List[Int]()
    for i in range(1, len(a)):  # small-loop(the admitted operation's buffer descriptors)
        addresses.append(a[i])
    if op == 10:
        return byte_owner_export_gradients(owner[], addresses, completed, shape)
    if op == 8:
        if len(addresses) < 11:
            raise Error("byte LM native ABI: missing stateless operation addresses")
        var admitted = List[Int]()
        var named = List[Int]()
        for i in range(11):  # small-loop(the stateless input/output descriptors)
            admitted.append(addresses[i])
        for i in range(11, len(addresses)):  # driver-loop: named gradient descriptors
            named.append(addresses[i])
        if len(named) > 0:
            if action != 1:
                raise Error("byte LM trainer: an evaluation returns no gradient")
            if len(named) != shape.n_tensors():
                raise Error("byte LM: expected one named output per parameter tensor")
            var slots: List[Int] = [admitted[8]]
            var cells: List[Int] = [shape.n_total()]
            for i in range(len(named)):  # driver-loop: validate configured tensor spans
                slots.append(named[i])
                cells.append(shape.param_count(i))
            _validate_slot_table(slots, cells, 0)
        var result = byte_lm_run_native(admitted, action, completed, cfg, shape, owner[], False, p[16] == 1)
        if len(named) > 0:
            byte_scatter_named(admitted[8], named, shape)
        return result
    if op == 1:
        # p[14]: the call's step count (0 or 1: one step or one evaluation)
        if p[14] < 0 or p[14] > 999999:
            raise Error("byte LM native ABI: invalid step count")
        return byte_owner_step(owner[], addresses, completed, cfg, shape, action == 1, max(1, p[14]))
    if op == 2 or op == 6:
        var batch = p[14]
        var length = p[15]
        if batch < 1 or batch > BYTE_LOGITS_MAX_BATCH or length < 1 or length > shape.length:
            raise Error("byte LM logits: batch or length outside admitted bounds")
        if batch * length > BYTE_LOGITS_MAX_CELLS // shape.vocab_size:
            raise Error("byte LM logits: batch * length * vocab exceeds the admitted span")
        return byte_owner_logits(owner[], addresses, batch, length, completed, cfg, shape, op == 6)
    if op == 3:
        if p[16] != 0 and p[16] != 1:
            raise Error("byte LM native ABI: invalid release selector")
        return byte_owner_export_state(owner[], addresses, completed, shape, p[16] == 1)
    raise Error("byte LM native ABI: unknown operation")


def byte_lm_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if op < 0 or op >= BYTE_LM_NATIVE_OPERATION_COUNT:
            raise Error("byte LM native ABI: unknown operation")
        if result == 0 or (nf > 0 and ff == 0):
            raise Error("byte LM native ABI: null scalar or result span")
        if op == 0 and (na != 0 or np != 0 or nf != 0):
            raise Error("byte LM native ABI: metadata takes no descriptors")
        if (op == 4 or op == 9) and (na != 1 or np != 0 or nf != 0):
            raise Error("byte LM native ABI: close takes one admitted session")
        if op == 5 and (na != 2 or np != 0 or nf != 0):
            raise Error("byte LM native ABI: status takes session and output")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # small-loop(the eight optimizer scalars)
            f.append(fp[unsafe_offset=i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = byte_lm_native_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


# (lane lock-fix2, 2026-12-10) ByteLmNativeTable / BYTE_LM_NATIVE_TABLE deleted: a process slot with no accessor in
# src or tools (the entries are published through core/entry_table.mojo). Recoverable at a4125cdc75.
