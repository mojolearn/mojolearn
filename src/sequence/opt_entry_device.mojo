# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequence optimizer entry of the device binding `_mojolearn_x_sequence`
and its table publication (lane calltable-byte-lm, 2026-11-11). ABI in
`sequence/opt_entry_abi.mojo`. The same compiled functions and argument
words as providers/python/sequence_opt_public_pyapi.mojo."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.vendor import COMPILED_VENDOR
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from training.byte_lm_entry_table import ByteLmEntryKey, byte_lm_table_publish, byte_lm_vendor_word, BYTE_LM_TABLE_SEQ_OPT
from sequence.opt_entry_abi import (
    SEQ_OPT_ABI, SO_OP_COUNT, SO_INIT, SO_STEP, SO_STEP_MAXIMIZE, SO_LAMB_STEP, SO_ADAFACTOR_STEP, SO_STATE, SO_EXPORT,
    SO_IMPORT, SO_CLOSE, SO_DEV_CALLER, SO_STEP2, SO_STEP2_MAXIMIZE, SO_LAMB_CLIP, SO_UNSCALE, seq_opt_rest,
)
from sequence.seq_tensor import seq_tensor_adopt, seq_tensor_disown
from sequence.exec_device import DeviceExec
from sequence.opt_resident import AF_RESIDENT
from sequence.opt_public import seq_grads_unscale_on, seq_lamb_clip_on, seq_optimizer_init
from sequence.opt_public_device import (
    seq_adafactor_step_device,
    seq_lamb_step_device,
    seq_optimizer_close_device,
    seq_optimizer_export_device,
    seq_optimizer_import_device,
    seq_optimizer_state_device,
    seq_optimizer_step_device,
)


def _step_caller_tensors(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """One step on the caller's own device tensors (lane w701b; SO_DEV_CALLER): the 2 J addresses at the head of `a`
    taken as resident tensors for this call (`seq_tensor_adopt`: views, no copy), the device-parameter step on them
    (the same launches a host step's uploaded copies get), the handles closed after it, refused or not. An empty tensor
    keeps handle 0: the step leaves empty tensors out. A gradient whose kind word is 1 is in host memory (the reduced
    gradient of a worker joined to a Coordinator, lane w703c): its address stays, and the step uploads it once."""
    var J = p[2]
    if J < 1 or len(p) < 4 + 2 * J or len(a) < 2 * J:
        raise Error("sequence optimizer: a step requires J >= 1 tensors, their sizes and 2 J addresses")
    var at = a.copy()
    var words = p.copy()
    words[3] = 1
    var lent = List[Int](capacity=2 * J)
    try:
        for i in range(2 * J):  # small-loop(the model's parameter and gradient tensors: one handle each, no data)
            if i >= J and p[4 + i - J] != 0:
                continue
            var n = p[4 + J + (i if i < J else i - J)]
            at[i] = 0
            if n > 0:
                at[i] = seq_tensor_adopt(a[i], n)
                lent.append(at[i])
        var answer = _operation(op, at, words, f)
        seq_tensor_disown(lent)
        return answer
    except problem:
        seq_tensor_disown(lent)
        raise problem^


def seq_opt_device_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """One operation of the table (sequence/opt_entry_abi.mojo); a step on the caller's device tensors goes through
    `_step_caller_tensors` (one compare per step otherwise)."""
    if len(p) > 3 and p[3] == SO_DEV_CALLER and (
            op == SO_STEP or op == SO_LAMB_STEP or op == SO_ADAFACTOR_STEP or op == SO_STEP_MAXIMIZE or op == SO_STEP2
            or op == SO_STEP2_MAXIMIZE):
        return _step_caller_tensors(op, a, p, f)
    return _operation(op, a, p, f)


def _adafactor_step(p: List[Int], a: List[Int], f: List[Float64]) raises -> Int:
    """SO_ADAFACTOR_STEP: the resident step, or a `fast` NVIDIA / AMD library's own routine (chosen at compile time)."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.adafactor_step_fast import seq_adafactor_step_fast
        comptime if not AF_RESIDENT:
            return seq_adafactor_step_fast(p[0], p[1], a, seq_opt_rest(p, 2), f)
    return seq_adafactor_step_device(p[0], p[1], a, seq_opt_rest(p, 2), f)


def _operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == SO_INIT:
        return seq_optimizer_init(p[0], seq_opt_rest(p, 1))
    if len(p) < 2:
        raise Error("sequence optimizer entry: missing state and handle words")
    if op == SO_STEP:
        return seq_optimizer_step_device(p[0], p[1], a, seq_opt_rest(p, 2), f)
    if op == SO_LAMB_STEP:
        return seq_lamb_step_device(p[0], p[1], a, seq_opt_rest(p, 2), f)
    if op == SO_ADAFACTOR_STEP:
        return _adafactor_step(p, a, f)
    if op == SO_STATE:
        return seq_optimizer_state_device(p[0], p[1], a)
    if op == SO_EXPORT:
        return seq_optimizer_export_device(p[0], p[1], a, seq_opt_rest(p, 2))
    if op == SO_IMPORT:
        return seq_optimizer_import_device(p[0], p[1], a, seq_opt_rest(p, 2))
    if op == SO_CLOSE:
        if len(p) != 3:
            raise Error("sequence optimizer entry: close takes words, handles and nh")
        return seq_optimizer_close_device(p[0], p[1], p[2])
    if op == SO_STEP_MAXIMIZE:
        # lane w661 (task O): maximize=True, negated inside the device kernel (no host pass, no gradient copy)
        return seq_optimizer_step_device[True](p[0], p[1], a, seq_opt_rest(p, 2), f)
    if op == SO_STEP2:  # lane w703a: RAdam and Adadelta (after every older operation's test)
        return seq_optimizer_step_device[False, True](p[0], p[1], a, seq_opt_rest(p, 2), f)
    if op == SO_STEP2_MAXIMIZE:
        return seq_optimizer_step_device[True, True](p[0], p[1], a, seq_opt_rest(p, 2), f)
    if op == SO_LAMB_CLIP:
        var ex = DeviceExec()
        return seq_lamb_clip_on(ex, a, seq_opt_rest(p, 2), f)
    if op == SO_UNSCALE:  # lane w703b: GradScaler over the caller's device tensors, any optimizer's
        var ex = DeviceExec()
        return seq_grads_unscale_on(ex, a, p, f)
    raise Error("sequence optimizer entry: unknown operation " + String(op))


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def seq_opt_device_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _seq_opt_device_v1_body(op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _seq_opt_device_v1_body(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """Entry 0 of the sequence optimizer table (`SEQ_OPT_ABI`)."""
    try:
        if op < 0 or op >= SO_OP_COUNT:
            raise Error("sequence optimizer entry: unknown operation " + String(op))
        if result == 0 or np < 1 or (nf > 0 and ff == 0):
            raise Error("sequence optimizer entry: invalid request spans")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64](capacity=nf)
        var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # small-loop(the optimizer's floating-point configuration words)
            f.append(fp[unsafe_offset=i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = seq_opt_device_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct SeqOptEntriesOwner(Defaultable, Movable):
    """The image-lifetime publisher word of the device optimizer table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime SEQ_OPT_ENTRIES_OWNER = SharedSlot[SeqOptEntriesOwner, "MojolearnSeqOptEntriesOwnerV1"]


def publish_seq_opt_entries() raises:
    """Publish at module init of `_mojolearn_x_sequence` under its compiled
    tier and vendor. Vendor word 0 (cpu) belongs to the host binding; a build
    with no GPU vendor publishes nothing."""
    var word = byte_lm_vendor_word(COMPILED_VENDOR)
    if word <= 0:
        return
    var owner = SEQ_OPT_ENTRIES_OWNER.get_or_create_ptr()
    var key = ByteLmEntryKey(Int(GLOBAL_NUMERIC_MODE), word)
    byte_lm_table_publish[BYTE_LM_TABLE_SEQ_OPT](key, Int(owner), [String(SEQ_OPT_ABI)], [SO_OP_COUNT],
        [seq_opt_device_v1])
