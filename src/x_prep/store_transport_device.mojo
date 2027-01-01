# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The resident device store's transport operations and the store entry the
base GPU binding publishes (lane lane-loads-3, 2026-11-28; table and reasons:
core/store_entry_table.mojo).

`store_transport_op` is the five store branches of `_xp_device_op`
(x_prep/transport_device.mojo), moved here byte for byte: the same checks,
the same `DeviceStore` calls on the same process slots
(x_prep/store_slot.mojo `X_PREP_STORE` on `x_prep_ctx`). The x_prep transport
entry calls it for its `XP_DEV_*` operations, so both entries run one body
on one store.

`store_transport_device_v1` is a transport entry with the x_prep numbering
and signature (x_prep/transport_abi.mojo), published at `_mojolearn` init
(`publish_store_transport_device`) until bindings/ was deleted (e8b04101e1);
in the C library by the store table reader's first miss on a GPU column
(core/store_entry_table.mojo `xp_store_ref`). The program operations (XP_RUN*) are
refused: programs run in the x_prep image, through its own transport entry.
Device image only: a host image has no device store and publishes nothing.

Serial by nature: each operation is one store bookkeeping update, one copy
or one device gather on the store's one context. No numeric change.
"""
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from core.store_entry_publish import STORE_TRANSPORT_ABI, store_table_publish  # lane w73-providers: not the reader
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE
from core.input_device import device_buffer_all_finite, device_buffer_any_infinite, device_buffer_marks
from std.memory import bitcast
from core.transport_abi import (
    XP_OP_COUNT, XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS, XP_DEV_LIVE, XP_DEV_READ, XP_DEV_CREATE, XP_DEV_WRITE,
    XP_DEV_FINITE, XP_DEV_COLUMNS, xp_vendor_word,
)
# (lane w1371) the operations whose numbers are leaves, core/xp_dev_<topic>.mojo, and this store's schema of them
from core.xp_dev_answer import XP_DEV_ANSWER, XP_DEV_ANSWERED
from core.xp_dev_block import XP_DEV_BLOCK
from core.xp_dev_codes import (
    XP_DEV_CATEGORY_CODES, XP_DEV_CLASS_ROWS, XP_DEV_CODES_MAPPED, XP_DEV_INTS_F32, XP_DEV_LABEL_CODES, XP_DEV_LABELS,
)
from core.xp_dev_fit_words import XP_DEV_CLASS_COUNTS, XP_DEV_CLASS_WEIGHT_ROWS, XP_DEV_WEIGHT_MARKS
from core.xp_dev_inspection import (
    XP_DEV_AVERAGES, XP_DEV_READ_PART, XP_DEV_REPLACED, XP_DEV_SHUFFLES, XP_DEV_SORTED, XP_DEV_TREE_WALK,
)
from core.xp_dev_lent import XP_DEV_LENT
from core.xp_dev_placed import XP_DEV_NARROWED, XP_DEV_PLACED, XP_DEV_WIDENED
from core.xp_dev_sparse import XP_DEV_CSR_JOIN, XP_DEV_CSR_ROWS, XP_DEV_EDGES, XP_DEV_ENTRIES
from core.xp_dev_steps import XP_DEV_STEPS_FILLED
from core.xp_dev_tests import XP_DEV_BELOW, XP_DEV_FINITE_WIDE, XP_DEV_INFINITE, XP_DEV_MARKS
from core.xp_dev_votes import XP_DEV_VOTED
from x_prep.store_transport_schema import xp_dev_validate_call
from core.xp_dev_door import XP_DEV_DOOR
from x_prep.device_door import device_door  # lane w1185: device work of several steps, in one call
from x_prep.wide_slot_device import below_device, wide_finite_device  # lane w1132c
from x_prep.slot_votes_device import slot_votes_device
# lane w1132: a member's answer in the words a RESULT's device field owns, and (w1132b) a prediction's labels made there
from core.device_lent import publish_words
from core.device_result import _DL_DEVICE, _free_word, device_result_free, device_result_owner
from x_prep.answer_labels_device import answer_labels_device
# lane w1090c: a fit's weights tested, its classes counted, its row weights and its joined block made where they lie
from x_prep.fit_words_device import block_device, class_counts_device, class_weight_rows_device, weight_marks_device
from x_prep.fit_words_device import codes_mapped_device  # lane w1090i
from x_prep.fit_words_device import steps_filled_device  # lane w1150
from max.gpu.host import DeviceBuffer  # lane w887: a Session's words, viewed for one copy
from x_prep.placed_device import narrowed_device, placed_device, widened_device
from x_prep.category_codes_device import category_codes_device
from x_prep.class_rows_device import class_rows_device
from x_prep.csr_rows_device import csr_rows_device
from x_prep.csr_join_device import csr_join_device  # lane w1108: a union's sparse blocks as one CSR
from x_prep.label_codes_device import ints_f32_device, label_codes_device  # lane w1090: a supervised fit's y in a slot
from x_prep.edge_triples_device import edge_triples_device  # lane w1090: a sparse connectivity's edges
from x_prep.dense_entries_device import dense_entries_device
from x_prep.inspection_device import (
    averages_device, read_part_device, replaced_device, shuffles_device, sorted_column_device, tree_walk_device,
)


def _answer_open(count: Int, made: Int) raises -> Int:
    """XP_DEV_ANSWER (lane w1132): `count` four-byte words of their own owner, and the slot over them."""
    if count < 1 or made == 0:
        raise Error("x_prep: an answer holds at least one word")
    var ctx = x_prep_ctx()
    var address = 0
    var owner = device_result_owner(ctx, 4 * count, address)
    var slot = -1
    try:
        slot = X_PREP_STORE.get_or_create_ptr()[].lend(ctx, address, count)
    except error:
        device_result_free(owner)
        raise error^
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=made)
    words[unsafe_offset=0] = Int64(address)
    words[unsafe_offset=1] = Int64(owner)
    words[unsafe_offset=2] = Int64(_free_word())
    words[unsafe_offset=3] = Int64(_DL_DEVICE)
    return slot


def _answer_close(slot: Int, address: Int, count: Int, owner: Int, dtype: Int) raises:
    """XP_DEV_ANSWERED (lane w1132). The wait covers every launch that wrote the words on this store's context; a family
    whose context is another waited for its own copy into the slot (core/device_store.mojo `store_from`)."""
    var ctx = x_prep_ctx()
    if owner == 0:
        publish_words(ctx, address, count, dtype)  # (nothing for an integer's words)
    ctx.synchronize()
    X_PREP_STORE.get_or_create_ptr()[].lent_back(ctx, slot)
    device_result_free(owner)  # (0: nothing)


@always_inline
def store_transport_op(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    """One store operation (`XP_DEV_*`) on the tier's resident store. The
    caller validated the request shape (`xp_dev_validate_call`)."""
    if op == XP_DEV_PUT:
        return X_PREP_STORE.get_or_create_ptr()[].put(x_prep_ctx(), a[0], p[0])
    if op == XP_DEV_FREE:
        X_PREP_STORE.get_or_create_ptr()[].free(x_prep_ctx(), p[0])
        return 0
    if op == XP_DEV_TAKE_ROWS:
        return X_PREP_STORE.get_or_create_ptr()[].take_rows(x_prep_ctx(), p[0], p[1], a[0], p[2])
    if op == XP_DEV_LIVE:
        return Int(X_PREP_STORE.get_or_create_ptr()[].live_count())
    if op == XP_DEV_READ:
        if p[1] < 0 or (p[1] > 0 and a[0] == 0):
            raise Error("x_prep: invalid read buffer")
        X_PREP_STORE.get_or_create_ptr()[].read(x_prep_ctx(), p[0], a[0], p[1])
        return 0
    if op == XP_DEV_CREATE:
        # THE DEVICE HAND-OFF (lane w29-device-io, core/member_abi.mojo): a caller's output slot, no upload; its words
        # are written by a member's entry (core/fold_x_device.mojo `fold_x_emit`) before any read.
        if p[0] < 1:
            raise Error("x_prep: a hand-off slot holds at least one word")
        return X_PREP_STORE.get_or_create_ptr()[].create(x_prep_ctx(), p[0])
    if op == XP_DEV_WRITE:
        # THE FALLBACK of a hand-off slot whose writer finished on the host (lane w29-device-io)
        if p[1] < 0 or (p[1] > 0 and a[0] == 0):
            raise Error("x_prep: invalid write buffer")
        X_PREP_STORE.get_or_create_ptr()[].write(x_prep_ctx(), p[0], a[0], p[1])
        return 0
    if op == XP_DEV_FINITE:
        # a deferred finite test of a hand-off X, on the device (lane w29-device-io)
        if p[1] < 1:
            return 1
        var held = X_PREP_STORE.get_or_create_ptr()[]._held(p[0], p[1])
        var finite = device_buffer_all_finite(x_prep_ctx(), held, p[1])
        _ = held^  # the slot's buffer stays referenced past the scan (it synchronized)
        return 1 if finite else 0
    if op == XP_DEV_MARKS:
        # a nonnegative kernel's test of a hand-off X (lane w833), with the finite test in the same pass (audit w1025a)
        if p[1] < 1:
            return 0
        var asked = X_PREP_STORE.get_or_create_ptr()[]._held(p[0], p[1])
        var marks = device_buffer_marks(x_prep_ctx(), asked, p[1])
        _ = asked^  # as the finite scan's
        return marks
    if op == XP_DEV_CATEGORY_CODES:
        return category_codes_device(p[0], p[1], p[2], p[3], a[0])
    if op == XP_DEV_COLUMNS:
        # a union's column gather / placement on the device (lane w29-device-io)
        var weight = bitcast[DType.float32](UInt32(p[8]))
        X_PREP_STORE.get_or_create_ptr()[].columns(x_prep_ctx(), p[0], p[1], p[2], a[0], p[3], p[4], p[5], p[6],
                                                   weight, p[7] != 0)
        return 0
    # permutation_importance's and partial_dependence's array work (lane w830, x_prep/inspection_device.mojo)
    if op == XP_DEV_SHUFFLES:
        shuffles_device(p[0], p[1], p[2], p[3], p[4])
        return 0
    if op == XP_DEV_REPLACED:
        replaced_device(a[0], a[1], p[0], p[1], p[2], p[3], p[4], p[5], p[6])
        return 0
    if op == XP_DEV_SORTED:
        return sorted_column_device(p[0], p[1], p[2], p[3], a[0])
    if op == XP_DEV_READ_PART:
        read_part_device(p[0], p[1], p[2], p[3], a[0])
        return 0
    if op == XP_DEV_AVERAGES:
        averages_device(a[0], a[1], a[2], p[0], p[1], p[2], p[3], p[4], p[5])
        return 0
    if op == XP_DEV_TREE_WALK:
        tree_walk_device(a, p[0], p[1], p[2], p[3], p[4], p[5], bitcast[DType.uint64](Int64(p[6])))
        return 0
    if op == XP_DEV_LENT:
        # a Session's words given to an estimator (lane w887): one device-to-device copy into a slot of this store
        if p[0] == 0 or p[1] < 1:
            raise Error("x_prep: a lent block holds at least one word")
        var ctx = x_prep_ctx()
        var store = X_PREP_STORE.get_or_create_ptr()
        var slot = store[].create(ctx, p[1])
        var words = DeviceBuffer[DType.float32](
            ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=p[0]), p[1], owning=False)
        try:
            store[].copy_from(ctx, slot, words, p[1])
            ctx.synchronize()
        except error:
            store[].free(ctx, slot)
            raise error^
        _ = words^  # a view: the Session owns the words, which it keeps for the length of the call
        return slot
    if op == XP_DEV_ENTRIES:
        return dense_entries_device(p[0], p[1], p[2], a[0], a[1], a[2])  # (lane w999) a composition's sparse answer
    if op == XP_DEV_PLACED:
        placed_device(p)  # (lane w1041) a prediction's columns in their places
        return 0
    if op == XP_DEV_NARROWED:
        narrowed_device(p[0], p[1], p[2])  # (lane w1041) a program's float64 answer as float32 words
        return 0
    if op == XP_DEV_CLASS_ROWS:
        return class_rows_device(p[0], p[1], p[2], p[3], p[4], a[0])  # (audit w1073a) one class's rows of a slot
    if op == XP_DEV_CSR_ROWS:
        return csr_rows_device(p[0], p[1], p[2], p[3], p[4], a[0], a[1])  # (audit w1095a) a fold's rows of a CSR in slots
    if op == XP_DEV_LABEL_CODES:
        return label_codes_device(p[0], p[1], p[2], a[0])  # (lane w1090) a fit's labels as class codes
    if op == XP_DEV_INTS_F32:
        # (lane w1090) int32 targets or codes as float32; with a third integer, as float64 words
        return ints_f32_device(p[0], p[1], len(p) > 2)
    if op == XP_DEV_EDGES:
        return edge_triples_device(p[0], p[1], p[2], p[3], p[4], p[5])  # (lane w1090) a lent sparse graph's edges
    if op == XP_DEV_WEIGHT_MARKS:
        return weight_marks_device(p[0], p[1])  # (lane w1090c) a fit's sample weights tested
    if op == XP_DEV_CLASS_COUNTS:
        # (lane w1090c) the rows of each class; with a second address and a fifth integer, the valid steps' alone
        return class_counts_device(p[0], p[1], p[2], p[3], a[0], a[1] if len(a) > 1 else 0, p[4] if len(p) > 4 else 0)
    if op == XP_DEV_STEPS_FILLED:
        return steps_filled_device(p[0], p[1], p[2], a[0])  # (lane w1150) a label a step, the padded ones a valid one
    if op == XP_DEV_CODES_MAPPED:
        return codes_mapped_device(p[0], p[1], p[2], a[0])  # (lane w1090i) class codes through a small table
    if op == XP_DEV_CLASS_WEIGHT_ROWS:
        return class_weight_rows_device(p[0], p[1], p[2], a[0], p[3])  # (lane w1090c) class weights as row weights
    if op == XP_DEV_BLOCK:
        return block_device(p)  # (lane w1090c) [targets | weights | ...] laid out from slots and host words
    if op == XP_DEV_INFINITE:
        # (audit w1107a) an X that is not finite: an infinity, or missing values alone
        if p[1] < 1:
            return 0
        var tested = X_PREP_STORE.get_or_create_ptr()[]._held(p[0], p[1])
        var infinite = device_buffer_any_infinite(x_prep_ctx(), tested, p[1])
        _ = tested^  # as the finite scan's
        return 1 if infinite else 0
    if op == XP_DEV_CSR_JOIN:
        return csr_join_device(p, a[0])  # (lane w1108) a union's blocks side by side as one CSR
    if op == XP_DEV_ANSWER:
        return _answer_open(p[0], a[0])
    if op == XP_DEV_ANSWERED:
        _answer_close(p[0], p[1], p[2], p[3], p[4])
        return 0
    if op == XP_DEV_LABELS:
        return answer_labels_device(p[0], p[1], p[2], p[3], p[4], p[5], p[6], a[0])
    if op == XP_DEV_WIDENED:
        widened_device(p[0], p[1], p[2])
        return 0
    if op == XP_DEV_FINITE_WIDE:
        return wide_finite_device(p[0], p[1])  # (lane w1132c) a slot of float64 words
    if op == XP_DEV_BELOW:
        return below_device(p[0], p[1], p[2] != 0, p[3] != 0, a[0])  # (lane w1132c) a column against another, or 0
    if op == XP_DEV_VOTED:
        return slot_votes_device(p, a[0], a[1])  # (lane w1132c) a vote's or a bag's answer from its members' slots
    if op == XP_DEV_DOOR:
        return device_door(a, p)
    raise Error("x_prep transport ABI: unknown operation " + String(op))


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def store_transport_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _store_transport_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _store_transport_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                              ff: Int, nf: Int, result: Int, context: Int,
                              sink: NativeDescriptorError) abi("C") -> Int:
    try:
        xp_dev_validate_call(operation, na, np, nf, result)
        if operation < XP_DEV_PUT:
            # XP_RUN, XP_RUN_SCRATCH, XP_RUN_OUT, XP_RUN_RANGES (0..3)
            raise Error("store transport ABI: the store entry runs no program operation " + String(operation)
                        + "; programs run through the x_prep transport entry")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = store_transport_op(operation, a, p)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct StoreTransportDeviceOwner(Defaultable, Movable):
    var word: Int

    def __init__(out self):
        self.word = 1


comptime _OWNER_NAME = ("MojolearnStoreTransportDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                        else "MojolearnStoreTransportDeviceFastV1")
comptime STORE_TRANSPORT_DEVICE_OWNER = SharedSlot[StoreTransportDeviceOwner, _OWNER_NAME]


def publish_store_transport_device() raises:
    """Publish this image's store entry. The Python base binding called it at
    module init; the C library calls it on a GPU column's first store table
    miss (core/store_entry_table.mojo `xp_store_ref` through core/seam_store.mojo;
    lane w73-providers). Idempotent: a second publication of the same entry is
    a no-op. A build with no GPU vendor ("none") publishes nothing: its callers
    refuse with the table's "provider is not published"."""
    var word = xp_vendor_word(String(COMPILED_VENDOR))
    if word <= 0:
        return
    var owner = STORE_TRANSPORT_DEVICE_OWNER.get_or_create_ptr()
    store_table_publish(Int(GLOBAL_NUMERIC_MODE), word, Int(owner),
        [String(STORE_TRANSPORT_ABI)], [XP_OP_COUNT], [store_transport_device_v1])
