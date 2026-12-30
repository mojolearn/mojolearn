# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A scaler member's fold rows into the x_prep store for the scaler cores' x_prep programs (lane vdf-scope-neural6,
2026-11-24).

The StandardScaler / MinMaxScaler members keep a model-selection fold in the preprocessing image's member store
(x_prep/prep_member_store.mojo, on the preprocessing context) and run the direct fit and transform on that
slot in place. A NaN X, sample weights or an all-NaN column take the scaler cores' x_prep stage programs
(core/scaler_core.mojo), which the x_prep runner executes over an arena; its ranges form
(x_prep/transport_abi.mojo XP_RUN_RANGES, core/arena_io.mojo `upload_ranges`) fills an input range from a slot of
the x_prep store (x_prep/store_slot.mojo X_PREP_STORE) device to device. `scaler_slot_to_xprep` makes that slot from
the member store's slot. The rows never visit the host; the same words in the same order as the host gather, so the
programs compute the same bits.

ONE QUEUE, ONE BUFFER (lane w999). The preprocessing context is the session's (core/session_queue.mojo
PREPROCESSING_CTX_SLOT), as the x_prep context is, so a slot of either store is read by the other's kernels where it
lies: the second store files another reference to the SAME buffer (no allocation, no copy, no wait; it was one
device-to-device copy of the rows, on every fit and transform of a lent X). Every reader of such a slot only reads.
`_drop` ends the reference and never keeps the buffer as a spare, since the first store still holds it.

ON A DEVICE PLAN'S ROOT ABOVE 0 (lane w1142) the preprocessing context is that device's own, and the member store's rows
lie there. An x_prep program whose slots all lie on the calling thread's device runs on it (x_prep/program_place.mojo), so
the second store shares the buffer there too, and the filled block it writes is made there (`scaler_xprep_create`). It was
copied to device 0, where every program ran: the weighted and the NaN fits of every column block of a scaler over several
devices, one after the other. Two moves between the devices are left: a hand-off X, which lies on device 0, to the
direct kernels (`scaler_xprep_to_prep`), and the rows of a restore whose output is a hand-off slot of device 0
(`scaler_slot_to_xprep` with `zero`). The plan is the call's, so the make and the end of a slot take the same side.

Both stores are process-wide named slots (core/shared_slot.mojo): this module names the member store by its slot
name, as core/fold_x_device.mojo names the x_prep store, so importing it pulls neither image's kernels. Only a GPU
route reaches these (the host image publishes no member store, so its members never hold a slot).

Lane vdf-tail-a (2026-11-24): the way back. A NaN X's filled block (the MinMax fit's and the transform's NaN fill
programs) is written by the x_prep ranges runner into an x_prep slot (`scaler_xprep_create`, core/arena_io.mojo slot
outputs), and `scaler_xprep_to_prep` gives it to the member store, where the direct slot fit / transform
(SCALER_OP_FIT_SLOT / TRANSFORM_SLOT) read it in place: the filled block never visits the host.

Serial by nature: one bookkeeping update per call (and one copy enqueue on a plan root above 0).
"""
from max.gpu.host import DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_store import DeviceStore
from core.multi_gpu import transfer_bytes
from core.neural_context import neural_device_plan, process_ctx
from core.session_queue import PREPROCESSING_CTX_SLOT
from core.shared_slot import SharedSlot
from core.fold_x_device import FOLD_X_STORE
from x_prep.store_slot import x_prep_ctx
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0

#: x_prep/prep_member_store.mojo `PREP_MEMBER_STORE` (same name, same layout word); keep the two in step.
# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime _PREP_STORE_NAME = (
    "MojolearnPrepMemberStoreIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnPrepMemberStoreFastV3"
)
comptime _PREP_STORE = SharedSlot[DeviceStore, _PREP_STORE_NAME, 3]


@always_inline
def scaler_one_queue() raises -> Bool:
    """Whether this call's preprocessing context is the session's, the x_prep store's (module note ONE QUEUE)."""
    return neural_device_plan().root <= 0


def _share(source: DeviceStore, id: Int, store: DeviceStore, words: Int) raises -> Int:
    """A slot of `store` over the buffer of `source`'s slot `id`, at least `words` words of it: read, never written."""
    var held = source._held(id, words)
    return store._file(held^, words)


def _moved(from_ctx: DeviceContext, to_ctx: DeviceContext, source: DeviceStore, id: Int, target: DeviceStore, into: Int,
           words: Int) raises:
    """The first `words` words of `source`'s slot `id` into `target`'s slot `into`, which lies on another device: by the one
    rule of a copy between two devices (core/multi_gpu.mojo `transfer_bytes`; lane w1142: it was enqueued on the target's
    queue alone, which between two AMD devices the kernels that follow may outrun). Complete on return."""
    var held = source._held(id, words)
    var rows = held.create_sub_buffer[DType.float32](0, words)
    var place = target._held(into, words)  # (made of exactly `words` words)
    transfer_bytes(from_ctx, to_ctx, rows, place, words, True)
    to_ctx.synchronize()
    _ = rows^
    _ = held^
    _ = place^


def scaler_slot_to_xprep(prep_id: Int, words: Int, zero: Bool = False) raises -> Int:
    """An x_prep store slot holding the first `words` words of member store slot `prep_id` (module note), which a
    program only reads; the caller ends it with `scaler_xprep_drop` after its program ran, before the member store's.
    `zero`: on device 0, for a program that also reads or writes a hand-off slot there: on a plan root above 0 one move.
    THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): the SCALER member holds the
    caller's plan-root record only, so what is enqueued on device 0 holds device 0's record too (a nested pair; once per
    member call, never per element)."""
    if not zero or scaler_one_queue():
        return _share(_PREP_STORE.get_or_create_ptr()[], prep_id, FOLD_X_STORE.get_or_create_ptr()[], words)
    var from_ctx = process_ctx[PREPROCESSING_CTX_SLOT]()  # this device's own, asked for before device 0's record is held
    var hold = DeviceWorkHold(device_work_entry_root0())
    var ctx = x_prep_ctx()
    var store = FOLD_X_STORE.get_or_create_ptr()
    var id = store[].create(ctx, words)
    try:
        _moved(from_ctx, ctx, _PREP_STORE.get_or_create_ptr()[], prep_id, store[], id, words)
    except error:
        store[].free(ctx, id)
        raise error^
    hold.give()
    return id


def scaler_xprep_drop(id: Int, zero: Bool = False) raises:
    """End a slot `scaler_slot_to_xprep` made with the same `zero`, once the programs that read it have waited (each does
    before it returns): the reference alone, or the moved rows."""
    if not zero or scaler_one_queue():
        FOLD_X_STORE.get_or_create_ptr()[].lent_back(process_ctx[PREPROCESSING_CTX_SLOT](), id)
        return
    var hold = DeviceWorkHold(device_work_entry_root0())
    FOLD_X_STORE.get_or_create_ptr()[].free(x_prep_ctx(), id)
    hold.give()


def scaler_xprep_free(id: Int) raises:
    """Release a slot `scaler_xprep_create` made (waits for its context: the program that wrote it)."""
    FOLD_X_STORE.get_or_create_ptr()[].free(process_ctx[PREPROCESSING_CTX_SLOT](), id)


def scaler_xprep_create(words: Int) raises -> Int:
    """A fresh x_prep store slot of `words` words on the calling thread's device, written by a program's slot output before
    any read (lane vdf-tail-a); freed with `scaler_xprep_free`. Here and in `scaler_xprep_free` the context is the
    preprocessing one, the session's on device 0, under the record the member holds."""
    return FOLD_X_STORE.get_or_create_ptr()[].create(process_ctx[PREPROCESSING_CTX_SLOT](), words)


def scaler_xprep_to_prep(xp_id: Int, words: Int, there: Bool = False) raises -> Int:
    """A member store slot holding the first `words` words of x_prep slot `xp_id` (lane vdf-tail-a), which the direct slot
    kernels only read: the slot's own buffer (module note ONE QUEUE), or, for a hand-off slot of device 0 on a plan root
    above 0, one move to that device. `there`: the slot is `scaler_xprep_create`'s, on this thread's device already.
    The caller ends the result with `scaler_prep_drop`, and frees `xp_id` only after that."""
    if there or scaler_one_queue():
        return _share(FOLD_X_STORE.get_or_create_ptr()[], xp_id, _PREP_STORE.get_or_create_ptr()[], words)
    var ctx = process_ctx[PREPROCESSING_CTX_SLOT]()  # this device's own, asked for before device 0's record is held
    var hold = DeviceWorkHold(device_work_entry_root0())  # the copy leaves from device 0's queue
    var from_ctx = x_prep_ctx()
    from_ctx.synchronize()  # another device's queue does not follow the one that wrote a lent slot
    var store = _PREP_STORE.get_or_create_ptr()
    var id = store[].create(ctx, words)
    try:
        _moved(from_ctx, ctx, FOLD_X_STORE.get_or_create_ptr()[], xp_id, store[], id, words)
    except error:
        store[].free(ctx, id)
        raise error^
    hold.give()
    return id


def scaler_prep_drop(id: Int, there: Bool = False) raises:
    """End a slot `scaler_xprep_to_prep` made with the same `there`, once the kernels that read it have waited (each does
    before it returns): the reference alone, or the moved rows."""
    var ctx = process_ctx[PREPROCESSING_CTX_SLOT]()
    if there or scaler_one_queue():
        _PREP_STORE.get_or_create_ptr()[].lent_back(ctx, id)
        return
    _PREP_STORE.get_or_create_ptr()[].free(ctx, id)
