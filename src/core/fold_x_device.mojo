# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A model-selection fold's X as a kernel entry reads it from the device
(lane vdf-scope-linear, 2026-11-24): THE FOLD X WORD.

A member that answers `MEMBER_CAN_SCOPE` / `MEMBER_CAN_ROW_INDEX`
(core/member_abi.mojo) is handed the WHOLE host X, the fold's row numbers
and the caller's resident scope. It keeps X resident in the scope's cache
(the x_prep store, bindings/arena_cache_run.mojo: the one store the scope's
cache holds today), takes the fold's rows on the device into a fresh slot of
that store (`XP_DEV_TAKE_ROWS`, core/device_store.mojo `take_rows`, which
waits for its own context before it answers) and hands its kernel entry
the slot as a NEGATIVE X address word: `fold_x_word(slot) = -(slot + 1)`.
A host address is never negative, so the entry's existing request spans
carry it unchanged. Only an entry whose image says it reads the word (the
family's flags bit, e.g. core/linear_fit_types.mojo `LF_HAS_SLOT_X`) is
handed one; every other entry keeps host addresses.

At the entry's own upload of X, `fold_x_fill` either copies the host words
(the old call, unchanged) or enqueues one device-to-device copy of the slot
into the entry's own buffer on the entry's context: the rows never visit
the host. The slot belongs to the x_prep store's context; `take_rows`
synchronized that context before the member got the id, so the words are
complete; the entry synchronizes its own stream before it returns (every
fit and predict entry downloads its result), before the member frees the
slot. Same bytes as the host upload (a byte copy of the same rows in the
same order as the host gather, core/admitted_rows_gather.mojo): no bit
moves.

THE STORE NAME is x_prep/device.mojo `_STORE_NAME` (a process-wide named
slot, so every binding that names it reads the same store); keep the two in
step. Importing x_prep/device.mojo itself would pull the x_prep kernels into
every family binding.
"""
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.kernel_matrix import COLUMN_APPLE, TARGET_COLUMN
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.ctx_key import ctx_cache_key
from core.device_store import DeviceStore
from core.session_context import sequence_ctx
from core.shared_slot import SharedSlot
# The numbering lives in core/fold_x_word.mojo (no device import; lane vdf-scope-cluster3).
from core.fold_x_word import fold_x_slot, fold_x_word

comptime _FOLD_X_STORE_NAME = (
    "MojolearnXPrepStoreIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXPrepStoreFastV3"
)
#: x_prep/device.mojo `X_PREP_STORE` (same name, same layout word).
comptime FOLD_X_STORE = SharedSlot[DeviceStore, _FOLD_X_STORE_NAME, 3]


def fold_x_here(ctx: DeviceContext, x_word: Int) raises -> Bool:
    """Whether `x_word` names a slot an entry on `ctx` reads where it lies (`fold_x_view`): the slots live on the session's
    context (x_prep/store_slot.mojo), so a family on the session's queue (core/session_queue.mojo) needs no copy of one on
    any GPU. One compare for a host address."""
    if x_word >= 0:
        return False
    return ctx_cache_key(ctx) == ctx_cache_key(sequence_ctx())


def fold_x_view(x_word: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
    """The first `words` words of the slot a negative word names, where they lie: read, never written, by an entry
    `fold_x_here` answered for. The slot's owner frees it after the entry returned."""
    var held = FOLD_X_STORE.get_or_create_ptr()[]._held(fold_x_slot(x_word), words)
    if len(held) == words:
        return held^
    return held.create_sub_buffer[DType.float32](0, words)


def fold_x_fill(ctx: DeviceContext, d_x: DeviceBuffer[DType.float32], x_word: Int, words: Int) raises:
    """Fill the entry's device X: from the host words at `x_word` (the old
    upload: the whole of `d_x`), or, for a negative word, one device copy
    of the first `words` words of its store slot (no wait: stream order)."""
    if x_word < 0:
        if words <= 0:
            return
        var store = FOLD_X_STORE.get_or_create_ptr()
        store[].copy_into(ctx, fold_x_slot(x_word), d_x, 0, words)
        return
    ctx.enqueue_copy(dst_buf=d_x, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x_word))


def fold_x_fill_i32(ctx: DeviceContext, d_codes: DeviceBuffer[DType.int32], word: Int, words: Int) raises:
    """`fold_x_fill` of int32 words (a fit's class codes; audit w1090b): from the host int32 words at `word` (the upload
    these entries made before, the same statement: the whole of `d_codes`), or, for a negative word, one device copy of the
    first `words` words of its store slot, between int32 views (no wait: stream order). INTEGER WORDS ON EVERY COLUMN AND
    THE HOST: nothing on this path loads a code as a float, so a code whose bits are a NaN's or a denormal's keeps them
    (a slot holds four-byte words; its buffer's float32 type is the store's, read here as int32)."""
    fold_x_fill_at(ctx, d_codes, word, 0, words)


def fold_x_fill_at[T: DType, //](ctx: DeviceContext, d_x: DeviceBuffer[T], word: Int, first: Int, words: Int) raises:
    """`fold_x_fill` of one PART of a block (lane w1090c: an entry that reads [targets | weights | ...] at one address,
    part by part): from the host words at `word` + `first` words (the upload such an entry made before, the same
    statement: the whole of `d_x`), or, for a negative word, one device copy of the slot's words [first, first + words)
    (no wait: stream order). T, a four-byte type: the words are copied between views of it, never read as another."""
    if word < 0:
        if words <= 0:
            return
        var store = FOLD_X_STORE.get_or_create_ptr()
        var held = store[]._held(fold_x_slot(word), first + words)
        ctx.enqueue_copy(dst_buf=d_x.create_sub_buffer[T](0, words), src_buf=held.create_sub_buffer[T](first, words))
        _ = held^  # the queued copy holds its own reference
        return
    ctx.enqueue_copy(dst_buf=d_x, src_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=word + 4 * first))


def fold_x_part_home(ctx: DeviceContext, word: Int, first: Int, words: Int, dst: Int) raises:
    """The words [first, first + words) of the slot a negative word names, into host memory at `dst` (lane w1090c): the
    few words of a block an entry reads by host loads (a warm start's words, which the caller put in the block from host
    memory: nothing of y or of the weights). Waits."""
    if words <= 0:
        return
    var store = FOLD_X_STORE.get_or_create_ptr()
    var held = store[]._held(fold_x_slot(word), first + words)
    ctx.synchronize()  # (what this context queued into the slot is done)
    var part = held.create_sub_buffer[DType.float32](first, words)
    var own = part.context()  # the slot's own context reads it out (a Metal queue reads its own buffers only)
    own.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=part)
    own.synchronize()
    _ = held^


def fold_x_store_into[T: DType, //](ctx: DeviceContext, x_word: Int, src: DeviceBuffer[T], words: Int) raises:
    """`src`'s first `words` words into the slot a negative word names (an
    addition, lane vdf-scope-linear4); waits."""
    var store = FOLD_X_STORE.get_or_create_ptr()
    store[].store_from(ctx, fold_x_slot(x_word), src, words)  # (waits)


def fold_x_store_at[T: DType, //](ctx: DeviceContext, x_word: Int, first: Int, src: DeviceBuffer[T], words: Int) raises:
    """`fold_x_store_into` of one PART of an answer (lane w1144: a query answered batch by batch): `src`'s first `words`
    words into the slot's words [first, first + words); waits. On Metal the slot's own context copies, as
    core/device_store.mojo `store_from` says."""
    if words <= 0:
        return
    var held = FOLD_X_STORE.get_or_create_ptr()[]._held(fold_x_slot(x_word), first + words)
    var part = held.create_sub_buffer[T](first, words)
    comptime if TARGET_COLUMN == COLUMN_APPLE:
        ctx.synchronize()  # (what `src` waits for is done)
        var own = part.context()
        own.enqueue_copy(dst_buf=part, src_buf=src.create_sub_buffer[T](0, words))
        own.synchronize()
    else:
        ctx.enqueue_copy(dst_buf=part, src_buf=src.create_sub_buffer[T](0, words))
        ctx.synchronize()
    _ = part^
    _ = held^


def fold_x_emit[T: DType, //](ctx: DeviceContext, src: DeviceBuffer[T], dst_word: Int, words: Int) raises:
    """THE DEVICE HAND-OFF's one output form (lane w29-device-io; core/member_abi.mojo): an entry's result `src`
    (its first `words` words) to the caller's `dst_word` where the entry downloaded it before: a host address gets
    the old download, a NEGATIVE word (a hand-off slot of the fold store, `fold_x_word(slot)`) one device-to-device
    copy into that slot, on the entry's context. Waits either way, as the download did (the entry's buffers may be
    released after this returns, and the caller's next step reads the slot). One compare added to a host download.
    T, a four-byte type: float32 rows, or a prediction's codes (MEMBER_DEVICE_DST_CODES), copied between integer views:
    no code is loaded as a float (lane w1132b)."""
    if words <= 0:
        ctx.synchronize()
        return
    if dst_word < 0:
        fold_x_store_into(ctx, dst_word, src, words)  # copy_from, then synchronize
        return
    ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst_word),
                     src_buf=src.create_sub_buffer[T](0, words))
    ctx.synchronize()


def fold_x_new(ctx: DeviceContext, words: Int) raises -> Int:
    """A fresh slot of `words` unspecified words of the fold store as its
    fold X word, for a device stage that writes every word before any read
    (an addition, lane vdf-scope-linear4)."""
    var store = FOLD_X_STORE.get_or_create_ptr()
    return fold_x_word(store[].create(ctx, max(words, 1)))


def fold_x_release(ctx: DeviceContext, x_word: Int) raises:
    """Free the slot a negative word names (no-op for a host word)."""
    if x_word < 0:
        var store = FOLD_X_STORE.get_or_create_ptr()
        store[].free(ctx, fold_x_slot(x_word))
