# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A RUN THAT TAKES HOST ADDRESSES, LENT OR NOT (lane w923, 2026-12-25), a leaf: a run whose request gives
its arrays by address reads and writes a session's arrays where they lie when the address is a hand-off word (negative:
core/fold_x_word.mojo; core/device_lent.mojo `LentSlots.word`), and copies as it always did when it is a host address.

  lent_in     the buffer of an input: a view of the lent words, or a new buffer with the host words uploaded into it
  lent_out    the buffer of an answer: a view of its device words, or a new buffer
  lent_land   the end of an answer: nothing where it was written in place, else its download
  lent_ptr    the lent words' own device address, for a run that launches on raw addresses

A view is the lent words: nothing is copied or allocated for one. The words stay their owner's; the caller holds the slot
past the run's wait. An ordinary call pays one compare an array. Used by the device columns only. State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot


@always_inline
def is_lent_word(address: Int) -> Bool:
    """Whether an address word is a hand-off word."""
    return address < 0


def lent_ptr(word: Int, count: Int) raises -> Int:
    """The device address of the `count` 4-byte words hand-off word `word` names."""
    return Int(FOLD_X_STORE.get_or_create_ptr()[].ptr(fold_x_slot(word), count))


def _view[D: DType](ctx: DeviceContext, word: Int, count: Int) raises -> DeviceBuffer[D]:
    return DeviceBuffer[D](ctx, MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=lent_ptr(word, count)), count,
                           owning=False)


def lent_in[D: DType](ctx: DeviceContext, src: MutPointer[Scalar[D], MutUntrackedOrigin],
                      count: Int) raises -> DeviceBuffer[D]:
    """An input of `count` 4-byte elements (module note). The upload is enqueued: `src` stays as it is until the run's
    wait, as before."""
    if is_lent_word(Int(src)):
        return _view[D](ctx, Int(src), count)
    var words = ctx.enqueue_create_buffer[D](count)
    ctx.enqueue_copy(dst_buf=words, src_ptr=src)
    return words^


def lent_wide(ctx: DeviceContext, word: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """A view of `count` lent 8-byte elements (float64 as its IEEE words) of a slot of 2 `count` 4-byte words."""
    return DeviceBuffer[DType.uint64](
        ctx, MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=lent_ptr(word, 2 * count)), count, owning=False)


def lent_out[D: DType](ctx: DeviceContext, dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                       count: Int) raises -> DeviceBuffer[D]:
    """The buffer the run writes an answer of `count` 4-byte elements into. Its words are not cleared."""
    if is_lent_word(Int(dst)):
        return _view[D](ctx, Int(dst), count)
    return ctx.enqueue_create_buffer[D](count)


def lent_land[D: DType](ctx: DeviceContext, dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                        words: DeviceBuffer[D]) raises:
    """The download of `lent_out`'s buffer, enqueued (the caller waits); nothing for an answer that stays."""
    if not is_lent_word(Int(dst)):
        ctx.enqueue_copy(dst_ptr=dst, src_buf=words)
