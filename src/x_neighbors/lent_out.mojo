# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRAPH FUNCTIONS' ANSWERS THAT STAY ON THE DEVICE (lane w911a, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d) T2): what a call lent its array on the device does with the words its run left there. The words, their one owner and the
publishing pass are core/device_lent.mojo's (`LentAnswers`); this file adds the two ways a graph run hands them over, and
the int64 form of the indices the kernels write as int32.

  keep / keep_ids    a buffer the run made on its own context, `count` words of it, copied into an answer. The run's
                     context is drained, then the session's queue makes the copy into its own buffer (Metal copies only
                     into the enqueuing context's: core/device_store.mojo `store_from`).
  keep_as            the one body of the two, of any storage type (float64 as uint64 words, a mask's bytes).
  keep_wide          the same of int32 words whose public answer is int64.
  place              an answer a run writes itself through a hand-off word (core/fold_x_word.mojo), as an operation of the
                     x_neighbors or x_ann table does (its output address is the word); `publish` ends a float one.
  place_ids, widen   int32 words of the call's own written the same way, and the int64 answer made of them.
  land               the first words of such a room as an answer, where the run says how many there are.
  field              answer k, in the order of the calls above, as the RESULT's field; one of no element is a host field.
  field_to           the same, or its words in host memory for a call whose arrays were all the host's (audit w1024a: one
                     route for both callers).

CARE: made empty for every call (no allocation); used only by a call that was lent an array. One device copy an answer, no
word of it on the host. The CPU library, never lent an array, compiles none of the copies. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import LentAnswers, LentSlots, device_answer_end, device_view, device_words_copy
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64, member_dtype_bytes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray, result_shaped
from core.session_context import sequence_ctx

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _TPB = 256


def wide_ids_kernel(src: _I32P, dst: _I64P, count: Int64):
    """One index per thread: the kernels' int32 as the public int64 (neighbors/radius_run.mojo `radius_widen_run`)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst.unsafe_store(t, Int64(src.unsafe_load(t)))


struct GraphLent(Movable):
    """The device answers of one call (module note)."""
    var answers: LentAnswers
    #: the hand-off slots of the words a run writes through a word: freed when this value goes, which the holder names
    #: after the run
    var slots: LentSlots
    #: by answer: its place in `answers` (-1: no element) and its dtype
    var at: List[Int]
    var dtypes: List[Int]

    def __init__(out self):
        self.answers = LentAnswers(True)
        self.slots = LentSlots()
        self.at = List[Int]()
        self.dtypes = List[Int]()

    def made(self) -> Bool:
        """Whether the run left its answers here."""
        return len(self.at) > 0

    def address(self, k: Int) -> Int:
        """Where the words of answer k, one with elements, lie on the device."""
        return self.answers.made[self.at[k]].address

    def answer(mut self, dtype: Int, count: Int) raises -> Int:
        """One more answer of `count` elements: its device address (0 for one of no element)."""
        self.dtypes.append(dtype)
        if count < 1:
            self.at.append(-1)
            return 0
        self.at.append(len(self.answers.made))
        return self.answers.alloc(member_dtype_bytes(dtype) * count)

    def keep(mut self, ctx: DeviceContext, words: DeviceBuffer[DType.float32], count: Int) raises:
        """The first `count` float32 of `words`, a buffer of `ctx`, as the next answer. Waits."""
        self.keep_as[DType.float32](ctx, words, MEMBER_F32, count)

    def keep_ids(mut self, ctx: DeviceContext, words: DeviceBuffer[DType.int32], count: Int) raises:
        """`keep` of int32 words."""
        self.keep_as[DType.int32](ctx, words, MEMBER_I32, count)

    def keep_as[D: DType](mut self, ctx: DeviceContext, words: DeviceBuffer[D], dtype: Int, count: Int, first: Int = 0) raises:
        """`keep` of elements of member dtype `dtype`, one a word of storage type D (uint64 words are float64), from element
        `first` of `words` on."""
        var dst = self.answer(dtype, count)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if count > 0:
                ctx.synchronize()
                var own = sequence_ctx()
                var to = device_view[D](own, dst, count)
                own.enqueue_copy(dst_buf=to, src_buf=words.create_sub_buffer[D](first, count))
                device_answer_end(own, dst, count, dtype)
                _ = to^  # a view, read by the copy above

    def keep_wide(mut self, ctx: DeviceContext, words: DeviceBuffer[DType.int32], count: Int) raises:
        """`keep` of int32 words whose answer is int64 (a CSR's row offsets)."""
        var dst = self.answer(MEMBER_I64, count)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if count > 0:
                ctx.synchronize()
                var own = sequence_ctx()
                var narrow = own.enqueue_create_buffer[DType.int32](count)
                own.enqueue_copy(dst_buf=narrow, src_buf=words.create_sub_buffer[DType.int32](0, count))
                _launch_wide(own, Int(narrow.unsafe_ptr()), dst, count)
                _ = narrow^  # read by the launch above, which was waited for

    def place(mut self, dtype: Int, count: Int) raises -> Int:
        """The next answer, `count` float32, int32 or int64 elements, as the hand-off word a run writes it through (0 for one
        of no element, which no run writes)."""
        var dst = self.answer(dtype, count)
        # (a slot counts 4-byte words; the address itself where there is no element)
        return self.slots.word(dst, 2 * count if dtype == MEMBER_I64 else count, True)

    def publish(mut self, k: Int, count: Int) raises:
        """The publishing pass over float32 answer k that `place` made, its run done. Waits."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            device_answer_end(sequence_ctx(), self.address(k), count, MEMBER_F32)

    def place_ids(mut self, count: Int) raises -> Int:
        """`count` >= 1 int32 words of the call's own as the hand-off word a run writes them through (`widen`)."""
        var room = self.answers.room(count)
        return self.slots.word(room, count, True)

    def widen(mut self, ids: Int, count: Int) raises:
        """The next answer: the int64 of the first `count` int32 words a run wrote through `place_ids`' word. Waits."""
        var dst = self.answer(MEMBER_I64, count)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if count > 0:
                _launch_wide(sequence_ctx(), Int(FOLD_X_STORE.get_or_create_ptr()[].ptr(fold_x_slot(ids), count)),
                             dst, count)

    def land(mut self, word: Int, dtype: Int, count: Int) raises:
        """The next answer: the first `count` float32 or int32 words a run wrote through `place_ids`' `word`, whose room was
        larger than the answer (its length is known after the run). Waits."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.own(Int(FOLD_X_STORE.get_or_create_ptr()[].ptr(fold_x_slot(word), count)) if count > 0 else 0, dtype, count)

    def own(mut self, src: Int, dtype: Int, count: Int) raises:
        """The next answer: a copy of `count` elements (4 bytes or more each) at device `src`, the session's words. Waits."""
        var dst = self.answer(dtype, count)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            device_words_copy(sequence_ctx(), dst, src, count, dtype)  # (nothing for no element)

    def field(mut self, k: Int, var name: String, shape: List[Int]) -> ResultArray:
        """Answer k as the RESULT field `name`, which owns its words from here on."""
        if self.at[k] < 0:
            return result_shaped(name^, self.dtypes[k], shape, List[UInt8](length=8, fill=UInt8(0)))
        return self.answers.field(self.at[k], name^, self.dtypes[k], shape)

    def field_to(mut self, home: Bool, k: Int, var name: String, shape: List[Int]) raises -> ResultArray:
        """`field`; or with `home`, for a caller whose arrays are all the host's, the same words as a host field: the answer's
        one download, whole, made nowhere but here (PACK). Waits."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if home and self.at[k] >= 0:
                var bytes = member_dtype_bytes(self.dtypes[k])
                for a in range(len(shape)):  # small-loop(the field's axes)
                    bytes *= shape[a]
                var words = List[UInt8](length=max(bytes, 8), fill=UInt8(0))
                var ctx = sequence_ctx()
                var there = device_view[DType.uint8](ctx, self.address(k), bytes)
                ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=there)
                ctx.synchronize()
                _ = there^  # a view, read by the copy above
                return result_shaped(name^, self.dtypes[k], shape, words^)
        return self.field(k, name^, shape)


def _launch_wide(ctx: DeviceContext, src: Int, dst: Int, count: Int) raises:
    """`wide_ids_kernel` over `count` words at device `src` into device `dst`, both of `ctx`. Waits."""
    ctx.enqueue_function[wide_ids_kernel](
        _I32P(unsafe_from_address=src), _I64P(unsafe_from_address=dst), Int64(count),
        grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
    ctx.synchronize()
