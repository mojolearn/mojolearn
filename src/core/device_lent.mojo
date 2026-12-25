# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FUNCTION'S ARRAYS THAT STAY ON THE DEVICE, THE FAMILIES' SHARED STEPS (lane w891, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2, the recipe's steps 1, 4 and 5): what the device run of an entry does with
an input its schema marks "device_read" and a caller lent where it lies (core/device_write.mojo `on_device`), and with the
answer of such a call. The family's context is the session's (core/session_queue.mojo), so nothing here chooses one.

  lent_words     an input on the device: the lent words themselves (a view: no copy), else the one upload.
  answer_words   what the run's last launch writes: the answer's own device words, else a buffer to download.
  answer_land    the run's end for one answer, enqueued: the publishing pass over a float answer that stays
                 (core/nan_canon.mojo's one NaN word), else its one download. The caller waits once after it.
  LentAnswers    the answers of a call over a lent array, in the place of `FnResult.alloc`'s host words: `alloc` makes a
                 field's device words, `give` hands them to the RESULT once the queue drained. A call that raises before
                 frees them (core/device_result.mojo `DeviceAnswer`).
  LentSlots      lent arrays as slots of the one resident store, for the runs that read an input from a slot (the x_prep
                 and metric programs, and every fit that takes a hand-off X).
  lent_marks     what an admission's pass over a host array finds (a NaN, an infinity, a number below or above zero), of an array
                 lent on the device: one launch, one word read back with its wait. No word of the array crosses.

A view never outlives the call: the caller's session, or the caller, owns the lent words until the call returns, and an
answer's words belong to its owner. CARE: every step once per array of a call; a host array pays one Bool test at its
upload and one at its answer. A CPU library compiles none of the launches (its entries' `comptime if DEVICE`). No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_nan_words import device_nan_words
from core.device_result import DeviceAnswer
from core.fn_entry_kit import FnResult, fn_item_bytes
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot, fold_x_word
from core.member_dtypes import MEMBER_C64, MEMBER_C128, MEMBER_F32, MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.nan_canon import NAN_CANON_ON
from core.session_context import sequence_ctx

#: what `lent_marks` answers, OR-ed
comptime LENT_NAN = 1
comptime LENT_INFINITE = 2
comptime LENT_NEGATIVE = 4
comptime LENT_POSITIVE = 8

comptime _TPB = 256
#: words a thread of `lent_marks_kernel` reads: a run long enough that the launch has few threads, short enough that a
#: small array still spreads over the device
comptime _RUN = 64


def lent_words[D: DType](ctx: DeviceContext, address: Int, count: Int, lent: Bool) raises -> DeviceBuffer[D]:
    """`count` words of an input on `ctx`'s device (module note); one word, never read, where there are none."""
    if lent and count > 0:
        return DeviceBuffer[D](ctx, MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address), count, owning=False)
    var words = ctx.enqueue_create_buffer[D](max(count, 1))
    if count > 0 and address != 0:
        ctx.enqueue_copy(dst_buf=words, src_ptr=MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address))
    return words^


def answer_words[D: DType](ctx: DeviceContext, address: Int, count: Int, there: Bool) raises -> DeviceBuffer[D]:
    """The buffer the last launch of an answer of `count` words writes (`there`: `address` is the answer's device
    memory)."""
    if there and count > 0:
        return DeviceBuffer[D](ctx, MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address), count, owning=False)
    return ctx.enqueue_create_buffer[D](max(count, 1))


def publish_words(ctx: DeviceContext, address: Int, count: Int, dtype: Int) raises:
    """The publishing pass, enqueued, over an answer of `count` elements of MEMBER dtype `dtype` that stays at device
    `address`; nothing for a dtype that holds no NaN, and in a library that publishes none."""
    comptime if NAN_CANON_ON:
        if dtype == MEMBER_F32:
            device_nan_words(ctx, address, count)
        elif dtype == MEMBER_C64:
            device_nan_words(ctx, address, 2 * count)
        elif dtype == MEMBER_F64:
            device_nan_words[DType.uint64](ctx, address, count)
        elif dtype == MEMBER_C128:
            device_nan_words[DType.uint64](ctx, address, 2 * count)


def answer_land[D: DType](ctx: DeviceContext, words: DeviceBuffer[D], address: Int, count: Int, there: Bool,
                          dtype: Int) raises:
    """The end of `answer_words`' buffer, `count` words of storage type D holding MEMBER dtype `dtype` one a word, enqueued
    (the caller waits, then names `words`)."""
    if count <= 0:
        return
    if there:
        publish_words(ctx, address, count, dtype)
        return
    ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address), src_buf=words)


struct LentAnswers(Movable):
    """The device answers of one entry call (module note). `there` False (no array lent): every method is `FnResult`'s own
    form and nothing is held."""
    var there: Bool
    var made: List[DeviceAnswer]
    var which: List[Int]
    var at: List[Int]
    var shapes: List[List[Int]]

    def __init__(out self, there: Bool):
        self.there = there
        self.made = List[DeviceAnswer]()
        self.which = List[Int]()
        self.at = List[Int]()
        self.shapes = List[List[Int]]()

    def alloc(mut self, mut fields: FnResult, which: Int, shape: List[Int]) raises -> Int:
        """`fields.alloc(which, shape)`, or the address of the field's device words on the session's queue. An answer of no
        element is a host field: it has no word to keep, and no launch writes it."""
        var count = 1
        for k in range(len(shape)):  # small-loop(the field's axes: at most 8)
            count *= shape[k]
        if not self.there or count == 0:
            return fields.alloc(which, shape)
        if fields.taken[which]:
            raise Error("RuntimeError: mojolearn core: a function entry allocates output '" + fields.names[which]
                        + "' twice")
        fields.taken[which] = True
        # the field's place among the RESULT's: where a host field allocated now would stand
        self.at.append(len(fields.fields) + len(self.made))
        self.which.append(which)
        self.shapes.append(shape.copy())
        self.made.append(DeviceAnswer(sequence_ctx(), (count * fn_item_bytes(fields.dtypes[which]) + 7) // 8 * 8))
        return self.made[len(self.made) - 1].address

    def give(mut self, mut fields: FnResult):
        """Every answer made here handed to `fields`, which own the words from here on. The run has published the words
        (`answer_land`) and waited."""
        for k in range(len(self.made)):  # small-loop(the call's answers: one to three)
            var which = self.which[k]
            var field = self.made[k].field(fields.names[which].copy(), fields.dtypes[which], self.shapes[k])
            var place = min(self.at[k], len(fields.fields))
            fields.fields.insert(place, field^)
        self.made.clear()


def lent_home(address: Int, count: Int) raises -> List[Float32]:
    """The `count` float32 words lent at device `address`, brought to the host: for a step the library runs on the CPU, whose
    caller says so in a notice (core/host_ran.mojo). Waits."""
    var home = List[Float32](length=max(count, 1), fill=Float32(0.0))
    if count > 0:
        var ctx = sequence_ctx()
        var there = lent_words[DType.float32](ctx, address, count, True)
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=there)
        ctx.synchronize()
        _ = there^  # read by the copy: named after the wait
    return home^


@always_inline
def _marks_of(above: Bool, infinite: Bool, zero: Bool, signed: Bool) -> Int:
    if above:
        return LENT_NAN
    if zero:
        return 0
    return (LENT_INFINITE if infinite else 0) | (LENT_NEGATIVE if signed else LENT_POSITIVE)


@always_inline
def _mark[U: DType](w: Scalar[U]) -> Int:
    """The marks of one float word (U uint32: a float32's bits; uint64: a float64's), by integer tests: the comparisons
    `v != v`, `abs(v) == inf` and `v < 0` of the host's pass, a subnormal below zero counted as they count it."""
    comptime if U == DType.uint64:
        var size = w & Scalar[U](0x7FFFFFFFFFFFFFFF)
        return _marks_of(size > Scalar[U](0x7FF0000000000000), size == Scalar[U](0x7FF0000000000000),
                         size == Scalar[U](0), size != w)
    else:
        var size = w & Scalar[U](0x7FFFFFFF)
        return _marks_of(size > Scalar[U](0x7F800000), size == Scalar[U](0x7F800000), size == Scalar[U](0), size != w)


def lent_marks_kernel[U: DType](words: MutPointer[Scalar[U], MutAnyOrigin], flags: MutPointer[Int32, MutAnyOrigin],
                                count: Int64):
    """One thread a run of `_RUN` words: 1 stored in the flag of each mark a word of it has. The flags start at 0 and only
    1 is ever stored, so the threads' order does not matter."""
    var n = Int(count)
    var lo = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * _RUN
    var found = 0
    for i in range(lo, min(lo + _RUN, n)):
        found |= _mark[U](words.unsafe_load(i))
    if (found & LENT_NAN) != 0:
        flags.unsafe_store(0, Int32(1))
    if (found & LENT_INFINITE) != 0:
        flags.unsafe_store(1, Int32(1))
    if (found & LENT_NEGATIVE) != 0:
        flags.unsafe_store(2, Int32(1))
    if (found & LENT_POSITIVE) != 0:
        flags.unsafe_store(3, Int32(1))


def lent_marks[U: DType = DType.uint32](ctx: DeviceContext, address: Int, count: Int) raises -> Int:
    """The marks (LENT_*) of the `count` float words at device `address` (U uint32: float32; uint64: float64). Waits. Once
    per lent array whose admission has a rule on its values."""
    if count <= 0:
        return 0
    var flags = ctx.enqueue_create_buffer[DType.int32](4)
    ctx.enqueue_memset(flags, Int32(0))
    ctx.enqueue_function[lent_marks_kernel[U]](
        MutPointer[Scalar[U], MutAnyOrigin](unsafe_from_address=address), flags.unsafe_ptr(), Int64(count),
        grid_dim=(count + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
    var home = List[Int32](length=4, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flags)
    ctx.synchronize()
    _ = flags^  # written by the launch and read by the copy: named after the wait
    var found = 0
    if home[0] != 0:
        found |= LENT_NAN
    if home[1] != 0:
        found |= LENT_INFINITE
    if home[2] != 0:
        found |= LENT_NEGATIVE
    if home[3] != 0:
        found |= LENT_POSITIVE
    return found


def lent_slot_marks(x_word: Int, words: Int) raises -> Int:
    """`lent_marks` of the first `words` float32 words of the slot a hand-off word names (core/fold_x_word.mojo)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        return lent_marks(sequence_ctx(), Int(FOLD_X_STORE.get_or_create_ptr()[].ptr(fold_x_slot(x_word), words)), words)


struct LentSlots(Movable):
    """The lent arrays of one call as slots of the resident store (core/device_store.mojo `lend`), for the runs that read
    an input from a slot: the x_prep and metric programs and every fit that takes a hand-off X (core/fold_x_device.mojo).
    A slot is the lent words themselves: such a run copies it device to device as it copies any resident input. Every slot
    is freed when this value goes, which its holder names after the last run that reads one."""
    var ids: List[Int]

    def __init__(out self):
        self.ids = List[Int]()

    def slot(mut self, address: Int, words: Int) raises -> Int:
        """The slot of `words` 4-byte words lent at device `address`."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var id = FOLD_X_STORE.get_or_create_ptr()[].lend(sequence_ctx(), address, words)
            self.ids.append(id)
            return id

    def word(mut self, address: Int, words: Int, lent: Bool) raises -> Int:
        """The address word of an input for a run that takes a hand-off X: the lent array's slot, or the host address."""
        return fold_x_word(self.slot(address, words)) if lent and words > 0 else address

    def keep(self):
        """Named after the last run that reads a slot."""
        pass

    def __deinit__(deinit self):
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            for k in range(len(self.ids)):  # small-loop(the call's lent arrays: one to three)
                try:
                    FOLD_X_STORE.get_or_create_ptr()[].lent_back(sequence_ctx(), self.ids[k])
                except:
                    pass  # (a slot already freed: nothing of the caller's is touched)
