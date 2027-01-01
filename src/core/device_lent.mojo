# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FUNCTION'S ARRAYS THAT STAY ON THE DEVICE, THE FAMILIES' SHARED STEPS (lane w891, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2, the recipe's steps 1, 4 and 5): what the device run of an entry does with
an input its schema marks "device_read" and a caller lent where it lies (core/device_write.mojo `on_device`), and with the
answer of such a call. The family's context is the session's (core/session_queue.mojo), so nothing here chooses one.

THE ONE LENDING MECHANISM (lane w898, 2026-12-25: the integration of lanes w889, w890 and w891, which had each written
these steps; requirements 1 and 7 of the plan). With core/session_queue.mojo (which queue) this module is all of it:
every family that reads a lent array takes its view, its answers and its publishing pass from here. Folded in, and their
own files or bodies deleted: core/device_fields.mojo (lane w890: `on_device_array`, `device_view`, `device_answer_end`,
`device_words_copy`, `DeviceFields`) and, of core/lent_operand.mojo (lane w889), `_lent_view` and `DeviceAnswers`. What that
file keeps is the special functions' own reading of an operand in another WIDTH, over this module's view.

  on_device_array  the lent test of an array an entry read from its request: the device bit taken off its dtype.
  device_view    `count` elements of device memory another owner keeps: the ONE view (nothing copied, nothing owned).
  lent_words     an input on the device: the lent words themselves (the view), else the one upload.
  answer_words   what the run's last launch writes: the answer's own device words, else a buffer to download.
  publish_words  the publishing pass over a float answer that stays (core/nan_canon.mojo's one NaN word), enqueued.
  answer_land    the run's end for one answer, enqueued: `publish_words`, else its one download. The caller waits once
                 after it. `device_answer_end` is `publish_words` and that wait, for a run that ends there.
  LentAnswers    the answers of a call over a lent array, ONE owner of their device words (core/device_result.mojo
                 `DeviceAnswer`) until the RESULT takes them, in the three forms the entries have:
                   `alloc(fields, which, shape)` in the place of `FnResult.alloc`, then `give(fields)`;
                   `make(name, dtype, shape, bytes, before)` for an entry that builds its field list by hand, then
                   `give_into(list)`;
                   `alloc(nbytes)` then `field(k, name, dtype, shape)` for an entry that names its fields at the end.
                 `room` is device words of the run's own. A call that raises before the hand-over frees them.
  LentSlots      lent arrays as slots of the one resident store, for the runs that read an input from a slot (the x_prep
                 and metric programs, and every fit that takes a hand-off X).
  lent_marks     what an admission's pass over a host array finds (a NaN, an infinity, a number below or above zero; with
                 UNIT, 0, 1, another number, one outside the open unit interval), of an array lent on the device: one
                 launch, one word read back with its wait. No word of the array crosses.
  handed_words   the same three steps for a run whose request gives each array by ONE address word, a host address or the
  handed_answer  hand-off word of a slot (`LentSlots.word`, core/fold_x_word.mojo; core/lent_call.mojo makes both): the view
  handed_land    of the slot's words, or the upload, the new buffer and the download the run always made. One compare an
                 array. An answer's words are published by the call that made them (core/lent_call.mojo `end`).
                 (Lane w923a: core/lent_io.mojo, a second body of these steps, is deleted.)
  lent_home      a lent array brought to the host, for a step the library runs on the CPU: counted, so a session's record says
                 it. An entry never downloads a lent array another way (`lent_home_counted` where it lies in a family's slot).
  words_home     its body, not counted: a run's own words, or the few it decides by.

ON METAL a kernel reads a buffer only through a pointer argument of its launch, on the context that made it. Every view
here is a `DeviceBuffer` over the lent words on the session's one context, passed as that argument; no kernel receives a hand-off
word or an address in an integer. What is read is the word order the owner wrote: a view at a multiple of its element size.

A view never outlives the call: the caller's session, or the caller, owns the lent words until the call returns, and an
answer's words belong to its owner. CARE: every step once per array of a call; a host array pays one Bool test at its
upload and one at its answer, and makes no list entry. The session's context is asked once per call that answers on the
device, at its first answer. A CPU library compiles none of the launches (its entries' `comptime if DEVICE`). No state."""
from std.sys.info import size_of
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_nan_words import device_nan_words
from core.device_result import DeviceAnswer
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_F32, FnArray, FnResult, fn_item_bytes
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot, fold_x_word
from core.member_dtypes import MEMBER_C64, MEMBER_C128, MEMBER_F32, MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.nan_canon import NAN_CANON_ON
from core.resident_upload_count import handoff_crossing_note
from core.result_array import ResultArray
from core.session_context import sequence_ctx

#: what `lent_marks` answers, OR-ed
comptime LENT_NAN = 1
comptime LENT_INFINITE = 2
comptime LENT_NEGATIVE = 4
comptime LENT_POSITIVE = 8
#: what `lent_marks[.., True]` answers, OR-ed: a word that is neither 0 nor 1; a 0; a 1; a word not strictly inside (0, 1)
comptime LENT_NOT_BINARY = 1
comptime LENT_ZERO = 2
comptime LENT_ONE = 4
comptime LENT_OUTSIDE_UNIT = 8

comptime _TPB = 256
#: words a thread of `lent_marks_kernel` reads: a run long enough that the launch has few threads, short enough that a
#: small array still spreads over the device
comptime _RUN = 64


@always_inline
def on_device_array(mut x: FnArray) -> Bool:
    """Whether `x` was lent where it lies on the device; its dtype is the plain one from here on."""
    if not on_device(x.dtype):
        return False
    x.dtype = x.dtype & ~DEVICE_ARRAY_BIT
    return True


def device_view[D: DType](ctx: DeviceContext, address: Int, count: Int) -> DeviceBuffer[D]:
    """`count` elements of device memory at `address`, which another owner keeps past the run: THE view of a lent array
    and of an answer's own device words (module note)."""
    return DeviceBuffer[D](ctx, MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address), count, owning=False)


def lent_words[D: DType](ctx: DeviceContext, address: Int, count: Int, lent: Bool) raises -> DeviceBuffer[D]:
    """`count` words of an input on `ctx`'s device (module note); one word, never read, where there are none."""
    if lent and count > 0:
        return device_view[D](ctx, address, count)
    var words = ctx.enqueue_create_buffer[D](max(count, 1))
    if count > 0 and address != 0:
        ctx.enqueue_copy(dst_buf=words, src_ptr=MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address))
    return words^


def answer_words[D: DType](ctx: DeviceContext, address: Int, count: Int, there: Bool) raises -> DeviceBuffer[D]:
    """The buffer the last launch of an answer of `count` words writes (`there`: `address` is the answer's device
    memory)."""
    if there and count > 0:
        return device_view[D](ctx, address, count)
    return ctx.enqueue_create_buffer[D](max(count, 1))


def publish_words(ctx: DeviceContext, address: Int, count: Int, dtype: Int) raises:
    """The publishing pass, enqueued, over an answer of `count` elements of MEMBER dtype `dtype` that stays at device
    `address`; nothing for a dtype that holds no NaN, and in a library that publishes none. A CPU library, which is lent
    nothing on a device, compiles none of it (lane w930: an identical CPU library publishes too, and every host entry that
    ends an answer through `answer_land`, `device_answer_end` or this function would have instantiated the pass's
    kernel with no GPU target)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library, whoever calls this)
        comptime if NAN_CANON_ON:
            if dtype == MEMBER_F32:
                device_nan_words(ctx, address, count)
            elif dtype == MEMBER_C64:
                device_nan_words(ctx, address, 2 * count)
            elif dtype == MEMBER_F64:
                device_nan_words[DType.uint64](ctx, address, count)
            elif dtype == MEMBER_C128:
                device_nan_words[DType.uint64](ctx, address, 2 * count)


def device_answer_end(ctx: DeviceContext, address: Int, count: Int, dtype: Int, last: Bool = True) raises:
    """The end of a run whose answer is `count` elements of member dtype `dtype` at device `address`: the publishing pass
    (`publish_words`, the one body) and, `last`, the queue's one wait."""
    publish_words(ctx, address, count, dtype)
    if last:
        ctx.synchronize()


def device_words_copy(ctx: DeviceContext, dst: Int, src: Int, count: Int, dtype: Int = FN_F32, last: Bool = True) raises:
    """`count` elements of member dtype `dtype` (each 4 bytes or more) from device `src` to device `dst`, an answer that
    is its input (the publishing pass over them); waits, unless another copy follows (`last` False: both owners keep their
    words until the last one's wait)."""
    if count <= 0:
        return
    var words = count * fn_item_bytes(dtype) // 4
    var to = device_view[DType.float32](ctx, dst, words)
    var source = device_view[DType.float32](ctx, src, words)
    ctx.enqueue_copy(dst_buf=to, src_buf=source)
    device_answer_end(ctx, dst, count, dtype, last)
    _ = to^  # views, read by the copy above
    _ = source^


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


@always_inline
def is_lent_word(word: Int) -> Bool:
    """Whether an address word is a hand-off word (core/fold_x_word.mojo): a host address is never negative."""
    return word < 0


def lent_address(word: Int, words: Int) raises -> Int:
    """The device address of the first `words` 4-byte words of the slot hand-off word `word` names."""
    return Int(FOLD_X_STORE.get_or_create_ptr()[].ptr(fold_x_slot(word), words))


def handed_words[D: DType](ctx: DeviceContext, word: Int, count: Int) raises -> DeviceBuffer[D]:
    """`lent_words` of an input a request gives by address word (module note). The upload of host words is enqueued: they
    stay as they are until the run's wait."""
    if is_lent_word(word) and count > 0:  # (a run may read none of a lent array: one word of its own, never read)
        return device_view[D](ctx, lent_address(word, count * size_of[Scalar[D]]() // 4), count)
    return lent_words[D](ctx, word, count, False)


def handed_answer[D: DType](ctx: DeviceContext, word: Int, count: Int) raises -> DeviceBuffer[D]:
    """`answer_words` of an answer a request places by address word: its own device words, or a buffer to download. Its
    words are not cleared."""
    if is_lent_word(word) and count > 0:
        return device_view[D](ctx, lent_address(word, count * size_of[Scalar[D]]() // 4), count)
    return answer_words[D](ctx, word, count, False)


def handed_land[D: DType, ELSEWHERE: Bool = False](ctx: DeviceContext, words: DeviceBuffer[D], word: Int,
                                                   count: Int) raises:
    """The end of an answer of `count` elements placed by address word, enqueued (the caller waits, then names `words`,
    which holds exactly `count` elements where there are any): the one download, or nothing where `handed_answer` had the
    run write it where it stays. ELSEWHERE: the run wrote it in storage of its own, so one that stays is copied there."""
    if count <= 0:
        return
    if is_lent_word(word):
        comptime if ELSEWHERE:
            var there = handed_answer[D](ctx, word, count)
            ctx.enqueue_copy(dst_buf=there, src_buf=words)
            _ = there^  # a view: the slot's owner keeps the words past the run
        return
    answer_land[D](ctx, words, word, count, False, 0)


struct _LentField(Movable):
    """What `LentAnswers.give_into` hands over with one answer: its place among the RESULT's fields, its dtype, name and
    shape."""
    var at: Int
    var dtype: Int
    var name: String
    var shape: List[Int]

    def __init__(out self, at: Int, dtype: Int, var name: String, shape: List[Int]):
        self.at = at
        self.dtype = dtype
        self.name = name^
        self.shape = shape.copy()

    def named(mut self) -> String:
        """The name, moved out (AGENTS.md part 6: an owned field is transferred by a swap with an empty value)."""
        var name = String("")
        swap(name, self.name)
        return name^


struct LentAnswers(Movable):
    """The device answers of one entry call (module note): the one owner of their words until the RESULT takes them.
    `there` False (no array lent): `alloc` of a field is `FnResult.alloc` itself and nothing is held. Made empty: nothing is
    asked or allocated before the first answer, which the CPU library, lent nothing on a device, never reaches. One value
    holds answers of ONE form: fields (`alloc(fields, ..)` / `make`, handed over by `give` / `give_into`), or bytes
    (`alloc(nbytes)`, handed over by `field`)."""
    var there: Bool
    var made: List[DeviceAnswer]
    #: by answer of the fields form: what `give_into` hands over with it
    var kept: List[_LentField]
    #: words a run writes and reads again before it ends (`room`)
    var rooms: List[DeviceBuffer[DType.float32]]
    #: the session's context, asked at the first answer or room of the call
    var _ctx: Optional[DeviceContext]

    def __init__(out self, there: Bool):
        self.there = there
        self.made = List[DeviceAnswer]()
        self.kept = List[_LentField]()
        self.rooms = List[DeviceBuffer[DType.float32]]()
        self._ctx = Optional[DeviceContext]()

    def _queue(mut self) raises -> DeviceContext:
        """The session's context: once per call that answers on the device."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
        else:
            if not self._ctx:
                self._ctx = sequence_ctx()
            return self._ctx.value().copy()

    def _own(mut self, var name: String, dtype: Int, shape: List[Int], bytes: Int, place: Int) raises -> Int:
        """One more answer of `bytes` bytes, in whole 64-bit words (what the publishing pass of a float64 reads, and a
        multiple of the 32-bit words a session's executor reads): its device address."""
        var made = DeviceAnswer(self._queue(), (bytes + 7) // 8 * 8)
        var address = made.address
        self.kept.append(_LentField(place, dtype, name^, shape))
        self.made.append(made^)
        return address

    def alloc(mut self, mut fields: FnResult, which: Int, shape: List[Int]) raises -> Int:
        """`fields.alloc(which, shape)`, or the address of the field's device words on the session's queue. An answer of no
        element is a host field: it has no word to keep, and no launch writes it. A call that was lent nothing pays the one
        test of `there` (lane w898: the count was multiplied out before it)."""
        if not self.there:
            return fields.alloc(which, shape)
        var count = 1
        for k in range(len(shape)):  # small-loop(the field's axes: at most 8)
            count *= shape[k]
        if count == 0:
            return fields.alloc(which, shape)
        if which < 0 or which >= len(fields.names) or fields.taken[which]:
            raise Error("RuntimeError: mojolearn core: a function entry allocates output " + String(which)
                + " of its RESULT twice, or none")
        var item = fn_item_bytes(fields.dtypes[which])
        if item == 0:
            raise Error("RuntimeError: mojolearn core: output '" + fields.names[which] + "' has dtype code "
                + String(fields.dtypes[which]))
        fields.taken[which] = True
        # the field's place among the RESULT's: where a host field allocated now would stand
        return self._own(fields.names[which].copy(), fields.dtypes[which], shape, count * item,
                         len(fields.fields) + len(self.made))

    def make(mut self, var name: String, dtype: Int, shape: List[Int], bytes: Int, before: Int) raises -> Int:
        """A field of `bytes` >= 1 bytes of device memory, after the `before` host fields the RESULT has so far, for an
        entry that builds its field list by hand (`give_into`): its first element's address."""
        return self._own(name^, dtype, shape, bytes, before + len(self.made))

    def alloc(mut self, nbytes: Int) raises -> Int:
        """One more answer of `nbytes`, in whole 64-bit words, named when it is handed over (`field`): its device
        address."""
        var made = DeviceAnswer(self._queue(), (nbytes + 7) // 8 * 8)
        var address = made.address
        self.made.append(made^)
        return address

    def field(mut self, k: Int, var name: String, dtype: Int, shape: List[Int]) -> ResultArray:
        """Answer k (in the order of `alloc(nbytes)`) as the RESULT field that owns its words from here on. The queue has
        drained and the words are published (core/device_write.mojo `land_words`)."""
        return self.made[k].field(name^, dtype, shape)

    def release(mut self):
        """The words freed now, for a run that only passed them on: its queue has drained."""
        for k in range(len(self.made)):  # small-loop(the call's answers)
            self.made[k].release()

    def room(mut self, words: Int, zeros: Bool = False) raises -> Int:
        """`words` float32 words on the device for the run's own use, alive as long as this value; `zeros`: cleared."""
        var made = self._queue().enqueue_create_buffer[DType.float32](max(words, 1))
        if zeros:
            made.enqueue_fill(Float32(0))
        var address = Int(made.unsafe_ptr())
        self.rooms.append(made^)
        return address

    def give(mut self, mut fields: FnResult):
        """Every answer made here handed to `fields`, which own the words from here on. The run has published the words
        (`answer_land`) and waited. Nothing for a call that made none (one length test)."""
        self.give_into(fields.fields)

    def give_into(mut self, mut fields: List[ResultArray]):
        """`give` for an entry that appends its host fields to a list of its own. An answer's name is moved, not copied."""
        for k in range(len(self.kept)):  # small-loop(the call's device answers: a handful)
            var field = self.made[k].field(self.kept[k].named(), self.kept[k].dtype, self.kept[k].shape)
            fields.insert(min(self.kept[k].at, len(fields)), field^)
        self.made.clear()
        self.kept.clear()
        self.rooms.clear()


def lent_home[D: DType = DType.float32](address: Int, count: Int) raises -> List[Scalar[D]]:
    """The `count` elements lent at device `address`, brought to the host: for a step the library runs on the CPU, whose
    caller says so in a notice (core/host_ran.mojo), or for the words of a refusal. Waits. COUNTED (lane w928): a session's
    record adds it to the call's downloads (`lent_home_counted`), so a test that states zero transfers sees it."""
    if count > 0:
        lent_home_counted()
    return words_home[D](address, count)


@always_inline
def lent_home_counted() raises:
    """One lent array brought to the host inside an entry: a crossing of the one counter every build keeps
    (core/resident_upload_count.mojo RUC_HANDOFF, which a member's own fallback, `member_handoff_read`, notes too). A
    session reads it around the call (autograd/ops_api.mojo `handoff_crossings`). One slot lookup and one atomic add, beside
    a download: never on a call that was lent nothing."""
    handoff_crossing_note()


def words_home[D: DType = DType.float32](address: Int, count: Int) raises -> List[Scalar[D]]:
    """The one body of `lent_home`, not counted: for words of the run's own, or the few of a lent array it decides by (as
    `lent_marks`' word). Waits. A record says nothing of them, so the callers are named here: the times and orders by which a
    step of integrate's solvers is decided (optimize/ode_solver_entry.mojo, ode_class_entry.mojo, dense_fn_run.mojo), odr's
    parameters and the numbers at the end of its work (odr/admit.mojo), the path of a lasso its one own element
    (x_linear/linear_fn_entry.mojo), and an answer's own words copied to a host array the caller gave
    (x_neighbors/graph_fn_entry.mojo, geostat/host_entry.mojo). An array of the data's size is `lent_home`'s."""
    var home = List[Scalar[D]](length=max(count, 1), fill=Scalar[D](0))
    if count > 0:
        var ctx = sequence_ctx()
        var there = lent_words[D](ctx, address, count, True)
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


@always_inline
def _unit_mark[U: DType](w: Scalar[U]) -> Int:
    """The UNIT marks of one finite float word, by integer tests. A word below zero has the sign bit, so as an integer it is
    above the word of 1."""
    comptime SIZE = (UInt64(0x7FFFFFFFFFFFFFFF) if U == DType.uint64 else UInt64(0x7FFFFFFF)).cast[U]()
    comptime ONE = (UInt64(0x3FF0000000000000) if U == DType.uint64 else UInt64(0x3F800000)).cast[U]()
    if (w & SIZE) == Scalar[U](0):
        return LENT_ZERO | LENT_OUTSIDE_UNIT
    if w == ONE:
        return LENT_ONE | LENT_OUTSIDE_UNIT
    return LENT_NOT_BINARY | (LENT_OUTSIDE_UNIT if w > ONE else 0)


def lent_marks_kernel[U: DType, UNIT: Bool = False](
    words: MutPointer[Scalar[U], MutAnyOrigin], flags: MutPointer[Int32, MutAnyOrigin], count: Int64,
):
    """One thread a run of `_RUN` words: 1 stored in the flag of each mark a word of it has (mark 1 << k in flag k). The
    flags start at 0 and only 1 is ever stored, so the threads' order does not matter."""
    var n = Int(count)
    var lo = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * _RUN
    var found = 0
    for i in range(lo, min(lo + _RUN, n)):
        comptime if UNIT:
            found |= _unit_mark[U](words.unsafe_load(i))
        else:
            found |= _mark[U](words.unsafe_load(i))
    if (found & 1) != 0:
        flags.unsafe_store(0, Int32(1))
    if (found & 2) != 0:
        flags.unsafe_store(1, Int32(1))
    if (found & 4) != 0:
        flags.unsafe_store(2, Int32(1))
    if (found & 8) != 0:
        flags.unsafe_store(3, Int32(1))


def lent_marks[U: DType = DType.uint32, UNIT: Bool = False](ctx: DeviceContext, address: Int, count: Int) raises -> Int:
    """The marks (LENT_*; with UNIT, of finite words, LENT_NOT_BINARY and the three after it) of the `count` float words at
    device `address` (U uint32: float32; uint64: float64). Waits. Once per lent array whose admission has a rule on its
    values."""
    if count <= 0:
        return 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library, whoever calls this)
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var flags = ctx.enqueue_create_buffer[DType.int32](4)
        ctx.enqueue_memset(flags, Int32(0))
        ctx.enqueue_function[lent_marks_kernel[U, UNIT]](
            MutPointer[Scalar[U], MutAnyOrigin](unsafe_from_address=address), flags.unsafe_ptr(), Int64(count),
            grid_dim=(count + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
        var home = List[Int32](length=4, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flags)
        ctx.synchronize()
        _ = flags^  # written by the launch and read by the copy: named after the wait
        var found = 0
        for k in range(4):  # small-loop(the four flags)
            if home[k] != 0:
                found |= 1 << k
        return found


def lent_slot_marks[U: DType = DType.uint32, UNIT: Bool = False](x_word: Int, count: Int) raises -> Int:
    """`lent_marks` of the first `count` float words of the slot a hand-off word names (core/fold_x_word.mojo)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        return lent_marks[U, UNIT](sequence_ctx(), lent_address(x_word, count * size_of[Scalar[U]]() // 4), count)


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
            if len(self.ids) > 0:
                # (lane w1351: the store and the session's context are found once for the call's slots; each slot
                # fetched both again, two named-slot reads a slot. Neither changes while the slots are handed back)
                try:
                    var store = FOLD_X_STORE.get_or_create_ptr()
                    var ctx = sequence_ctx()
                    for k in range(len(self.ids)):  # small-loop(the call's lent arrays: one to three)
                        try:
                            store[].lent_back(ctx, self.ids[k])
                        except:
                            pass  # (a slot already freed: nothing of the caller's is touched)
                except:
                    pass  # (no store or no context: no slot could be handed back before either)
