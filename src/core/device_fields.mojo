# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A FUNCTION ENTRY WHOSE ARRAYS LIE ON THE DEVICE (lane w890, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T2): what an entry that mints its RESULT from a core/fn_entry_kit.mojo `FnResult` does in one call that was lent an array
where it lies (the schema's "device_read"; core/device_write.mojo DEVICE_ARRAY_BIT in the array's dtype word).

  on_device_array   the lent test of an array the entry read from its request: the bit taken off its dtype
  device_view       the lent words as a buffer of the run's context: nothing is copied, and the lender owns them
  DeviceFields      the call's answers: `alloc` in the place of `FnResult.alloc`. For a call that was lent an array the
                    field's words are device memory (core/device_result.mojo `DeviceAnswer`), which the run's last launch
                    writes; else the call is `FnResult.alloc` itself. `give`, after the run's wait, moves the made fields
                    into the FnResult at the places they were asked for, so a RESULT's fields keep their order
  device_answer_end the end of a run that wrote an answer there: the publishing pass over its float words (a host answer's
                    runs over the downloaded field) and, last, the queue's one wait

A call that raises gives its device words back: `DeviceFields` owns them until `give` (`DeviceAnswer` drains the queue
that may still write them, then frees). An answer of no element is a host field, as every such field is.

CARE: once per array or answer of one call. A call given host arrays pays one bit test an array and one Bool test an
answer, and makes no list entry. The CPU library compiles the host arm only. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_nan_words import device_nan_words
from core.device_result import DeviceAnswer
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FnArray, FnResult, fn_item_bytes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.nan_canon import NAN_CANON_ON
from core.result_array import ResultArray
from core.session_context import sequence_ctx


@always_inline
def on_device_array(mut x: FnArray) -> Bool:
    """Whether `x` was lent where it lies on the device; its dtype is the plain one from here on."""
    if not on_device(x.dtype):
        return False
    x.dtype = x.dtype & ~DEVICE_ARRAY_BIT
    return True


def device_view[D: DType](ctx: DeviceContext, address: Int, count: Int) -> DeviceBuffer[D]:
    """`count` elements of device memory at `address`, which another owner keeps past the run."""
    return DeviceBuffer[D](ctx, MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=address), count, owning=False)


def device_answer_end(ctx: DeviceContext, address: Int, count: Int, dtype: Int, last: Bool = True) raises:
    """The end of a run whose answer is `count` elements of member dtype `dtype` at device `address` (module note)."""
    comptime if NAN_CANON_ON:
        if dtype == FN_F32:
            device_nan_words(ctx, address, count)
        elif dtype == FN_C64:
            device_nan_words(ctx, address, 2 * count)
        elif dtype == FN_F64:
            device_nan_words[DType.uint64](ctx, address, count)
        elif dtype == FN_C128:
            device_nan_words[DType.uint64](ctx, address, 2 * count)
    if last:
        ctx.synchronize()


def device_words_copy(ctx: DeviceContext, dst: Int, src: Int, count: Int, dtype: Int = FN_F32) raises:
    """`count` elements of member dtype `dtype` (each 4 bytes or more) from device `src` to device `dst`, an answer that
    is its input (the publishing pass over them); waits."""
    if count <= 0:
        return
    var words = count * fn_item_bytes(dtype) // 4
    var to = device_view[DType.float32](ctx, dst, words)
    var source = device_view[DType.float32](ctx, src, words)
    ctx.enqueue_copy(dst_buf=to, src_buf=source)
    device_answer_end(ctx, dst, count, dtype)
    _ = to^  # views, read by the copy above
    _ = source^


struct DeviceFields(Movable):
    """The fields of one call's RESULT that are made in device memory (module note)."""
    var lent: Bool
    var answers: List[DeviceAnswer]
    var names: List[String]
    var dtypes: List[Int]
    var shapes: List[List[Int]]
    var places: List[Int]
    #: words a run writes and reads again before it ends (`room`)
    var rooms: List[DeviceBuffer[DType.float32]]

    def __init__(out self, lent: Bool):
        self.lent = lent
        self.answers = List[DeviceAnswer]()
        self.names = List[String]()
        self.dtypes = List[Int]()
        self.shapes = List[List[Int]]()
        self.places = List[Int]()
        self.rooms = List[DeviceBuffer[DType.float32]]()

    def alloc(mut self, mut fields: FnResult, which: Int, shape: List[Int]) raises -> Int:
        """`FnResult.alloc` of field `which`: its first element's address, in device memory when the call was lent an
        array (module note)."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if self.lent:
                var count = 1
                for d in range(len(shape)):  # small-loop(the field's axes: at most 8)
                    count *= shape[d]
                if count > 0:
                    return self._alloc(fields, which, shape, count)
        return fields.alloc(which, shape)

    def _alloc(mut self, mut fields: FnResult, which: Int, shape: List[Int], count: Int) raises -> Int:
        if which < 0 or which >= len(fields.names) or fields.taken[which]:
            raise Error("RuntimeError: mojolearn core: a function entry allocates output " + String(which)
                + " of its RESULT twice, or none")
        var item = fn_item_bytes(fields.dtypes[which])
        if item == 0:
            raise Error("RuntimeError: mojolearn core: output '" + fields.names[which] + "' has dtype code "
                + String(fields.dtypes[which]))
        fields.taken[which] = True
        return self.make(fields.names[which].copy(), fields.dtypes[which], shape, count * item, len(fields.fields))

    def make(mut self, var name: String, dtype: Int, shape: List[Int], bytes: Int, before: Int) raises -> Int:
        """A field of `bytes` >= 1 bytes of device memory, after the `before` host fields the RESULT has so far: its first
        element's address."""
        # (whole 32-bit words: what a session's executor and the publishing pass read)
        var made = DeviceAnswer(sequence_ctx(), (bytes + 3) // 4 * 4)
        var address = made.address
        self.names.append(name^)
        self.dtypes.append(dtype)
        self.shapes.append(shape.copy())
        self.places.append(before + len(self.answers))
        self.answers.append(made^)
        return address

    def room(mut self, words: Int, zeros: Bool = False) raises -> Int:
        """`words` float32 words on the device for the run's own use, alive as long as this value; `zeros`: cleared."""
        var made = sequence_ctx().enqueue_create_buffer[DType.float32](max(words, 1))
        if zeros:
            made.enqueue_fill(Float32(0))
        var address = Int(made.unsafe_ptr())
        self.rooms.append(made^)
        return address

    def give(mut self, mut fields: FnResult):
        """The made fields moved into `fields`, each at its place. After the run's wait; nothing for a call that made none
        (one length test)."""
        self.give_into(fields.fields)

    def give_into(mut self, mut fields: List[ResultArray]):
        """`give` for an entry that appends its host fields to a list of its own."""
        for k in range(len(self.answers)):  # small-loop(the call's device answers: a handful)
            fields.insert(self.places[k], self.answers[k].field(self.names[k].copy(), self.dtypes[k], self.shapes[k]))
        self.answers.clear()
        self.rooms.clear()
