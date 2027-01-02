# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALLER'S OWN DEVICE ARRAYS AT THE C ENTRIES (lane w1452). A framework's CUDA / ROCm tensor reaches an entry as its DLPack
tensor, which the entry describes once as the core's device record (core/dlpack_in.mojo). This module is what the entry then does
with the record, for X, y, the weights and an array block's entries alike:

  caller_there     the test of an argument: such a record, and none a Session lent (its record carries DEVICE_ARRAY_OWN).
  caller_check     its device is this library's, or the call is refused in words before anything is copied.
  caller_lendable  it holds elements of a type the reader takes there, in C order.
  caller_lend      the record as a Session lends it: the same 22 words, the library's own mark in the dtype word. From there
                   the call is the one a Session's node makes: no second path.
  CallerHomes      an array the operation reads on the host, brought home ONCE and COUNTED (RUC_HANDOFF, as a Session's own
                   download is), in its own element type, and described as any host array is. Nothing is rounded.

Before, an estimator refused every such tensor, and each adapter had its framework copy it to the host instead.
COST: a call given no device tensor meets `caller_there`'s compares, once a call. STATE: none; a home lives as long as its
owner, which the entry names after the call that read it."""
from max.gpu.host import DeviceBuffer
from core.admission_array import ADMIT_STRIDED_WORDS, admission_item_bytes
from core.checked_size import checked_mul
from core.device_array_rule import (
    DEVICE_ARRAY_OWN, DEVICE_LEND_EXTENTS, DEVICE_LEND_KEEPS, device_array_check, device_array_served, device_lend_word,
)
from core.device_write import DEVICE_ARRAY_BIT
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.resident_upload_count import handoff_crossing_note
from core.session_context import sequence_ctx

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _STRIDES = DEVICE_LEND_EXTENTS + 8  # (a record's byte strides, behind its eight extents)


@always_inline
def caller_there(data: Int, word: Int) -> Bool:
    """Whether the argument at `data` with dtype word `word` is the record of a caller's device tensor (module note)."""
    return data != 0 and word >= 0 and (word & (DEVICE_ARRAY_BIT | DEVICE_ARRAY_OWN)) == DEVICE_ARRAY_BIT


@always_inline
def _word(record: Int, k: Int) -> Int:
    return Int(_I64P(unsafe_from_address=record)[unsafe_offset=k])


def caller_rank(record: Int) -> Int:
    return _word(record, 2)


def caller_rows(record: Int) -> Int:
    """The first extent; 1 for a number."""
    return _word(record, DEVICE_LEND_EXTENTS) if _word(record, 2) > 0 else 1


def caller_cols(record: Int) -> Int:
    """The product of the extents behind the first; 1 for a vector or a number."""
    var wide = 1
    for axis in range(1, _word(record, 2)):  # small-loop(the tensor's axes: at most 8)
        wide *= _word(record, DEVICE_LEND_EXTENTS + axis)
    return wide


def caller_check(what: String, record: Int) raises:
    """Refuse in words a tensor this library cannot read: another vendor's, another ordinal's, any in the CPU library."""
    device_array_check(what, _word(record, 3), _word(record, 4))


def caller_ours(record: Int) -> Bool:
    """`caller_check` as a question."""
    try:
        caller_check(String(""), record)
        return True
    except:
        return False


def caller_lendable(record: Int, dtypes: Int) -> Bool:
    """Whether the tensor may be lent to a reader of the element types `dtypes` (a bit 1 << MEMBER_* each)."""
    var code = _word(record, 1)
    if dtypes == 0 or ((dtypes >> code) & 1) == 0 or caller_rows(record) * caller_cols(record) < 1:
        return False
    return device_array_served(record, admission_item_bytes(code), False)


def caller_lend(record: Int, keeps: Bool) -> Int:
    """The dtype word of the tensor lent as a Session lends its own; `keeps`: the call's answer stays on the device. The
    record is the call's own description of the tensor (core/dlpack_in.mojo), never the caller's memory."""
    if keeps:
        _I64P(unsafe_from_address=record)[unsafe_offset=5] = Int64(_word(record, 5) | DEVICE_LEND_KEEPS)
    return device_lend_word(_word(record, 1))


struct CallerHomes(Movable):
    """The caller's tensors that one call read on the host: their words, and the descriptors the call's readers take."""
    var words: List[List[UInt64]]
    var described: List[List[Int64]]

    def __init__(out self):
        self.words = List[List[UInt64]]()
        self.described = List[List[Int64]]()

    def kept(self) -> Int:
        """Named after the call that read them."""
        return len(self.words) + len(self.described)

    def home(mut self, record: Int) raises -> Int:
        """The tensor of `record` in host memory: the address of its `mojolearn_strided` descriptor, whose dtype word is
        MOJOLEARN_LAYOUT_STRIDED. One download of the bytes the tensor spans, its strides kept (a tensor in C order spans
        its own elements alone), and one wait. The caller has passed `caller_check`."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was given an array on a device")
        else:
            var rank = _word(record, 2)
            var low = 0  # the first and one past the last byte the elements take, from the first element's
            var high = admission_item_bytes(_word(record, 1))
            var empty = False
            var desc = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
            desc[1] = Int64(_word(record, 1))
            desc[2] = Int64(rank)
            for axis in range(rank):  # small-loop(the tensor's axes: at most 8)
                var extent = _word(record, DEVICE_LEND_EXTENTS + axis)
                var step = _word(record, _STRIDES + axis)
                desc[DEVICE_LEND_EXTENTS + axis] = Int64(extent)
                desc[_STRIDES + axis] = Int64(step)
                if extent == 0:
                    empty = True
                elif step < 0:
                    low -= checked_mul(extent - 1, -step, "a DLPack tensor's byte count")
                else:
                    high += checked_mul(extent - 1, step, "a DLPack tensor's byte count")
            var span = 0 if empty else high - low
            var held = List[UInt64](unsafe_uninit_length=max((span + 7) // 8, 1))
            var at = Int(held.unsafe_ptr())
            desc[0] = Int64(at - low)
            if span > 0:
                handoff_crossing_note()
                var ctx = sequence_ctx()
                var there = DeviceBuffer[DType.uint8](
                    ctx, MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=_word(record, 0) + low), span, owning=False)
                ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=at), src_buf=there)
                ctx.synchronize()
                _ = there^  # a view, read by the copy: named after the wait
            var address = Int(desc.unsafe_ptr())
            self.words.append(held^)  # (a list's elements do not move with the list)
            self.described.append(desc^)
            return address
