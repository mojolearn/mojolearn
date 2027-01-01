# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An answer that stays on the device: the words a RESULT owns, the labels read off codes or scores, a float32 answer
widened."""
from core.device_route import DeviceRoute
from core.io.door_numbers import DOOR_LABELLED, DOOR_WIDENED
from core.io.io_core import MemberHandoff
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import member_dtype_bytes
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.result_array import ResultArray, result_device_field
from core.store_entry_table import xp_store_ref
from core.xp_dev_answer import XP_DEV_ANSWER, XP_DEV_ANSWERED
from core.xp_dev_codes import XP_DEV_LABELS
from core.xp_dev_door import XP_DEV_DOOR
from core.xp_dev_placed import XP_DEV_WIDENED


struct MemberAnswer(Movable):
    """AN ANSWER THAT STAYS ON THE DEVICE (lane w1132): the words of a member's answer to a caller that keeps answers
    where its input lies (a Session's estimator node), as the hand-off dst the member writes (`view`: float32 rows, or int32
    codes) and then as the RESULT's device field (`field`), whose words the RESULT owns. The slot stands over those words
    themselves (XP_DEV_ANSWER), so nothing is copied between the two. `dtype`: the field's elements; a slot of eight-byte
    ones is written by `labels_of` alone. An operation that raises before `field` leaves both to this
    value's end, which frees them (XP_DEV_ANSWERED with the owner). Two store calls and one wait an answer, in the place of
    a host buffer, a download and the next node's upload."""
    var slot: MemberHandoff
    var made: List[Int64]        # the words' device address, their owner, its free word, DLPack's device type

    def __init__(out self, route: DeviceRoute, rows: Int, cols: Int, dtype: Int = MEMBER_F32) raises:
        self.made = List[Int64](length=4, fill=Int64(0))
        # The slot is filled as a local and moved in once: assigning `self.slot.store` in place destroys a field
        # out of the middle of `self` (the compiler refuses it; box run cpc1-0001, 2026-12-30).
        var slot = MemberHandoff()
        slot.store = xp_store_ref(route.mode, route.vendor)
        slot.rows = rows
        slot.cols = cols
        slot.dtype = dtype
        var at: List[Int] = [Int(self.made.unsafe_ptr())]
        slot.slot = xp_transport_call(slot.store, XP_DEV_ANSWER, at, [rows * cols * member_dtype_bytes(dtype) // 4])
        self.slot = slot^
        handoff_slot_note()

    def view(self) -> MemberMatrix:
        return self.slot.view()

    def labels_of(self, src: MemberHandoff, scores: Bool, table: List[Int32], classes: Int) raises -> Bool:
        """The answer's labels, made on the device (XP_DEV_LABELS; lane w1132b) of the slot `src`: the int32 class codes a
        member left there, or (`scores`) the float32 rows whose class each row names. `table`: the `classes` labels of each
        column, the answer's elements as int32 words. No row comes home. False: a code of no class. One launch, one wait."""
        var at: List[Int] = [Int(table.unsafe_ptr())]
        var said = xp_transport_call(self.slot.store, XP_DEV_LABELS, at,
                                     [src.slot, self.slot.rows, self.slot.cols, src.cols if scores else 0, classes,
                                      member_dtype_bytes(self.slot.dtype) // 4, self.slot.slot])
        _ = len(table)  # read through its address above
        return said == 0

    def copied_of(self, src: MemberMatrix) raises:
        """The answer's words, those of the hand-off view `src` of its dtype, copied on the device as integers (XP_DEV_LABELS
        with no table; lane w1132c). One launch, one wait."""
        var at: List[Int] = [0]
        _ = xp_transport_call(self.slot.store, XP_DEV_LABELS, at,
                              [src.data, self.slot.rows * self.slot.cols * (member_dtype_bytes(self.slot.dtype) // 4), 1, 0, 0,
                               1, self.slot.slot])

    def widened_of(self, src: MemberHandoff) raises:
        """The answer's float64 elements, the float32 words of the slot `src` widened exactly on the device (XP_DEV_WIDENED;
        lane w1132b). One launch, one wait."""
        _ = xp_transport_call(self.slot.store, XP_DEV_WIDENED, List[Int](),
                              [src.slot, self.slot.rows * self.slot.cols, self.slot.slot])

    def field(mut self, var name: String, shape: List[Int]) raises -> ResultArray:
        """The answer as the RESULT field `name` of `shape`: its NaN words published where they lie, the queue drained, the
        slot given back, and the words the RESULT's from here."""
        var slot = self.slot.slot
        _ = xp_transport_call(self.slot.store, XP_DEV_ANSWERED, List[Int](),
                              [slot, Int(self.made[0]), self.slot.rows * self.slot.cols, 0, self.slot.dtype])
        self.slot.slot = -1
        return result_device_field(name^, self.slot.dtype, shape, Int(self.made[0]), Int(self.made[3]), 0, Int(self.made[1]),
                                   Int(self.made[2]))

    def __deinit__(deinit self):
        if self.slot.slot >= 0:
            try:
                _ = xp_transport_call(self.slot.store, XP_DEV_ANSWERED, List[Int](),
                                      [self.slot.slot, Int(self.made[0]), self.slot.rows * self.slot.cols, Int(self.made[1]),
                                       self.slot.dtype])
            except:
                pass  # (the call's own refusal stands)


def member_handoff_largest(src: MemberHandoff, classes: Int) raises -> MemberHandoff:
    """A fresh int32 slot of the class each float32 row of the slot `src` names, as a classifier's predict reads its scores
    (core/largest_code.mojo, XP_DEV_LABELS over the class numbers; lane w1132c). The caller frees it."""
    var numbers = List[Int32](capacity=classes)
    for c in range(classes):  # small-loop(the classes)
        numbers.append(Int32(c))
    return member_handoff_labelled(src, True, numbers, MEMBER_I32)


def member_handoff_labelled(src: MemberHandoff, scores: Bool, table: List[Int32], dtype: Int) raises -> MemberHandoff:
    """A fresh slot of one element of `dtype` a row: `table`'s, the element of the class the slot `src` names, by its int32
    code or (`scores`) by its float32 rows (x_prep/device_door.mojo DOOR_LABELLED: one store call). `table`: a class's
    element as one int32 word, or two of a float64, low word first. The caller frees it."""
    var words = member_dtype_bytes(dtype) // 4
    var h = MemberHandoff()
    h.store = src.store
    h.rows = src.rows
    h.cols = 1
    h.dtype = dtype
    var at: List[Int] = [Int(table.unsafe_ptr())]
    h.slot = xp_transport_call(h.store, XP_DEV_DOOR, at,
                               [DOOR_LABELLED, src.slot, src.rows, src.cols if scores else 0, len(table) // words, words])
    _ = len(table)  # read through its address above
    if h.slot < 0:
        raise Error("mojolearn: internal error (please report it): a classifier named a class its fit did not see")
    handoff_slot_note()
    return h^


def member_handoff_widened(route: DeviceRoute, src: MemberHandoff) raises -> MemberHandoff:
    """A fresh slot of float64 words, the float32 words of the slot `src` widened exactly on the device
    (x_prep/device_door.mojo DOOR_WIDENED: one store call). The caller frees it."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = src.rows
    h.cols = src.cols
    h.dtype = MEMBER_F64
    h.slot = xp_transport_call(h.store, XP_DEV_DOOR, List[Int](), [DOOR_WIDENED, src.slot, src.rows * src.cols])
    handoff_slot_note()
    return h^


def member_handoff_widened_into(src: MemberHandoff, dst: MemberMatrix) raises:
    """`member_handoff_widened` into the hand-off view `dst` of as many float64 words, a caller's own answer (lane w1196)."""
    _ = xp_transport_call(src.store, XP_DEV_WIDENED, List[Int](), [src.slot, src.rows * src.cols, dst.data])
