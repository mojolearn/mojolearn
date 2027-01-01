# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Rows, columns and entries of a slot taken on the device: a fold's rows, one class's, a union's columns, a category map's
codes, the CSR of an answer."""
from core.device_route import DeviceRoute
from core.io.door_numbers import DOOR_ENTRIES
from core.io.io_core import MemberHandoff
from core.abi.abi_core import MEMBER_HOME_HANDOFF, MemberMatrix
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.store_entry_table import xp_store_ref
from core.transport_abi import XP_DEV_COLUMNS, XP_DEV_TAKE_ROWS
from core.xp_dev_codes import XP_DEV_CATEGORY_CODES, XP_DEV_CLASS_ROWS
from core.xp_dev_door import XP_DEV_DOOR
from std.memory import bitcast


def member_handoff_codes(route: DeviceRoute, view: MemberMatrix, map_at: Int, map_words: Int) raises -> MemberHandoff:
    """The rows of the hand-off VIEW with a fitted category map's columns as their codes, in a slot the caller frees
    (`member_handoff_free`): core/category_map.mojo's stored map, `map_words` uint64 words at the host address `map_at`."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = view.rows
    h.cols = view.cols
    var words: List[Int] = [map_at]
    h.slot = xp_transport_call(h.store, XP_DEV_CATEGORY_CODES, words, [view.data, view.rows, view.cols, map_words])
    handoff_slot_note()
    return h^


def member_handoff_wide_column(route: DeviceRoute, src: MemberHandoff, dst: MemberMatrix, column: Int) raises:
    """The one float64 column of the slot `src` into column `column` of `dst`, a hand-off view of float64 rows: its words
    moved on the device, two columns of the store's words each (lane w1132c)."""
    var from_words = MemberMatrix(src.slot, src.rows, 2)
    from_words.home = MEMBER_HOME_HANDOFF
    var to_words = MemberMatrix(dst.data, dst.rows, 2 * dst.cols)
    to_words.home = MEMBER_HOME_HANDOFF
    member_handoff_columns(route, from_words, [Int32(0), Int32(1)], to_words, 2 * column, 1.0)


def member_handoff_columns(route: DeviceRoute, src: MemberMatrix, cols: List[Int32], dst: MemberMatrix, offset: Int,
                           weight: Float64) raises:
    """Columns `cols` of the hand-off view `src` into columns [offset, offset + len(cols)) of the hand-off view `dst`
    (same rows), times `weight` in float32 when it is not 1.0 (scikit-learn's `res * weight` in the block's float32,
    the bits of ensemble/meta_union_run.mojo `_weighted`): ON THE DEVICE (XP_DEV_COLUMNS), only the column words
    cross the bus. A union's column gather (offset 0) and its side-by-side placement (identity columns)."""
    if len(cols) == 0 or src.rows <= 0:
        return
    var store = xp_store_ref(route.mode, route.vendor)
    var scale = weight != 1.0
    var bits = Int(bitcast[DType.uint32](Float32(weight))) if scale else 0
    var source: List[Int] = [Int(cols.unsafe_ptr())]
    _ = xp_transport_call(store, XP_DEV_COLUMNS, source,
                          [src.data, src.rows, src.cols, len(cols), dst.data, dst.cols, offset, 1 if scale else 0,
                           bits])
    _ = len(cols)  # read through its address above


# ---- permutation_importance's and partial_dependence's array work on the device (lane w830; x_prep/
# inspection_device.mojo): each one store call per batch of blocks


def member_handoff_rows(src: MemberHandoff, rows: List[Int64]) raises -> MemberHandoff:
    """A fresh slot of `src`'s rows `rows`, gathered on the device (XP_DEV_TAKE_ROWS). The caller frees it."""
    var h = member_handoff_rows_at(src, Int(rows.unsafe_ptr()), len(rows))
    _ = len(rows)  # read through its address above
    return h^


def member_handoff_rows_at(src: MemberHandoff, numbers: Int, count: Int) raises -> MemberHandoff:
    """`member_handoff_rows` of the `count` int64 row numbers at the host address `numbers` (a call's row index)."""
    var h = MemberHandoff()
    h.store = src.store
    h.rows = count
    h.cols = src.cols
    var at: List[Int] = [numbers]
    h.slot = xp_transport_call(src.store, XP_DEV_TAKE_ROWS, at, [src.slot, src.cols, count])
    return h^


def member_handoff_class_rows(src: MemberHandoff, codes: MemberHandoff, code: Int) raises -> MemberHandoff:
    """A fresh slot of `src`'s rows whose int32 word in the slot `codes` (a word a row) is `code`, in their order, taken on
    the device (XP_DEV_CLASS_ROWS): one count comes home. No such row: a value with no slot. The caller frees it."""
    var h = MemberHandoff()
    var count = List[Int32](length=1, fill=Int32(0))
    var at: List[Int] = [Int(count.unsafe_ptr())]
    h.store = src.store
    h.cols = src.cols
    h.slot = xp_transport_call(src.store, XP_DEV_CLASS_ROWS, at, [src.slot, src.rows, src.cols, codes.slot, code])
    h.rows = Int(count[0])  # (written through its address above)
    return h^


def member_handoff_entries(h: MemberHandoff, mut starts: List[Int32], mut columns: List[Int32],
                           mut values: List[Float32]) raises:
    """The CSR matrix of the slot's rows, a carrier's own answer (lane w999): the entries that are not zero, found on the
    device (x_prep/device_door.mojo DOOR_ENTRIES: one store call, which fills the three lists). Only the entries cross."""
    if h.rows * h.cols <= 0:
        starts = List[Int32](length=h.rows + 1, fill=Int32(0))
        columns = List[Int32]()
        values = List[Float32]()
        return
    var at: List[Int] = [Int(MutPointer(to=starts)), Int(MutPointer(to=columns)), Int(MutPointer(to=values))]
    _ = xp_transport_call(h.store, XP_DEV_DOOR, at, [DOOR_ENTRIES, h.slot, h.rows, h.cols])
    _ = len(starts) + len(columns) + len(values)  # filled through their addresses above


def member_identity_columns(k: Int) -> List[Int32]:
    """0 .. k-1 as int32 words (a placement's column list). Once per placed part."""
    var out = List[Int32](capacity=max(k, 1))
    for j in range(k):  # small-loop(one part's columns, once per call)
        out.append(Int32(j))
    return out^
