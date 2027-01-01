# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""permutation_importance's and partial_dependence's array work on the device (x_prep/inspection_device.mojo)."""
from core.device_route import DeviceRoute
from core.io.door_numbers import DOOR_SHUFFLES
from core.io.io_core import MemberHandoff
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.store_entry_table import xp_store_ref
from core.xp_dev_door import XP_DEV_DOOR
from core.xp_dev_inspection import (
    AVERAGES_AT_HOME, XP_DEV_AVERAGES, XP_DEV_READ_PART, XP_DEV_REPLACED, XP_DEV_SORTED, XP_DEV_TREE_WALK,
)
from std.memory import bitcast


def member_handoff_shuffles(route: DeviceRoute, m: Int, repeats: Int, seed: UInt64, stream: Int) raises -> MemberHandoff:
    """A fresh slot of repeats x m int32 row numbers, each repeat shuffling the one before (stream `stream` + repeat of
    `seed`; x_prep/device_door.mojo DOOR_SHUFFLES: one store call). The caller frees it."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = repeats
    h.cols = m
    h.slot = xp_transport_call(h.store, XP_DEV_DOOR, List[Int](),
                               [DOOR_SHUFFLES, m, repeats, Int(bitcast[DType.int64](seed)), stream])
    handoff_slot_note()
    return h^


def member_handoff_replaced(src: MemberHandoff, dst: MemberHandoff, cols: List[Int32], words: List[UInt32], k: Int,
                            count: Int, table: Int) raises:
    """`count` copies of `src`'s rows into `dst`, `k` columns of each replaced (core/replaced_blocks.mojo): by the
    float32 bits in `words`, or, with `table` the slot of `member_handoff_shuffles` (-1: none), by the rows of the
    repeat `words` names."""
    var lists: List[Int] = [Int(cols.unsafe_ptr()), Int(words.unsafe_ptr())]
    _ = xp_transport_call(src.store, XP_DEV_REPLACED, lists,
                          [src.slot, src.rows, src.cols, dst.slot, k, count, table])
    _ = len(cols)  # read through their addresses above
    _ = len(words)


def member_handoff_sorted(src: MemberHandoff, col: Int, mut distinct: Int, mut numbers: Int) raises -> MemberHandoff:
    """A fresh slot of 2 x rows words: `src`'s column `col` ascending (missing values last), then its distinct values;
    how many are distinct and how many are numbers. The caller frees it."""
    var said = List[Int32](length=2, fill=Int32(0))
    var info: List[Int] = [Int(said.unsafe_ptr())]
    var h = MemberHandoff()
    h.store = src.store
    h.rows = 2 * src.rows
    h.cols = 1
    h.slot = xp_transport_call(src.store, XP_DEV_SORTED, info, [src.slot, src.rows, src.cols, col])
    distinct = Int(said[0])
    numbers = Int(said[1])
    return h^


def member_handoff_part(h: MemberHandoff, first: Int, count: Int, other: Int = -1) raises -> List[Float32]:
    """Words [first, first + count) of the slot on the host (a carrier's own answer, not a step's input); with `other`
    >= 0 the words [other, other + count) behind them, at the same wait."""
    var out = List[Float32](length=count if other < 0 else 2 * count, fill=Float32(0))
    var at: List[Int] = [Int(out.unsafe_ptr())]
    _ = xp_transport_call(h.store, XP_DEV_READ_PART, at, [h.slot, first, count, other])
    return out^


def member_device_averages(route: DeviceRoute, values: Int, weights: Int, n: Int, cols: Int, take: Int, outs: Int,
                           count: Int, dst: Int, form: Int = AVERAGES_AT_HOME) raises:
    """core/row_averages.mojo `row_averages_host` on `route`'s device; `form`: what `values` is the address of (AVERAGES_*)."""
    var at: List[Int] = [values, weights, dst]
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_AVERAGES, at, [n, cols, take, outs, count, form])


def member_device_tree_walk(route: DeviceRoute, a: List[Int], trees: Int, nodes: Int, width: Int, nf: Int, points: Int,
                            cap: Int, divisor: UInt64) raises:
    """core/tree_walk_average.mojo `tree_walk_host` on `route`'s device; a[9] the answer's address."""
    _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_TREE_WALK, a,
                          [trees, nodes, width, nf, points, cap, Int(bitcast[DType.int64](divisor))])
