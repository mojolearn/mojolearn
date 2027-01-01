# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ROWS BY GROUP: the clusters of a covariance, the entities and the times of a panel (lane w1363, 2026-12-31). One number a row names
its group; the numbers need not be in order nor begin at 0.

  cx_groups   the rows in the order of their group (the kit's stable order: inside a group as they stand), each group's first place
              there, and each place's group 0 .. count - 1 in the ascending order of the groups' numbers
  cx_sums     the sum of each group's rows, column by column: core/csr_cells.mojo's one segment sum, a thread a group and column
  cx_counts   how many rows each group has
  cx_back_to_rows   what stands in the groups' order, in the order the caller's rows had
A row a group becomes a row a place by the kit's take_rows(x, codes).

THE GPU. The order, the starts and the codes are launches; the HOST reads one number, how many groups there are. State: none."""
from core.csr_cells import csr_segment_sum_cell
from core.device_lent import LentAnswers
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _dfp, _dip, _gid, _grid
from decomposition.planar_kit import KitPair, mx_address, mx_lend, mx_rows
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_ADDS, OP_SCALE, OP_SELECT, OP_SUB


struct CxGroups(Movable):
    """(n rows, `count` groups) `order` (n, 1): the row at each place. `codes` (n, 1): the group at each place. `starts` (count, 1):
    each group's first place; `first` the same as whole numbers with n behind them, which the sums read."""
    var order: Int
    var codes: Int
    var starts: Int
    var count: Int
    var n: Int

    def __init__(out self, order: Int, codes: Int, starts: Int, count: Int, n: Int):
        self.order = order
        self.codes = codes
        self.starts = starts
        self.count = count
        self.n = n


# ---------------------------------------------------------------- the cells


@always_inline
def cx_code_cell(place: Int, starts: F32Ptr, count: Int) -> Float32:
    """The group at a place: the last one that starts at or before it, by halving."""
    var low = 0
    var high = count
    while high - low > 1:
        var middle = (low + high) // 2
        if Int(starts.unsafe_load(middle)) <= place:
            low = middle
        else:
            high = middle
    return Float32(low)


@always_inline
def cx_first_cell(g: Int, starts: F32Ptr, count: Int, n: Int) -> Int32:
    return Int32(Int(starts.unsafe_load(g))) if g < count else Int32(n)


@always_inline
def cx_sum_cell(u: Int, count: Int, n: Int, first: I32Ptr, lines: F32Ptr) -> Float32:
    """Word u = j count + g of the sums by column: column j's words lie together, n of them."""
    var j = u // count
    return csr_segment_sum_cell(first, lines.unsafe_offset(j * n), u - j * count)


def cxk_code_kernel(starts: F32Ptr, dst: F32Ptr, count: Int64, n: Int64):
    var i = _gid()
    if i < Int(n):
        dst.unsafe_store(i, cx_code_cell(i, starts, Int(count)))


def cxk_first_kernel(starts: F32Ptr, dst: I32Ptr, count: Int64, n: Int64):
    var g = _gid()
    if g <= Int(count):
        dst.unsafe_store(g, cx_first_cell(g, starts, Int(count), Int(n)))


def cxk_sum_kernel(first: I32Ptr, lines: F32Ptr, dst: F32Ptr, count: Int64, n: Int64, total: Int64):
    var u = _gid()
    if u < Int(total):
        dst.unsafe_store(u, cx_sum_cell(u, Int(count), Int(n), first, lines))


# ---------------------------------------------------------------- the runs


def _codes[DEVICE: Bool](mut kit: LinKit, starts: Int, n: Int, mut held: List[Planar]) raises -> Int:
    var count = kit.n(starts)
    var rooms = LentAnswers(True)
    var sp = F32Ptr(unsafe_from_address=mx_address(kit, starts, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, n, 1, False, False)
        ctx.enqueue_function[cxk_code_kernel](sp, _dfp(made.there[0]), Int64(count), Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var made = Planar(n, 1, False)
        var dst = F32Ptr(unsafe_from_address=made.at(0))

        def group(g: Int) {imm sp, imm dst, imm count, imm n}:
            for i in range(Int(cx_first_cell(g, sp, count, n)), Int(cx_first_cell(g + 1, sp, count, n))):  # parallel: this task's group
                dst.unsafe_store(i, cx_code_cell(i, sp, count))

        host_parallelize(group, count, n)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1]).re


def cx_groups[DEVICE: Bool](mut kit: LinKit, ids: Int, mut held: List[Planar]) raises -> CxGroups:
    """Of the numbers ids (n, 1), n >= 1 and below 2^24, finite."""
    var n = kit.n(ids)
    var line = kit.reshape(ids, n, 1)
    var order = kit.order(line)
    var sorted = kit.take_rows(line, order)
    # 1 at the first place of each group: where the number before it is another one
    var marks = kit.constant(Float32(1.0), 1, 1)
    if n > 1:
        var gap = kit.ew(OP_ABS, kit.ew(OP_SUB, mx_rows(kit, sorted, 1, n), mx_rows(kit, sorted, 0, n - 1)))
        var changed = kit.ew(OP_SELECT, gap, kit.constant(Float32(1.0)), kit.constant(Float32(0.0)), scalar=0.0)
        marks = kit.reshape(kit.hstack2(marks, kit.reshape(changed, 1, n - 1)), n, 1)
    var count = Int(kit.total_word(marks))
    # the places of the 1s, ascending: the stable order of the marks turned around
    var places = kit.order(kit.ew(OP_SCALE, marks, scalar=-1.0))
    var starts = mx_rows(kit, places, 0, count)
    var codes = _codes[DEVICE](kit, starts, n, held)
    return CxGroups(order, codes, starts, count, n)


def cx_sums[DEVICE: Bool](mut kit: LinKit, g: CxGroups, x: Int, mut held: List[Planar]) raises -> Int:
    """The sum of each group's rows of x (n, k), which stand in the groups' order: (count, k)."""
    var n = g.n
    var k = kit.c(x)
    var count = g.count
    var total = count * k
    var lines = kit.transpose(x)
    var rooms = LentAnswers(True)
    var lp = F32Ptr(unsafe_from_address=mx_address(kit, lines, rooms))
    var sp = F32Ptr(unsafe_from_address=mx_address(kit, g.starts, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var first = ctx.enqueue_create_buffer[DType.int32](count + 1)
        var made = planar_on(ctx, k, count, False, False)
        ctx.enqueue_function[cxk_first_kernel](sp, _dip(first), Int64(count), Int64(n), grid_dim=_grid(count + 1), block_dim=GE_TPB)
        ctx.enqueue_function[cxk_sum_kernel](_dip(first), lp, _dfp(made.there[0]), Int64(count), Int64(n), Int64(total),
                                             grid_dim=_grid(total), block_dim=GE_TPB)
        ctx.synchronize()
        _ = first^  # read by the launch the wait ended
        held.append(made^)
    else:
        var first = List[Int32](length=count + 1, fill=Int32(0))
        var fp = I32Ptr(unsafe_from_address=Int(first.unsafe_ptr()))
        for i in range(count + 1):  # host-column: one start a group
            fp.unsafe_store(i, cx_first_cell(i, sp, count, n))
        var made = Planar(k, count, False)
        var dst = F32Ptr(unsafe_from_address=made.at(0))

        def line(u: Int) {imm fp, imm lp, imm dst, imm count, imm n}:
            dst.unsafe_store(u, cx_sum_cell(u, count, n, fp, lp))

        host_parallelize(line, total, n * k)
        _ = len(first)  # read through its address above
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return kit.transpose(mx_lend(kit, held[len(held) - 1]).re)


def cx_counts(mut kit: LinKit, g: CxGroups) raises -> Int:
    """How many rows each group has, (count, 1): the next start less its own."""
    if g.count == 1:
        return kit.constant(Float32(g.n), 1, 1)
    var behind = kit.reshape(mx_rows(kit, g.starts, 1, g.count), 1, g.count - 1)
    var ends = kit.hstack2(behind, kit.constant(Float32(g.n), 1, 1))
    return kit.ew(OP_SUB, kit.reshape(ends, g.count, 1), g.starts)


def cx_back_to_rows(mut kit: LinKit, g: CxGroups, x: Int) raises -> Int:
    """x, whose rows stand in the groups' order, in the order the caller's rows had: the order of the order."""
    return kit.take_rows(x, kit.order(g.order))


def cx_whole_numbers(mut kit: LinKit, ids: Int) raises -> Bool:
    """Every number is one that float32 names exactly among its neighbours: none past 2^24."""
    return kit.max_word(kit.ew(OP_ABS, ids)) < Float32(16777216.0)
