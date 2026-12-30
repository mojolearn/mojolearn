# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEIGHTED SUM OF SEVERAL MEMBERS' ANSWERS, WHERE THEY LIE (lane w1132c; core/transport_abi.mojo XP_DEV_VOTED): what a
vote and a bag make of their members' predictions (xtrees/trees_meta_vote_run.mojo `vote_soft_run`, `vote_codes_run`,
`vote_regress_run`, `bag_predict_run`), over hand-off slots:

  sum      n x k float64 cells from zero; member after member, in order, `weight * value` is added to the cell of each class
           the member knows (two roundings, never fused); a member that answers its class codes adds its weight to the cell of
           the class it names
  divided  by one number, where asked
  answer   the cells as they are (float64 slot), each rounded once to float32, or the first largest class of each row (int32)

BITS. Every float64 operation is core/soft_f64.mojo's integer spelling, the one the host words' glue runs on a device
(xtrees/ops_device_elem.mojo) and the CPU column's own hardware arithmetic answers: the same words on every column.

One launch a member, a thread a cell; one or two for the answer; one wait. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer

from core.device_zero import enqueue_fill
from core.fold_x_wide import fold_x_narrow_kernel
from core.soft_f64 import sf64_add, sf64_div, sf64_from_f32, sf64_gt, sf64_is_nan, sf64_mul
from core.transport_abi import SLOT_VOTE_HEAD, SLOT_VOTE_MEMBER, SLOT_VOTE_LARGEST, SLOT_VOTE_ROUNDED, SLOT_VOTE_WIDE
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


def slot_vote_values_kernel(acc: _U64P, x: _F32P, places: _I32P, cells: Int64, k: Int64, width: Int64, weight: UInt64):
    """acc[i, c] += weight * x[i, places[c]], a thread a cell; a class the member does not know (-1) is left as it is."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(cells):
        var i = t // Int(k)
        var place = Int(places[unsafe_offset=t - i * Int(k)])
        if place >= 0:
            acc[unsafe_offset=t] = sf64_add(acc[unsafe_offset=t],
                                            sf64_mul(weight, sf64_from_f32(x[unsafe_offset=i * Int(width) + place])))
        t += Int(grid_dim.x) * Int(block_dim.x)


def slot_vote_codes_kernel(acc: _U64P, codes: _I32P, places: _I32P, cells: Int64, k: Int64, known: Int64, weight: UInt64,
                           status: _I32P):
    """acc[i, c] += weight where the member's code of row i is its own code of class c. A code outside 0 .. known - 1 sets
    the status word (every writer stores 1)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(cells):
        var i = t // Int(k)
        var code = codes[unsafe_offset=i]
        if code < Int32(0) or Int(code) >= Int(known):
            status[unsafe_offset=0] = Int32(1)
        elif code == places[unsafe_offset=t - i * Int(k)]:
            acc[unsafe_offset=t] = sf64_add(acc[unsafe_offset=t], weight)
        t += Int(grid_dim.x) * Int(block_dim.x)


def slot_vote_divided_kernel(acc: _U64P, cells: Int64, divisor: UInt64):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(cells):
        acc[unsafe_offset=t] = sf64_div(acc[unsafe_offset=t], divisor)
        t += Int(grid_dim.x) * Int(block_dim.x)


def slot_vote_largest_kernel(acc: _U64P, rows: Int64, k: Int64, dst: _I32P):
    """The first largest cell of each row, a thread a row (a NaN is never larger, nothing is larger than a NaN met first:
    xtrees/ops_device_elem.mojo `argmax_rows_kernel`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(rows):
        var best = 0
        var most = acc[unsafe_offset=i * Int(k)]
        if not sf64_is_nan(most):
            for c in range(1, Int(k)):
                var cell = acc[unsafe_offset=i * Int(k) + c]
                if not sf64_is_nan(cell) and sf64_gt(cell, most):
                    best = c
                    most = cell
        dst[unsafe_offset=i] = Int32(best)
        i += Int(grid_dim.x) * Int(block_dim.x)


def slot_votes_device(ints: List[Int], weights_at: Int, places_at: Int) raises -> Int:
    """XP_DEV_VOTED (module note). `ints`: [n, k, dst_id, form, divides, members], then a member's [slot id, width, known]
    (width 0: its slot holds n int32 codes, of `known` classes). At `weights_at` a float64 weight a member, then the divisor;
    at `places_at` members x k int32 words: the member's column, or its code, of each class, -1 where it has none. 0, or -1
    for a code of no class. The answer is complete on return."""
    var members = ints[5]
    if len(ints) != SLOT_VOTE_HEAD + SLOT_VOTE_MEMBER * members:
        raise Error("x_prep: a vote over slots takes three integers a member")
    var n = ints[0]
    var k = ints[1]
    var form = ints[3]
    if n < 1 or k < 1 or members < 1 or weights_at == 0 or places_at == 0 or form < SLOT_VOTE_WIDE or form > SLOT_VOTE_LARGEST:
        raise Error("x_prep: a vote over slots needs rows, a class and a member")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var cells = n * k
    var weights = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=weights_at)  # (float64 words, as their bits)
    var into = store[]._held(ints[2], 2 * cells if form == SLOT_VOTE_WIDE else (
        cells if form == SLOT_VOTE_ROUNDED else n))
    # a float64 answer is summed in its own slot, any other in a buffer of this call's
    var own = ctx.enqueue_create_buffer[DType.float32](1 if form == SLOT_VOTE_WIDE else 2 * cells)
    var sums = into.copy() if form == SLOT_VOTE_WIDE else own.copy()
    var cleared = sums.create_sub_buffer[DType.float32](0, 2 * cells)
    enqueue_fill(ctx, cleared, Float32(0))
    var acc = sums.unsafe_ptr().unsafe_bitcast[UInt64]()
    var places = ctx.enqueue_create_buffer[DType.int32](members * k)
    ctx.enqueue_copy(dst_buf=places, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=places_at))
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, status, Int32(0))
    var bad = List[Int32](length=1, fill=Int32(0))
    var held = List[DeviceBuffer[DType.float32]](capacity=members)
    for j in range(members):  # driver-loop: over the members (one launch each, in their order)
        var at = SLOT_VOTE_HEAD + SLOT_VOTE_MEMBER * j
        var width = ints[at + 1]
        var source = store[]._held(ints[at], n * max(width, 1))
        if width > 0:
            ctx.enqueue_function[slot_vote_values_kernel](
                acc, source.unsafe_ptr(), places.unsafe_ptr().unsafe_offset(j * k), Int64(cells), Int64(k), Int64(width),
                weights[unsafe_offset=j], grid_dim=_grid(cells), block_dim=_TPB)
        else:
            ctx.enqueue_function[slot_vote_codes_kernel](
                acc, source.unsafe_ptr().unsafe_bitcast[Int32](), places.unsafe_ptr().unsafe_offset(j * k), Int64(cells),
                Int64(k), Int64(ints[at + 2]), weights[unsafe_offset=j], status.unsafe_ptr(),
                grid_dim=_grid(cells), block_dim=_TPB)
        held.append(source^)  # (kept until the wait below)
    if ints[4] != 0:
        ctx.enqueue_function[slot_vote_divided_kernel](
            acc, Int64(cells), weights[unsafe_offset=members], grid_dim=_grid(cells), block_dim=_TPB)
    if form == SLOT_VOTE_ROUNDED:
        ctx.enqueue_function[fold_x_narrow_kernel](
            acc, into.unsafe_ptr(), Int64(cells), grid_dim=_grid(cells), block_dim=_TPB)
    elif form == SLOT_VOTE_LARGEST:
        ctx.enqueue_function[slot_vote_largest_kernel](
            acc, Int64(n), Int64(k), into.unsafe_ptr().unsafe_bitcast[Int32](), grid_dim=_grid(n), block_dim=_TPB)
    ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
    ctx.synchronize()  # the host words are read by now
    _ = len(held)  # every buffer stays referenced past the launches that read it
    _ = into^
    _ = cleared^
    _ = sums^
    _ = own^
    _ = places^
    _ = status^
    return -1 if bad[0] != 0 else 0
