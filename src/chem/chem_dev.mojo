# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the chem family (lane nf-chem, 2026-12-01): chem/graph.mojo, chem/morgan.mojo,
chem/paths.mojo and chem/descriptors.mojo's items as threads, one molecule per thread ("GPU for thousands at once":
a batch of molecules fills the device; a molecule's own walk is short and sequential by nature). Each operation
uploads the packed graph once, runs its launches in order on this binding's stream and downloads its output; only
the Morgan workspace total crosses back between launches, because the workspace is sized by it.

THE SAME ITEMS AS THE HOST (chem/chem_host.mojo), so both columns write the same words: every value here is an
integer but the descriptors' two weights and TPSA, whose float steps are each rounded once in a stated order.

Butina and MaxMin (chem/select.mojo, lane cov-nf-d): one thread per point (or per block of points for the
MaxMin arg-max), the same items as the host column; the host drives the rounds of the Butina independent set (one
two-word read back per round: how many points are still open) and the MaxMin picks (no read back: each pick is
written on the device and read there by the next update).

Module state: this binding's DeviceContext slot (`_CHEM_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from chem.run import CHEM_LENT_COUNTS, CHEM_LENT_NONE
from core.device_lent import device_view, lent_words
from core.science_ctx_slots import CHEM_CTX_SLOT
from core.session_queue import on_session_queue
from x_neighbors.fp_cells import FP, IP, BP
from chem.graph import GL, UP, prepare_item
from chem.scan import LP, scan_blocks, scan_part_item, scan_top_item, scan_fill_item
from chem.morgan import morgan_words_item, morgan_item
from chem.paths import path_item
from chem.descriptors import DESC_COUNT, descriptor_item
from x_neighbors.fp_cells import fp_row_bytes
from chem.select import (
    BUTINA_OPEN, select_word, butina_count_item, butina_fill_item, butina_round_item, butina_left_part_item,
    butina_left_top_item,
    butina_live_item, butina_pick_part_item, butina_pick_top_item, butina_reorder_take_item, butina_reorder_end_item,
    butina_owner_item, butina_size_item, butina_start_item, butina_place_item, butina_end_item, maxmin_init_item,
    maxmin_mark_item, maxmin_update_item, maxmin_block_item, maxmin_top_item,
)

comptime CHEM_TPB = 64
"""Threads per block. One thread walks one molecule (tens of atoms, a few hundred word reads), so a small block
keeps a ragged batch's slow molecules from holding a large block; a cost rule over the work per thread."""

#: The clusters of Butina's reordering form queued behind one read of the points left: a fingerprint set of mostly
#: single molecules has a cluster a molecule, and a wait each would cost more than the launches it waits for.
comptime BUTINA_ROUNDS_A_WAIT = 16

#: This binding's process DeviceContext slot (one per tier): the session's context (core/session_queue.mojo).
comptime _CHEM_DEVCTX_SLOT = CHEM_CTX_SLOT


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(count: Int) -> Int:
    return (count + CHEM_TPB - 1) // CHEM_TPB if count > 0 else 1


# ------------------------------------------------------------------ kernels


def chem_prepare_kernel(g: IP, w: IP, m_: Int64, a_: Int64, b_: Int64):
    var t = _tid()
    if t < Int(m_):
        prepare_item(t, g, w, GL(Int(m_), Int(a_), Int(b_)))


def chem_words_kernel(g: IP, cnt: LP, m_: Int64, a_: Int64, b_: Int64, radius_: Int64):
    var t = _tid()
    if t < Int(m_):
        morgan_words_item(t, g, GL(Int(m_), Int(a_), Int(b_)), Int(radius_), cnt)


def chem_scan_part_kernel(cnt: LP, part: LP, count_: Int64, blocks_: Int64):
    var t = _tid()
    if t < Int(blocks_):
        scan_part_item(t, cnt, part, Int(count_))


def chem_scan_top_kernel(part: LP, total: LP, blocks_: Int64):
    if _tid() == 0:
        scan_top_item(0, part, total, Int(blocks_))


def chem_scan_fill_kernel(cnt: LP, part: LP, off: LP, count_: Int64, blocks_: Int64):
    var t = _tid()
    if t < Int(blocks_):
        scan_fill_item(t, cnt, part, off, Int(count_))


def chem_morgan_kernel[CHIRAL: Bool](
    g: IP, w: IP, inv: UP, ws: UP, boff: LP, bits: BP, counts: UP, m_: Int64, a_: Int64, b_: Int64,
    radius_: Int64, fp_size_: Int64, count_: Int64, redundant_: Int64,
):
    var t = _tid()
    if t < Int(m_):
        morgan_item[CHIRAL](t, g, w, GL(Int(m_), Int(a_), Int(b_)), Int(radius_), Int(fp_size_), Int(count_),
                    Int(redundant_), inv, ws, boff, bits, counts)


def chem_path_kernel(
    g: IP, w: IP, bits: BP, counts: UP, m_: Int64, a_: Int64, b_: Int64, min_path_: Int64, max_path_: Int64,
    fp_size_: Int64, count_: Int64,
):
    var t = _tid()
    if t < Int(m_):
        path_item(t, g, w, GL(Int(m_), Int(a_), Int(b_)), Int(min_path_), Int(max_path_), Int(fp_size_),
                  Int(count_), bits, counts)


def chem_desc_kernel(g: IP, w: IP, res: FP, m_: Int64, a_: Int64, b_: Int64):
    var t = _tid()
    if t < Int(m_):
        descriptor_item(t, g, w, GL(Int(m_), Int(a_), Int(b_)), res)


# ------------------------------------------------------------------ operations


def _graph_up(ctx: DeviceContext, g_addr: Int, words: Int) raises -> DeviceBuffer[DType.int32]:
    """The packed graph's first `words` words on the device: `GL.graph_words`, or `plain_words` without the chirality."""
    var buf = ctx.enqueue_create_buffer[DType.int32](words)
    ctx.enqueue_copy(dst_buf=buf, src_ptr=IP(unsafe_from_address=g_addr))
    return buf^


def dev_morgan[CHIRAL: Bool = False](
    g_addr: Int, l: GL, radius: Int, fp_size: Int, count: Int, redundant: Int, out_addr: Int,
) raises:
    """`chem_host.host_morgan` on the device: prepare, the workspace sizes and their scan (the total read back
    once), then one thread per molecule. `CHIRAL`: include_chirality, the only form that takes the chirality there."""
    var ctx = process_ctx[_CHEM_DEVCTX_SLOT]()
    var n = l.m
    var d_g = _graph_up(ctx, g_addr, l.graph_words() if CHIRAL else l.plain_words())
    var d_w = ctx.enqueue_create_buffer[DType.int32](l.work_words())
    ctx.enqueue_function[chem_prepare_kernel](
        d_g.unsafe_ptr(), d_w.unsafe_ptr(), Int64(l.m), Int64(l.a), Int64(l.b), grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    var nb = scan_blocks(n)
    var d_cnt = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var d_off = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var d_part = ctx.enqueue_create_buffer[DType.int64](max(nb, 1))
    var d_total = ctx.enqueue_create_buffer[DType.int64](1)
    ctx.enqueue_function[chem_words_kernel](
        d_g.unsafe_ptr(), d_cnt.unsafe_ptr(), Int64(l.m), Int64(l.a), Int64(l.b), Int64(radius),
        grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_scan_part_kernel](
        d_cnt.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n), Int64(nb), grid_dim=_grid(nb), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_scan_top_kernel](d_part.unsafe_ptr(), d_total.unsafe_ptr(), Int64(nb),
                                               grid_dim=1, block_dim=1)
    ctx.enqueue_function[chem_scan_fill_kernel](
        d_cnt.unsafe_ptr(), d_part.unsafe_ptr(), d_off.unsafe_ptr(), Int64(n), Int64(nb),
        grid_dim=_grid(nb), block_dim=CHEM_TPB,
    )
    var total = List[Int64](length=1, fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=LP(unsafe_from_address=Int(total.unsafe_ptr())), src_buf=d_total)
    ctx.synchronize()
    var words = Int(total[0])
    var d_ws = ctx.enqueue_create_buffer[DType.uint32](max(words, 1))
    var d_inv = ctx.enqueue_create_buffer[DType.uint32](max(2 * l.a, 1))
    var out_words = n * fp_size if count != 0 else n * (fp_size // 8)
    var d_bits = ctx.enqueue_create_buffer[DType.uint8](max(out_words if count == 0 else 1, 1))
    var d_counts = ctx.enqueue_create_buffer[DType.uint32](max(out_words if count != 0 else 1, 1))
    ctx.enqueue_function[chem_morgan_kernel[CHIRAL]](
        d_g.unsafe_ptr(), d_w.unsafe_ptr(), d_inv.unsafe_ptr(), d_ws.unsafe_ptr(), d_off.unsafe_ptr(),
        d_bits.unsafe_ptr(), d_counts.unsafe_ptr(), Int64(l.m), Int64(l.a), Int64(l.b), Int64(radius),
        Int64(fp_size), Int64(count), Int64(redundant), grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    if out_words > 0:
        if count != 0:
            ctx.enqueue_copy(dst_ptr=UP(unsafe_from_address=out_addr), src_buf=d_counts)
        else:
            ctx.enqueue_copy(dst_ptr=BP(unsafe_from_address=out_addr), src_buf=d_bits)
    ctx.synchronize()
    _ = d_g^
    _ = d_w^
    _ = d_cnt^
    _ = d_off^
    _ = d_part^
    _ = d_total^
    _ = d_ws^
    _ = d_inv^
    _ = d_bits^
    _ = d_counts^
    _ = total^
    _ = ctx^


def dev_paths(g_addr: Int, l: GL, min_path: Int, max_path: Int, fp_size: Int, count: Int, out_addr: Int) raises:
    """`chem_host.host_paths` on the device."""
    var ctx = process_ctx[_CHEM_DEVCTX_SLOT]()
    var n = l.m
    var d_g = _graph_up(ctx, g_addr, l.plain_words())
    var d_w = ctx.enqueue_create_buffer[DType.int32](l.work_words())
    ctx.enqueue_function[chem_prepare_kernel](
        d_g.unsafe_ptr(), d_w.unsafe_ptr(), Int64(l.m), Int64(l.a), Int64(l.b), grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    var out_words = n * fp_size if count != 0 else n * (fp_size // 8)
    var d_bits = ctx.enqueue_create_buffer[DType.uint8](max(out_words if count == 0 else 1, 1))
    var d_counts = ctx.enqueue_create_buffer[DType.uint32](max(out_words if count != 0 else 1, 1))
    ctx.enqueue_function[chem_path_kernel](
        d_g.unsafe_ptr(), d_w.unsafe_ptr(), d_bits.unsafe_ptr(), d_counts.unsafe_ptr(), Int64(l.m), Int64(l.a),
        Int64(l.b), Int64(min_path), Int64(max_path), Int64(fp_size), Int64(count),
        grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    if out_words > 0:
        if count != 0:
            ctx.enqueue_copy(dst_ptr=UP(unsafe_from_address=out_addr), src_buf=d_counts)
        else:
            ctx.enqueue_copy(dst_ptr=BP(unsafe_from_address=out_addr), src_buf=d_bits)
    ctx.synchronize()
    _ = d_g^
    _ = d_w^
    _ = d_bits^
    _ = d_counts^
    _ = ctx^


def dev_descriptors(g_addr: Int, l: GL, out_addr: Int) raises:
    """`chem_host.host_descriptors` on the device."""
    var ctx = process_ctx[_CHEM_DEVCTX_SLOT]()
    var n = l.m
    var d_g = _graph_up(ctx, g_addr, l.plain_words())
    var d_w = ctx.enqueue_create_buffer[DType.int32](l.work_words())
    var d_res = ctx.enqueue_create_buffer[DType.float32](max(n * DESC_COUNT, 1))
    ctx.enqueue_function[chem_prepare_kernel](
        d_g.unsafe_ptr(), d_w.unsafe_ptr(), Int64(l.m), Int64(l.a), Int64(l.b), grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_desc_kernel](
        d_g.unsafe_ptr(), d_w.unsafe_ptr(), d_res.unsafe_ptr(), Int64(l.m), Int64(l.a), Int64(l.b),
        grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    if n > 0:
        ctx.enqueue_copy(dst_ptr=FP(unsafe_from_address=out_addr), src_buf=d_res)
    ctx.synchronize()
    _ = d_g^
    _ = d_w^
    _ = d_res^
    _ = ctx^


# ------------------------------------------------------------------ Butina and MaxMin (chem/select.mojo items)


def chem_bt_count_kernel(x: BP, cnt: LP, n_: Int64, width_: Int64, word_: Int64, metric_: Int64, thresh: Float32):
    var t = _tid()
    if t < Int(n_):
        butina_count_item(t, x, Int(n_), Int(width_), Int(word_), Int(metric_), thresh, cnt)


def chem_bt_fill_kernel(x: BP, off: LP, nbr: IP, n_: Int64, width_: Int64, word_: Int64, metric_: Int64,
                        thresh: Float32):
    var t = _tid()
    if t < Int(n_):
        butina_fill_item(t, x, Int(n_), Int(width_), Int(word_), Int(metric_), thresh, off, nbr)


def chem_bt_round_kernel(cnt: LP, off: LP, nbr: IP, s_in: IP, s_out: IP, n_: Int64):
    var t = _tid()
    if t < Int(n_):
        butina_round_item(t, cnt, off, nbr, s_in, s_out)


def chem_bt_left_part_kernel(s: IP, part: LP, n_: Int64, blocks_: Int64):
    var t = _tid()
    if t < Int(blocks_):
        butina_left_part_item(t, s, Int(n_), part)


def chem_bt_left_top_kernel(part: LP, blocks_: Int64, left: LP):
    if _tid() == 0:
        butina_left_top_item(part, Int(blocks_), left)


def chem_bt_owner_kernel(cnt: LP, off: LP, nbr: IP, s: IP, owner: IP, n_: Int64):
    var t = _tid()
    if t < Int(n_):
        butina_owner_item(t, cnt, off, nbr, s, owner)


def chem_bt_size_kernel(cnt: LP, off: LP, nbr: IP, s: IP, owner: IP, size: IP, n_: Int64):
    var t = _tid()
    if t < Int(n_):
        butina_size_item(t, cnt, off, nbr, s, owner, size)


def chem_bt_start_kernel(cnt: LP, s: IP, size: IP, cstart: IP, crank: IP, n_: Int64):
    var t = _tid()
    if t < Int(n_):
        butina_start_item(t, Int(n_), cnt, s, size, cstart, crank)


def chem_bt_place_kernel(cnt: LP, off: LP, nbr: IP, s: IP, owner: IP, cstart: IP, crank: IP, members: IP,
                         starts: IP, n_: Int64):
    var t = _tid()
    if t < Int(n_):
        butina_place_item(t, cnt, off, nbr, s, owner, cstart, crank, members, starts)


def chem_bt_end_kernel(left: LP, starts: IP, n_: Int64):
    if _tid() == 0:
        butina_end_item(left, Int(n_), starts)


def chem_bt_live_kernel(cnt: LP, off: LP, nbr: IP, taken: IP, live: LP, n_: Int64):
    var t = _tid()
    if t < Int(n_):
        butina_live_item(t, cnt, off, nbr, taken, live)


def chem_bt_pick_part_kernel(live: LP, pbv: LP, pbi: IP, n_: Int64, blocks_: Int64):
    var t = _tid()
    if t < Int(blocks_):
        butina_pick_part_item(t, live, Int(n_), pbv, pbi)


def chem_bt_pick_top_kernel(pbv: LP, pbi: IP, blocks_: Int64, pick: IP):
    if _tid() == 0:
        butina_pick_top_item(pbv, pbi, Int(blocks_), pick)


def chem_bt_take_kernel(cnt: LP, off: LP, nbr: IP, taken: IP, pick: IP, state: LP, members: IP, starts: IP):
    if _tid() == 0:
        butina_reorder_take_item(cnt, off, nbr, taken, pick, state, members, starts)


def chem_bt_reorder_end_kernel(state: LP, starts: IP, n_: Int64):
    if _tid() == 0:
        butina_reorder_end_item(state, Int(n_), starts)


def chem_mm_init_kernel(pm: FP, pt: IP, n_: Int64):
    var t = _tid()
    if t < Int(n_):
        maxmin_init_item(t, pm, pt)


def chem_mm_mark_kernel(pt: IP, pp: IP, lo_: Int64, hi_: Int64):
    if _tid() == 0:
        maxmin_mark_item(pt, pp, Int(lo_), Int(hi_))


def chem_mm_update_kernel(x: BP, pm: FP, pp: IP, lo_: Int64, hi_: Int64, n_: Int64, width_: Int64, word_: Int64,
                          metric_: Int64):
    var t = _tid()
    if t < Int(n_):
        maxmin_update_item(t, x, pm, pp, Int(lo_), Int(hi_), Int(width_), Int(word_), Int(metric_))


def chem_mm_block_kernel(pm: FP, pt: IP, pbv: FP, pbi: IP, n_: Int64, blocks_: Int64):
    var t = _tid()
    if t < Int(blocks_):
        maxmin_block_item(t, pm, pt, pbv, pbi, Int(n_))


def chem_mm_top_kernel(pbv: FP, pbi: IP, blocks_: Int64, pp: IP, at_: Int64):
    if _tid() == 0:
        maxmin_top_item(pbv, pbi, Int(blocks_), pp, Int(at_))


def chem_counts_kernel(src: IP, dst: BP, count: Int64):
    """Count t of int32 as the float32 the host's conversion makes of it (MinMax reads float32 counts)."""
    var t = _tid()
    if t < Int(count):
        dst.unsafe_bitcast[Float32]().unsafe_store(t, src.unsafe_load(t).cast[DType.float32]())


def _rows_up(ctx: DeviceContext, x_addr: Int, n: Int, width: Int, metric: Int,
             lent: Int) raises -> DeviceBuffer[DType.uint8]:
    """The fingerprints' bytes on the device: the one upload (`lent` CHEM_LENT_NONE), the lent words where they lie, or
    (CHEM_LENT_COUNTS) lent int32 counts as float32 ones, made by one launch."""
    comptime assert on_session_queue(_CHEM_DEVCTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    var count = n * fp_row_bytes(metric, width)
    if lent != CHEM_LENT_COUNTS or count == 0:
        return lent_words[DType.uint8](ctx, x_addr, count, lent != CHEM_LENT_NONE)
    var made = ctx.enqueue_create_buffer[DType.uint8](count)
    var there = device_view[DType.int32](ctx, x_addr, n * width)
    ctx.enqueue_function[chem_counts_kernel](there.unsafe_ptr(), made.unsafe_ptr(), Int64(n * width),
                                             grid_dim=_grid(n * width), block_dim=CHEM_TPB)
    _ = there^  # a view: its words are the caller's past the run
    return made^


def dev_butina(x_addr: Int, n: Int, width: Int, metric: Int, thresh: Float32, members_addr: Int,
               starts_addr: Int, lent: Int = CHEM_LENT_NONE, reordering: Int = 0) raises:
    """`chem/select.mojo host_butina_into` on the device: the counts, their scan, the neighbour lists, the rounds
    (a driver loop, the open count read back per round), then owners, sizes, starts and places; members (n Int32)
    and starts (n + 2 Int32) downloaded once. `reordering`: RDKit's reordering=True, the clusters one at a time
    over the live counts (`_dev_butina_reorder`, the same items as the host column)."""
    var pst = IP(unsafe_from_address=starts_addr)
    if n == 0:
        pst[unsafe_offset=0] = Int32(0)
        pst[unsafe_offset=1] = Int32(0)
        return
    var ctx = process_ctx[_CHEM_DEVCTX_SLOT]()
    var word = select_word(metric, width)
    var d_x = _rows_up(ctx, x_addr, n, width, metric, lent)
    var nb = scan_blocks(n)
    var d_cnt = ctx.enqueue_create_buffer[DType.int64](n)
    var d_off = ctx.enqueue_create_buffer[DType.int64](n)
    var d_part = ctx.enqueue_create_buffer[DType.int64](max(nb, 1))
    var d_total = ctx.enqueue_create_buffer[DType.int64](1)
    ctx.enqueue_function[chem_bt_count_kernel](
        d_x.unsafe_ptr(), d_cnt.unsafe_ptr(), Int64(n), Int64(width), Int64(word), Int64(metric), thresh,
        grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_scan_part_kernel](
        d_cnt.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n), Int64(nb), grid_dim=_grid(nb), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_scan_top_kernel](d_part.unsafe_ptr(), d_total.unsafe_ptr(), Int64(nb),
                                               grid_dim=1, block_dim=1)
    ctx.enqueue_function[chem_scan_fill_kernel](
        d_cnt.unsafe_ptr(), d_part.unsafe_ptr(), d_off.unsafe_ptr(), Int64(n), Int64(nb),
        grid_dim=_grid(nb), block_dim=CHEM_TPB,
    )
    var total = List[Int64](length=2, fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=LP(unsafe_from_address=Int(total.unsafe_ptr())), src_buf=d_total)
    ctx.synchronize()
    var d_nbr = ctx.enqueue_create_buffer[DType.int32](max(Int(total[0]), 1))
    ctx.enqueue_function[chem_bt_fill_kernel](
        d_x.unsafe_ptr(), d_off.unsafe_ptr(), d_nbr.unsafe_ptr(), Int64(n), Int64(width), Int64(word), Int64(metric),
        thresh, grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    if reordering != 0:
        _dev_butina_reorder(ctx, d_cnt, d_off, d_nbr, n, nb, members_addr, starts_addr)
        _ = d_x^
        _ = d_cnt^
        _ = d_off^
        _ = d_part^
        _ = d_total^
        _ = d_nbr^
        _ = total^
        _ = ctx^
        return
    var d_sa = ctx.enqueue_create_buffer[DType.int32](n)
    var d_sb = ctx.enqueue_create_buffer[DType.int32](n)
    d_sa.enqueue_fill(BUTINA_OPEN)
    d_sb.enqueue_fill(BUTINA_OPEN)
    var d_left = ctx.enqueue_create_buffer[DType.int64](2)
    # the open and centroid counts per block of CHEM_SCAN_BLOCK points (lane audit-e-rest: was one GPU thread over
    # all n points per round)
    var d_lpart = ctx.enqueue_create_buffer[DType.int64](max(2 * nb, 2))
    var left = List[Int64](length=2, fill=Int64(n))
    var flip = False
    while left[0] > 0:  # driver-loop: over the rounds of the independent set (at most n)
        # the two state buffers alternate (each launch reads one and writes the other: never one buffer twice)
        if flip:
            ctx.enqueue_function[chem_bt_round_kernel](
                d_cnt.unsafe_ptr(), d_off.unsafe_ptr(), d_nbr.unsafe_ptr(), d_sb.unsafe_ptr(), d_sa.unsafe_ptr(),
                Int64(n), grid_dim=_grid(n), block_dim=CHEM_TPB,
            )
            ctx.enqueue_function[chem_bt_left_part_kernel](
                d_sa.unsafe_ptr(), d_lpart.unsafe_ptr(), Int64(n), Int64(nb), grid_dim=_grid(nb), block_dim=CHEM_TPB,
            )
            ctx.enqueue_function[chem_bt_left_top_kernel](d_lpart.unsafe_ptr(), Int64(nb), d_left.unsafe_ptr(),
                                                          grid_dim=1, block_dim=1)
        else:
            ctx.enqueue_function[chem_bt_round_kernel](
                d_cnt.unsafe_ptr(), d_off.unsafe_ptr(), d_nbr.unsafe_ptr(), d_sa.unsafe_ptr(), d_sb.unsafe_ptr(),
                Int64(n), grid_dim=_grid(n), block_dim=CHEM_TPB,
            )
            ctx.enqueue_function[chem_bt_left_part_kernel](
                d_sb.unsafe_ptr(), d_lpart.unsafe_ptr(), Int64(n), Int64(nb), grid_dim=_grid(nb), block_dim=CHEM_TPB,
            )
            ctx.enqueue_function[chem_bt_left_top_kernel](d_lpart.unsafe_ptr(), Int64(nb), d_left.unsafe_ptr(),
                                                          grid_dim=1, block_dim=1)
        ctx.enqueue_copy(dst_ptr=LP(unsafe_from_address=Int(left.unsafe_ptr())), src_buf=d_left)
        ctx.synchronize()
        flip = not flip
    # the final states: in d_sb after an odd number of rounds (flip True), else d_sa; copied once into d_s so every
    # later launch reads one named buffer
    var d_s = ctx.enqueue_create_buffer[DType.int32](n)
    if flip:
        ctx.enqueue_copy(dst_buf=d_s, src_buf=d_sb)
    else:
        ctx.enqueue_copy(dst_buf=d_s, src_buf=d_sa)
    var ps = d_s.unsafe_ptr()
    var d_owner = ctx.enqueue_create_buffer[DType.int32](n)
    var d_size = ctx.enqueue_create_buffer[DType.int32](n)
    var d_cstart = ctx.enqueue_create_buffer[DType.int32](n)
    var d_crank = ctx.enqueue_create_buffer[DType.int32](n)
    var d_members = ctx.enqueue_create_buffer[DType.int32](n)
    var d_starts = ctx.enqueue_create_buffer[DType.int32](n + 2)
    ctx.enqueue_function[chem_bt_owner_kernel](
        d_cnt.unsafe_ptr(), d_off.unsafe_ptr(), d_nbr.unsafe_ptr(), ps, d_owner.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_bt_size_kernel](
        d_cnt.unsafe_ptr(), d_off.unsafe_ptr(), d_nbr.unsafe_ptr(), ps, d_owner.unsafe_ptr(), d_size.unsafe_ptr(),
        Int64(n), grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_bt_start_kernel](
        d_cnt.unsafe_ptr(), ps, d_size.unsafe_ptr(), d_cstart.unsafe_ptr(), d_crank.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_bt_place_kernel](
        d_cnt.unsafe_ptr(), d_off.unsafe_ptr(), d_nbr.unsafe_ptr(), ps, d_owner.unsafe_ptr(), d_cstart.unsafe_ptr(),
        d_crank.unsafe_ptr(), d_members.unsafe_ptr(), d_starts.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=CHEM_TPB,
    )
    ctx.enqueue_function[chem_bt_end_kernel](d_left.unsafe_ptr(), d_starts.unsafe_ptr(), Int64(n),
                                             grid_dim=1, block_dim=1)
    ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=members_addr), src_buf=d_members)
    ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=starts_addr), src_buf=d_starts)
    ctx.synchronize()
    _ = d_x^
    _ = d_cnt^
    _ = d_off^
    _ = d_part^
    _ = d_total^
    _ = d_nbr^
    _ = d_sa^
    _ = d_sb^
    _ = d_s^
    _ = d_left^
    _ = d_owner^
    _ = d_size^
    _ = d_cstart^
    _ = d_crank^
    _ = d_members^
    _ = d_starts^
    _ = total^
    _ = left^
    _ = ctx^


def _dev_butina_reorder(ctx: DeviceContext, mut d_cnt: DeviceBuffer[DType.int64],
                        mut d_off: DeviceBuffer[DType.int64], mut d_nbr: DeviceBuffer[DType.int32],
                        n: Int, nb: Int, members_addr: Int, starts_addr: Int) raises:
    """RDKit's reordering=True on the device (chem/select.mojo, THE REORDERING SECTION): one cluster per round, the
    live counts and the arg-max in parallel, the take in one thread; the points left read back once per
    BUTINA_ROUNDS_A_WAIT rounds; members and starts downloaded once."""
    var d_taken = ctx.enqueue_create_buffer[DType.int32](n)
    var d_live = ctx.enqueue_create_buffer[DType.int64](n)
    var d_bv = ctx.enqueue_create_buffer[DType.int64](max(nb, 1))
    var d_bi = ctx.enqueue_create_buffer[DType.int32](max(nb, 1))
    var d_pick = ctx.enqueue_create_buffer[DType.int32](1)
    var d_state = ctx.enqueue_create_buffer[DType.int64](3)
    var d_members = ctx.enqueue_create_buffer[DType.int32](n)
    var d_starts = ctx.enqueue_create_buffer[DType.int32](n + 2)
    d_taken.enqueue_fill(Int32(0))
    var state = List[Int64](length=3, fill=Int64(0))
    state[0] = Int64(n)
    ctx.enqueue_copy(dst_buf=d_state, src_ptr=LP(unsafe_from_address=Int(state.unsafe_ptr())))
    while state[0] > 0:  # driver-loop: over the waits, BUTINA_ROUNDS_A_WAIT clusters each
        # a cluster takes one point at least, so no more than the points left are queued; a round past the last
        # cluster finds every point taken and writes nothing but the zero it leaves in state[0]
        for _ in range(min(BUTINA_ROUNDS_A_WAIT, Int(state[0]))):  # driver-loop: over the clusters (each opens from the live counts of the rest)
            ctx.enqueue_function[chem_bt_live_kernel](
                d_cnt.unsafe_ptr(), d_off.unsafe_ptr(), d_nbr.unsafe_ptr(), d_taken.unsafe_ptr(), d_live.unsafe_ptr(),
                Int64(n), grid_dim=_grid(n), block_dim=CHEM_TPB,
            )
            ctx.enqueue_function[chem_bt_pick_part_kernel](
                d_live.unsafe_ptr(), d_bv.unsafe_ptr(), d_bi.unsafe_ptr(), Int64(n), Int64(nb),
                grid_dim=_grid(nb), block_dim=CHEM_TPB,
            )
            ctx.enqueue_function[chem_bt_pick_top_kernel](d_bv.unsafe_ptr(), d_bi.unsafe_ptr(), Int64(nb),
                                                          d_pick.unsafe_ptr(), grid_dim=1, block_dim=1)
            ctx.enqueue_function[chem_bt_take_kernel](
                d_cnt.unsafe_ptr(), d_off.unsafe_ptr(), d_nbr.unsafe_ptr(), d_taken.unsafe_ptr(), d_pick.unsafe_ptr(),
                d_state.unsafe_ptr(), d_members.unsafe_ptr(), d_starts.unsafe_ptr(), grid_dim=1, block_dim=1,
            )
        ctx.enqueue_copy(dst_ptr=LP(unsafe_from_address=Int(state.unsafe_ptr())), src_buf=d_state)
        ctx.synchronize()
    ctx.enqueue_function[chem_bt_reorder_end_kernel](d_state.unsafe_ptr(), d_starts.unsafe_ptr(), Int64(n),
                                                     grid_dim=1, block_dim=1)
    ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=members_addr), src_buf=d_members)
    ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=starts_addr), src_buf=d_starts)
    ctx.synchronize()
    _ = d_taken^
    _ = d_live^
    _ = d_bv^
    _ = d_bi^
    _ = d_pick^
    _ = d_state^
    _ = d_members^
    _ = d_starts^
    _ = state^


def dev_maxmin(x_addr: Int, n: Int, width: Int, metric: Int, pick_size: Int, n_first: Int, picks_addr: Int,
               lent: Int = CHEM_LENT_NONE) raises:
    """`chem/select.mojo host_maxmin_into` on the device: the picks uploaded once (the first ones filled in), each
    pick a mark, an update per point, an arg-max per block and one fold (a driver loop over picks, nothing read
    back between them), the picks downloaded once."""
    if pick_size <= n_first or n == 0:
        return
    var ctx = process_ctx[_CHEM_DEVCTX_SLOT]()
    var word = select_word(metric, width)
    var d_x = _rows_up(ctx, x_addr, n, width, metric, lent)
    var nblocks = scan_blocks(n)
    var d_pm = ctx.enqueue_create_buffer[DType.float32](n)
    var d_pt = ctx.enqueue_create_buffer[DType.int32](n)
    var d_bv = ctx.enqueue_create_buffer[DType.float32](max(nblocks, 1))
    var d_bi = ctx.enqueue_create_buffer[DType.int32](max(nblocks, 1))
    var d_pp = ctx.enqueue_create_buffer[DType.int32](pick_size)
    ctx.enqueue_copy(dst_buf=d_pp, src_ptr=IP(unsafe_from_address=picks_addr))
    ctx.enqueue_function[chem_mm_init_kernel](d_pm.unsafe_ptr(), d_pt.unsafe_ptr(), Int64(n),
                                              grid_dim=_grid(n), block_dim=CHEM_TPB)
    var lo = 0
    var hi = n_first
    while hi < pick_size:  # driver-loop: over the picks
        ctx.enqueue_function[chem_mm_mark_kernel](d_pt.unsafe_ptr(), d_pp.unsafe_ptr(), Int64(lo), Int64(hi),
                                                  grid_dim=1, block_dim=1)
        ctx.enqueue_function[chem_mm_update_kernel](
            d_x.unsafe_ptr(), d_pm.unsafe_ptr(), d_pp.unsafe_ptr(), Int64(lo), Int64(hi), Int64(n), Int64(width),
            Int64(word), Int64(metric), grid_dim=_grid(n), block_dim=CHEM_TPB,
        )
        ctx.enqueue_function[chem_mm_block_kernel](
            d_pm.unsafe_ptr(), d_pt.unsafe_ptr(), d_bv.unsafe_ptr(), d_bi.unsafe_ptr(), Int64(n), Int64(nblocks),
            grid_dim=_grid(nblocks), block_dim=CHEM_TPB,
        )
        ctx.enqueue_function[chem_mm_top_kernel](d_bv.unsafe_ptr(), d_bi.unsafe_ptr(), Int64(nblocks),
                                                 d_pp.unsafe_ptr(), Int64(hi), grid_dim=1, block_dim=1)
        lo = hi
        hi += 1
    ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=picks_addr), src_buf=d_pp)
    ctx.synchronize()
    _ = d_x^
    _ = d_pm^
    _ = d_pt^
    _ = d_bv^
    _ = d_bi^
    _ = d_pp^
    _ = ctx^
