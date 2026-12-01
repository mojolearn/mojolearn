# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the chem family (lane nf-chem, 2026-12-01): chem/graph.mojo, chem/morgan.mojo,
chem/paths.mojo and chem/descriptors.mojo's items as threads, one molecule per thread ("GPU for thousands at once":
a batch of molecules fills the device; a molecule's own walk is short and sequential by nature). Each operation
uploads the packed graph once, runs its launches in order on this binding's stream and downloads its output; only
the Morgan workspace total crosses back between launches, because the workspace is sized by it.

THE SAME ITEMS AS THE HOST (chem/chem_host.mojo), so both columns write the same words: every value here is an
integer but the descriptors' two weights and TPSA, whose float steps are each rounded once in a stated order.

Module state: this binding's DeviceContext slot (`_CHEM_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_neighbors.fp_cells import FP, IP, BP
from chem.graph import GL, UP, prepare_item
from chem.scan import LP, scan_blocks, scan_part_item, scan_top_item, scan_fill_item
from chem.morgan import morgan_words_item, morgan_item
from chem.paths import path_item
from chem.descriptors import DESC_COUNT, descriptor_item

comptime CHEM_TPB = 64
"""Threads per block. One thread walks one molecule (tens of atoms, a few hundred word reads), so a small block
keeps a ragged batch's slow molecules from holding a large block; a cost rule over the work per thread."""

#: This binding's process DeviceContext slot (one per tier, as every binding names its own).
comptime _CHEM_DEVCTX_SLOT = (
    "MojolearnChemContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnChemContextFastV1"
)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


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


def chem_morgan_kernel(
    g: IP, w: IP, inv: UP, ws: UP, boff: LP, bits: BP, counts: UP, m_: Int64, a_: Int64, b_: Int64,
    radius_: Int64, fp_size_: Int64, count_: Int64, redundant_: Int64,
):
    var t = _tid()
    if t < Int(m_):
        morgan_item(t, g, w, GL(Int(m_), Int(a_), Int(b_)), Int(radius_), Int(fp_size_), Int(count_),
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


def _graph_up(ctx: DeviceContext, g_addr: Int, l: GL) raises -> DeviceBuffer[DType.int32]:
    var buf = ctx.enqueue_create_buffer[DType.int32](l.graph_words())
    ctx.enqueue_copy(dst_buf=buf, src_ptr=IP(unsafe_from_address=g_addr))
    return buf^


def dev_morgan(g_addr: Int, l: GL, radius: Int, fp_size: Int, count: Int, redundant: Int, out_addr: Int) raises:
    """`chem_host.host_morgan` on the device: prepare, the workspace sizes and their scan (the total read back
    once), then one thread per molecule."""
    var ctx = process_ctx[_CHEM_DEVCTX_SLOT]()
    var n = l.m
    var d_g = _graph_up(ctx, g_addr, l)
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
    ctx.enqueue_function[chem_morgan_kernel](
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
    var d_g = _graph_up(ctx, g_addr, l)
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
    var d_g = _graph_up(ctx, g_addr, l)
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
