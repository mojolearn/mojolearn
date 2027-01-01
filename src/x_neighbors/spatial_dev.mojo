# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of x_neighbors/spatial_par.mojo (lane spatial-1, 2026-11-29): every stage's items as threads
of one launch, the arenas resident on the device, launches in order on the lane's one stream. Only the driver's
control values (the extent, the exponent range, the counts, the two percentile order statistics) cross back;
the coordinates go up once and the two CSR outputs come down once. The arena plumbing is
x_neighbors/graph_dev.mojo's `GraphDev` (the same buffers and copies); its stage chain is this module's."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view
from core.device_room import device_room
from core.fold_x_device import fold_x_fill, fold_x_store_into
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from x_neighbors.items import FP, IP
from x_neighbors.device_ops import xn_ctx, _grid, _tid, BLOCK
from x_neighbors.graph_par import GA, GExec, Lay, LP
from x_neighbors.spatial_par import S_XY, SP_NST, SpatialRequest, sp_item, sp_drive
from x_neighbors.spatial_stats import SS_FIRST, SS_END, ss_item
from x_neighbors.spatial_par import SG_BASE, SG_END, SP_TRANSFORM_COSINE, sp_cosine
from x_neighbors.spatial_stats import SS_GRID_FIRST, SS_GRID_END
from x_neighbors.spatial_par import SD_BASE, SD_END
from x_neighbors.spatial_stats import SS_LATE_FIRST, SS_LATE_END
from x_neighbors.spatial_stats import SS_COND_FIRST, SS_COND_END, SS_PSORT_FIRST, SS_PSORT_END
from x_neighbors.graph_dev import GraphDev
from x_neighbors.spatial_autocorr import AutocorrRequest, sa_drive, sa_most
from x_neighbors.spatial_ripley import RipleyRequest, rp_drive, RP_BATCH_WORDS
from x_neighbors.spatial_nhood import NhoodRequest, nh_drive, nh_most, CooccurRequest, co_drive

#: the bytes of one word of a batch's bound (`sa_batch`, `nh_batch`): four, and as many again for the second slots of a
#: small batch's sort. A batch of simulations (`rp_batch`) has none: four
comptime _BATCH_WORD_BYTES = 8


def sp_kernel[S: Int](
    f: FP, i: IP, l: LP, lay: LP, a: FP,
    n0: Int64, n1: Int64, n2: Int64, n3: Int64, n4: Int64, n5: Int64, n6: Int64, n7: Int64,
    x0: Float32, x1: Float32, cnt: Int64,
):
    var t = _tid()
    if t < Int(cnt):
        sp_item[S](t, GA(f.unsafe_origin_cast[MutUntrackedOrigin](), i.unsafe_origin_cast[MutUntrackedOrigin](),
                         l.unsafe_origin_cast[MutUntrackedOrigin](), lay.unsafe_origin_cast[MutUntrackedOrigin](),
                         a.unsafe_origin_cast[MutUntrackedOrigin](), Int(n0), Int(n1), Int(n2), Int(n3), Int(n4),
                         Int(n5), Int(n6), Int(n7), x0, x1))


def ss_kernel[S: Int](
    f: FP, i: IP, l: LP, lay: LP, a: FP,
    n0: Int64, n1: Int64, n2: Int64, n3: Int64, n4: Int64, n5: Int64, n6: Int64, n7: Int64,
    x0: Float32, x1: Float32, cnt: Int64,
):
    """The spatial statistics' stage S (lane spatial-2; x_neighbors/spatial_stats.mojo `ss_item`), one item per
    thread, in sp_kernel's form."""
    var t = _tid()
    if t < Int(cnt):
        ss_item[S](t, GA(f.unsafe_origin_cast[MutUntrackedOrigin](), i.unsafe_origin_cast[MutUntrackedOrigin](),
                         l.unsafe_origin_cast[MutUntrackedOrigin](), lay.unsafe_origin_cast[MutUntrackedOrigin](),
                         a.unsafe_origin_cast[MutUntrackedOrigin](), Int(n0), Int(n1), Int(n2), Int(n3), Int(n4),
                         Int(n5), Int(n6), Int(n7), x0, x1))


struct SpatialDev(GExec):
    """The arenas on the device (no dense input: `a` is a one-word buffer)."""
    var ctx: DeviceContext
    var bf: DeviceBuffer[DType.float32]
    var bi: DeviceBuffer[DType.int32]
    var bl: DeviceBuffer[DType.int64]
    var blay: DeviceBuffer[DType.int64]
    var ba: DeviceBuffer[DType.float32]
    var off: List[Int64]
    var live: Bool
    #: the coordinates and the integer outputs are at device addresses (spatial_par `SpatialRequest.lent`), the caller's,
    #: whose queued work is done; each copy between them and the arenas is waited for here. The lender's run is on the
    #: structured solves' context, so such a call runs on it too: one context, and so one device and one stream, from the
    #: points to the values. (The lender is in another library and the request between the two is integers, which is why
    #: its memory comes as addresses: `_theirs` is where one becomes a buffer.)
    var lent: Bool

    def __init__(out self, lent: Bool = False) raises:
        self.lent = lent
        var ctx = process_ctx[STRUCTURED_CTX_SLOT]() if lent else xn_ctx()
        self.bf = ctx.enqueue_create_buffer[DType.float32](1)
        self.bi = ctx.enqueue_create_buffer[DType.int32](1)
        self.bl = ctx.enqueue_create_buffer[DType.int64](1)
        self.blay = ctx.enqueue_create_buffer[DType.int64](1)
        self.ba = ctx.enqueue_create_buffer[DType.float32](1)
        self.off = List[Int64]()
        self.live = False
        self.ctx = ctx^

    def _theirs[T: DType](self, addr: Int, count: Int) raises -> DeviceBuffer[T]:
        """The lender's `count` words at `addr` as a buffer that the lender goes on owning."""
        return device_view[T](self.ctx, addr, count)

    def _ga(mut self) -> GA:
        return GA(
            self.bf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            self.bi.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            self.bl.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            self.blay.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            self.ba.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            0, 0, 0, 0, 0, 0, 0, 0, Float32(0), Float32(0),
        )

    def alloc(mut self, lay: Lay) raises -> GA:
        # the previous arenas may still be read by queued launches
        if self.live:
            self.ctx.synchronize()
        self.live = True
        self.bf = self.ctx.enqueue_create_buffer[DType.float32](max(lay.nf, 1))
        self.bi = self.ctx.enqueue_create_buffer[DType.int32](max(lay.ni, 1))
        self.bl = self.ctx.enqueue_create_buffer[DType.int64](max(lay.nl, 1))
        self.blay = self.ctx.enqueue_create_buffer[DType.int64](max(len(lay.off), 1))
        self.off = lay.off.copy()
        self.ctx.enqueue_copy(dst_buf=self.blay, src_ptr=self.off.unsafe_ptr())
        self.ctx.synchronize()
        return self._ga()

    def run(mut self, stage: Int, count: Int, g: GA) raises:
        if count <= 0:
            return
        # the chain leaves at its match (graph_dev.mojo `run`)
        comptime for s in range(SP_NST):
            if stage == s:
                self.ctx.enqueue_function[sp_kernel[s]](
                    g.f.unsafe_origin_cast[MutAnyOrigin](), g.i.unsafe_origin_cast[MutAnyOrigin](),
                    g.l.unsafe_origin_cast[MutAnyOrigin](), g.lay.unsafe_origin_cast[MutAnyOrigin](),
                    g.a.unsafe_origin_cast[MutAnyOrigin](),
                    Int64(g.n0), Int64(g.n1), Int64(g.n2), Int64(g.n3), Int64(g.n4), Int64(g.n5), Int64(g.n6),
                    Int64(g.n7), g.x0, g.x1, Int64(count),
                    grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
                )
                return
        # lane spatial-2 (2026-11-29): the spatial statistics' stages, tested after every graph stage (the
        # graph's stages leave the chain above at their match and never reach these compares)
        comptime for s in range(SS_FIRST, SS_END):
            if stage == s:
                self.ctx.enqueue_function[ss_kernel[s]](
                    g.f.unsafe_origin_cast[MutAnyOrigin](), g.i.unsafe_origin_cast[MutAnyOrigin](),
                    g.l.unsafe_origin_cast[MutAnyOrigin](), g.lay.unsafe_origin_cast[MutAnyOrigin](),
                    g.a.unsafe_origin_cast[MutAnyOrigin](),
                    Int64(g.n0), Int64(g.n1), Int64(g.n2), Int64(g.n3), Int64(g.n4), Int64(g.n5), Int64(g.n6),
                    Int64(g.n7), g.x0, g.x1, Int64(count),
                    grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
                )
                return
        # lane spatial-3 (2026-11-29): the 3-D and grid-coordinate graph stages, then the statistics'
        # grid stages, after every older stage (those leave the chains above at their match)
        comptime for s in range(SG_BASE, SG_END):
            if stage == s:
                self.ctx.enqueue_function[sp_kernel[s]](
                    g.f.unsafe_origin_cast[MutAnyOrigin](), g.i.unsafe_origin_cast[MutAnyOrigin](),
                    g.l.unsafe_origin_cast[MutAnyOrigin](), g.lay.unsafe_origin_cast[MutAnyOrigin](),
                    g.a.unsafe_origin_cast[MutAnyOrigin](),
                    Int64(g.n0), Int64(g.n1), Int64(g.n2), Int64(g.n3), Int64(g.n4), Int64(g.n5), Int64(g.n6),
                    Int64(g.n7), g.x0, g.x1, Int64(count),
                    grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
                )
                return
        comptime for s in range(SS_GRID_FIRST, SS_GRID_END):
            if stage == s:
                self.ctx.enqueue_function[ss_kernel[s]](
                    g.f.unsafe_origin_cast[MutAnyOrigin](), g.i.unsafe_origin_cast[MutAnyOrigin](),
                    g.l.unsafe_origin_cast[MutAnyOrigin](), g.lay.unsafe_origin_cast[MutAnyOrigin](),
                    g.a.unsafe_origin_cast[MutAnyOrigin](),
                    Int64(g.n0), Int64(g.n1), Int64(g.n2), Int64(g.n3), Int64(g.n4), Int64(g.n5), Int64(g.n6),
                    Int64(g.n7), g.x0, g.x1, Int64(count),
                    grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
                )
                return
        # lane spatial-4 (2026-11-29): the 3-D Delaunay stages, then the statistics' later stages, after every
        # older stage (those leave the chains above at their match)
        comptime for s in range(SD_BASE, SD_END):
            if stage == s:
                self.ctx.enqueue_function[sp_kernel[s]](
                    g.f.unsafe_origin_cast[MutAnyOrigin](), g.i.unsafe_origin_cast[MutAnyOrigin](),
                    g.l.unsafe_origin_cast[MutAnyOrigin](), g.lay.unsafe_origin_cast[MutAnyOrigin](),
                    g.a.unsafe_origin_cast[MutAnyOrigin](),
                    Int64(g.n0), Int64(g.n1), Int64(g.n2), Int64(g.n3), Int64(g.n4), Int64(g.n5), Int64(g.n6),
                    Int64(g.n7), g.x0, g.x1, Int64(count),
                    grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
                )
                return
        comptime for s in range(SS_LATE_FIRST, SS_LATE_END):
            if stage == s:
                self.ctx.enqueue_function[ss_kernel[s]](
                    g.f.unsafe_origin_cast[MutAnyOrigin](), g.i.unsafe_origin_cast[MutAnyOrigin](),
                    g.l.unsafe_origin_cast[MutAnyOrigin](), g.lay.unsafe_origin_cast[MutAnyOrigin](),
                    g.a.unsafe_origin_cast[MutAnyOrigin](),
                    Int64(g.n0), Int64(g.n1), Int64(g.n2), Int64(g.n3), Int64(g.n4), Int64(g.n5), Int64(g.n6),
                    Int64(g.n7), g.x0, g.x1, Int64(count),
                    grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
                )
                return
        # lane devices-gaps-a (2026-11-29): the permutation sort's stages (x_neighbors/spatial_psort.mojo), after
        # every older chain (those stages leave above at their match; merge-wave-11: after spatial-4's chains too)
        comptime for s in range(SS_PSORT_FIRST, SS_PSORT_END):
            if stage == s:
                self.ctx.enqueue_function[ss_kernel[s]](
                    g.f.unsafe_origin_cast[MutAnyOrigin](), g.i.unsafe_origin_cast[MutAnyOrigin](),
                    g.l.unsafe_origin_cast[MutAnyOrigin](), g.lay.unsafe_origin_cast[MutAnyOrigin](),
                    g.a.unsafe_origin_cast[MutAnyOrigin](),
                    Int64(g.n0), Int64(g.n1), Int64(g.n2), Int64(g.n3), Int64(g.n4), Int64(g.n5), Int64(g.n6),
                    Int64(g.n7), g.x0, g.x1, Int64(count),
                    grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
                )
                return
        comptime for s in range(SS_COND_FIRST, SS_COND_END):  # lane w1379: after every older chain
            if stage == s:
                self.ctx.enqueue_function[ss_kernel[s]](
                    g.f.unsafe_origin_cast[MutAnyOrigin](), g.i.unsafe_origin_cast[MutAnyOrigin](),
                    g.l.unsafe_origin_cast[MutAnyOrigin](), g.lay.unsafe_origin_cast[MutAnyOrigin](),
                    g.a.unsafe_origin_cast[MutAnyOrigin](),
                    Int64(g.n0), Int64(g.n1), Int64(g.n2), Int64(g.n3), Int64(g.n4), Int64(g.n5), Int64(g.n6),
                    Int64(g.n7), g.x0, g.x1, Int64(count),
                    grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
                )
                return

    def get_i(mut self, slot: Int, idx: Int) raises -> Int:
        var h = List[Int32](unsafe_uninit_length=1)
        var sub = self.bi.create_sub_buffer[DType.int32](Int(self.off[slot]) + idx, 1)
        self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=sub)
        self.ctx.synchronize()
        _ = sub^
        return Int(h[0])

    def get_f(mut self, slot: Int, idx: Int) raises -> Float32:
        var h = List[Float32](unsafe_uninit_length=1)
        var sub = self.bf.create_sub_buffer[DType.float32](Int(self.off[slot]) + idx, 1)
        self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=sub)
        self.ctx.synchronize()
        _ = sub^
        return h[0]

    def get_is(mut self, slot: Int, count: Int) raises -> List[Int32]:
        var h = List[Int32](length=max(count, 1), fill=Int32(0))
        if count > 0:
            var sub = self.bi.create_sub_buffer[DType.int32](Int(self.off[slot]), count)
            self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=sub)
            self.ctx.synchronize()
            _ = sub^
        return h^

    def get_fs(mut self, slot: Int, count: Int) raises -> List[Float32]:
        var h = List[Float32](length=max(count, 1), fill=Float32(0))
        if count > 0:
            var sub = self.bf.create_sub_buffer[DType.float32](Int(self.off[slot]), count)
            self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=sub)
            self.ctx.synchronize()
            _ = sub^
        return h^

    def up_f(mut self, slot: Int, addr: Int, count: Int) raises:
        if count <= 0:
            return
        var sub = self.bf.create_sub_buffer[DType.float32](Int(self.off[slot]), count)
        if self.lent and slot == S_XY:
            var theirs = self._theirs[DType.float32](addr, count)
            self.ctx.enqueue_copy(dst_buf=sub, src_buf=theirs)
            self.ctx.synchronize()
            _ = theirs^
        else:
            # (lane w911: a negative word names a slot of the hand-off store, a function's points or values lent on the
            # device: one copy device to device, core/fold_x_device.mojo; a host address is uploaded as it was)
            fold_x_fill(self.ctx, sub, addr, count)
            self.ctx.synchronize()
        _ = sub^

    def up_i(mut self, slot: Int, addr: Int, count: Int) raises:
        if count <= 0:
            return
        if addr < 0:  # (edges found on the device: their hand-off slot, as `up_f`)
            var words = self.bi.create_sub_buffer[DType.float32](Int(self.off[slot]), count)
            fold_x_fill(self.ctx, words, addr, count)
            self.ctx.synchronize()
            _ = words^
            return
        var sub = self.bi.create_sub_buffer[DType.int32](Int(self.off[slot]), count)
        self.ctx.enqueue_copy(dst_buf=sub, src_ptr=IP(unsafe_from_address=addr))
        self.ctx.synchronize()
        _ = sub^

    def down_f(mut self, slot: Int, addr: Int, count: Int) raises:
        if count <= 0:
            return
        var sub = self.bf.create_sub_buffer[DType.float32](Int(self.off[slot]), count)
        if addr < 0:  # (lane w911a: an answer that stays on the device: its hand-off slot; waits)
            fold_x_store_into(self.ctx, addr, sub, count)
            return
        self.ctx.enqueue_copy(dst_ptr=FP(unsafe_from_address=addr), src_buf=sub)
        self.ctx.synchronize()
        _ = sub^

    def down_i(mut self, slot: Int, addr: Int, count: Int) raises:
        if count <= 0:
            return
        var sub = self.bi.create_sub_buffer[DType.int32](Int(self.off[slot]), count)
        if self.lent:
            var theirs = self._theirs[DType.int32](addr, count)
            self.ctx.enqueue_copy(dst_buf=theirs, src_buf=sub)
            self.ctx.synchronize()
            _ = theirs^
        elif addr < 0:  # (as `down_f`)
            fold_x_store_into(self.ctx, addr, self.bi.create_sub_buffer[DType.float32](Int(self.off[slot]), count), count)
        else:
            self.ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=addr), src_buf=sub)
            self.ctx.synchronize()
        _ = sub^


def op_spatial_graph(request: SpatialRequest) raises:
    """`spatial_neighbors`' graph on the device (spatial_par.sp_drive); lane spatial-3: transform='cosine' then
    runs graph_par's shared-neighbour merge on graph_dev's executor (spatial_par.sp_cosine)."""
    var ex = SpatialDev(request.lent)
    sp_drive(ex, request)
    _ = ex^
    if request.transform == SP_TRANSFORM_COSINE:
        var gx = GraphDev(0, 0)
        sp_cosine(gx, request)
        _ = gx^


def op_spatial_autocorr(request: AutocorrRequest) raises:
    """`spatial_autocorr` on the device (lane spatial-2; spatial_autocorr.sa_drive)."""
    var ex = SpatialDev()
    sa_drive(ex, request, device_room(ex.ctx, sa_most(request), _BATCH_WORD_BYTES))
    _ = ex^


def op_spatial_ripley(request: RipleyRequest) raises:
    """`ripley` on the device (lane spatial-2; spatial_ripley.rp_drive)."""
    var ex = SpatialDev()
    # (its bound is ROOM_LEAST bytes: no memory query, a check's bound alone makes it less)
    rp_drive(ex, request, device_room(ex.ctx, RP_BATCH_WORDS, 4))
    _ = ex^


def op_spatial_nhood(request: NhoodRequest) raises:
    """`nhood_enrichment` on the device (lane spatial-2; spatial_nhood.nh_drive)."""
    var ex = SpatialDev()
    nh_drive(ex, request, device_room(ex.ctx, nh_most(request), _BATCH_WORD_BYTES))
    _ = ex^


def op_spatial_cooccur(request: CooccurRequest) raises:
    """`co_occurrence` on the device (lane spatial-2; spatial_nhood.co_drive)."""
    var ex = SpatialDev()
    co_drive(ex, request)
    _ = ex^
