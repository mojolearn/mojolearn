# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of x_neighbors/spatial_par.mojo (lane spatial-1, 2026-11-29): every stage's items across the
host's cores in chunks of a fixed work (x_neighbors/graph_host.mojo's rule: spatial_par's no-cross-read contract
makes the bits the ascending loop's), the same driver, so its bits are the device's by construction. The arena
plumbing is graph_host.mojo's `GraphCpu` (the same lists and copies); its stage chain is this module's."""
from std.memory import unsafe_memcpy
from x_neighbors.items import FP, IP
from x_neighbors.graph_par import GA, GExec, Lay, LP, FPU, IPU, LPU
from x_neighbors.graph_host import GP_ITEM_WORK, gp_host_grain, gp_item_work
from x_neighbors.spatial_par import (
    SP_NST, SpatialRequest, sp_item, sp_drive, SP_ZERO_I, SP_BOX_PART, SP_BOX_BLOCK, SP_KNN_KEYS, SP_RADIUS, SG_BOX3_PART,
    SG_KNN3, SG_RADIUS3, SD_BOX3_PART,
)
from x_neighbors.spatial_stats import SS_FIRST, SS_END, ss_item
from x_neighbors.spatial_par import SG_BASE, SG_END, SP_TRANSFORM_COSINE, sp_cosine
from x_neighbors.spatial_stats import SS_GRID_FIRST, SS_GRID_END
from x_neighbors.spatial_par import SD_BASE, SD_BOXW_PART, SD_END, SD_KNNW, SD_RADIUSW, SD_STAR
from x_neighbors.spatial_par import _width as sp_width
from x_neighbors.spatial_stats import SS_LATE_FIRST, SS_LATE_END
from x_neighbors.spatial_stats import SS_COND_FIRST, SS_COND_END, SS_PSORT_FIRST, SS_PSORT_END
from x_neighbors.graph_host import GraphCpu
from x_neighbors.spatial_autocorr import AutocorrRequest, sa_drive, SA_PSORT, W_N as SA_N, _w as sa_word
from x_neighbors.spatial_ripley import (
    RipleyRequest, rp_drive, RP_FG, RP_FG_SIM, RP_LPAIR, RP_LPAIR_SIM, RP_KROW, RP_KROW_SIM,
    RM_BASE, W_N as RP_N, W_K as RP_K, W_NOBS as RP_NOBS, _w as rp_word,
)
from x_neighbors.spatial_nhood import (
    NhoodRequest, nh_drive, CooccurRequest, co_drive, NH_PSORT, CO_ROWS, W_N as NH_N, _hw as nh_word, _cw as co_word,
)
from core.host_parallel import host_parallelize


comptime SD_STAR_WORK = 1 << 17
"""One 3-D Delaunay star (lane spatial-4): thousands of exact 512-bit predicates."""


@always_inline
def sp_item_work[S: Int](g: GA) -> Int:
    """The scalar operations of one item of spatial_par's stage S (read once a launch): graph_par's own stages as
    graph_host.mojo counts them, a block of the extent, a 3-D star, a point's look over its cells' neighbours."""
    comptime if S < SP_ZERO_I:
        return gp_item_work[S](g)
    elif S == SP_BOX_PART or S == SG_BOX3_PART or S == SD_BOX3_PART:
        return 4 * SP_BOX_BLOCK
    elif S == SD_STAR:
        return SD_STAR_WORK
    elif S == SP_KNN_KEYS or S == SP_RADIUS or S == SG_KNN3 or S == SG_RADIUS3:
        return 16 * GP_ITEM_WORK
    elif S == SD_BOXW_PART:
        return 4 * SP_BOX_BLOCK
    elif S == SD_KNNW or S == SD_RADIUSW:
        return 16 * GP_ITEM_WORK + 64 * sp_width[0](g)
    else:
        return GP_ITEM_WORK


@always_inline
def ss_item_work[S: Int](g: GA) -> Int:
    """The scalar operations of one item of the spatial statistics' stage S (read once a launch). Two stages sort a
    whole replicate of the n cells; seven hold a row against every cell or every point of its set (the sets' mean
    size); the others' items are a cell or an entry. The sizes are words of the stage's own parameters."""
    comptime if S == SA_PSORT:
        return 64 * max(sa_word(g, SA_N), 1)
    elif S == NH_PSORT:
        return 64 * max(nh_word(g, NH_N), 1)
    elif S == CO_ROWS:
        return 16 * max(co_word(g, NH_N), 4)
    elif S == RP_FG or S == RP_LPAIR or S == RP_KROW:
        return 24 * max(rp_word(g, RP_N) // max(rp_word(g, RP_K), 1), 4)
    elif S == RP_FG_SIM or S == RP_LPAIR_SIM or S == RP_KROW_SIM:
        return 24 * max(rp_word(g, RP_NOBS), 4)
    elif S >= RM_BASE and S < SS_LATE_END:  # ripley's stages of another metric: a point against its set (n4: the side)
        return 24 * max(rp_word(g, RP_NOBS) if g.n4 != 0 else rp_word(g, RP_N) // max(rp_word(g, RP_K), 1), 4)
    else:
        return GP_ITEM_WORK


def sp_host_run[S: Int](count: Int, g: GA):
    """Stage S's items 0 .. count - 1 on the host, across the cores (graph_host.gp_host_run's form)."""
    var work = sp_item_work[S](g)
    var grain = gp_host_grain(work)
    var tasks = (count + grain - 1) // grain
    if tasks <= 1:
        for t in range(count):  # one chunk: the items in ascending order on this thread
            sp_item[S](t, g)
        return

    def chunk(k: Int) {imm g, imm count, imm grain}:
        var lo = k * grain
        var hi = min(lo + grain, count)
        for t in range(lo, hi):  # the chunk's items in ascending order
            sp_item[S](t, g)

    host_parallelize(chunk, tasks, count * work)


def ss_host_run[S: Int](count: Int, g: GA):
    """The spatial statistics' stage S (lane spatial-2; x_neighbors/spatial_stats.mojo `ss_item`) on the host, in
    sp_host_run's form, its items' work by the stage (`ss_item_work`)."""
    var work = ss_item_work[S](g)
    var grain = gp_host_grain(work)
    var tasks = (count + grain - 1) // grain
    if tasks <= 1:
        for t in range(count):  # one chunk: the items in ascending order on this thread
            ss_item[S](t, g)
        return

    def chunk(k: Int) {imm g, imm count, imm grain}:
        var lo = k * grain
        var hi = min(lo + grain, count)
        for t in range(lo, hi):  # the chunk's items in ascending order
            ss_item[S](t, g)

    host_parallelize(chunk, tasks, count * work)


struct SpatialCpu(GExec):
    """The arenas as host lists."""
    var lf: List[Float32]
    var li: List[Int32]
    var ll: List[Int64]
    var llay: List[Int64]

    def __init__(out self):
        self.lf = List[Float32](length=1, fill=Float32(0))
        self.li = List[Int32](length=1, fill=Int32(0))
        self.ll = List[Int64](length=1, fill=Int64(0))
        self.llay = List[Int64](length=1, fill=Int64(0))

    def alloc(mut self, lay: Lay) raises -> GA:
        self.lf = List[Float32](length=max(lay.nf, 1), fill=Float32(0))
        self.li = List[Int32](length=max(lay.ni, 1), fill=Int32(0))
        self.ll = List[Int64](length=max(lay.nl, 1), fill=Int64(0))
        self.llay = lay.off.copy()
        return GA(
            FPU(unsafe_from_address=Int(self.lf.unsafe_ptr())),
            IPU(unsafe_from_address=Int(self.li.unsafe_ptr())),
            LPU(unsafe_from_address=Int(self.ll.unsafe_ptr())),
            LPU(unsafe_from_address=Int(self.llay.unsafe_ptr())),
            FPU(unsafe_from_address=Int(self.lf.unsafe_ptr())),
            0, 0, 0, 0, 0, 0, 0, 0, Float32(0), Float32(0),
        )

    def run(mut self, stage: Int, count: Int, g: GA) raises:
        # the chain leaves at its match (graph_host.mojo `run`)
        comptime for s in range(SP_NST):
            if stage == s:
                sp_host_run[s](count, g)
                return
        # lane spatial-2 (2026-11-29): the spatial statistics' stages, after every graph stage
        comptime for s in range(SS_FIRST, SS_END):
            if stage == s:
                ss_host_run[s](count, g)
                return
        # lane spatial-3 (2026-11-29): the 3-D and grid-coordinate graph stages, then the statistics'
        # grid stages, after every older stage (those leave the chains above at their match)
        comptime for s in range(SG_BASE, SG_END):
            if stage == s:
                sp_host_run[s](count, g)
                return
        comptime for s in range(SS_GRID_FIRST, SS_GRID_END):
            if stage == s:
                ss_host_run[s](count, g)
                return
        # lane spatial-4 (2026-11-29): the 3-D Delaunay stages, then the statistics' later stages, after every
        # older stage (those leave the chains above at their match)
        comptime for s in range(SD_BASE, SD_END):
            if stage == s:
                sp_host_run[s](count, g)
                return
        comptime for s in range(SS_LATE_FIRST, SS_LATE_END):
            if stage == s:
                ss_host_run[s](count, g)
                return
        # lane devices-gaps-a (2026-11-29): the permutation sort's stages, after every older chain (merge-wave-11:
        # after spatial-4's chains too)
        comptime for s in range(SS_PSORT_FIRST, SS_PSORT_END):
            if stage == s:
                ss_host_run[s](count, g)
                return
        comptime for s in range(SS_COND_FIRST, SS_COND_END):  # lane w1379
            if stage == s:
                ss_host_run[s](count, g)
                return

    def get_i(mut self, slot: Int, idx: Int) raises -> Int:
        return Int(self.li[Int(self.llay[slot]) + idx])

    def get_f(mut self, slot: Int, idx: Int) raises -> Float32:
        return self.lf[Int(self.llay[slot]) + idx]

    def get_is(mut self, slot: Int, count: Int) raises -> List[Int32]:
        var h = List[Int32](length=max(count, 1), fill=Int32(0))
        var o = Int(self.llay[slot])
        for k in range(count):  # driver-loop: over a control read of a few words
            h[k] = self.li[o + k]
        return h^

    def get_fs(mut self, slot: Int, count: Int) raises -> List[Float32]:
        var h = List[Float32](length=max(count, 1), fill=Float32(0))
        var o = Int(self.llay[slot])
        for k in range(count):  # driver-loop: over a control read of a few words
            h[k] = self.lf[o + k]
        return h^

    def up_f(mut self, slot: Int, addr: Int, count: Int) raises:
        if count > 0:
            unsafe_memcpy(dest=FP(unsafe_from_address=Int(self.lf.unsafe_ptr()) + 4 * Int(self.llay[slot])),
                          src=FP(unsafe_from_address=addr), count=count)

    def up_i(mut self, slot: Int, addr: Int, count: Int) raises:
        if count > 0:
            unsafe_memcpy(dest=IP(unsafe_from_address=Int(self.li.unsafe_ptr()) + 4 * Int(self.llay[slot])),
                          src=IP(unsafe_from_address=addr), count=count)

    def down_f(mut self, slot: Int, addr: Int, count: Int) raises:
        if count > 0:
            unsafe_memcpy(dest=FP(unsafe_from_address=addr),
                          src=FP(unsafe_from_address=Int(self.lf.unsafe_ptr()) + 4 * Int(self.llay[slot])),
                          count=count)

    def down_i(mut self, slot: Int, addr: Int, count: Int) raises:
        if count > 0:
            unsafe_memcpy(dest=IP(unsafe_from_address=addr),
                          src=IP(unsafe_from_address=Int(self.li.unsafe_ptr()) + 4 * Int(self.llay[slot])),
                          count=count)


def op_spatial_graph(request: SpatialRequest) raises:
    """`spatial_neighbors`' graph on the host column (spatial_par.sp_drive)."""
    var ex = SpatialCpu()
    sp_drive(ex, request)
    _ = ex^
    # lane spatial-3: transform='cosine' on graph_host's executor (spatial_par.sp_cosine)
    if request.transform == SP_TRANSFORM_COSINE:
        var gx = GraphCpu(0)
        sp_cosine(gx, request)
        _ = gx^


def op_spatial_autocorr(request: AutocorrRequest) raises:
    """`spatial_autocorr` on the host column (lane spatial-2; spatial_autocorr.sa_drive)."""
    var ex = SpatialCpu()
    sa_drive(ex, request)
    _ = ex^


def op_spatial_ripley(request: RipleyRequest) raises:
    """`ripley` on the host column (lane spatial-2; spatial_ripley.rp_drive)."""
    var ex = SpatialCpu()
    rp_drive(ex, request)
    _ = ex^


def op_spatial_nhood(request: NhoodRequest) raises:
    """`nhood_enrichment` on the host column (lane spatial-2; spatial_nhood.nh_drive)."""
    var ex = SpatialCpu()
    nh_drive(ex, request)
    _ = ex^


def op_spatial_cooccur(request: CooccurRequest) raises:
    """`co_occurrence` on the host column (lane spatial-2; spatial_nhood.co_drive)."""
    var ex = SpatialCpu()
    co_drive(ex, request)
    _ = ex^
