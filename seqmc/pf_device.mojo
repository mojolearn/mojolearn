# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The particle filters on the device (lane nf-particle-hmm, 2026-12-01). The arithmetic is seqmc/pf.mojo's
`pf_unit` and seqmc/reduce.mojo's row tree; the order of the steps is seqmc/pf_run.mojo `pf_drive`, the one the
host column runs, so the two columns write the same words.

ONE UPLOAD, ONE DOWNLOAD PER OUTPUT. The observations, the parameter block and the table of device addresses go up
once; every step runs on the device: one thread per particle (B N), per filter (B) or per scan chunk, and one per
(pair, column) for each level of the row trees. THE HOST, per call: the driver loops (time steps, tree levels) and
the launches; no value is read back until the end, so a filter's per-step decisions (to resample or not) are made
on the device from its own words. No host loop over particles or filters.

Module state: the binding's DeviceContext slot (seqmc/hmm_device.mojo `_SEQ_DEVCTX_SLOT`), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from seqmc.arith import F32P, I64P
from seqmc.reduce import chunk_count
from seqmc.pf import (
    PF_SCRATCH, PT_X0, PT_X1, PT_LW, PT_A, PT_LETA, PT_E, PT_CDF, PT_TOT, PT_ANC, PT_SLAB, PT_MX, PT_LA, PT_RS,
    PT_LOGLT, PT_INC, PT_SP, PT_MEAN, PT_Y, PT_MP, PT_SCR, PT_OUT_LOGLTS, PT_OUT_ESS, PT_OUT_RS, PT_OUT_MEANS,
    PT_OUT_VARS, PT_OUT_X, PT_OUT_LW, PT_WORDS, PT_UT, PT_UO, PT_USCR, pf_unit,
)
from seqmc.pf_run import PfRequest, PfColumn, pf_drive, pf_prepare, pf_table_sizes
from seqmc.hmm_device import (
    SEQ_TPB, _SEQ_DEVCTX_SLOT, grid_for, k_level, up_f, up_list, new_f, new_i, down_f, down_i,
)
from seqmc.reduce import level_pairs


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def k_pf(op: Int32, count: Int32, t: Int32, cur: Int32, tab: I64P):
    var u = _tid()
    if u < Int(count):
        pf_unit(Int(op), u, Int(t), Int(cur), tab)


struct PfDevice(PfColumn, Movable):
    """The device column of one request: the device buffers, and the table of their device addresses (uploaded
    once)."""
    var ctx: DeviceContext
    var r: PfRequest
    var bufs: List[DeviceBuffer[DType.float32]]
    var anc: DeviceBuffer[DType.int32]
    var rs: DeviceBuffer[DType.int32]
    var out_rs: DeviceBuffer[DType.int32]
    var y: DeviceBuffer[DType.float32]
    var params: DeviceBuffer[DType.float32]
    var ut: DeviceBuffer[DType.float32]
    var uo: DeviceBuffer[DType.float32]
    var uscr: DeviceBuffer[DType.float32]
    var tab: DeviceBuffer[DType.int64]
    var host_tab: List[Int64]

    def __init__(out self, ctx: DeviceContext, r: PfRequest) raises:
        var units = r.b * r.n
        var steps = r.b * r.t
        var width = max(2, r.dx)
        var host_params = pf_prepare(r)
        var params = up_list(ctx, host_params)
        var y = up_f(ctx, r.y, r.b * r.t * r.dy)
        var anc = new_i(ctx, units)
        var rs = new_i(ctx, r.b)
        var out_rs = new_i(ctx, steps)
        var bufs = List[DeviceBuffer[DType.float32]]()
        var host_tab = List[Int64](length=PT_WORDS, fill=Int64(0))
        pf_table_sizes(r, host_tab)
        # the work and output buffers, in slot order
        var sizes: List[Int] = [units * r.dx, units * r.dx, units, units, units, units, units,
                                r.b * chunk_count(r.n), units * width, r.b, r.b, r.b, r.b, r.b, r.b * r.dx,
                                units * PF_SCRATCH, steps, steps, steps * r.dx, steps * r.dx, units * r.dx, units]
        var slots: List[Int] = [PT_X0, PT_X1, PT_LW, PT_A, PT_LETA, PT_E, PT_CDF, PT_TOT, PT_SLAB, PT_MX, PT_LA,
                                PT_LOGLT, PT_INC, PT_SP, PT_MEAN, PT_SCR, PT_OUT_LOGLTS, PT_OUT_ESS, PT_OUT_MEANS,
                                PT_OUT_VARS, PT_OUT_X, PT_OUT_LW]
        for i in range(len(sizes)):  # small-loop(the twenty-two device buffers)
            bufs.append(new_f(ctx, sizes[i]))
        for i in range(len(slots)):  # small-loop(the twenty-two device buffers)
            host_tab[slots[i]] = Int64(Int(bufs[i].unsafe_ptr()))
        host_tab[PT_ANC] = Int64(Int(anc.unsafe_ptr()))
        host_tab[PT_RS] = Int64(Int(rs.unsafe_ptr()))
        host_tab[PT_OUT_RS] = Int64(Int(out_rs.unsafe_ptr()))
        host_tab[PT_Y] = Int64(Int(y.unsafe_ptr()))
        host_tab[PT_MP] = Int64(Int(params.unsafe_ptr()))
        # the user programs (UserStateSpace): the plans uploaded once, one scratch area per particle
        var ut = up_f(ctx, r.user_t, r.user_tn)
        var uo = up_f(ctx, r.user_o, r.user_on)
        var uscr = new_f(ctx, units * r.user_w)
        if r.user_t != 0:
            host_tab[PT_UT] = Int64(Int(ut.unsafe_ptr()))
        if r.user_o != 0:
            host_tab[PT_UO] = Int64(Int(uo.unsafe_ptr()))
        host_tab[PT_USCR] = Int64(Int(uscr.unsafe_ptr()))
        var tab = transfer_upload_ptr[DType.int64](
            ctx, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(host_tab.unsafe_ptr())),
            PT_WORDS, PT_WORDS,
        )
        _ = len(host_params)
        self.ctx = ctx.copy()
        self.r = r.copy()
        self.bufs = bufs^
        self.anc = anc^
        self.rs = rs^
        self.out_rs = out_rs^
        self.y = y^
        self.params = params^
        self.ut = ut^
        self.uo = uo^
        self.uscr = uscr^
        self.tab = tab^
        self.host_tab = host_tab^

    def units(mut self, op: Int, count: Int, t: Int, cur: Int) raises:
        if count <= 0:
            return
        self.ctx.enqueue_function[k_pf](
            Int32(op), Int32(count), Int32(t), Int32(cur), self.tab.unsafe_ptr(),
            grid_dim=(grid_for(count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )

    def tree(mut self, width: Int, op: Int) raises:
        var s = self.bufs[8].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()  # PT_SLAB, the ninth buffer
        var nb = self.r.b
        var n = self.r.n
        var step = 1
        while step < n:  # driver-loop: over the tree's levels (log2 N)
            var count = nb * level_pairs(n, step) * width
            self.ctx.enqueue_function[k_level](
                s, Int32(nb), Int32(n), Int32(width), Int32(step), Int32(op), Int32(count),
                grid_dim=(grid_for(count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
            )
            step *= 2

    def publish(mut self) raises:
        """The outputs into the door's buffers (one download each; waits)."""
        var r = self.r.copy()
        var ctx = self.ctx.copy()
        var steps = r.b * r.t
        var units = r.b * r.n
        down_f(ctx, self.bufs[16], steps, r.out_loglts)
        down_f(ctx, self.bufs[17], steps, r.out_ess)
        down_i(ctx, self.out_rs, steps, r.out_rs)
        down_f(ctx, self.bufs[18], steps * r.dx, r.out_means)
        down_f(ctx, self.bufs[19], steps * r.dx, r.out_vars)
        down_f(ctx, self.bufs[20], units * r.dx, r.out_x)
        down_f(ctx, self.bufs[21], units, r.out_lw)


def pf_device(r: PfRequest) raises:
    """RUN of a filtering request on the device (seqmc/pf_run.mojo `pf_host`, step for step)."""
    var ctx = process_ctx[_SEQ_DEVCTX_SLOT]()
    var col = PfDevice(ctx, r)
    pf_drive(col, r)
    col.publish()
    _ = col^
