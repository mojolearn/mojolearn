# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The particle filters on the device (lane nf-particle-hmm, 2026-12-01). The arithmetic is seqmc/pf.mojo's
`pf_unit` and seqmc/reduce.mojo's row tree; the order of the steps is seqmc/pf_run.mojo `pf_drive`, the one the
host column runs, so the two columns write the same words.

ONE UPLOAD, ONE DOWNLOAD PER OUTPUT. The observations, the parameter block, the user plans and the table go up
once; every step runs on the device: one thread per particle (B N), per filter (B) or per scan chunk, and one per
(pair, column) for each level of the row trees. THE HOST, per call: the driver loops (time steps, tree levels) and
the launches; no value is read back until the end, so a filter's per-step decisions (to resample or not) are made
on the device from its own words. No host loop over particles or filters.

TWO SLABS (lane tfix3-a, 2026-12-06). Every float32 buffer of the request is an area of ONE device buffer (`fslab`)
and every int32 buffer an area of another (`islab`); the table holds each area's word offset, and the kernel takes
the two slab pointers as arguments (seqmc/pf.mojo `PfTab`). Was: one device buffer each and a table of their device
addresses, which the kernel turned back into pointers: an inttoptr into the generic address space, which Metal's AIR
does not have, so the Apple column read the wrong memory (test_seqmc_pf: flat weights, the two columns disagreed).
The same words are written in the same order; only the addressing changed.

Module state: the binding's DeviceContext slot (seqmc/hmm_device.mojo `_SEQ_DEVCTX_SLOT`), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from seqmc.arith import F32P, I32P, I64P
from seqmc.reduce import chunk_count
from seqmc.pf import (
    PF_SCRATCH, PT_X0, PT_X1, PT_LW, PT_A, PT_LETA, PT_E, PT_CDF, PT_TOT, PT_ANC, PT_SLAB, PT_MX, PT_LA, PT_RS,
    PT_LOGLT, PT_INC, PT_SP, PT_MEAN, PT_Y, PT_MP, PT_SCR, PT_OUT_LOGLTS, PT_OUT_ESS, PT_OUT_RS, PT_OUT_MEANS,
    PT_OUT_VARS, PT_OUT_X, PT_OUT_LW, PT_WORDS, PT_UT, PT_UO, PT_USCR, pf_unit, pf_tab, PT_OUT_ANC, PT_QSORT,
)
from seqmc.pf_qmc import pf_qmc_unit
from randstreams.qmc import QmcSent, QmcTable, QmcWP
from seqmc.pf_run import PfRequest, PfColumn, pf_drive, pf_prepare, pf_table_sizes, pf_sobol, pf_sorted_words
from seqmc.hmm_device import SEQ_TPB, _SEQ_DEVCTX_SLOT, grid_for, k_level, new_f, new_i
from seqmc.reduce import level_pairs


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def k_pf(op: Int32, count: Int32, t: Int32, cur: Int32, tab: I64P, fb: F32P, ib: I32P):
    var u = _tid()
    if u < Int(count):
        pf_unit(Int(op), u, Int(t), Int(cur), pf_tab(tab, fb, ib))


def k_pf_qmc(op: Int32, count: Int32, t: Int32, cur: Int32, tab: I64P, fb: F32P, ib: I32P, sobol: QmcWP):
    """The quasi-Monte Carlo steps, a kernel of their own: `k_pf` holds nothing of them."""
    var u = _tid()
    if u < Int(count):
        pf_qmc_unit(Int(op), u, Int(t), Int(cur), pf_tab(tab, fb, ib), sobol)


# ================================================================ the slabs' areas


def _up_into(ctx: DeviceContext, slab: DeviceBuffer[DType.float32], offset: Int, addr: Int, n: Int,
             mut held: List[DeviceBuffer[DType.float32]]) raises:
    """`n` host float32 words at `addr` into the slab's area at word `offset`, QUEUED (no wait): the view is kept in
    `held` and the host words must stay alive until the caller's one wait. Nothing when absent. (care-trees-stats:
    was one wait per copy, four per request; the caller now waits once after the last one.)"""
    if addr == 0 or n <= 0:
        return
    var view = slab.create_sub_buffer[DType.float32](offset, n)
    ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr))
    held.append(view^)


def _down_f_at(ctx: DeviceContext, slab: DeviceBuffer[DType.float32], offset: Int, n: Int, addr: Int,
               mut held: List[DeviceBuffer[DType.float32]]) raises:
    """Words [offset, offset + n) of the float32 slab into the host buffer at `addr`, QUEUED (no wait; the view kept
    in `held` until the caller's one wait: care-trees-stats, was one wait per output, seven per request)."""
    if n <= 0 or addr == 0:
        return
    var view = slab.create_sub_buffer[DType.float32](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    held.append(view^)


def _down_i_at(ctx: DeviceContext, slab: DeviceBuffer[DType.int32], offset: Int, n: Int, addr: Int,
               mut held: List[DeviceBuffer[DType.int32]]) raises:
    """Words [offset, offset + n) of the int32 slab into the host buffer at `addr`, QUEUED (`_down_f_at`'s rule)."""
    if n <= 0 or addr == 0:
        return
    var view = slab.create_sub_buffer[DType.int32](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    held.append(view^)


struct PfDevice(PfColumn, Movable):
    """The device column of one request: the two slabs and the table of their areas' word offsets (uploaded
    once)."""
    var ctx: DeviceContext
    var r: PfRequest
    var fslab: DeviceBuffer[DType.float32]
    var islab: DeviceBuffer[DType.int32]
    var tab: DeviceBuffer[DType.int64]
    var host_tab: List[Int64]
    var sobol: QmcTable
    var sobol_sent: QmcSent

    def __init__(out self, ctx: DeviceContext, r: PfRequest) raises:
        var units = r.b * r.n
        var steps = r.b * r.t
        var width = max(2, r.dx)
        var host_params = pf_prepare(r)
        var host_tab = List[Int64](length=PT_WORDS, fill=Int64(0))
        pf_table_sizes(r, host_tab)
        # the float32 areas, in slot order: the work and output buffers, then the inputs and the user programs'
        # plans and scratch (each area at least one word, as each buffer was)
        var sizes: List[Int] = [units * r.dx, units * r.dx, units, units, units, units, units,
                                r.b * chunk_count(r.n), units * width, r.b, r.b, r.b, r.b, r.b, r.b * r.dx,
                                units * PF_SCRATCH, steps, steps, steps * r.dx, steps * r.dx, units * r.dx, units,
                                steps * r.dy, len(host_params), r.user_tn, r.user_on, units * r.user_w]
        var slots: List[Int] = [PT_X0, PT_X1, PT_LW, PT_A, PT_LETA, PT_E, PT_CDF, PT_TOT, PT_SLAB, PT_MX, PT_LA,
                                PT_LOGLT, PT_INC, PT_SP, PT_MEAN, PT_SCR, PT_OUT_LOGLTS, PT_OUT_ESS, PT_OUT_MEANS,
                                PT_OUT_VARS, PT_OUT_X, PT_OUT_LW, PT_Y, PT_MP, PT_UT, PT_UO, PT_USCR]
        var total = 0
        for i in range(len(sizes)):  # small-loop(the twenty-seven float32 areas)
            host_tab[slots[i]] = Int64(total)
            total += max(sizes[i], 1)
        var fslab = new_f(ctx, total)
        # the int32 areas: the ancestors, the resampling flags, the published flags, and (task T17) store_history's
        # ancestors of every step (one word when the request does not keep them: never written then)
        # and the sorted entries of a quasi-Monte Carlo filter
        var isizes: List[Int] = [units, r.b, steps, steps * r.n if r.out_anc != 0 else 0, pf_sorted_words(r)]
        var islots: List[Int] = [PT_ANC, PT_RS, PT_OUT_RS, PT_OUT_ANC, PT_QSORT]
        var itotal = 0
        for i in range(len(isizes)):  # small-loop(the five int32 areas)
            host_tab[islots[i]] = Int64(itotal)
            itotal += max(isizes[i], 1)
        var islab = new_i(ctx, itotal)
        # the inputs, each into its area (one upload each, as before): the observations, the parameter block, the
        # user plans (UserStateSpace; absent plans stay unread: PT_HAS_UT / PT_HAS_UO)
        var views = List[DeviceBuffer[DType.float32]](capacity=4)
        try:
            _up_into(ctx, fslab, Int(host_tab[PT_Y]), r.y, steps * r.dy, views)
            _up_into(ctx, fslab, Int(host_tab[PT_MP]), Int(host_params.unsafe_ptr()), len(host_params), views)
            _up_into(ctx, fslab, Int(host_tab[PT_UT]), r.user_t, r.user_tn, views)
            _up_into(ctx, fslab, Int(host_tab[PT_UO]), r.user_o, r.user_on, views)
        except error:
            # reread (2026-12-08): an upload already queued reads host words (host_params, the caller's arrays): the
            # device finishes it before the raise lets them go
            try:
                ctx.synchronize()
            except:
                pass
            _ = len(host_params)
            _ = len(views)
            raise error^
        ctx.synchronize()  # the four queued uploads: one wait
        _ = len(host_params)  # alive until its upload above waited
        _ = views^
        var tab = transfer_upload_ptr[DType.int64](
            ctx, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(host_tab.unsafe_ptr())),
            PT_WORDS, PT_WORDS,
        )
        var sobol = pf_sobol(r)
        self.sobol_sent = sobol.on(ctx)  # its upload is queued: the table lives in this struct to the last wait
        self.sobol = sobol^
        self.ctx = ctx.copy()
        self.r = r.copy()
        self.fslab = fslab^
        self.islab = islab^
        self.tab = tab^
        self.host_tab = host_tab^

    def units(mut self, op: Int, count: Int, t: Int, cur: Int) raises:
        if count <= 0:
            return
        self.ctx.enqueue_function[k_pf](
            Int32(op), Int32(count), Int32(t), Int32(cur), self.tab.unsafe_ptr(), self.fslab.unsafe_ptr(),
            self.islab.unsafe_ptr(),
            grid_dim=(grid_for(count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )

    def qmc_units(mut self, op: Int, count: Int, t: Int, cur: Int) raises:
        if count <= 0:
            return
        self.ctx.enqueue_function[k_pf_qmc](
            Int32(op), Int32(count), Int32(t), Int32(cur), self.tab.unsafe_ptr(), self.fslab.unsafe_ptr(),
            self.islab.unsafe_ptr(), self.sobol_sent.words.unsafe_ptr(),
            grid_dim=(grid_for(count), 1, 1), block_dim=(SEQ_TPB, 1, 1),
        )

    def tree(mut self, width: Int, op: Int) raises:
        # PT_SLAB's area of the float32 slab (pointer arithmetic on the slab's device pointer, a kernel argument)
        var s = self.fslab.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(Int(self.host_tab[PT_SLAB]))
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
        """The outputs into the door's buffers (one download each, queued; ONE wait after the last: care-trees-stats,
        was a wait per output)."""
        var r = self.r.copy()
        var ctx = self.ctx.copy()
        var steps = r.b * r.t
        var units = r.b * r.n
        var fviews = List[DeviceBuffer[DType.float32]](capacity=6)
        var iviews = List[DeviceBuffer[DType.int32]](capacity=1)
        try:
            _down_f_at(ctx, self.fslab, Int(self.host_tab[PT_OUT_LOGLTS]), steps, r.out_loglts, fviews)
            _down_f_at(ctx, self.fslab, Int(self.host_tab[PT_OUT_ESS]), steps, r.out_ess, fviews)
            _down_i_at(ctx, self.islab, Int(self.host_tab[PT_OUT_RS]), steps, r.out_rs, iviews)
            _down_f_at(ctx, self.fslab, Int(self.host_tab[PT_OUT_MEANS]), steps * r.dx, r.out_means, fviews)
            _down_f_at(ctx, self.fslab, Int(self.host_tab[PT_OUT_VARS]), steps * r.dx, r.out_vars, fviews)
            _down_f_at(ctx, self.fslab, Int(self.host_tab[PT_OUT_X]), units * r.dx, r.out_x, fviews)
            _down_f_at(ctx, self.fslab, Int(self.host_tab[PT_OUT_LW]), units, r.out_lw, fviews)
            # task T17: store_history's ancestors (nothing when not kept: `_down_i_at` skips a 0 address)
            _down_i_at(ctx, self.islab, Int(self.host_tab[PT_OUT_ANC]), steps * r.n, r.out_anc, iviews)
        except error:
            # reread (2026-12-08): a download already queued writes the caller's host buffers: the device finishes it
            # before the raise hands them back to the caller
            try:
                ctx.synchronize()
            except:
                pass
            _ = len(fviews)
            _ = len(iviews)
            raise error^
        ctx.synchronize()
        _ = fviews^  # the views the queued copies read, kept past the wait
        _ = iviews^


def pf_device(r: PfRequest) raises:
    """RUN of a filtering request on the device (seqmc/pf_run.mojo `pf_host`, step for step)."""
    var ctx = process_ctx[_SEQ_DEVCTX_SLOT]()
    var col = PfDevice(ctx, r)
    pf_drive(col, r)
    col.publish()
    _ = col^
