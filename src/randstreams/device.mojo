# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a random-stream request on the device (lane nf-randstreams, 2026-12-01): the GPU binding
(bindings/_mojolearn_x_randstreams.mojo) reads the door's words with `RsRequest.read` and runs the request here. One
device buffer for the output, the fill (randstreams/fill.mojo, randstreams/qmc.mojo: the same unit bodies the host
column runs), one copy into the door's host buffer, one wait. Every launch is one thread per unit: no host step
inside the draw.

Module state: this binding's DeviceContext slot (`_RS_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.ctx_key import ctx_cache_key
from core.host_predict_threads import host_list_ptr
from core.neural_context import process_ctx
from randstreams.fill import rs_fill_device, rs_fill_int_device, rs_permutation_device, RsF32P, RsI64P
from randstreams.qmc import QmcTable, qmc_fill_device
from randstreams.qmc_disk import DiskPlan, DiskState, disk_run_device
from randstreams.qmc_improve import qmc_improve_device
from randstreams.qmc_laws import LawRun, LawU64P, law_run_device
from randstreams.run import RsRequest, RS_RUN_DRAW, RS_RUN_IMPROVE, RS_RUN_INT, RS_RUN_PERM
from randstreams.fill import RS_NORMAL
from randstreams.draws import (
    RsDraw, RsU32P, RsU64P, RSD_TPB, RSD_BETA, RSD_BINOMIAL, RSD_POISSON, RSD_STANDARD_T, RSD_LOGNORMAL,
    RSD_CHOICE_INT, RSD_CHOICE_CDF, RSD_CHOICE_PERM, RSD_OP_ELEMENT, RSD_OP_DIRICHLET, RSD_OP_MVN, RSD_OP_WEIGHTED,
    rsd_element_kernel, rsd_dirichlet_kernel, rsd_mvn_kernel, rsd_key_kernel, rsd_widen_kernel, rsd_gather_kernel,
    rsd_grid, rsd_word, rsd_element_units,
)
from core.stable_radix_sort import stable_radix_sort_pairs_u32, stable_radix_counts_len, stable_radix_bsum_len

#: This binding's process DeviceContext slot (one per tier, as every binding names its own).
comptime _RS_DEVCTX_SLOT = (
    "MojolearnRandstreamsContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnRandstreamsContextFastV1"
)
#: optimize/device.mojo OPT_CTX_SLOT, by name: that module is above this one
comptime _QUAD_DEVCTX_SLOT = (
    "MojolearnOptimizeContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnOptimizeContextFastV1"
)


def rs_run_device(address: Int, count: Int) raises:
    """RUN of a request on the device column."""
    var q = RsRequest.read(address, count)
    var ctx = process_ctx[_RS_DEVCTX_SLOT]()
    if q.op == RS_RUN_DRAW:
        var buf = ctx.enqueue_create_buffer[DType.float32](max(q.n, 1))
        var bp = RsF32P(unsafe_from_address=Int(buf.unsafe_ptr()))
        rs_fill_device(ctx, bp, q.n, q.rs(), q.first, q.kind, q.a, q.b)
        if q.n > 0:
            var view = buf.create_sub_buffer[DType.float32](0, q.n)
            ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.out), src_buf=view)
            ctx.synchronize()
            _ = view^
        _ = buf^
    elif q.op == RS_RUN_INT or q.op == RS_RUN_PERM:
        var buf = ctx.enqueue_create_buffer[DType.int64](max(q.n, 1))
        var bp = RsI64P(unsafe_from_address=Int(buf.unsafe_ptr()))
        if q.op == RS_RUN_INT:
            rs_fill_int_device(ctx, bp, q.n, q.rs(), q.first, q.low, q.width)
        else:
            rs_permutation_device(ctx, bp, q.n, q.rs())
        if q.n > 0:
            var view = buf.create_sub_buffer[DType.int64](0, q.n)
            ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=q.out), src_buf=view)
            ctx.synchronize()
            _ = view^
        _ = buf^
    elif q.op == RS_RUN_IMPROVE:
        var count_out = q.n * q.d
        if count_out == 0:
            return
        var points = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.out)
        var buf = ctx.enqueue_create_buffer[DType.float32](count_out)
        ctx.enqueue_copy(dst_buf=buf, src_ptr=points)
        qmc_improve_device(ctx, q.kind, buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), q.n, q.d, q.seed, q.first)
        ctx.enqueue_copy(dst_ptr=points, src_buf=buf)
        ctx.synchronize()
        _ = buf^
    else:
        raise Error("RuntimeError: unknown randstreams request " + String(q.op))


def points_run_on_device(table: QmcTable, first: Int, n: Int, mut values: List[Float32]) raises:
    """RUN of one draw of an engine: points first .. first + n - 1 of the table's sequence into `values`, n d of them (at
    least one), one copy home (lane w793)."""
    var ctx = process_ctx[_RS_DEVCTX_SLOT]()
    var buf = ctx.enqueue_create_buffer[DType.float32](n * table.d)
    qmc_fill_device(ctx, table, UInt64(first), n, buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    ctx.enqueue_copy(dst_ptr=host_list_ptr(values), src_buf=buf)
    ctx.synchronize()
    _ = buf^


def table_place_on_device(mut table: QmcTable) raises:
    """An engine's table on this family's device context, where every draw of the engine reads it (lanes w793, w796). Once per
    engine, at its first draw."""
    table.place(process_ctx[_RS_DEVCTX_SLOT]())


def table_place_for_quad(mut table: QmcTable) raises:
    """The same on the optimize family's context, which integrate.qmc_quad draws on (optimize/device.mojo OPT_CTX_SLOT, the
    same process slot by its name); nothing where it is there already. Once per engine."""
    var ctx = process_ctx[_QUAD_DEVCTX_SLOT]()
    if not table.placed or table.key != ctx_cache_key(ctx):
        table.place(ctx)


def law_run_on_device(r: LawRun, table: QmcTable, dst: LawU64P) raises:
    """RUN of one MultivariateNormalQMC or MultinomialQMC call (randstreams/qmc_laws.mojo; audit w769)."""
    law_run_device(process_ctx[_RS_DEVCTX_SLOT](), r, table, dst)


def disk_run_on_device(plan: DiskPlan, mut state: DiskState, want: Float64) raises:
    """RUN of one PoissonDisk call (randstreams/qmc_disk.mojo; audit w769)."""
    disk_run_device(process_ctx[_RS_DEVCTX_SLOT](), plan, state, want)


# ---------------------------------------------------------------- RandomStream's parameterised draws (lane w530-t18)
# randstreams/draws.mojo: the same unit bodies the host column runs, one per thread, the draw kind a compile-time
# parameter of the kernel. The call's parameters, consts and tables are uploaded once; the outputs come home in one
# copy each and one wait. The weighted choice sorts its keys with the family-free stable radix sort
# (core/stable_radix_sort.mojo: integer work only, the order (key, index) that the host's stable sort gives).


def _rsd_upload_f32(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    """A float32 list on the device (one word when empty: no unit reads it)."""
    var buf = ctx.enqueue_create_buffer[DType.float32](max(len(values), 1))
    if len(values) > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=MutPointer[Float32, MutUntrackedOrigin](
            unsafe_from_address=Int(values.unsafe_ptr())))
    return buf^


def _rsd_upload_i64(ctx: DeviceContext, values: List[Int64]) raises -> DeviceBuffer[DType.int64]:
    """An int64 list on the device (one word when empty: no unit reads it)."""
    var buf = ctx.enqueue_create_buffer[DType.int64](max(len(values), 1))
    if len(values) > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=Int(values.unsafe_ptr())))
    return buf^


def _rsd_element_device[KIND: Int](ctx: DeviceContext, q: RsDraw, dst: RsF32P, dsti: RsI64P) raises:
    var units = rsd_element_units(q)
    if units <= 0:
        return
    var p0 = _rsd_upload_f32(ctx, q.p0)
    var p1 = _rsd_upload_f32(ctx, q.p1)
    var c0 = _rsd_upload_f32(ctx, q.c0)
    var c1 = _rsd_upload_f32(ctx, q.c1)
    # (audit w560a) the WIDE form's axis words (randstreams/draws.mojo module note BROADCASTING): 1 + 3R words, the
    # parameters staying their own size on the device
    var axes = _rsd_upload_i64(ctx, q.axes)
    var s = q.rs()
    if len(q.axes) > 0:
        ctx.enqueue_function[rsd_element_kernel[KIND, True]](
            dst, dsti, Int64(q.n), Int64(units),
            rsd_word(s.seed_lo), rsd_word(s.seed_hi), rsd_word(s.stream_lo), rsd_word(s.stream_hi),
            Int64(q.oc), Int64(q.orows),
            RsF32P(unsafe_from_address=Int(p0.unsafe_ptr())), Int64(q.r0), Int64(q.k0),
            RsF32P(unsafe_from_address=Int(p1.unsafe_ptr())), Int64(q.r1), Int64(q.k1),
            RsF32P(unsafe_from_address=Int(c0.unsafe_ptr())), RsF32P(unsafe_from_address=Int(c1.unsafe_ptr())),
            q.pop.cast[DType.int64](), Int32(q.h), RsI64P(unsafe_from_address=Int(axes.unsafe_ptr())),
            grid_dim=(rsd_grid(units), 1, 1), block_dim=(RSD_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[rsd_element_kernel[KIND, False]](
            dst, dsti, Int64(q.n), Int64(units),
            rsd_word(s.seed_lo), rsd_word(s.seed_hi), rsd_word(s.stream_lo), rsd_word(s.stream_hi),
            Int64(q.oc), Int64(q.orows),
            RsF32P(unsafe_from_address=Int(p0.unsafe_ptr())), Int64(q.r0), Int64(q.k0),
            RsF32P(unsafe_from_address=Int(p1.unsafe_ptr())), Int64(q.r1), Int64(q.k1),
            RsF32P(unsafe_from_address=Int(c0.unsafe_ptr())), RsF32P(unsafe_from_address=Int(c1.unsafe_ptr())),
            q.pop.cast[DType.int64](), Int32(q.h), RsI64P(unsafe_from_address=Int(axes.unsafe_ptr())),
            grid_dim=(rsd_grid(units), 1, 1), block_dim=(RSD_TPB, 1, 1),
        )
    ctx.synchronize()  # the parameter buffers are read by the launch: named again after it
    _ = p0^
    _ = p1^
    _ = c0^
    _ = c1^
    _ = axes^


def rsd_run_device(q: RsDraw) raises:
    """RUN of one parameterised draw on the device column (randstreams/draws.mojo module note)."""
    var ctx = process_ctx[_RS_DEVCTX_SLOT]()
    var s = q.rs()
    var m = q.index_count()
    var nf = 0
    if q.op == RSD_OP_DIRICHLET or q.op == RSD_OP_MVN:
        nf = q.n * q.k
    elif q.op == RSD_OP_ELEMENT and (q.kind == RSD_BETA or q.kind == RSD_STANDARD_T or q.kind == RSD_LOGNORMAL):
        nf = q.n
    var outf = ctx.enqueue_create_buffer[DType.float32](max(nf, 1))
    var outi = ctx.enqueue_create_buffer[DType.int64](max(m, 1))
    var fp = RsF32P(unsafe_from_address=Int(outf.unsafe_ptr()))
    var ip = RsI64P(unsafe_from_address=Int(outi.unsafe_ptr()))
    if q.op == RSD_OP_ELEMENT:
        if q.kind == RSD_BETA:
            _rsd_element_device[RSD_BETA](ctx, q, fp, ip)
        elif q.kind == RSD_BINOMIAL:
            _rsd_element_device[RSD_BINOMIAL](ctx, q, fp, ip)
        elif q.kind == RSD_POISSON:
            _rsd_element_device[RSD_POISSON](ctx, q, fp, ip)
        elif q.kind == RSD_STANDARD_T:
            _rsd_element_device[RSD_STANDARD_T](ctx, q, fp, ip)
        elif q.kind == RSD_LOGNORMAL:
            _rsd_element_device[RSD_LOGNORMAL](ctx, q, fp, ip)
        elif q.kind == RSD_CHOICE_INT:
            _rsd_element_device[RSD_CHOICE_INT](ctx, q, fp, ip)
        elif q.kind == RSD_CHOICE_CDF:
            _rsd_element_device[RSD_CHOICE_CDF](ctx, q, fp, ip)
        elif q.kind == RSD_CHOICE_PERM:
            _rsd_element_device[RSD_CHOICE_PERM](ctx, q, fp, ip)
        else:
            raise Error("RuntimeError: randstreams: unknown draw kind " + String(q.kind))
    elif q.op == RSD_OP_DIRICHLET:
        if nf > 0:
            var alpha = _rsd_upload_f32(ctx, q.p0)
            var consts = _rsd_upload_f32(ctx, q.c0)
            ctx.enqueue_function[rsd_dirichlet_kernel](
                fp, Int64(q.n), Int64(q.k),
                rsd_word(s.seed_lo), rsd_word(s.seed_hi), rsd_word(s.stream_lo), rsd_word(s.stream_hi),
                RsF32P(unsafe_from_address=Int(alpha.unsafe_ptr())),
                RsF32P(unsafe_from_address=Int(consts.unsafe_ptr())),
                grid_dim=(rsd_grid(q.n), 1, 1), block_dim=(RSD_TPB, 1, 1),
            )
            ctx.synchronize()
            _ = alpha^
            _ = consts^
    elif q.op == RSD_OP_MVN:
        if nf > 0:
            var z = ctx.enqueue_create_buffer[DType.float32](nf)
            var zp = RsF32P(unsafe_from_address=Int(z.unsafe_ptr()))
            rs_fill_device(ctx, zp, nf, s, UInt64(0), RS_NORMAL, Float32(0.0), Float32(1.0))
            var mean = _rsd_upload_f32(ctx, q.p0)
            var factor = _rsd_upload_f32(ctx, q.p1)
            ctx.enqueue_function[rsd_mvn_kernel](
                fp, Int64(nf), Int64(q.k), RsF32P(unsafe_from_address=Int(mean.unsafe_ptr())),
                RsF32P(unsafe_from_address=Int(factor.unsafe_ptr())), zp,
                grid_dim=(rsd_grid(nf), 1, 1), block_dim=(RSD_TPB, 1, 1),
            )
            ctx.synchronize()
            _ = z^
            _ = mean^
            _ = factor^
    elif q.op == RSD_OP_WEIGHTED:
        var pop = q.n
        if pop > 0 and m > 0:
            var keys = ctx.enqueue_create_buffer[DType.uint32](pop)
            var vals = ctx.enqueue_create_buffer[DType.uint32](pop)
            var tkeys = ctx.enqueue_create_buffer[DType.uint32](pop)
            var tvals = ctx.enqueue_create_buffer[DType.uint32](pop)
            var counts = ctx.enqueue_create_buffer[DType.int32](stable_radix_counts_len(pop))
            var bsum = ctx.enqueue_create_buffer[DType.int32](stable_radix_bsum_len(pop))
            var logp = _rsd_upload_f32(ctx, q.p0)
            ctx.enqueue_function[rsd_key_kernel](
                RsU32P(unsafe_from_address=Int(keys.unsafe_ptr())), RsU32P(unsafe_from_address=Int(vals.unsafe_ptr())),
                Int64(pop), rsd_word(s.seed_lo), rsd_word(s.seed_hi), rsd_word(s.stream_lo), rsd_word(s.stream_hi),
                RsF32P(unsafe_from_address=Int(logp.unsafe_ptr())),
                grid_dim=(rsd_grid(pop), 1, 1), block_dim=(RSD_TPB, 1, 1),
            )
            stable_radix_sort_pairs_u32(ctx, pop, 32, keys, vals, tkeys, tvals, counts, bsum)
            ctx.enqueue_function[rsd_widen_kernel](
                ip, RsU32P(unsafe_from_address=Int(vals.unsafe_ptr())), Int64(m),
                grid_dim=(rsd_grid(m), 1, 1), block_dim=(RSD_TPB, 1, 1),
            )
            ctx.synchronize()
            _ = keys^
            _ = vals^
            _ = tkeys^
            _ = tvals^
            _ = counts^
            _ = bsum^
            _ = logp^
    else:
        raise Error("RuntimeError: randstreams: unknown draw operation " + String(q.op))
    var total = q.gathered()
    if total > 0:
        var src = ctx.enqueue_create_buffer[DType.uint64](len(q.gather))
        ctx.enqueue_copy(dst_buf=src, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](
            unsafe_from_address=Int(q.gather.unsafe_ptr())))
        var words = ctx.enqueue_create_buffer[DType.uint64](total)
        # (audit w560a) the answer in a's own element type (q.esize bytes an element), written by the gather here,
        # never narrowed on the host after the download
        var wp = RsU64P(unsafe_from_address=Int(words.unsafe_ptr()))
        var sp = RsU64P(unsafe_from_address=Int(src.unsafe_ptr()))
        if q.esize == 4:
            ctx.enqueue_function[rsd_gather_kernel[4]](
                wp, Int64(total), Int64(m), Int64(q.inner), q.pop.cast[DType.int64](), ip, sp,
                grid_dim=(rsd_grid(total), 1, 1), block_dim=(RSD_TPB, 1, 1),
            )
        elif q.esize == 2:
            ctx.enqueue_function[rsd_gather_kernel[2]](
                wp, Int64(total), Int64(m), Int64(q.inner), q.pop.cast[DType.int64](), ip, sp,
                grid_dim=(rsd_grid(total), 1, 1), block_dim=(RSD_TPB, 1, 1),
            )
        elif q.esize == 1:
            ctx.enqueue_function[rsd_gather_kernel[1]](
                wp, Int64(total), Int64(m), Int64(q.inner), q.pop.cast[DType.int64](), ip, sp,
                grid_dim=(rsd_grid(total), 1, 1), block_dim=(RSD_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[rsd_gather_kernel[8]](
                wp, Int64(total), Int64(m), Int64(q.inner), q.pop.cast[DType.int64](), ip, sp,
                grid_dim=(rsd_grid(total), 1, 1), block_dim=(RSD_TPB, 1, 1),
            )
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=q.outw), src_buf=words)
        ctx.synchronize()
        _ = src^
        _ = words^
    var fview = outf.create_sub_buffer[DType.float32](0, max(nf, 1))
    var iview = outi.create_sub_buffer[DType.int64](0, max(m, 1))
    if nf > 0 and q.outf != 0:
        ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.outf), src_buf=fview)
    if m > 0 and q.outi != 0:
        ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=q.outi), src_buf=iview)
    ctx.synchronize()
    _ = fview^
    _ = iview^
    _ = outf^
    _ = outi^
