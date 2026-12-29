# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Adam / AdamW with amsgrad=True in a GPU library: the whole step (lane fast-kernels2, 2026-12-07; cut out of
training/optimizer_public.mojo by lane w703c, which added `_device_step`; both modes since lane w1047a). The optimizer
table's step entry (training/optimizer_kernels_gpu.mojo) takes `amsgrad_public_step` for a request with `amsgrad` set. The
kernel is training/amsgrad_kernel.mojo, the element update and its host scalars, each mode's own, sequence/
opt_torch_body.mojo; the CPU column's step is training/host/amsgrad_host.mojo.

TWO FORMS, one kernel. `amsgrad_public_step`'s own body steps the caller's host arrays, over several optimizer devices
by splitting the values (`_sharded_step`, lane w1065). `_device_step` steps parameters
that are on the device: the caller's CUDA / ROCm tensors (`caller_device`), updated where they lie with no copy, or the
slot's own after params_to_device (`p_dev`). Its max_exp_avg_sq is the slot's `x` (n_total floats, one more resident
buffer beside the moments), read and written by the same launch."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_plan import DevicePlan
from core.driver_device_ctx import MULTI_GPU_DRIVER_CTX, driver_caller_device, driver_rank_ctx  # lane w1065
from core.host_parallel import host_parallelize
from core.hostptr import copy_f32
from core.step_words import StepInt32s
from training.accumulate_multi_gpu import parallel_accumulate_host
from training.amsgrad_kernel import AMSGRAD_TPB, adam_amsgrad_kernel, amsgrad_grid_for
from sequence.opt_torch_body import amsgrad_element_scalars, amsgrad_step_scalars
from training.optimizer_public import (
    OPT_POOL, _caller_view, _on_device, _open_slot, _single_device, opt_dev_pair, public_clip, public_clip_device,
    vmax_held, vmax_put,
)
from training.optimizer_public_common import (
    F32P, Flat, GRADS_HOST, GRADS_RESIDENT, I32P, OptHyper, PublicStep, PublicStepOut, gather, registry_check, scatter,
    sizes_check, stack_microbatches, step_lr,
)
from training.samba_ops import samba_accumulate_device


def _slot_x(ctx: DeviceContext, h: Int, n: Int, vmax_addr: Int) raises:
    """The slot's max_exp_avg_sq on the device: its first amsgrad step sizes it and uploads the member's words (zeros, or
    a checkpoint loaded before the slot took it) ONCE; every later step reads and writes it in place. The member's words
    are read by a queued copy: the step's one wait covers them."""
    if not vmax_held(h, n):
        vmax_put(ctx, h, n, vmax_addr)


def _grads_into_slot(ctx: DeviceContext, req: PublicStep, h: Int) raises:
    """The step's gradients into the slot's gradient buffer, when they are not device tensors: the clause 9.2 tree of
    host microbatches, one upload per host tensor (queued; the caller's arrays live until the step's wait), or nothing
    for the gradient grads_to_device left there."""
    var pool = OPT_POOL.get_or_create_ptr()
    if req.a_count > 1:
        var stacked = stack_microbatches(req)
        _ = samba_accumulate_device(
            ctx, pool[].g[h], stacked.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), req.n_total,
            req.a_count, req.tokens,
        )
        _ = stacked^
        return
    if req.g_mode == GRADS_HOST:
        sizes_check(req.g_bytes, req.j, req.n_total)
        var op = I32P(unsafe_from_address=req.offsets)
        for j in range(req.j):  # driver-loop: over parameter tensors (one upload each)
            var view = pool[].g[h].create_sub_buffer[DType.float32](Int(op[unsafe_offset=j]), Int(op[unsafe_offset=j + 1]) - Int(op[unsafe_offset=j]))
            ctx.enqueue_copy(dst_buf=view, src_ptr=F32P(unsafe_from_address=req.g_addr[j]))
        return
    if req.g_mode != GRADS_RESIDENT:
        raise Error("RuntimeError: mojolearn optimizer: this build has no training device arrays")
    if not req.g_dev:
        raise Error("RuntimeError: mojolearn optimizer step_device: no gradient on the device "
                    "(pass grads or call grads_to_device)")


def _device_step(ctx: DeviceContext, plan: DevicePlan, req: PublicStep) raises -> PublicStepOut:
    """One step of parameters that are on the device (module note). The gradients are the caller's device tensors
    (`caller_grads`), read where they lie, or in the slot's gradient buffer (`_grads_into_slot`). A max_norm clips them
    in place first, by the one clip of device tensors, and a caller's own gradients receive it as in every other form.
    One launch over the whole registry when the parameters are the slot's, else one a tensor; one wait.
    The slot's one device holds everything, whatever the optimizer device count."""
    var hy = req.hyper
    if req.resident_wanted == 0:
        raise Error("RuntimeError: mojolearn optimizer: device tensors need the optimizer's state on the device; "
                    "construct it without resident=False")
    if req.vmax_addr == 0:
        raise Error("RuntimeError: mojolearn optimizer: the amsgrad state (max_exp_avg_sq) is missing")
    if not req.p_dev:
        registry_check(req)
    var h = _open_slot(ctx, plan, req, True)
    if not _on_device(h):
        raise Error("RuntimeError: mojolearn optimizer: this optimizer keeps its state on the host; device "
                    "tensors need it on the device")
    var n = req.n_total
    var t = req.t + 1
    var lr64 = step_lr(req)
    var clip = hy.max_norm > 0.0
    var total = Float32(0.0)
    var coef = Float32(0.0)
    var op = I32P(unsafe_from_address=req.offsets)
    var pool = OPT_POOL.get_or_create_ptr()
    try:
        if req.caller_grads:
            sizes_check(req.g_bytes, req.j, n)
            if clip:
                var r = public_clip_device(ctx, req.g_addr, req.g_bytes, Float32(hy.max_norm), True)
                total = r[0]
                coef = r[1]
            if req.p_dev:
                # after params_to_device the slot keeps the step's gradient (a later step_device() or grads_to_host reads
                # it), as with host gradients: one device copy a tensor
                opt_dev_pair(ctx, h)
                for j in range(req.j):  # driver-loop: over parameter tensors (one device copy each)
                    var off = Int(op[unsafe_offset=j])
                    var count = Int(op[unsafe_offset=j + 1]) - off
                    var view = pool[].g[h].create_sub_buffer[DType.float32](off, count)
                    ctx.enqueue_copy(dst_buf=view, src_buf=_caller_view(ctx, req.g_addr[j], count))
        else:
            opt_dev_pair(ctx, h)
            _grads_into_slot(ctx, req, h)
            if clip:
                var at = List[Int](capacity=req.j)
                var nbytes = List[Int](capacity=req.j)
                var base = Int(pool[].g[h].unsafe_ptr())
                for j in range(req.j):  # driver-loop: over parameter tensors (their slices' addresses)
                    at.append(base + 4 * Int(op[unsafe_offset=j]))
                    nbytes.append(4 * (Int(op[unsafe_offset=j + 1]) - Int(op[unsafe_offset=j])))
                var r = public_clip_device(ctx, at, nbytes, Float32(hy.max_norm), True)
                total = r[0]
                coef = r[1]
                if req.g_mode == GRADS_HOST and req.a_count == 1:
                    for j in range(req.j):  # driver-loop: over parameter tensors (each clipped gradient back)
                        var off = Int(op[unsafe_offset=j])
                        var view = pool[].g[h].create_sub_buffer[DType.float32](off, Int(op[unsafe_offset=j + 1]) - off)
                        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=req.g_addr[j]), src_buf=view)
        _slot_x(ctx, h, n, req.vmax_addr)
        var sc = amsgrad_step_scalars(lr64, hy.beta1, hy.beta2, t)
        var es = _element_scalars(hy, lr64)
        var m = Int(pool[].m[h].unsafe_ptr())
        var v = Int(pool[].v[h].unsafe_ptr())
        var x = Int(pool[].x[h].unsafe_ptr())
        var whole = req.p_dev  # the parameters and the gradient are both the slot's
        for j in range(1 if whole else req.j):  # driver-loop: over parameter tensors (one launch each)
            var off = 0 if whole else Int(op[unsafe_offset=j])
            var count = n if whole else Int(op[unsafe_offset=j + 1]) - off
            var p_at = Int(pool[].p[h].unsafe_ptr()) if whole else req.p_addr[j]
            var g_at = req.g_addr[j] if (req.caller_grads and not whole) else Int(pool[].g[h].unsafe_ptr()) + 4 * off
            ctx.enqueue_function[adam_amsgrad_kernel](
                F32P(unsafe_from_address=p_at), F32P(unsafe_from_address=g_at), F32P(unsafe_from_address=m + 4 * off),
                F32P(unsafe_from_address=v + 4 * off), F32P(unsafe_from_address=x + 4 * off),
                Int32(count), Int32(1 if hy.kind == 2 else 0), Int32(1 if hy.maximize else 0),
                Float32(hy.beta1), Float32(hy.beta2), Float32(hy.eps), Float32(hy.weight_decay), Float32(lr64),
                sc[0], sc[1], es[0], es[1], es[2],
                grid_dim=(amsgrad_grid_for(count), 1, 1), block_dim=(AMSGRAD_TPB, 1, 1),
            )
        ctx.synchronize()
    except error:
        try:
            ctx.synchronize()  # the queued copies read the caller's words: done before this returns
        except:
            pass
        raise error^
    # (g_dev: a params_to_device optimizer's gradient buffer holds this step's gradient)
    return PublicStepOut(t, h, True, clip, total, coef, Float32(lr64), -1, req.p_dev)


@always_inline
def _element_scalars(hy: OptHyper, lr64: Float64) -> Tuple[Float32, Float32, Float32]:
    """(decay_mul, c1, c2) of a step at rate lr64, from the float32 words the kernel is launched with: once a step."""
    return amsgrad_element_scalars(Float32(lr64), Float32(hy.weight_decay), Float32(hy.beta1), Float32(hy.beta2))


def _launch(
    ctx: DeviceContext, mut p: DeviceBuffer[DType.float32], mut g: DeviceBuffer[DType.float32],
    mut m: DeviceBuffer[DType.float32], mut v: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32], n: Int,
    hy: OptHyper, lr64: Float64, sc: Tuple[Float32, Float32], es: Tuple[Float32, Float32, Float32],
) raises:
    """The update of the n values in five buffers of one device: one launch (queued). `es`: `_element_scalars`, made by
    the step once (not a rank)."""
    ctx.enqueue_function[adam_amsgrad_kernel](
        p.unsafe_ptr(), g.unsafe_ptr(), m.unsafe_ptr(), v.unsafe_ptr(), x.unsafe_ptr(),
        Int32(n), Int32(1 if hy.kind == 2 else 0), Int32(1 if hy.maximize else 0),
        Float32(hy.beta1), Float32(hy.beta2), Float32(hy.eps), Float32(hy.weight_decay), Float32(lr64),
        sc[0], sc[1], es[0], es[1], es[2],
        grid_dim=(amsgrad_grid_for(n), 1, 1), block_dim=(AMSGRAD_TPB, 1, 1),
    )


def _sharded_step(
    plan: DevicePlan, p: F32P, g: F32P, m: F32P, v: F32P, x: F32P, n: Int, hy: OptHyper, lr64: Float64,
    sc: Tuple[Float32, Float32], es: Tuple[Float32, Float32, Float32],
) raises:
    """Lane w1065: the step over several optimizer devices, the state on the host (training/optimizer_multi_gpu.mojo
    `parallel_optimizer_step_host`'s rule for the other kinds): rank r updates the values [n r / D, n (r + 1) / D) on its
    device, with the maximum split beside the moments. The update reads one value of each array and no other, and the
    clip and the accumulation ran before it, so the split moves no bit: one device's words. The host words receive the
    results after every rank is done; a rank that fails leaves them as they were."""
    var devices = min(plan.count, n)
    if plan.count < 1 or plan.count > 64:
        raise Error("parallel optimizer requires 1..64 devices")
    var contexts = List[DeviceContext]()
    var caller = driver_caller_device()  # (the driving thread's record, read once)
    for rank in range(devices):  # driver-loop: over the plan's devices (their contexts, once a step)
        contexts.append(driver_rank_ctx[MULTI_GPU_DRIVER_CTX](plan, caller, rank))
    var stepped = List[Float32](unsafe_uninit_length=4 * n)  # p, m, v and the maximum, n values each
    var failed = List[Int32](length=devices, fill=0)
    var cp = rebind[MutPointer[DeviceContext, MutUntrackedOrigin]](contexts.unsafe_ptr())
    var fp = StepInt32s(failed.unsafe_ptr())
    var sp = rebind[F32P](stepped.unsafe_ptr())

    def _rank(rank: Int) {imm cp, imm fp, imm sp, imm p, imm g, imm m, imm v, imm x, imm n, imm devices, imm hy, imm lr64,
                          imm sc, imm es}:
        ref own = cp[unsafe_offset=rank]
        var first = n * rank // devices
        var count = n * (rank + 1) // devices - first
        try:
            var dp = own.enqueue_create_buffer[DType.float32](count)
            var dg = own.enqueue_create_buffer[DType.float32](count)
            var dm = own.enqueue_create_buffer[DType.float32](count)
            var dv = own.enqueue_create_buffer[DType.float32](count)
            var dx = own.enqueue_create_buffer[DType.float32](count)
            own.enqueue_copy(dst_buf=dp, src_ptr=p.unsafe_offset(first))
            own.enqueue_copy(dst_buf=dg, src_ptr=g.unsafe_offset(first))
            own.enqueue_copy(dst_buf=dm, src_ptr=m.unsafe_offset(first))
            own.enqueue_copy(dst_buf=dv, src_ptr=v.unsafe_offset(first))
            own.enqueue_copy(dst_buf=dx, src_ptr=x.unsafe_offset(first))
            _launch(own, dp, dg, dm, dv, dx, count, hy, lr64, sc, es)
            own.enqueue_copy(dst_ptr=sp.unsafe_offset(first), src_buf=dp)
            own.enqueue_copy(dst_ptr=sp.unsafe_offset(n + first), src_buf=dm)
            own.enqueue_copy(dst_ptr=sp.unsafe_offset(2 * n + first), src_buf=dv)
            own.enqueue_copy(dst_ptr=sp.unsafe_offset(3 * n + first), src_buf=dx)
            own.synchronize()
            _ = dp^
            _ = dg^
            _ = dm^
            _ = dv^
            _ = dx^
        except:
            fp.store(rank, 1)
            try:
                own.synchronize()  # the queued copies read and write the host words: done before the rank ends
            except:
                pass

    host_parallelize(_rank, devices)
    for rank in range(devices):  # driver-loop: over the plan's devices (their outcomes)
        if failed[rank] != 0:
            raise Error("parallel optimizer: shard " + String(rank) + " refused; caller state unchanged")
    _ = contexts^  # read through its address by the ranks (AGENTS.md part 6)
    copy_f32(sp, p, n)
    copy_f32(sp.unsafe_offset(n), m, n)
    copy_f32(sp.unsafe_offset(2 * n), v, n)
    copy_f32(sp.unsafe_offset(3 * n), x, n)
    _ = len(stepped)


def _stepped(
    var fp_: Flat, var fg: Flat, req: PublicStep, h: Int, on_dev: Bool, clip: Bool, total: Float32, coef: Float32,
    lr64: Float64,
) raises -> PublicStepOut:
    """The end of a step over the caller's host arrays: the stepped parameters (and the gradient a max_norm clipped)
    back into them when they were gathered, and the step's words."""
    scatter(fp_, req.p_addr, req.p_bytes, 0, req.j)
    if clip and req.a_count == 1:
        scatter(fg, req.g_addr, req.g_bytes, 0, req.j)
    var packed = 1 if (fp_.packed or fg.packed) else 0
    _ = fp_^
    _ = fg^
    return PublicStepOut(req.t + 1, h, on_dev, clip, total if clip else Float32(0.0),
                         coef if clip else Float32(0.0), Float32(lr64), packed, False)


def amsgrad_public_step(ctx: DeviceContext, plan: DevicePlan, req: PublicStep) raises -> PublicStepOut:
    """fast-kernels2 (2026-12-07): `step` / `step_accumulated` / `step_device` of Adam / AdamW
    with amsgrad=True (sequence/opt_torch_body.mojo). Parameters on the device take `_device_step`. Host parameters and the gradient are gathered as the per-call step
    gathers them; step_accumulated's microbatches go through the same tree; a
    max_norm clips the step's gradient with `public_clip` (in place, so a
    single-gradient step leaves the caller's gradient clipped, as the other
    routes do); the moments stay where the optimizer keeps them (the device
    slot, else the host pair) and max_exp_avg_sq stays with them: in the
    device slot (`OptPool.x`, sized and filled from the member's words at
    the slot's first amsgrad step, read back only at a stale read through
    `resident_vmax_io`), else in the member's host array (`vmax_addr`), up
    and down with the host moments (late-fix, 2026-12-07)."""
    if req.p_dev or req.caller_device:
        return _device_step(ctx, plan, req)
    var hy = req.hyper
    if req.vmax_addr == 0:
        raise Error("RuntimeError: mojolearn optimizer: the amsgrad state (max_exp_avg_sq) is missing")
    registry_check(req)
    var n = req.n_total
    var t = req.t + 1
    var lr64 = step_lr(req)
    var fp_ = gather(req.p_addr, req.p_bytes, 0, req.j, n)
    var fg = Flat()
    if req.a_count > 1:
        var stacked = stack_microbatches(req)
        fg.own = List[Float32](unsafe_uninit_length=n)
        fg.packed = True
        _ = parallel_accumulate_host(
            ctx, plan, fg.ptr(), stacked.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n,
            req.a_count, req.tokens,
        )
        _ = stacked^
    else:
        sizes_check(req.g_bytes, req.j, n)
        fg = gather(req.g_addr, req.g_bytes, 0, req.j, n)
    var clip = hy.max_norm > 0.0
    var total = Float32(0.0)
    var coef = Float32(0.0)
    if clip:
        # each tensor's slice of the gathered gradient: the two-level norm of every other route and of the CPU column
        # (lane w1047a: the whole registry was one tensor here, another fold)
        var op = I32P(unsafe_from_address=req.offsets)
        var base = Int(fg.ptr())
        var ga = List[Int](capacity=req.j)
        var gb = List[Int](capacity=req.j)
        for j in range(req.j):  # driver-loop: over parameter tensors (their slices' addresses)
            ga.append(base + 4 * Int(op[unsafe_offset=j]))
            gb.append(4 * (Int(op[unsafe_offset=j + 1]) - Int(op[unsafe_offset=j])))
        var r = public_clip(ctx, plan, ga, gb, Float32(hy.max_norm))
        total = r[0]
        coef = r[1]
    var h = -1
    if req.resident_wanted != 0:
        h = _open_slot(ctx, plan, req, False)
    var on_dev = h >= 0 and _on_device(h)
    var vmax = F32P(unsafe_from_address=req.vmax_addr)
    # reread (2026-12-08): a host-state refusal before anything is queued (it was raised between the queued uploads
    # of p / g / max_exp_avg_sq and the wait)
    var mp = F32P(unsafe_from_address=req.m_addr)
    var vp = F32P(unsafe_from_address=req.v_addr)
    if not on_dev:
        if h >= 0:
            var hp = OPT_POOL.get_or_create_ptr()
            mp = hp[].hm[h].unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            vp = hp[].hv[h].unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        elif req.m_addr == 0 or req.v_addr == 0:
            raise Error("RuntimeError: mojolearn optimizer: the host state arrays are missing")
    var sc = amsgrad_step_scalars(lr64, hy.beta1, hy.beta2, t)
    var es = _element_scalars(hy, lr64)
    if not on_dev and not _single_device(plan):
        # lane w1065: several optimizer devices keep the state on the host and split the values
        _sharded_step(plan, fp_.ptr(), fg.ptr(), mp, vp, vmax, n, hy, lr64, sc, es)
        return _stepped(fp_^, fg^, req, h, False, clip, total, coef, lr64)
    var dp = ctx.enqueue_create_buffer[DType.float32](n)
    var dg = ctx.enqueue_create_buffer[DType.float32](n)
    # care-neural (2026-12-08): with a device slot the moments and max_exp_avg_sq are the slot's; the three host
    # pair buffers are then never read, so they are views of `dp` (no allocation a step; was three one-float
    # device allocations and frees a step)
    var dx = dp.create_sub_buffer[DType.float32](0, 1) if on_dev else ctx.enqueue_create_buffer[DType.float32](n)
    var dm = dp.create_sub_buffer[DType.float32](0, 1) if on_dev else ctx.enqueue_create_buffer[DType.float32](n)
    var dv = dp.create_sub_buffer[DType.float32](0, 1) if on_dev else ctx.enqueue_create_buffer[DType.float32](n)
    # reread (2026-12-08): from the first queued copy to the one wait, a raise first lets the device finish every
    # queued copy (they read and write fp_, fg and the caller's / pool's state words) before those buffers go
    try:
        ctx.enqueue_copy(dst_buf=dp, src_ptr=fp_.ptr())
        ctx.enqueue_copy(dst_buf=dg, src_ptr=fg.ptr())
        if on_dev:
            # late-fix: max_exp_avg_sq lives in the device slot beside m and v: nothing crosses the bus for it per step
            # (was n up + n down)
            _slot_x(ctx, h, n, req.vmax_addr)
        else:
            # a host slot / no slot: the moments go up and down per step, and max_exp_avg_sq with them
            ctx.enqueue_copy(dst_buf=dx, src_ptr=vmax)
            ctx.enqueue_copy(dst_buf=dm, src_ptr=mp)
            ctx.enqueue_copy(dst_buf=dv, src_ptr=vp)
        var pool = OPT_POOL.get_or_create_ptr()
        var m_view = pool[].m[h].create_sub_buffer[DType.float32](0, n) if on_dev else dm.create_sub_buffer[
            DType.float32](0, n)
        var v_view = pool[].v[h].create_sub_buffer[DType.float32](0, n) if on_dev else dv.create_sub_buffer[
            DType.float32](0, n)
        var x_view = pool[].x[h].create_sub_buffer[DType.float32](0, n) if on_dev else dx.create_sub_buffer[
            DType.float32](0, n)
        _launch(ctx, dp, dg, m_view, v_view, x_view, n, hy, lr64, sc, es)
        ctx.enqueue_copy(dst_ptr=fp_.ptr(), src_buf=dp)
        if not on_dev:
            ctx.enqueue_copy(dst_ptr=vmax, src_buf=dx)
            ctx.enqueue_copy(dst_ptr=mp, src_buf=dm)
            ctx.enqueue_copy(dst_ptr=vp, src_buf=dv)
        ctx.synchronize()
        _ = m_view^
        _ = v_view^
        _ = x_view^
    except error:
        try:
            ctx.synchronize()
        except:
            pass
        _ = fp_.ptr()  # the host words the queued copies read and wrote, alive past the wait
        _ = fg.ptr()
        raise error^
    _ = dx^  # before `dp`: on a device slot they are views of it
    _ = dm^
    _ = dv^
    _ = dp^
    _ = dg^
    return _stepped(fp_^, fg^, req, h, on_dev, clip, total, coef, lr64)
