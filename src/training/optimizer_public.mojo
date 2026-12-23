# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The public optimizers' GPU half (lane neural-optimizers, 2026-10-21): the
optimizer state pool, and the one native call behind each public method of
`mojolearn.SGD` / `Adam` / `AdamW`, `clip_grad_norm_` and
`accumulate_grads`. No Python here; bindings/optimizer_public_pyapi.mojo is
the door.

THE STATE POOL. Moved from the shell bindings/_mojolearn_training.mojo
(`_OptPool`, `optimizer_resident_*`), the same buffers under the same
`_Global` name, with one addition: a slot may hold the moments ON THE HOST
(`on_host`), for an optimizer whose state stays off the device
(`resident=False`, several optimizer
devices). Such a slot runs the per-call step (`optimizer_step`'s route) on
its own host pair; before, the Python object owned that pair. Either way the
optimizer's state is allocated here, on the first step, and the Python
`exp_avg` / `exp_avg_sq` are mirrors read and written through
download / upload.

THE STEP. `public_step` is what `step`, `step_device` and
`step_accumulated` were in Python: the learning rate (a built-in schedule's
value at t + 1), the parameter and gradient traversal (training/
optimizer_public_common.mojo `gather` / `scatter`), the microbatch tree
(`parallel_accumulate_host`), the choice of route and the update, which is
the existing entry for that route called with the same arguments it always
had: the resident step, the resident step with its transfers named (the
device-parameter step and the device sign flip), or the per-call step. The
same kernels on the same buffers in the same order: the same bits."""
from std.memory import unsafe_memcpy
from std.sys import is_defined

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan
from training.optimizer_device_plan import optimizer_device_plan
from training.accumulate_multi_gpu import parallel_accumulate_host
from training.samba_ops import samba_accumulate_device
from training.clip_multi_gpu import parallel_clip_grad_norm_host
from training.dev_tensors import IDN_TRAIN_DEV_TENSORS, train_dev_alloc, train_dev_copy, train_dev_view, train_dev_free
from training.estimator import (
    IDN_MAXIMIZE_DEV, IDN_OPT_PARAMS_RESIDENT, OPT_DEVICE_PARAM_ENTRIES, OPT_IO_ALL, OPT_IO_UP_P, OPT_IO_DOWN_P,
    identical_clip_grad_norm_addrs_host,
    identical_clip_grad_norm_device,
    identical_optimizer_step_resident_host,
    identical_optimizer_step_resident_io,
    opt_download_staged, opt_pool_buffers,
)
from training.optimizer_multi_gpu import parallel_optimizer_step_host
from training.optimizer_public_common import (
    F32P, I32P, Flat, GRADS_DEVICE, GRADS_HOST, GRADS_RESIDENT, OPT_IO_VMAX_DOWN, OPT_IO_VMAX_UP, OptHyper,
    PublicStep, PublicStepOut,
    gather, registry_check, resident_entries_refusal, resident_wanted_by_build, scatter, sizes_check,
    stack_microbatches, step_lr,
)
from core.shared_slot import SharedSlot
from training.adam_amsgrad_fast import AMSGRAD_TPB, adam_amsgrad_kernel, amsgrad_grid_for, amsgrad_scalars


# ===========================================================================
# THE STATE POOL (lane/neural-pass4, 2026-09-30; host slots lane
# neural-optimizers). A handle is an index into the pool; a closed handle's
# slot is reused by the next open.
# ===========================================================================


struct OptPool(Defaultable, Movable):
    var m: List[DeviceBuffer[DType.float32]]
    var v: List[DeviceBuffer[DType.float32]]
    #: the handle's device copies of the parameters and the gradients (lane
    #: neural-pass26): the resident step uploads into these and downloads
    #: the parameters from them
    var p: List[DeviceBuffer[DType.float32]]
    var g: List[DeviceBuffer[DType.float32]]
    #: pinned host staging for the two uploads
    var sp: List[HostBuffer[DType.float32]]
    var sg: List[HostBuffer[DType.float32]]
    #: floats held by each slot; 0 marks a free slot
    var held: List[Int]
    #: a host slot's moments (the per-call step's state); empty on a device slot
    var hm: List[List[Float32]]
    var hv: List[List[Float32]]
    var on_host: List[Bool]
    #: late-fix (2026-12-07): a device slot's amsgrad max_exp_avg_sq (`fast`
    #: libraries; one float until the slot's first amsgrad step sizes it and
    #: uploads the member's words once). It stays on the device between steps
    #: as `m` / `v` do and comes down only at a stale read (OPT_IO_VMAX_DOWN).
    var x: List[DeviceBuffer[DType.float32]]

    def __init__(out self):
        self.m = List[DeviceBuffer[DType.float32]]()
        self.v = List[DeviceBuffer[DType.float32]]()
        self.p = List[DeviceBuffer[DType.float32]]()
        self.g = List[DeviceBuffer[DType.float32]]()
        self.sp = List[HostBuffer[DType.float32]]()
        self.sg = List[HostBuffer[DType.float32]]()
        self.held = List[Int]()
        self.hm = List[List[Float32]]()
        self.hv = List[List[Float32]]()
        self.on_host = List[Bool]()
        self.x = List[DeviceBuffer[DType.float32]]()


# V2 / version 2 (hand-numbers, 2026-12-08): OptPool gained `x`, which moved neither (core/shared_slot.mojo THE RULE).
comptime _OPT_POOL_NAME = "MojolearnNeuralTrainingOptPoolIdenticalV2" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNeuralTrainingOptPoolFastV2"
comptime OPT_POOL = SharedSlot[OptPool, _OPT_POOL_NAME, 2]


def opt_pool_handle(h: Int, want: Int) raises -> Int:
    """The open slot `h` (holding `want` floats when want > 0)."""
    var pool = OPT_POOL.get_or_create_ptr()
    if h < 0 or h >= len(pool[].held) or pool[].held[h] == 0:
        raise Error("optimizer_resident: handle " + String(h) + " is not open")
    if want > 0 and pool[].held[h] != want:
        raise Error(
            "optimizer_resident: handle " + String(h) + " holds "
            + String(pool[].held[h]) + " floats, the call names " + String(want)
        )
    return h


def _device_slot(h: Int) raises -> Int:
    var pool = OPT_POOL.get_or_create_ptr()
    if pool[].on_host[h]:
        raise Error("optimizer_resident: handle " + String(h) + " keeps its state on the host")
    return h


def resident_open(ctx: DeviceContext, n: Int, on_host: Bool = False) raises -> Int:
    """Allocate a slot of `n` floats: a device `(m, v)` pair, zero filled,
    or (`on_host`) a host pair, zero filled. Returns the handle."""
    if n < 1:
        raise Error("optimizer_resident_open: n_total must be >= 1, got " + String(n))
    var pool = OPT_POOL.get_or_create_ptr()
    var nd = 1 if on_host else n
    var m = ctx.enqueue_create_buffer[DType.float32](nd)
    var v = ctx.enqueue_create_buffer[DType.float32](nd)
    m.enqueue_fill(Float32(0.0))
    v.enqueue_fill(Float32(0.0))
    # The fills are ordered before every later use on the one in-order
    # context, and every host read (the download) waits.
    var n_pool = n if (opt_pool_buffers() and not on_host) else 1
    var pbuf = ctx.enqueue_create_buffer[DType.float32](n_pool)
    var gbuf = ctx.enqueue_create_buffer[DType.float32](n_pool)
    var n_stage = n if (opt_download_staged() and not on_host) else 1
    var spin = ctx.enqueue_create_host_buffer[DType.float32](n_stage)
    var sgin = ctx.enqueue_create_host_buffer[DType.float32](n_stage)
    var xbuf = ctx.enqueue_create_buffer[DType.float32](1)
    var hm = List[Float32]()
    var hv = List[Float32]()
    if on_host:
        hm = List[Float32](length=n, fill=Float32(0.0))
        hv = List[Float32](length=n, fill=Float32(0.0))
    var h = -1
    for j in range(len(pool[].held)):  # driver-loop: over optimizer handle slots (a free one)
        if pool[].held[j] == 0 and h < 0:
            h = j
    if h < 0:
        pool[].m.append(m^)
        pool[].v.append(v^)
        pool[].p.append(pbuf^)
        pool[].g.append(gbuf^)
        pool[].sp.append(spin^)
        pool[].sg.append(sgin^)
        pool[].held.append(n)
        pool[].hm.append(hm^)
        pool[].hv.append(hv^)
        pool[].on_host.append(on_host)
        pool[].x.append(xbuf^)
        h = len(pool[].held) - 1
    else:
        pool[].m[h] = m^
        pool[].v[h] = v^
        pool[].p[h] = pbuf^
        pool[].g[h] = gbuf^
        pool[].sp[h] = spin^
        pool[].sg[h] = sgin^
        pool[].held[h] = n
        pool[].hm[h] = hm^
        pool[].hv[h] = hv^
        pool[].on_host[h] = on_host
        pool[].x[h] = xbuf^
    return h


def resident_close(ctx: DeviceContext, handle: Int) raises -> Int:
    """Free a slot (after the queue drains). Returns the handle."""
    var h = opt_pool_handle(handle, 0)
    ctx.synchronize()
    var pool = OPT_POOL.get_or_create_ptr()
    pool[].m[h] = ctx.enqueue_create_buffer[DType.float32](1)
    pool[].v[h] = ctx.enqueue_create_buffer[DType.float32](1)
    pool[].p[h] = ctx.enqueue_create_buffer[DType.float32](1)
    pool[].g[h] = ctx.enqueue_create_buffer[DType.float32](1)
    pool[].sp[h] = ctx.enqueue_create_host_buffer[DType.float32](1)
    pool[].sg[h] = ctx.enqueue_create_host_buffer[DType.float32](1)
    pool[].hm[h] = List[Float32]()
    pool[].hv[h] = List[Float32]()
    pool[].on_host[h] = False
    pool[].x[h] = ctx.enqueue_create_buffer[DType.float32](1)
    pool[].held[h] = 0
    return h


def resident_download(ctx: DeviceContext, handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
    """The slot's moments to host memory (`n` floats each; an address of 0
    skips that moment). Returns `n`."""
    var h = opt_pool_handle(handle, n)
    var pool = OPT_POOL.get_or_create_ptr()
    if pool[].on_host[h]:
        if m_addr != 0:
            unsafe_memcpy(dest=F32P(unsafe_from_address=m_addr), src=pool[].hm[h].unsafe_ptr(), count=n)
        if v_addr != 0:
            unsafe_memcpy(dest=F32P(unsafe_from_address=v_addr), src=pool[].hv[h].unsafe_ptr(), count=n)
        return n
    if m_addr != 0:
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=m_addr), src_buf=pool[].m[h])
    if v_addr != 0:
        ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=v_addr), src_buf=pool[].v[h])
    ctx.synchronize()
    return n


def resident_upload(ctx: DeviceContext, handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
    """Host memory (`n` floats each) into the slot's moments (an address of
    0 leaves that moment). Returns `n`."""
    var h = opt_pool_handle(handle, n)
    var pool = OPT_POOL.get_or_create_ptr()
    if pool[].on_host[h]:
        if m_addr != 0:
            unsafe_memcpy(dest=pool[].hm[h].unsafe_ptr(), src=F32P(unsafe_from_address=m_addr), count=n)
        if v_addr != 0:
            unsafe_memcpy(dest=pool[].hv[h].unsafe_ptr(), src=F32P(unsafe_from_address=v_addr), count=n)
        return n
    if m_addr != 0:
        ctx.enqueue_copy(dst_buf=pool[].m[h], src_ptr=F32P(unsafe_from_address=m_addr))
    if v_addr != 0:
        ctx.enqueue_copy(dst_buf=pool[].v[h], src_ptr=F32P(unsafe_from_address=v_addr))
    ctx.synchronize()
    return n


def resident_vmax_io(ctx: DeviceContext, handle: Int, n: Int, host_addr: Int, up: Bool) raises -> Int:
    """late-fix (2026-12-07): an amsgrad optimizer's max_exp_avg_sq between the
    member's host words at `host_addr` (`n` floats) and the device slot, the
    slot's `resident_download` / `resident_upload` for the third moment:
    called at a stale read (down) and at a load_state_dict (up), never per
    step. A host slot keeps it in the member's words (the step updates them
    in place): nothing moves. Up sizes the device copy when the slot has
    run no amsgrad step yet (that step then finds it sized and uploads
    nothing); down from such a slot moves nothing (the member's words are
    still the state). Returns the floats moved."""
    var h = opt_pool_handle(handle, n)
    if host_addr == 0:
        raise Error("RuntimeError: mojolearn optimizer: the amsgrad state (max_exp_avg_sq) is missing")
    if not _on_device(h):
        return 0
    var pool = OPT_POOL.get_or_create_ptr()
    if up:
        if len(pool[].x[h]) < n:
            pool[].x[h] = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_copy(dst_buf=pool[].x[h], src_ptr=F32P(unsafe_from_address=host_addr))
        ctx.synchronize()
        return n
    if len(pool[].x[h]) < n:
        return 0
    ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=host_addr), src_buf=pool[].x[h])
    ctx.synchronize()
    return n


def per_call_step(
    ctx: DeviceContext, plan: DevicePlan, pp: F32P, gp: F32P, mp: F32P, vp: F32P, op: I32P, ip: I32P, fp: F32P,
    n_tensors: Int, kind: Int, t: Int, nesterov: Int, lr: Float32, beta1: Float32, beta2: Float32,
    eps: Float32, weight_decay: Float32, momentum: Float32, dampening: Float32, max_norm: Float32,
    maximize: Bool,
) raises -> Int:
    """`optimizer_step`: the per-call step on host moments (moved from the
    training binding, word for word). `maximize` flips the sign of the
    uploaded gradient on the device inside the step and back before the
    clipped download (lane migrate-neural-2: it was an upload, a flip and a
    download into a host copy, then the step's own upload of that copy). The
    step reads -g either way and the caller's gradient keeps its sign, so the
    bits are the same."""
    if maximize:
        if n_tensors < 1 or op[n_tensors] < Int32(0):
            raise Error("optimizer_step: maximize needs a registry with offsets[J] >= 0")
    return parallel_optimizer_step_host(
        ctx, plan, pp, gp, mp, vp, op, ip, fp, n_tensors, kind, t, nesterov,
        lr, beta1, beta2, eps, weight_decay, momentum, dampening,
        max_norm, maximize,
    )


def resident_step(
    ctx: DeviceContext, handle: Int, pp: F32P, gp: F32P, op: I32P, ip: I32P, fp: F32P,
    n_tensors: Int, kind: Int, t: Int, nesterov: Int, lr: Float32, beta1: Float32, beta2: Float32,
    eps: Float32, weight_decay: Float32, momentum: Float32, dampening: Float32, max_norm: Float32,
    maximize: Bool,
) raises -> Int:
    """`optimizer_resident_step`: the step with the moments in the device
    slot (moved from the training binding, word for word). `maximize` flips
    the sign on the device gradient buffer inside the step (see
    `per_call_step`; same bits)."""
    var h = _device_slot(opt_pool_handle(handle, 0))
    var pool = OPT_POOL.get_or_create_ptr()
    if maximize:
        if n_tensors < 1 or op[n_tensors] < Int32(0):
            raise Error("optimizer_resident_step: maximize needs a registry with offsets[J] >= 0")
    # the parameter/gradient device buffers: the handle's pooled pair on
    # Apple, a fresh pair per step elsewhere (lane neural-pass34)
    var pooled = opt_pool_buffers()
    var pb = ctx.enqueue_create_buffer[DType.float32](1 if pooled else pool[].held[h])
    var gb = ctx.enqueue_create_buffer[DType.float32](1 if pooled else pool[].held[h])
    var n_total: Int
    if pooled:
        n_total = identical_optimizer_step_resident_host(
            ctx, pp, gp, pool[].m[h], pool[].v[h], pool[].p[h], pool[].g[h], pool[].sp[h], pool[].sg[h], op, ip, fp, n_tensors,
            kind, t, nesterov, lr, beta1, beta2, eps, weight_decay,
            momentum, dampening, max_norm, maximize,
        )
    else:
        n_total = identical_optimizer_step_resident_host(
            ctx, pp, gp, pool[].m[h], pool[].v[h], pb, gb, pool[].sp[h], pool[].sg[h], op, ip, fp, n_tensors,
            kind, t, nesterov, lr, beta1, beta2, eps, weight_decay,
            momentum, dampening, max_norm, maximize,
        )
    _ = pb^
    _ = gb^
    return n_total


def opt_dev_pair(ctx: DeviceContext, h: Int) raises:
    """The slot's parameter and gradient device buffers at full size (off
    Apple they are one float until first needed here)."""
    var pool = OPT_POOL.get_or_create_ptr()
    var n = pool[].held[h]
    if len(pool[].p[h]) < n:
        pool[].p[h] = ctx.enqueue_create_buffer[DType.float32](n)
    if len(pool[].g[h]) < n:
        pool[].g[h] = ctx.enqueue_create_buffer[DType.float32](n)


def resident_put(ctx: DeviceContext, handle: Int, which: Int, src: F32P, n: Int) raises -> Int:
    """Host `n` floats into the slot's parameter (which = 0) or gradient
    (which = 1) device buffer. Returns `n`."""
    var h = _device_slot(opt_pool_handle(handle, n))
    if which != 0 and which != 1:
        raise Error("optimizer_resident_put: which is 0 (parameters) or 1 (gradient)")
    opt_dev_pair(ctx, h)
    var pool = OPT_POOL.get_or_create_ptr()
    if which == 0:
        ctx.enqueue_copy(dst_buf=pool[].p[h], src_ptr=src)
    else:
        ctx.enqueue_copy(dst_buf=pool[].g[h], src_ptr=src)
    ctx.synchronize()
    return n


def resident_get(ctx: DeviceContext, handle: Int, which: Int, dst: F32P, n: Int) raises -> Int:
    """The slot's parameter (which = 0) or gradient (which = 1) device buffer
    into host memory (`n` floats). Returns `n`."""
    var h = _device_slot(opt_pool_handle(handle, n))
    if which != 0 and which != 1:
        raise Error("optimizer_resident_get: which is 0 (parameters) or 1 (gradient)")
    opt_dev_pair(ctx, h)
    var pool = OPT_POOL.get_or_create_ptr()
    if which == 0:
        ctx.enqueue_copy(dst_ptr=dst, src_buf=pool[].p[h])
    else:
        ctx.enqueue_copy(dst_ptr=dst, src_buf=pool[].g[h])
    ctx.synchronize()
    return n


def resident_step_io(
    ctx: DeviceContext, handle: Int, io: Int, pp: F32P, gp: F32P, op: I32P, ip: I32P, fp: F32P,
    n_tensors: Int, kind: Int, t: Int, nesterov: Int, lr: Float32, beta1: Float32, beta2: Float32,
    eps: Float32, weight_decay: Float32, momentum: Float32, dampening: Float32, max_norm: Float32,
    maximize: Bool,
) raises -> Int:
    """`optimizer_resident_step_io`: the resident step moving only the
    transfers `io` names (1 parameters up, 2 gradient up, 4 parameters
    down, 8 clipped gradient down); maximize negates on the device. (Moved
    from the training binding.)"""
    var h = _device_slot(opt_pool_handle(handle, 0))
    if io < 0 or io > OPT_IO_ALL:
        raise Error("optimizer_resident_step_io: io is a mask of 1, 2, 4 and 8")
    opt_dev_pair(ctx, h)
    var pool = OPT_POOL.get_or_create_ptr()
    return identical_optimizer_step_resident_io(
        ctx, pp, gp, pool[].m[h], pool[].v[h], pool[].p[h], pool[].g[h], pool[].sp[h], pool[].sg[h], op, ip,
        fp, n_tensors, kind, t, nesterov, lr, beta1, beta2, eps, weight_decay, momentum, dampening,
        max_norm, io, maximize,
    )


def resident_copy_dev(ctx: DeviceContext, handle: Int, which: Int, th: Int, off: Int, n: Int, direction: Int) raises -> Int:
    """A device-to-device copy between the slot's parameter (which = 0) or
    gradient (1) buffer at float offset `off` and device array `th`
    (direction 0: array -> optimizer, 1: optimizer -> array). Returns `n`."""
    var h = _device_slot(opt_pool_handle(handle, 0))
    if (which != 0 and which != 1) or (direction != 0 and direction != 1):
        raise Error("optimizer_resident_copy_dev: which and direction are 0 or 1")
    opt_dev_pair(ctx, h)
    var pool = OPT_POOL.get_or_create_ptr()
    var tv = train_dev_view(ctx, th, n, "the optimizer copy")
    if which == 0:
        if direction == 0:
            train_dev_copy(ctx, pool[].p[h], off, tv, 0, n)
        else:
            train_dev_copy(ctx, tv, 0, pool[].p[h], off, n)
    else:
        if direction == 0:
            train_dev_copy(ctx, pool[].g[h], off, tv, 0, n)
        else:
            train_dev_copy(ctx, tv, 0, pool[].g[h], off, n)
    _ = tv^
    return n


def resident_param_copy_to(ctx: DeviceContext, handle: Int, off: Int, n: Int, dst: Int) raises:
    """`n` floats of the slot's parameter copy at float offset `off` into the device words at `dst`, one
    device-to-device copy QUEUED on `ctx` (the caller's context: no wait, no host trip). Lane parity-nn2:
    `param_device` through C copies tensor j into a new tensor of an ops.Session on the SESSION's queue (the
    session's own order, as MoEBlock's tensors: no drain); IO_PARAM_DEVICE's `resident_copy_dev` is the Python
    image's form of the same copy into a TrainDeviceArray. The optimizer's own table calls end drained (the
    uploads and the step's info read synchronize), so the slot's words are written when this is queued. The checks
    are `public_io`'s: an open slot whose state is on the device, the parameter copy holding the range."""
    var h = opt_pool_handle(handle, 0)
    if not _on_device(h):
        raise Error(resident_entries_refusal())
    var pool = OPT_POOL.get_or_create_ptr()
    if n < 1 or off < 0 or off + n > len(pool[].p[h]):
        raise Error("RuntimeError: optimizer.param_device: call params_to_device() first")
    var src = pool[].p[h].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]() + off
    var src_view = DeviceBuffer[DType.float32](ctx, src, n, owning=False)
    var dst_view = DeviceBuffer[DType.float32](
        ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dst), n, owning=False)
    ctx.enqueue_copy(dst_buf=dst_view, src_buf=src_view)
    _ = src_view^
    _ = dst_view^


# ===========================================================================
# THE PUBLIC METHODS
# ===========================================================================


def _open_slot(ctx: DeviceContext, plan: DevicePlan, req: PublicStep, device_params: Bool) raises -> Int:
    """The optimizer's slot, opened on its first use: on the device unless
    the optimizer was built with `resident=False` or the environment keeps
    the state off the device (`resident_wanted_by_build`). A state the caller
    has touched (a `load_state_dict`, an assignment, a read) is uploaded;
    an untouched one is the slot's own zeros.
    DEVICE_PARAMS (lane w507): the slot is opened for device-resident
    parameters (params_to_device, step_device): it lives on the device
    whatever the optimizer device count, because that count spreads the
    gradient fold (training/optimizer_all_reduce.mojo `all_reduce_run`) and
    the microbatch accumulate (`parallel_accumulate_host`) over the devices,
    never the parameters, which are on the slot's one device. The step is the
    same elementwise kernel on the same folded gradient, so the bits are the
    one-device bits."""
    if req.handle >= 0:
        return opt_pool_handle(req.handle, 0)
    var device = req.resident_wanted != 0 and (device_params or resident_wanted_by_build(plan))
    var h = resident_open(ctx, req.n_total, not device)
    if not req.pristine and req.m_addr != 0 and req.v_addr != 0:
        _ = resident_upload(ctx, h, req.m_addr, req.v_addr, req.n_total)
    return h


def _single_device(plan: DevicePlan) -> Bool:
    """One optimizer device (the multi-device accumulate shards the columns
    on the host side of each device and keeps its host result). The plan's
    setting is the raw MOJOLEARN_OPTIMIZER_DEVICE_COUNT value (default "1")
    and the test is the old one, `== "1"`, not `plan.single()` (which also
    takes ""), so the branch taken is unchanged."""
    return plan.setting == "1"


def _on_device(h: Int) raises -> Bool:
    var pool = OPT_POOL.get_or_create_ptr()
    return not pool[].on_host[h]


def _amsgrad_public_step(ctx: DeviceContext, plan: DevicePlan, req: PublicStep) raises -> PublicStepOut:
    """fast-kernels2 (2026-12-07): `step` / `step_accumulated` of Adam / AdamW
    with amsgrad=True in a `fast` library (training/adam_amsgrad_fast.mojo).
    The parameters and the gradient are gathered as the per-call step gathers
    them; step_accumulated's microbatches go through the same tree; a
    max_norm clips the step's gradient with `public_clip` (in place, so a
    single-gradient step leaves the caller's gradient clipped, as the other
    routes do); the moments stay where the optimizer keeps them (the device
    slot, else the host pair) and max_exp_avg_sq stays with them: in the
    device slot (`OptPool.x`, sized and filled from the member's words at
    the slot's first amsgrad step, read back only at a stale read through
    `resident_vmax_io`), else in the member's host array (`vmax_addr`), up
    and down with the host moments (late-fix, 2026-12-07)."""
    var hy = req.hyper
    if req.p_dev:
        raise Error("RuntimeError: mojolearn optimizer: amsgrad steps host parameters (step, step_accumulated); "
                    "device-resident parameters (params_to_device, step_device) are not served with amsgrad")
    if not _single_device(plan):
        raise Error("RuntimeError: mojolearn optimizer: amsgrad runs on one optimizer device")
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
        var ga = List[Int](length=1, fill=Int(fg.ptr()))
        var gb = List[Int](length=1, fill=n * 4)
        var r = public_clip(ctx, plan, ga, gb, Float32(hy.max_norm))
        total = r[0]
        coef = r[1]
    var h = -1
    if req.resident_wanted != 0:
        h = _open_slot(ctx, plan, req, False)
    var on_dev = h >= 0 and _on_device(h)
    var dp = ctx.enqueue_create_buffer[DType.float32](n)
    var dg = ctx.enqueue_create_buffer[DType.float32](n)
    # care-neural (2026-12-08): with a device slot the moments and max_exp_avg_sq are the slot's; the three host
    # pair buffers are then never read, so they are views of `dp` (no allocation a step; was three one-float
    # device allocations and frees a step)
    var dx = dp.create_sub_buffer[DType.float32](0, 1) if on_dev else ctx.enqueue_create_buffer[DType.float32](n)
    var dm = dp.create_sub_buffer[DType.float32](0, 1) if on_dev else ctx.enqueue_create_buffer[DType.float32](n)
    var dv = dp.create_sub_buffer[DType.float32](0, 1) if on_dev else ctx.enqueue_create_buffer[DType.float32](n)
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
    # reread (2026-12-08): from the first queued copy to the one wait, a raise first lets the device finish every
    # queued copy (they read and write fp_, fg and the caller's / pool's state words) before those buffers go
    try:
        ctx.enqueue_copy(dst_buf=dp, src_ptr=fp_.ptr())
        ctx.enqueue_copy(dst_buf=dg, src_ptr=fg.ptr())
        if on_dev:
            # late-fix: max_exp_avg_sq lives in the device slot beside m and v. The slot's first amsgrad step sizes
            # it and uploads the member's words (zeros, or a checkpoint loaded before the slot took it) ONCE; every
            # later step reads and writes it in place: nothing crosses the bus for it per step (was n up + n down)
            var xpool = OPT_POOL.get_or_create_ptr()
            if len(xpool[].x[h]) < n:
                xpool[].x[h] = ctx.enqueue_create_buffer[DType.float32](n)
                ctx.enqueue_copy(dst_buf=xpool[].x[h], src_ptr=vmax)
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
        var sc = amsgrad_scalars(lr64, hy.beta1, hy.beta2, t)
        ctx.enqueue_function[adam_amsgrad_kernel](
            dp.unsafe_ptr(), dg.unsafe_ptr(), m_view.unsafe_ptr(), v_view.unsafe_ptr(), x_view.unsafe_ptr(),
            Int32(n), Int32(1 if hy.kind == 2 else 0), Int32(1 if hy.maximize else 0),
            Float32(hy.beta1), Float32(hy.beta2), Float32(hy.eps), Float32(hy.weight_decay), Float32(lr64),
            sc[0], sc[1],
            grid_dim=(amsgrad_grid_for(n), 1, 1), block_dim=(AMSGRAD_TPB, 1, 1),
        )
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
    scatter(fp_, req.p_addr, req.p_bytes, 0, req.j)
    if clip and req.a_count == 1:
        scatter(fg, req.g_addr, req.g_bytes, 0, req.j)
    var packed = 1 if (fp_.packed or fg.packed) else 0
    _ = fp_^
    _ = fg^
    return PublicStepOut(t, h, on_dev, clip, total if clip else Float32(0.0), coef if clip else Float32(0.0),
                         Float32(lr64), packed, False)


def _caller_view(ctx: DeviceContext, address: Int, n: Int) -> DeviceBuffer[DType.float32]:
    """`n` floats of the caller's device memory at `address`, owned by the caller."""
    return DeviceBuffer[DType.float32](
        ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=address), n, owning=False)


def _caller_tensor_step(ctx: DeviceContext, plan: DevicePlan, req: PublicStep) raises -> PublicStepOut:
    """`step` of SGD / Adam / AdamW on the caller's own CUDA / ROCm tensors
    (lane w701b, `req.caller_device`: `p_addr` and `g_addr` device addresses):
    each tensor copied device to device into its slice of the slot's
    parameter and gradient buffers, the resident step with no host transfer
    (`resident_step_io`, io 0: the device-parameter step's launches), the
    parameters, and the gradients a max_norm clipped, copied back. Nothing
    crosses the host but the step's three info words, and the words are the
    host-address step's, bit for bit (the same kernels over the same
    buffers). The state stays in the optimizer's slot, on the device."""
    comptime if not OPT_DEVICE_PARAM_ENTRIES:
        raise Error("RuntimeError: mojolearn optimizer: this build steps host arrays only; give the parameters "
                    "and gradients as host arrays (PyTorch: .cpu())")
    if req.amsgrad:
        raise Error("RuntimeError: mojolearn optimizer: amsgrad steps host arrays; give the parameters and "
                    "gradients as host arrays (PyTorch: .cpu())")
    if req.p_dev:
        raise Error("RuntimeError: mojolearn optimizer: these parameters are device tensors already; "
                    "params_to_device is for host arrays")
    if req.resident_wanted == 0:
        raise Error("RuntimeError: mojolearn optimizer: device tensors need the optimizer's state on the device; "
                    "construct it without resident=False")
    registry_check(req)
    sizes_check(req.g_bytes, req.j, req.n_total)
    var hy = req.hyper
    var h = _open_slot(ctx, plan, req, True)
    if not _on_device(h):
        raise Error("RuntimeError: mojolearn optimizer: this optimizer keeps its state on the host; device "
                    "tensors need it on the device")
    opt_dev_pair(ctx, h)
    var pool = OPT_POOL.get_or_create_ptr()
    var op = I32P(unsafe_from_address=req.offsets)
    for j in range(req.j):  # driver-loop: over parameter tensors (two device copies each)
        var off = Int(op[j])
        var n_j = Int(op[j + 1]) - off
        var p_slot = pool[].p[h].create_sub_buffer[DType.float32](off, n_j)
        ctx.enqueue_copy(dst_buf=p_slot, src_buf=_caller_view(ctx, req.p_addr[j], n_j))
        var g_slot = pool[].g[h].create_sub_buffer[DType.float32](off, n_j)
        ctx.enqueue_copy(dst_buf=g_slot, src_buf=_caller_view(ctx, req.g_addr[j], n_j))
    var clip = hy.max_norm > 0.0
    var lr = Float32(step_lr(req))
    var t = req.t + 1
    var info = List[Float32](length=3, fill=Float32(0.0))
    var fp = info.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    _ = resident_step_io(
        ctx, h, 0, fp, fp, op, I32P(unsafe_from_address=req.init), fp, req.j, hy.kind, t, hy.nesterov, lr,
        Float32(hy.beta1), Float32(hy.beta2), Float32(hy.eps), Float32(hy.weight_decay), Float32(hy.momentum),
        Float32(hy.dampening), Float32(hy.max_norm) if clip else Float32(0.0), hy.maximize,
    )
    for j in range(req.j):  # driver-loop: over parameter tensors (one device copy each, two when clipped)
        var off = Int(op[j])
        var n_j = Int(op[j + 1]) - off
        var theirs = _caller_view(ctx, req.p_addr[j], n_j)
        ctx.enqueue_copy(dst_buf=theirs, src_buf=pool[].p[h].create_sub_buffer[DType.float32](off, n_j))
        if clip:
            var clipped = _caller_view(ctx, req.g_addr[j], n_j)
            ctx.enqueue_copy(dst_buf=clipped, src_buf=pool[].g[h].create_sub_buffer[DType.float32](off, n_j))
    ctx.synchronize()
    var ran = info[0] != Float32(0.0)
    var out = PublicStepOut(
        t, h, True, ran, info[1] if ran else Float32(0.0), info[2] if ran else Float32(0.0), lr, -1, False,
    )
    _ = info^
    return out


def public_step(ctx: DeviceContext, plan: DevicePlan, req: PublicStep) raises -> PublicStepOut:
    """`step`, `step_device` and `step_accumulated` of the public optimizers
    in one call (see the file docstring)."""
    if req.caller_device:
        return _caller_tensor_step(ctx, plan, req)
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        # fast-kernels2: amsgrad's own route; one Bool test per step (the
        # flag was resolved at construction), nothing inside a loop
        if req.amsgrad:
            return _amsgrad_public_step(ctx, plan, req)
    var hy = req.hyper
    var lr64 = step_lr(req)
    var t = req.t + 1
    var lr = Float32(lr64)
    var beta1 = Float32(hy.beta1)
    var beta2 = Float32(hy.beta2)
    var eps = Float32(hy.eps)
    var wd = Float32(hy.weight_decay)
    var mom = Float32(hy.momentum)
    var damp = Float32(hy.dampening)
    var max_norm = Float32(hy.max_norm)
    var clip = hy.max_norm > 0.0
    var op = I32P(unsafe_from_address=req.offsets)
    var ip = I32P(unsafe_from_address=req.init)
    var info = List[Float32](length=3, fill=Float32(0.0))
    var fp = info.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var h: Int
    var packed = -1
    var g_dev = req.g_dev

    if req.p_dev:
        # the device-parameter step (lane fam2-neural): the parameters live
        # in the slot; the gradient is uploaded, copied on the device, or
        # already there
        comptime if not OPT_DEVICE_PARAM_ENTRIES:
            raise Error("RuntimeError: mojolearn optimizer: this build has no device-resident parameter entries")
        if req.resident_wanted == 0 or req.handle < 0:
            raise Error("RuntimeError: mojolearn optimizer: device-resident parameters need a "
                        "device-resident optimizer (call params_to_device() first)")
        h = _open_slot(ctx, plan, req, True)
        if not _on_device(h):
            raise Error("RuntimeError: mojolearn optimizer: this optimizer keeps its state on the host; "
                        "device-resident parameters need a device-resident optimizer")
        var io = 0
        var fg = Flat()
        var g_host = req.g_mode == GRADS_HOST
        var acc_dev = False
        if req.a_count > 1 and _single_device(plan):
            # step_accumulated on device parameters: the clause 9.2 tree on
            # the host-given microbatches straight into the slot's gradient
            # buffer, and the step reads it there (lane migrate-neural-2: it
            # was downloaded and uploaded again; the caller's microbatches
            # stay as given, so nothing comes back down)
            var stacked = stack_microbatches(req)
            opt_dev_pair(ctx, h)
            var pool = OPT_POOL.get_or_create_ptr()
            _ = samba_accumulate_device(
                ctx, pool[].g[h], stacked.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), req.n_total,
                req.a_count, req.tokens,
            )
            _ = stacked^
            acc_dev = True
        elif req.a_count > 1:
            # several optimizer devices: the column-sharded tree on the host
            # side of each device, then the combined gradient goes up
            var stacked = stack_microbatches(req)
            fg.own = List[Float32](unsafe_uninit_length=req.n_total)
            fg.packed = True
            _ = parallel_accumulate_host(
                ctx, plan, fg.ptr(), stacked.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), req.n_total,
                req.a_count, req.tokens,
            )
            _ = stacked^
            io = 10 if clip else 2
        elif req.g_mode == GRADS_DEVICE:
            comptime if not IDN_TRAIN_DEV_TENSORS:
                raise Error("RuntimeError: mojolearn optimizer: this build has no training device arrays")
            for j in range(req.j):  # driver-loop: over parameter tensors (one device copy each)
                var n_j = Int(op[j + 1]) - Int(op[j])
                if req.g_bytes[j] != n_j:
                    raise Error("ValueError: mojolearn optimizer step_device: grads[" + String(j)
                                + "] must be a device array of " + String(n_j) + " floats")
                _ = resident_copy_dev(ctx, h, 1, req.g_addr[j], Int(op[j]), n_j, 0)
        elif req.g_mode == GRADS_HOST:
            sizes_check(req.g_bytes, req.j, req.n_total)
            fg = gather(req.g_addr, req.g_bytes, 0, req.j, req.n_total)
            io = 10 if clip else 2
        elif not req.g_dev:
            raise Error("RuntimeError: mojolearn optimizer step_device: no gradient on the device "
                        "(pass grads or call grads_to_device)")
        var gp = fg.ptr() if (g_host or (req.a_count > 1 and not acc_dev)) else fp
        _ = resident_step_io(
            ctx, h, io, fp, gp, op, ip, fp, req.j, hy.kind, t, hy.nesterov, lr, beta1, beta2, eps, wd,
            mom, damp, max_norm if clip else Float32(0.0), hy.maximize,
        )
        if clip and g_host and req.a_count == 1:
            scatter(fg, req.g_addr, req.g_bytes, 0, req.j)
        _ = fg^
        g_dev = True
    else:
        registry_check(req)
        var fp_ = gather(req.p_addr, req.p_bytes, 0, req.j, req.n_total)
        var fg = Flat()
        var g_packed: Bool
        # the state's slot, opened on the first step; an optimizer built
        # with `resident=False` keeps its state in its own host arrays
        # (exp_avg / exp_avg_sq), as it always did, and has no slot
        h = -1
        if req.resident_wanted != 0:
            h = _open_slot(ctx, plan, req, False)
        var acc_dev = False
        comptime if IDN_OPT_PARAMS_RESIDENT:
            acc_dev = req.a_count > 1 and h >= 0 and _on_device(h) and _single_device(plan)
        if acc_dev:
            # step_accumulated with the moments in a device slot: the tree
            # writes the combined gradient into the slot's gradient buffer
            # and the step reads it there (lane migrate-neural-2: it was
            # downloaded here and uploaded again by the step). The same tree
            # and the same step, so the same bits.
            var stacked = stack_microbatches(req)
            opt_dev_pair(ctx, h)
            var pool = OPT_POOL.get_or_create_ptr()
            _ = samba_accumulate_device(
                ctx, pool[].g[h], stacked.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), req.n_total,
                req.a_count, req.tokens,
            )
            _ = stacked^
            g_packed = req.j > 1
        elif req.a_count > 1:
            # step_accumulated: the clause 9.2 balanced tree in ascending
            # microbatch index, then the step on the combined gradient
            var stacked = stack_microbatches(req)
            fg.own = List[Float32](unsafe_uninit_length=req.n_total)
            fg.packed = True
            _ = parallel_accumulate_host(
                ctx, plan, fg.ptr(), stacked.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), req.n_total,
                req.a_count, req.tokens,
            )
            _ = stacked^
            g_packed = req.j > 1
        else:
            fg = gather(req.g_addr, req.g_bytes, 0, req.j, req.n_total)
            g_packed = fg.packed
        packed = 1 if (fp_.packed or g_packed) else 0
        var pp = fp_.ptr()
        var gp = fg.ptr() if not acc_dev else fp
        var mn = max_norm if clip else Float32(0.0)
        if acc_dev:
            # parameters up and down; the gradient is already in the slot
            _ = resident_step_io(
                ctx, h, OPT_IO_UP_P | OPT_IO_DOWN_P, pp, gp, op, ip, fp, req.j, hy.kind, t, hy.nesterov, lr,
                beta1, beta2, eps, wd, mom, damp, mn, hy.maximize,
            )
        elif h >= 0 and _on_device(h):
            var dev_flip = False
            comptime if IDN_OPT_PARAMS_RESIDENT and IDN_MAXIMIZE_DEV:
                dev_flip = hy.maximize
            if dev_flip:
                # lane fam2-neural: maximize negates on the device, all four
                # transfers
                _ = resident_step_io(
                    ctx, h, OPT_IO_ALL, pp, gp, op, ip, fp, req.j, hy.kind, t, hy.nesterov, lr, beta1, beta2,
                    eps, wd, mom, damp, mn, True,
                )
            else:
                _ = resident_step(
                    ctx, h, pp, gp, op, ip, fp, req.j, hy.kind, t, hy.nesterov, lr, beta1, beta2, eps, wd,
                    mom, damp, mn, hy.maximize,
                )
        else:
            var mp: F32P
            var vp: F32P
            if h >= 0:
                var pool = OPT_POOL.get_or_create_ptr()
                mp = pool[].hm[h].unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
                vp = pool[].hv[h].unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            else:
                if req.m_addr == 0 or req.v_addr == 0:
                    raise Error("RuntimeError: mojolearn optimizer: the host state arrays are missing")
                mp = F32P(unsafe_from_address=req.m_addr)
                vp = F32P(unsafe_from_address=req.v_addr)
            _ = per_call_step(
                ctx, pp, gp, mp, vp, op, ip, fp, req.j, hy.kind, t, hy.nesterov, lr, beta1, beta2, eps, wd,
                mom, damp, mn, hy.maximize,
            )
        scatter(fp_, req.p_addr, req.p_bytes, 0, req.j)
        if clip and req.a_count == 1:
            scatter(fg, req.g_addr, req.g_bytes, 0, req.j)
        _ = fp_^
        _ = fg^
    var ran = info[0] != Float32(0.0)
    var out = PublicStepOut(
        t, h, h >= 0 and _on_device(h), ran, info[1] if ran else Float32(0.0), info[2] if ran else Float32(0.0),
        lr, packed, g_dev,
    )
    _ = info^
    return out


#: `public_io` operations
comptime IO_QUERY = 0          # open a device slot if possible; report whether there is one
comptime IO_PARAMS_UP = 1
comptime IO_PARAMS_DOWN = 2
comptime IO_GRADS_UP = 3
comptime IO_PARAM_DEVICE = 5   # tensor j of the slot's parameters into a new device array


def public_io(
    ctx: DeviceContext, plan: DevicePlan, req: PublicStep, op_code: Int, tensor: Int,
) raises -> Tuple[Int, Int]:
    """`params_resident_available`, `params_to_device`, `params_to_host`,
    `grads_to_device`, `grads_to_host` and `param_device`: one call each.
    The tensors are `req.g_addr` / `req.g_bytes` (parameters or gradients,
    the registry's tensors in order). Returns (handle, result): result is 1
    / 0 for IO_QUERY, the device array handle for IO_PARAM_DEVICE, else
    the floats moved."""
    if op_code == OPT_IO_VMAX_DOWN or op_code == OPT_IO_VMAX_UP:
        # late-fix: amsgrad's max_exp_avg_sq at a stale read / a load (a `fast` library's slot; not a
        # device-parameter entry, so before the entries' availability test)
        return (req.handle, resident_vmax_io(ctx, req.handle, req.n_total, req.vmax_addr, op_code == OPT_IO_VMAX_UP))
    var h = -1
    var available = OPT_DEVICE_PARAM_ENTRIES
    if available:
        if req.handle >= 0:
            h = opt_pool_handle(req.handle, 0)
            available = _on_device(h)
        elif req.resident_wanted != 0:
            # (lane w507) the device-parameter entries open a device slot whatever the optimizer device count
            # (`_open_slot` DEVICE_PARAMS)
            h = _open_slot(ctx, plan, req, True)
        else:
            available = False
    if op_code == IO_QUERY:
        return (h, 1 if available else 0)
    if not available:
        raise Error(resident_entries_refusal())
    if op_code == IO_PARAM_DEVICE:
        comptime if not IDN_TRAIN_DEV_TENSORS:
            raise Error("RuntimeError: mojolearn optimizer: this build has no training device arrays")
        var op = I32P(unsafe_from_address=req.offsets)
        var off = Int(op[tensor])
        var n_j = Int(op[tensor + 1]) - off
        var dh = train_dev_alloc(ctx, n_j)
        try:
            _ = resident_copy_dev(ctx, h, 0, dh, off, n_j, 1)
        except error:
            try:
                train_dev_free(ctx, dh)
            except:
                pass
            raise error^
        return (h, dh)
    var which = 0 if (op_code == IO_PARAMS_UP or op_code == IO_PARAMS_DOWN) else 1
    sizes_check(req.g_bytes, req.j, req.n_total)
    var f = gather(req.g_addr, req.g_bytes, 0, req.j, req.n_total)
    if op_code == IO_PARAMS_UP or op_code == IO_GRADS_UP:
        _ = resident_put(ctx, h, which, f.ptr(), req.n_total)
    else:
        _ = resident_get(ctx, h, which, f.ptr(), req.n_total)
        scatter(f, req.g_addr, req.g_bytes, 0, req.j)
    _ = f^
    return (h, req.n_total)



# Grad-norm clip: several tensors on one optimizer device clip in place from
# the tensors' own memory; several optimizer devices take the packed buffer.
# TOMBSTONE: MOJOLEARN_CLIP_PACKED (opt-in arm, no A/B recorded in four weeks: the run-time switch since 2026-09-30, a build define since 2026-11-15) deleted 2026-11-19 by lane/fx-old-arms-triage; code recoverable at a7c89e7558.
# Restore: git apply experiments/removed/MOJOLEARN_CLIP_PACKED.patch; record in docs/TOMBSTONES.md.

def public_clip(
    ctx: DeviceContext, plan: DevicePlan, addrs: List[Int], nbytes: List[Int], max_norm: Float32,
    refuse_nonfinite: Bool = True,
) raises -> Tuple[Float32, Float32]:
    # lane w642 (N4): refuse_nonfinite False is clip_grad_norm_'s error_if_nonfinite=False (torch's default)
    """`clip_grad_norm_`: the two-level global L2 norm of the tensors and the
    in-place scale (optimizer contract section 3). Several tensors go to the
    device straight from their own memory (`identical_clip_grad_norm_addrs`)
    unless several optimizer devices ask for the packed buffer (the same
    device buffer, offsets and clip, so the same bits). Returns (pre-clip
    total norm, clamped coefficient)."""
    var j = len(addrs)
    var offsets = List[Int32](length=j + 1, fill=Int32(0))
    var op = offsets.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var n_total = 0
    for k in range(j):  # driver-loop: over gradient tensors
        n_total += nbytes[k] // 4
        op[k + 1] = Int32(n_total)
    var info = List[Float32](length=2, fill=Float32(0.0))
    var fp = info.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    # Several tensors, not packed, one optimizer device: clip straight from
    # the tensors' own memory. (Was named `multi` for "several tensors"; the
    # device test is the old `== "1"` on the plan's raw setting.)
    var single_unpacked = (j > 1 and _single_device(plan))
    if single_unpacked:
        _ = identical_clip_grad_norm_addrs_host(ctx, addrs, op, fp, j, max_norm, refuse_nonfinite)
    else:
        var f = gather(addrs, nbytes, 0, j, n_total)
        _ = parallel_clip_grad_norm_host(ctx, plan, f.ptr(), op, fp, j, max_norm, refuse_nonfinite)
        scatter(f, addrs, nbytes, 0, j)
        _ = f^
    var out = (info[0], info[1])
    _ = offsets^
    _ = info^
    return out


def public_clip_device(
    ctx: DeviceContext, addrs: List[Int], nbytes: List[Int], max_norm: Float32, refuse_nonfinite: Bool,
) raises -> Tuple[Float32, Float32]:
    """`clip_grad_norm_` of gradients the caller holds in this device's memory (lane w701b: CUDA / ROCm tensors;
    `addrs` their device addresses): scaled where they lie by the host-address form's one computation
    (`identical_clip_grad_norm_device`), nothing crossing the host but the norm and the coefficient, which are
    returned. The views own nothing: the memory is the caller's."""
    var j = len(addrs)
    var offsets = List[Int32](length=j + 1, fill=Int32(0))
    var views = List[DeviceBuffer[DType.float32]](capacity=j)
    var total = 0
    for k in range(j):  # driver-loop: over gradient tensors
        total += nbytes[k] // 4
        if total > 2147483647:
            raise Error("mojolearn training: clip_grad_norm_ gradients exceed the int32 offset range")
        offsets[k + 1] = Int32(total)
        views.append(DeviceBuffer[DType.float32](
            ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=addrs[k]), nbytes[k] // 4, owning=False))
    var info = List[Float32](length=2, fill=Float32(0.0))
    _ = identical_clip_grad_norm_device(
        ctx, views, offsets.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        info.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), j, max_norm, refuse_nonfinite,
    )
    var answer = (info[0], info[1])
    _ = views^
    _ = offsets^
    _ = info^
    return answer


def public_accumulate(
    ctx: DeviceContext, plan: DevicePlan, in_addrs: List[Int], nbytes: List[Int], out_addrs: List[Int], a_count: Int, tokens: Int,
) raises -> Int:
    """`accumulate_grads`: the A microbatches (in_addrs microbatch-major, J
    tensors each, `nbytes` per tensor) combined by the clause 9.2 balanced
    tree into the J result tensors. Returns N."""
    var req = PublicStep()
    req.j = len(out_addrs)
    req.a_count = a_count
    req.g_addr = in_addrs.copy()
    for i in range(a_count):  # driver-loop: over microbatches
        for k in range(req.j):  # driver-loop: over gradient tensors
            req.g_bytes.append(nbytes[k])
    for k in range(req.j):  # driver-loop: over gradient tensors
        req.n_total += nbytes[k] // 4
    var stacked = stack_microbatches(req)
    var f = Flat()
    f.own = List[Float32](unsafe_uninit_length=max(req.n_total, 1))
    f.packed = True
    _ = parallel_accumulate_host(
        ctx, plan, f.ptr(), stacked.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), req.n_total, a_count, tokens,
    )
    _ = stacked^
    scatter(f, out_addrs, nbytes, 0, req.j)
    _ = f^
    return req.n_total


# Plan-less entries: the native dispatch tables and the training binding call
# these; each reads the optimizer plan ONCE here and passes the value down.


def per_call_step(
    ctx: DeviceContext, pp: F32P, gp: F32P, mp: F32P, vp: F32P, op: I32P, ip: I32P, fp: F32P,
    n_tensors: Int, kind: Int, t: Int, nesterov: Int, lr: Float32, beta1: Float32, beta2: Float32,
    eps: Float32, weight_decay: Float32, momentum: Float32, dampening: Float32, max_norm: Float32,
    maximize: Bool,
) raises -> Int:
    var plan = optimizer_device_plan()
    return per_call_step(
        ctx, plan, pp, gp, mp, vp, op, ip, fp, n_tensors, kind, t, nesterov, lr, beta1, beta2,
        eps, weight_decay, momentum, dampening, max_norm, maximize,
    )


def public_step(ctx: DeviceContext, req: PublicStep) raises -> PublicStepOut:
    var plan = optimizer_device_plan()
    return public_step(ctx, plan, req)


def public_io(ctx: DeviceContext, req: PublicStep, op_code: Int, tensor: Int) raises -> Tuple[Int, Int]:
    var plan = optimizer_device_plan()
    return public_io(ctx, plan, req, op_code, tensor)


def public_clip(
    ctx: DeviceContext, addrs: List[Int], nbytes: List[Int], max_norm: Float32, refuse_nonfinite: Bool = True,
) raises -> Tuple[Float32, Float32]:
    var plan = optimizer_device_plan()
    return public_clip(ctx, plan, addrs, nbytes, max_norm, refuse_nonfinite)


def public_accumulate(
    ctx: DeviceContext, in_addrs: List[Int], nbytes: List[Int], out_addrs: List[Int], a_count: Int, tokens: Int,
) raises -> Int:
    var plan = optimizer_device_plan()
    return public_accumulate(ctx, plan, in_addrs, nbytes, out_addrs, a_count, tokens)
