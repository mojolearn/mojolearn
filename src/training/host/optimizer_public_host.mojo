# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The public optimizers' CPU half (lane neural-optimizers, 2026-10-21): the
one native call behind each public method of `mojolearn.SGD` / `Adam` /
`AdamW`, `clip_grad_norm_` and `accumulate_grads` on a CPU-only install,
the GPU half's contract (training/optimizer_public.mojo) on the host
oracles of core/mojolearn_training_host_impl.mojo. No Python here;
bindings/optimizer_public_host_pyapi.mojo is the door.

The optimizer's state lives in a host slot here, allocated on the first
step.

THE RESIDENT PARAMETER ENTRIES (params_resident_available, params_to_device,
params_to_host, grads_to_device, grads_to_host, step_device, param_device)
run here as they run on a GPU column (training/optimizer_public.mojo
`public_io` and `public_step`'s device-parameter arm), on the host form of
that column's slot: the slot's own parameter and gradient words (`p`, `g`),
sized at their first use. params_to_device copies the caller's parameters
into `p`; a step then updates `p` and leaves the caller's arrays as they
were until params_to_host copies `p` back, the order every GPU column keeps.
The update is `optimizer_step_host_into`, the call the plain host step makes,
on those words: the same numbers as `step` on this column, which the GPU
columns' `step` and `step_device` (one kernel entry, transfers masked) equal."""
from std.memory import unsafe_memcpy

from training.mojolearn_training_host_impl import clip_grad_norm_host_into, optimizer_step_host_into
from training.amsgrad_scalars import amsgrad_step_scalars
from training.host.amsgrad_host import amsgrad_host_rows
from training.host.samba_ops_oracle import host_samba_accumulate
from training.optimizer_public_common import (
    F32P, I32P, Flat, GRADS_DEVICE, GRADS_HOST, OPT_IO_VMAX_DOWN, OPT_IO_VMAX_UP, PublicStep, PublicStepOut, gather,
    registry_check, resident_entries_refusal, scatter, sizes_check, stack_microbatches, step_lr,
)
from core.shared_slot import SharedSlot
from core.registry_lock import RegistryLock, RegistryHold


struct HostOptPool(Defaultable, Movable):
    # THE REGISTRY LOCK (lane lock-device, 2026-12-09; core/registry_lock.mojo): held for ONE step of the slot lists
    # (an open, a close, a slot's check and the copy of its two moment addresses); the moments' copies and the step's
    # arithmetic run outside it on those addresses (a slot's moment buffers never move while it is open: an open
    # that grows the outer lists moves the inner List records, not their heap buffers; a slot is one optimizer
    # state's, one state one thread). Before: no lock (the GIL, then the core's process lock).
    var lock: RegistryLock
    var m: List[List[Float32]]
    var v: List[List[Float32]]
    #: floats held by each slot; 0 marks a free slot
    var held: List[Int]
    #: the slot's resident parameters and gradient (the host form of the GPU pool's `p` / `g` device buffers): empty
    #: until the slot's first resident entry (`host_resident_pair`), then the slot's floats each and never moved
    #: while the slot is open
    var p: List[List[Float32]]
    var g: List[List[Float32]]

    def __init__(out self):
        self.lock = RegistryLock()
        self.m = List[List[Float32]]()
        self.v = List[List[Float32]]()
        self.held = List[Int]()
        self.p = List[List[Float32]]()
        self.g = List[List[Float32]]()


# V3: the resident parameter and gradient words joined the layout (V2, lane lock-device: the lock); name and version
# move together.
comptime HOST_OPT_POOL = SharedSlot[HostOptPool, "MojolearnNeuralTrainingOptPoolHostV3", 3]


def _slot_refusal(pool: Pointer[HostOptPool, MutUntrackedOrigin], h: Int, want: Int) -> String:
    """The refusal text of slot `h` asked for `want` floats ("" when it is open and holds them); read under the
    pool's lock."""
    if h < 0 or h >= len(pool[].held) or pool[].held[h] == 0:
        return "optimizer_resident: handle " + String(h) + " is not open"
    if want > 0 and pool[].held[h] != want:
        return ("optimizer_resident: handle " + String(h) + " holds "
                + String(pool[].held[h]) + " floats, the call names " + String(want))
    return String("")


def host_slot(h: Int, want: Int) raises -> Int:
    var pool = HOST_OPT_POOL.get_or_create_ptr()
    var hold = RegistryHold(pool[].lock.at())
    var refusal = _slot_refusal(pool, h, want)
    hold.give()
    if refusal.byte_length() > 0:
        raise Error(refusal)
    return h


def host_moments(h: Int, want: Int) raises -> Tuple[Int, Int]:
    """One locked step: slot `h`'s check (holding `want` floats when want > 0) and its two moment addresses."""
    var pool = HOST_OPT_POOL.get_or_create_ptr()
    var hold = RegistryHold(pool[].lock.at())
    var refusal = _slot_refusal(pool, h, want)
    if refusal.byte_length() > 0:
        hold.give()
        raise Error(refusal)
    var m = Int(pool[].m[h].unsafe_ptr())
    var v = Int(pool[].v[h].unsafe_ptr())
    hold.give()
    return (m, v)


def host_open(n: Int) raises -> Int:
    if n < 1:
        raise Error("optimizer_resident_open: n_total must be >= 1, got " + String(n))
    # the moments are made outside the lock and moved in
    var m = List[Float32](length=n, fill=Float32(0.0))
    var v = List[Float32](length=n, fill=Float32(0.0))
    var pool = HOST_OPT_POOL.get_or_create_ptr()
    var hold = RegistryHold(pool[].lock.at())
    var h = -1
    for j in range(len(pool[].held)):  # driver-loop: over optimizer handle slots (a free one)
        if pool[].held[j] == 0 and h < 0:
            h = j
    if h < 0:
        pool[].m.append(m^)
        pool[].v.append(v^)
        pool[].p.append(List[Float32]())
        pool[].g.append(List[Float32]())
        pool[].held.append(n)
        h = len(pool[].held) - 1
        hold.give()
        return h
    # a reused slot's resident words were freed at its close (`host_close`)
    pool[].m[h] = m^
    pool[].v[h] = v^
    pool[].held[h] = n
    hold.give()
    return h


def host_close(handle: Int) raises -> Int:
    var pool = HOST_OPT_POOL.get_or_create_ptr()
    var hold = RegistryHold(pool[].lock.at())
    var refusal = _slot_refusal(pool, handle, 0)
    if refusal.byte_length() > 0:
        hold.give()
        raise Error(refusal)
    var m = List[Float32]()
    var v = List[Float32]()
    var p = List[Float32]()
    var g = List[Float32]()
    swap(pool[].m[handle], m)
    swap(pool[].v[handle], v)
    swap(pool[].p[handle], p)
    swap(pool[].g[handle], g)
    pool[].held[handle] = 0
    hold.give()
    _ = m^  # the moments and the resident words are freed after the registry step
    _ = v^
    _ = p^
    _ = g^
    return handle


def host_resident_pair(h: Int, want: Int) raises -> Tuple[Int, Int]:
    """The addresses of slot `h`'s resident parameter and gradient words (the slot's floats each; `want` > 0: the
    slot must hold that many). Sized, zero filled, at the slot's first resident entry: made outside the lock and
    swapped in under it (one slot is one optimizer state's, one state one thread), then never moved while the slot
    is open. Every later call is one locked step: the check and the two addresses."""
    var pool = HOST_OPT_POOL.get_or_create_ptr()
    var hold = RegistryHold(pool[].lock.at())
    var refusal = _slot_refusal(pool, h, want)
    if refusal.byte_length() > 0:
        hold.give()
        raise Error(refusal)
    var n = pool[].held[h]
    if len(pool[].p[h]) == n and len(pool[].g[h]) == n:
        var p_at = Int(pool[].p[h].unsafe_ptr())
        var g_at = Int(pool[].g[h].unsafe_ptr())
        hold.give()
        return (p_at, g_at)
    hold.give()
    var p_new = List[Float32](length=n, fill=Float32(0.0))
    var g_new = List[Float32](length=n, fill=Float32(0.0))
    var again = RegistryHold(pool[].lock.at())
    swap(pool[].p[h], p_new)
    swap(pool[].g[h], g_new)
    var p_made = Int(pool[].p[h].unsafe_ptr())
    var g_made = Int(pool[].g[h].unsafe_ptr())
    again.give()
    _ = p_new^  # what the slot held before (empty), freed after the registry step
    _ = g_new^
    return (p_made, g_made)


def host_resident_param_copy_to(handle: Int, off: Int, n: Int, dst: Int) raises:
    """`n` floats of slot `handle`'s resident parameters at float offset `off` into the host words at `dst` (a new
    tensor of a host session: `param_device`). The checks are the GPU column's (training/optimizer_public.mojo
    `resident_param_copy_to`): an open slot whose resident parameters hold the range. One copy of the tensor's
    floats; nothing is kept beside the slot's own words."""
    var pool = HOST_OPT_POOL.get_or_create_ptr()
    var hold = RegistryHold(pool[].lock.at())
    var refusal = _slot_refusal(pool, handle, 0)
    if refusal.byte_length() > 0:
        hold.give()
        raise Error(refusal)
    var held = len(pool[].p[handle])
    var src = Int(pool[].p[handle].unsafe_ptr()) if held > 0 else 0
    hold.give()
    if n < 1 or off < 0 or off + n > held:
        raise Error("RuntimeError: optimizer.param_device: call params_to_device() first")
    unsafe_memcpy(dest=F32P(unsafe_from_address=dst), src=F32P(unsafe_from_address=src).unsafe_offset(off), count=n)


def host_download(handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
    """The slot's moments into host memory (an address of 0 skips that moment)."""
    var moments = host_moments(handle, n)
    if m_addr != 0:
        unsafe_memcpy(dest=F32P(unsafe_from_address=m_addr), src=F32P(unsafe_from_address=moments[0]), count=n)
    if v_addr != 0:
        unsafe_memcpy(dest=F32P(unsafe_from_address=v_addr), src=F32P(unsafe_from_address=moments[1]), count=n)
    return n


def host_upload(handle: Int, m_addr: Int, v_addr: Int, n: Int) raises -> Int:
    """Host memory into the slot's moments (an address of 0 leaves that moment)."""
    var moments = host_moments(handle, n)
    if m_addr != 0:
        unsafe_memcpy(dest=F32P(unsafe_from_address=moments[0]), src=F32P(unsafe_from_address=m_addr), count=n)
    if v_addr != 0:
        unsafe_memcpy(dest=F32P(unsafe_from_address=moments[1]), src=F32P(unsafe_from_address=v_addr), count=n)
    return n


def _host_open_slot(req: PublicStep) raises -> Int:
    """The optimizer's slot, opened on its first use (the GPU half's `_open_slot`): a state the caller has touched
    (a load_state_dict, an assignment, a read) is copied in; an untouched one is the slot's own zeros."""
    if req.handle >= 0:
        return req.handle
    var h = host_open(req.n_total)
    if not req.pristine and req.m_addr != 0 and req.v_addr != 0:
        _ = host_upload(h, req.m_addr, req.v_addr, req.n_total)
    return h


def _resident_tensors_copy(addrs: List[Int], nbytes: List[Int], count: Int, words: F32P, up: Bool):
    """The registry's `count` tensors (addrs / nbytes, in order) into the slot's resident words at `words` (`up`) or
    those words back into the tensors: one memcpy per tensor, straight between the two (no packed copy)."""
    var at = 0
    for j in range(count):  # driver-loop: over the registry's tensors (one memcpy each)
        var floats = nbytes[j] // 4
        if floats > 0:
            var tensor_words = F32P(unsafe_from_address=addrs[j])
            if up:
                unsafe_memcpy(dest=words.unsafe_offset(at), src=tensor_words, count=floats)
            else:
                unsafe_memcpy(dest=tensor_words, src=words.unsafe_offset(at), count=floats)
        at += floats


def _update(req: PublicStep, p: F32P, g: F32P, m: F32P, v: F32P, op: I32P, ip: I32P, fp: F32P, lr: Float32, t: Int) raises:
    """The clip and the update of step t on packed words, the one call both host steps make: `optimizer_step_host_into`, or
    with amsgrad=True (one Bool test a step) the clip, then training/host/amsgrad_host.mojo with max_exp_avg_sq in the
    member's own words (`vmax_addr`), where they stay: a host slot keeps none. fp: [clipped, total norm, coefficient]."""
    var hy = req.hyper
    var max_norm = Float32(hy.max_norm) if hy.max_norm > 0.0 else Float32(0.0)
    if not req.amsgrad:
        _ = optimizer_step_host_into(
            p, g, m, v, op, ip, fp, req.j, hy.kind, t, hy.nesterov, lr, Float32(hy.beta1), Float32(hy.beta2),
            Float32(hy.eps), Float32(hy.weight_decay), Float32(hy.momentum), Float32(hy.dampening), max_norm, hy.maximize,
        )
        return
    if req.vmax_addr == 0:
        raise Error("RuntimeError: mojolearn optimizer: the amsgrad state (max_exp_avg_sq) is missing")
    if max_norm > Float32(0.0):
        _ = clip_grad_norm_host_into(g, op, fp.unsafe_offset(1), req.j, max_norm)
        fp[unsafe_offset=0] = Float32(1.0)
    var sc = amsgrad_step_scalars(step_lr(req), hy.beta1, hy.beta2, t)
    amsgrad_host_rows(
        p, g, m, v, F32P(unsafe_from_address=req.vmax_addr), req.n_total, hy.kind == 2, hy.maximize, Float32(hy.beta1),
        Float32(hy.beta2), Float32(hy.eps), Float32(hy.weight_decay), lr, sc[0], sc[1])


def _resident_step_host(req: PublicStep) raises -> PublicStepOut:
    """A step on the slot's resident parameters (`step_device`, and `step` / `step_accumulated` after
    params_to_device): the GPU half's device-parameter arm (training/optimizer_public.mojo `public_step`, `req.p_dev`)
    in its order and words. The gradient is the caller's (copied into the slot's gradient words, where a later
    gradient-less step_device and grads_to_host read it), the microbatch tree's result, or already in the slot; the
    update is the plain host step's one call on the slot's words; a clipped host gradient is written back into the
    caller's tensors. The caller's parameter arrays are not touched (params_to_host writes them)."""
    var hy = req.hyper
    if req.resident_wanted == 0 or req.handle < 0:
        raise Error("RuntimeError: mojolearn optimizer: device-resident parameters need a "
                    "device-resident optimizer (call params_to_device() first)")
    var lr = Float32(step_lr(req))
    var t = req.t + 1
    var clip = hy.max_norm > 0.0
    var op = I32P(unsafe_from_address=req.offsets)
    var ip = I32P(unsafe_from_address=req.init)
    var info = List[Float32](length=3, fill=Float32(0.0))
    var fp = info.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var h = req.handle
    var n = req.n_total
    var pair = host_resident_pair(h, n)
    var pw = F32P(unsafe_from_address=pair[0])
    var gw = F32P(unsafe_from_address=pair[1])
    var g_host = False
    if req.a_count > 1:
        # step_accumulated on resident parameters: the clause 9.2 tree of the host-given microbatches into the
        # slot's gradient words; the caller's microbatches stay as given
        var stacked = stack_microbatches(req)
        var combined = host_samba_accumulate(stacked, n, req.a_count, req.tokens)
        unsafe_memcpy(dest=gw, src=combined.unsafe_ptr(), count=n)
        _ = stacked^
        _ = combined^
    elif req.g_mode == GRADS_HOST:
        sizes_check(req.g_bytes, req.j, n)
        _resident_tensors_copy(req.g_addr, req.g_bytes, req.j, gw, True)
        g_host = True
    elif not req.g_dev:
        raise Error("RuntimeError: mojolearn optimizer step_device: no gradient on the device "
                    "(pass grads or call grads_to_device)")
    var moments = host_moments(h, 0)
    _update(req, pw, gw, F32P(unsafe_from_address=moments[0]), F32P(unsafe_from_address=moments[1]), op, ip, fp, lr, t)
    if clip and g_host:
        # the clipped gradient back into the caller's tensors (the GPU column's clipped-gradient download)
        _resident_tensors_copy(req.g_addr, req.g_bytes, req.j, gw, False)
    var ran = info[0] != Float32(0.0)
    var out = PublicStepOut(
        t, h, False, ran, info[1] if ran else Float32(0.0), info[2] if ran else Float32(0.0), lr, -1, True,
    )
    _ = info^
    return out


def public_io_host(req: PublicStep, op_code: Int, tensor: Int) raises -> Tuple[Int, Int]:
    """`params_resident_available` (0), `params_to_device` (1), `params_to_host` (2), `grads_to_device` (3) and
    `grads_to_host` (4) on the host: the GPU half's `public_io` on the slot's resident words. The tensors are
    `req.g_addr` / `req.g_bytes` (parameters or gradients, the registry's tensors in order). Returns (handle,
    result): 1 / 0 for the query, else the floats moved. An optimizer built with `resident=False` has no slot: the
    query answers 0 and the transfers are refused in every column's words. One memcpy per tensor, straight between
    the caller's tensor and the slot's words (no packed copy)."""
    if op_code == OPT_IO_VMAX_DOWN or op_code == OPT_IO_VMAX_UP:
        return (req.handle, 0)  # amsgrad's max_exp_avg_sq is the member's words, stepped in place (`_update`)
    var h = -1
    var available = True
    if req.handle >= 0:
        h = host_slot(req.handle, 0)
    elif req.resident_wanted != 0:
        h = _host_open_slot(req)
    else:
        available = False
    if op_code == 0:
        return (h, 1 if available else 0)
    if not available:
        raise Error(resident_entries_refusal())
    if op_code < 1 or op_code > 4:
        raise Error("RuntimeError: mojolearn optimizer: this build has no training device arrays")
    sizes_check(req.g_bytes, req.j, req.n_total)
    var pair = host_resident_pair(h, req.n_total)
    var words = F32P(unsafe_from_address=pair[0] if op_code <= 2 else pair[1])
    _resident_tensors_copy(req.g_addr, req.g_bytes, req.j, words, op_code == 1 or op_code == 3)
    return (h, req.n_total)


def public_step_host(req: PublicStep) raises -> PublicStepOut:
    """`step`, `step_accumulated` and `step_device` on the host. Resident parameters (after params_to_device) step
    in the slot (`_resident_step_host`); otherwise the caller's arrays are stepped in place."""
    if req.g_mode == GRADS_DEVICE:
        raise Error("RuntimeError: mojolearn optimizer: this build has no training device arrays")
    if req.p_dev:
        return _resident_step_host(req)
    if req.device_op or req.g_mode != GRADS_HOST:
        raise Error("RuntimeError: mojolearn optimizer: step_device: call params_to_device() first")
    var hy = req.hyper
    var lr = Float32(step_lr(req))
    var t = req.t + 1
    var clip = hy.max_norm > 0.0
    var op = I32P(unsafe_from_address=req.offsets)
    var ip = I32P(unsafe_from_address=req.init)
    var info = List[Float32](length=3, fill=Float32(0.0))
    var fp = info.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    registry_check(req)
    var fpar = gather(req.p_addr, req.p_bytes, 0, req.j, req.n_total)
    var fg = Flat()
    var g_packed: Bool
    if req.a_count > 1:
        var stacked = stack_microbatches(req)
        var combined = host_samba_accumulate(stacked, req.n_total, req.a_count, req.tokens)
        fg.own = combined^
        fg.packed = True
        g_packed = req.j > 1
    else:
        fg = gather(req.g_addr, req.g_bytes, 0, req.j, req.n_total)
        g_packed = fg.packed
    # the state's slot, opened on the first step; an optimizer built with
    # `resident=False` keeps its state in its own host arrays and has none
    var h = -1
    var mp: F32P
    var vp: F32P
    if req.resident_wanted != 0:
        h = _host_open_slot(req)
        # one locked step: the slot's check (was `host_slot`) and its two moment addresses
        var moments = host_moments(h, 0)
        mp = F32P(unsafe_from_address=moments[0])
        vp = F32P(unsafe_from_address=moments[1])
    else:
        if req.m_addr == 0 or req.v_addr == 0:
            raise Error("RuntimeError: mojolearn optimizer: the host state arrays are missing")
        mp = F32P(unsafe_from_address=req.m_addr)
        vp = F32P(unsafe_from_address=req.v_addr)
    _update(req, fpar.ptr(), fg.ptr(), mp, vp, op, ip, fp, lr, t)
    scatter(fpar, req.p_addr, req.p_bytes, 0, req.j)
    if clip and req.a_count == 1:
        scatter(fg, req.g_addr, req.g_bytes, 0, req.j)
    var packed = 1 if (fpar.packed or g_packed) else 0
    _ = fpar^
    _ = fg^
    var ran = info[0] != Float32(0.0)
    var out = PublicStepOut(
        t, h, False, ran, info[1] if ran else Float32(0.0), info[2] if ran else Float32(0.0), lr, packed, False,
    )
    _ = info^
    return out


def public_clip_host(
    addrs: List[Int], nbytes: List[Int], max_norm: Float32, refuse_nonfinite: Bool = True,
) raises -> Tuple[Float32, Float32]:
    """`clip_grad_norm_` on the host: the packed registry through the host
    clip, scaled in place. Returns (pre-clip total norm, coefficient).
    `refuse_nonfinite` False: error_if_nonfinite=False (lane w642)."""
    var j = len(addrs)
    var offsets = List[Int32](length=j + 1, fill=Int32(0))
    var op = offsets.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var n_total = 0
    for k in range(j):  # driver-loop: over gradient tensors
        n_total += nbytes[k] // 4
        op[unsafe_offset=k + 1] = Int32(n_total)
    var info = List[Float32](length=2, fill=Float32(0.0))
    var fp = info.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var f = gather(addrs, nbytes, 0, j, n_total)
    _ = clip_grad_norm_host_into(f.ptr(), op, fp, j, max_norm, refuse_nonfinite)
    scatter(f, addrs, nbytes, 0, j)
    _ = f^
    var out = (info[0], info[1])
    _ = offsets^
    _ = info^
    return out


def public_accumulate_host(
    in_addrs: List[Int], nbytes: List[Int], out_addrs: List[Int], a_count: Int, tokens: Int,
) raises -> Int:
    """`accumulate_grads` on the host (the clause 9.2 tree,
    `host_samba_accumulate`). Returns N."""
    var req = PublicStep()
    req.j = len(out_addrs)
    req.a_count = a_count
    req.g_addr = in_addrs.copy()
    for i in range(a_count):  # driver-loop: over microbatches
        for k in range(req.j):  # driver-loop: over gradient tensors
            req.g_bytes.append(nbytes[k])
    for k in range(req.j):  # driver-loop: over gradient tensors
        req.n_total += nbytes[k] // 4
    if req.n_total < 1 or a_count < 1:
        raise Error("mojolearn samba ops: accumulate n and accumulation_steps must be at least 1")
    var stacked = stack_microbatches(req)
    var f = Flat()
    f.own = host_samba_accumulate(stacked, req.n_total, a_count, tokens)
    f.packed = True
    scatter(f, out_addrs, nbytes, 0, req.j)
    _ = f^
    return req.n_total
