# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MoEBlock weights kept on the device between forwards (lane
gap-neural-overhead2, 2026-10-02).

The board's MoE cell (x (8192, 1024), E 8, F 2816) uploaded the router,
`gate_up_proj` (184 MB) and `down_proj` (92 MB) on EVERY forward: 277 MB of
PCIe per call for weights that had not changed. `moe_weights_put` copies
them once into device buffers on the sequence lane's context and returns a
handle; the GPU binding's `moe_forward` with that handle reads them in place
(`providers/python/sequence_pyapi.mojo::moe_forward_run`, the same launches on the same
words). The Python layer owns the handle: it puts a new copy when a weight
array is replaced and frees the old one (`_x_sequence_moe.MoEBlock`).
Copies only: no bit moves.

THE REGISTRY LOCK (lane lock-device, 2026-12-09; core/registry_lock.mojo): held for ONE step of the lists (an insert,
a lookup that copies the three device addresses, a removal); the uploads, the waits and the device frees run outside
it. A handle's buffers never move on the device while it is live (a growing list moves the buffer records, not the
device memory) and a handle is one layer's (one state, one thread). Before: no lock (the GIL, then the process
lock)."""
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from sequence.ops import FP
from sequence.exec_device import sequence_ctx
from core.shared_slot import SharedSlot
from core.registry_lock import RegistryLock, RegistryHold
from std.memory import UnsafePointer


struct _MoeWeights(Defaultable, Movable):
    """Per handle: router (E, D), gate_up (E, 2F, D), down (E, D, F)."""
    var lock: RegistryLock
    var router: List[DeviceBuffer[DType.float32]]
    var gate_up: List[DeviceBuffer[DType.float32]]
    var down: List[DeviceBuffer[DType.float32]]
    var ids: List[Int]
    var next_id: Int

    def __init__(out self):
        self.lock = RegistryLock()
        self.router = List[DeviceBuffer[DType.float32]]()
        self.gate_up = List[DeviceBuffer[DType.float32]]()
        self.down = List[DeviceBuffer[DType.float32]]()
        self.ids = List[Int]()
        self.next_id = 1


# V2 (lane lock-device): the lock joined the layout; name and version move together.
comptime _NAME = "MojolearnXSequenceMoeWeightsIdenticalV2" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSequenceMoeWeightsFastV2"
comptime MOE_WEIGHTS = SharedSlot[_MoeWeights, _NAME, 2]


def _up(ctx: DeviceContext, src: FP, n: Int) raises -> DeviceBuffer[DType.float32]:
    var b = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=src)
    return b^


def moe_weights_put(router: FP, gate_up: FP, down: FP, E: Int, D: Int, F: Int) raises -> Int:
    """Device copies of the three weight arrays; their handle (> 0)."""
    if E < 1 or D < 1 or F < 1:
        raise Error("moe_weights: E, D, F >= 1")
    var ctx = sequence_ctx()
    var r = _up(ctx, router, E * D)
    var gu = _up(ctx, gate_up, E * 2 * F * D)
    var dn = _up(ctx, down, E * D * F)
    # the caller's arrays may change once this returns
    ctx.synchronize()
    var s = MOE_WEIGHTS.get_or_create_ptr()
    var hold = RegistryHold(s[].lock.at())
    var h = s[].next_id
    s[].next_id += 1
    s[].router.append(r^)
    s[].gate_up.append(gu^)
    s[].down.append(dn^)
    s[].ids.append(h)
    hold.give()
    _ = ctx^
    return h


def _find(s: UnsafePointer[_MoeWeights, MutUntrackedOrigin], h: Int) -> Int:
    """Handle `h`'s index (-1: none); the caller holds the registry lock."""
    for i in range(len(s[].ids)):  # small-loop(ids: the live MoE weight handles): a handle lookup, no data
        if s[].ids[i] == h:
            return i
    return -1


def moe_weights_ptrs(h: Int) raises -> Tuple[FP, FP, FP]:
    """The device addresses of handle `h`'s router, gate_up and down (one locked step)."""
    var s = MOE_WEIGHTS.get_or_create_ptr()
    var hold = RegistryHold(s[].lock.at())
    var i = _find(s, h)
    if i < 0:
        hold.give()
        raise Error("moe_weights: no weights under handle " + String(h))
    var router = Int(s[].router[i].unsafe_ptr())
    var gate_up = Int(s[].gate_up[i].unsafe_ptr())
    var down = Int(s[].down[i].unsafe_ptr())
    hold.give()
    return (FP(unsafe_from_address=router), FP(unsafe_from_address=gate_up), FP(unsafe_from_address=down))


def moe_weights_free(h: Int) raises:
    # queued forwards may still read them
    var ctx = sequence_ctx()
    ctx.synchronize()
    _ = ctx^
    var s = MOE_WEIGHTS.get_or_create_ptr()
    var hold = RegistryHold(s[].lock.at())
    var i = _find(s, h)
    if i < 0:
        hold.give()
        raise Error("moe_weights: no weights under handle " + String(h))
    var router = s[].router.pop(i)
    var gate_up = s[].gate_up.pop(i)
    var down = s[].down.pop(i)
    _ = s[].ids.pop(i)
    hold.give()
    # the device buffers are freed after the registry step
    _ = router^
    _ = gate_up^
    _ = down^
