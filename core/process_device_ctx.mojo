# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE PROCESS-LIFETIME CONTEXT PER DEVICE FOR A MULTI-GPU DRIVER (lane
metal-long-process, 2026-12-02).

`process_device_ctx[name](device_id)` is the binding's process-lifetime
context (the `_NeuralContext` slot `name` of core/neural_context.mojo) on
GPU `device_id`, created on first use and kept for the process; device 0 is
the slot's root context. It is `process_ctx` on a one-device plan rooted at
`device_id`, so the slot, its lock and its per-device list are the ones
`process_ctx` already keeps; nothing new is stored.

Why: the byte-LM replica, layer-pool, model-pool and offload schedules
opened `DeviceContext(device_id=d)` at every trainer open, a new Metal
command queue per trainer (and a key every ctx-keyed process cache,
core/ctx_key.mojo, then keeps alive). The Apple neural record of 669a8529a4
ran ~35 byte-LM trainers in one process; from then on enqueues stopped
executing and readbacks returned garbage (the document cutter's 0 offsets,
an infinity in a layer-norm weight the host never wrote, then rc 139), the
failure class core/neural_context.mojo and xtrees/common/device_liveness.mojo
record. A driver that needs two independent streams on ONE device (the
logical-shard test option of core/device_plan.mojo) keeps its own contexts
for the repeated device and does not call this for it.

Kept out of core/neural_context.mojo on purpose: that module is imported by
71 bindings, and a change there re-records all of their lanes.
"""
from max.gpu.host import DeviceContext

from core.device_plan import DevicePlan
from core.neural_context import process_ctx


def process_device_ctx[name: StaticString](device_id: Int) raises -> DeviceContext:
    """The process-lifetime context of slot `name` on GPU `device_id` (0: the
    slot's root context). Called once per driver open, never per step. A
    negative index is refused by the drivers before this and by
    `DeviceContext` otherwise."""
    var ids: List[Int] = [device_id]
    return process_ctx[name](DevicePlan(String(""), 1, device_id, ids^, True))
