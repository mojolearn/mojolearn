# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed helpers behind the sequence-lane GPU binding (`bindings/_mojolearn_x_sequence.mojo`):
device executor construction for partitioned and distributed programs."""
from max.gpu.host import DeviceContext
from sequence.exec_device import DeviceExec
from sequence.launch_profile import launch_profile_level
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.process_device_ctx import process_device_ctx

#: The distributed drivers' per-device process-lifetime contexts (a
#: `_NeuralContext` slot, core/neural_context.mojo; not the binding's own
#: `_CTX_NAME` slot, whose layout differs).
comptime _DRIVER_CTX = (
    "MojolearnXSequenceDriverContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnXSequenceDriverContextFastV3")


def device_executors(ids: List[Int]) raises -> List[DeviceExec]:
    """Open one `DeviceExec` per physical device id, in order. The first rank
    on a device takes that device's process-lifetime context
    (`process_device_ctx`, lane metal-long-process, 2026-12-02: a context per
    open is a new Metal command queue, and a long Apple process runs out of
    them); a device named again in `ids` (the logical-shard test option)
    still gets its own context, so every rank keeps its own stream."""
    var executors = List[DeviceExec]()
    if len(ids) > 1 and launch_profile_level() != 0:
        raise Error("distributed programs: process-global launch profiling cannot track concurrent GPUs")
    for k in range(len(ids)):  # small-loop(ids: physical devices): independent context ownership
        var repeated = False
        for j in range(k):  # small-loop(k: earlier ranks, at most the device list): repeated-device test
            if ids[j] == ids[k]:
                repeated = True
        if repeated:
            var own = DeviceContext(device_id=ids[k])
            executors.append(DeviceExec(own))
        else:
            var context = process_device_ctx[_DRIVER_CTX](ids[k])
            executors.append(DeviceExec(context))
    return executors^
