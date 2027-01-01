# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE STAGE OF A MODEL'S FORWARD INTO ITS IDENTITY TRACE, THE NAME BUILT ONLY FOR A TRACE THAT IS ON (lane w1359).

A block's forward records some twenty stages a call, each under `prefix` plus the stage's own name. Joined at the call, the
name was a heap allocation a stage, a block, a step and a generated token, whatever the trace: `IdentityTrace.record_device`
looked at `enabled` after it was handed the string. Here the test comes first and a trace that is off costs one Bool.

A leaf beside core/identity_trace.mojo and not a method of it: every unit compiles that file, and only the models that record
named stages compile this one."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.identity_trace import IdentityTrace


@always_inline
def trace_stage(
    mut trace: IdentityTrace, ctx: DeviceContext, prefix: String, stage: StaticString,
    buf: DeviceBuffer[DType.float32], count: Int,
) raises:
    """`trace.record_device` of the first `count` floats of `buf` under `prefix` + `stage`; nothing when the trace is off."""
    if trace.enabled:
        trace.record_device[DType.float32](ctx, prefix + String(stage), buf, count)
