# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PROBE RECORD (lane purge-generated, 2026-12-03; answered by the orchestrator
the same day): can the Mamba host column compile the device source itself, so
tools/mamba_host_gen.py and its 30 generated copies in mamba/host/gen/ can go?

  Q1  a CPU `DeviceContext(api="cpu")` on a CPU-only build: create a buffer,
      fill it, copy device-to-device, synchronize and read/write through
      `unsafe_ptr()`, with no GPU present.
      ANSWER: YES (printed `Q1 ok 2.5 1.5`).

So the drivers keep `max.gpu.host`'s types on every column and each launch
reads `comptime if HOST_COLUMN: <host loop over <kernel>_cell> else:
ctx.enqueue_function[<kernel>](...)` (core/host_column.mojo; lane
mamba-one-body deleted the generator, its copies and mamba/host/device_shim.mojo).
(The second question, a module-scope `comptime` alias choosing the shim's types
or max.gpu.host's, did not compile; it went with the shim.)

Never imported by the library; this file only keeps the Q1 answer reproducible:
  bash tools/compile_slot.sh pixi run mojo build -D MOJOLEARN_COLUMN_CPU -I . -I bindings \
      tools/ops/probe_mamba_one_body.mojo -o ~/mojolearn-evidence/purge-probe/host_types
  ~/mojolearn-evidence/purge-probe/host_types
"""
from max.gpu.host import DeviceContext


def q1() raises:
    try:
        var ctx = DeviceContext(api="cpu")
        var a = ctx.enqueue_create_buffer[DType.float32](8)
        var b = ctx.enqueue_create_buffer[DType.float32](8)
        a.enqueue_fill(Float32(1.5))
        ctx.enqueue_copy(dst_buf=b, src_buf=a)
        ctx.synchronize()
        var p = a.unsafe_ptr()
        p[0] = Float32(2.5)
        print("Q1 ok", p[0], b.unsafe_ptr()[3])
        _ = a^
        _ = b^
    except e:
        print("Q1 refused:", e)


def main() raises:
    q1()
