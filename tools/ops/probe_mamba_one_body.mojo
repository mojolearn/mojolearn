# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PROBE (lane purge-generated, 2026-12-03): can the Mamba host column compile
the device source itself, so tools/mamba_host_gen.py and its 30 committed
copies in mamba/host/gen/ can go (one body, `comptime` for what differs)?

The generator exists because the device drivers name `max.gpu.host`'s
`DeviceContext` / `DeviceBuffer` and launch kernels that read `block_idx`;
the host column swaps both for mamba/host/device_shim.mojo and turns each
launch into a host loop. One body needs ONE of these to hold on a CPU-only
build (the host bindings already import max.gpu modules, e.g.
core/step_phase.mojo, so importing is not the question):

  Q1  a CPU `DeviceContext(api="cpu")`: create a buffer, fill it, read it
      through `unsafe_ptr()` and copy device-to-device, with no GPU present.
      If yes, the drivers keep their signatures and only each launch gains
      `comptime if HOST_COLUMN: host_launch(<kernel>_cell ...) else:
      ctx.enqueue_function[<kernel>](...)`.
  Q2  a module-scope `comptime` alias that picks the shim's types or
      max.gpu.host's by a define, plain and parametric. If yes, the drivers
      name `ColumnContext` / `ColumnBuffer[dtype]` and the shim stays.

Neither is ever imported by the library; this file only answers Q1/Q2.

RUN OWED (orchestrator; the laptop's one compile slot; no GPU):
  bash tools/compile_slot.sh pixi run mojo build -I . -I bindings \
      tools/ops/probe_mamba_one_body.mojo -o ~/mojolearn-evidence/purge-probe/gpu_types
  bash tools/compile_slot.sh pixi run mojo build -D MOJOLEARN_HOST_COLUMN -I . -I bindings \
      tools/ops/probe_mamba_one_body.mojo -o ~/mojolearn-evidence/purge-probe/host_types
  ~/mojolearn-evidence/purge-probe/gpu_types; ~/mojolearn-evidence/purge-probe/host_types
A compile error in `q2_*` answers Q2 "no"; `q1` printing `Q1 ok 2.5 1.5`
answers Q1 "yes" (it prints the refusal otherwise).
"""
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer as GpuBuffer, DeviceContext as GpuContext
from mamba.host.device_shim import DeviceBuffer as ShimBuffer, DeviceContext as ShimContext

comptime HOST_COLUMN = is_defined["MOJOLEARN_HOST_COLUMN"]()

# Q2: the column's context and buffer types chosen at comptime.
comptime ColumnContext = ShimContext if HOST_COLUMN else GpuContext
comptime ColumnBuffer[dtype: DType] = ShimBuffer[dtype] if HOST_COLUMN else GpuBuffer[dtype]


def q2_fill(ctx: ColumnContext, mut buf: ColumnBuffer[DType.float32]) raises:
    buf.enqueue_fill(Float32(1.5))
    ctx.synchronize()


def q2() raises:
    comptime if HOST_COLUMN:
        var ctx = ColumnContext()
        var buf = ctx.enqueue_create_buffer[DType.float32](8)
        q2_fill(ctx, buf)
        print("Q2 ok (shim types)", buf.unsafe_ptr()[3])
    else:
        print("Q2 compiled (GPU types; not run without a GPU)")


# Q1: the real context on the CPU device.
def q1() raises:
    try:
        var ctx = GpuContext(api="cpu")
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
    q2()
