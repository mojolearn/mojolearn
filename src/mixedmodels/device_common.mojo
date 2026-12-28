# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the mixed-models family's device column shares (GPU-gap round, lane cov-nf-b, 2026-12-01): the block size,
the family's one process-lifetime DeviceContext slot, the thread index, the uploads, the fixed tree's level kernel
and its driver, and the gather of the rows into group order. Imported by gee_device, lmm_device, glmm_device and
reads_device (none of which imports another's driver through this file). Module state: the context slot only."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from mixedmodels.gee_words import WP, SP, mmw_tree_pair
from mixedmodels.lmm_words import mm_gather_row_w


#: Threads per block: a leaf's thread carries a group's scalars and its row loop; a small block keeps occupancy
#: from collapsing on the soft float64 arithmetic (astro's and pkpd's reasoning, every vendor).
comptime MMW_TPB = 64


#: The family's ONE process-lifetime DeviceContext (a context per call exhausts Metal command queues).
comptime MMW_CTX_SLOT = ("MojolearnMixedModelsContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                         else "MojolearnMixedModelsContextFastV1")


@always_inline
def mmw_gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def mmw_grid(units: Int) -> Int:
    return (units + MMW_TPB - 1) // MMW_TPB if units > 0 else 1


@always_inline
def _dp[dt: DType](buf: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A device buffer as a kernel's argument: the one place a launch of the general fits takes a pointer. The caller
    holds the buffer past its own wait (tools/pointer_lifetime_lint.py follows the name)."""
    return MutPointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(buf.unsafe_ptr()))


def mmw_tree_kernel(parts: WP, width: Int32, leaves: Int32, stride: Int32):
    """One level of the fixed tree: thread t adds leaf 2 s t + s into leaf 2 s t (when it exists)."""
    var i = mmw_gid() * 2 * Int(stride)
    if i + Int(stride) >= Int(leaves):
        return
    mmw_tree_pair(parts, Int(width), i, i + Int(stride))


def mm_gather_kernel(src: WP, cols: Int32, order: SP, dst: WP, n: Int32):
    """dst's sorted position k = src's input row order[k] (one thread per position; no arithmetic)."""
    var k = mmw_gid()
    if k >= Int(n):
        return
    mm_gather_row_w(k, src, Int(cols), order, dst)


def mmw_gather_device(ctx: DeviceContext, src: DeviceBuffer[DType.uint64], cols: Int, order: DeviceBuffer[DType.int64],
                      n: Int) raises -> DeviceBuffer[DType.uint64]:
    """The rows of `src` (n x cols, input order) in the layout's order, on the device."""
    var dst = ctx.enqueue_create_buffer[DType.uint64](n * cols if n * cols > 0 else 1)
    ctx.enqueue_function[mm_gather_kernel](src.unsafe_ptr(), Int32(cols), order.unsafe_ptr(), dst.unsafe_ptr(),
                                           Int32(n), grid_dim=mmw_grid(n), block_dim=MMW_TPB)
    return dst^


@always_inline
def mmw_wsrc(address: Int) -> WP:
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


def mmw_up(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` float64 words from the host address (one word when count is 0)."""
    var buf = ctx.enqueue_create_buffer[DType.uint64](count if count > 0 else 1)
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=mmw_wsrc(address))
    return buf^


def mmw_zeros(ctx: DeviceContext, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` zero words (+0.0), uploaded from a host list."""
    var host = List[Float64](length=count if count > 0 else 1, fill=0.0)
    var buf = mmw_up(ctx, Int(host.unsafe_ptr()), len(host))
    ctx.synchronize()
    _ = len(host)
    return buf^


def mmw_tree_device(ctx: DeviceContext, parts: DeviceBuffer[DType.uint64], width: Int, leaves: Int) raises:
    """The fixed tree's levels, one launch each (the host's mmw_tree_fold_host, the same pairs)."""
    var stride = 1
    while stride < leaves:  # driver-loop: over the levels of the fixed tree
        var pairs = (leaves + 2 * stride - 1) // (2 * stride)
        ctx.enqueue_function[mmw_tree_kernel](parts.unsafe_ptr(), Int32(width), Int32(leaves), Int32(stride),
                                              grid_dim=mmw_grid(pairs), block_dim=MMW_TPB)
        stride *= 2
