# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE KERNEL OF THE KS TESTS' TAIL (lane w962, 2026-12-27; x_prep/ks_tail.mojo `ks_tail_unit`, one thread a test): the stage the
scorecard's device runner launches behind the statistic of an asymptotic two-sided ks_2samp (x_prep/scorecard_device.mojo
`sc_ks_device` through x_prep/seam_ks_tail.mojo). The single library launches it where it is asked; unit launchlawslast of a
split library compiles it, beside the rows of the law it reads.

COST (Care). Entered once a call that asked for that p-value. No state; the context is the caller's."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK, DEVICE_LAUNCH_KS_TAIL
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from x_prep.common import FP, IP
from x_prep.ks_tail import ks_tail_unit
from x_prep.launch_table import launch_put, launch_table_at

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def ks_tail_kernel(f: FP, q: IP, total: Int32):
    """One test a thread."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        ks_tail_unit(t, f, q)


def ks_tail_launch(ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The stage over `total` tests, whose result words are at f and record words at q (device addresses)."""
    ctx.enqueue_function[ks_tail_kernel](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK)


# ---------------------------------------------------------------- a split library's unit


def ks_tail_device_launch(total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`ks_tail_launch` as a C entry (x_prep/launch_base.mojo `base_device_launch`: the same words; hq is not read)."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        ks_tail_launch(at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def ks_tail_launch_put(table: Int, words: Int) raises:
    """The launch's code address into its place of the `words` Int64 words at `table` (unit launchlawslast, once per process:
    core/split_device_launches.mojo)."""
    launch_put(launch_table_at(table, words), DEVICE_LAUNCH_KS_TAIL, ks_tail_device_launch)
