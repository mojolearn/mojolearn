# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE KERNELS OF THE K-SAMPLE, GOODNESS-OF-FIT, NORMALITY AND EXACT TESTS (out of x_prep/launch_laws.mojo by lane w969,
2026-12-27; the bodies are unchanged: the same kernels on the same grids): the op words [SK_FIRST, SK_ROWS), one kernel each
(x_prep/stats_ktests.mojo `run_sk_unit`). Unit launchrows of a split library compiles this file (core/device_launch_ranges.mojo).
It reads no table of laws, so an edit of these tests rebuilds that unit alone of the units that launch.

COST (Care). A launcher is entered once a stage launch. No state: a second binary compiling this file holds nothing; the context
is the caller's."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.prep_stage_words import SK_FIRST, SK_ROWS
from x_prep.common import FP, IP
from x_prep.launch_table import launch_put, launch_table_at
from x_prep.stats_ktests import run_sk_unit

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def ktests_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """The stage of op word OP of this family, one thread a unit."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_sk_unit[OP](t, f, q)


def ktests_launch[K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K, one thread per unit."""
    ctx.enqueue_function[ktests_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK)


# ---------------------------------------------------------------- a split library's unit


def ktests_device_launch[K: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int, result: Int,
                                 context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`ktests_launch[K]` as a C entry (x_prep/launch_base.mojo `base_device_launch`: the same words)."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        ktests_launch[K](at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def ktests_launches_put(table: Int, words: Int) raises:
    """The code address of every launch of this family into its place of the `words` Int64 words at `table` (unit launchrows, once
    per process: core/split_device_launches.mojo)."""
    var at = launch_table_at(table, words)
    comptime for op in range(SK_FIRST, SK_ROWS):
        launch_put(at, op, ktests_device_launch[op])
