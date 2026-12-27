# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE KERNELS OF THE LATER SUMMARY STATISTICS (out of x_prep/device.mojo by lane w956, a file of their own by audit w956a,
2026-12-27; the bodies are unchanged: the same kernels on the same grids): the families of x_prep/stats_units_sums.mojo. Unit
launchsums of a split library compiles this file alone; it imports no law's rows (core/contin_laws.mojo,
core/special_tails_eval.mojo), so an edit of one does not rebuild it.

COST (Care). A launcher is entered once a stage launch. No state: a second binary compiling this file holds nothing; the context
is the caller's."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.prep_stage_words import SH_FIRST, SX_PLACE
from x_prep.common import FP, IP
from x_prep.launch_table import launch_put, launch_table_at
from x_prep.stats_units_sums import run_sums_unit

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def sums_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """The stage of op word OP of these families, one thread a unit."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_sums_unit[OP](t, f, q)


def sums_launch[K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K, one thread per unit."""
    ctx.enqueue_function[sums_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK)


# ---------------------------------------------------------------- a split library's unit


def sums_device_launch[K: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int, result: Int,
                               context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`sums_launch[K]` as a C entry (x_prep/launch_base.mojo `base_device_launch`: the same words)."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        sums_launch[K](at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def sums_launches_put(table: Int, words: Int) raises:
    """The code address of every launch of these families into its place of the `words` Int64 words at `table` (unit launchsums,
    once per process: core/split_device_launches.mojo)."""
    var at = launch_table_at(table, words)
    comptime for op in range(SH_FIRST, SX_PLACE):
        launch_put(at, op, sums_device_launch[op])
