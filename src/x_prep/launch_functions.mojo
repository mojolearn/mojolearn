# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE KERNELS OF FunctionTransformer's SPECIAL FUNCTIONS (out of x_prep/launch_laws.mojo by lane w962, 2026-12-27; the
bodies are unchanged: the same kernels on the same grids): the family of x_prep/units_functions.mojo. Unit launchfunctions of a
split library compiles this file alone: no law's row and no statistic is in it.

COST (Care). A launcher is entered once a stage launch. No state: a second binary compiling this file holds nothing; the context
is the caller's."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.prep_stage_words import SE_BASE, SU_BASE
from x_prep.common import FP, IP
from x_prep.launch_table import launch_put, launch_table_at
from x_prep.units_functions import function_stage_served, run_functions_unit

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def functions_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """The stage of op word OP of this family, one thread a unit."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_functions_unit[OP](t, f, q)


def functions_launch[K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K, one thread per unit."""
    ctx.enqueue_function[functions_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK)


# ---------------------------------------------------------------- a split library's unit


def functions_device_launch[K: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int, result: Int,
                                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`functions_launch[K]` as a C entry (x_prep/launch_base.mojo `base_device_launch`: the same words)."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        functions_launch[K](at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def functions_launches_put(table: Int, words: Int) raises:
    """The code address of every launch of this family into its place of the `words` Int64 words at `table` (unit
    launchfunctions, once per process: core/split_device_launches.mojo)."""
    var at = launch_table_at(table, words)
    comptime for op in range(SE_BASE, SU_BASE):
        comptime if function_stage_served(op):
            launch_put(at, op, functions_device_launch[op])
