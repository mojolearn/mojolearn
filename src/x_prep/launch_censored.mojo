# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE KERNELS OF THE CENSORED FITS (out of x_prep/launch_laws.mojo by lane w962, 2026-12-27; the bodies are unchanged: the
same kernels on the same grids): the family of x_prep/units_censored.mojo, the start's sample and one kernel a continuous law, and
one more a law for the logarithms of its two tails (goodness_of_fit's samples, lane w961a). Units launchcensored,
launchcensoredmaps and launchcensoredlast of a split library compile this file, each over the tables of its own laws, both kernels
of a law in one unit (lane w969; core/device_launch_ranges.mojo): an edit of a group of laws rebuilds the one unit of them that
holds the group, an edit of x_prep/stats_censored.mojo no other launch unit than the three.

COST (Care). A launcher is entered once a stage launch. No state: a second binary compiling this file holds nothing; the context
is the caller's. The table of laws is a compile-time word: no thread reads it."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.law_table import LawTable
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.prep_stage_words import SX_CENSORED, SX_LOGS, SX_PLACE
from x_prep.common import FP, IP
from x_prep.launch_table import launch_put, launch_table_at
from x_prep.units_censored import censored_stage_served, run_censored_unit

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def censored_kernel[T: LawTable, OP: Int](f: FP, q: IP, total: Int32):
    """The stage of op word OP of this family over the table T, one thread a unit."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_censored_unit[T, OP](t, f, q)


def censored_launch[T: LawTable, K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K, one thread per unit."""
    ctx.enqueue_function[censored_kernel[T, K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK)


# ---------------------------------------------------------------- a split library's units


def censored_device_launch[T: LawTable, K: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int,
                                                result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`censored_launch[T, K]` as a C entry (x_prep/launch_base.mojo `base_device_launch`: the same words)."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        censored_launch[T, K](at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def censored_launches_put[T: LawTable](table: Int, words: Int) raises:
    """The code address of both launches of every continuous law of the table T, the likelihood's and the tails' logarithms', into
    their places of the `words` Int64 words at `table` (a split library's unit, once per process: core/split_device_launches.mojo)."""
    var at = launch_table_at(table, words)
    comptime for d in range(T.FIRST, T.END):
        comptime if censored_stage_served(SX_CENSORED + d):
            launch_put(at, SX_CENSORED + d, censored_device_launch[T, SX_CENSORED + d])
            launch_put(at, SX_LOGS + d, censored_device_launch[T, SX_LOGS + d])


def place_launch_put[T: LawTable](table: Int, words: Int) raises:
    """The launch of the start's sample, the family's one word that reads no law, likewise (T: a table its unit holds)."""
    launch_put(launch_table_at(table, words), SX_PLACE, censored_device_launch[T, SX_PLACE])
