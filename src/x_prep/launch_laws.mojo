# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE KERNELS OF THE LAWS' ONE-SAMPLE ROWS (out of x_prep/device.mojo by lane w956, a file of their own by audit w956a,
2026-12-27; the bodies are x_prep/device.mojo's former ones, unchanged: the same kernels on the same grids): six kernels a
continuous law, one a law on whole numbers that stats.fit stages (x_prep/units_rows.mojo). The k-sample tests' stood here too until
lane w969: they are x_prep/launch_ktests.mojo's.

BY GROUP OF LAWS (lane w969). Each kernel takes its law through a table T (core/law_table.mojo), and this file imports none: a
split library's unit names the table of its own range (core/device_launch_ranges.mojo: launchrows, launchrowsmore, launchlaws,
launchlawsmore and launchlawslast), so an edit of a group's file (core/law_six.mojo .. core/law_last.mojo) rebuilds the units whose
kernels hold that group and no other. The library that is one file launches them over every law's (x_prep/seam_launch.mojo).

COST (Care). A launcher is entered once a stage launch. No state: a second binary compiling this file holds nothing; the context
is the caller's. The table is a compile-time word: no thread reads it."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.law_table import LawTable
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.prep_stage_words import LAW_CODES, SK_ROWS
from x_prep.common import FP, IP
from x_prep.launch_table import launch_put, launch_table_at
#: lane w952: a continuous law's block, one kernel a formula (x_prep/stats_rows.mojo `sk_dist_form_unit`)
from x_prep.stats_rows import sk_dist_form_unit
from x_prep.stats_shared import SK_DIST_FORMS, SK_DIST_KS
from x_prep.units_rows import row_is_continuous, row_stage_served, run_rows_unit

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def laws_kernel[T: LawTable, OP: Int](f: FP, q: IP, total: Int32):
    """The stage of op word OP, a law's row over the table T, one thread a unit."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_rows_unit[T, OP](t, f, q)


def sk_dist_kernel[T: LawTable, DIST: Int, FORM: Int](f: FP, q: IP, total: Int32):
    """Lane w952: one formula FORM of the block of one continuous law DIST (x_prep/stats_rows.mojo `sk_dist_form_unit`), both
    compile-time: `laws_kernel[T, SK_ROWS + DIST]` chooses among the six by the stage's word in every thread and holds them all."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        sk_dist_form_unit[T, DIST, FORM](t, f, q)


def laws_launch[T: LawTable, K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K, one thread per unit."""
    ctx.enqueue_function[laws_kernel[T, K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK)


def _launch_form[T: LawTable, DIST: Int](form: Int, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """Lane w952: the kernel of one formula of continuous law DIST's block (`sk_dist_kernel`), the formula the stage's word 6
    (x_prep/stats_shared.mojo SK_DIST_KS ..; a word that is no other formula's is the distances', as the unit's chain reads it): at
    most five compares, once a stage launch, paid by this kind's stages alone; no thread compares the word any more."""
    comptime for k in range(SK_DIST_FORMS):
        comptime if k != SK_DIST_KS:
            if form == k:
                ctx.enqueue_function[sk_dist_kernel[T, DIST, k]](
                    f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
                )
                return
    ctx.enqueue_function[sk_dist_kernel[T, DIST, SK_DIST_KS]](
        f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
    )


# ---------------------------------------------------------------- a split library's units


def laws_device_launch[T: LawTable, K: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int,
                                            result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The generic launch of op word K as a C entry (x_prep/launch_base.mojo `base_device_launch`: the same words). A continuous
    law's row reads its formula in the stage's words on the host, hq, once."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        comptime if row_is_continuous(K):
            var words = IP(unsafe_from_address=hq)
            _launch_form[T, K - SK_ROWS](Int(words[unsafe_offset=6]), at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        else:
            laws_launch[T, K](at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def laws_launches_put[T: LawTable, LO: Int, HI: Int](table: Int, words: Int) raises:
    """The code address of every launch with an op word in [LO, HI), rows of laws of the table T, into its place of the `words`
    Int64 words at `table` (a split library's unit, once per process: core/split_device_launches.mojo). The last range ends with the
    codes' room, and its table before it: a word past the table's laws has no launch (lane w1434)."""
    comptime assert LO < HI and LO - SK_ROWS >= T.FIRST and (HI - SK_ROWS <= T.END or HI == SK_ROWS + LAW_CODES), (
        "x_prep: a unit's range of the laws' rows past its table of laws (core/device_launch_ranges.mojo, core/law_table.mojo)")
    var at = launch_table_at(table, words)
    comptime for op in range(LO, min(HI, SK_ROWS + T.END)):
        comptime if row_stage_served(op):
            launch_put(at, op, laws_device_launch[T, op])
