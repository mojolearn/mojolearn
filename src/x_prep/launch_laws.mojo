# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE KERNELS OF THE K-SAMPLE TESTS AND OF THE LAWS' ONE-SAMPLE ROWS (out of x_prep/device.mojo by lane w956, a file of
their own by audit w956a, 2026-12-27; the bodies are x_prep/device.mojo's former ones, unchanged: the same kernels on the same
grids): the k-sample, goodness-of-fit, normality and exact tests' and the one-sample rows, six kernels a continuous law
(x_prep/units_rows.mojo). A split library compiles them in five units by range of op words: launchrows, launchrowsmore,
launchlaws, launchlawsmore and launchlawslast (core/device_launch_ranges.mojo). The special functions' kernels and the censored
fits' stood here too until lane w962: they are x_prep/launch_functions.mojo's and x_prep/launch_censored.mojo's.
AN EDIT OF A LAW REBUILDS THESE FIVE: a row takes its law by its code from core/special_tails_eval.mojo, one table over every law
file, so the range is a parameter of the unit's root and the closure is one.

COST (Care). A launcher is entered once a stage launch. No state: a second binary compiling this file holds nothing; the context
is the caller's."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.prep_stage_words import SK_ROWS
from x_prep.common import FP, IP
from x_prep.launch_table import launch_put, launch_table_at
#: lane w952: a continuous law's block, one kernel a formula (x_prep/stats_ktests.mojo `sk_dist_form_unit`)
from x_prep.stats_ktests import SK_DIST_FORMS, SK_DIST_KS, sk_dist_form_unit
from x_prep.units_rows import row_is_continuous, row_stage_served, run_rows_unit

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def laws_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """The stage of op word OP of these families, one thread a unit."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_rows_unit[OP](t, f, q)


def sk_dist_kernel[DIST: Int, FORM: Int](f: FP, q: IP, total: Int32):
    """Lane w952: one formula FORM of the block of one continuous law DIST (x_prep/stats_ktests.mojo `sk_dist_form_unit`), both
    compile-time: `laws_kernel[SK_DIST + DIST]` chooses among the six by the stage's word in every thread and holds them all."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        sk_dist_form_unit[DIST, FORM](t, f, q)


def laws_launch[K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K, one thread per unit."""
    ctx.enqueue_function[laws_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK)


def _launch_form[DIST: Int](form: Int, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """Lane w952: the kernel of one formula of continuous law DIST's block (`sk_dist_kernel`), the formula the stage's word 6
    (x_prep/stats_ktests.mojo SK_DIST_KS ..; a word that is no other formula's is the distances', as the unit's chain reads it): at
    most five compares, once a stage launch, paid by this kind's stages alone; no thread compares the word any more."""
    comptime for k in range(SK_DIST_FORMS):
        comptime if k != SK_DIST_KS:
            if form == k:
                ctx.enqueue_function[sk_dist_kernel[DIST, k]](
                    f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
                )
                return
    ctx.enqueue_function[sk_dist_kernel[DIST, SK_DIST_KS]](
        f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
    )


# ---------------------------------------------------------------- a split library's units


def laws_device_launch[K: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int, result: Int,
                               context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The generic launch of op word K as a C entry (x_prep/launch_base.mojo `base_device_launch`: the same words). A continuous
    law's row reads its formula in the stage's words on the host, hq, once."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        comptime if row_is_continuous(K):
            var words = IP(unsafe_from_address=hq)
            _launch_form[K - SK_ROWS](Int(words[6]), at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        else:
            laws_launch[K](at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def laws_launches_put[LO: Int, HI: Int](table: Int, words: Int) raises:
    """The code address of every launch with an op word in [LO, HI) into its place of the `words` Int64 words at `table` (a split
    library's unit, once per process: core/split_device_launches.mojo)."""
    var at = launch_table_at(table, words)
    comptime for op in range(LO, HI):
        comptime if row_stage_served(op):
            launch_put(at, op, laws_device_launch[op])
