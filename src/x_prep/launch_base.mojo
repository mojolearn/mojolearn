# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE KERNELS OF THE PREPROCESSING'S FAMILIES AND OF THE STATISTICS' TESTS AND MEASURES (out of x_prep/device.mojo by lane
w956, a file of their own by audit w956a, 2026-12-27; the bodies are x_prep/device.mojo's former ones, unchanged: the same kernels
on the same grids): the op words below SK_FIRST (core/prep_stage_words.mojo). Unit launchbase of a split library compiles this
file alone, and an edit of a law or of a later statistic rebuilds no kernel here (x_prep/launch.mojo WHAT IT COSTS TO COMPILE).

COST (Care). A launcher is entered once a stage launch. No state: a second binary compiling this file holds nothing; the context
is the caller's."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.prep_stage_words import SK_FIRST, ST_BASE
from x_prep.common import FP, IP
from x_prep.launch_table import launch_put, launch_table_at
from x_prep.units import N_OPS, run_unit
from x_prep.py2mojo import P2M_BASE, P2M_N, run_p2m_unit
#: lane fam2-prep-metrics: ops F2_BASE .. (x_prep/fam2.mojo), IDENTICAL only
from x_prep.fam2 import F2_BASE, F2_N, run_f2_unit
#: lane sc-stats-1: ops SC_BASE .. (x_prep/markers.mojo, rank_genes_groups), every build
from x_prep.markers import SC_BASE, SC_N, run_sc_unit
#: lane sc-prep-1: ops SP_BASE .. (x_prep/sc_prep.mojo, the count-data transformers), every build
from x_prep.sc_prep import SP_BASE, SP_N, run_sp_unit
#: lane stats-kit-1: ops ST_BASE .. (x_prep/stats_tests.mojo, the statistics functions), every build
from x_prep.stats_tests import run_tests_unit
# lane w734: the graphical lasso's problems, one team (block) each
from x_linear.team import LINEAR_TPB
from covariance.glasso_body import cov_glasso_problem
from covariance.words import COV_OP_GLASSO

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def prep_kernel[OP: Int](f: FP, q: IP, total: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_unit[OP](t, f, q)


def p2m_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """Lane apple-fast-py2mojo-prep: ops P2M_BASE .. (x_prep/py2mojo.mojo)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_p2m_unit[OP](t, f, q)


def f2_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """Lane fam2-prep-metrics: ops F2_BASE .. (x_prep/fam2.mojo)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_f2_unit[OP](t, f, q)


def sc_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """Lane sc-stats-1: ops SC_BASE .. (x_prep/markers.mojo)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_sc_unit[OP](t, f, q)


def sp_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """Lane sc-prep-1: ops SP_BASE .. (x_prep/sc_prep.mojo)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_sp_unit[OP](t, f, q)


def tests_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """Lane stats-kit-1: ops ST_BASE .. (x_prep/stats_tests.mojo, then x_prep/stats_measures.mojo)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_tests_unit[OP](t, f, q)


def glasso_kernel(f: FP, q: IP):
    """Lane w734: op COV_OP_GLASSO, one block per problem: the block is the team that solves it."""
    cov_glasso_problem(Int(block_idx.x), Int(thread_idx.x), Int(block_dim.x), f, q)


def base_launch[K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K: its family's kernel, one thread per unit; the graphical lasso (lane w734) one block of
    threads per unit, decided here at compile time: no other stage tests for it."""
    comptime if K == COV_OP_GLASSO:
        ctx.enqueue_function[glasso_kernel](f, q, grid_dim=total, block_dim=LINEAR_TPB)
        return
    comptime if K < N_OPS and K != COV_OP_GLASSO:
        ctx.enqueue_function[prep_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK,
                                             block_dim=BLOCK)
        return
    comptime if K >= P2M_BASE and K < P2M_BASE + P2M_N:
        ctx.enqueue_function[p2m_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK,
                                            block_dim=BLOCK)
        return
    comptime if K >= F2_BASE and K < F2_BASE + F2_N:
        ctx.enqueue_function[f2_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK,
                                           block_dim=BLOCK)
        return
    comptime if K >= SC_BASE and K < SC_BASE + SC_N:
        ctx.enqueue_function[sc_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK,
                                           block_dim=BLOCK)
        return
    comptime if K >= SP_BASE and K < SP_BASE + SP_N:
        ctx.enqueue_function[sp_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK,
                                           block_dim=BLOCK)
        return
    comptime if K >= ST_BASE and K < SK_FIRST:
        ctx.enqueue_function[tests_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK,
                                              block_dim=BLOCK)
        return
    raise Error(String("x_prep: unknown op ", K))


# ---------------------------------------------------------------- a split library's unit


def base_launch_served(op: Int) -> Bool:
    """(compile time) Op word `op` is a kind of these families (the words below SK_FIRST that x_prep/host/stages_base.mojo,
    stages_prep.mojo, stages_cells.mojo and stages_tests.mojo put); a hole between two of them is none."""
    return ((op >= 0 and op < N_OPS) or (op >= P2M_BASE and op < P2M_BASE + P2M_N)
            or (op >= F2_BASE and op < F2_BASE + F2_N) or (op >= SC_BASE and op < SC_BASE + SC_N)
            or (op >= SP_BASE and op < SP_BASE + SP_N) or (op >= ST_BASE and op < SK_FIRST))


def base_device_launch[K: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int, result: Int,
                               context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`base_launch[K]` as a C entry, so that a split library's runner calls it by its address
    (capi/split/front/x_prep/seam_launch.mojo). A NativeDescriptorCall, whose words here are: the stage's units, the address of
    the caller's DeviceContext, the device addresses of the arena and of the stage's words, the host address of the stage's
    words. The context is the caller's, read where it lies: no copy. A refusal goes back through the sink in its words."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        base_launch[K](at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def base_launches_put(table: Int, words: Int) raises:
    """The code address of every launch of these families into its place of the `words` Int64 words at `table` (unit launchbase,
    once per process: core/split_device_launches.mojo). The host's twin: x_prep/host/stages_base.mojo `base_stages_put`."""
    var at = launch_table_at(table, words)
    comptime for op in range(0, SK_FIRST):
        comptime if base_launch_served(op):
            launch_put(at, op, base_device_launch[op])
