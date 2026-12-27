# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE OP WORD'S GENERIC LAUNCH ON THE DEVICE (out of x_prep/device.mojo, lane w956, 2026-12-27; the device twin of
x_prep/host/stages.mojo): the stage kernels (one thread a unit of the word's family) and their launchers, `_launch_kind[K]`
and `_launch_form[DIST]`. The bodies are x_prep/device.mojo's former ones, unchanged: the same kernels on the same grids.

WHAT IT COSTS TO COMPILE. A kernel is a module of its own that holds a copy of every function it reaches, and the compiler
builds every kernel of a library before it hands the first to the device's tools. Unit prep held them all: about 1,300 kernels
and some 10 GiB of compiler memory on the laptop that builds the Apple library, and more than its 16 GiB once a continuous law
was six kernels (lane w952). A split library compiles them by ranges of op words in stack units of their own
(`device_launches_put`, core/device_launch_ranges.mojo); the single library's dispatch (x_prep/seam_launch.mojo) names them all.
x_prep/device.mojo imports neither this file nor a family's unit file any more: an edit of a family's kernel rebuilds the units
that launch it, not unit prep.

COST (Care). A launcher is entered once a stage launch, as it was. Nothing a thread runs changes: a kernel is the one it was.
The C entry `device_launch` is a split library's only: one call by its address a stage (capi/split/front/x_prep/seam_launch.mojo).
No state: a second binary compiling this file holds nothing; the context is the caller's."""
from std.atomic import Atomic, Ordering
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK, DEVICE_LAUNCH_WORDS
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.special_tails_eval import dist_discrete, ST_DISC_LAST
from x_prep.common import FP, IP
from x_prep.units import N_OPS, run_unit
from x_prep.py2mojo import P2M_BASE, P2M_N, run_p2m_unit
#: lane fam2-prep-metrics: ops F2_BASE .. (x_prep/fam2.mojo), IDENTICAL only
from x_prep.fam2 import F2_BASE, F2_N, run_f2_unit
#: lane sc-stats-1: ops SC_BASE .. (x_prep/markers.mojo, rank_genes_groups), every build
from x_prep.markers import SC_BASE, SC_N, run_sc_unit
#: lane sc-prep-1: ops SP_BASE .. (x_prep/sc_prep.mojo, the count-data transformers), every build
from x_prep.sc_prep import SP_BASE, SP_N, run_sp_unit
#: lane stats-kit-1: ops ST_BASE .. (x_prep/stats_tests.mojo, the statistics functions), every build
from x_prep.stats_tests import ST_BASE, ST_N, run_st_unit
#: lane w952: a continuous law's block, one kernel a formula (x_prep/stats_ktests.mojo `sk_dist_form_unit`)
from x_prep.stats_ktests import SK_DIST_FORMS, SK_DIST_KS, sk_dist_form_unit
from x_prep.stage_split import (
    STAGE_CENSORED, STAGE_FUNCTION_COUNT, STAGE_FUNCTIONS, STAGE_ROW_COUNT, STAGE_ROWS, STAGE_WORDS, check_stage_kinds,
)
from x_prep.func_special import se_served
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


def st_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """Lane stats-kit-1: ops ST_BASE .. (x_prep/stats_tests.mojo)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        run_st_unit[OP](t, f, q)


def sk_dist_kernel[DIST: Int, FORM: Int](f: FP, q: IP, total: Int32):
    """Lane w952: one formula FORM of the block of one continuous law DIST (x_prep/stats_ktests.mojo `sk_dist_form_unit`), both
    compile-time: `st_kernel[SK_DIST + DIST]` chose among the six by the stage's word in every thread and held them all."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        sk_dist_form_unit[DIST, FORM](t, f, q)


def glasso_kernel(f: FP, q: IP):
    """Lane w734: op COV_OP_GLASSO, one block per problem: the block is the team that solves it."""
    cov_glasso_problem(Int(block_idx.x), Int(thread_idx.x), Int(block_dim.x), f, q)


def _launch_kind[K: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of kind K: its family's kernel, one thread per unit (the chain's former body); the graphical
    lasso (lane w734) one block of threads per unit, decided here at compile time: no other stage tests for it."""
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
    comptime if K >= ST_BASE and K < ST_BASE + ST_N:
        ctx.enqueue_function[st_kernel[K]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK,
                                           block_dim=BLOCK)
        return
    raise Error(String("x_prep: unknown op ", K))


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


def device_launch_served(op: Int) -> Bool:
    """(compile time) Op word `op` has a generic launch: the words x_prep/seam_launch.mojo's dispatch reaches
    (x_prep/host/stages.mojo `host_stage_served`'s twin, the same words)."""
    if op >= STAGE_ROWS and op < STAGE_ROWS + STAGE_ROW_COUNT:
        return not dist_discrete(op - STAGE_ROWS) or op - STAGE_ROWS < ST_DISC_LAST
    if op >= STAGE_CENSORED and op < STAGE_CENSORED + STAGE_ROW_COUNT:
        return not dist_discrete(op - STAGE_CENSORED)
    if op >= STAGE_FUNCTIONS and op < STAGE_FUNCTIONS + STAGE_FUNCTION_COUNT:
        return se_served(op - STAGE_FUNCTIONS)
    return ((op >= 0 and op < N_OPS) or (op >= P2M_BASE and op < P2M_BASE + P2M_N)
            or (op >= F2_BASE and op < F2_BASE + F2_N) or (op >= SC_BASE and op < SC_BASE + SC_N)
            or (op >= SP_BASE and op < SP_BASE + SP_N) or (op >= ST_BASE and op < ST_BASE + ST_N))


@always_inline
def check_launch_kinds():
    """The assertions the runner made at its generic launch (no code at run time): the families' ranges stay disjoint and
    ascending, so every op word has one launch, and x_prep/stage_split.mojo's own. Made by the single library's dispatch
    (x_prep/seam_launch.mojo) and by every unit of a split library that compiles launches (`device_launches_put`)."""
    comptime assert N_OPS <= P2M_BASE, "x_prep: the base kinds must end below P2M_BASE"
    comptime assert P2M_BASE + P2M_N <= F2_BASE, "x_prep: the P2M kinds must end below F2_BASE"
    comptime assert F2_BASE + F2_N <= SC_BASE, "x_prep: the F2 kinds must end below SC_BASE"
    comptime assert SC_BASE + SC_N <= SP_BASE, "x_prep: the SC kinds must end below SP_BASE"
    comptime assert SP_BASE + SP_N <= ST_BASE, "x_prep: the SP kinds must end below ST_BASE"
    check_stage_kinds()


@always_inline
def launch_word[K: Int](hq: IP, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of op word K, a served word (`device_launch_served`): a continuous law's row reads its formula in the
    stage's words on the host, hq, once (`_launch_form`, lane w952); every other word is its family's kernel (`_launch_kind`).
    A split library's C entry (`device_launch`) is its one caller, inlined there; the single library's dispatch
    (x_prep/seam_launch.mojo) makes the same choice in its leaves, as it did in x_prep/device.mojo."""
    comptime if K >= STAGE_ROWS and K < STAGE_ROWS + STAGE_ROW_COUNT:
        comptime if not dist_discrete(K - STAGE_ROWS):
            _launch_form[K - STAGE_ROWS](Int(hq[6]), ctx, f, q, total)
        else:
            _launch_kind[K](ctx, f, q, total)
    else:
        _launch_kind[K](ctx, f, q, total)


def device_launch[K: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`launch_word[K]` as a C entry, so that a split library's runner calls it by its address
    (capi/split/front/x_prep/seam_launch.mojo; a NativeDescriptorCall, whose words here are: the stage's units, the address of
    the caller's DeviceContext, the device addresses of the arena and of the stage's words, the host address of the stage's
    words). The context is the caller's, read where it lies: no copy. A refusal goes back through the sink in its words."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        launch_word[K](IP(unsafe_from_address=hq), at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def _code_of(launch: NativeDescriptorCall) -> Int64:
    """The code address of a launch (x_prep/host/stages.mojo `_code_of`'s form; core/split_unit.mojo, which has the same, is a
    split build's only and this file is the single library's too)."""
    var held = launch
    var code = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return Int64(code)


def device_launches_put[LO: Int, HI: Int](table: Int, words: Int) raises:
    """The code address of every launch with an op word in [LO, HI) into its place of the `words` Int64 words at `table` (a split
    library's unit, once per process: core/split_device_launches.mojo; release stores). x_prep/host/stages.mojo
    `host_stages_put`'s twin."""
    comptime assert STAGE_WORDS <= DEVICE_LAUNCH_WORDS, (
        "x_prep: the stage table passed DEVICE_LAUNCH_WORDS of core/device_launch_ranges.mojo: raise it, and the slot's version"
        " with it (core/split_device_launches.mojo)")
    check_launch_kinds()
    if words != DEVICE_LAUNCH_WORDS:
        raise Error("RuntimeError: mojolearn core: the device launch table has " + String(words) + " words, not "
                    + String(DEVICE_LAUNCH_WORDS))
    var at = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table)
    comptime for op in range(LO, HI if HI < STAGE_WORDS else STAGE_WORDS):
        comptime if device_launch_served(op):
            Atomic.store[ordering=Ordering.RELEASE](at + op, _code_of(device_launch[op]))
