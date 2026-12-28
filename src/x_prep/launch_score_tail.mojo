# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE KERNELS OF THE SCORECARD'S AND THE `fast` SELECTORS' P-VALUES (lane w969, 2026-12-27; x_prep/score_tail.mojo, one thread a
statistic; x_prep/launch_ks_tail.mojo's form). The single library launches one where it is asked (x_prep/seam_score_tail.mojo);
unit launchbase of a split library compiles them, beside the base family's F and chi-squared scores. The selectors' two exist
where their tiles do (x_prep/select_fast_switch.mojo SELECT_FREG, SELECT_FCLS): an `identical` library holds the scorecard's
alone.

COST (Care). Entered once a call or stage that has such a p-value. No state; the context is the caller's."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.prep_stage_words import FCLS_TAIL_WORD, FREG_TAIL_WORD, GAMMA_TAIL_WORD
from x_prep.common import FP, IP
from x_prep.launch_table import launch_put, launch_table_at
from x_prep.score_tail import fcls_tail_unit, freg_tail_unit, gamma_tail_unit
from x_prep.select_fast_switch import SELECT_FCLS, SELECT_FREG

comptime BLOCK = DEVICE_LAUNCH_BLOCK


def score_tail_kernel[OP: Int](f: FP, q: IP, total: Int32):
    """One statistic a thread, of the stage OP."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(total):
        comptime if OP == GAMMA_TAIL_WORD:
            gamma_tail_unit(t, f, q)
        elif OP == FREG_TAIL_WORD:
            freg_tail_unit(t, f, q)
        else:
            comptime assert OP == FCLS_TAIL_WORD, "x_prep/launch_score_tail.mojo: a word of another stage"
            fcls_tail_unit(t, f, q)


def score_tail_launch[OP: Int](ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The stage OP over `total` statistics, whose words are at f and the stage's own at q (device addresses)."""
    ctx.enqueue_function[score_tail_kernel[OP]](f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK)


# ---------------------------------------------------------------- a split library's unit


def score_tail_device_launch[OP: Int](total: Int, ctx: Int, f: Int, q: Int, hq: Int, unused_a: Int, unused_b: Int, result: Int,
                                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`score_tail_launch` as a C entry (x_prep/launch_base.mojo `base_device_launch`: the same words; hq is not read)."""
    try:
        var at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
        score_tail_launch[OP](at[], FP(unsafe_from_address=f), IP(unsafe_from_address=q), total)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def score_tail_launches_put(table: Int, words: Int) raises:
    """The launches' code addresses into their places of the `words` Int64 words at `table` (unit launchbase, once per process:
    core/split_device_launches.mojo)."""
    var at = launch_table_at(table, words)
    launch_put(at, GAMMA_TAIL_WORD, score_tail_device_launch[GAMMA_TAIL_WORD])
    comptime if SELECT_FREG:
        launch_put(at, FREG_TAIL_WORD, score_tail_device_launch[FREG_TAIL_WORD])
    comptime if SELECT_FCLS:
        launch_put(at, FCLS_TAIL_WORD, score_tail_device_launch[FCLS_TAIL_WORD])
