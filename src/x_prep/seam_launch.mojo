# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DEVICE RUNNER'S STAGE DISPATCH (out of x_prep/device.mojo unchanged, lane w956, 2026-12-27; the device twin of
x_prep/host/seam_stages.mojo): which stage kernel (x_prep/launch.mojo names the files that hold them) an op word's generic
launch enqueues.

THE STAGE DISPATCH (lanes stats-kit-2 and perf-leftovers-1, 2026-11-29). Before, the generic launch at the end of a stage was a
chain: at most five range tests (P2M, F2, SC, SP, ST), then the kind's family `comptime for k: if op == k:` unrolled with no
early exit, so EVERY stage launch paid one compare per kind of its family (the base family's N_OPS = 142..178 compares, P2M 14,
F2 F2_N, SC 13, SP 55, ST 11), and each family a later lane added put one more range test in front of every later family's
stages. stats-kit-2 then built a table of STAGE_KINDS launchers and kind flags on every program run (2 allocations, 834 stores
per run, before the first stage). lane perf-leftovers-1 (2026-11-29): the launch is a COMPILE-TIME BINARY DISPATCH over the op
word (`_launch_split`: 9 compares, then the kind's comptime-generated launcher), with nothing built per run. lane w731a
(2026-12-23): the split halves the KINDS, not the range of op words (x_prep/stage_split.mojo), so the holes between the
families take no leaf and the 9 compares hold for 512 kinds. lane w821 (2026-12-24): a SPAN, a run of adjacent words, takes one
leaf and halves its own words below it (`_launch_span`: the base family's six empty ids, and the numerical utilities' sixteen
kinds, which alone pay its four compares): 464 kinds at most, 48 left. The validity test is the families' range tests
(`_stage_kind_valid`: a base kind 2 compares, the last family 12).

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/x_prep/seam_launch.mojo over this file: the same names over a
table of the launches' addresses, kept once for the process and filled a range at a time by the stack units that compile the
kernels (core/device_launch_ranges.mojo). This file instantiates every stage kernel, which no one unit of a split library may:
on the laptop that builds the Apple library they pass its memory (x_prep/launch.mojo WHAT IT COSTS TO COMPILE)."""
from max.gpu.host import DeviceContext
from core.device_launch_ranges import DEVICE_LAUNCH_BLOCK
from core.prep_stage_words import SH_FIRST
from core.law_all import AllLaws
from core.law_codes import ST_DISC_LAST
from core.law_kinds import dist_discrete
from x_prep.common import FP, IP
from x_prep.fam2 import is_f2_op
from x_prep.func_special import se_served
from x_prep.launch import _launch_kind
from x_prep.launch_censored import censored_kernel
from x_prep.launch_fits import fits_kernel
from x_prep.launch_functions import functions_kernel
from x_prep.launch_laws import _launch_form, laws_kernel
from x_prep.launch_sums import sums_kernel
from x_prep.markers import is_sc_op
from x_prep.py2mojo import is_p2m_op
from x_prep.sc_prep import is_sp_op
from x_prep.stage_split import (
    STAGE_CENSORED, STAGE_FUNCTION_COUNT, STAGE_FUNCTIONS, STAGE_LOGS, STAGE_ROW_COUNT, STAGE_ROWS, STAGE_SUMMARIES,
    STAGE_SUMMARY_COUNT, STAGE_WORDS, STAGE_EMPTY, STAGE_EMPTY_COUNT, STAGE_UTILITIES, STAGE_UTILITY_COUNT, check_stage_kinds, stage_first_kind,
    stage_kinds_in, stage_middle,
)
from x_prep.stats_tests import is_st_op
from x_prep.units import N_OPS

comptime BLOCK = DEVICE_LAUNCH_BLOCK


@always_inline
def seam_launches() raises -> Int:
    """What a program holds while its stages are launched: nothing in the single library."""
    return 0


@always_inline
def seam_launch_scratch() -> Int:
    """The storage a launch's refusal comes back through: none in the single library (a launch raises where it stands)."""
    return 0


@always_inline
def seam_launch_admit(table: Int, op: Int) raises:
    """Raises for a word that is no stage (the families' range tests; the ranges ascend)."""
    if op < 0 or not _stage_kind_valid(op):
        raise Error(String("x_prep: unknown op ", op))


@always_inline
def seam_launch_run(table: Int, mut scratch: Int, op: Int, hq: IP, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The generic launch of op, a word admitted above: 9 compares, then one call. hq: the stage's words on the host (q is
    their copy on the device)."""
    check_stage_kinds()
    _launch_split[0, STAGE_WORDS](op, hq, ctx, f, q, total)


@always_inline
def _stage_kind_valid(k: Int) -> Bool:
    """Whether k is an op word of some family (k >= 0 is tested by the caller); the ranges ascend."""
    return k < N_OPS or is_p2m_op(k) or is_f2_op(k) or is_sc_op(k) or is_sp_op(k) or is_st_op(k)


def _launch_distribution[ROWS: Int](op: Int, hq: IP, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """A kind of many words (x_prep/stage_split.mojo; ROWS: STAGE_ROWS, STAGE_CENSORED or STAGE_LOGS): the kernel of op's distribution, one
    compare a distribution, paid by this kind's stages alone. hq: the stage's words on the host (q is their copy on the device);
    a continuous law's block reads its formula there, once (`_launch_form`, lane w952)."""
    comptime for d in range(STAGE_ROW_COUNT):
        comptime if not dist_discrete(d):
            if op == ROWS + d:
                comptime if ROWS == STAGE_ROWS:
                    _launch_form[AllLaws, d](Int(hq[6]), ctx, f, q, total)
                else:
                    ctx.enqueue_function[censored_kernel[AllLaws, ROWS + d]](
                        f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
                    )
                return
    # (lane w815) the laws on whole numbers, whose likelihood and spacings stats.fit stages (lane w810: SK_DIST + the law, with
    # no row here it ended in "unknown op"): after every continuous law's compare, so no stage that ran before pays one more
    comptime if ROWS == STAGE_ROWS:
        comptime for d in range(STAGE_ROW_COUNT):
            comptime if dist_discrete(d) and d < ST_DISC_LAST:
                if op == ROWS + d:
                    ctx.enqueue_function[laws_kernel[AllLaws, ROWS + d]](
                        f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
                    )
                    return
    raise Error(String("x_prep: unknown op ", op))


def _launch_function(op: Int, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The other kind of many words (x_prep/stage_split.mojo): the kernel of op's elementwise special function, one compare a
    function, paid by this kind's stages alone."""
    comptime for c in range(STAGE_FUNCTION_COUNT):
        comptime if se_served(c):
            if op == STAGE_FUNCTIONS + c:
                ctx.enqueue_function[functions_kernel[STAGE_FUNCTIONS + c]](
                    f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
                )
                return
    raise Error(String("x_prep: unknown op ", op))


def _launch_summary[LO: Int, HI: Int](op: Int, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """The third kind of many words (x_prep/stage_split.mojo): the kernel of op's row of the summary statistics' table,
    found by halving the rows [LO, HI), paid by this kind's stages alone."""
    comptime if HI - LO <= 1:
        comptime if LO < SH_FIRST:
            ctx.enqueue_function[fits_kernel[LO]](
                f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
            )
        else:
            ctx.enqueue_function[sums_kernel[LO]](
                f, q, Int32(total), grid_dim=(total + BLOCK - 1) // BLOCK, block_dim=BLOCK,
            )
    else:
        comptime MID = (LO + HI) // 2
        if op < MID:
            _launch_summary[LO, MID](op, ctx, f, q, total)
        else:
            _launch_summary[MID, HI](op, ctx, f, q, total)


@always_inline
def _launch_span[LO: Int, HI: Int](op: Int, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """A span (lane w821, x_prep/stage_split.mojo): a run of adjacent words [LO, HI) that takes one leaf of the split. The
    leaf halves the run, one compare a level, and then makes the call an ordinary leaf makes, the word's own launcher
    (`_launch_kind`: the same kernel, the same grid). Paid by the span's stages alone, once a stage launch."""
    comptime if HI - LO <= 1:
        _launch_kind[LO](ctx, f, q, total)
    else:
        comptime MID = (LO + HI) // 2
        if op < MID:
            _launch_span[LO, MID](op, ctx, f, q, total)
        else:
            _launch_span[MID, HI](op, ctx, f, q, total)


@always_inline
def _launch_split[LO: Int, HI: Int](op: Int, hq: IP, ctx: DeviceContext, f: FP, q: IP, total: Int) raises:
    """Binary dispatch of op, a valid kind, over the kinds with op words in [LO, HI): one compare a level, then kind
    op's launcher (not inlined). hq: the stage's words on the host, handed on to the one leaf that reads one
    (`_launch_distribution`); no other leaf loads anything from it."""
    comptime KINDS = stage_kinds_in[LO, HI]()
    comptime if KINDS <= 1:
        comptime K = stage_first_kind[LO, HI]()
        comptime if K == STAGE_ROWS or K == STAGE_CENSORED or K == STAGE_LOGS:
            _launch_distribution[K](op, hq, ctx, f, q, total)
        elif K == STAGE_FUNCTIONS:
            _launch_function(op, ctx, f, q, total)
        elif K == STAGE_SUMMARIES:
            _launch_summary[STAGE_SUMMARIES, STAGE_SUMMARIES + STAGE_SUMMARY_COUNT](op, ctx, f, q, total)
        elif K == STAGE_UTILITIES:
            _launch_span[STAGE_UTILITIES, STAGE_UTILITIES + STAGE_UTILITY_COUNT](op, ctx, f, q, total)
        elif K == STAGE_EMPTY and STAGE_EMPTY_COUNT > 1:
            _launch_span[STAGE_EMPTY, STAGE_EMPTY + STAGE_EMPTY_COUNT](op, ctx, f, q, total)
        else:
            _launch_kind[K](ctx, f, q, total)
    else:
        comptime MID = stage_middle[LO, HI]()
        if op < MID:
            _launch_split[LO, MID](op, hq, ctx, f, q, total)
        else:
            _launch_split[MID, HI](op, hq, ctx, f, q, total)
