# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE UNITS OF THE FITS AND OF THE FIRST SUMMARY STATISTICS, BY OP WORD (out of x_prep/stats_tests.mojo's one dispatch,
audit w956a, 2026-12-27; the same bodies by the same words): the maximum-likelihood fits', the summary statistics', the location,
scale and slope tests', the frequency, p-value, entropy and distance functions', the rank associations', the goodness-of-fit
tests', the multiple comparisons' and the binned statistics'. None reads core/contin_laws.mojo or core/special_tails_eval.mojo.

No state, no launch: the host's stages and the device's kernels call the one body."""
from core.prep_stage_words import (
    SB_BASE, SB_WORDS, SF_BASE, SF_WORDS, SG_BASE, SG_WORDS, SQ_BASE, SQ_WORDS, SR_BASE, SR_WORDS, SU_BASE, SU_WORDS, SV_BASE,
    SV_WORDS, SW_BASE, SW_WORDS,
)
from x_prep.common import FP, IP
from x_prep.stats_bins import SB_N, run_sb_unit
from x_prep.stats_fit import SF_N, run_sf_unit
from x_prep.stats_goodness import SG_N, run_sg_unit
from x_prep.stats_multiple import SQ_N, run_sq_unit
from x_prep.stats_pairs import SV_N, run_sv_unit
from x_prep.stats_ranks import SR_N, run_sr_unit
from x_prep.stats_shares import SW_N, run_sw_unit
from x_prep.stats_summary import SU_N, run_su_unit


@always_inline
def check_fit_words():
    """core/prep_stage_words.mojo's counts are these families' own (no code at run time)."""
    comptime assert SF_N == SF_WORDS, "x_prep: set SF_WORDS of core/prep_stage_words.mojo to x_prep/stats_fit.mojo SF_N"
    comptime assert SU_N == SU_WORDS, "x_prep: set SU_WORDS of core/prep_stage_words.mojo to x_prep/stats_summary.mojo SU_N"
    comptime assert SV_N == SV_WORDS, "x_prep: set SV_WORDS of core/prep_stage_words.mojo to x_prep/stats_pairs.mojo SV_N"
    comptime assert SW_N == SW_WORDS, "x_prep: set SW_WORDS of core/prep_stage_words.mojo to x_prep/stats_shares.mojo SW_N"
    comptime assert SR_N == SR_WORDS, "x_prep: set SR_WORDS of core/prep_stage_words.mojo to x_prep/stats_ranks.mojo SR_N"
    comptime assert SG_N == SG_WORDS, "x_prep: set SG_WORDS of core/prep_stage_words.mojo to x_prep/stats_goodness.mojo SG_N"
    comptime assert SQ_N == SQ_WORDS, "x_prep: set SQ_WORDS of core/prep_stage_words.mojo to x_prep/stats_multiple.mojo SQ_N"
    comptime assert SB_N == SB_WORDS, "x_prep: set SB_WORDS of core/prep_stage_words.mojo to x_prep/stats_bins.mojo SB_N"


@always_inline
def run_fits_unit[OP: Int](t: Int, f: FP, q: IP):
    """The unit of op word OP of these families (another family's word: nothing)."""
    check_fit_words()
    # the maximum-likelihood fits (lane w745)
    comptime if OP >= SF_BASE and OP < SF_BASE + SF_N:
        run_sf_unit[OP](t, f, q)
    # the summary statistics (lane w765)
    comptime if OP >= SU_BASE and OP < SU_BASE + SU_N:
        run_su_unit[OP](t, f, q)
    # further rows of the same kind: the location, scale and slope tests (lane w765)
    comptime if OP >= SV_BASE and OP < SV_BASE + SV_N:
        run_sv_unit[OP](t, f, q)
    # and the frequency, p-value, entropy and distance functions (lane w765)
    comptime if OP >= SW_BASE and OP < SW_BASE + SW_N:
        run_sw_unit[OP](t, f, q)
    # and the rank associations and the cross table (lane w765b)
    comptime if OP >= SR_BASE and OP < SR_BASE + SR_N:
        run_sr_unit[OP](t, f, q)
    # and the goodness-of-fit tests (lane w765b)
    comptime if OP >= SG_BASE and OP < SG_BASE + SG_N:
        run_sg_unit[OP](t, f, q)
    # and the multiple comparisons (lane w765b)
    comptime if OP >= SQ_BASE and OP < SQ_BASE + SQ_N:
        run_sq_unit[OP](t, f, q)
    # and the binned and empirical statistics (lane w765b)
    comptime if OP >= SB_BASE and OP < SB_BASE + SB_N:
        run_sb_unit[OP](t, f, q)
