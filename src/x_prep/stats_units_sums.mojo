# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE UNITS OF THE LATER SUMMARY STATISTICS, BY OP WORD (out of x_prep/stats_tests.mojo's one dispatch, audit w956a,
2026-12-27; the same bodies by the same words): the distributions of vectors and of matrices, the measures of a sample's spread,
the power transforms and probability plots, and the simulated nulls with what they dispatch (graph correlation, kernel densities,
the bounded fits' population, sensitivity, the logrank test, many parameter vectors at once). None reads core/contin_laws.mojo or
core/special_tails_eval.mojo.

No state, no launch: the host's stages and the device's kernels call the one body."""
from core.prep_stage_words import (
    SH_FIRST, SH_WORDS, SJ_BASE, SJ_WORDS, SN_BASE, SN_WORDS, SY_BASE, SY_WORDS, SZ_BASE, SZ_WORDS,
)
from x_prep.common import FP, IP
from x_prep.stats_matrices import SZ_N, run_sz_unit
from x_prep.stats_nulls import SN_N, run_sn_unit
from x_prep.stats_space import SJ_N, run_sj_unit
from x_prep.stats_transforms import SY_N, run_sy_unit
from x_prep.stats_vectors import SH_BASE, SH_N, run_sh_unit


@always_inline
def check_sum_words():
    """core/prep_stage_words.mojo's numbers are these families' own (no code at run time)."""
    comptime assert SH_BASE == SH_FIRST, (
        "x_prep: x_prep/stats_vectors.mojo SH_BASE left SH_FIRST of core/prep_stage_words.mojo (its SB_WORDS is not SB_N)")
    comptime assert SH_N == SH_WORDS, "x_prep: set SH_WORDS of core/prep_stage_words.mojo to x_prep/stats_vectors.mojo SH_N"
    comptime assert SZ_N == SZ_WORDS, "x_prep: set SZ_WORDS of core/prep_stage_words.mojo to x_prep/stats_matrices.mojo SZ_N"
    comptime assert SJ_N == SJ_WORDS, "x_prep: set SJ_WORDS of core/prep_stage_words.mojo to x_prep/stats_space.mojo SJ_N"
    comptime assert SY_N == SY_WORDS, "x_prep: set SY_WORDS of core/prep_stage_words.mojo to x_prep/stats_transforms.mojo SY_N"
    comptime assert SN_N == SN_WORDS, "x_prep: set SN_WORDS of core/prep_stage_words.mojo to x_prep/stats_nulls.mojo SN_N"


@always_inline
def run_sums_unit[OP: Int](t: Int, f: FP, q: IP):
    """The unit of op word OP of these families (another family's word: nothing)."""
    check_sum_words()
    # the distributions of vectors (lane w765b)
    comptime if OP >= SH_BASE and OP < SH_BASE + SH_N:
        run_sh_unit[OP](t, f, q)
    # and the distributions of matrices (lane w765b)
    comptime if OP >= SZ_BASE and OP < SZ_BASE + SZ_N:
        run_sz_unit[OP](t, f, q)
    # and the measures of a sample's spread (lane w765b)
    comptime if OP >= SJ_BASE and OP < SJ_BASE + SJ_N:
        run_sj_unit[OP](t, f, q)
    # and the power transforms, probability plots and estimates from order statistics (lane w803)
    comptime if OP >= SY_BASE and OP < SY_BASE + SY_N:
        run_sy_unit[OP](t, f, q)
    # and the simulated nulls and the sample quantiles (lane w810)
    comptime if OP >= SN_BASE and OP < SN_BASE + SN_N:
        run_sn_unit[OP](t, f, q)
