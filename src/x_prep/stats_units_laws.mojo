# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STATISTICS' STAGE UNITS THAT READ A LAW, BY OP WORD (out of x_prep/stats_tests.mojo's one dispatch, audit w956a,
2026-12-27; the same bodies by the same words): the k-sample, goodness-of-fit, normality and exact tests' with the one-sample row
a law, FunctionTransformer's special functions (whose table, core/special_elem_eval.mojo, reads core/special_tails_eval.mojo), and
the censored fits'. The families that read no law are x_prep/stats_tests.mojo's, x_prep/stats_units_fits.mojo's and
x_prep/stats_units_sums.mojo's: a unit that compiles those is not rebuilt by an edit of a law's rows here.

No state, no launch: the host's stages and the device's kernels call the one body."""
from core.contin_d64 import CONT_COUNT
from core.prep_stage_words import (
    LAW_CODE_LAST, LAW_CODE_MAPS, LAW_CODE_MORE, LAW_CODES, SE_BASE, SE_WORDS, SK_FIRST, SK_ROWS, SX_CENSORED, SX_PLACE,
)
from core.special_tails_eval import ST_DISC_MORE, ST_DIST_COUNT, ST_MORE
from x_prep.common import FP, IP
from x_prep.func_special import SE_N, se_func_unit, se_served
from x_prep.stats_censored import censored_block, place_block
from x_prep.stats_ktests import SK_BASE, SK_DIST, SK_N, run_sk_unit


@always_inline
def check_law_words():
    """core/prep_stage_words.mojo's numbers are these families' own (no code at run time)."""
    comptime assert SK_BASE == SK_FIRST and SK_DIST == SK_ROWS, (
        "x_prep: set SM_WORDS and SK_TESTS_WORDS of core/prep_stage_words.mojo to x_prep/stats_ktests.mojo's SK_BASE and SK_DIST")
    comptime assert ST_DIST_COUNT == LAW_CODES, (
        "x_prep: set LAW_CODES of core/prep_stage_words.mojo to ST_DIST_COUNT of core/special_tails_eval.mojo")
    comptime assert ST_MORE == LAW_CODE_MORE and ST_MORE + CONT_COUNT == LAW_CODE_MAPS and ST_DISC_MORE == LAW_CODE_LAST, (
        "x_prep: set LAW_CODE_MORE, LAW_CODE_MAPS and LAW_CODE_LAST of core/prep_stage_words.mojo to ST_MORE, ST_MORE + CONT_COUNT"
        " and ST_DISC_MORE")
    comptime assert SE_N == SE_WORDS, (
        "x_prep: set SE_WORDS of core/prep_stage_words.mojo to x_prep/func_special.mojo SE_N")


@always_inline
def run_laws_unit[OP: Int](t: Int, f: FP, q: IP):
    """The unit of op word OP of these families (another family's word: nothing)."""
    check_law_words()
    # the k-sample, goodness-of-fit, normality and exact tests, and a law's one-sample row (lane w731)
    comptime if OP >= SK_BASE and OP < SK_BASE + SK_N:
        run_sk_unit[OP](t, f, q)
    # FunctionTransformer's elementwise special functions (audit w760)
    comptime if OP >= SE_BASE and OP < SE_BASE + SE_N:
        comptime if se_served(OP - SE_BASE):
            se_func_unit[OP - SE_BASE](t, f, q)
    # the fits over censored data (lane w805)
    comptime if OP == SX_PLACE:
        place_block(t, f, q)
    comptime if OP >= SX_CENSORED and OP < SX_CENSORED + ST_DIST_COUNT:
        censored_block[OP - SX_CENSORED](t, f, q)
