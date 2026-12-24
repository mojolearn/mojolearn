# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE STAGE DISPATCH SPLITS (lane w731a, 2026-12-23): the compile-time arithmetic of the one binary dispatch
over the stage kinds that x_prep/device.mojo (`_launch_split`) and x_prep/host/program.mojo (`_host_split`) unroll.

WHAT BOUNDS THE TABLE. A kind is a whole Int32 word of the program: no byte and no array is sized by it. The bound is
the dispatch's depth: one compare a level, so 2^9 leaves keep every stage launch at nine compares. The split used to
halve the RANGE of op words [0, ST_BASE + ST_N), holes between the families included (22 + 16 + 8 + 7 + 17 words that no
program may hold), so the range reached 511 of 512 while only 441 kinds existed. It now halves the KINDS: a hole takes
no leaf, and 512 kinds fit in the same nine compares. The op words themselves may pass 512. Past 512 kinds the
assertion below stops the build in words: a tenth compare would be paid by every stage of every program.

A KIND OF MANY WORDS (audit w745a). A formula with a row per distribution is ONE kind whose op words are SK_DIST + d: it takes
one leaf, and that leaf alone compares its words to choose the compile-time row (`_launch_distribution`,
`_host_distribution`). Six kinds of the CDF distances, and the 36 of lane w745 that brought the table to 491, are that one.
The second such kind (audit w760) is FunctionTransformer's elementwise special functions, SE_BASE + the function's public code
(x_prep/func_special.mojo; `_launch_function`, `_host_function`): 35 functions, one leaf. With it and the von Mises maps' one
kind fewer the table holds 462 kinds. The third (lane w765) is the summary statistics' terms and forms, SU_BASE + a row
(x_prep/stats_summary.mojo, then x_prep/stats_pairs.mojo, x_prep/stats_shares.mojo, x_prep/stats_ranks.mojo,
x_prep/stats_goodness.mojo, x_prep/stats_multiple.mojo, x_prep/stats_bins.mojo, x_prep/stats_vectors.mojo,
x_prep/stats_matrices.mojo, x_prep/stats_space.mojo, x_prep/stats_transforms.mojo and x_prep/stats_nulls.mojo;`_launch_summary`, `_host_summary`): one leaf, whose own compares halve its rows. 463 kinds;
466 with the step of the fits' search and the two of the location's equation (lane w774, x_prep/stats_fit.mojo SF_SEARCH_STEP,
SF_EDGE, SF_EDGE_STEP); 468 with the censored fits' two (lane w805: SX_PLACE, and SX_CENSORED + d, the fourth kind of many words,
which `_launch_distribution` and `_host_distribution` serve as they do the first).

Evaluated by the compiler only; nothing here runs. A leaf beside the families' unit files (no device import).
"""
from x_prep.func_special_words import SE_FIRST_WORD, se_code_known
from x_prep.func_special import se_served
from x_prep.units import N_OPS
from x_prep.py2mojo import P2M_BASE, P2M_N
from x_prep.fam2 import F2_BASE, F2_N
from x_prep.markers import SC_BASE, SC_N
from x_prep.sc_prep import SP_BASE, SP_N
from x_prep.stats_tests import SE_BASE, ST_BASE, ST_N, SX_CENSORED
from x_prep.stats_ktests import SK_DIST
from x_prep.func_special import SE_N
from x_prep.stats_summary import SU_BASE, SU_N
from x_prep.stats_pairs import SV_N
from x_prep.stats_shares import SW_N
from x_prep.stats_ranks import SR_N
from x_prep.stats_goodness import SG_N
from x_prep.stats_multiple import SQ_N
from x_prep.stats_bins import SB_N
from x_prep.stats_vectors import SH_N
from x_prep.stats_matrices import SZ_N
from x_prep.stats_space import SJ_N
from x_prep.stats_transforms import SY_N
from x_prep.stats_nulls import SN_N
from core.special_tails_eval import ST_DIST_COUNT

#: the kinds of many words: the first op word of each, and how many it has
comptime STAGE_ROWS = SK_DIST
comptime STAGE_ROW_COUNT = ST_DIST_COUNT
#: (lane w805) the censored likelihood's, as many words: chosen by a fit's stage word, no compare in the uncensored blocks
comptime STAGE_CENSORED = SX_CENSORED
comptime STAGE_FUNCTIONS = SE_BASE
comptime STAGE_FUNCTION_COUNT = SE_N
comptime STAGE_SUMMARIES = SU_BASE
comptime STAGE_SUMMARY_COUNT = SU_N + SV_N + SW_N + SR_N + SG_N + SQ_N + SB_N + SH_N + SZ_N + SJ_N + SY_N + SN_N
#: one past the largest op word
comptime STAGE_WORDS = ST_BASE + ST_N
#: the kinds nine compares tell apart
comptime STAGE_KINDS_MAX = 512


def _family_below(op: Int, base: Int, n: Int) -> Int:
    """The kinds of one family [base, base + n) whose op word is below `op`."""
    return min(max(op - base, 0), n)


def stage_kinds_below(op: Int) -> Int:
    """The kinds of every family whose (first) op word is below `op`."""
    return (_family_below(op, 0, N_OPS) + _family_below(op, P2M_BASE, P2M_N) + _family_below(op, F2_BASE, F2_N)
            + _family_below(op, SC_BASE, SC_N) + _family_below(op, SP_BASE, SP_N) + _family_below(op, ST_BASE, ST_N)
            - _family_below(op, STAGE_ROWS + 1, STAGE_ROW_COUNT - 1)
            - _family_below(op, STAGE_CENSORED + 1, STAGE_ROW_COUNT - 1)
            - _family_below(op, STAGE_FUNCTIONS + 1, STAGE_FUNCTION_COUNT - 1)
            - _family_below(op, STAGE_SUMMARIES + 1, STAGE_SUMMARY_COUNT - 1))


def stage_kinds_in[LO: Int, HI: Int]() -> Int:
    """The kinds with an op word in [LO, HI)."""
    return stage_kinds_below(HI) - stage_kinds_below(LO)


def stage_first_kind[LO: Int, HI: Int]() -> Int:
    """The smallest op word in [LO, HI) that is a kind (HI when there is none)."""
    var k = LO
    while k < HI and stage_kinds_below(k + 1) == stage_kinds_below(k):  # small-loop(the hole below a family)
        k += 1
    return k


def stage_middle[LO: Int, HI: Int]() -> Int:
    """The op word that leaves half of [LO, HI)'s kinds (rounded down) below it."""
    var target = stage_kinds_below(LO) + (stage_kinds_below(HI) - stage_kinds_below(LO)) // 2
    var a = LO
    var b = HI
    while b - a > 1:  # small-loop(the bisection of one split)
        var mid = (a + b) // 2
        if stage_kinds_below(mid) > target:
            b = mid
        else:
            a = mid
    return a


def _function_words_agree() -> Bool:
    """x_prep/func_special_words.mojo names the functions the runners serve (x_prep/func_special.mojo `se_served`)."""
    for c in range(STAGE_FUNCTION_COUNT + 1):  # small-loop(the table's public codes)
        if se_code_known(c) != se_served(c):
            return False
    return True


@always_inline
def check_stage_kinds():
    """The assertions of the module note and of x_prep/func_special_words.mojo, made by each runner (no code at run time)."""
    comptime assert SE_FIRST_WORD == STAGE_FUNCTIONS, (
        "x_prep: the special functions' op words moved: set SE_FIRST_WORD of x_prep/func_special_words.mojo to SE_BASE")
    comptime assert _function_words_agree(), (
        "x_prep: x_prep/func_special_words.mojo se_code_known names other functions than x_prep/func_special.mojo serves")
    comptime assert stage_kinds_in[0, STAGE_WORDS]() <= STAGE_KINDS_MAX, (
        "x_prep: the stage table is full: more than 512 kinds cost every stage of every program a tenth compare;"
        " make a new kind a variant of an existing one (a word of its q), or split the table by library unit")
