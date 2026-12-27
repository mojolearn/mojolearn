# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE STAGE DISPATCH SPLITS (lane w731a, 2026-12-23): the compile-time arithmetic of the one binary dispatch
over the stage kinds that x_prep/device.mojo (`_launch_split`) and x_prep/host/seam_stages.mojo (`_host_split`) unroll.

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

THE COUNT AND THE ROOM (lane w821, 2026-12-24, after the merges of lanes w816 and w818). Counted from the families' constants,
as `stage_kinds_in[0, STAGE_WORDS]()` counts them: the base family N_OPS words (177 in an `identical` image, 178 with
C08_DICTIONARY, 151 .. 165 in the others), P2M 14, F2 42, SC 13, SP 83 + lane w818's 16 = 99, and the statistics' 138 (the
tests' 30, the measures' 38, the k-sample tests' 41 and their one kind of distributions, the fits' 24, the functions' one, the
summaries' one, the censored fits' two): 483, at most 484, of 512. Lane w816 added none: its stages are rows of the summaries'
kind, as every law and every summary term since lane w765 is. 28 left was less than one lane has taken (w818: 16; w731: 42).
WHAT WAS CHOSEN, AND WHY. Nine compares tell 512 launchers apart and no more, so room comes only from a leaf that launches
nothing, or from stages that pay compares of their own below their leaf (the assertion's first way; the second, a table a
library unit, would have each runner compiled once a unit and every family that stages another's kinds proved apart: not
taken). Two runs of adjacent words became one kind each, a SPAN, whose leaf halves its own words and then makes the call an
ordinary leaf makes (`_launch_span`, `_host_span`: `_launch_kind[word]`, `_host_kind[word]`, the same kernel and grid):
- the six EMPTY ids of the base family (OPS_EMPTY_FIRST .. OPS_EMPTY_END below, 151 .. 156; five leaves saved in
  every image that has them). No builder stages them, so no stage pays the span's three compares; a program that held one
  would still launch its empty kernel, as before.
- lane w818's sixteen kinds of scikit-learn's numerical utilities (x_prep/sc_prep.mojo SP_UT_BASE, x_prep/utils_units.mojo;
  fifteen leaves saved). They arrived with this merge: no program that ran before holds one. A utility's stage now pays four
  compares more, once a stage launch, and nothing a unit: its kernel is the one it had.
Every other stage keeps its search: at most nine compares, then its launcher, with 464 kinds at most (463 in an `identical`
image) where there were 484; 48 are left. The existing kinds of one word were left alone on purpose: FunctionTransformer's 21
function codes (SP_FUNC_BASE), the fits' nine moments and the measures are each one formula a word and would each fit a span,
but their stages run today and a span would cost each of them compares it does not pay. A NEW run of kinds that one body or one
table serves is made a span (or a row of the summaries' kind) when it is written, while the room allows a choice.
THE WORDS (lane w833, 2026-12-24): the utilities' seventeenth (UT_SWAP) took the SP range's last word below ST_BASE, so the
statistics' ranges begin 100 words higher (ST_BASE 500, SM_BASE 530, SE_FIRST_WORD 763). The words between are a hole: no leaf,
no compare; an SP kind of the span takes a word there and no leaf either.
THE COUNT IS STATED: STAGE_KINDS_ABOVE and STAGE_KINDS_BASE_MOST below are written by hand and held equal by the assertions, so
a lane that adds a kind reads the room it leaves.

Evaluated by the compiler only; nothing here runs. A leaf beside the families' unit files (no device import).
"""
from x_prep.func_special_words import SE_FIRST_WORD, se_code_known
from x_prep.func_special import se_served
from x_prep.units import N_OPS
from covariance.words import COV_OPS_END
from x_prep.py2mojo import P2M_BASE, P2M_N
from x_prep.fam2 import F2_BASE, F2_N
from x_prep.markers import SC_BASE, SC_N
from x_prep.sc_prep import SP_BASE, SP_N, SP_UT_BASE
from x_prep.utils_units import UT_N
#: the statistics' ranges, held equal to the families' own counts where their units are dispatched (audit w956a)
from core.prep_stage_words import LAW_CODES, SE_BASE, SE_WORDS, SK_ROWS, ST_BASE, ST_N, SU_BASE, SX_CENSORED, SX_PLACE

#: the kinds of many words: the first op word of each, and how many it has
comptime STAGE_ROWS = SK_ROWS
comptime STAGE_ROW_COUNT = LAW_CODES
#: (lane w805) the censored likelihood's, as many words: chosen by a fit's stage word, no compare in the uncensored blocks
comptime STAGE_CENSORED = SX_CENSORED
comptime STAGE_FUNCTIONS = SE_BASE
comptime STAGE_FUNCTION_COUNT = SE_WORDS
comptime STAGE_SUMMARIES = SU_BASE
comptime STAGE_SUMMARY_COUNT = SX_PLACE - SU_BASE
#: (lane w821) the SPANS: a run of adjacent words as one kind, whose leaf halves the run and calls the word's own launcher
#: (`_launch_span`, `_host_span`). The numerical utilities' words, and the base family's empty ids where the image has them
comptime STAGE_UTILITIES = SP_UT_BASE
comptime STAGE_UTILITY_COUNT = UT_N
#: the empty op ids of every image with ops past them, 151 .. 156 (x_prep/units.mojo `run_unit` has no unit for them and no
#: builder stages them; the covariance family's ids end below them, the presence ops 157 .. begin above). An id of the run that
#: gets a unit moves OPS_EMPTY_FIRST past it or OPS_EMPTY_END below it. Kept here, not beside N_OPS: only the runners read them
comptime OPS_EMPTY_FIRST = COV_OPS_END
comptime OPS_EMPTY_END = 157
comptime STAGE_EMPTY = OPS_EMPTY_FIRST
comptime STAGE_EMPTY_COUNT = (OPS_EMPTY_END - OPS_EMPTY_FIRST) if N_OPS >= OPS_EMPTY_END else 0
#: one past the largest op word
comptime STAGE_WORDS = ST_BASE + ST_N
#: the kinds nine compares tell apart
comptime STAGE_KINDS_MAX = 512
#: (lane w821) THE COUNT, BY HAND (the module note; `check_stage_kinds` holds both equal to the families' constants). Above
#: the base family, the same in every image: P2M 14 + F2 42 + SC 13 + SP 84 (83 and the utilities' one) + the statistics' 138
#: (30 + 38 + 41 + 1 + 24 + 1 + 1 + 2).
comptime STAGE_KINDS_ABOVE = 291
#: the base family's most: N_OPS 178 (C08_DICTIONARY), less the five leaves its empty ids no longer take
comptime STAGE_KINDS_BASE_MOST = 173
#: what the nine compares still hold in the image with the most kinds: 48
comptime STAGE_HEADROOM = STAGE_KINDS_MAX - STAGE_KINDS_BASE_MOST - STAGE_KINDS_ABOVE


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
            - _family_below(op, STAGE_SUMMARIES + 1, STAGE_SUMMARY_COUNT - 1)
            - _family_below(op, STAGE_UTILITIES + 1, STAGE_UTILITY_COUNT - 1)
            - _family_below(op, STAGE_EMPTY + 1, max(STAGE_EMPTY_COUNT - 1, 0)))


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
    """The assertions of the module note and of x_prep/func_special_words.mojo, and that the families' ranges stay disjoint and
    ascending, so every op word has one leaf and one stage (no code at run time). Made by the single library's two dispatches
    (x_prep/seam_launch.mojo, x_prep/host/seam_stages.mojo) and by the units that compile the host's stages
    (x_prep/host/stages.mojo `host_stages_put`), which every library builds; never by a runner (x_prep/device.mojo,
    x_prep/host/program.mojo): the import of this file is an import of every family's (audit w956a)."""
    comptime assert N_OPS <= P2M_BASE, "x_prep: the base kinds must end below P2M_BASE"
    comptime assert P2M_BASE + P2M_N <= F2_BASE, "x_prep: the P2M kinds must end below F2_BASE"
    comptime assert F2_BASE + F2_N <= SC_BASE, "x_prep: the F2 kinds must end below SC_BASE"
    comptime assert SC_BASE + SC_N <= SP_BASE, "x_prep: the SC kinds must end below SP_BASE"
    comptime assert SP_BASE + SP_N <= ST_BASE, "x_prep: the SP kinds must end below ST_BASE"
    comptime assert SE_FIRST_WORD == STAGE_FUNCTIONS, (
        "x_prep: the special functions' op words moved: set SE_FIRST_WORD of x_prep/func_special_words.mojo to SE_BASE")
    comptime assert _function_words_agree(), (
        "x_prep: x_prep/func_special_words.mojo se_code_known names other functions than x_prep/func_special.mojo serves")
    comptime assert stage_kinds_in[0, STAGE_WORDS]() <= STAGE_KINDS_MAX, (
        "x_prep: the stage table is full: more than 512 kinds cost every stage of every program a tenth compare;"
        " make a new kind a variant of an existing one (a word of its q), or split the table by library unit")
    # (lane w821) the spans lie whole inside their families, and the count written by hand is the count
    comptime assert STAGE_UTILITIES >= SP_BASE and STAGE_UTILITIES + STAGE_UTILITY_COUNT <= SP_BASE + SP_N, (
        "x_prep: the numerical utilities' words left the SP range: STAGE_UTILITIES of x_prep/stage_split.mojo is their first")
    comptime assert N_OPS <= OPS_EMPTY_FIRST or N_OPS >= OPS_EMPTY_END, (
        "x_prep: N_OPS ends inside the run of empty op ids: set OPS_EMPTY_FIRST and OPS_EMPTY_END of x_prep/stage_split.mojo")
    comptime assert stage_kinds_in[P2M_BASE, STAGE_WORDS]() == STAGE_KINDS_ABOVE, (
        "x_prep: the stage kinds above the base family changed: set STAGE_KINDS_ABOVE of x_prep/stage_split.mojo to the new"
        " count and read STAGE_HEADROOM; under 40 left, make the new kinds a span or rows of a kind of many words")
    comptime assert stage_kinds_in[0, P2M_BASE]() <= STAGE_KINDS_BASE_MOST, (
        "x_prep: the base family has more stage kinds than STAGE_KINDS_BASE_MOST of x_prep/stage_split.mojo: set it and read"
        " STAGE_HEADROOM")
    comptime assert STAGE_HEADROOM >= 0, "x_prep: the stage kinds written by hand pass 512 (x_prep/stage_split.mojo)"
