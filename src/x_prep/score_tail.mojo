# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE P-VALUES OF THE SCORECARD AND OF THE `fast` SELECTORS (lane w969, 2026-12-27; x_prep/ks_tail.mojo's form): the stages that
turn a statistic into the tail of the chi-squared or the F law, one unit a statistic.

WHY STAGES OF THEIR OWN. The logistic fit's solve (x_prep/scorecard.mojo `sc_logit_solve_unit`) and the `fast` f_regression and
f_classif tiles (x_prep/select_fast.mojo) called the incomplete gamma and the F tail where they stood, so the unit that runs the
prep programs and the scorecard compiled core/tails_d64.mojo for these numbers and every edit of a tail rebuilt it. Those
bodies write the statistic now, and the op words behind the table (core/prep_stage_words.mojo GAMMA_TAIL_WORD and the two after
it) finish it: the same function on the same float32 arguments, so the same words. A stage runs once a call that has such a
p-value, behind the body that wrote the statistic; a split library compiles it where the base family's F and chi-squared scores
are (units launchbase and stagebase).

No state, no allocation, no launch."""
from core.tails_d64 import d_gammaincc_f32
from x_prep.common import FP, IP
from x_prep.prims import _f32, mul
from x_prep.select_fast_switch import SCORE_TAIL_ASKED
from x_prep.stats import f_sf


@always_inline
def gamma_tail_unit(t: Int, f: FP, q: IP):
    """The stage of GAMMA_TAIL_WORD. f[t] holds half a chi-squared statistic of q[0] degrees of freedom; it becomes the
    statistic's upper tail, Q(q[0] / 2, f[t])."""
    f[unsafe_offset=t] = d_gammaincc_f32(mul(Float32(0.5), _f32(Int(q[unsafe_offset=0]))), f[unsafe_offset=t])


@always_inline
def _f_tail(at: Int, dfn: Float32, dfd: Float32, score: Float32, f: FP):
    if f[unsafe_offset=at] == SCORE_TAIL_ASKED:
        f[unsafe_offset=at] = f_sf(dfn, dfd, score)


@always_inline
def freg_tail_unit(t: Int, f: FP, q: IP):
    """The stage of FREG_TAIL_WORD: the p-value of column t of f_regression, whose tiles left SCORE_TAIL_ASKED in its place;
    q the f_regression stage's own words, [X, n, d, Y, CENTER, SCORES, PV, CORR, FORCE_FINITE]."""
    var n = Int(q[unsafe_offset=1])
    _f_tail(Int(q[unsafe_offset=6]) + t, Float32(1), Float32(n - 2) if Int(q[unsafe_offset=4]) != 0 else Float32(n - 1), f[unsafe_offset=Int(q[unsafe_offset=5]) + t], f)


@always_inline
def fcls_tail_unit(t: Int, f: FP, q: IP):
    """The stage of FCLS_TAIL_WORD: the p-value of column t of f_classif, likewise; q its stage's words,
    [X, n, d, Y, K, CNT, MEAN, SCORES, PV]."""
    var classes = Int(q[unsafe_offset=4])
    _f_tail(Int(q[unsafe_offset=8]) + t, Float32(classes - 1), Float32(Int(q[unsafe_offset=1]) - classes), f[unsafe_offset=Int(q[unsafe_offset=7]) + t], f)
