# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Split conformal regression (lane nf-conformal, 2026-12-01): conformity scores on the conformalization rows, the
pinned quantile per confidence level, and the intervals of the test rows.

SCORES (MAPIE's names): "absolute" s_i = |y_i - yhat_i|; "residual_normalized" s_i = |y_i - yhat_i| / sigma_i with
a positive scale sigma_i per row (the caller's, for example a residual model's prediction). The interval of a test
row is yhat -/+ Q (absolute) or yhat -/+ Q * sigma (normalized), Q the order statistic of hazard rows 1 to 3
(conformal/common.mojo). One body per operation: conformal/words.mojo `cw_score` and `cw_bound` (the host wrappers
`score_body` and `bound_body` below, and the device kernels, call them).
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dw, dv
from conformal.common import F64P, tasks_for, sorted_words_into, order_stat, rank_at_least
from conformal.words import cw_score, cw_bound, cw_log_residual, cw_scale_of

comptime SCORE_ABSOLUTE = 0
comptime SCORE_NORMALIZED = 1


@always_inline
def score_body(y: Float64, yhat: Float64, sigma: Float64, normalized: Bool) -> Float64:
    """One conformity score: |y - yhat|, divided by the row's positive scale when normalized (IEEE, exact
    rounding; abs never leaves -0.0)."""
    return dv(cw_score(dw(y), dw(yhat), dw(sigma), normalized))


@always_inline
def bound_body(yhat: Float64, q: Float64, sigma: Float64, normalized: Bool, upper: Bool) -> Float64:
    """One interval end: yhat -/+ q (or q * sigma, the pinned product). An infinite q gives the infinite end."""
    return dv(cw_bound(dw(yhat), dw(q), dw(sigma), normalized, upper))


def split_scores(y: F64P, yhat: F64P, sigma: F64P, m: Int, normalized: Bool, dst: F64P):
    """The m conformity scores into `dst` (row-independent, across the cores). `sigma` is read only when
    normalized."""
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def body(unit: Int) {imm chunk, imm m, imm y, imm yhat, imm sigma, imm normalized, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            dst[unsafe_offset=i] = score_body(y[unsafe_offset=i], yhat[unsafe_offset=i], sigma[unsafe_offset=i] if normalized else 1.0, normalized)

    host_parallelize(body, units)


def residual_logs(given: F64P, n: Int, back: Bool, dst: F64P):
    """The logs of n residuals, or (`back`) the scales of n such logs, into `dst` (row-independent, across the cores)."""
    var units = tasks_for(n, 32 * n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm given, imm back, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var w = dw(given[unsafe_offset=i])
            dst[unsafe_offset=i] = dv(cw_scale_of(w) if back else cw_log_residual(w))

    host_parallelize(body, units)


def level_ranks(m: Int, levels: F64P, n_levels: Int) -> List[Int]:
    """k_l = ceil((m + 1) c_l), exactly (hazard row 1), one per confidence level."""
    var ranks = List[Int](length=n_levels, fill=0)
    for l in range(n_levels):  # small-loop(confidence levels: a handful)
        ranks[l] = rank_at_least(m + 1, levels[unsafe_offset=l])
    return ranks^


def level_quantiles(sorted: F64P, m: Int, ranks: List[Int], clip: Bool) -> List[Float64]:
    """Q_l: the k_l-th smallest of the m ascending scores, per level (hazard rows 2 and 3)."""
    var out = List[Float64](length=len(ranks), fill=0.0)
    for l in range(len(ranks)):  # small-loop(confidence levels)
        out[l] = order_stat(sorted, m, ranks[l], clip)
    return out^


def split_intervals(yhat: F64P, sigma: F64P, n: Int, normalized: Bool, q: List[Float64], dst: F64P):
    """dst[(i, side, l)] (C order, shape (n, 2, L)): side 0 the lower end, side 1 the upper end of test row i at
    level l."""
    var n_levels = len(q)
    var qp = F64P(unsafe_from_address=Int(q.unsafe_ptr()))
    var units = tasks_for(n, 2 * n * n_levels)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm yhat, imm sigma, imm normalized, imm qp, imm n_levels, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's test rows
            var s = sigma[unsafe_offset=i] if normalized else 1.0
            for l in range(n_levels):  # small-loop(confidence levels)
                dst[unsafe_offset=(2 * i) * n_levels + l] = bound_body(yhat[unsafe_offset=i], qp[unsafe_offset=l], s, normalized, False)
                dst[unsafe_offset=(2 * i + 1) * n_levels + l] = bound_body(yhat[unsafe_offset=i], qp[unsafe_offset=l], s, normalized, True)

    host_parallelize(body, units)
    _ = len(q)


struct SplitCalibration(Movable):
    """The conformalization step's result: the scores as given (MAPIE's `conformity_scores_`), the same words
    ascending, and the rank of every level."""
    var scores: List[Float64]
    var sorted: List[Float64]
    var ranks: List[Int]

    def __init__(out self):
        self.scores = List[Float64]()
        self.sorted = List[Float64]()
        self.ranks = List[Int]()


def split_calibrate(y: F64P, yhat: F64P, sigma: F64P, m: Int, normalized: Bool, levels: F64P,
                    n_levels: Int) -> SplitCalibration:
    """Scores, their ascending order and the level ranks of m conformalization rows."""
    var cal = SplitCalibration()
    cal.scores = List[Float64](length=m, fill=0.0)
    var sp = F64P(unsafe_from_address=Int(cal.scores.unsafe_ptr()))
    split_scores(y, yhat, sigma, m, normalized, sp)
    cal.sorted = List[Float64](length=m, fill=0.0)
    sorted_words_into(sp, m, F64P(unsafe_from_address=Int(cal.sorted.unsafe_ptr())))
    cal.ranks = level_ranks(m, levels, n_levels)
    return cal^


def split_calibrate_into(y: F64P, yhat: F64P, sigma: F64P, m: Int, normalized: Bool, scores: F64P, sorted: F64P):
    """The m scores into `scores` and their ascending copy into `sorted` (caller-owned buffers: the host column of a
    request writes the door's outputs in place)."""
    split_scores(y, yhat, sigma, m, normalized, scores)
    sorted_words_into(scores, m, sorted)
