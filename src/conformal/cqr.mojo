# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Conformalized quantile regression (Romano, Patterson and Candes 2019; lane nf-conformal, 2026-12-01).

Two quantile models give a lower and an upper prediction lo(x), hi(x) at levels (1 - c) / 2 and (1 + c) / 2 (the
tree's QuantileRegressor, or any pair the caller supplies). On the conformalization rows:

- symmetric correction: E_i = max(lo_i - y_i, y_i - hi_i), Q the k-th smallest with k = ceil((m + 1) c) (hazard
  row 1); the interval is [lo - Q, hi + Q].
- asymmetric correction (separate tails): E_lo,i = lo_i - y_i and E_hi,i = y_i - hi_i, each with its own Q at the
  one-tail rank ceil((m + 1) * half_level(c)) (conformal/common.mojo `rank_half_upper`); the interval is
  [lo - Q_lo, hi + Q_hi].

A score is negative when the model's band already holds the row with room to spare: the correction then narrows
the band. -0.0 is folded to +0.0 before the sort (`canon0`). The scores are elementwise (rows across the cores); the
three sorts are the family's one parallel sort. One body per operation, shared with the device kernels:
conformal/words.mojo `cw_cqr_low`, `cw_cqr_high`, `cw_cqr_sym` (the host wrappers below call them).
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dw, dv
from conformal.common import (
    F64P, up, tasks_for, sorted_words_into,
)
from conformal.words import cw_cqr_low, cw_cqr_high, cw_cqr_sym, cw_cqr_q, cw_cqr_lower, cw_cqr_upper


@always_inline
def cqr_low_body(y: Float64, lo: Float64) -> Float64:
    """The lower tail's score: how far the row lies below the lower prediction (negative inside the band)."""
    return dv(cw_cqr_low(dw(y), dw(lo)))


@always_inline
def cqr_high_body(y: Float64, hi: Float64) -> Float64:
    """The upper tail's score: how far the row lies above the upper prediction."""
    return dv(cw_cqr_high(dw(y), dw(hi)))


def cqr_scores(y: F64P, lo: F64P, hi: F64P, m: Int, dst_low: F64P, dst_high: F64P, dst_sym: F64P):
    """The two tails' scores and the symmetric score max(low, high) of m rows, across the cores."""
    var units = tasks_for(m, 3 * m)
    var chunk = host_predict_chunk(m, units)

    def body(unit: Int) {imm chunk, imm m, imm y, imm lo, imm hi, imm dst_low, imm dst_high, imm dst_sym}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            var a = cqr_low_body(y[unsafe_offset=i], lo[unsafe_offset=i])
            var b = cqr_high_body(y[unsafe_offset=i], hi[unsafe_offset=i])
            dst_low[unsafe_offset=i] = a
            dst_high[unsafe_offset=i] = b
            dst_sym[unsafe_offset=i] = dv(cw_cqr_sym(dw(a), dw(b)))

    host_parallelize(body, units)


struct CqrCalibration(Movable):
    """The conformalization step: the two tails' scores as given (row-major (m, 2): lower, upper), and the
    ascending copies of the lower, upper and symmetric scores."""
    var scores: List[Float64]
    var sorted_low: List[Float64]
    var sorted_high: List[Float64]
    var sorted_sym: List[Float64]

    def __init__(out self):
        self.scores = List[Float64]()
        self.sorted_low = List[Float64]()
        self.sorted_high = List[Float64]()
        self.sorted_sym = List[Float64]()


def cqr_calibrate_into(y: F64P, lo: F64P, hi: F64P, m: Int, scores: F64P, sorted_low: F64P, sorted_high: F64P,
                       sorted_sym: F64P):
    """The conformalization step into caller-owned buffers: the two tails' scores row-major (m, 2) and the ascending
    copies of the lower, upper and symmetric scores (the host column of a request writes the door's outputs)."""
    var low = List[Float64](length=max(m, 1), fill=0.0)
    var high = List[Float64](length=max(m, 1), fill=0.0)
    var sym = List[Float64](length=max(m, 1), fill=0.0)
    var lp = F64P(unsafe_from_address=Int(low.unsafe_ptr()))
    var hp = F64P(unsafe_from_address=Int(high.unsafe_ptr()))
    var sp = F64P(unsafe_from_address=Int(sym.unsafe_ptr()))
    cqr_scores(y, lo, hi, m, lp, hp, sp)
    sorted_words_into(lp, m, sorted_low)
    sorted_words_into(hp, m, sorted_high)
    sorted_words_into(sp, m, sorted_sym)
    var units = tasks_for(m, 2 * m)
    var chunk = host_predict_chunk(m, units)

    def pair(unit: Int) {imm chunk, imm m, imm lp, imm hp, imm scores}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            scores[unsafe_offset=2 * i] = lp[unsafe_offset=i]
            scores[unsafe_offset=2 * i + 1] = hp[unsafe_offset=i]

    host_parallelize(pair, units)
    _ = len(low)
    _ = len(high)
    _ = len(sym)


def cqr_calibrate(y: F64P, lo: F64P, hi: F64P, m: Int) -> CqrCalibration:
    var cal = CqrCalibration()
    cal.scores = List[Float64](length=2 * m, fill=0.0)
    cal.sorted_low = List[Float64](length=m, fill=0.0)
    cal.sorted_high = List[Float64](length=m, fill=0.0)
    cal.sorted_sym = List[Float64](length=m, fill=0.0)
    cqr_calibrate_into(y, lo, hi, m, F64P(unsafe_from_address=Int(cal.scores.unsafe_ptr())),
                       F64P(unsafe_from_address=Int(cal.sorted_low.unsafe_ptr())),
                       F64P(unsafe_from_address=Int(cal.sorted_high.unsafe_ptr())),
                       F64P(unsafe_from_address=Int(cal.sorted_sym.unsafe_ptr())))
    return cal^


def cqr_intervals(lo: F64P, hi: F64P, n: Int, sorted_low: F64P, sorted_high: F64P, sorted_sym: F64P, m: Int,
                  c: Float64, symmetric: Bool, clip: Bool, dst: F64P):
    """dst[(i, side, 0)] (shape (n, 2, 1)): the corrected band of each row at confidence c."""
    var qw = List[Float64](length=2, fill=0.0)
    cw_cqr_q(up(sorted_low), up(sorted_high), up(sorted_sym), m, dw(c), symmetric, clip,
             up(F64P(unsafe_from_address=Int(qw.unsafe_ptr()))))
    var q_low = qw[0]
    var q_high = qw[1]
    var units = tasks_for(n, 2 * n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm lo, imm hi, imm q_low, imm q_high, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dst[unsafe_offset=2 * i] = dv(cw_cqr_lower(dw(lo[unsafe_offset=i]), dw(q_low)))
            dst[unsafe_offset=2 * i + 1] = dv(cw_cqr_upper(dw(hi[unsafe_offset=i]), dw(q_high)))

    host_parallelize(body, units)


def cqr_quantile_levels(c: Float64) -> SIMD[DType.float64, 2]:
    """The quantile models' levels at confidence c, as MAPIE forms them: alpha = 1 - c, then alpha / 2 (an exact
    halving) and 1 - alpha / 2."""
    var half = (1.0 - c) * 0.5
    return SIMD[DType.float64, 2](half, 1.0 - half)
