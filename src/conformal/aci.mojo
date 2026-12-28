# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Adaptive conformal inference for time series (Gibbs and Candes 2021; lane nf-conformal, 2026-12-01).

At each step t the interval of y_t is yhat_t -/+ Q_t, Q_t the conformal quantile at confidence 1 - alpha_t of the
absolute residuals of the steps before t (all of them, or the last `window`). After y_t is seen, the miscoverage
level moves: alpha_{t+1} = alpha_t + gamma * (alpha - err_t), err_t = 1 when |y_t - yhat_t| > Q_t, alpha = 1 - c.

PINNED (the family's hazard rows 1 to 3, conformal/common.mojo, applied at each step):
- the step's rank is k = ceil(fl((h + 1) * fl(1 - alpha_t))) over its h residuals; k <= 0 (alpha_t >= 1) is the empty
  interval (lower +inf, upper -inf: every step is a miss), k > h (including the first step, h = 0) the infinite
  interval (never a miss). alpha_t is not clipped.
- the update is fl(alpha_t + fl(gamma * fl(alpha - err_t))) (the pinned product), in step order.
- a miss compares the step's own score word with Q_t (strictly greater), the word the interval was built from.

SEQUENTIAL BY NATURE: alpha_{t+1} depends on whether y_t was covered at alpha_t, so the steps run in order in one
thread (the host's or the device's: conformal/words.mojo `cw_aci_steps`, the one body). Everything else does not:
the residuals are elementwise and the one sort of all n residuals is the family's parallel sort; each step then reads
its order statistic from a Fenwick tree of counts over the sorted positions (`cw_fen_add`, `cw_fen_kth`: insert the
newest residual, drop the one leaving the window): O(log n) per step, integer work, the same word as sorting the
step's history. On the GPU the one series is one thread (allowed to be slow; the batch form is many series, one per
thread, the same body).
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from core.d64_words import dw
from conformal.common import F64P, WP, up, tasks_for
from conformal.split import split_scores
from conformal.words import CP32, cw_aci_steps


def aci_run(y: F64P, yhat: F64P, n: Int, c: Float64, gamma: Float64, window: Int, dst: F64P, alpha_out: F64P):
    """dst[(t, side)] (shape (n, 2)): the interval of each step; alpha_out[t]: the miscoverage level step t used.
    `window` 0 reads every earlier step."""
    if n < 1:
        return
    var scores = List[Float64](length=n, fill=0.0)
    var sp = F64P(unsafe_from_address=Int(scores.unsafe_ptr()))
    split_scores(y, yhat, yhat, n, False, sp)
    var ids = host_sort_ids64(sp, n)
    var ip = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var position = List[Int32](length=n, fill=0)
    var sorted = List[Float64](length=n, fill=0.0)
    var tree = List[Int32](length=n + 1, fill=0)
    var pp = CP32(unsafe_from_address=Int(position.unsafe_ptr()))
    var vp = F64P(unsafe_from_address=Int(sorted.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def place(unit: Int) {imm chunk, imm n, imm ip, imm pp, imm vp, imm sp}:
        for p in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            pp[unsafe_offset=ip[unsafe_offset=p]] = Int32(p)
            vp[unsafe_offset=p] = sp[unsafe_offset=ip[unsafe_offset=p]]

    host_parallelize(place, units)
    cw_aci_steps(up(sp), up(vp), pp, up(yhat), n, dw(c), dw(gamma), window,
                 CP32(unsafe_from_address=Int(tree.unsafe_ptr())), up(dst), up(alpha_out))
    _ = len(scores)
    _ = len(ids)
    _ = len(position)
    _ = len(sorted)
    _ = len(tree)
