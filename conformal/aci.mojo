# SPDX-License-Identifier: Apache-2.0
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

SEQUENTIAL BY NATURE: alpha_{t+1} depends on whether y_t was covered at alpha_t, so the steps run in order on one
core. Everything else does not: the residuals are elementwise and the one sort of all n residuals is the family's
parallel sort (across the cores); each step then reads its order statistic from a Fenwick tree of counts over the
sorted positions (insert the newest residual, drop the one leaving the window): O(log n) per step, integer work,
the same word as sorting the step's history.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from conformal.common import F64P, WP, mul, tasks_for, rank_at_least, pos_inf, neg_inf
from conformal.split import split_scores


struct Fenwick(Movable):
    """Counts over n sorted positions (1-based internally); `kth(k)` is the position of the k-th present item."""
    var tree: List[Int]
    var n: Int
    var top: Int

    def __init__(out self, n: Int):
        self.tree = List[Int](length=n + 1, fill=0)
        self.n = n
        self.top = 1
        while self.top * 2 <= n:  # small-loop(log2 n)
            self.top *= 2

    def add(mut self, position: Int, delta: Int):
        var i = position + 1
        while i <= self.n:  # small-loop(log2 n)
            self.tree[i] += delta
            i += i & (-i)

    def kth(self, k: Int) -> Int:
        """The 0-based position of the k-th present item (1 <= k <= the count present)."""
        var at = 0
        var rest = k
        var step = self.top
        while step > 0:  # small-loop(log2 n)
            var probe = at + step
            if probe <= self.n and self.tree[probe] < rest:
                at = probe
                rest -= self.tree[probe]
            step //= 2
        return at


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
    var position = List[Int](length=n, fill=0)
    var sorted = List[Float64](length=n, fill=0.0)
    var pp = WP(unsafe_from_address=Int(position.unsafe_ptr()))
    var vp = F64P(unsafe_from_address=Int(sorted.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def place(unit: Int) {imm chunk, imm n, imm ip, imm pp, imm vp, imm sp}:
        for p in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            pp[ip[p]] = p
            vp[p] = sp[ip[p]]

    host_parallelize(place, units)
    var counts = Fenwick(n)
    var target = 1.0 - c
    var alpha = target
    var held = 0
    for t in range(n):  # sequential by nature: alpha_{t+1} reads step t's miss (module docstring)
        var k = rank_at_least(held + 1, 1.0 - alpha)
        var q = 0.0
        if k <= 0:
            q = neg_inf()
        elif k > held:
            q = pos_inf()
        else:
            q = vp[counts.kth(k)]
        dst[2 * t] = yhat[t] - q
        dst[2 * t + 1] = yhat[t] + q
        alpha_out[t] = alpha
        var err = 1.0 if sp[t] > q else 0.0
        alpha = alpha + mul(gamma, target - err)
        counts.add(pp[t], 1)
        held += 1
        if window > 0 and held > window:
            counts.add(pp[t - window], -1)
            held -= 1
    _ = len(scores)
    _ = len(ids)
    _ = len(position)
    _ = len(sorted)
