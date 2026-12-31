# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest's arithmetic, written ONCE (lane nf-portfolio-rsf, 2026-12-01): the log-rank split
statistic, a leaf's Nelson-Aalen and Kaplan-Meier curves, the walk of one row down one tree and the ensemble average.
The device objective (survx/rsf_objective.mojo, through the forest builder's `Gain`), the host forest builder (its
log-rank branch, survx/registration/rf_oracle_logrank.patch), the device kernels (survx/rsf_device.mojo) and the host
tasks (survx/rsf_host.mojo) all call these bodies, so the CPU column and every vendor run the same operations in the
same order. Float32 only (the GPU rule); no GPU import, no Python.

THE ENCODING (survx/rsf_grid.mojo makes it). The distinct EVENT times, ascending, are tau_1 < ... < tau_T; the slot of
a subject with time t is the number of event times <= t (0 .. T: slot 0 holds subjects censored before the first
event time), and its class code is 2 * slot + event. A node's per-class counts (the forest builder's classification
histogram, cumulative over the bins: the left side of a split at bin i) are then, slot by slot, the censorings
(code 2s) and the events (code 2s + 1) at that slot, and the number at risk at slot j is the count over slots >= j.
A tree's leaf stores the classification leaf vector (the class shares, count / total), from which its curves follow
(every ratio d_j / n_j is the same for counts and for shares).

THE PINNED DECISIONS (the family's hazard rows; docs/families/survx-rsf.md):
  F1 the log-rank fold: slots visited from the last (T) down to 0, the running numbers at risk added first; at a slot
     with events (j >= 1, d_j > 0): the observed-minus-expected term dL_j - d_j * (nL_j / n_j) (the ratio first),
     and when n_j > 1 the variance term ((d_j * r) * (1 - r)) * (n_j - d_j) / (n_j - 1), r = nL_j / n_j; both
     accumulated in that slot order.
  F2 the statistic: |sum| / sqrt(variance) when the variance is > 0 (strict); otherwise the split is rejected (the
     builder's "no split" word, -FLT_MAX), so a node whose rows share one code never splits.
  F3 a split is admitted when its statistic is > min_impurity_decrease (the builder's test, default 0) and both
     children hold min_samples_leaf rows; among admitted splits the builder's pinned total order decides (higher
     statistic; an equal statistic keeps the deterministic feature tie-break of ensemble/.../split.mojo
     `Split.update`; an equal range takes the midpoint bin's quantile).
  F4 a leaf's curves: the number at risk folded from the last slot down; then, ascending, h_j = d_j / n_j (0 when
     n_j is not > 0), H_j = H_{j-1} + h_j (Nelson-Aalen) and S_j = S_{j-1} * (1 - h_j) (Kaplan-Meier), H_0 = 0, S_0 = 1.
  F7 one tree's risk at a leaf (the out-of-bag score, task T17): the sum of the leaf's cumulative hazard over the
     event times (slots 1 .. T, ascending, from +0.0); a row's out-of-bag prediction is the binary64 mean of these over
     the trees that left the row out, in tree order (the random forest's out-of-bag walk, ensemble/oob_device.mojo
     `rf_oob_rows_kernel` and ensemble/host/oob.mojo `rf_host_oob_rows`, with one output word per node).
  F5 the walk: x flushed (ftz), `x <= threshold` goes left (equality left), the forest's predict rule.
  F8 a NaN in X is a missing value, by the rule scikit-survival states for its trees (SurvivalTree.fit: "In addition
     to evaluating each potential threshold on the non-missing data, the splitter will evaluate the split with all the
     missing values going to the left node or the right node"; its 0.23 notes: "Add missing values support to
     sksurv.ensemble.RandomSurvivalForest"), which is scikit-learn's and this forest builder's: the statistic of F1 to
     F3 scores each threshold with the node's missing rows on the right, then on the left, and a node stores the side
     of the better one, or of its child with more training rows when it held no missing row in the split's column
     (ensemble/missing_side.mojo). Rows that hold a NaN are walked by `rsf_walk[True]`, which reads the side (of a
     forest whose fit held none: made from the nodes' training rows at the first such prediction); finite rows by the
     plain compare. A prediction reads its rows once to tell them apart (survx/rsf_words.mojo MISSING VALUES).
  F6 the ensemble: each slot's average is the sum over the trees in tree order (ascending, from +0.0) times
     1 / n_trees (one division, then one product per slot); the risk score is the sum of the averaged cumulative
     hazard over the event times (slots 1 .. T, ascending), sksurv's `predict`.
Every product is `_nd_mul` (never fused), every sum `_nd_add` in the stated order.
"""
from checks.numerics import ftz, identical_sqrt, _nd_add, _nd_sub, _nd_mul, _nd_div
from ensemble.missing_side import (
    MISSING_SIDE_LEFT, MISSING_SIDE_RIGHT, missing_is, missing_side, missing_word, missing_word_bound,
)

comptime RF32 = MutPointer[Float32, MutAnyOrigin]
comptime RI32 = MutPointer[Int32, MutAnyOrigin]

#: The forest builder's rejected-split word (-FLT_MAX, ensemble/host/rf_oracle.mojo RF_SPLIT_MIN and the device
#: objectives' `-MAX_FINITE`).
comptime RSF_NO_SPLIT = Float32(-3.4028234663852886e38)


@always_inline
def rsf_abs(x: Float32) -> Float32:
    return -x if x < Float32(0) else x


struct RsfLogRank(ImplicitlyCopyable, Movable):
    """The running state of one candidate split's log-rank fold (F1)."""
    var at_risk_left: Int
    var at_risk: Int
    var num: Float32
    var vsum: Float32

    @always_inline
    def __init__(out self):
        self.at_risk_left = 0
        self.at_risk = 0
        self.num = Float32(0)
        self.vsum = Float32(0)


@always_inline
def rsf_lr_step(mut a: RsfLogRank, slot: Int, left_cens: Int, left_events: Int, cens: Int, events: Int):
    """Slot `slot` of the descending fold (F1): the left child's and the node's censorings and events there."""
    a.at_risk_left += left_cens + left_events
    a.at_risk += cens + events
    if slot >= 1 and events > 0 and a.at_risk > 0:
        var n = Float32(a.at_risk)
        var d = Float32(events)
        var r = _nd_div(Float32(a.at_risk_left), n)
        var dr = _nd_mul(d, r)
        a.num = _nd_add(a.num, _nd_sub(Float32(left_events), dr))
        if a.at_risk > 1:
            var v = _nd_mul(dr, _nd_sub(Float32(1), r))
            v = _nd_mul(v, Float32(a.at_risk - events))
            v = _nd_div(v, Float32(a.at_risk - 1))
            a.vsum = _nd_add(a.vsum, v)


@always_inline
def rsf_lr_value(a: RsfLogRank) -> Float32:
    """F2: |sum| / sqrt(variance), or the rejected-split word."""
    if not (a.vsum > Float32(0)):
        return RSF_NO_SPLIT
    return _nd_div(rsf_abs(a.num), ftz(identical_sqrt(ftz(a.vsum))))


def rsf_host_logrank_gain(counts: List[UInt32], i: Int, nb: Int, n_classes: Int) -> Float32:
    """The log-rank statistic of the split after bin `i` over the host builder's cumulative per-class histogram
    (`counts[class * nb + bin]`, ensemble/host/rf_oracle.mojo `_node_best_split`): the left side is bin i, the node
    is bin nb - 1. Slots from the last down (F1)."""
    var a = RsfLogRank()
    var slots = n_classes // 2
    var s = slots - 1
    while s >= 0:  # small-loop(over the time slots of one candidate split, last first: F1)
        var c0 = (2 * s) * nb
        var c1 = (2 * s + 1) * nb
        rsf_lr_step(a, s, Int(counts[c0 + i]), Int(counts[c1 + i]), Int(counts[c0 + nb - 1]),
                    Int(counts[c1 + nb - 1]))
        s -= 1
    return rsf_lr_value(a)


@always_inline
def rsf_leaf_curves(p: RF32, dst: RF32, slots: Int):
    """F4: a leaf's class shares `p` (2 * slots words, code 2s + e) into its curves `dst` (2 * slots words): the
    cumulative hazard H_s at dst[s], the survival S_s at dst[slots + s]. dst[slots + s] first holds the number at
    risk (read before it is overwritten, slot by slot ascending)."""
    var acc = Float32(0)
    var s = slots - 1
    while s >= 0:  # small-loop(over the time slots, last first: the numbers at risk)
        acc = _nd_add(acc, _nd_add(p[unsafe_offset=2 * s], p[unsafe_offset=2 * s + 1]))
        dst[unsafe_offset=slots + s] = acc
        s -= 1
    var H = Float32(0)
    var S = Float32(1)
    for j in range(slots):  # small-loop(over the time slots, ascending)
        var n = dst[unsafe_offset=slots + j]
        var h = Float32(0)
        if n > Float32(0):
            h = _nd_div(p[unsafe_offset=2 * j + 1], n)
        H = _nd_add(H, h)
        S = _nd_mul(S, _nd_sub(Float32(1), h))
        dst[unsafe_offset=j] = H
        dst[unsafe_offset=slots + j] = S


@always_inline
def rsf_leaf_risk(cv: RF32, slots: Int) -> Float32:
    """F7 (task T17, the out-of-bag score): one tree's risk score at a leaf, the sum of the leaf's cumulative hazard
    over the event times (slots 1 .. T, ascending, from +0.0): scikit-survival's `SurvivalTree.predict`, whose
    out-of-bag average is the forest's `oob_prediction_`. `cv` is the leaf's F4 curves (2 * slots words)."""
    var total = Float32(0)
    for j in range(1, slots):  # small-loop(over the event times, ascending)
        total = _nd_add(total, cv[unsafe_offset=j])
    return total


@always_inline
def rsf_leaf_low(p: RF32, scratch: RF32, dst: RF32, slots: Int, leaf: Bool):
    """What a node keeps under low_memory: in place of a leaf's curves (F4, made in `scratch`, 2 * slots words) its risk
    score (F7) as the cumulative hazard at the one event time of a grid of two slots, four words, so that the walk, its
    average over the trees and the out-of-bag pass read it as they read any forest. An inner node's words are 0."""
    for k in range(4):  # small-loop(the node's words)
        dst[unsafe_offset=k] = Float32(0)
    if leaf:
        rsf_leaf_curves(p, scratch, slots)
        dst[unsafe_offset=1] = rsf_leaf_risk(scratch, slots)


@always_inline
def rsf_walk[MISSING: Bool = False](colid: RI32, quesval: RF32, left: RI32, base: Int, xr: RF32) -> Int:
    """F5: the leaf (an index within the tree) row `xr` reaches in the tree whose nodes start at `base`. MISSING
    (compile time, for rows that hold a NaN): `colid` holds the MISSING model's column words, 4 * column + side
    (ensemble/missing_side.mojo), and a NaN goes to its node's side."""
    var node = 0
    while Int(left[unsafe_offset=base + node]) != -1:  # small-loop(over one tree's depth)
        var c = Int(colid[unsafe_offset=base + node])
        comptime if MISSING:
            c = c >> 2  # the column of the node's word
            if missing_is(xr[unsafe_offset=c]):
                var goes_left = missing_side(colid[unsafe_offset=base + node]) == Int32(MISSING_SIDE_LEFT)
                node = Int(left[unsafe_offset=base + node]) + (0 if goes_left else 1)
                continue
        if ftz(xr[unsafe_offset=c]) <= quesval[unsafe_offset=base + node]:
            node = Int(left[unsafe_offset=base + node])
        else:
            node = Int(left[unsafe_offset=base + node]) + 1
    return node


def rsf_side_words(colid: RI32, left: RI32, sides: List[UInt8], features: Int) raises:
    """The MISSING model's column words (F8) over `colid`, which holds the columns of the len(sides) nodes `sides`
    speaks of: a split node's becomes 4 * column + side, a leaf's stays. Run by a fit whose X held a NaN alone."""
    _ = missing_word_bound(features)  # refused in words where a word would pass Int32
    for k in range(len(sides)):  # driver-loop: over the fitted nodes
        if left[unsafe_offset=k] >= Int32(0):
            colid[unsafe_offset=k] = missing_word(colid[unsafe_offset=k], Int32(MISSING_SIDE_LEFT) if sides[k] != UInt8(0)
                                                  else Int32(MISSING_SIDE_RIGHT))


@always_inline
def rsf_predict_row[MISSING: Bool = False](r: Int, x: RF32, d: Int, offsets: RI32, colid: RI32, quesval: RF32, left: RI32,
                    curves: RF32, n_trees: Int, slots: Int, chf: RF32, surv: RF32, risk: RF32, acc: RF32):
    """F6 for row r: the averaged cumulative hazard and survival at slots 1 .. T into chf[r] and surv[r] (T = slots
    - 1 words each) and the risk score into risk[r]. `offsets[t]` is the first node of tree t (offsets[n_trees] the
    node count); `curves` holds 2 * slots words per node (a leaf's F4 curves); `acc` is 2 * slots words of
    scratch. MISSING: `rsf_walk`'s."""
    var xr = x.unsafe_offset(r * d)
    var w = 2 * slots
    for k in range(w):  # small-loop(over one row's curve words)
        acc[unsafe_offset=k] = Float32(0)
    for t in range(n_trees):  # small-loop(over the trees, in tree order: F6)
        var base = Int(offsets[unsafe_offset=t])
        var leaf = rsf_walk[MISSING](colid, quesval, left, base, xr)
        var cv = curves.unsafe_offset((base + leaf) * w)
        for k in range(w):  # small-loop(over one leaf's curve words)
            acc[unsafe_offset=k] = _nd_add(acc[unsafe_offset=k], cv[unsafe_offset=k])
    var inv = _nd_div(Float32(1), Float32(n_trees))
    var T = slots - 1
    var total = Float32(0)
    for j in range(T):  # small-loop(over the event times, ascending)
        var h = _nd_mul(acc[unsafe_offset=1 + j], inv)
        chf[unsafe_offset=r * T + j] = h
        surv[unsafe_offset=r * T + j] = _nd_mul(acc[unsafe_offset=slots + 1 + j], inv)
        total = _nd_add(total, h)
    risk[unsafe_offset=r] = total
