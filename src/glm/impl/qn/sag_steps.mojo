# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LOGISTIC AND THE SOFTMAX LOSS BY STEPS, the one body of the host column and the device kernel: solver='sag' and
'saga' of LogisticRegression and LogisticRegressionCV (glm/impl/ridge_steps.mojo is the squared loss's form).

  sag   stochastic average gradient (Schmidt, Le Roux, Bach, "Minimizing finite sums with the stochastic average
        gradient", Math. Program. 162, 2017): a step takes one row i, replaces the gradient kept for it and moves along
        the mean of the kept gradients
  saga  its unbiased form (Defazio, Bach, Lacoste-Julien, NIPS 2014): the step adds what row i's gradient changed by, and
        an l1 part is taken by its proximal map, the soft threshold

THE PROBLEM is the quasi-Newton solver's (glm_base.mojo): the mean over the n rows of s_i loss(y_i, x_i W + b), plus
lam |W|^2 / 2 + l1 |W|_1, the intercepts b without a penalty. With g the row's new gradient in its C scores times its
weight, m_i the kept one, G the sum of the kept ones times their rows (an intercept's row value is 1) and c the rows seen:

    G <- G + (g - m_i) x_i
    W <- (1 - step lam) W - (step / c) G                                     sag
    W <- (1 - step lam) W - (step / c) G - step (1 - 1 / c) (g - m_i) x_i    saga, then the threshold step l1

step = 1 / L for sag and 1 / (2 L + min(2 n lam, L)) for saga (`ridge_step_size`), L = lam + max_i s_i h (|x_i|^2 + 1),
the 1 with an intercept, h the greatest second derivative of the loss: 1/4 for two classes, 1/2 for the softmax. The row
of step s is a pure function of the seed, the epoch and s (`cd_random_coordinate`, drawn with replacement), so every
column walks the same rows. After each epoch of n steps the fit stops when no word of W moved by more than tol times the
largest one, scikit-learn's test: the intercepts are not read, so a fit whose coefficients are all 0 stops after one epoch,
wherever its intercepts are.

SERIAL BY NATURE: a step reads the coefficients the step before it wrote. What is parallel is a step's own work over the
features and classes, by a team (x_linear/team.mojo): the row's scores in SAG_LANES interleaved partial sums, joined in
their order (the same fold with one thread and with 256), and the update of each word. No allocation, no launch here.

A SPARSE X (`SP`): the row's stored entries are written into a row of zeros, which the same statements then read, and are
set back to 0 after: the dense fit's words. A step's work is the number of features, not of stored entries."""
from glm.impl.qn.loss_words import logistic_dlz
from glm.impl.qn.softmax_words import softmax_row
from glm.impl.ridge_steps import STEP_DONE, STEP_EPOCHS, STEP_HEAD, STEP_SEEN
from solver.impl.cd_selection import cd_random_coordinate
from x_decomp.ops import FP, fa, fabs, fd, fm, fmad, fs, ld, st
from x_linear.team import Team

comptime IP = MutPointer[Int32, MutAnyOrigin]

#: the partial sums of a row's score
comptime SAG_LANES = 16
#: the state's STEP_DONE word (glm/impl/ridge_steps.mojo): why the fit ended
comptime SAG_CONVERGED = 1
comptime SAG_SPENT = 2


@always_inline
def sag_words(n: Int, d: Int, classes: Int, intercept: Bool, sparse: Bool) -> Int:
    """The float32 words of a fit: W with b behind it (word c + C j, as the solver's), W at the last epoch, G, the kept
    gradients (c + C i), the partial sums, the scores, their change and, of a sparse X, the row."""
    var total = classes * (d + Int(intercept))
    return 3 * total + n * classes + (SAG_LANES + 2) * classes + (d if sparse else 0)


@always_inline
def sag_row_bound(square: Float32, intercept: Bool, weight: Float32, joint: Bool) -> Float32:
    """Row i's part of L (module note), `square` its |x_i|^2."""
    var size = fa(square, Float32(1)) if intercept else square
    return fm(fm(weight, Float32(0.5) if joint else Float32(0.25)), size)


@always_inline
def sag_team[SP: Bool, JOINT: Bool](
    t: Team, x: FP, ptr: IP, idx: IP, y: FP, sw: FP, fw: FP, si: IP, n: Int, d: Int, classes: Int, intercept: Bool,
    weighted: Bool, saga: Bool, step: Float32, lam: Float32, l1: Float32, tol: Float32, max_iter: Int, seed: Int,
    first: Int, last: Int,
):
    """Steps first .. last - 1. `x`: the rows, or (SP) the stored values, row i's from ptr[i] to ptr[i + 1] with their
    columns in `idx`. `fw`: `sag_words`, the start in the first two blocks and zero behind them before step 0; `si`:
    STEP_HEAD + n words, zero then. `JOINT`: the softmax of `classes` classes, else the logistic loss of one score."""
    if si.unsafe_load(STEP_DONE) != Int32(0):
        return  # (no thread writes the word before every thread has read it: the first write is behind a barrier)
    var C = classes if JOINT else 1
    var cells = C * d
    var total = cells + (C if intercept else 0)
    var before = total
    var kept_sum = 2 * total
    var kept = 3 * total
    var lanes = kept + n * C
    var scores = lanes + SAG_LANES * C
    var change = scores + C
    var held = change + C
    var shrink = fs(Float32(1), fm(step, lam))
    var cut = fm(step, l1)
    for s in range(first, last):
        var epoch = s // n
        var place = s - epoch * n
        var i = cd_random_coordinate(seed, 0, epoch, place, n)
        var row = x if SP else x.unsafe_offset(i * d)
        var begin = 0
        var end = 0
        comptime if SP:
            begin = Int(ptr.unsafe_load(i))
            end = Int(ptr.unsafe_load(i + 1))
            for e in range(begin + t.tid, end, t.nt):
                st(fw, held + Int(idx.unsafe_load(e)), ld(x, e))
            row = fw.unsafe_offset(held)
            t.sync()
        for lane in range(t.tid, SAG_LANES, t.nt):
            for c in range(C):
                var part = Float32(0)
                for k in range(lane, d, SAG_LANES):
                    part = fmad(ld(row, k), ld(fw, c + C * k), part)
                st(fw, lanes + lane * C + c, part)
        t.sync()
        var share = Float32(0)
        if t.lead():
            for c in range(C):
                var score = Float32(0)
                for lane in range(SAG_LANES):
                    score = fa(score, ld(fw, lanes + lane * C + c))
                if intercept:
                    score = fa(score, ld(fw, cells + c))
                st(fw, scores + c, score)
            var label = ld(y, i)
            comptime if JOINT:
                _ = softmax_row(fw.unsafe_offset(scores), 0, C, label)
            else:
                st(fw, scores, logistic_dlz(label, ld(fw, scores)))
            for c in range(C):
                var word = ld(fw, scores + c)
                if weighted:
                    word = fm(word, ld(sw, i))
                st(fw, change + c, fs(word, ld(fw, kept + i * C + c)))
                st(fw, kept + i * C + c, word)
            if si.unsafe_load(STEP_HEAD + i) == Int32(0):
                si.unsafe_store(STEP_HEAD + i, Int32(1))
                si.unsafe_store(STEP_SEEN, si.unsafe_load(STEP_SEEN) + Int32(1))
            share = fd(Float32(1), Float32(Int(si.unsafe_load(STEP_SEEN))))
        share = t.bcast(share, 0)  # (its barriers also end the lead's words above)
        var along = fs(Float32(0), fm(step, share))
        var jump = fs(Float32(0), fm(step, fs(Float32(1), share)))
        for q in range(t.tid, total, t.nt):
            var j = q // C
            var moves = ld(fw, change + q - j * C)
            var v = ld(row, j) if j < d else Float32(1)
            var pull = fmad(moves, v, ld(fw, kept_sum + q))
            st(fw, kept_sum + q, pull)
            var old = ld(fw, q)
            var moved = fmad(along, pull, fm(shrink, old) if j < d else old)
            if saga:
                moved = fmad(fm(jump, moves), v, moved)
                if j < d and cut > Float32(0):
                    if moved > cut:
                        moved = fs(moved, cut)
                    elif moved < -cut:
                        moved = fa(moved, cut)
                    else:
                        moved = Float32(0)
            st(fw, q, moved)
        t.sync()
        comptime if SP:
            for e in range(begin + t.tid, end, t.nt):
                st(fw, held + Int(idx.unsafe_load(e)), Float32(0))
            t.sync()
        if place == n - 1:
            var done = 0
            if t.lead():
                var largest = Float32(0)
                var moved_most = Float32(0)
                for q in range(cells):
                    var w = ld(fw, q)
                    var moved = fabs(fs(w, ld(fw, before + q)))
                    if moved > moved_most:
                        moved_most = moved
                    if fabs(w) > largest:
                        largest = fabs(w)
                    st(fw, before + q, w)
                si.unsafe_store(STEP_EPOCHS, Int32(epoch + 1))
                if moved_most <= fm(tol, largest):
                    done = SAG_CONVERGED
                elif epoch + 1 >= max_iter:
                    done = SAG_SPENT
                if done != 0:
                    si.unsafe_store(STEP_DONE, Int32(done))
            done = t.bcast_int(done, 1)
            if done != 0:
                return


def sag_team_host(
    t: Team, sparse: Bool, x: FP, ptr: IP, idx: IP, y: FP, sw: FP, fw: FP, si: IP, n: Int, d: Int, classes: Int,
    intercept: Bool, weighted: Bool, saga: Bool, step: Float32, lam: Float32, l1: Float32, tol: Float32, max_iter: Int,
    seed: Int, first: Int, last: Int,
):
    """`sag_team` of the operand and the loss asked, chosen once a call."""
    if sparse:
        if classes > 1:
            sag_team[True, True](t, x, ptr, idx, y, sw, fw, si, n, d, classes, intercept, weighted, saga, step, lam, l1,
                                 tol, max_iter, seed, first, last)
        else:
            sag_team[True, False](t, x, ptr, idx, y, sw, fw, si, n, d, 1, intercept, weighted, saga, step, lam, l1, tol,
                                  max_iter, seed, first, last)
    elif classes > 1:
        sag_team[False, True](t, x, ptr, idx, y, sw, fw, si, n, d, classes, intercept, weighted, saga, step, lam, l1, tol,
                              max_iter, seed, first, last)
    else:
        sag_team[False, False](t, x, ptr, idx, y, sw, fw, si, n, d, 1, intercept, weighted, saga, step, lam, l1, tol,
                               max_iter, seed, first, last)
