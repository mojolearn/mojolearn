# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RIDGE BY STEPS, the one body of the host column and the device kernels: solver='sag', 'saga' and 'cd' of Ridge,
RidgeClassifier and linear_model.ridge_regression.

  sag   stochastic average gradient (Schmidt, Le Roux, Bach, "Minimizing finite sums with the stochastic average
        gradient", Math. Program. 162, 2017): a step takes one row i, replaces the gradient kept for it and moves along
        the mean of the kept gradients
  saga  its unbiased form (Defazio, Bach, Lacoste-Julien, NIPS 2014): the step adds what row i's gradient changed by
  cd    cyclic coordinate descent on the Gram matrix: solver/impl/cd_gram_rows.mojo `gram_cd_team` without an l1 part

THE PROBLEM of one target, over rows already centred and scaled by the square roots of their weights
(glm/ridge_named_run.mojo): the mean over the n rows of (x_i w - y_i)^2 / 2, plus lam |w|^2 / 2 with lam = alpha / n. With
g the new gradient word x_i w - y_i of row i, m_i the kept one, G the sum of kept words times their rows and c the rows
seen so far:

    G <- G + (g - m_i) x_i
    w <- (1 - step lam) w - (step / c) G                                     sag
    w <- (1 - step lam) w - (step / c) G - step (1 - 1 / c) (g - m_i) x_i    saga

step = 1 / L for sag and 1 / (2 L + min(2 n lam, L)) for saga, L = max_i |x_i|^2 + lam. The row of step s is a pure
function of the seed, the epoch and s (`cd_random_coordinate`, drawn with replacement), so every column walks the same
rows. After each epoch of n steps the fit stops when no coefficient moved by more than tol times the largest one.

SERIAL BY NATURE: a step reads the coefficients the step before it wrote. What is parallel is a step's own work over the
features, by a team (x_linear/team.mojo): the row's product in STEP_LANES interleaved partial sums, joined in their order
(the same fold with one thread and with 256), and the update of each coefficient. The targets run side by side, a block
each on the device, a task each on the host. No allocation, no launch here."""
from core.host_parallel import host_parallelize
from solver.impl.cd_gram_rows import gram_cd_team
from solver.impl.cd_selection import cd_random_coordinate
from x_decomp.ops import FP, fa, fabs, fd, fm, fmad, fs, ld, st
from x_linear.team import TEAM_SLOTS, Team, solo

comptime IP = MutPointer[Int32, MutAnyOrigin]

#: the methods' words (LF_STEPS)
comptime RIDGE_STEPS_CD = 0
comptime RIDGE_STEPS_SAG = 1
comptime RIDGE_STEPS_SAGA = 2

#: the partial sums of a row's product
comptime STEP_LANES = 16
#: the steps (rows visited, or coordinates) of one launch: a launch ends in time for a display's watchdog, and the host
#: column cuts its loop at the same steps ('cd' forms G w anew where a part begins)
comptime STEP_BUDGET = 1 << 16
#: a target's state words: its seen rows, whether it is done, its epochs; then one word a row, 1 once it was visited
comptime STEP_SEEN = 0
comptime STEP_DONE = 1
comptime STEP_EPOCHS = 2
comptime STEP_HEAD = 4


@always_inline
def step_words(n: Int, d: Int) -> Int:
    """A target's float32 words of 'sag' and 'saga': w, w at the last epoch, G, a kept word a row, the partial sums."""
    return 3 * d + n + STEP_LANES


@always_inline
def cd_words(d: Int, targets: Int) -> Int:
    """The float32 words of 'cd': the Gram matrix, then X'y, G w and w of each target."""
    return d * d + 3 * d * targets


def cd_sweeps(d: Int) -> Int:
    """The sweeps of one part of 'cd'."""
    return max(1, STEP_BUDGET // d)


def ridge_step_size(largest: Float32, lam: Float32, n: Int, saga: Bool) -> Float32:
    """The step of 'sag' or 'saga' (module note), `largest` the largest squared row norm; 0 when X and lam are zero."""
    var bound = fa(largest, lam)
    if not (bound > Float32(0)):
        return Float32(0)
    if not saga:
        return fd(Float32(1), bound)
    var strong = fm(fm(Float32(2), Float32(n)), lam)
    if strong > bound:
        strong = bound
    return fd(Float32(1), fa(fm(Float32(2), bound), strong))


@always_inline
def row_square(x: FP, at: Int, d: Int) -> Float32:
    """|x_i|^2 of the d words from `at`, ascending."""
    var total = Float32(0)
    for k in range(d):
        var v = ld(x, at + k)
        total = fmad(v, v, total)
    return total


def ridge_sag_team(t: Team, x: FP, y: FP, y_at: Int, y_stride: Int, fw: FP, si: IP, n: Int, d: Int, saga: Bool,
                   step: Float32, lam: Float32, tol: Float32, max_iter: Int, seed: Int, first: Int, last: Int):
    """Steps first .. last - 1 of one target (module note): its rows' targets y[y_at + i y_stride], its words `fw`
    (`step_words`) and `si` (STEP_HEAD + n), both zero before step 0. Nothing once it is done."""
    if si.unsafe_load(STEP_DONE) != Int32(0):
        return  # (no thread writes the word before every thread has read it: the first write is behind a barrier)
    var before = d
    var kept_sum = 2 * d
    var kept = 3 * d
    var lanes = 3 * d + n
    var shrink = fs(Float32(1), fm(step, lam))
    for s in range(first, last):
        var epoch = s // n
        var place = s - epoch * n
        var i = cd_random_coordinate(seed, 0, epoch, place, n)
        for lane in range(t.tid, STEP_LANES, t.nt):
            var part = Float32(0)
            for k in range(lane, d, STEP_LANES):
                part = fmad(ld(x, i * d + k), ld(fw, k), part)
            st(fw, lanes + lane, part)
        t.sync()
        var change = Float32(0)
        var share = Float32(0)
        if t.lead():
            var product = Float32(0)
            for lane in range(STEP_LANES):
                product = fa(product, ld(fw, lanes + lane))
            var word = fs(product, ld(y, y_at + i * y_stride))
            change = fs(word, ld(fw, kept + i))
            st(fw, kept + i, word)
            if si.unsafe_load(STEP_HEAD + i) == Int32(0):
                si.unsafe_store(STEP_HEAD + i, Int32(1))
                si.unsafe_store(STEP_SEEN, si.unsafe_load(STEP_SEEN) + Int32(1))
            share = fd(Float32(1), Float32(Int(si.unsafe_load(STEP_SEEN))))
        change = t.bcast(change, 0)
        share = t.bcast(share, 1)
        var along = fs(Float32(0), fm(step, share))
        var jump = fs(Float32(0), fm(step, fm(change, fs(Float32(1), share))))
        for k in range(t.tid, d, t.nt):
            var v = ld(x, i * d + k)
            var total = fmad(change, v, ld(fw, kept_sum + k))
            st(fw, kept_sum + k, total)
            var moved = fmad(along, total, fm(shrink, ld(fw, k)))
            if saga:
                moved = fmad(jump, v, moved)
            st(fw, k, moved)
        t.sync()
        if place == n - 1:
            var done = 0
            if t.lead():
                var largest = Float32(0)
                var moved_most = Float32(0)
                for k in range(d):
                    var w = ld(fw, k)
                    var moved = fabs(fs(w, ld(fw, before + k)))
                    if moved > moved_most:
                        moved_most = moved
                    if fabs(w) > largest:
                        largest = fabs(w)
                    st(fw, before + k, w)
                si.unsafe_store(STEP_EPOCHS, Int32(epoch + 1))
                if moved_most <= fm(tol, largest) or epoch + 1 >= max_iter:
                    done = 1
                    si.unsafe_store(STEP_DONE, Int32(1))
            done = t.bcast_int(done, 2)
            if done != 0:
                return


def ridge_cd_part(t: Team, fw: FP, si: IP, target: Int, d: Int, norm: Float32, alpha: Float32, tol: Float32,
                  max_iter: Int):
    """One part of 'cd' for one target: at most `cd_sweeps` sweeps from the coefficients it has, over the words of
    `cd_words`; `norm` its |y|^2. `si`: the target's STEP_HEAD words. It is done when a part stops before its last sweep
    (the duality gap is at most tol |y|^2) or when max_iter sweeps ran."""
    if si.unsafe_load(STEP_DONE) != Int32(0):
        return
    var ran = Int(si.unsafe_load(STEP_EPOCHS))
    var part = min(cd_sweeps(d), max_iter - ran)
    var own = d * d + 3 * d * target
    var sweeps = gram_cd_team[1](t, fw, 0, own, own + d, own + 2 * d, 0, d, 1, norm, Float32(0), alpha, part, tol,
                                 False, 0)
    t.sync()
    if t.lead():
        si.unsafe_store(STEP_EPOCHS, Int32(ran + sweeps))
        if sweeps < part or ran + sweeps >= max_iter:
            si.unsafe_store(STEP_DONE, Int32(1))


def ridge_steps_host(method: Int, x: FP, y: FP, coef: FP, iterations: IP, norms: FP, n: Int, d: Int, targets: Int,
                     max_iter: Int, seed: Int, alpha: Float32, tol: Float32) raises:
    """LF_STEPS on the host column (glm/linear_fit_types.mojo says what each address holds). A task a target."""
    var cd = method == RIDGE_STEPS_CD
    var saga = method == RIDGE_STEPS_SAGA
    var wide = d if cd else step_words(n, d)
    var words = List[Float32](length=cd_words(d, targets) if cd else targets * wide, fill=Float32(0))
    var state = List[Int32](length=targets * (STEP_HEAD + (0 if cd else n)), fill=Int32(0))
    var fw = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    var si = IP(unsafe_from_address=Int(state.unsafe_ptr()))
    var lam = Float32(0)
    var step = Float32(0)
    if cd:
        for k in range(d * d):  # native data loop (the d x d matrix)
            fw.unsafe_store(k, x.unsafe_load(k))
        for t in range(targets):  # small-loop(the targets)
            for k in range(d):  # native data loop (one target's right side)
                fw.unsafe_store(d * d + 3 * d * t + k, y.unsafe_load(t * d + k))
    else:
        lam = fd(alpha, Float32(n))
        var largest = Float32(0)
        for i in range(n):  # native data loop (the rows' norms)
            var size = row_square(x, i * d, d)
            if size > largest:
                largest = size
        step = ridge_step_size(largest, lam, n, saga)

    def fit(t: Int) {imm cd, imm saga, imm wide, imm fw, imm si, imm x, imm y, imm coef, imm iterations, imm norms, imm n, imm d, imm targets, imm max_iter, imm seed, imm alpha, imm tol, imm lam, imm step}:
        var slots = List[Float32](length=TEAM_SLOTS, fill=Float32(0))
        var team = solo(FP(unsafe_from_address=Int(slots.unsafe_ptr())), 0, 0, 0)
        var own = si.unsafe_offset(t * (STEP_HEAD + (0 if cd else n)))
        var at = d * d + 3 * d * t + 2 * d if cd else t * wide
        if cd:
            while own.unsafe_load(STEP_DONE) == Int32(0):  # driver-loop: over the parts of one target's sweeps
                ridge_cd_part(team, fw, own, t, d, norms.unsafe_load(t), alpha, tol, max_iter)
        else:
            ridge_sag_team(team, x, y, t, targets, fw.unsafe_offset(at), own, n, d, saga, step, lam, tol, max_iter,
                           seed, 0, n * max_iter)
        for k in range(d):  # native data loop (one target's coefficients)
            coef.unsafe_store(t * d + k, fw.unsafe_load(at + k))
        iterations.unsafe_store(t, own.unsafe_load(STEP_EPOCHS))
        _ = len(slots)  # the team's broadcast words

    host_parallelize(fit, targets)
    _ = len(words)
    _ = len(state)
