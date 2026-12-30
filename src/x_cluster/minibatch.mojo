# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MiniBatchKMeans (lane/algos-cluster). Reference: scikit-learn
`sklearn/cluster/_kmeans.py` (MiniBatchKMeans.fit :2056-2210,
`_mini_batch_step` :1566-1684, `_mini_batch_convergence`) and
`_k_means_minibatch.pyx::update_center_dense`.

One generic driver over `ClusterOps`: the batch draws (uniform or weighted),
the batch assignment (the n x k distance work), the center update in
sklearn's order (`c * w`, `+ x` in batch order, `w += wsum`, `* (1 / w)`),
the batch inertia and the center shift are the ops' (the device's on a GPU);
the random reassignment and the early-stop replay are host code from this
one source in both bindings, reading a few words per group of steps.

THE BATCH ORDER COMES FROM THE SEED: `SplitMix64(seed)` draws the validation
rows, then per init the init rows and the k-means++ picks, then per step the
batch rows and any reassignment.
Not scikit-learn's Mersenne Twister stream, so a fit agrees with sklearn's
at a tolerance, never bit for bit (NOT_IMPLEMENTED.tsv).

SAMPLE WEIGHTS (scikit-learn 1.9.1, read again by audit w1011a). A FIT draws
each batch with replacement and probability w / sum(w)
(`random_state.choice(n_samples, batch_size, p=normalized_sample_weight,
replace=True)`) and updates the centers with unit weights ("to avoid
accounting for the weights twice"); the weights also weigh the init draws,
the validation inertia and `inertia_`. A `partial_fit` step takes the rows
it is given, so there the weights enter the center update itself. Every read
of X and of the weights is of a slot of the column, on both columns."""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from checks.numerics import identical_mul64
from x_cluster.bodies import SPLITMIX_GAMMA, SplitMix64, splitmix_at
from x_cluster.common import weighted_draw
from cluster.impl.sum_scale_plan import spread_asked, spread_scaled
from cluster.impl.detail.host_rng import HostRng
from cluster.plus_plus_cells import FM_PROD, FM_VAL, FOLD_CHUNK, kmeans_plusplus_slots
from x_cluster.minibatch_fast_gate import MINIBATCH_FAST_DEV
from x_cluster.ops import ClusterOps
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.fit_history import history_at


# TOMBSTONE: MOJOLEARN_MINIBATCH_ONE_PASS (unmeasured opt-in arm, FAST: every center updated in one batch walk) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 4f3953bdbe.
# Restore: git apply experiments/removed/MOJOLEARN_MINIBATCH_ONE_PASS.patch; record in docs/TOMBSTONES.md.


# fam2-cluster (2026-10-04): THE STEP LOOP IN GROUPS of MB_GROUP steps
# between two waits (`minibatch_fit`'s loop comment; since lane n3,
# 2026-11-09, the one loop in every mode and column).
# The group is 16 steps (the candidate arms 8, 32 and 64 were never measured).
# TOMBSTONE: MOJOLEARN_IDN_MINIBATCH_GROUP64 (unmeasured opt-in arm: 64 steps per group) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 088188b08f.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MINIBATCH_GROUP64.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_MINIBATCH_GROUP32 (unmeasured opt-in arm: 32 steps per group) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at dc50e0b2ed.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MINIBATCH_GROUP32.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_MINIBATCH_GROUP8 (unmeasured opt-in arm: 8 steps per group) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at e71076ddae.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MINIBATCH_GROUP8.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_MINIBATCH_GROUP_OFF (removed: superseded by the one
# group loop) deleted 2026-11-09 by lane n3-sgd-minibatch-loops; code
# recoverable at integ/pre-0867-w2 f59d913b0b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MINIBATCH_GROUP_OFF.patch
comptime MB_GROUP = 16


def mb_fold_scratch(n: Int) -> Int:
    """Floats `ops.fold_at` needs in each scratch slot for a fold of n."""
    var total = 0
    var nch = (n + FOLD_CHUNK - 1) // FOLD_CHUNK
    while nch > 1:
        total += nch
        nch = (nch + FOLD_CHUNK - 1) // FOLD_CHUNK
    return total if total > 0 else 1


def _mb_gather_slot[O: ClusterOps](mut ops: O, xs: Int, d: Int, idx: List[Int]) raises -> Int:
    """The rows `idx` of the slot `xs` (d words a row), gathered in the column
    into a new slot."""
    var m = len(idx)
    var i32 = List[Int32](capacity=m)
    for t in range(m):  # small-loop(m: sampled row ids): init/validation sample ids, no data read
        i32.append(Int32(idx[t]))
    var ids = ops.put_i(i32)
    var dst = ops.alloc(m * d)
    ops.gather_rows(xs, d, ids, m, dst)
    return dst


def _mb_weighted_distinct[O: ClusterOps](mut ops: O, w: Int, m: Int, k: Int, mut rng: SplitMix64) raises -> List[Int]:
    """`choice(m, k, replace=False, p=w / sum(w))` as numpy draws it, over the m weights of the float slot `w`, which is
    this call's own (the rows drawn are set to 0 in it): each round draws, by the running table of what is left, as many
    rows as are still wanted, keeps the first of each in draw order, and takes them out. The table, the draws and the
    taking out are the column's; a round reads its row numbers (at most k) and the table's total, never a weight (audit
    w1011a: the init rows' weights came home and k passes over them ran on the host; the draws of the stream change)."""
    var picks = List[Int](capacity=k)
    var taken = List[Bool](length=m, fill=False)
    var cum = ops.zeros_i(2 * m)
    var ids = ops.zeros_i(k)
    while len(picks) < k:  # driver-loop: over the rounds of the draw (each takes at least one row out)
        var left = ops.mb_cum_weights(w, m, cum)
        if left < 0:
            raise Error("ValueError: MiniBatchKMeans: sample_weight must be finite and non-negative")
        if not (left > 0):
            raise Error("MiniBatchKMeans: fewer positive-weight rows than n_clusters in the init sample")
        var want = k - len(picks)
        ops.mb_wdraw(ids, want, cum, m, rng.state)
        rng.state = rng.state + UInt64(want) * SPLITMIX_GAMMA
        var got = ops.get_i(ids, want)
        for t in range(want):  # small-loop(want: at most the k centers)
            var r = Int(got[t])
            if not taken[r]:
                taken[r] = True
                picks.append(r)
        if len(picks) < k:
            ops.mb_zero_at(w, ids, want)
    return picks^


def _mb_init_centers[O: ClusterOps](
    mut ops: O, xs: Int, ws: Int, n: Int, d: Int, k: Int, sample: List[Int], random: Bool, mut rng: SplitMix64
) raises -> List[Float32]:
    """The k starting centers out of the init rows `sample` of slot `xs` (empty: all its n rows): `init='random'`'s k
    distinct rows, or the one k-means++ seeding body's picks. `ws` the slot of the n rows' weights (-1 unit). The k
    picked rows alone come home."""
    var m = len(sample) if len(sample) > 0 else n
    if not random:
        var rows = _mb_gather_slot(ops, xs, d, sample) if len(sample) > 0 else xs
        var rows_w = _mb_gather_slot(ops, ws, 1, sample) if ws >= 0 and len(sample) > 0 else ws
        var stream = HostRng(rng.state)
        var picked = kmeans_plusplus_slots(ops, rows, m, d, k, stream, w_slot=rows_w)
        rng.state = stream.state
        var chosen = ops.alloc(k * d)
        ops.gather_rows(rows, d, picked, k, chosen)
        return ops.get(chosen, k * d)
    var picks: List[Int]
    if ws >= 0:
        # the draw's own copy of the weights: it writes in it
        var own: Int
        if len(sample) > 0:
            own = _mb_gather_slot(ops, ws, 1, sample)
        else:
            own = ops.alloc(n)
            ops.copy_at(ws, n, own, 0)
        picks = _mb_weighted_distinct(ops, own, m, k, rng)
    else:
        # uniform draws over the rows not yet taken, one after the other: row numbers only, no data read
        picks = List[Int](capacity=k)
        var taken = List[Bool](length=m, fill=False)
        for _c in range(k):  # small-loop(k: the centers)
            var cum = List[Float64](capacity=m)
            var acc = Float64(0)
            for t in range(m):  # small-loop(m: the init sample's row numbers)
                if not taken[t]:
                    acc = acc + Float64(1)
                cum.append(acc)
            var r = weighted_draw(cum, rng)
            taken[r] = True
            picks.append(r)
    if len(sample) > 0:
        for c in range(k):  # small-loop(k: the centers): the init row's own number
            picks[c] = sample[picks[c]]
    return ops.get(_mb_gather_slot(ops, xs, d, picks), k * d)


def _mb_assign_all[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, c: Int, k: Int, labels: Int, dist: Int, w: Int
) raises -> Float64:
    """Every row of slot `xs` to its nearest center of slot `c`: the int slot `labels`, the float slot `dist`, and the
    inertia, the one float-float fold of the distances (times the weights of slot `w`; -1 unit). Two words come home."""
    ops.nearest(xs, n, c, k, d, labels, dist)
    return ops.sum_ff(dist, w, -1, n, FM_PROD if w >= 0 else FM_VAL)


def _mb_reassign_apply_slot[O: ClusterOps](
    mut ops: O, xs: Int, mut c_new: List[Float32], mut w: List[Float32], to: List[Bool], nre: Int,
    rows: List[Int], batch: Int, k: Int, d: Int, mut rng: SplitMix64,
) raises:
    """The reassignment of the marked centers: `choice(batch, nre,
    replace=False)` by a partial Fisher-Yates, each marked center takes its
    picked batch row (row `rows[t]` of slot `xs`, gathered there: nre <=
    batch / 2 rows read back) and the smallest kept count."""
    var pool = List[Int](capacity=batch)
    for t in range(batch):  # small-loop(batch: Fisher-Yates positions): index bookkeeping, no data read
        pool.append(t)
    var picked = List[Int](capacity=nre)
    for q in range(nre):  # small-loop(nre: reassigned centers): seeded draws
        var r = q + rng.below(batch - q)
        var tmp = pool[q]
        pool[q] = pool[r]
        pool[r] = tmp
        picked.append(pool[q])
    var src_rows = List[Int](capacity=nre)
    for q in range(nre):  # small-loop(nre: reassigned centers): row ids
        src_rows.append(rows[picked[q]])
    var gs = _mb_gather_slot(ops, xs, d, src_rows)
    var src = ops.get(gs, nre * d)
    var q = 0
    var wmin = Float32(0)
    var have = False
    for j in range(k):  # small-loop(k: centers): k-sized bookkeeping
        if not to[j] and (not have or w[j] < wmin):
            wmin = w[j]
            have = True
    for j in range(k):  # small-loop(k: centers): copies nre gathered rows
        if to[j]:
            for f in range(d):
                c_new[j * d + f] = src[q * d + f]
            q += 1
            w[j] = wmin


@fieldwise_init
struct MiniBatchParams(Copyable, Movable):
    var k: Int
    var max_iter: Int
    var batch_size: Int
    var tol: Float64
    var max_no_improvement: Int  # < 0 means None
    var init_size: Int  # <= 0 means the default
    var n_init: Int
    var reassignment_ratio: Float64
    var seed: UInt64
    var has_init: Bool  # centers passed in (init array): n_init is 1
    var init_random: Bool  # init='random': k distinct rows of the init subset
    # THE FIT HISTORY (lane w530-t11b, store_history): the member's core FitHistory address (core/member_history.mojo),
    # the entry's int word 13; one row [ewa inertia, batch inertia, squared center shift] per step the convergence
    # test runs (every step after the first), from the values the host replay already reads; 0 none.
    var history: Int
    # compute_labels (the entry's int word 14): False skips the assignment of every row after the steps; the inertia
    # is then the steps' weighted average of the batch inertia times the rows, as scikit-learn's
    var labels: Bool


@fieldwise_init
struct MiniBatchResult(Copyable, Movable):
    var inertia: Float64
    var n_steps: Int
    var n_iter: Int
    # The fit loop (`MiniBatchKMeans.fit_loop_`; lane ab-loop-mode): the
    # step loop's nanoseconds; its iterations are `n_steps`.
    var loop_ns: Int


def minibatch_fit[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, p: MiniBatchParams,
    mut centers: List[Float32], mut labels: List[Int32], mut counts: List[Float32], w_slot: Int,
) raises -> MiniBatchResult:
    """`_minibatch_fit` with the step loop's variant chosen once per fit: `p.history` nonzero (store_history, lane
    w530-t11b) keeps the convergence test's values per step; 0 runs the old statements. X is read from the float slot
    `xs` of the column and the sample weights from `w_slot` (-1: unit), on both columns (audit w1011a: the form over a
    host list, the host column's and a `fast` build's, is gone: the same rows, gathered in the slot)."""
    var ws = w_slot
    if p.history != 0:
        return _minibatch_fit[O, True](ops, xs, n, d, p, centers, labels, counts, ws)
    return _minibatch_fit[O, False](ops, xs, n, d, p, centers, labels, counts, ws)


def _minibatch_fit[O: ClusterOps, HIST: Bool](
    mut ops: O, xs: Int, n: Int, d: Int, p: MiniBatchParams,
    mut centers: List[Float32], mut labels: List[Int32], mut counts: List[Float32],
    ws: Int,
) raises -> MiniBatchResult:
    """HIST (store_history): each step after the first adds [ewa inertia, batch inertia per sample, squared center
    shift (0 when tol is 0)] to the FitHistory at `p.history`, the values the host replay of
    `_mini_batch_convergence` already holds (read home with the group's one wait), so the device and host columns
    record the same words; the FAST Apple resident steps (no host values) are not entered.
    Every read of X (samples, init rows, reassigned rows) is a gather of
    slot `xs` in the column.
    Fit; `centers` holds the init array when `p.has_init`, and is
    overwritten with the fitted centers. `ws` (-1: unit) is the float slot of
    sklearn's sample_weight: they weigh the init draws, the k-means++
    potentials, the validation inertia and the batch draw
    (`choice(p=w / sum(w))`); the batch itself updates with unit weights, as
    sklearn's `unit_sample_weight`.
    Lane w1011: the weights are read in the column (their cumulative table,
    the init samples' weights and the weighted inertias were host loops over
    a host list, and a weighted fit kept X on the host for them)."""
    var weighted = ws >= 0
    # the ascending cumulative weights as 2 n int32 words (`mb_cum_word`), which every weighted batch draw searches
    var cum_slot = -1
    var weight_sum = Float64(n)  # sklearn's sum_of_weights
    if weighted:
        cum_slot = ops.zeros_i(2 * n)
        weight_sum = ops.mb_cum_weights(ws, n, cum_slot)
        if weight_sum < 0:
            raise Error("ValueError: MiniBatchKMeans: sample_weight must be finite and non-negative")
        if not (weight_sum > 0):
            raise Error("ValueError: MiniBatchKMeans: sample_weight must have a positive sum")
    var k = p.k
    if k < 1 or k > n:
        raise Error("MiniBatchKMeans: n_samples=" + String(n) + " should be >= n_clusters=" + String(k))
    if p.batch_size < 1:
        raise Error("MiniBatchKMeans: batch_size must be >= 1")
    if p.reassignment_ratio < 0:
        raise Error("reassignment_ratio should be >= 0")
    var batch = p.batch_size if p.batch_size < n else n
    var init_size = p.init_size
    if init_size <= 0:
        init_size = 3 * batch
        if init_size < k:
            init_size = 3 * k
    elif init_size < k:
        init_size = 3 * k
    if init_size > n:
        init_size = n
    var rng = SplitMix64(p.seed)

    # scikit-learn's tol is relative (MiniBatchKMeans.fit: `_tolerance(X, tol)`): the squared centre shift is compared
    # with tol times the mean of the features' variances, and constant columns alone (variance 0) turn the test off, as
    # there (lane w849; before, tol itself was compared). One pass over the resident X, only with a tolerance
    var stop_tol = Float64(0)
    if spread_asked(p.tol):
        stop_tol = spread_scaled(ops.spread_squares(xs, n, d), n, p.tol)

    # validation rows, then n_init inits scored on them
    var vidx = List[Int](capacity=init_size)
    for _t in range(init_size):
        vidx.append(rng.below(n))
    var vslot = _mb_gather_slot(ops, xs, d, vidx)
    var vws = _mb_gather_slot(ops, ws, 1, vidx) if weighted else -1  # the validation rows' weights
    var vls = ops.zeros_i(init_size)
    var vds = ops.alloc(init_size)
    var best = List[Float32]()
    var best_inertia = Float64(0)
    var n_init = 1 if p.has_init else p.n_init
    for it in range(n_init):
        var cand: List[Float32]
        if p.has_init:
            cand = centers.copy()
        else:
            var iidx = List[Int](capacity=init_size)
            for _t in range(init_size):
                iidx.append(rng.below(n))
            cand = _mb_init_centers(ops, xs, ws, n, d, k, iidx, p.init_random, rng)
        var vcs = ops.put(cand)
        var inertia = _mb_assign_all(ops, vslot, init_size, d, vcs, k, vls, vds, vws)
        if it == 0 or inertia < best_inertia:
            best_inertia = inertia
            best = cand^

    var c = best^
    var w = List[Float32](length=k, fill=Float32(0))
    var ewa = Float64(0)
    var have_ewa = False
    var ewa_min = Float64(0)
    var have_min = False
    var no_improvement = 0
    var since_reassign = 0
    var n_steps = (p.max_iter * n) // batch
    var bslot = ops.zeros(batch * d)
    var cslot = ops.zeros(k * d)
    var lslot = ops.zeros_i(batch)
    var dslot = ops.zeros(batch)
    # lane/neural-pass133 (2026-10-02): the centers and counts live in their
    # slots; a step uploads the batch's row ids (not its rows), gathers them
    # from `xs`, assigns and updates the centers with `ops.mb_update`
    # (scikit-learn's update_center_dense with unit weights),
    # and reads back the batch distances and the k counts for the early stop
    # and the reassignment, which stay host code (a reassignment patches the
    # slots).
    var islot = ops.zeros_i(batch)
    var wslot = ops.zeros(k)
    ops.set(cslot, c)
    var steps_done = 0
    # The fit loop clock (lane ab-loop-mode): read once here, after the init,
    # the batch slots and the centers upload, before the steps (the resident
    # FAST steps below, or the step loop). The step loop's own scratch is
    # allocated after the FAST block, so a fit that runs the step loop reads
    # the clock again right before it (`n_steps` > 0 only then). The stop is
    # read right after the centers readback that follows the loop (an
    # existing wait). Nothing is read inside the steps. ONE settle before
    # the clock (lane alm-left): the batch slots' fills and the centers
    # upload are queued, and would otherwise run inside the region.
    ops.settle()
    var loop_start = fit_loop_start()
    # lane/apple-fast-cluster (2026-10-02), FAST on Apple, ON by default (see
    # x_cluster/minibatch_fast.mojo for the M3 A/B): MINIBATCH_FAST_DEV runs the
    # steps resident on the device (x_cluster/minibatch_fast.mojo: no upload,
    # read-back or host center fold per step; the loop below pays all three
    # every step). `c`, `w` and `steps_done` come back as the loop would
    # leave them, the loop is skipped (n_steps = 0) and `cslot` holds the
    # final centers for the readback after the loop (else it would hand back
    # the centers uploaded above). lane/no-bench-tuning-2 (2026-10-04): was
    # unit weights and tol <= 0 only (the board's configuration); weighted
    # draws and the tol stop now run on the device too.
    # TOMBSTONE: MOJOLEARN_X_CLUSTER_FAST_MINIBATCH_GENERAL_OFF (old path: the unit-weight, tol <= 0 gate of the FAST Apple device steps; no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 653e50e4f4.
    # Restore: git apply experiments/removed/MOJOLEARN_X_CLUSTER_FAST_MINIBATCH_GENERAL_OFF.patch; record in docs/TOMBSTONES.md.
    comptime if MINIBATCH_FAST_DEV and not HIST:
        # (compute_labels=False answers the step loop's average of the batch inertias, which these steps do not keep)
        if p.labels and ops.minibatch_fast(
            xs, n, d, k, batch, n_steps, p.max_no_improvement, p.reassignment_ratio, p.seed, rng, c, w,
            steps_done, stop_tol, cum_slot,
        ):
            n_steps = 0
            ops.set(cslot, c)
    # lane n3 (2026-11-09): THE ONE STEP LOOP, every mode and both columns
    # (fam2-cluster's group form, which was the IDENTICAL default; its
    # per-step twin is deleted, see the TOMBSTONE below). MB_GROUP steps are
    # enqueued between two waits. Every step's batch rows are drawn where the
    # data is, uniform (`ops.mb_draw`) or weighted (`ops.mb_wdraw`: the
    # cumulative weights made once per fit, `weighted_draw`'s draws in
    # soft binary64, the same indices on every column); the batch
    # inertia is the float-float fold of the distances (`ops.fold_at`) and,
    # with tol > 0, the squared center shift is the float-float fold of the
    # step's centers against the previous step's (`ops.fold_sqdiff_at`,
    # FM_SQDIFF), both into the group's word history `eh`. One read returns
    # the group's inertias, shifts and counts (4 g + g k words); the centers
    # stay on the device: a stop restores the stopping step's centers and
    # counts from the device history (`ops.copy_from`), and only a
    # reassigning step downloads its k x d centers (the reassignment is host
    # code). The host replays `_mini_batch_convergence` and the reassignment
    # test step by step, exactly as before; a step that reassigns or stops
    # discards the steps enqueued after it (the stream goes back to that
    # step's state), so every step sees the state the step-by-step loop gave it.
    # BITS: the batch inertia is `post_bodies`' float-float fold (unchanged
    # from the IDENTICAL group form). The center shift was one ascending
    # Float64 chain over the host copies; it is now the FM_SQDIFF fold, the
    # same words on the device and the host column: a tol > 0 fit can stop
    # one step earlier or later than before (tol = 0, the default, is
    # unchanged). The weighted draws are the host loop's indices.
    # TOMBSTONE: MOJOLEARN_IDN_MINIBATCH_GROUP_OFF (removed: the per-step
    # loop, superseded by the one group loop) deleted 2026-11-09 by lane
    # n3-sgd-minibatch-loops; code recoverable at lane/n3-sgd-minibatch-loops^
    # (integ/pre-0867-w2 f59d913b0b).
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_MINIBATCH_GROUP_OFF.patch
    var ch = ops.zeros(MB_GROUP * k * d)
    var wh = ops.zeros(MB_GROUP * k)
    var eh = ops.zeros(4 * MB_GROUP)
    var track = stop_tol > 0
    # the centers before the group's first step (tol > 0) and a 2-word fold
    # target for a reassigning step's shift
    var c0 = ops.zeros(k * d if track else 1)
    var dh = ops.zeros(2)
    var fsn = mb_fold_scratch(max(batch, k * d))
    var fth = ops.alloc(fsn)
    var ftl = ops.alloc(fsn)
    var gstep = 0
    var stop = False
    # the group grows 1, 2, 4, .. MB_GROUP while no step reassigns and
    # falls back to 1 when one does (the first steps of a fit with many
    # centers reassign often; a discarded step is wasted device work)
    var gsz = 1
    if n_steps > 0:
        # the step loop's scratch fills, drained before the clock (lane
        # alm-left; once per fit)
        ops.settle()
        loop_start = fit_loop_start()
    while gstep < n_steps and not stop:  # driver-loop: over step groups
        var g_n = n_steps - gstep
        if g_n > gsz:
            g_n = gsz
        gsz = gsz * 2
        if gsz > MB_GROUP:
            gsz = MB_GROUP
        # the stream after each step's batch draws
        var states = List[UInt64](capacity=g_n)
        if track:
            ops.copy_at(cslot, k * d, c0, 0)
        for g in range(g_n):  # driver-loop: over the group's steps
            if weighted:
                ops.mb_wdraw(islot, batch, cum_slot, n, rng.state)
            else:
                ops.mb_draw(islot, batch, n, rng.state)
            rng.state = rng.state + UInt64(batch) * SPLITMIX_GAMMA
            states.append(rng.state)
            ops.mb_assign(xs, d, islot, batch, cslot, k, lslot, dslot, bslot)
            ops.mb_update(bslot, batch, lslot, cslot, wslot, k, d, -1)
            ops.fold_at(dslot, batch, FM_VAL, eh, 4 * g, fth, ftl)
            if track:
                if g == 0:
                    ops.fold_sqdiff_at(cslot, 0, c0, 0, k * d, eh, 4 * g + 2, fth, ftl)
                else:
                    ops.fold_sqdiff_at(cslot, 0, ch, (g - 1) * k * d, k * d, eh, 4 * g + 2, fth, ftl)
            ops.copy_at(cslot, k * d, ch, g * k * d)
            ops.copy_at(wslot, k, wh, g * k)
        # the one wait of the group
        var got = ops.gets([eh, wh], [4 * g_n, g_n * k])
        for g in range(g_n):  # driver-loop: over the group's steps (the stop replay)
            var step = gstep + g
            # _random_reassign(): counted BEFORE the step, as sklearn evaluates the argument
            since_reassign += batch
            var any_empty = False
            for j in range(k):
                if w[j] == Float32(0):
                    any_empty = True
            var reassign = False
            if any_empty or since_reassign >= 10 * k:
                since_reassign = 0
                reassign = True
            var batch_inertia = Float64(got[0][4 * g]) + Float64(got[0][4 * g + 1])
            var diff = Float64(got[0][4 * g + 2]) + Float64(got[0][4 * g + 3])
            for j in range(k):
                w[j] = got[1][g * k + j]
            var to = List[Bool]()
            var nre = 0
            if reassign and p.reassignment_ratio > 0:
                to = mb_reassign_marks(w, k, batch, p.reassignment_ratio)
                for j in range(k):
                    if to[j]:
                        nre += 1
            var rolled = False
            if nre > 0:
                # the step-by-step order of the stream: this step's batch
                # draws, then its reassignment draws
                rng.state = states[g]
                var st0 = states[g] - UInt64(batch) * SPLITMIX_GAMMA
                var rows = List[Int](capacity=batch)
                if weighted:
                    # drawn again where the table is (`islot` is filled anew by the next group's first step)
                    ops.mb_wdraw(islot, batch, cum_slot, n, st0)
                    var drawn = ops.get_i(islot, batch)
                    for t in range(batch):  # small-loop(batch: row ids)
                        rows.append(Int(drawn[t]))
                else:
                    for t in range(batch):
                        rows.append(Int(splitmix_at(st0, UInt64(t + 1)) % UInt64(n)))
                # this step's centers back into cslot (the steps after it are
                # discarded), then down for the host reassignment
                ops.copy_from(ch, g * k * d, k * d, cslot)
                var c_new = ops.get(cslot, k * d)
                _mb_reassign_apply_slot(ops, xs, c_new, w, to, nre, rows, batch, k, d, rng)
                ops.set(cslot, c_new)
                ops.set(wslot, w)
                if track:
                    # the shift counts the reassigned centers, as the
                    # step-by-step loop's did
                    if g == 0:
                        ops.fold_sqdiff_at(cslot, 0, c0, 0, k * d, dh, 0, fth, ftl)
                    else:
                        ops.fold_sqdiff_at(cslot, 0, ch, (g - 1) * k * d, k * d, dh, 0, fth, ftl)
                    var dg = ops.get(dh, 2)
                    diff = Float64(dg[0]) + Float64(dg[1])
                rolled = True
                gsz = 1
            steps_done = step + 1
            # _mini_batch_convergence
            var bi = batch_inertia / Float64(batch)
            if step > 0:
                if not have_ewa:
                    ewa = bi
                    have_ewa = True
                else:
                    var alpha = identical_mul64(Float64(batch), 2.0) / Float64(n + 1)
                    if alpha > 1:
                        alpha = 1
                    ewa = identical_mul64(ewa, 1 - alpha) + identical_mul64(bi, alpha)
                comptime if HIST:
                    history_at(p.history)[].add(ewa, bi, diff if track else 0.0)
                if track and diff <= stop_tol:
                    stop = True
                else:
                    if not have_min or ewa < ewa_min:
                        no_improvement = 0
                        ewa_min = ewa
                        have_min = True
                    else:
                        no_improvement += 1
                    if p.max_no_improvement >= 0 and no_improvement >= p.max_no_improvement:
                        stop = True
            if (stop or rolled) and g + 1 < g_n:
                # the steps enqueued after this one are discarded: the
                # device and the stream go back to this step's state (a
                # reassigning step set them above)
                if not rolled:
                    rng.state = states[g]
                    ops.copy_from(ch, g * k * d, k * d, cslot)
                    ops.copy_from(wh, g * k, k, wslot)
                break
            if stop:
                break
        gstep = steps_done

    c = ops.get(cslot, k * d)
    var loop = fit_loop_stop(loop_start, steps_done)
    if not p.labels and have_ewa:
        # compute_labels=False: `self._ewa_inertia * sum_of_weights` (audit w1011a: a weighted fit took the rows' count
        # for the weights' sum). (A fit of one step has no average, scikit-learn's test skips the first step: it takes
        # the exact inertia below.)
        centers = c^
        counts = w^
        return MiniBatchResult(identical_mul64(ewa, weight_sum), steps_done, (steps_done * batch + n - 1) // n,
                               loop.loop_ns)
    # every row's label and the inertia, on the slot the loop left the centers in (audit w1011a: the centers went up
    # again and an unweighted fit's n distances came home to be added in one chain there; `inertia_`'s last bits change)
    var ls = ops.zeros_i(n)
    var ds = ops.alloc(n)
    var inertia = _mb_assign_all(ops, xs, n, d, cslot, k, ls, ds, ws)
    ops.leave_i(ls, n)
    labels = ops.get_i(ls, n)
    centers = c^
    counts = w^
    var n_iter = (steps_done * batch + n - 1) // n
    return MiniBatchResult(inertia, steps_done, n_iter, loop.loop_ns)


def mb_reassign_marks(w: List[Float32], k: Int, batch: Int, ratio: Float64) -> List[Bool]:
    """sklearn `_mini_batch_step`'s low-count centers to reassign (at most
    half the batch: the stable ascending sort by weight keeps `[half:]`)."""
    var wmax = w[0]
    for j in range(1, k):
        if w[j] > wmax:
            wmax = w[j]
    var thr = identical_mul64(Float64(ratio), Float64(wmax))
    var to = List[Bool](length=k, fill=False)
    var nre = 0
    for j in range(k):
        if Float64(w[j]) < thr:
            to[j] = True
            nre += 1
    var half = batch // 2
    if 2 * nre > batch:
        # np.argsort(weight_sums)[half:] stay: a stable ascending sort by weight
        var order = List[Int](capacity=k)
        for j in range(k):
            order.append(j)
        for a in range(1, k):
            var b = a
            while b > 0 and w[order[b - 1]] > w[order[b]]:
                var tmp = order[b - 1]
                order[b - 1] = order[b]
                order[b] = tmp
                b -= 1
        for q in range(half, k):
            to[order[q]] = False
    return to^


# TOMBSTONE: MOJOLEARN_MINIBATCH_ONE_PASS (unmeasured opt-in arm, FAST: every center updated in one batch walk) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 4f3953bdbe.
# Restore: git apply experiments/removed/MOJOLEARN_MINIBATCH_ONE_PASS.patch; record in docs/TOMBSTONES.md.
# (its site, the host list form of `_mini_batch_step`, went with audit w1011a: the step below runs in the column)
def minibatch_partial[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, k: Int, ws: Int,
    first: Bool, init_mode: Int, init_size: Int, batch_eff: Int, ratio: Float64,
    mut rng: SplitMix64, mut since_reassign: Int,
    mut centers: List[Float32], mut counts: List[Float32], mut labels: List[Int32],
) raises -> Float64:
    """sklearn `MiniBatchKMeans.partial_fit` (cluster/_kmeans.py): on the
    first call the centers start from `_init_centroids` on at most
    `init_size` drawn rows (init_mode 0 k-means++, 1 random, 2 the array
    already in `centers`) and the counts at zero; then ONE `_mini_batch_step`
    on all n rows of slot `xs` with the weights of slot `ws` (-1: unit), the
    reassignment counter advanced by the fit's batch size; then the labels
    and the weighted inertia of the rows. The stream `rng` and the counter
    carry over between calls. The rows and the weights stay in their slots
    (audit w1011a: the step was host loops over lists of both): the centers,
    the counts, the labels and the inertia come home."""
    if first:
        if k < 1 or k > n:
            raise Error("MiniBatchKMeans: n_samples=" + String(n) + " should be >= n_clusters=" + String(k))
        if init_mode != 2:
            var iidx = List[Int]()  # (empty: every row)
            if init_size < n:
                for _t in range(init_size):  # small-loop(init_size: seeded row numbers)
                    iidx.append(rng.below(n))
            centers = _mb_init_centers(ops, xs, ws, n, d, k, iidx, init_mode == 1, rng)
        counts = List[Float32](length=k, fill=Float32(0))
        since_reassign = 0
    # _random_reassign()
    since_reassign += batch_eff
    var any_empty = False
    for j in range(k):
        if counts[j] == Float32(0):
            any_empty = True
    var reassign = False
    if any_empty or since_reassign >= 10 * k:
        since_reassign = 0
        reassign = True
    var cslot = ops.put(centers)
    var wslot = ops.put(counts)
    var lslot = ops.zeros_i(n)
    var dslot = ops.alloc(n)
    # `_mini_batch_step`: the assignment, `update_center_dense` with the rows' weights, the random reassignment
    ops.nearest(xs, n, cslot, k, d, lslot, dslot)
    ops.mb_update(xs, n, lslot, cslot, wslot, k, d, ws)
    var got = ops.gets([cslot, wslot], [k * d, k])
    centers = got[0].copy()
    counts = got[1].copy()
    if reassign and ratio > 0:
        var to = mb_reassign_marks(counts, k, n, ratio)
        var nre = 0
        for j in range(k):  # small-loop(k: the centers)
            if to[j]:
                nre += 1
        if nre > 0:
            var rows = List[Int](capacity=n)
            for t in range(n):  # small-loop(row numbers, only at a reassignment: no data read)
                rows.append(t)
            _mb_reassign_apply_slot(ops, xs, centers, counts, to, nre, rows, n, k, d, rng)
            ops.set(cslot, centers)
    var inertia = _mb_assign_all(ops, xs, n, d, cslot, k, lslot, dslot, ws)
    labels = ops.get_i(lslot, n)
    return inertia
