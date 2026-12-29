# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR-EXT FAMILY'S FITS, WRITTEN ONCE OVER ITS COLUMN (lane w550-a4; x_linear/linext_column.mojo): each driver
is the sequence of launches of one fit, the same on the host column and the device column, so the same words on every
column. The host's part is the plan (offsets, the split roles, the problem descriptors), the decisions scikit-learn
makes on a few words (the CV choice, RANSAC's trial order, the Weiszfeld stop, an order statistic's halving) and the
copy of the fitted words out; every pass over rows, cells, subsets, trials or solutions is a launch.

  omp_fit_on        OrthogonalMatchingPursuit.fit (and linear_model.orthogonal_mp / orthogonal_mp_gram's codes):
                    centred Gram and X'y of every target, then the pursuit of each target (`omp_row_path`)
  omp_cv_on         OrthogonalMatchingPursuitCV.fit: each fold's path to max_iter atoms, its held-out error per step,
                    the step with the least mean error over the folds (the shortest path bounds them), the refit
  mt_fit_on         MultiTaskElasticNet / MultiTaskLasso.fit: one path problem of one alpha
  mt_cv_on          MultiTaskElasticNetCV / MultiTaskLassoCV.fit: the grid on all rows, one warm path per (l1_ratio,
                    fold), the first least mean error, the refit from zero
  mt_path_on        linear_model.enet_path / lasso_path of several targets: one warm path of every alpha on all rows,
                    uncentred, each alpha's coefficients, gap and sweeps kept
  ransac_on         RANSACRegressor.fit: every trial's subset fit, inliers and score in one launch each, scikit-learn's
                    sequential trial loop replayed over those words (its stop rules in trial order, so the answer is
                    the sequential one), the consensus refit by a two-stage QR of the inliers
  theilsen_on       TheilSenRegressor.fit: every subset's least squares, then the spatial median of the solutions by the
                    modified Weiszfeld iteration (one launch per sum, the stop a driver decision on one word)

Every driver returns an `LxFitted`; the member (x_linear/linext_member.mojo) keeps it as the fitted state."""
from std.math import inf
from checks.numerics import identical_mul64, identical_log64, identical_pow64
from x_decomp.ops import fa, fm
from x_linear.linext_column import LxColumn
from x_linear.linext_cells import (
    lx_split_words, lx_sb_g, lx_sb_xty, lx_sb_yn2, lx_subset_scratch, lx_binom_capped, lx_unkey, lx_subset_draw,
)
from x_decomp.ops import IP
from x_linear.linext_mt import MT_DESC, MT_FLAG_WARM, mt_slot_words
from x_linear.linext_mt import MT_FLAG_RANDOM  # lane w689: selection='random'
from x_linear.linext_mt import MT_FLAG_PATH, mt_record_words  # lane w1107: a kept path
from x_linear.linext_cells import lx_sb_cnt
from solver.impl.cd_selection import cd_seed_word  # lane w689: the seed's low 32 bits as an Int32 word
from x_linear.linext_words import LX_BLOCK_ROWS, LX_EXACT_ROWS, LX_RANSAC_BATCH, LX_RANSAC_TRIAL_CAP

comptime _EPS64 = 2.220446049250313e-16


struct LxFitted(Movable):
    """The fitted words of one fit: coef (T x d float32), intercept (T), the kind's scalars (float64, x_linear/
    linext_words.mojo), two float32 records (alphas_ and mse_path_, or inlier_mask_, or OMP's n_iter_ per target)."""
    var coef: List[Float32]
    var intercept: List[Float32]
    var scalars: List[Float64]
    var first: List[Float32]
    var second: List[Float32]

    def __init__(out self):
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.first = List[Float32]()
        self.second = List[Float32]()


def lx_roles_all(n: Int) -> List[Float32]:
    """The all-rows split: every row training (1.0)."""
    return List[Float32](length=max(n, 1), fill=Float32(1))


def lx_roles_kfold(n: Int, folds: Int) -> List[Float32]:
    """KFold's contiguous folds (x_linear/cv_fold_ids_run.mojo's rule: fold f holds n // folds rows, the first
    n % folds folds one row more) as split roles, then the all-rows split: split f's fold rows are test (2), the
    others training (1). (folds + 1) n words."""
    var roles = List[Float32](length=max((folds + 1) * n, 1), fill=Float32(1))
    var q = n // folds
    var r = n % folds
    var edge = r * (q + 1)
    for i in range(n):  # the admission's one pass over the rows (the fold of each row: plan words)
        var fold = i // (q + 1) if i < edge else r + (i - edge) // q
        roles[fold * n + i] = Float32(2)
    return roles^


def _role(mut roles: List[Float32], n: Int, split: Int, rows: List[Int], role: Float32, estimator: String) raises:
    """One side of a split marked; what one role a row cannot say is refused, as RidgeCV's splits are
    (x_linear/door_run.mojo `xl_cv_roles_run`). Every number is a row's (model_selection/msel_split_spec_run.mojo
    `msel_sides_within`)."""
    if len(rows) == 0:
        raise Error("mojolearn " + estimator + ": every cv split needs training and test rows")
    for k in range(len(rows)):  # the split's index list (plan words)
        if roles[split * n + rows[k]] != Float32(0):
            raise Error("mojolearn " + estimator + ": a cv split repeats a row, or puts a row on both sides")
        roles[split * n + rows[k]] = role


def lx_roles_splits(n: Int, train: List[List[Int]], test: List[List[Int]], estimator: String) raises -> List[Float32]:
    """A splitter's (train, test) index lists (the caller's MEMBER_SPLITS_GIVEN rows) as split roles (0 unused, 1
    train, 2 test), then the all-rows split."""
    var folds = len(train)
    var roles = List[Float32](length=max((folds + 1) * n, 1), fill=Float32(0))
    for s in range(folds):  # driver-loop: over the splits (model structure)
        _role(roles, n, s, train[s], Float32(1), estimator)
        _role(roles, n, s, test[s], Float32(2), estimator)
    for i in range(n):  # the all-rows split
        roles[folds * n + i] = Float32(1)
    return roles^


# ---------------------------------------------------------------- the exact median


def lx_kth[C: LxColumn](mut col: C, src: Int, count: Int, center: Float32, absdev: Bool, k: Int) raises -> Float32:
    """The k-th smallest (0-based) of the words (`count_le`'s source) by halving the order keys: 32 counts, each a
    launch; exact (the value itself, no interpolation)."""
    var lo = UInt64(0)
    var hi = UInt64(0xFFFFFFFF)
    while lo < hi:  # driver-loop: over the key's 32 halvings
        var mid = lo + (hi - lo) // 2
        if col.count_le(src, count, center, absdev, UInt32(mid)) >= k + 1:
            hi = mid
        else:
            lo = mid + 1
    return lx_unkey(UInt32(lo))


def lx_median[C: LxColumn](mut col: C, src: Int, count: Int, center: Float32, absdev: Bool) raises -> Float32:
    """numpy's median: the middle word, or the mean of the two middle words (their sum halved) for an even count."""
    if count % 2 == 1:
        return lx_kth(col, src, count, center, absdev, count // 2)
    var a = lx_kth(col, src, count, center, absdev, count // 2 - 1)
    var b = lx_kth(col, src, count, center, absdev, count // 2)
    return fm(fa(a, b), Float32(0.5))


# ---------------------------------------------------------------- orthogonal matching pursuit


def omp_fit_on[C: LxColumn](mut col: C, n: Int, d: Int, tn: Int, center: Bool, nnz: Int, tol: Float64,
                            steps: Int) raises -> LxFitted:
    """OrthogonalMatchingPursuit.fit's codes (and linear_model.orthogonal_mp's, uncentred): _pre_fit's centring
    (fit_intercept), the Gram X'X and each target's X'y and squared norm, then `omp_row_path` per target: nnz atoms
    (tol < 0), or until the residual's squared norm is at most tol (at most d atoms). coef T x d, intercept T
    (scikit-learn's _set_intercept), `first` = the active counts, `second` = the path (T x steps x d; steps 0: none)."""
    var sw = lx_split_words(d, tn)
    var roles = 0
    var sb = roles + n
    var w = sb + sw
    var na = w + tn * d
    var scr = na + tn
    var path = scr + tn * (d * d + 3 * d)
    var b = path + tn * steps * d
    var words = b + tn
    col.begin(words, 1)
    col.put(roles, lx_roles_all(n))
    col.stats(1, d, tn, center, sb, roles)
    col.gram(1, d, tn, True, sb, roles)
    var cap = nnz if tol < 0.0 else d
    col.omp(sb + lx_sb_g(d, tn), sb + lx_sb_xty(d, tn), tn, d, cap, Float32(tol) if tol >= 0.0 else Float32(-1),
            sb + lx_sb_yn2(d, tn), steps, w, scr, path if steps > 0 else w, na)
    col.intercepts(sb, 0, d, tn, w, False, b)
    var fit = LxFitted()
    fit.coef = col.fetch(w, tn * d)
    fit.intercept = col.fetch(b, tn)
    fit.first = col.fetch(na, tn)
    if steps > 0:
        fit.second = col.fetch(path, tn * steps * d)
    return fit^


def omp_gram_on[C: LxColumn](mut col: C, gram: Int, xy: Int, norms: List[Float32], k: Int,
                             tn: Int, nnz: Int, tol: Float64, steps: Int) raises -> LxFitted:
    """linear_model.orthogonal_mp_gram: the pursuit on the caller's Gram (k x k) and X'y (k x T, transposed on the
    column to one target per row), each the address word of its words (`LxColumn.put_word`), with the caller's squared
    norms (read with tol >= 0). coef T x k, `first` the active counts, `second` the path
    (T x steps x k)."""
    var g = 0
    var xyk = g + k * k
    var q = xyk + k * tn
    var nrm = q + tn * k
    var w = nrm + tn
    var na = w + tn * k
    var scr = na + tn
    var path = scr + tn * (k * k + 3 * k)
    var words = path + tn * steps * k
    col.begin(words, 1)
    col.put_word(g, gram, k * k)
    col.put_word(xyk, xy, k * tn)
    if len(norms) > 0:
        col.put(nrm, norms)
    col.transpose(xyk, k, tn, q)
    var cap = nnz if tol < 0.0 else k
    col.omp(g, q, tn, k, cap, Float32(tol) if tol >= 0.0 else Float32(-1), nrm, steps, w, scr,
            path if steps > 0 else w, na)
    var fit = LxFitted()
    fit.coef = col.fetch(w, tn * k)
    fit.first = col.fetch(na, tn)
    if steps > 0:
        fit.second = col.fetch(path, tn * steps * k)
    return fit^


def omp_cv_on[C: LxColumn](mut col: C, n: Int, d: Int, center: Bool, folds: Int, roles_words: List[Float32],
                           steps: Int) raises -> LxFitted:
    """OrthogonalMatchingPursuitCV.fit: every fold's path of `steps` atoms (`_omp_path_residues`: the fold's own
    centring, orthogonal_mp(n_nonzero_coefs=max_iter, return_path=True)), its held-out mean squared error per step;
    min_early_stop the shortest path; the step with the least mean over the folds (the first, numpy's argmin) + 1 is
    n_nonzero_coefs_; then OrthogonalMatchingPursuit(n_nonzero_coefs_) on all rows (the last split)."""
    var splits = folds + 1
    var sw = lx_split_words(d, 1)
    var roles = 0
    var sb = roles + splits * n
    var w = sb + splits * sw
    var na = w + splits * d
    var scr = na + splits
    var path = scr + splits * (d * d + 3 * d)
    var mse = path + splits * steps * d
    var b = mse + folds * steps
    var words = b + 1
    col.begin(words, 1)
    col.put(roles, roles_words)
    col.stats(splits, d, 1, center, sb, roles)
    col.gram(splits, d, 1, True, sb, roles)
    col.omp_folds(0, folds, sb, d, steps, steps, w, scr, path, na)
    col.omp_mse(folds, steps, sb, roles, d, path, na, mse)
    var errs = col.fetch(mse, folds * steps)
    var reached = col.fetch(na, folds)
    var early = steps
    for s in range(folds):  # driver-loop: over the folds (model structure)
        early = min(early, Int(reached[s]))
    if early < 1:
        raise Error("ValueError: attempt to get argmin of an empty sequence")
    var best = 0
    var best_mean = 0.0
    for step in range(early):  # driver-loop: over the path's steps (model structure)
        var acc = 0.0
        for s in range(folds):  # driver-loop: over the folds
            acc = acc + Float64(errs[s * steps + step])
        var mean = acc / Float64(folds)
        if step == 0 or mean < best_mean:
            best_mean = mean
            best = step
    var chosen = best + 1
    col.omp_folds(folds, 1, sb, d, chosen, 0, w + folds * d, scr, path, na + folds)
    col.intercepts(sb, folds, d, 1, w + folds * d, False, b)
    var fit = LxFitted()
    fit.coef = col.fetch(w + folds * d, d)
    fit.intercept = col.fetch(b, 1)
    var active = col.fetch(na + folds, 1)
    fit.scalars = [Float64(chosen), Float64(active[0])]
    return fit^


# ---------------------------------------------------------------- multi-task coordinate descent


def mt_fit_on[C: LxColumn](mut col: C, n: Int, d: Int, tn: Int, center: Bool, alpha: Float64, l1_ratio: Float64,
                           max_iter: Int, tol: Float64, start: List[Float32], random: Bool = False,
                           seed: Int = 0) raises -> LxFitted:
    """`random` / `seed` (lane w689, selection='random' and random_state): the problem descriptor's MT_FLAG_RANDOM bit
    and its seed word (x_linear/linext_mt.mojo), once per fit; the sweep then draws its block coordinates.

    MultiTaskElasticNet.fit: the all-rows split's centred Gram, one path problem of one alpha from zero
    (solver/impl/cd_gram_rows.mojo). coef T x d (W transposed on the column), scalars [n_iter_, dual_gap_ / n, eps_
    (tol ||Y||_F^2)]. `start` (lane w659, warm_start=True; scikit-learn 1.9.1 MultiTaskElasticNet.fit keeps
    self.coef_ as W): the previous coef_ (T x d words), or empty for the zero start. A warm start puts it into the
    coef words once and transposes it into the problem slot's W on the column (one put, one transpose launch), and
    the problem's descriptor says not to zero it; the sweep recomputes Qw = G W at entry and checks the starting gap
    first, as scikit-learn's does. A cold fit runs the words it ran before."""
    var sw = lx_split_words(d, tn)
    var roles = 0
    var sb = roles + n
    var ro = sb + sw
    var ao = ro + 1
    var po = ao + 1
    var mo = po + mt_slot_words(d, tn)
    var coef = mo + 1
    var words = coef + tn * d
    col.begin(words, MT_DESC)
    col.put(roles, lx_roles_all(n))
    col.stats(1, d, tn, center, sb, roles)
    col.gram(1, d, tn, False, sb, roles)
    col.put(ro, [Float32(l1_ratio)])
    col.put(ao, [Float32(alpha)])
    var flags = 0
    if len(start) == tn * d and tn * d > 0:
        # lane w659: the start into the slot's W (d x T) through the coef words (T x d), the transpose the fit's own
        # coef_ takes the other way
        col.put(coef, start)
        col.transpose(coef, tn, d, po)
        flags = MT_FLAG_WARM
    if random:
        flags |= MT_FLAG_RANDOM  # lane w689
    col.put_i(0, [Int32(0), Int32(0), Int32(ao), Int32(1), Int32(0), Int32(flags), cd_seed_word(seed)])
    col.mt(1, 0, roles, sb, ro, po, mo, 1, 1, d, tn, max_iter, Float32(tol), center)
    col.transpose(po, d, tn, coef)
    return _mt_result(col, n, d, tn, sb, 0, po, coef, tol)


def mt_path_on[C: LxColumn](mut col: C, n: Int, d: Int, tn: Int, l1_ratio: Float64, alphas: List[Float64], count: Int,
                            eps: Float64, max_iter: Int, tol: Float64, start: List[Float32], xy: List[Float32],
                            random: Bool, seed: Int, gram_at: Int) raises -> LxFitted:
    """linear_model.enet_path / lasso_path of several targets (lane w1107; scikit-learn 1.9.1 `enet_path` with y.ndim
    2): `mt_fit_on`'s problem over `count` alphas with every one kept (MT_FLAG_PATH), on all rows, uncentred. `alphas`:
    the caller's, descending, or empty: the multi-task grid of `mt_cv_on` from X'Y, or from `xy` (d x T words) where the
    caller gave it, which scikit-learn's several-target path reads for the grid alone. `start` (T x d words, or empty):
    coef_init. `gram_at` >= 0: that element of X's own Gram matrix is brought home for the check of a given one.
    Answers coef: the records (`mt_record_words` an alpha), first: the alphas, scalars: [the asked element]."""
    var sw = lx_split_words(d, tn)
    var blocks = 2 if len(xy) > 0 else 1  # the caller's X'Y lies in a split block of its own, which the grid reads
    var roles = 0
    var sb = roles + n
    var ro = sb + blocks * sw
    var ao = ro + 1
    var po = ao + count
    var mo = po + mt_slot_words(d, tn)
    var per = mt_record_words(d, tn)
    var init = mo + count * per
    var words = init + tn * d
    if words > 2147483647:
        raise Error("ValueError: mojolearn: the path holds " + String(count) + " x " + String(tn) + " x " + String(d)
                    + " coefficients, more than one fit's workspace")
    col.begin(words, MT_DESC)
    col.put(roles, lx_roles_all(n))
    col.stats(1, d, tn, False, sb, roles)
    col.gram(1, d, tn, False, sb, roles)
    col.put(ro, [Float32(l1_ratio)])
    if len(alphas) > 0:
        var aw = List[Float32](capacity=count)
        for a in range(count):  # driver-loop: over the caller's alphas
            aw.append(Float32(alphas[a]))
        col.put(ao, aw)
    else:
        if blocks == 2:
            col.put(sb + sw + lx_sb_xty(d, tn), xy)
            col.put(sb + sw + lx_sb_cnt(d, tn), [Float32(n)])
        col.grid(1, count, Float32(eps), sb, blocks - 1, d, tn, ro, ao)
    var flags = MT_FLAG_PATH
    if len(start) == tn * d and tn * d > 0:
        col.put(init, start)
        col.transpose(init, tn, d, po)  # T x d into the slot's W, d x T, as a warm fit's
        flags |= MT_FLAG_WARM
    if random:
        flags |= MT_FLAG_RANDOM
    col.put_i(0, [Int32(0), Int32(0), Int32(ao), Int32(count), Int32(0), Int32(flags), cd_seed_word(seed)])
    col.mt(1, 0, roles, sb, ro, po, mo, 1, 1, d, tn, max_iter, Float32(tol), False)
    var fit = LxFitted()
    fit.coef = col.fetch(mo, count * per)
    fit.first = col.fetch(ao, count)
    if gram_at >= 0:
        var own = col.fetch(sb + lx_sb_g(d, tn) + gram_at, 1)
        fit.scalars = [Float64(own[0])]
    return fit^


def _mt_result[C: LxColumn](mut col: C, n: Int, d: Int, tn: Int, sb: Int, s: Int, slot: Int, coef: Int,
                            tol: Float64) raises -> LxFitted:
    """The fitted words of a finished problem slot: coef, intercepts, [n_iter, gap / n, tol ||Y||^2]."""
    var tail = col.fetch(slot + 2 * d * tn + 2 * tn, tn + 2)  # gap, the intercepts, n_iter
    var yn2 = col.fetch(sb + s * lx_split_words(d, tn) + lx_sb_yn2(d, tn), tn)
    var total = Float32(0)
    for t in range(tn):  # driver-loop: over the targets (the split's T norms, summed in target order)
        total = fa(total, yn2[t])
    var fit = LxFitted()
    fit.coef = col.fetch(coef, tn * d)
    fit.intercept = List[Float32](capacity=tn)
    for t in range(tn):  # driver-loop: over the targets
        fit.intercept.append(tail[1 + t])
    fit.scalars = [Float64(tail[1 + tn]), Float64(tail[0]) / Float64(n), identical_mul64(tol, Float64(total))]
    return fit^


def mt_cv_on[C: LxColumn](mut col: C, n: Int, d: Int, tn: Int, center: Bool, ratios: List[Float64],
                          alphas: List[Float64], a_n: Int, explicit: Bool, eps: Float64, folds: Int,
                          roles_words: List[Float32], max_iter: Int, tol: Float64, random: Bool = False,
                          seed: Int = 0) raises -> LxFitted:
    """`random` / `seed` (lane w689): every problem's descriptor (each fold's path and the refit) carries
    MT_FLAG_RANDOM and the seed word, as `mt_fit_on`'s.

    MultiTaskElasticNetCV.fit: the alpha grid of each l1_ratio from ALL rows (or the caller's alphas, sorted
    descending by the caller), one warm-started path problem per (l1_ratio, fold) on that fold's centred training rows
    scoring its test rows after each alpha (mse_path_), the first least mean over the folds, then the refit from zero
    on all rows with that (l1_ratio, alpha). `first` = alphas_ (L x G), `second` = mse_path_ (L G x F)."""
    var splits = folds + 1
    var r_n = len(ratios)
    var problems = r_n * folds
    var sw = lx_split_words(d, tn)
    var roles = 0
    var sb = roles + splits * n
    var ro = sb + splits * sw
    var ao = ro + r_n
    var po = ao + r_n * a_n
    var mo = po + (problems + 1) * mt_slot_words(d, tn)
    var coef = mo + r_n * a_n * folds
    var words = coef + tn * d
    col.begin(words, (problems + 1) * MT_DESC)
    col.put(roles, roles_words)
    col.stats(splits, d, tn, center, sb, roles)
    col.gram(splits, d, tn, False, sb, roles)
    var rw = List[Float32](capacity=r_n)
    for r in range(r_n):  # driver-loop: over the l1_ratios (model structure)
        rw.append(Float32(ratios[r]))
    col.put(ro, rw)
    if explicit:
        var aw = List[Float32](capacity=r_n * a_n)
        for r in range(r_n):  # driver-loop: over the l1_ratios
            for a in range(a_n):  # driver-loop: over the caller's alphas
                aw.append(Float32(alphas[a]))
        col.put(ao, aw)
    else:
        col.grid(r_n, a_n, Float32(eps), sb, folds, d, tn, ro, ao)
    # lane w689: the selection bit and the seed word of every descriptor, once per fit
    var sel_flag = MT_FLAG_RANDOM if random else 0
    var seed_word = cd_seed_word(seed)
    var desc = List[Int32](capacity=problems * MT_DESC)
    for r in range(r_n):  # driver-loop: over the l1_ratios
        for s in range(folds):  # driver-loop: over the folds
            desc.append(Int32(s))
            desc.append(Int32(r))
            desc.append(Int32(ao + r * a_n))
            desc.append(Int32(a_n))
            desc.append(Int32(r * folds + s))
            desc.append(Int32(1 | sel_flag))
            desc.append(seed_word)
    col.put_i(0, desc)
    col.mt(problems, 0, roles, sb, ro, po, mo, a_n, folds, d, tn, max_iter, Float32(tol), center)
    var mse = col.fetch(mo, r_n * a_n * folds)
    var grid = col.fetch(ao, r_n * a_n)
    var best_r = 0
    var best_a = 0
    var best_mean = 0.0
    for r in range(r_n):  # driver-loop: over the l1_ratios
        for a in range(a_n):  # driver-loop: over the alphas
            var acc = 0.0
            for s in range(folds):  # driver-loop: over the folds
                acc = acc + Float64(mse[(r * a_n + a) * folds + s])
            var mean = acc / Float64(folds)
            if (r == 0 and a == 0) or mean < best_mean:
                best_mean = mean
                best_r = r
                best_a = a
    col.put_i(problems * MT_DESC, [Int32(folds), Int32(best_r), Int32(ao + best_r * a_n + best_a), Int32(1),
                                   Int32(problems), Int32(sel_flag), seed_word])
    col.mt(1, problems * MT_DESC, roles, sb, ro, po, mo, a_n, folds, d, tn, max_iter, Float32(tol), center)
    var slot = po + problems * mt_slot_words(d, tn)
    col.transpose(slot, d, tn, coef)
    var fit = _mt_result(col, n, d, tn, sb, folds, slot, coef, tol)
    var n_iter = fit.scalars[0]
    var gap = fit.scalars[1]
    fit.scalars = [Float64(grid[best_r * a_n + best_a]), ratios[best_r], n_iter, gap, Float64(r_n), Float64(a_n),
                   Float64(folds)]
    fit.first = grid^
    fit.second = mse^
    return fit^


# ---------------------------------------------------------------- RANSAC


def ransac_dynamic_trials(n_inliers: Float64, n: Int, m: Int, probability: Float64) -> Float64:
    """scikit-learn's _dynamic_max_trials, in float64 with the pinned seams."""
    var ratio = n_inliers / Float64(n)
    var nom = max(_EPS64, 1.0 - probability)
    var denom = max(_EPS64, 1.0 - identical_pow64(ratio, Float64(m)))
    if nom == 1.0:
        return 0.0
    if denom == 1.0:
        return inf[DType.float64]()
    var q = identical_log64(nom) / identical_log64(denom)
    var c = Float64(Int(q))
    if c < q:
        c = c + 1.0
    return abs(c)


def ransac_threshold[C: LxColumn](mut col: C, n: Int, tn: Int) raises -> Float32:
    """residual_threshold None: the median absolute deviation of y."""
    var med = lx_median(col, -1, n * tn, Float32(0), False)
    return lx_median(col, -1, n * tn, med, True)


def ransac_failed(skips: Int, max_skips: Float64) raises:
    """scikit-learn's refusal of a fit that found no consensus set."""
    if Float64(skips) > max_skips:
        raise Error("ValueError: RANSAC skipped more iterations than `max_skips` without finding a valid consensus "
            + "set. Iterations were skipped because each randomly chosen sub-sample failed the passing criteria. "
            + "See estimator attributes for diagnostics (n_skips*).")
    raise Error("ValueError: RANSAC could not find a valid consensus set. All `max_trials` iterations were skipped "
        + "because each randomly chosen sub-sample failed the passing criteria. See estimator attributes for "
        + "diagnostics (n_skips*).")


def ransac_rows(seed: UInt64, trial: Int, n: Int, m: Int) -> List[Int64]:
    """Trial `trial`'s m rows on the host, the draw every column makes (`lx_subset_draw`): for a trial another
    estimator fits (lane w849)."""
    var drawn = List[Int32](length=m, fill=Int32(0))
    lx_subset_draw(seed, UInt64(trial), n, m, IP(unsafe_from_address=Int(drawn.unsafe_ptr())), 0)
    var rows = List[Int64](capacity=m)
    for j in range(m):  # small-loop(one trial's rows)
        rows.append(Int64(drawn[j]))
    return rows^


def ransac_judge[C: LxColumn](mut col: C, n: Int, tn: Int, squared: Bool, thr: Float32,
                              mask: Bool) raises -> List[Float32]:
    """A trial another estimator fitted (lane w849): `col` holds that estimator's predictions, n x T, in X's place and
    the targets and weights as they are, and the T x T identity without an intercept is its model, so the least-squares
    trials' own bodies judge it: the inlier count and the score, or with `mask` the n words of the inlier mask."""
    col.begin(tn * tn + 2 + n, 1)
    var identity = List[Float32](length=tn * tn, fill=Float32(0))
    for t in range(tn):  # small-loop(the targets)
        identity[t * tn + t] = Float32(1)
    col.put(0, identity)
    if mask:
        col.mask(tn, tn, False, 0, squared, thr, tn * tn + 2)
        return col.fetch(tn * tn + 2, n)
    col.trials(1, tn, tn, False, 0, squared, thr, tn * tn)
    return col.fetch(tn * tn, 2)


def ransac_on[C: LxColumn](mut col: C, n: Int, d: Int, tn: Int, intercept: Bool, m: Int, thr_given: Bool,
                           thr_value: Float64, squared: Bool, max_trials: Float64, max_skips: Float64,
                           stop_n_inliers: Float64, stop_score: Float64, stop_probability: Float64,
                           seed: UInt64) raises -> LxFitted:
    """RANSACRegressor.fit with its default estimator (least squares with an intercept, LinearRegression's model):
    residual_threshold None is the MAD of y (np.median(np.abs(y - np.median(y))), exact order statistics); the trials
    (m rows each, trial t drawn from counter-based stream t) are fitted, scored and counted a batch at a time, one
    launch each for the whole batch; scikit-learn's loop is then replayed over those words in trial order (n_trials_,
    the max_skips stop, n_skips_no_inliers_, the better-consensus rule, the dynamic trial bound, stop_n_inliers /
    stop_score), so the chosen trial is the sequential loop's, and a next batch is run only when the loop goes past
    the last one (max_trials may be inf). The best trial's model is kept as it is chosen; the consensus set's least
    squares is the two-stage QR of its rows. coef T x d, intercept T, `first` = inlier_mask_ (1.0 / 0.0), scalars
    [n_trials_, n_skips_no_inliers_, 0, 0]."""
    if n > LX_EXACT_ROWS:
        raise Error("ValueError: RANSACRegressor counts inliers exactly up to " + String(LX_EXACT_ROWS)
            + " rows; got " + String(n))
    var p = d + 1 if intercept else d
    var cols = p + tn
    var per = lx_subset_scratch(m, p, tn)
    var batch = LX_RANSAC_BATCH
    if max_trials < Float64(LX_RANSAC_BATCH):
        batch = max(Int(max_trials), 1)
    var blocks = max((n + LX_BLOCK_ROWS - 1) // LX_BLOCK_ROWS, 1)
    var bper = LX_BLOCK_ROWS * cols + p + 1
    var coefs = 0
    var scr = coefs + batch * p * tn
    var res = scr + batch * per
    var bestc = res + 2 * batch
    var mask = bestc + p * tn
    var bscr = mask + n
    var stack = bscr + blocks * bper
    var sol = stack + blocks * p * cols
    var cscr = sol + p * tn
    var coef = cscr + p + 1
    var words = coef + tn * d
    col.begin(words, max(batch * m, 1))
    var thr = Float32(thr_value)
    if not thr_given:
        thr = ransac_threshold(col, n, tn)
    # scikit-learn's loop (sklearn/linear_model/_ransac.py fit) over the trials' words, in trial order
    var n_inliers_best = 1.0
    var score_best = -inf[DType.float64]()
    var best = -1
    var skips = 0
    var trials = 0
    var bound = max_trials
    var base = 0
    var ended = False
    while not ended:  # driver-loop: over the batches of trials (each one launch per stage)
        if not (Float64(trials) < bound):
            break
        if base >= LX_RANSAC_TRIAL_CAP:
            raise Error("ValueError: RANSACRegressor ran " + String(LX_RANSAC_TRIAL_CAP) + " trials without a stop "
                + "rule ending them; give max_trials or max_skips a finite value")
        col.draw(batch, seed, base, m, False, 0)
        col.subsets(batch, m, 0, d, tn, intercept, scr, coefs)
        col.trials(batch, d, tn, intercept, coefs, squared, thr, res)
        var words_res = col.fetch(res, 2 * batch)
        while Float64(trials) < bound:  # driver-loop: over the batch's recorded words (model structure)
            if trials >= base + batch:
                break  # the loop goes on past this batch: the next batch is run
            trials += 1
            if Float64(skips) > max_skips:
                ended = True
                break
            var u = trials - 1 - base
            var count = Float64(words_res[2 * u])
            var score = Float64(words_res[2 * u + 1])
            if count < n_inliers_best:
                skips += 1
                continue
            if count == n_inliers_best and score < score_best:
                continue
            n_inliers_best = count
            score_best = score
            best = trials - 1
            col.copy_words(coefs + u * p * tn, bestc, p * tn)
            bound = min(bound, ransac_dynamic_trials(n_inliers_best, n, m, stop_probability))
            if n_inliers_best >= stop_n_inliers or score_best >= stop_score:
                ended = True
                break
        base += batch
    if best < 0:
        ransac_failed(skips, max_skips)
    col.mask(d, tn, intercept, bestc, squared, thr, mask)
    col.blocks(blocks, LX_BLOCK_ROWS, d, tn, intercept, mask, bscr, stack)
    col.stack_solve(blocks, p, tn, stack, cscr, sol)
    var first = tn if intercept else 0
    col.transpose(sol + first, d, tn, coef)
    var fit = LxFitted()
    fit.coef = col.fetch(coef, tn * d)
    if intercept:
        fit.intercept = col.fetch(sol, tn)
    else:
        fit.intercept = List[Float32](length=tn, fill=Float32(0))
    fit.first = col.fetch(mask, n)
    fit.scalars = [Float64(trials), Float64(skips), 0.0, 0.0]
    return fit^


# ---------------------------------------------------------------- Theil-Sen


def lx_breakdown(n: Int, m: Int) -> Float64:
    """scikit-learn's _breakdown_point: 1 - (0.5 ** (1 / m) * (n - m + 1) + m - 1) / n, float64 with the pinned
    product and power."""
    var root = identical_pow64(0.5, 1.0 / Float64(m))
    return 1.0 - (identical_mul64(root, Float64(n - m + 1)) + Float64(m - 1)) / Float64(n)


def theilsen_on[C: LxColumn](mut col: C, n: Int, d: Int, intercept: Bool, m: Int, max_subpopulation: Int,
                             max_iter: Int, tol: Float64, seed: UInt64) raises -> LxFitted:
    """TheilSenRegressor.fit: every m-subset in lexicographic order when C(n, m) <= max_subpopulation (itertools'
    combinations), else max_subpopulation random subsets (counter-based streams 0 ..); each subset's least squares of
    [1 | X] against y (the minimum-norm one when m < p); then the spatial median of the solutions: the median itself
    for one dimension, else the modified Weiszfeld steps from the solutions' mean until the squared step is below
    tol^2 (n_iter_ the loop index at the stop, max_iter - 1 without one). scalars [breakdown_, n_iter_,
    n_subpopulation_]."""
    var p = d + 1 if intercept else d
    var all = lx_binom_capped(n, m, max_subpopulation)
    var comb = all <= max_subpopulation
    var nsub = all if comb else max_subpopulation
    var per = lx_subset_scratch(m, p, 1)
    var scr = 0
    var sol = scr + nsub * per
    var med = sol + nsub * p
    var nxt = med + p
    var norms = nxt + p + 1
    var folds = norms + nsub
    var words = folds + 2 * p + 2
    col.begin(words, max(nsub * m, 1))
    col.draw(nsub, seed, 0, m, comb, 0)
    col.subsets(nsub, m, 0, d, 1, intercept, scr, sol)
    var n_iter = 0
    if p == 1:
        col.put(nxt, [lx_median(col, sol, nsub, Float32(0), False)])
        n_iter = 1
    else:
        col.ts_mean(nsub, p, sol, med)
        col.copy_words(med, nxt, p)
        var limit = Float32(identical_mul64(tol, tol))
        for it in range(max_iter):  # driver-loop: over the Weiszfeld iterations (the stop reads one word)
            n_iter = it
            var change = col.ts_step(nsub, p, sol, med, norms, folds, nxt)
            if change < limit:
                break
            col.copy_words(nxt, med, p)
    var result = col.fetch(nxt, p)
    var fit = LxFitted()
    var first = 1 if intercept else 0
    fit.coef = List[Float32](capacity=d)
    for j in range(d):  # driver-loop: over the p words of the median (the fitted words out)
        fit.coef.append(result[first + j])
    fit.intercept = [result[0] if intercept else Float32(0)]
    fit.scalars = [lx_breakdown(n, m), Float64(n_iter), Float64(nsub)]
    return fit^
