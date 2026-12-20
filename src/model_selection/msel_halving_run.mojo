# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HALVING SEARCHES' RUN (lane w28-compose, 2026-12-12): scikit-learn's successive halving
(sklearn/model_selection/_search_successive_halving.py `BaseSuccessiveHalving._run_search`, 1.7) over the ONE search
RUN every search takes (model_selection/msel_search_run.mojo `msel_search_run`): each iteration is one search of its
candidates over its folds, so the candidates x folds units of one iteration run across the host's workers (or batched
on the device) exactly as a GridSearchCV's do; the iterations are serial by nature (iteration i + 1's candidates are
iteration i's best).

THE SCHEDULE is decided by the fit's admission (model_selection/meta_halving.mojo `halving_schedule`, scikit-learn's
`_check_input_parameters` and the head of `_run_search`): it is known before any fit (it depends on the candidate count,
factor, the resources and the rows only) and travels as the HALVING TAIL of the search's settings words, after the
scorer word groups (ensemble/ensemble_member.mojo `_fit_search_body` finds it by its mark):

  [HALVING_MARK, by_samples (1.0: resource='n_samples'), seed (the subsample and sampler seed word), n_samples (the
   fit's rows, `_n_samples_orig`), c (the candidates of iteration 0), iterations, n_required_iterations_,
   n_possible_iterations_, n_remaining_candidates_, max_resources_, min_resources_, min_resources_ is a float (1.0),
   factor], then per iteration [n_resources, n_candidates]

Per iteration (`msel_halving_run`):
- the candidates: resource='n_samples' runs the c candidates' plans; a parameter resource runs the plans the admission
  minted with that parameter set to the iteration's n_resources (slot it * c + candidate: scikit-learn's
  `candidate[self.resource] = n_resources`).
- the folds: the base cv's folds (an int cv's KFold / StratifiedKFold, `msel_search_int_folds`; a splitter's or the
  caller's given folds); resource='n_samples' subsamples each fold's train AND test rows (`_SubsampleMetaSplitter`,
  subsample_test=True): int(n_resources / n_samples * len(side)) rows, the first of a permutation of the side drawn by
  the product's counter generator with the search's seed (scikit-learn's `resample(replace=False,
  random_state=self.random_state)`: the same seed for every side, so two sides of one length take the same positions).
- the refit of the best on every row only after the last iteration, among the last iteration's candidates
  (`_select_best_index`: the first of the best mean; all NaN: the first).
- the survivors: the last `n_candidates` of the next iteration in ascending order of mean test score, NaN first
  (`_top_k`: np.argsort, then np.roll by the NaN count); the order is the next iteration's candidate order. Ties keep
  the candidates' order (a stable sort, as scikit-learn's stable argsort over the rank keeps them).

The answer is one MselSearchResult over every (iteration, candidate) ROW in evaluation order, its ranks over all rows
(BaseSearchCV `_format_results`: rankdata 'min' over every row), and per row its candidate and iteration
(`rows_cand`, `rows_iter`, written into the search words' tail for cv_results_ `iter` / `n_resources`).

Cost: per iteration one search RUN (the units over the host's cores), one subsample of each fold side (resource
'n_samples': one counter permutation per side, O(rows)), one sort of the iteration's means. Nothing per row is added
inside any unit. No Python.
"""
from core.member_abi import MemberPlan
from core.member_notices import MEMBER_NOTICE_SCORE_FAILED, MEMBER_NOTICE_WORDS
from core.arena_prog_run import MetricArenaOwner
from model_selection.msel_split_run import MselCounterRng
from model_selection.msel_split_plan_run import MselSplitRoute, msel_draw_rows
from model_selection.msel_search_run import MselSearchPlan, MselSearchResult, msel_search_run, msel_search_int_folds
from core.seed_fit_words import SeedFitWords
from model_selection.msel_search_stats_run import msel_rank_scores

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]

#: The halving tail's first word (no other tail after the scorer groups starts with a negative word: the cv tools'
#: tail starts with its keep flag 0 / 1).
comptime HALVING_MARK = -4242.0
comptime HALVING_BY_SAMPLES = 1
comptime HALVING_SEED = 2
comptime HALVING_N_SAMPLES = 3
comptime HALVING_CANDIDATES = 4
comptime HALVING_ITERATIONS = 5
comptime HALVING_REQUIRED = 6
comptime HALVING_POSSIBLE = 7
comptime HALVING_REMAINING = 8
comptime HALVING_MAX = 9
comptime HALVING_MIN = 10
comptime HALVING_MIN_FLOAT = 11
comptime HALVING_FACTOR = 12
#: The tail's fixed words; then 2 words per iteration (n_resources, n_candidates).
comptime HALVING_HEAD = 13


def msel_halving_at(words: List[Float64], at: Int) -> Bool:
    """Whether a halving tail starts at word `at` of a search's settings or fitted words. Two reads."""
    return at >= 0 and len(words) >= at + HALVING_HEAD and words[at] == HALVING_MARK


def msel_halving_length(words: List[Float64], at: Int) -> Int:
    """The words of the halving tail at `at` (its head and its iterations' pairs)."""
    return HALVING_HEAD + 2 * Int(words[at + HALVING_ITERATIONS])


def msel_halving_fitted_at(words: List[Float64]) -> Int:
    """Where the halving tail of a fitted search's words starts (ensemble/ensemble_member.mojo META_BLOCK_SEARCH: the
    8-word head [best, folds, best score, rows m, train flag, seed, tables, refitted], the tables, then the tail);
    -1: a search that is no halving search. A few reads."""
    if len(words) < 8:
        return -1
    var m = Int(words[3])
    var folds = Int(words[1])
    var tables = Int(words[6])
    var per = m * (2 * folds + 4) if words[4] != 0.0 else m * (folds + 3)
    var at = 8 + tables * per
    return at if msel_halving_at(words, at) else -1


def msel_halving_rows_at(words: List[Float64], at: Int) -> Int:
    """Where the per-row words [candidate, iteration] of a fitted halving search start (after its tail and the row
    count R at that word); the caller checks R against the head's m."""
    return at + msel_halving_length(words, at)


def msel_halving_slot(words: List[Float64], at: Int, row: Int) raises -> Int:
    """The plan slot of fitted row `row`: its candidate (resource='n_samples'), else iteration * c + candidate."""
    var rows_at = msel_halving_rows_at(words, at)
    if row < 0 or len(words) < rows_at + 1 + 2 * (row + 1):
        raise Error("member ABI: a halving search's fitted rows are malformed")
    var cand = Int(words[rows_at + 1 + 2 * row])
    if words[at + HALVING_BY_SAMPLES] != 0.0:
        return cand
    return Int(words[rows_at + 2 + 2 * row]) * Int(words[at + HALVING_CANDIDATES]) + cand


def _subsample(side: List[Int32], fraction: Float64, route: MselSplitRoute, seed: UInt64) raises -> List[Int32]:
    """`resample(side, replace=False, random_state=seed, n_samples=int(fraction * len(side)))`: the first rows of a
    permutation of the side (draw 0 of the seed's counter stream, as the sampler draws its candidates:
    model_selection/split_member.mojo `split_sampler_order`). More rows than the side holds: resample's words."""
    var count = len(side)
    var keep = Int(fraction * Float64(count))  # Python's int() of a non-negative float: truncation
    if keep > count:
        raise Error("ValueError: Cannot sample " + String(keep) + " out of arrays with dim " + String(count)
                    + " when replace is False")
    var out = List[Int32](capacity=max(keep, 1))
    if keep <= 0:
        return out^
    var rng = MselCounterRng(seed, 0)
    var arena = MetricArenaOwner(0)
    var offsets = msel_draw_rows(route, rng, [count], arena)
    var rows = _I64P(unsafe_from_address=arena.base() + 4 * offsets[0])
    for i in range(keep):  # driver-loop: over the side's kept rows (once per side per iteration)
        out.append(side[Int(rows[i])])
    _ = arena^  # read through its base above
    return out^


def _top_k(means: List[Float64], survivors: List[Int], keep: Int) -> List[Int]:
    """`_top_k(results, keep, itr)`: the iteration's candidates in ascending order of mean test score with the NaN
    means first (np.argsort puts NaN last, np.roll moves them to the front), then the last `keep` of them. A stable
    insertion sort over the iteration's candidates (a handful to a few hundred; once per iteration)."""
    var m = len(means)
    var order = List[Int](capacity=max(m, 1))
    for i in range(m):  # driver-loop: over the iteration's candidates (the NaN means first, in their order)
        if means[i] != means[i]:
            order.append(i)
    var nans = len(order)
    for i in range(m):  # driver-loop: over the iteration's candidates (each number inserted in order)
        var v = means[i]
        if v != v:
            continue
        order.append(i)
        var at = len(order) - 1
        while at > nans and means[order[at - 1]] > v:  # driver-loop: insertion over the sorted numbers
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    var start = max(m - keep, 0)
    var out = List[Int](capacity=max(m - start, 1))
    for j in range(start, m):  # driver-loop: over the kept candidates (ascending score: the best last)
        out.append(survivors[order[j]])
    return out^


def _views(sides: List[List[Int32]], mut at: List[Int], mut n: List[Int]):
    """The int32 row views of `sides` (the caller keeps them alive through the RUN)."""
    at = List[Int](capacity=len(sides))
    n = List[Int](capacity=len(sides))
    for f in range(len(sides)):  # driver-loop: over the folds (one view each)
        at.append(Int(sides[f].unsafe_ptr()))
        n.append(len(sides[f]))


def msel_halving_run(mut plan: MselSearchPlan, words: List[Float64], at: Int, route: MselSplitRoute,
                     mut rows_cand: List[Int], mut rows_iter: List[Int]) raises -> MselSearchResult:
    """THE HALVING FIT (module note) of `plan` (every slot's plan and mask, the fit's x, y, scorers and settings, its
    given folds or its int cv) with the halving tail at `words[at]`; `route` the split entries the subsample draws
    on (the plan's pinned split route: the admission pins one for every halving search, model_selection/
    meta_admit_search.mojo `_mint_plan`). Answers one result over every row; `rows_cand`
    and `rows_iter` get each row's candidate (0 .. c - 1) and iteration. `plan`'s candidates, folds and refit word are
    replaced per iteration (the caller's plan is not read after this). The best's refit state is the caller's."""
    if not msel_halving_at(words, at):
        raise Error("member ABI: a halving search's settings words have no halving tail")
    var by_samples = words[at + HALVING_BY_SAMPLES] != 0.0
    var seed = UInt64(Int(words[at + HALVING_SEED]))
    var n_orig = Int(words[at + HALVING_N_SAMPLES])
    var c = Int(words[at + HALVING_CANDIDATES])
    var iterations = Int(words[at + HALVING_ITERATIONS])
    if c < 1 or iterations < 1 or len(words) < at + HALVING_HEAD + 2 * iterations or n_orig < 1:
        raise Error("member ABI: a halving search's settings words are malformed")
    var slots = c if by_samples else c * iterations
    if len(plan.plans) != slots or len(plan.masks) != slots:
        raise Error("member ABI: a halving search's candidates do not match its schedule")
    var all_plans = plan.plans.copy()
    var all_masks = plan.masks.copy()
    # THE SEED OF EVERY FIT (core/seed_fit_words.mojo `SeedFitWords`; empty: no RandomStream given): the
    # admission drew one per (iteration, candidate, fold), iteration-major, and one refit seed per plan slot; each
    # iteration's RUN takes its survivors' (a seed kept for a candidate that did not survive stays unused)
    var all_seeded = plan.seeded.copy()
    var all_refit = plan.seeded_refit.copy()
    # THE BASE FOLDS: the caller's given folds (a splitter's or explicit ones), else the int cv's
    var base_train = List[List[Int32]]()
    var base_test = List[List[Int32]]()
    if len(plan.fold_test_at) > 0:
        for f in range(len(plan.fold_test_at)):  # driver-loop: over the given folds (their rows, copied once)
            var tr = List[Int32](capacity=max(plan.fold_train_n[f], 1))
            var te = List[Int32](capacity=max(plan.fold_test_n[f], 1))
            var tp = _I32P(unsafe_from_address=plan.fold_train_at[f])
            var ep = _I32P(unsafe_from_address=plan.fold_test_at[f])
            for i in range(plan.fold_train_n[f]):  # driver-loop: over the fold's train rows
                tr.append(tp[i])
            for i in range(plan.fold_test_n[f]):  # driver-loop: over the fold's test rows
                te.append(ep[i])
            base_train.append(tr^)
            base_test.append(te^)
    else:
        msel_search_int_folds(plan, base_train, base_test)
    var folds = len(base_test)
    var refit = plan.refit
    var survivors = List[Int](capacity=c)
    for i in range(c):  # driver-loop: over iteration 0's candidates
        survivors.append(i)
    var res = MselSearchResult()
    res.n_splits = folds
    var all_test = List[List[Float64]]()
    var all_train = List[List[Float64]]()
    var all_means = List[Float64]()
    var all_stds = List[Float64]()
    var all_train_means = List[Float64]()
    for it in range(iterations):  # driver-loop: over the halving iterations (each one search RUN over every core)
        var n_resources = Int(words[at + HALVING_HEAD + 2 * it])
        var offset = 0 if by_samples else it * c
        var plans_it = List[MemberPlan](capacity=len(survivors))
        var masks_it = List[Int](capacity=len(survivors))
        for s in range(len(survivors)):  # driver-loop: over the iteration's candidates (their slots)
            plans_it.append(all_plans[offset + survivors[s]].copy())
            masks_it.append(all_masks[offset + survivors[s]])
        plan.plans = plans_it^
        plan.masks = masks_it^
        if len(all_seeded) > 0:
            if len(all_seeded) < iterations * c * folds or len(all_refit) < slots:
                raise Error("member ABI: a halving search given a RandomStream drew seeds for "
                            + String(len(all_seeded)) + " fits and runs " + String(iterations * c * folds))
            plan.seeded = List[SeedFitWords](capacity=len(survivors) * folds)
            plan.seeded_refit = List[SeedFitWords](capacity=len(survivors))
            for s in range(len(survivors)):  # driver-loop: over the iteration's candidates (their fits' seeds)
                for f in range(folds):  # small-loop(one candidate's folds)
                    plan.seeded.append(all_seeded[(it * c + survivors[s]) * folds + f].copy())
                plan.seeded_refit.append(all_refit[offset + survivors[s]].copy())
            plan.seeded_from = 0
            plan.seeded_folds = folds
        var sub_train = List[List[Int32]]()
        var sub_test = List[List[Int32]]()
        if by_samples:
            # _SubsampleMetaSplitter(fraction=n_resources / n_samples_orig, subsample_test=True)
            var fraction = Float64(n_resources) / Float64(n_orig)
            for f in range(folds):  # driver-loop: over the folds (their two sides subsampled)
                sub_train.append(_subsample(base_train[f], fraction, route, seed))
                sub_test.append(_subsample(base_test[f], fraction, route, seed))
        var tr_at = List[Int]()
        var tr_n = List[Int]()
        var te_at = List[Int]()
        var te_n = List[Int]()
        if by_samples:
            _views(sub_train, tr_at, tr_n)
            _views(sub_test, te_at, te_n)
        else:
            _views(base_train, tr_at, tr_n)
            _views(base_test, te_at, te_n)
        plan.fold_train_at = tr_at^
        plan.fold_train_n = tr_n^
        plan.fold_test_at = te_at^
        plan.fold_test_n = te_n^
        plan.n_splits = folds
        var last = it == iterations - 1
        plan.refit = refit and last
        var r = msel_search_run(plan)
        _ = len(sub_train)  # read through their views by the RUN above
        _ = len(sub_test)
        _ = len(base_train)
        _ = len(base_test)
        # THE PIN RULE across iterations: a reference a cache took is the caller's no longer to offer again
        if plan.kept_at != 0 and _IntP(unsafe_from_address=plan.kept_at)[0] != 0:
            plan.pin = 0
        if plan.y_kept_at != 0 and _IntP(unsafe_from_address=plan.y_kept_at)[0] != 0:
            plan.y_pin = 0
        var base_row = len(rows_cand)
        for s in range(len(survivors)):  # driver-loop: over the iteration's rows (their scores, in order)
            rows_cand.append(survivors[s])
            rows_iter.append(it)
            all_test.append(r.test[s].copy())
            all_means.append(r.means[s])
            all_stds.append(r.stds[s])
            if plan.return_train:
                all_train.append(r.train[s].copy())
                all_train_means.append(r.train_means[s])
        # the units' notices, a failed score's index shifted past the earlier iterations' failed scores
        var shift = Float64(len(res.score_failed))
        for i in range(len(r.notices)):  # driver-loop: over the iteration's notice lists
            var note = r.notices[i].copy()
            var t = 0
            while t + MEMBER_NOTICE_WORDS <= len(note):  # driver-loop: over one list's notices
                if Int(note[t]) == MEMBER_NOTICE_SCORE_FAILED:
                    note[t + 1] += shift
                t += MEMBER_NOTICE_WORDS
            res.notices.append(note^)
        for i in range(len(r.score_failed)):  # driver-loop: over the iteration's failed scores
            res.score_failed.append(r.score_failed[i].copy())
        for i in range(len(r.fit_failed)):  # driver-loop: over the iteration's failed fits
            res.fit_failed.append(r.fit_failed[i].copy())
        if last:
            # `_select_best_index`: among the last iteration's rows only (the RUN's first of rank 1 there)
            res.best = base_row + r.best
            res.best_score = r.best_score
            res.best_state = r.best_state
            r.best_state = 0
            res.refit_seconds = r.refit_seconds  # lane w520-s5a: refit_time_ (the last iteration refits the best)
        else:
            var keep = Int(words[at + HALVING_HEAD + 2 * (it + 1) + 1])
            survivors = _top_k(r.means, survivors, keep)
    var ranks = msel_rank_scores(all_means)
    res.test = all_test.copy()
    res.means = all_means.copy()
    res.stds = all_stds.copy()
    res.ranks = ranks.copy()
    res.train = all_train.copy()
    res.train_means = all_train_means.copy()
    res.scorer_test.append(all_test^)
    res.scorer_means.append(all_means^)
    res.scorer_stds.append(all_stds^)
    res.scorer_ranks.append(ranks^)
    res.scorer_train.append(all_train^)
    res.scorer_train_means.append(all_train_means^)
    return res^
