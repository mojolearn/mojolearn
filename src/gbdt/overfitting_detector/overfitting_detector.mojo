# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""When to stop boosting, decided from a HELD-OUT error curve.

Reference: `catboost/libs/overfitting_detector/overfitting_detector.{h,cpp}`
(CatBoost `54a8143a`).

THEIR FOUR TYPES:

    None      never stops (`TNoOverfittingDetector`, `:11-33`)
    IncToDec  their DEFAULT (`overfitting_detector_options.cpp:9`), a
              decaying estimate of how much the error could still improve
    Iter      `IncToDec` AT THRESHOLD 1.0 -- their own factory says so
              (`:194-197`), and it is not a separate class
    Wilcoxon  (lane w1089b) the signed-rank test of the errors' steps since
              the best iteration (`TOverfittingDetectorWilcoxon`,
              `NStatistics::Wilcoxon` of `library/cpp/statistics`, both
              Apache-2.0): each error that is no new best adds its step from
              the error before it; a new best forgets them. Once `od_wait`
              steps are held their two-sided p-value is compared with
              `od_pvalue`, before that it is 1 (`wilcoxon_steps_stop`). The
              default threshold is 0, which never stops

THE ERRORS ARE THE METRIC'S (lane w1089c). CatBoost's detector reads the
metric it prints, and RMSE, MultiRMSE and QueryRMSE print the ROOT of the
mean this learner's held-out curve holds. The root moves the size of a step
(a rank of Wilcoxon's) and the ratio of two (IncToDec's), so both rules take
it first (`od_type_for_loss`, `OD_ROOT`); `Iter` asks only which error is the
smaller, which no root changes, and reads the curve as it is. CatBoost 1.2.10's
own stopping iterations over three printed curves: Q15 of w1089/probes2.txt,
checked by `checks/native_tests/overfitting_detector_curves.mojo`.

## WHY `Iter` IS THE ONE PEOPLE MEAN, and why it is not its own code

`Iter` is what everyone calls "early stopping with `od_wait`": stop after
`od_wait` iterations without a new best. Their factory builds it as
`TOverfittingDetectorIncToDec(maxIsOptimal, 1.0, iterationsWait, hasTest)`
-- the SAME class at threshold 1.0. And that works because
`IsNeedStop()` is `CurrentPValue < Threshold` and `UpdatePValue` returns
exactly 1.0 while `IterationsFromLocalMax < IterationsWait`. So at
threshold 1.0 the detector fires on the first iteration after the wait
expires and never before. Implementing it as a second class would have been
inventing a distinction their code does not draw.

## THE SIGN CONVENTION, which is a real trap

`AddError` negates when `!MaxIsOptimal` (`:130-131`), so everything below
is written as if LARGER IS BETTER. Every loss this implementation trains is
minimized, so `max_is_optimal` is False and the errors handed in are
negated on entry. `LocalMax` is therefore the best (smallest) loss seen,
stored negated. A reader who forgets this will read `LocalMax` as a
maximum of the loss and conclude the detector is upside down.

## NO TEST SET MEANS NO DETECTION, AND THEY ENFORCE IT

Their constructors take `hasTest` and pass `hasTest ? threshold : 0`
(`:122-124`), and `IsActive()` is `Threshold > 0`. So a detector built
without a test set is inert whatever the user asked for. That is not
politeness: stopping on the LEARN error would stop on a curve that falls
almost by construction. This implementation keeps the same gate and
`gbdt/train.mojo` refuses `od_type != None` without held-out rows rather
than silently never firing.
"""

from std.memory import bitcast
from checks.numerics import identical_mul64

from core.d64_words import dsqrt64  # the word od_device.mojo's `sf64_sqrt` gives
from core.soft_f64 import sf64_exp
from core.tails64 import normal_sf2

comptime OD_NONE = 0
comptime OD_INC_TO_DEC = 1
comptime OD_ITER = 2
#: SCIKIT-LEARN'S TWO EARLY-STOPPING RULES (lane w520-s4a), the stopping rules of the scikit-learn classes
#: (gbdt/gbdt_schema.mojo `_sk_learner`; not a GradientBoosting od_type: its fit hook checks od_type against
#: ('None', 'IncToDec', 'Iter', 'Wilcoxon') only). The od_pvalue word carries their `tol`, od_wait their `n_iter_no_change`.
#:   OD_SK_GB   sklearn/ensemble/_gb.py `_fit_stages`: a ring of the last n accepted validation losses, all +inf at
#:              the start; a loss is accepted when loss + tol is below ANY of them, else the fit stops (the stage that
#:              stopped it kept).
#:   OD_SK_HGB  sklearn/ensemble/_hist_gradient_boosting `_should_stop`: once more than n scores (negative losses)
#:              exist, stop when none of the last n beats the score n + 1 back by more than tol.
#: The loss is scaled to the reference's own number first (`OD_SK_*` transforms). The learner's curve is the sum of its
#: target's `Score` over the rows (its RMSE curve is the mean squared error, no root taken): halved for HalfSquaredError,
#: doubled for Logloss (2 * HalfBinomialLoss, the deviance) and for MAE (CatBoost's is the quantile loss at 0.5, half the
#: absolute error), any other loss as it is. The code is rule + OD_SK_STEP * transform.
comptime OD_SK_GB = 3
comptime OD_SK_HGB = 4
#: CatBoost's Wilcoxon (module note), a rule of its own beside the two above
comptime OD_WILCOXON = 5
#: two steps tie where they differ by less than this share of the larger (`NDetail::RelativeEqual`: 16 machine epsilons)
comptime OD_WILCOXON_TIE = Float64(16.0) * Float64(2.220446049250313e-16)
comptime OD_SK_STEP = 16
comptime OD_SK_SAME = 0
comptime OD_SK_DOUBLE = 1
comptime OD_SK_HALF = 2
#: the root of the held-out mean, CatBoost's RMSE (module note): the transform of IncToDec and Wilcoxon only
comptime OD_ROOT = 3


def od_type_for_loss(od_type: Int, loss: String, own_metric: Bool) -> Int:
    """The detector's code for a fit of `loss`: IncToDec and Wilcoxon read the root of the held-out mean where the
    loss's metric is one (module note); `own_metric` False: an eval_metric stands in the loss's place. Every other
    code as it is. Once per fit, on both columns."""
    if (od_type == OD_INC_TO_DEC or od_type == OD_WILCOXON) and own_metric and (
        loss == "RMSE" or loss == "MultiRMSE" or loss == "QueryRMSE"
    ):
        return od_type + OD_SK_STEP * OD_ROOT
    return od_type


def od_sk_scaled(raw: Float64, transform: Int) -> Float64:
    """The held-out loss as the rule reads it (`OD_SK_*` transforms and `OD_ROOT`). Every product pinned
    (`identical_mul64`): the stopping test decides on x86-64 and Arm CPUs alike."""
    if transform == OD_SK_SAME:
        return raw
    if transform == OD_SK_DOUBLE:
        return identical_mul64(2.0, raw)
    if transform == OD_SK_HALF:
        return identical_mul64(0.5, raw)
    return dsqrt64(raw)


def wilcoxon_critical(threshold: Float64) -> Float64:
    """The smallest binary64 z^2 whose two-sided normal tail is below `threshold` (0 where even z = 0, whose tail is
    1, is): the p-value test of `wilcoxon_steps_stop` and of its device twin as one compare a round. A bisection over
    the words of 0 .. 2048, where the tail has underflowed to 0: some 62 tails, once per fit."""
    if threshold > 1.0:
        return 0.0
    var lo = UInt64(0)
    var hi = bitcast[DType.uint64](Float64(2048.0))
    while hi - lo > 1:  # small-loop(the 62 bits of the word)
        var mid = lo + (hi - lo) // 2
        if normal_sf2(dsqrt64(bitcast[DType.float64](mid))) < threshold:
            hi = mid
        else:
            lo = mid
    return bitcast[DType.float64](hi)


def wilcoxon_steps_stop(steps: List[Float64], threshold: Float64, critical: Float64) -> Bool:
    """Whether `NStatistics::Wilcoxon`'s two-sided p-value of `steps`, which hold no zero and ascend by magnitude, is
    below `threshold` (`critical` its `wilcoxon_critical`). A run of steps that tie with its first takes the mean of
    its ranks; W sums the ranks of the positive ones; its mean is n (n + 1) / 4 and its variance n (n + 1) (2 n + 1) /
    24 less (t^3 - t) / 48 a run of t; the normal approximation without a continuity correction, so with
    d = 4 W - n (n + 1) and s = 48 variances z^2 is 3 d^2 / s. No step: p is 1/2. d and s are exact, the two products
    pinned: the device's words (gbdt/overfitting_detector/od_device.mojo `od_wilcoxon_step_kernel`)."""
    var n = len(steps)
    if n == 0:
        return 0.5 < threshold
    var spread = n * (n + 1) * (2 * n + 1) * 2
    var ranks = 0  # twice W
    var i = 0
    while i < n:  # small-loop(the steps since the best iteration)
        var j = i
        while j + 1 < n and abs(steps[j + 1] - steps[i]) < identical_mul64(OD_WILCOXON_TIE, abs(steps[j + 1])):  # small-loop(one run of ties)
            j += 1
        for k in range(i, j + 1):  # small-loop(one run of ties)
            if steps[k] > 0.0:
                ranks += i + j + 2
        var t = j - i + 1
        spread -= t * (t - 1) * (t + 1)
        i = j + 1
    var d = Float64(2 * ranks - n * (n + 1))
    return not (identical_mul64(3.0, identical_mul64(d, d)) < identical_mul64(critical, Float64(spread)))


#: `TOverfittingDetectorIncToDec`'s four constants (`:160-163`).
comptime OD_LAMBDA_FORGET = Float64(0.99)
comptime OD_ITERATION_FORGET = 2000
comptime OD_LAMBDA_SCALE = Float64(0.5)
comptime OD_EPS = Float64(1e-10)


def od_type_from_name(name: String) raises -> Int:
    """Their `EOverfittingDetectorType` spellings."""
    if name == "None" or name == "":
        return OD_NONE
    if name == "IncToDec":
        return OD_INC_TO_DEC
    if name == "Iter":
        return OD_ITER
    # the scikit-learn classes' rules (lane w520-s4a; `OD_SK_GB` note): not offered by GradientBoosting's od_type
    if name == "sklearn_gb":
        return OD_SK_GB
    if name == "sklearn_gb_x2":
        return OD_SK_GB + OD_SK_STEP * OD_SK_DOUBLE
    if name == "sklearn_hgb_x2":
        return OD_SK_HGB + OD_SK_STEP * OD_SK_DOUBLE
    if name == "sklearn_hgb":
        return OD_SK_HGB
    if name == "sklearn_hgb_half":
        return OD_SK_HGB + OD_SK_STEP * OD_SK_HALF
    if name == "Wilcoxon":
        return OD_WILCOXON
    raise Error(
        "unknown od_type '" + name + "': None, IncToDec, Iter, Wilcoxon"
    )


def od_type_name(od_type: Int) raises -> String:
    """The inverse, their `ToString(EOverfittingDetectorType)`.

    It exists because the option layer resolves a type and `train` takes a
    spelling, and a resolved type that could not be spelled would have to
    be passed as a bare integer through a signature whose whole point is
    to be readable in a stack trace.
    """
    if od_type == OD_NONE:
        return String("None")
    if od_type == OD_INC_TO_DEC:
        return String("IncToDec")
    if od_type == OD_ITER:
        return String("Iter")
    if od_type == OD_WILCOXON:
        return String("Wilcoxon")
    if od_type == OD_SK_GB:
        return String("sklearn_gb")
    if od_type == OD_SK_GB + OD_SK_STEP * OD_SK_DOUBLE:
        return String("sklearn_gb_x2")
    if od_type == OD_SK_HGB + OD_SK_STEP * OD_SK_DOUBLE:
        return String("sklearn_hgb_x2")
    if od_type == OD_SK_HGB:
        return String("sklearn_hgb")
    if od_type == OD_SK_HGB + OD_SK_STEP * OD_SK_HALF:
        return String("sklearn_hgb_half")
    raise Error("unknown od_type code " + String(od_type))


@fieldwise_init
struct OverfittingDetector(Copyable, Movable):
    """`TOverfittingDetectorIncToDec` (`overfitting_detector.cpp:120-183`),
    which is also `Iter` at threshold 1.0 and `None` at threshold 0.

    Build with `make_overfitting_detector`, which is their factory
    (`:186-207`).
    """

    var threshold: Float64
    var max_is_optimal: Bool
    var iterations_wait: Int
    var is_empty: Bool
    var current_p_value: Float64

    var errors: List[Float64]
    var local_max: Float64
    var expected_inc: Float64
    var last_error: Float64
    var iterations_from_local_max: Int

    #: NO CATBOOST COUNTERPART. Theirs tracks the best iteration in the
    #: training loop rather than in the detector (`train.cpp`'s
    #: `TLearnProgress`); ours keeps it here because the detector is the
    #: only object that already knows when a new best arrived, and a
    #: caller that wants `use_best_model` needs the index.
    var best_iteration: Int
    var best_error: Float64
    var seen: Int

    #: WILCOXON (`rule` OD_WILCOXON; module note) keeps in `history` the steps since the best iteration that are not 0,
    #: ascending by magnitude, counts every step in `iterations_from_local_max`, and holds in `tol` the threshold's
    #: `wilcoxon_critical`. IncToDec and Wilcoxon read each error through `transform` (`OD_ROOT` or none).
    #: THE SCIKIT-LEARN RULES (lane w520-s4a; `OD_SK_GB` note): `rule` 0 for CatBoost's detector above, else
    #: OD_SK_GB / OD_SK_HGB; `transform` the loss scaling (`od_sk_scaled`); `tol` their tolerance (the od_pvalue
    #: word); `active` whether a held-out set exists; `history` the GB rule's ring of the last `iterations_wait`
    #: accepted losses (+inf at the start), or the HGB rule's last `iterations_wait + 1` scores; `ring_at` the GB
    #: ring's write position (its iteration counter, scikit-learn's `i % n`); `stop` set when the rule stops.
    var rule: Int
    var transform: Int
    var tol: Float64
    var active: Bool
    var history: List[Float64]
    var ring_at: Int
    var stop: Bool

    def is_active(self) -> Bool:
        """`IsActive()` (`:66-68`); a scikit-learn rule is active with a held-out set."""
        if self.is_sklearn():
            return self.active
        return self.threshold > 0.0

    def is_sklearn(self) -> Bool:
        """Whether a scikit-learn rule stops the fit (its loss list then holds one loss a kept stage)."""
        return self.rule == OD_SK_GB or self.rule == OD_SK_HGB

    def is_need_stop(self) -> Bool:
        """`IsNeedStop()` (`:62-64`); a scikit-learn rule's and Wilcoxon's own decision."""
        if self.rule != 0:
            return self.stop
        return (not self.is_empty) and (
            self.current_p_value < self.threshold
        )

    def _add_wilcoxon(mut self, raw_err: Float64):
        """`TOverfittingDetectorWilcoxon::AddError` and its `UpdatePValue` (module note), once per iteration: one
        insertion into the steps held and one pass over them. A step that is no number is counted and not ranked."""
        if self.threshold <= 0.0:
            return
        var err = od_sk_scaled(raw_err, self.transform)
        if not self.max_is_optimal:
            err = -err
        if self.is_empty or err > self.local_max:
            self.is_empty = False
            self.history.clear()
            self.iterations_from_local_max = 0
            self.local_max = err
        else:
            self.iterations_from_local_max += 1
            var step = self.last_error - err
            if step == step and step != 0.0:
                var at = len(self.history)
                self.history.append(step)
                while at > 0 and abs(self.history[at - 1]) > abs(step):  # small-loop(the steps since the best iteration)
                    self.history[at] = self.history[at - 1]
                    at -= 1
                self.history[at] = step
        self.last_error = err
        if self.iterations_from_local_max >= self.iterations_wait:
            self.stop = wilcoxon_steps_stop(self.history, self.threshold, self.tol)
        else:
            self.stop = 1.0 < self.threshold

    def _add_sklearn(mut self, raw_err: Float64):
        """One held-out loss under a scikit-learn rule (`OD_SK_GB` note), once per iteration; the loop is over the
        rule's own n words."""
        if not self.active:
            return
        var loss = od_sk_scaled(raw_err, self.transform)
        var n = len(self.history)
        if self.rule == OD_SK_GB:
            # `if np.any(validation_loss + self.tol < loss_history): loss_history[i % n] = validation_loss; else: break`
            var accepted = False
            for k in range(n):  # small-loop(n_iter_no_change: the ring's words)
                if loss + self.tol < self.history[k]:
                    accepted = True
                    break
            if accepted:
                self.history[self.ring_at % n] = loss
            else:
                self.stop = True
            self.ring_at += 1
            return
        # OD_SK_HGB: `scores` grows by -loss; `_should_stop` once len(scores) > n_iter_no_change. The first score is the
        # starting point's, as scikit-learn's (`add_start`; lane w1068, bits change: it was the first tree's, and a fit
        # could stop one iteration later than scikit-learn's)
        var wait = self.iterations_wait
        self.history.append(-loss)
        if n + 1 > wait + 1:
            _ = self.history.pop(0)  # keep the last wait + 1 scores
        if len(self.history) <= wait:
            return
        var reference = self.history[0] + self.tol
        var improved = False
        for k in range(1, len(self.history)):  # small-loop(n_iter_no_change: the recent scores)
            if self.history[k] > reference:
                improved = True
                break
        if not improved:
            self.stop = True

    def scores_start(self) -> Bool:
        """Whether the rule reads the starting point's score before the first tree's (HistGradientBoosting's, with rows
        to read). One compare, once per fit."""
        return self.rule == OD_SK_HGB and self.active

    def add_start(mut self, raw_err: Float64):
        """The starting point's loss, before any tree: the first of the rule's scores and no iteration, so the best
        iteration does not count it. Once per cold fit of `scores_start`."""
        self._add_sklearn(raw_err)

    def replay_kept(mut self, kept_losses: List[Float64]):
        """The held-out losses of the stages a warm fit keeps (lane w707), in stage order, then the stop they may have
        reached cleared: scikit-learn's HistGradientBoosting keeps its scores under warm_start and asks `_should_stop`
        again after the next iteration. Once per warm fit; the device's and the host's fits both call it."""
        for i in range(len(kept_losses)):  # driver-loop: over the kept stages' losses
            self.add_error(kept_losses[i])
        self.stop = False

    def add_error(mut self, raw_err: Float64):
        """`AddError` (`:127-157`), copied.

        `raw_err` is the loss as the caller measures it -- POSITIVE and
        falling. The negation for `!MaxIsOptimal` is theirs and happens
        here, on entry, exactly as at `:130-131`.
        """
        # their `best iteration` bookkeeping, which is ours
        if self.seen == 0 or raw_err < self.best_error:
            self.best_error = raw_err
            self.best_iteration = self.seen
        self.seen += 1

        if self.rule != 0:
            if self.rule == OD_WILCOXON:
                self._add_wilcoxon(raw_err)
            else:
                self._add_sklearn(raw_err)
            return

        if self.threshold <= 0.0:
            return

        var err = od_sk_scaled(raw_err, self.transform)
        if not self.max_is_optimal:
            err = -err

        if self.is_empty or err > self.local_max:
            if self.is_empty:
                self.is_empty = False
                self.expected_inc = 0.0
            self.local_max = err
            self.iterations_from_local_max = 0
        else:
            self.iterations_from_local_max += 1

        # `Errors.push_front(err)`, capped at ITERATION_FORGET (`:145-149`)
        self.errors.insert(0, err)
        if len(self.errors) > OD_ITERATION_FORGET:
            _ = self.errors.pop()

        # `:151-156`: the decaying maximum of `err - Errors[i]`, which is
        # how much the error could still be expected to improve.
        self.expected_inc *= OD_LAMBDA_FORGET
        var cur_mult = Float64(1.0)
        for i in range(len(self.errors)):
            var cand = cur_mult * (err - self.errors[i])
            if cand > self.expected_inc:
                self.expected_inc = cand
            cur_mult *= OD_LAMBDA_FORGET

        self.last_error = err
        self._update_p_value()

    def _update_p_value(mut self):
        """`UpdatePValue` (`:166-173`), term for term:

            if (IterationsFromLocalMax >= IterationsWait) {
                CurrentPValue = ExpectedInc / Max(LocalMax - LastError, EPS);
                CurrentPValue = exp(-LAMBDA_SCALE / Max(CurrentPValue, EPS));
            } else {
                CurrentPValue = 1.0;
            }

        NOTE THE 1.0 IN THE ELSE ARM: it is what makes `Iter` work as
        `IncToDec` at threshold 1.0, since `IsNeedStop` is a STRICT `<`.
        """
        if self.iterations_from_local_max >= self.iterations_wait:
            var denom = self.local_max - self.last_error
            if denom < OD_EPS:
                denom = OD_EPS
            var p = self.expected_inc / denom
            if p < OD_EPS:
                p = OD_EPS
            # lane t1-tree-builder-ops: `portable_exp64` (core/soft_f64
            # `sf64_exp`) instead of the host libm `exp`, so this detector
            # and its device twin `od_op_step` decide the same stop on every
            # column; every other operation here is a correctly rounded
            # binary64 add, sub, mul, div or compare, the same on both.
            self.current_p_value = bitcast[DType.float64](
                sf64_exp(bitcast[DType.uint64](-OD_LAMBDA_SCALE / p))
            )
        else:
            self.current_p_value = 1.0


def make_overfitting_detector(
    od_type: Int,
    max_is_optimal: Bool,
    threshold: Float64,
    iterations_wait: Int,
    has_test: Bool,
) raises -> OverfittingDetector:
    """`CreateOverfittingDetector` (`overfitting_detector.cpp:186-207`).

        None      -> TNoOverfittingDetector          (threshold 0)
        IncToDec  -> IncToDec at the caller's threshold
        Iter      -> IncToDec AT THRESHOLD 1.0, their `:194-197`

    and every arm passes `hasTest ? threshold : 0` (`:122-124`), so a
    detector with no test set is inert.
    """
    var t = threshold
    var rule = od_type % OD_SK_STEP
    if rule == OD_SK_GB or rule == OD_SK_HGB:
        # a scikit-learn rule (lane w520-s4a): `threshold` is its tol, `iterations_wait` its n_iter_no_change; the
        # GB ring starts at +inf (`np.full(n_iter_no_change, np.inf)`), the HGB score list empty
        if iterations_wait < 1:
            raise Error("n_iter_no_change must be at least 1, got " + String(iterations_wait))
        if not (threshold >= 0.0):
            raise Error("tol must be a nonnegative number, got " + String(threshold))
        var history = List[Float64]()
        if rule == OD_SK_GB:
            history = List[Float64](length=iterations_wait, fill=Float64.MAX_FINITE)
        return OverfittingDetector(
            0.0, max_is_optimal, iterations_wait,
            True, 1.0,
            List[Float64](), 0.0, 0.0, 0.0, 0,
            0, 0.0, 0,
            rule, od_type // OD_SK_STEP, threshold, has_test, history^, 0, False,
        )
    if rule == OD_NONE:
        t = 0.0
    elif rule == OD_ITER:
        # `MakeHolder<TOverfittingDetectorIncToDec>(maxIsOptimal, 1.0, ...)`
        t = 1.0
    elif rule != OD_INC_TO_DEC and rule != OD_WILCOXON:
        raise Error("unknown od_type " + String(od_type))

    if not has_test:
        t = 0.0
    if t < 0.0:
        raise Error(
            "Auto-stop PValue in OD-detector should be >= 0"
        )

    var critical = Float64(0.0)
    if rule == OD_WILCOXON and t > 0.0:
        critical = wilcoxon_critical(t)
    return OverfittingDetector(
        t, max_is_optimal, iterations_wait,
        True, 1.0,
        List[Float64](), 0.0, 0.0, 0.0, 0,
        0, 0.0, 0,
        OD_WILCOXON if rule == OD_WILCOXON else 0, od_type // OD_SK_STEP, critical, has_test, List[Float64](), 0, False,
    )
