# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HALVING SEARCHES' RUN (lane w28-compose, 2026-12-12): scikit-learn's successive halving
(sklearn/model_selection/_search_successive_halving.py `BaseSuccessiveHalving._run_search`, 1.7) over the ONE search
RUN every search takes (model_selection/msel_search_run.mojo `msel_search_run`): each iteration is one search of its
candidates over its folds, so the candidates x folds units of one iteration run across the host's workers (or batched
on the device) exactly as a GridSearchCV's do; the iterations are serial by nature (iteration i + 1's candidates are
iteration i's best).

THE SCHEDULE (`halving_resources`, `halving_schedule`: scikit-learn's `_check_input_parameters` and the head of
`_run_search`) is read off the rows of the FIT THAT RUNS (lane w983): min_resources_, max_resources_, the iterations and
a random search's candidate count follow from its rows, its folds and the classes its y holds. A search below another
meta-estimator is admitted once for every fold of it, over all of its rows, and scikit-learn's clone in a fold counts
the fold's own; the admission's schedule went with every fold. So the admission hands the RUN the search's SETTINGS, the
HALVING ASK of its settings words, after the scorer word groups (ensemble/ensemble_member.mojo `_fit_search_body` finds
it by its mark), and each fit reads its schedule from them (`_halving_resolved`):

  [HALVING_ASK, by_samples, seed, minted (the candidates the plan holds: at least as many as any fit of it runs; a
   random search's are the first of one permutation of its grid, so fewer are the first of them), random, n_candidates
   (0: 'exhaust'), min_resources' kind and number, max_resources (0: 'auto'), aggressive_elimination, factor, factor is
   an int, outputs t (0: one output, or nothing reads the classes)], then per output of a classifier's y [its class
   count, each class's number among the distinct labels of all outputs]

The admission makes the same schedule too where it knows it: a search's own fit, whose refusals come first and whose
candidates are counted by it, and a parameter resource, whose slots are its iterations (model_selection/
meta_admit_search.mojo `_search_admit`).

THE FITTED TAIL (`halving_tail`), written by the RUN into the fitted search's words after its tables:

  [HALVING_MARK, by_samples (1.0: resource='n_samples'), seed (the subsample and sampler seed word), n_samples (the
   fit's rows, `_n_samples_orig`), c (the candidates of iteration 0), iterations, n_required_iterations_,
   n_possible_iterations_, n_remaining_candidates_, max_resources_, min_resources_, min_resources_ is a float (1.0),
   factor], then per iteration [n_resources, n_candidates]; then the row count R and per row its candidate and iteration

THE ARITHMETIC of the schedule is Python's: an int factor and int resources stay exact integers (`factor ** power *
min_resources_`, `max_resources_ // factor ** k`); a float factor takes float64 operations (the power through the
product's portable pow, `identical_pow64`; floor division as Python's float `//` for the non-negative values here).
`floor(log(x, factor))` is counted by repeated multiplication (`_floor_log`): exact at every power, the same on every
vendor, no float log (model_selection/meta_halving.mojo says where scikit-learn's differs).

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
(BaseSearchCV `_format_results`: rankdata 'min' over every row), and the fitted tail, with per row its candidate and
iteration (cv_results_ `iter` / `n_resources`).

Cost: per fit the schedule (a handful of scalar steps, and for a classifier whose min_resources is 'smallest' or
'exhaust' one pass over y's codes across the host's cores, which ends when every class of a one-output y is seen); per
iteration one search RUN (the units over the host's cores), one subsample of each fold side (resource 'n_samples': one
counter permutation per side, O(rows)), one sort of the iteration's means. Nothing per row is added inside any unit. No
Python.
"""
from checks.numerics import identical_pow64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import MemberPlan, MEMBER_I32
from core.member_notices import MEMBER_NOTICE_SCORE_FAILED, MEMBER_NOTICE_WORDS
from core.arena_prog_run import MetricArenaOwner
from model_selection.msel_split_run import MselCounterRng
from model_selection.msel_split_plan_run import MselSplitRoute, msel_draw_rows
from model_selection.msel_search_run import (
    MselSearchPlan, MselSearchResult, msel_search_run, msel_search_int_folds, msel_rows_copied,
)
from core.seed_fit_words import SeedFitWords
from model_selection.msel_search_stats_run import msel_rank_scores

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: The halving ask's first word (no other tail after the scorer groups starts with a negative word: the cv tools' tail
#: starts with its keep flag 0 / 1), then its words (module note).
comptime HALVING_ASK = -4243.0
comptime _ASK_BY_SAMPLES = 1
comptime _ASK_SEED = 2
comptime _ASK_MINTED = 3
comptime _ASK_RANDOM = 4
comptime _ASK_COUNT = 5
comptime _ASK_MIN_KIND = 6
comptime _ASK_MIN = 7
comptime _ASK_MAX = 8
comptime _ASK_AGGRESSIVE = 9
comptime _ASK_FACTOR = 10
comptime _ASK_FACTOR_INT = 11
comptime _ASK_OUTPUTS = 12
#: The ask's fixed words; then per output of y its class count and one word a class.
comptime _ASK_HEAD = 13

#: What `min_resources` was given as.
comptime HALVING_MIN_INT = 0
comptime HALVING_MIN_SMALLEST = 1
comptime HALVING_MIN_EXHAUST = 2

#: The fitted tail's first word.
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


# ------------------------------------------------------------ THE SETTINGS AND THE SCHEDULE (module note)


struct HalvingSettings(Copyable, Movable):
    """One search's halving settings (model_selection/meta_halving.mojo `halving_read` at its admission,
    `_halving_resolved` at a fit) and one fit's schedule (`halving_resources`, `halving_schedule`): scikit-learn's fitted
    attributes min_resources_, max_resources_, n_required_iterations_, n_possible_iterations_, n_iterations_,
    n_resources_, n_candidates_, n_remaining_candidates_."""
    var on: Bool
    var random: Bool
    var resource: String  # (read at the admission only)
    var by_samples: Bool
    var factor: Float64
    var factor_int: Bool
    var min_kind: Int
    var min_value: Int
    var max_auto: Bool
    var max_value: Int
    var aggressive: Bool
    var n_cand_exhaust: Bool
    var n_candidates: Int
    var n_samples: Int
    var min_res: Float64
    var min_float: Bool
    var max_res: Int
    var n_required: Int
    var n_possible: Int
    var n_iterations: Int
    var n_resources: List[Int]
    var n_cands: List[Int]
    var remaining: Int

    def __init__(out self):
        self.on = False
        self.random = False
        self.resource = String("n_samples")
        self.by_samples = True
        self.factor = 3.0
        self.factor_int = True
        self.min_kind = HALVING_MIN_EXHAUST
        self.min_value = 0
        self.max_auto = True
        self.max_value = 0
        self.aggressive = False
        self.n_cand_exhaust = True
        self.n_candidates = 0
        self.n_samples = 0
        self.min_res = 0.0
        self.min_float = False
        self.max_res = 0
        self.n_required = 0
        self.n_possible = 0
        self.n_iterations = 0
        self.n_resources = List[Int]()
        self.n_cands = List[Int]()
        self.remaining = 0


def halving_resources(mut h: HalvingSettings, rows: Int, n_splits: Int, n_classes: Int) raises:
    """min_resources_ ('smallest' / 'exhaust' over n_samples: n_splits * 2, times `n_classes`, the classes a
    classifier's y holds, 1 for a regressor; over a parameter: 1), max_resources_ ('auto': the fit's `rows`) and their
    order, in the words of `_check_input_parameters`. Once per fit."""
    h.n_samples = rows
    var min_res = h.min_value
    if h.min_kind != HALVING_MIN_INT:
        min_res = n_splits * 2 * n_classes if h.by_samples else 1  # (2: magic_factor)
    var max_res = rows if h.max_auto else h.max_value
    if min_res > max_res:
        raise Error("ValueError: min_resources_=" + String(min_res) + " is greater than max_resources_="
                    + String(max_res) + ".")
    if min_res == 0:
        raise Error("ValueError: min_resources_=0: you might have passed an empty dataset X.")
    h.min_res = Float64(min_res)
    h.min_float = False
    h.max_res = max_res


def halving_first_count(h: HalvingSettings) -> Int:
    """HalvingRandomSearchCV's sampler count (`_generate_candidate_params`): n_candidates, or 'exhaust':
    max_resources_ // min_resources_ (both ints here: 'exhaust' twice is refused)."""
    if not h.n_cand_exhaust:
        return h.n_candidates
    return h.max_res // max(Int(h.min_res), 1)


def halving_most_count(h: HalvingSettings, rows: Int, n_splits: Int) -> Int:
    """The greatest `halving_first_count` of any fit on at most `rows` rows, whichever classes they hold: what the
    admission of a random search below another meta-estimator mints. Fewer rows give no more, and one class is the
    fewest. Once per such admission."""
    if not h.n_cand_exhaust:
        return h.n_candidates
    var least = h.min_value if h.min_kind == HALVING_MIN_INT else (n_splits * 2 if h.by_samples else 1)
    return max((rows if h.max_auto else h.max_value) // max(least, 1), 1)


def halving_most_iterations(h: HalvingSettings, n_candidates: Int) raises -> Int:
    """The most iterations of any fit over at most `n_candidates` candidates: n_required_iterations_, which n_iterations_
    never passes and fewer candidates never raise (at least 1). Once per such admission, for its fits' seeds."""
    return max(1 + _floor_log(Float64(n_candidates), h.factor), 1)


def _floor(q: Float64) -> Int:
    """math.floor of a finite float64."""
    var t = Int(q)
    if Float64(t) > q:
        t -= 1
    return t


def _floor_log(x: Float64, factor: Float64) raises -> Int:
    """`floor(log(x, factor))` by repeated multiplication (coordinator, 2026-12-12: no float log): the largest p with
    factor ** p <= x for factor > 1 (exact for an int factor and the whole counts here: 243 candidates, factor 3 -> 5);
    for 0 < factor < 1 the largest p with factor ** p >= x. factor 1 is CPython's ZeroDivisionError; x <= 0 its math
    domain error. The same answer on every vendor (no libm)."""
    if not (x > 0.0) or not (factor > 0.0):
        raise Error("ValueError: math domain error")
    if factor == 1.0:
        raise Error("ZeroDivisionError: float division by zero")
    var p = 0
    if factor > 1.0:
        if x < 1.0:
            # floor of a negative log: the largest p <= -1 with factor ** p <= x
            var v = 1.0
            while v > x:  # small-loop(the powers below 1: a handful)
                v /= factor
                p -= 1
            return p
        var v = factor
        while v <= x:  # small-loop(the powers: at most log2 of the candidate count)
            p += 1
            v *= factor
        return p
    # 0 < factor < 1: log(x) / log(factor) with log(factor) < 0: floor of -log(x) / |log(factor)|
    if x <= 1.0:
        var v = factor
        while v >= x:  # small-loop(the powers)
            p += 1
            v *= factor
        return p
    var v = 1.0
    while v < x:  # small-loop(the powers above 1)
        v /= factor
        p -= 1
    return p


def _power(h: HalvingSettings, k: Int) -> Float64:
    """factor ** k: an exact integer for an int factor (Python's int power; the halving counts are far below 2**53),
    else the float64 power."""
    if h.factor_int:
        var p = 1.0
        for _ in range(k):  # small-loop(the power's factors: the halving iterations)
            p *= h.factor
        return p
    return identical_pow64(h.factor, Float64(k))


def _floordiv(a: Float64, b: Float64) -> Float64:
    """Python's `a // b` of two positive numbers whose quotient is a whole float64 count: floor(a / b), corrected by
    one where the rounded quotient crosses a whole number."""
    var q = Float64(_floor(a / b))
    if q * b > a:
        q -= 1.0
    elif (q + 1.0) * b <= a:
        q += 1.0
    return q


def halving_schedule(mut h: HalvingSettings, n_candidates: Int) raises:
    """The head of `_run_search` over `n_candidates` candidates: n_required_iterations, the 'exhaust' min_resources_
    (max(min_resources_, max_resources_ // factor ** (n_required - 1)): a float for a float factor), n_possible_iterations,
    n_iterations (aggressive_elimination: n_required), then per iteration its power (aggressive: max(0, itr -
    n_required + n_possible)), n_resources = min(int(factor ** power * min_resources_), max_resources_) and its
    candidate count (iteration 0: all; then ceil(n / factor) of them, at most n: `_top_k`'s slice). Once per fit."""
    h.n_required = 1 + _floor_log(Float64(n_candidates), h.factor)
    if h.min_kind == HALVING_MIN_EXHAUST:
        var last = h.n_required - 1
        var floor_div = _floordiv(Float64(h.max_res), _power(h, last))
        if floor_div > h.min_res:  # Python's max(a, b) keeps a unless b is greater
            h.min_res = floor_div
            h.min_float = not h.factor_int
    var ratio = _floordiv(Float64(h.max_res), h.min_res)
    h.n_possible = 1 + _floor_log(ratio, h.factor)
    h.n_iterations = h.n_required if h.aggressive else min(h.n_possible, h.n_required)
    if h.n_iterations < 1:
        # a factor below 1 (allowed by the parameter's (0, inf) interval) counts the iterations negative: scikit-learn
        # then runs none and fails reading the empty results; refused here with its cause (was the RUN's "malformed")
        raise Error("ValueError: the halving schedule makes no iteration (n_iterations_=" + String(h.n_iterations)
                    + " for " + String(n_candidates) + " candidates, factor=" + String(h.factor)
                    + "): give a factor greater than 1")
    h.n_resources = List[Int](capacity=max(h.n_iterations, 1))
    h.n_cands = List[Int](capacity=max(h.n_iterations, 1))
    var count = n_candidates
    for itr in range(h.n_iterations):  # small-loop(the halving iterations)
        var power = itr
        if h.aggressive:
            power = max(0, itr - h.n_required + h.n_possible)
        var n_res = Int(_power(h, power) * h.min_res)  # int(...): truncation of a non-negative value
        h.n_resources.append(min(n_res, h.max_res))
        h.n_cands.append(count)
        var q = Float64(count) / h.factor
        var keep = Int(q)
        if Float64(keep) < q:
            keep += 1  # ceil(n_candidates / factor)
        count = min(keep, count)
    h.remaining = count


def halving_ask(h: HalvingSettings, seed: Int, minted: Int, ids: List[List[Int]], mut words: List[Float64]):
    """THE HALVING ASK of the settings words (module note), its one writer: `minted` the candidates the plan holds, `ids`
    per output of a classifier's y each class's number among the distinct labels of all outputs (empty: one output)."""
    words.append(HALVING_ASK)
    words.append(1.0 if h.by_samples else 0.0)
    words.append(Float64(seed))
    words.append(Float64(minted))
    words.append(1.0 if h.random else 0.0)
    words.append(0.0 if h.n_cand_exhaust else Float64(h.n_candidates))
    words.append(Float64(h.min_kind))
    words.append(Float64(h.min_value))
    words.append(0.0 if h.max_auto else Float64(h.max_value))
    words.append(1.0 if h.aggressive else 0.0)
    words.append(h.factor)
    words.append(1.0 if h.factor_int else 0.0)
    words.append(Float64(len(ids)))
    for j in range(len(ids)):  # small-loop(the outputs of y)
        words.append(Float64(len(ids[j])))
        for c in range(len(ids[j])):  # small-loop(one output's classes)
            words.append(Float64(ids[j][c]))


def msel_halving_ask_at(words: List[Float64], at: Int) -> Bool:
    """Whether a halving ask starts at word `at` of a search's settings words. Two reads."""
    return at >= 0 and len(words) >= at + _ASK_HEAD and words[at] == HALVING_ASK


def msel_halving_ask_length(words: List[Float64], at: Int) -> Int:
    """The words of the halving ask at `at` (its head and its outputs' lists); more than there are for a malformed one."""
    var end = at + _ASK_HEAD
    for _ in range(Int(words[at + _ASK_OUTPUTS])):  # small-loop(the outputs of y)
        if end >= len(words):
            return len(words) + 1
        end += 1 + max(Int(words[end]), 0)
    return end - at


def halving_tail(h: HalvingSettings, seed: Int, candidates: Int, mut words: List[Float64]):
    """THE FITTED TAIL's schedule (module note), its one writer."""
    words.append(HALVING_MARK)
    words.append(1.0 if h.by_samples else 0.0)
    words.append(Float64(seed))
    words.append(Float64(h.n_samples))
    words.append(Float64(candidates))
    words.append(Float64(h.n_iterations))
    words.append(Float64(h.n_required))
    words.append(Float64(h.n_possible))
    words.append(Float64(h.remaining))
    words.append(Float64(h.max_res))
    words.append(h.min_res)
    words.append(1.0 if h.min_float else 0.0)
    words.append(h.factor)
    for i in range(h.n_iterations):  # small-loop(the halving iterations)
        words.append(Float64(h.n_resources[i]))
        words.append(Float64(h.n_cands[i]))


def _codes_held(codes: Int, rows: Int, counts: List[Int]) raises -> List[List[Bool]]:
    """Per output j of the rows x len(counts) int32 codes at `codes`, whether a row holds each of its counts[j] classes,
    and, last, whether a row holds none of them (the code -1: the label -1 of an estimator that reads it as no label).
    One task a chunk of rows, over the host's cores, each with marks of its own; over one output, whose codes a search
    numbers with -1 among them, a task stops when it has seen every class."""
    var width = len(counts)
    var starts = List[Int](capacity=width + 1)
    var total = 0
    for j in range(width):  # small-loop(the outputs)
        starts.append(total)
        total += counts[j] + 1
    starts.append(total)
    var tasks = max(host_predict_task_count_work(rows, rows * width), 1)
    var chunk = host_predict_chunk(rows, tasks)
    var marks = List[UInt8](length=max(tasks * total, 1), fill=UInt8(0))
    var marks_at = Int(marks.unsafe_ptr())
    var starts_at = Int(starts.unsafe_ptr())

    def _mark(t: Int) {imm codes, imm rows, imm width, imm total, imm chunk, imm marks_at, imm starts_at}:
        # One chunk of rows per task: its own `total` marks only.
        var y = _I32P(unsafe_from_address=codes)
        var seen = _U8P(unsafe_from_address=marks_at + t * total)
        var first = _IntP(unsafe_from_address=starts_at)
        var left = total - 1 if width == 1 else -1
        for i in range(t * chunk, min((t + 1) * chunk, rows)):
            for j in range(width):  # small-loop(one row's outputs)
                var begin = first[unsafe_offset=j]
                var none = first[unsafe_offset=j + 1] - begin - 1
                var c = Int(y[unsafe_offset=i * width + j])
                var at = begin + (c if c >= 0 and c < none else none)
                if seen[unsafe_offset=at] == UInt8(0):
                    seen[unsafe_offset=at] = UInt8(1)
                    left -= 1
            if left == 0:
                return

    host_parallelize(_mark, tasks)
    var held = List[List[Bool]](capacity=width)
    for j in range(width):  # small-loop(the outputs)
        var one = List[Bool](length=counts[j] + 1, fill=False)
        for t in range(tasks):  # small-loop(the tasks' marks: at most one a core)
            for c in range(counts[j] + 1):  # small-loop(one output's classes)
                one[c] = one[c] or marks[t * total + starts[j] + c] != UInt8(0)
        held.append(one^)
    _ = len(starts)  # read through its address by the tasks
    return held^


def _fit_classes(plan: MselSearchPlan, words: List[Float64], at: Int) raises -> Int:
    """`np.unique(y).shape[0]` of this fit's y (1 for a regressor's: it multiplies nothing): the distinct labels its rows
    hold, over all outputs together. One output's are the codes it holds. Several outputs' are told apart by the ask's
    numbers of their classes; an output that lacks a class hands this fit codes of the ones it holds, without saying
    which (`k` of them), so it counts `k` where it shares no label with another output and none where every label of it
    is held by an output that lacks none; anything else is refused in words, never miscounted."""
    if plan.y_dtype != MEMBER_I32 or plan.y == 0:
        return 1
    var several = plan.y_cols > 1
    var counts: List[Int] = [plan.classes]
    if several:
        counts = plan.class_counts.copy()
    var held = _codes_held(plan.y, plan.rows, counts)
    var found = 0
    var none = False
    for j in range(len(held)):  # small-loop(the outputs)
        none = none or held[j][len(held[j]) - 1]
    if not several:
        for c in range(len(held[0])):  # small-loop(the classes, and the rows of none)
            found += 1 if held[0][c] else 0
        return max(found, 1)
    var outputs = Int(words[at + _ASK_OUTPUTS])
    if outputs != 0 and outputs != len(held):
        raise Error("member ABI: a halving search's settings words name the classes of " + String(outputs)
                    + " outputs and its y has " + String(len(held)))
    var ids = List[List[Int]](capacity=len(held))  # per output its classes' numbers (codes no label names: themselves)
    var most = 0
    var i = at + _ASK_HEAD
    for j in range(len(held)):  # small-loop(the outputs)
        var own = List[Int]()
        for c in range(Int(words[i]) if outputs != 0 else counts[j]):  # small-loop(one output's classes)
            own.append(Int(words[i + 1 + c]) if outputs != 0 else c)
            most = max(most, own[c] + 1)
        i += 1 + len(own)
        ids.append(own^)
    var seen = List[Bool](length=max(most, 1), fill=False)
    for j in range(len(held)):  # small-loop(the outputs that lack no class)
        for c in range(counts[j] if len(ids[j]) == counts[j] else 0):  # small-loop(one output's classes)
            if held[j][c]:
                seen[ids[j][c]] = True
    for j in range(len(held)):  # small-loop(the outputs that lack one)
        if len(ids[j]) == counts[j]:
            continue
        var shared = False
        var inside = True
        for c in range(len(ids[j])):  # small-loop(its classes)
            inside = inside and seen[ids[j][c]]
            for o in range(len(ids)):  # small-loop(the other outputs)
                for q in range(len(ids[o]) if o != j else 0):  # small-loop(one output's classes)
                    shared = shared or ids[o][q] == ids[j][c]
        if inside:
            continue
        if shared:
            raise Error("NotImplementedError: mojolearn: a halving search over several outputs was fitted, by another "
                        + "meta-estimator, on rows where an output that shares labels with another lacks some: its "
                        + "min_resources 'smallest' and 'exhaust' count y's distinct labels; give min_resources a number")
        found += counts[j]
    for c in range(len(seen)):  # small-loop(the distinct labels)
        found += 1 if seen[c] else 0
    return max(found + (1 if none else 0), 1)


def _halving_resolved(plan: MselSearchPlan, words: List[Float64], at: Int, mut candidates: Int) raises -> HalvingSettings:
    """THE SCHEDULE OF THIS FIT (module note): the ask at `words[at]` over `plan`'s rows, its folds (the given ones, else
    the int cv's: `get_n_splits`) and its y; `candidates` those of iteration 0. Refused in scikit-learn's words, before
    an int cv is split, as `_check_input_parameters` refuses. Once per fit."""
    var h = HalvingSettings()
    h.on = True
    h.by_samples = words[at + _ASK_BY_SAMPLES] != 0.0
    h.random = words[at + _ASK_RANDOM] != 0.0
    h.n_candidates = Int(words[at + _ASK_COUNT])
    h.n_cand_exhaust = h.n_candidates == 0
    h.min_kind = Int(words[at + _ASK_MIN_KIND])
    h.min_value = Int(words[at + _ASK_MIN])
    h.max_value = Int(words[at + _ASK_MAX])
    h.max_auto = h.max_value == 0
    h.aggressive = words[at + _ASK_AGGRESSIVE] != 0.0
    h.factor = words[at + _ASK_FACTOR]
    h.factor_int = words[at + _ASK_FACTOR_INT] != 0.0
    var classes = 1
    if h.by_samples and h.min_kind != HALVING_MIN_INT:
        classes = _fit_classes(plan, words, at)
    halving_resources(h, plan.rows, len(plan.fold_test_at) if len(plan.fold_test_at) > 0 else plan.n_splits, classes)
    candidates = Int(words[at + _ASK_MINTED])
    if h.random:
        candidates = min(candidates, halving_first_count(h))
    halving_schedule(h, candidates)
    return h^


# ------------------------------------------------------------ THE FITTED TAIL'S READERS


def msel_halving_at(words: List[Float64], at: Int) -> Bool:
    """Whether a fitted halving tail starts at word `at` of a search's fitted words. Two reads."""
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
        out.append(side[Int(rows[unsafe_offset=i])])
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
    var all_told = plan.told.copy()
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
            base_train.append(msel_rows_copied(plan.fold_train_at[f], plan.fold_train_n[f]))
            base_test.append(msel_rows_copied(plan.fold_test_at[f], plan.fold_test_n[f]))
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
        if len(all_told) > 0:  # (`MselSearchPlan.told`, one mark a slot)
            plan.told = List[UInt8](capacity=len(survivors))
            for s in range(len(survivors)):  # driver-loop: over the iteration's candidates
                plan.told.append(all_told[offset + survivors[s]])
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
        if plan.kept_at != 0 and _IntP(unsafe_from_address=plan.kept_at)[unsafe_offset=0] != 0:
            plan.pin = 0
        if plan.y_kept_at != 0 and _IntP(unsafe_from_address=plan.y_kept_at)[unsafe_offset=0] != 0:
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
