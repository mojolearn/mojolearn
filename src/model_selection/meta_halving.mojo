# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HALVING SEARCHES' SETTINGS AND SCHEDULE (lane w28-compose, 2026-12-12): HalvingGridSearchCV and
HalvingRandomSearchCV read at fit as scikit-learn 1.7 reads them (sklearn/model_selection/
_search_successive_halving.py): the parameter validation of their own parameters (`_parameter_constraints`, in
`get_params`' alphabetical order), `_check_input_parameters` (min_resources_ / max_resources_ and their refusals) and
the head of `_run_search` (n_required / n_possible iterations, the 'exhaust' min_resources_, n_iterations, each
iteration's n_resources and candidate count). The schedule depends on the candidate count, factor, the resources, the
rows, the folds and the class count only, so the admission decides it whole before any fit and hands it to the RUN as
the halving tail of the settings words (model_selection/msel_halving_run.mojo module note, `halving_tail`).

THE ARITHMETIC is Python's: an int factor and int resources stay exact integers (`factor ** power * min_resources_`,
`max_resources_ // factor ** k`); a float factor takes float64 operations (the power through the product's portable
pow, `identical_pow64`; floor division as Python's float `//` for the non-negative values here). `floor(log(x, factor))`
is counted by repeated multiplication (`_floor_log`; coordinator's decision 2026-12-12): exact at every power (243
candidates, factor 3: 5), the same on every vendor, no float log. So n_required_iterations_ (and n_possible_iterations_)
at an exact power can be one more than scikit-learn's, whose CPython log(243, 3) is 4.999999999999999: 243 candidates
at factor 3 need 6 iterations here and 5 there (log(1000, 10) likewise). The user docs say so (core/schema/
ensemble_search.json, both halving searches' attribute docs).

Called by model_selection/meta_admit_search.mojo `_search_admit` (its fit-time admission), once per fit. No state, no
Python. Serial by nature: a handful of scalar steps per fit.
"""
from checks.numerics import identical_pow64
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)
from core.member_schema_text import schema_text_repr
from model_selection.msel_halving_run import HALVING_MARK

comptime HALVING_MIN_INT = 0
comptime HALVING_MIN_SMALLEST = 1
comptime HALVING_MIN_EXHAUST = 2


def halving_serves(name: String) -> Bool:
    """HalvingGridSearchCV or HalvingRandomSearchCV (the search kinds' schema rows of those names). Two compares."""
    return name == "HalvingGridSearchCV" or name == "HalvingRandomSearchCV"


struct HalvingSettings(Copyable, Movable):
    """One fit's halving settings (read by `halving_read`) and its schedule (`halving_resources`, `halving_schedule`):
    scikit-learn's fitted attributes min_resources_, max_resources_, n_required_iterations_, n_possible_iterations_,
    n_iterations_, n_resources_, n_candidates_, n_remaining_candidates_."""
    var on: Bool
    var random: Bool
    var resource: String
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


def _must(cls: String, name: String, must: String, value: SchemaValue) -> String:
    """scikit-learn's InvalidParameterError words (`validate_parameter_constraints`)."""
    return ("ValueError: The '" + name + "' parameter of " + cls + " must be " + must + ". Got "
            + schema_text_repr(value) + " instead.")


def _whole(v: SchemaValue) -> Bool:
    """An Integral value (Python's int; a bool is one)."""
    return v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL


def halving_read(cls: String, aggressive: SchemaValue, factor: SchemaValue, max_resources: SchemaValue,
                 min_resources: SchemaValue, n_candidates: SchemaValue, random_state: SchemaValue,
                 resource: SchemaValue) raises -> HalvingSettings:
    """The halving parameters' validation (`_parameter_constraints` of BaseSuccessiveHalving and
    HalvingRandomSearchCV, checked in `get_params`' alphabetical order) and their values. `n_candidates` is read for
    HalvingRandomSearchCV only. Once per fit."""
    var h = HalvingSettings()
    h.on = True
    h.random = cls == "HalvingRandomSearchCV"
    if aggressive.kind != SCHEMA_VALUE_BOOL:
        raise Error(_must(cls, "aggressive_elimination", "an instance of 'bool' or an instance of 'numpy.bool'",
                          aggressive))
    h.aggressive = aggressive.integer != 0
    var factor_number = factor.number if factor.kind == SCHEMA_VALUE_FLOAT else Float64(Int(factor.integer))
    if not (_whole(factor) or factor.kind == SCHEMA_VALUE_FLOAT) or not (factor_number > 0.0):
        raise Error(_must(cls, "factor", "a float in the range (0, inf)", factor))
    h.factor = factor_number
    h.factor_int = _whole(factor)
    if max_resources.kind == SCHEMA_VALUE_TEXT and max_resources.text == "auto":
        h.max_auto = True
    elif _whole(max_resources) and max_resources.integer > 0:
        h.max_auto = False
        h.max_value = Int(max_resources.integer)
    else:
        raise Error(_must(cls, "max_resources", "an int in the range (0, inf) or a str among {'auto'}", max_resources))
    if min_resources.kind == SCHEMA_VALUE_TEXT and min_resources.text == "exhaust":
        h.min_kind = HALVING_MIN_EXHAUST
    elif min_resources.kind == SCHEMA_VALUE_TEXT and min_resources.text == "smallest":
        h.min_kind = HALVING_MIN_SMALLEST
    elif _whole(min_resources) and min_resources.integer > 0:
        h.min_kind = HALVING_MIN_INT
        h.min_value = Int(min_resources.integer)
    else:
        raise Error(_must(cls, "min_resources", "an int in the range (0, inf) or a str among {'exhaust', 'smallest'}",
                          min_resources))
    if h.random:
        if n_candidates.kind == SCHEMA_VALUE_TEXT and n_candidates.text == "exhaust":
            h.n_cand_exhaust = True
        elif _whole(n_candidates) and n_candidates.integer > 0:
            h.n_cand_exhaust = False
            h.n_candidates = Int(n_candidates.integer)
        else:
            raise Error(_must(cls, "n_candidates", "an int in the range (0, inf) or a str among {'exhaust'}",
                              n_candidates))
    if not (random_state.kind == SCHEMA_VALUE_NONE
            or (_whole(random_state) and random_state.integer >= 0 and random_state.integer <= 4294967295)):
        raise Error(_must(cls, "random_state", "an int in the range [0, 4294967295], an instance of "
                          + "'numpy.random.mtrand.RandomState' or None", random_state))
    if resource.kind != SCHEMA_VALUE_TEXT or len(resource.texts) > 0:
        raise Error(_must(cls, "resource", "an instance of 'str'", resource))
    h.resource = resource.text.copy()
    h.by_samples = h.resource == "n_samples"
    return h^


def halving_scoring_words(cls: String, scoring: SchemaValue) -> String:
    """A halving search's `scoring` constraint (StrOptions(get_scorer_names()), a callable or None): a multi-metric
    scoring (several names, a list, a dict) is refused in its parameter validation words."""
    return _must(cls, "scoring", "a str among the scorer names of sklearn.metrics.get_scorer_names(), a callable or None",
                 scoring)


def halving_resources(mut h: HalvingSettings, rows: Int, n_splits: Int, n_classes: Int, classifier: Bool,
                      resource_known: Bool, base_name: String, constant_folds: Bool) raises:
    """`_check_input_parameters`: the cv must give the same folds at every split (a shuffled splitter with
    random_state=None does not), a parameter resource must be one of the base's, 'exhaust' twice is refused, then
    min_resources_ ('smallest' / 'exhaust' over n_samples: n_splits * 2, times the class count for a classifier; over a
    parameter: 1), max_resources_ ('auto': the rows; only over n_samples) and their order. Once per fit."""
    h.n_samples = rows
    if not constant_folds:
        raise Error("ValueError: The cv parameter must yield consistent folds across calls to split(). Set its "
                    + "random_state to an int, or set shuffle=False.")
    if not h.by_samples and not resource_known:
        raise Error("ValueError: Cannot use resource=" + h.resource + " which is not supported by estimator "
                    + base_name)
    if h.random and h.min_kind == HALVING_MIN_EXHAUST and h.n_cand_exhaust:
        raise Error("ValueError: n_candidates and min_resources cannot be both set to 'exhaust'.")
    var min_res = h.min_value
    if h.min_kind != HALVING_MIN_INT:
        if h.by_samples:
            min_res = n_splits * 2  # magic_factor
            if classifier:
                min_res *= n_classes
        else:
            min_res = 1
    var max_res = h.max_value
    if h.max_auto:
        if not h.by_samples:
            raise Error("ValueError: resource can only be 'n_samples' when max_resources='auto'")
        max_res = rows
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


def halving_tail(h: HalvingSettings, seed: Int, candidates: Int, mut words: List[Float64]):
    """The halving tail of the settings words (model_selection/msel_halving_run.mojo module note)."""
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
