# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HALVING SEARCHES' PARAMETERS (lane w28-compose, 2026-12-12): HalvingGridSearchCV and HalvingRandomSearchCV read
at a fit's admission as scikit-learn 1.9.1 reads them (sklearn/model_selection/_search_successive_halving.py): the
validation of their own parameters (`_parameter_constraints`, in `get_params`' alphabetical order) and the refusals of
`_check_input_parameters` that no row, fold or label decides (`halving_checks`).

THE SCHEDULE (min_resources_, max_resources_, n_required / n_possible iterations, each iteration's n_resources and
candidate count) follows from the rows, folds and classes of the FIT, so it is the RUN's (model_selection/
msel_halving_run.mojo `halving_resources`, `halving_schedule`; lane w983 moved it there). The admission calls the same
functions where it needs the numbers first: a search's own fit (its refusals, the sampler's count) and a parameter
resource, whose slots are its iterations. n_required_iterations_ (and n_possible_iterations_) at an exact power can be
one more than scikit-learn's, whose CPython log(243, 3) is 4.999999999999999: 243 candidates at factor 3 need 6
iterations here and 5 there (log(1000, 10) likewise). The user docs say so (core/schema/ensemble_search.json, both
halving searches' attribute docs).

Called by model_selection/meta_admit_search.mojo `_search_admit` (its fit-time admission), once per fit. No state, no
Python. Serial by nature: a handful of scalar steps per fit.
"""
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)
from core.member_schema_text import schema_text_repr
from model_selection.msel_halving_run import (
    HalvingSettings, HALVING_MIN_INT, HALVING_MIN_SMALLEST, HALVING_MIN_EXHAUST,
)


def halving_serves(name: String) -> Bool:
    """HalvingGridSearchCV or HalvingRandomSearchCV (the search kinds' schema rows of those names). Two compares."""
    return name == "HalvingGridSearchCV" or name == "HalvingRandomSearchCV"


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


def halving_checks(h: HalvingSettings, resource_known: Bool, base_name: String, constant_folds: Bool) raises:
    """The refusals of `_check_input_parameters` that hold for every fit alike: the cv must give the same folds at every
    split (a shuffled splitter with random_state=None does not), a parameter resource must be one of the base's,
    'exhaust' twice is refused, and max_resources='auto' counts rows only. Once per admission."""
    if not constant_folds:
        raise Error("ValueError: The cv parameter must yield consistent folds across calls to split(). Set its "
                    + "random_state to an int, or set shuffle=False.")
    if not h.by_samples and not resource_known:
        raise Error("ValueError: Cannot use resource=" + h.resource + " which is not supported by estimator "
                    + base_name)
    if h.random and h.min_kind == HALVING_MIN_EXHAUST and h.n_cand_exhaust:
        raise Error("ValueError: n_candidates and min_resources cannot be both set to 'exhaust'.")
    if h.max_auto and not h.by_samples:
        raise Error("ValueError: resource can only be 'n_samples' when max_resources='auto'")
