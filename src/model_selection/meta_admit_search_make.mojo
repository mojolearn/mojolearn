# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEARCH KIND'S CONSTRUCTION ADMISSION (moved unchanged from model_selection/meta_admit_search.mojo, lane w696a,
2026-12-22): `meta_admit_search(e, keys, values, nested)`, the plan a GridSearchCV / RandomizedSearchCV made by name
holds, and the named-value readers it shares with the search's fit admission (`_at`, `_value`, `_exact_int`,
`_estimator_words`).

WHY A LEAF. RFECV's construction carrier (model_selection/meta_admit_select.mojo `_construction_carrier`, lane w696)
is this admission itself, and the search's FIT admission (model_selection/meta_admit_search.mojo `_meta_candidate`)
admits an RFE candidate through model_selection/meta_admit_select.mojo `meta_admit_select`: with the construction in
meta_admit_search.mojo the two modules imported each other, a module cycle AGENTS.md part 6 and core/member_late_entry.mojo
record as a compiler hang without a message. This module imports neither of them (nor anything that does: the floor's
words and types, ensemble/meta_admit.mojo, ensemble/ensemble_member.mojo and the split family's spec readers, all of
which meta_admit_select.mojo already reached), so both import it and the cycle is gone. meta_admit_search.mojo imports
these names back (its importers keep `from model_selection.meta_admit_search import meta_admit_search`). Nothing else
changed: the same body, the same words, once per construction."""
from core.abi.abi_core import MemberPlan
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT  # audit w1090g: the base's hand-off bits of a fit
# whose places are the search's own words here
from core.abi.abi_chain import MEMBER_CHAIN_WORDS
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES
from model_selection.msel_search_run import SEARCH_Y_THERE, SEARCH_W_THERE
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR,
)
from core.member_schema_text import schema_text_repr
from core.msel_scorer_words import MselScorerOptions, msel_scorer_group_words
from ensemble.meta_admit import (
    MetaNested, meta_nested_of_handle, meta_admit_cap, meta_admit_plan, meta_admit_handle, meta_admit_release,
)
from ensemble.ensemble_member import META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR, meta_plan_refuse, meta_plan_split
from model_selection.msel_split_spec_run import MselSplitSpec, MSEL_SPEC_NONE
from model_selection.split_member import split_spec_of_handle


# ------------------------------------------------------------ named values


def _at(keys: List[String], name: String) -> Int:
    """The index of the named value `name` (-1: not given). A scan of the handful of named values."""
    for i in range(len(keys)):  # small-loop(the search's named values)
        if keys[i] == name:
            return i
    return -1


def _value(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], name: String) -> SchemaValue:
    """The value of parameter `name`: the given one, else the schema's default (Python's signature default)."""
    var i = _at(keys, name)
    if i >= 0:
        return values[i].copy()
    for j in range(len(e.params)):  # small-loop(the search's parameters)
        if e.params[j].name == name:
            return e.params[j].default_value.copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _exact_int(v: SchemaValue) -> Bool:
    """An exact int (Python's `type(v) is int`; a bool is not)."""
    return v.kind == SCHEMA_VALUE_INT


def _estimator_words(name: String, value: SchemaValue) -> String:
    """The search's parameter validation of a missing estimator (`_search_base_refusal` :5540-5543; scikit-learn's
    InvalidParameterError words, HasMethods('fit'))."""
    return ("ValueError: The 'estimator' parameter of " + name + " must be an object implementing 'fit'. Got "
        + schema_text_repr(value) + " instead.")


# ------------------------------------------------------------ THE CONSTRUCTION PLAN


def meta_admit_search(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                      mut nested: List[MetaNested]) raises -> MemberPlan:
    """THE CONSTRUCTION PLAN (model_selection/meta_admit_search.mojo's module note): the base estimator's handle cloned
    (refused in core/meta_admit.mojo's words: another library's state, a state not made by name, fit- or call-stage
    options, lent arrays), appended to `nested` (the C owner keeps its fit-stage checks: core/member_host_door.mojo
    `member_host_nested_fit`; the fit admission switches them off, `_nested_checks_off`, and checks each CANDIDATE's
    own), and a plan of ONE candidate (the base) with the serving head words (`_admit_search_serving` :4074-4079:
    scoring None, refit True, cv 5): NEW checks it and holds it until the first fit replaces it. `estimator=None`
    (Python takes it and its fit refuses it) makes a plan whose FIT raises the search's parameter validation words. A
    SEARCH base (a search over a search, the cross-validation tools' carrier over a search) is taken and admitted
    again at each fit (`_search_admit`, `meta_search_fresh_plan`; lane w22-meta, was refused as RESULT SHARED NEEDS
    1). Once per construction."""
    var base_value = _value(e, keys, values, "estimator")
    var n_jobs = _value(e, keys, values, "n_jobs")
    var cap = meta_admit_cap(Int(n_jobs.integer) if _exact_int(n_jobs) else -1)
    var head: List[Float64] = [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0]
    var sels = List[Int32]()
    msel_scorer_group_words(head, 0, -1, MselScorerOptions(), sels)
    if base_value.kind != SCHEMA_VALUE_ESTIMATOR:
        # estimator=None (or a value the reader let through): the plan of no member whose FIT raises the search's
        # parameter validation (THE DOOR'S REFUSAL, core/ensemble_member.mojo `meta_plan_refuse`, as
        # `_refuse_first` makes it); `meta_search_renew` raises the same words first at a C fit
        var none = List[MetaNested]()
        var refused = meta_admit_plan(META_SEARCH_REGRESSOR, 0.0, 5, cap, False, none, List[Float64](), List[Int](),
                                      head^, List[List[Int32]](), List[List[Int32]]())
        try:
            meta_plan_refuse(meta_admit_handle(refused), _estimator_words(e.name, base_value), False)
        except error:
            meta_admit_release(refused)
            raise error^
        return refused^
    # lane w22-meta: a search base is renewed (`search_ok`). Lane w978: a base that carries a search is taken too
    # (`carrier_ok`; was refused "a meta-estimator over a search is not taken as a nested estimator here", so
    # cross_val_score of a Voting, a Stacking, a Bagging or a Pipeline over a search never ran): each fit of this
    # search admits the searches below its candidates again (model_selection/meta_admit_search.mojo
    # `_candidate_renewed`). An RFE or a MultiOutputClassifier over a search stays refused there, in words
    var base = meta_nested_of_handle(Int(base_value.integer), 0, True, True)
    var classifier = base.kind_classifier() if base.plan.family == MEMBER_FAMILY_ENSEMBLE else base.classifier()
    var kind = META_SEARCH_CLASSIFIER if classifier else META_SEARCH_REGRESSOR
    var one = List[MetaNested]()
    one.append(base.copy())
    # (audit w1090g) the base's two hand-off bits of a fit, as every fit's admission writes them for its candidates
    # (model_selection/msel_search_run.mojo `msel_candidate_mask`): the search answers whether its fit may be lent y
    # from them BEFORE its first fit too, which is when a session asks (ensemble/ensemble_member.mojo `_search_y_lent`).
    # The kind's own bits beside them are left as the construction always kept them, but those that stand where the search's
    # own three do (2^60 to 2^62: a chain's words, and an int32 slot's, read by `_search_slot_bit` as a precomputed
    # matrix). One mask and two tests, once per construction
    var said = one[0].mask & ~(MEMBER_CHAIN_WORDS | MEMBER_DEVICE_DST_CODES)
    if (said & MEMBER_DEVICE_Y_FIT) != 0:
        said |= SEARCH_Y_THERE
    if (said & MEMBER_DEVICE_W_FIT) != 0:
        said |= SEARCH_W_THERE
    one[0].mask = said
    var plan = meta_admit_plan(kind, 0.0, 5, cap, False, one, List[Float64](), List[Int](), head^,
                               List[List[Int32]](), List[List[Int32]]())
    # the clone's owned entries now belong to the plan's entry (`meta_admit_plan` adopted them); the caller's list
    # keeps the clone for its fit-stage record only (its cv splitter's spec is the entry's too)
    base.owned = List[Int]()
    base.cv_spec = 0
    # THE SPLITTER CV READ AT CONSTRUCTION (lane sfix-meta, smoke p3search:321-329): a cv given as a SPLIT state
    # handle is read once here into the plan entry (NEW copies it into the state), so a fit after the caller freed
    # the handle (spec 3.3: the caller may free a nested handle at once) uses this spec, as a Stacking's /
    # CalibratedClassifierCV's construction spec stays (core/meta_admit_vote.mojo `meta_vote_renew`); while the handle
    # lives each fit reads it again (`meta_search_renew`). The fit, not the construction, refuses a handle that is no
    # splitter (the Python search reads its cv at fit): a refusal here is left for the fit to raise in its words.
    var cv = _value(e, keys, values, "cv")
    if cv.kind == SCHEMA_VALUE_ESTIMATOR:
        var spec = MselSplitSpec()
        try:
            spec = split_spec_of_handle(Int(cv.integer))
        except:
            spec = MselSplitSpec()
        if spec.kind != MSEL_SPEC_NONE:
            try:
                meta_plan_split(meta_admit_handle(plan), spec)
            except error:
                meta_admit_release(plan)
                raise error^
    nested.append(base^)
    return plan^
