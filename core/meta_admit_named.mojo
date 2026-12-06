# SPDX-License-Identifier: Apache-2.0
"""THE META KINDS' ADMISSION, BY NAME (lane P3-W1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.5, lane E0's wiring
W-3): the one place the C library asks a META kind's admission for the plan of a meta-estimator made by name
(capi/mojolearn_core_capi.mojo `mojolearn_estimator_new_with_handles`, after the reader checked its construct stage
and resolved its nested estimator handles into `SchemaValue.nested`).

THE CONTRACT EACH E1 KIND LANE WRITES (core/meta_admit_<x>.mojo, its own file):

    def meta_admit_<x>_serves(e: SchemaEstimator) -> Bool
        whether its admission serves schema estimator `e` (by `e.kind`, the ENSEMBLE kinds of
        core/ensemble_member.mojo); one compare, no state
    def meta_admit_<x>(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                       mut nested: List[MetaNested]) raises -> MemberPlan
        the admitted plan: each nested handle cloned (core/meta_admit.mojo `meta_nested_of_handle`, or
        `meta_nested_of_plan` for a schema default), tested (`meta_nested_serves`, refused in the Python class's
        words), the kind's settings words, then `meta_admit_plan(...)`'s plan (six NEW words in `plan.params`). Every
        clone it used is appended to `nested` (the C owner keeps each one's fit-stage checks:
        core/member_host_door.mojo `member_host_nested_fit`). A refusal before `meta_admit_plan` releases the clones it
        made (`meta_nested_release`); `meta_admit_plan` releases them itself when it raises.

and the wiring lane (W1 for wave 1, W2 for wave 2) adds one import line and two dispatch lines below per lane. The
caller (the C library) then makes the state with core/member_host_door.mojo `member_host_new_admitted` (NEW reads the
six words, the record keeps them), keeps each nested estimator's fit-stage checks in its record, and releases the plan
store entry (`meta_admit_release`) when anything after the admission refuses, and when the state is freed.

A META estimator no kind lane serves yet is refused here in words (never a second path). SECOND BINARY: compiled into
the C library only (core/meta_admit.mojo reads the C state table); no state of its own. Cost: once per META
construction (a handful of compares); nothing per call, fit or row. Serial by nature.
"""
from core.member_abi import MemberPlan
from core.member_schema_types import SchemaValue, SchemaEstimator
from core.meta_admit import MetaNested
# ---- the E1 kind lanes' imports (W1 / W2 add one line per core/meta_admit_<x>.mojo; wave 1 wired by lane p3-e0b,
#      the owner of this file, from the four lanes' WIRING LINES)
from core.meta_admit_vote import meta_admit_vote_serves, meta_admit_vote
from core.meta_admit_boost import meta_admit_boost_serves, meta_admit_boost
from core.meta_admit_search import meta_admit_search_serves, meta_admit_search
from core.meta_admit_select import meta_admit_select_serves, meta_admit_select

#: The META classes the kind lanes wired here serve, for the refusal's words (W1 / W2 keep it current).
comptime META_ADMIT_SERVED = ("VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor, "
    + "OneVsRestClassifier, CalibratedClassifierCV, MultiOutputClassifier, MultiOutputRegressor, BaggingClassifier, "
    + "BaggingRegressor, AdaBoostClassifier, AdaBoostRegressor, GridSearchCV, RandomizedSearchCV, RFE, "
    + "IterativeImputer")


def meta_admit_named(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                     mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of META schema estimator `e` from its checked named values (module note), or its refusal in
    words when no kind lane serves it. Once per META construction."""
    # ---- the E1 kind lanes' dispatch (W1 wires wave 1's, W2 wave 2's: two lines per core/meta_admit_<x>.mojo)
    #     if meta_admit_<x>_serves(e):
    #         return meta_admit_<x>(e, keys, values, nested)
    if meta_admit_vote_serves(e):
        return meta_admit_vote(e, keys, values, nested)
    if meta_admit_boost_serves(e):
        return meta_admit_boost(e, keys, values, nested)
    if meta_admit_search_serves(e):
        return meta_admit_search(e, keys, values, nested)
    if meta_admit_select_serves(e):
        return meta_admit_select(e, keys, values, nested)
    raise Error("NotImplementedError: mojolearn core C API: " + e.name + " is a meta-estimator whose admission the C "
        + "path does not serve yet (its kind's core/meta_admit_<kind>.mojo, lanes E1a-E1d; served: "
        + META_ADMIT_SERVED + ")")
