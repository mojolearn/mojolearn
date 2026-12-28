# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META ADMISSION OF LANE E1a, BY NAME (pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 3, 7.1 row E1a):
VotingClassifier / VotingRegressor (kinds 0 / 1), StackingClassifier / StackingRegressor (2 / 3), OneVsRestClassifier
(4), CalibratedClassifierCV (5), MultiOutputClassifier / MultiOutputRegressor (12 / 13) made by the C library from
their checked named values (core/meta_admit_named.mojo calls `meta_admit_vote` when `meta_admit_vote_serves`), with
every nested estimator given as a STATE HANDLE of this library and cloned here (core/meta_admit.mojo, lane E0). No
Python: what the Python admission (bindings/member_ensemble_boundary_door.mojo `_admit_one` :811, `_admit_unit`
:2044, `_admit_multi` :6703, `_admit_multi_outputs` :6624, `_finish` :1081) reads from Python objects is read here
from the schema's finals (core/schema/ensemble_vote.json) and the nested clones, in its order and with its words, and
the plan the member decodes is the same: the six NEW words of `meta_admit_plan`, the nested plans and masks in member
order (a stack's final estimator last), a vote's weights, a stack's kinds, a unit kind's settings words
(core/ensemble_member.mojo META_OVR_*, META_CAL_*, META_MULTI_WORDS). ONE BODY: the member's FIT, predict and score
are core/ensemble_member.mojo's, the same entries the Python admission's states run.

THE DOOR'S REFUSAL, IN ITS ORDER. The meta door checks its constructor values when it FITS (scikit-learn's
convention), so this admission never refuses a value the Python constructor takes:
  * the values' own checks (voting, verbose, n_jobs, stack_method, cv, method, ensemble, the kinds of the nested
    values) are the schema's fit-stage checks, run by the C fit before the member's FIT, in the door's order
    (core/member_host_door.mojo `_fit_steps`); here a value they will refuse reads as its default;
  * what the door refuses after those checks, of the list or of a nested value (an empty list, repeated names,
    every entry 'drop', 'passthrough' where an estimator is taken, a value that is not an estimator), and a nested
    estimator the meta member does not serve, make a plan whose FIT raises the words first
    (core/ensemble_member.mojo `meta_plan_refuse(handle, words, False)`, the Python admission's `_refuse_first`
    :955), the clones made so far released;
  * a VotingClassifier's / VotingRegressor's weights the door refuses: raised by the FIT after the nested fits
    (`meta_plan_refuse(..., True)`, the Python admission's `late` :950).
Refused HERE, at construction, in the C library's words: a device of another column (core/member_route_rule.mojo,
as `member_host_new_named` refuses it), and a nested handle that is 0, freed, made up, of another library, not made
by name, or carries fit- / call-stage options or lent arrays (core/meta_admit.mojo `meta_nested_of_handle`).

THE PYTHON FALLBACK LIST (spec 3.2 item 4) for these kinds, read from the Python admission (each place it answers
False and its caller keeps the meta door's own path), and what the C admission does with each:
  1. a nested estimator `_admit_nested` does not serve (:410-492: its class type or kind against the meta's
     classifier word, a capability the kind lacks, a fit-only admission's target-free rule) -> refused in words at
     FIT (`_unserved`, c_pending: the door's own path has no C form);
  2. the x_trees image not connected (`_trees_key` :502) -> none: the C library compiles its route row in;
  3. a nested META estimator that answered False -> none: a nested META state handle was itself admitted at its own
     construction, so it is served or was refused there;
  4. a Stacking / Calibrated cv that is one of OUR splitters (`_split_cv` :1039, served by the Python admission as
     typed words) -> SERVED (lane p3-e0b): the SPLIT state's spec (lane N-SPLIT `split_spec_of_handle`) in the plan
     entry, read again at each fit while its handle lives (`meta_vote_renew`); a user's index list (`_user_folds`
     :1128) comes through mojolearn_estimator_folds after the construction -> SERVED by the fit-time admission
     (`meta_vote_renew` -> core/ensemble_member.mojo `meta_state_folds`);
  5. a CalibratedClassifierCV over LabelPropagation / LabelSpreading whose fit labels hold -1 (`_admit_cal_base`
     :373) -> SERVED by the fit-time admission, over a SelfTrainingClassifier too (`meta_calibrated_semi`);
  6. a MultiOutputRegressor over a plain Ridge on a build with the one-program ridge (`_admit_multi` :6737-6753 and
     the public fit's `_ridge_multi_entry`, bindings/trees_public_meta_door.mojo:3035) -> SERVED by the units route, one
     Ridge an output, as every other base and every other build (lane w983: a fast GPU library refused it);
  7. a MultiOutputClassifier whose base is a META estimator (`_admit_outputs` :751: one admission per output over its
     labels) -> SERVED (lanes w971, w973, w974; the construction's refusal went in lane w978): what an output's
     labels decide is read by the fit-time admission (ensemble/meta_admit_named.mojo `_outputs_frozen`,
     `_outputs_renew`, `_outputs_planned`); MultiOutputClassifier over a leaf is SERVED (lane p3-e0b):
     each output's labels encoded by the fit-time admission (`meta_vote_renew`), the host door's per-output decode,
     score and classes_ (RESULT p3-e0b SHARED NEEDS);
  8. a nested classifier whose class_weight is a dict (`_admit_nested` :476-481, `member_cw_fill` over the labels the
     META's fit hands it; served by the Python admission) -> SERVED for the kinds that fit it on CODES (lane
     nested-meta P3 b: Voting, Stacking's bases and final estimator, OneVsRest's 0 / 1 units: its table over each
     unit's codes, core/member_plan_cw.mojo `member_plan_cw_table`); CalibratedClassifierCV (y as given) and
     MultiOutputClassifier (each output's labels) -> SERVED too (nested-meta AUDIT H: the dict re-keyed by class code
     over each fit's labels at the fit-time admission, `_nested_cw_renew`; a lacking calibration fold reads it over
     the classes it holds); None is served, and 'balanced' where the nested kind packs it into its NEW words (they travel in the
     clone); a kind that packs 'balanced' as a FIT OPTION word (lane M-TREES: the forests' and extra-trees'
     FM_OPTION_CLASS_WEIGHT) is now carried to the nested fits by the member set (audit doors-meta G:
     ensemble/meta_admit.mojo `meta_nested_carry`; was refused as META_NESTED_OPTIONS, fallback table row 8b); a
     dict that packs that word is refused there (META_NESTED_CW_DICT).
PREFIT (lane w931): StackingClassifier / StackingRegressor cv='prefit' (scikit-learn 1.9.1's spelling) is the settings
word META_STACK_PREFIT, and a CalibratedClassifierCV over a FrozenEstimator its base's own kind (scikit-learn 1.8 removed
CalibratedClassifierCV's cv='prefit', which stays the schema's TypeError); the state adopts the fitted estimators after
its construction (ensemble/meta_admit.mojo PREFIT).

SECOND BINARY: compiled into the C library only (it reads the C state table through core/meta_admit.mojo); no state
of its own. Cost (AGENTS.md "Care"): everything here runs ONCE PER META CONSTRUCTION: one reading of the named values
(`schema_given`) and one staged packing (`schema_words_staged_on`), one clone per nested estimator (core/meta_admit.mojo
costs), a few compares per nested estimator (its class's methods, once); nothing per call, per fit or per row. Serial
by nature: the nested estimators of one META are a handful and each step is a metadata call.
"""
from core.member_abi import (
    MemberPlan, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION, MEMBER_CAN_CLASSIFIER,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, member_route_device_refusal
from core.member_route_resolve import member_route, member_route_words
from core.member_schema import schema_given, SchemaGiven, schema_words_staged_on, SchemaPacked, schema_cond_holds
from core.member_schema import schema_find, schema_type_name
from core.member_schema import _truthy  # the reader's truth of a value (flatten_transform)
from core.member_schema_cache import schema_estimator_ref
from core.member_host_door import member_host_aux_admit  # lane nested-meta P3 a3: a default's lent array words
from core.member_host_door import member_host_cw_codes_spec  # nested-meta AUDIT H: a dict over a fit's labels
from core.member_schema_types import (
    SchemaEstimator, SchemaParam, SchemaValue, SCHEMA_VALUE_INT,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH, SCHEMA_ESTIMATOR_CLASSIFIER,
    SCHEMA_ESTIMATOR_REGRESSOR,
)
from ensemble.meta_admit import (
    MetaNested, meta_nested_of_handle, meta_nested_of_plan, meta_nested_release, meta_nested_serves, meta_admit_cap,
    meta_nested_keep_settings,
    meta_admit_plan, meta_admit_handle, meta_admit_release, META_NESTED_OPTIONS, META_NESTED_AUX, meta_nested_carry,
    meta_nested_options_refused, meta_nested_lend, meta_numbered,
    # the fit-time admission's shared parts (lane p3-e0b)
    MetaAdmitFit, meta_admit_encode, meta_admit_encode_outputs, meta_admit_folds,
)
from core.meta_words import meta_vote_renews  # lane split-seams-a (moved unchanged)
# lane w931: the prefit forms (the module note PREFIT)
from core.meta_words import META_FROZEN
from ensemble.ensemble_member import META_STACK_PREFIT
from ensemble.ensemble_member import (
    META_VOTE_CLASSIFIER, META_VOTE_REGRESSOR, META_STACK_CLASSIFIER, META_STACK_REGRESSOR, META_OVR, META_CALIBRATED,
    META_MULTI_CLASSIFIER, META_MULTI_REGRESSOR, META_PARAM_COUNT, META_CAL_BINARY_MARKER_WORDS, meta_plan_refuse,
    META_MULTI_HOST_DECODE,
    meta_plan_split, meta_state_folds, meta_state_split,
    meta_state_nested_cw,  # nested-meta AUDIT H
    meta_state_label_one,  # lane w708c
    meta_plan_semi, meta_plan_search_kept, meta_state_first_plan, meta_state_class_places, meta_state_calibrates_whole,
    SEMI_NONE, SEMI_ENDS, SEMI_BINARY, SEMI_CALIBRATED,  # lane w973 (`meta_calibrated_semi`)
)
from core.meta_words import meta_unlabelled_kept, meta_semi_binary_refusal
from core.member_label_one import member_label_words, member_label_words_of
from core.member_abi import MemberMatrix, MEMBER_F64, MEMBER_I64
from core.member_labels import MemberLabels, MEMBER_CLASSES_LABELS
from core.host_parallel import host_parallelize  # lane w937a (`meta_classes_as`)
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_state_entry import MemberStatePtr, member_state_find
from model_selection.msel_split_spec_run import MselSplitSpec, MSEL_SPEC_NONE
# the SPLIT family's contract (lane N-SPLIT, core/split_member.mojo): a cv given as a SPLIT state handle, as the Python
# door's strict reader writes its spec (the route set; a random_state=None seed drawn once per read)
from model_selection.split_member import split_spec_of_handle
from std.memory import bitcast
from xtrees.trees_meta_vote_run import STACK_PREDICT, STACK_PROBA, STACK_DECISION

#: The C words of the fallback list (module note), each followed by the meta-estimator's class name. (Lane p3-e0b
#: deleted `_SPLITTER_PENDING` and `_CAL_MARKER_PENDING`: a SPLIT cv and a calibrated LabelPropagation /
#: LabelSpreading are served, the latter by the fit-time admission.)
# (lane w978: `_MULTI_META_PENDING`, the refusal of a MultiOutputClassifier over a meta-estimator, went with its one
# use: `_admit_multi` serves every classifier base)
#: The meta door's words for the list (bindings/trees_meta_validate_unpack.mojo `meta_active_entries` :121-141).
comptime _LIST_EMPTY = "estimators must be a non-empty list of (name, estimator)"
comptime _LIST_NAMES = "estimator names must be unique"
comptime _LIST_ALL_DROP = "all estimators are 'drop'"


def meta_admit_vote_serves(e: SchemaEstimator) -> Bool:
    """Whether this admission serves schema estimator `e` (core/meta_admit_named.mojo's dispatch): the ENSEMBLE kinds of
    lane E1a. A few compares, no state."""
    if e.family != MEMBER_FAMILY_ENSEMBLE:
        return False
    var k = e.kind
    return (k == META_VOTE_CLASSIFIER or k == META_VOTE_REGRESSOR or k == META_STACK_CLASSIFIER
            or k == META_STACK_REGRESSOR or k == META_OVR or k == META_CALIBRATED or k == META_MULTI_CLASSIFIER
            or k == META_MULTI_REGRESSOR)


def meta_admit_vote(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                    mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of META estimator `e` (a kind `meta_admit_vote_serves` names) from its named values, which
    the reader checked at the construct stage (module note). Every clone the plan holds is appended to `nested` (the
    C owner keeps each one's fit-stage checks, core/member_host_door.mojo `member_host_nested_fit`); a refusal before
    the plan is minted releases the clones it made. Once per META construction."""
    var packed = schema_words_staged_on(e, keys, values)
    # this library's device (a device of another column refused as `member_host_new_named` refuses it)
    var device_refusal = member_route_device_refusal(packed.device)
    if device_refusal.byte_length() > 0:
        raise Error(device_refusal)
    var given = schema_given(e, keys, values)
    var cap = _cap(_final(e, given, "n_jobs"))
    var kind = e.kind
    var plan = MemberPlan()
    if kind == META_VOTE_CLASSIFIER or kind == META_VOTE_REGRESSOR:
        plan = _admit_vote(e, given, kind, cap, nested)
    elif kind == META_STACK_CLASSIFIER or kind == META_STACK_REGRESSOR:
        plan = _admit_stack(e, given, packed, kind, cap, nested)
    elif kind == META_OVR:
        plan = _admit_ovr(e, given, cap, nested)
    elif kind == META_CALIBRATED:
        plan = _admit_calibrated(e, given, packed, cap, nested)
    elif kind == META_MULTI_CLASSIFIER or kind == META_MULTI_REGRESSOR:
        plan = _admit_multi(e, given, kind, cap, nested)
    else:
        raise Error("NotImplementedError: mojolearn core C API: internal error: " + e.name + " reached the voting "
            + "and stacking admission; please report it")
    # THE DEVICE-WORK LOCK is set by core/meta_admit.mojo `meta_admit_plan` for every META kind (lane p3-e0b applied
    # audit-p3-e1a SHARED NEED 1 there; the line that stood here went with it)
    return plan^


# ------------------------------------------------------------------ the kinds


def _admit_vote(e: SchemaEstimator, given: SchemaGiven, kind: Int, cap: Int,
                mut nested: List[MetaNested]) raises -> MemberPlan:
    """VotingClassifier / VotingRegressor (the Python admission's `_admit_one` :833-894, a FIT admission): the voting
    members cloned in order ('drop' left out), each asked only its native fit (THE FIT ROUTE IS THE MEMBER'S, wave
    4i: the kind-exact mask drops the predict bits a member lacks), the soft flag, the weights as the door reads them
    after its fits (`late`)."""
    var classifier = kind == META_VOTE_CLASSIFIER
    var made = List[MetaNested]()
    var listed = _final(e, given, "estimators")
    var shape = _list_refusal(e, listed)
    if shape.byte_length() > 0:
        return _refused(kind, cap, shape^, made, nested)
    # 'hard' or 'soft' by the door's equality (a value the fit refuses reads as the default 'hard')
    var soft = classifier and _is_text(_final(e, given, "voting"), "soft")
    var needs = MEMBER_CAN_FIT | (MEMBER_CAN_CLASSIFIER if classifier else 0)
    for k in range(len(listed.handles)):  # small-loop(the voting members, once per construction)
        var h = Int(listed.handles[k])
        if h == SCHEMA_HANDLE_DROP:
            continue
        _clone(h, made)
        var at = len(made) - 1
        # a class_weight dict is read over the codes the vote's fit hands the member (lane nested-meta P3 b; was
        # `_cw_dict_refusal`): core/member_plan_cw.mojo `member_plan_cw_table`
        var other = _type_refusal(made[at], classifier)
        if other.byte_length() > 0:
            return _refused(kind, cap, other^, made, nested)
        if not meta_nested_serves(made[at], needs, classifier):
            var refusal = _unserved(e, made[at], String("a voting member must be a ")
                + (String("classifier with a native fit, or an estimator whose fit reads no target") if classifier
                   else String("regressor with a native fit")))
            return _refused(kind, cap, refusal^, made, nested)
    var weights = List[Float64]()
    var late = _vote_weights(_final(e, given, "weights"), listed, len(made), weights)
    # the soft flag; 2 with flatten_transform=False, whose transform is one block a member (it is read in soft voting
    # only, as scikit-learn reads it)
    var flag = 1.0 if soft else 0.0
    if soft and not _truthy(_final(e, given, "flatten_transform")):
        flag = 2.0
    return _admitted(kind, flag, 0, cap, made, weights^, List[Int](), List[Float64](), late^, nested,
                     MselSplitSpec())


def _admit_stack(e: SchemaEstimator, given: SchemaGiven, packed: SchemaPacked, kind: Int, cap: Int,
                 mut nested: List[MetaNested]) raises -> MemberPlan:
    """StackingClassifier / StackingRegressor (the Python admission's `_admit_one` :895-945, a FIT admission): the cv
    (an int, or None's 5), passthrough by the reader's truthiness (NEW word 2 of the staged packing), each stacked
    member cloned with its stack method (`_stack_method`, the door's :297) and asked its fit, predict and that
    method's capability, then the final estimator (None: the schema's default_estimator) asked its fit."""
    var classifier = kind == META_STACK_CLASSIFIER
    var made = List[MetaNested]()
    var listed = _final(e, given, "estimators")
    var shape = _list_refusal(e, listed)
    if shape.byte_length() > 0:
        return _refused(kind, cap, shape^, made, nested)
    var cv = _final(e, given, "cv")
    # a SPLIT state as cv (lane p3-e0b; the Python admission's `_split_cv` :1039 reads our splitter as typed words):
    # its spec read now (C words for a handle that is no splitter of this library), copied into the plan entry, read
    # again at each fit while its handle lives (`meta_vote_renew`); the fold count is the fit's (word 3 is 0)
    var spec = _split_of(cv)
    var folds = 0 if spec.kind != MSEL_SPEC_NONE else _cv_folds(cv)
    var flag = 1.0 if _word(packed, 2) != 0.0 else 0.0
    var method_text = _text_of(_final(e, given, "stack_method"))
    var role = String("classifier") if classifier else String("regressor")
    var base = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | (MEMBER_CAN_CLASSIFIER if classifier else 0)
    var stack_kinds = List[Int]()
    for k in range(len(listed.handles)):  # small-loop(the stacked members, once per construction)
        var h = Int(listed.handles[k])
        if h == SCHEMA_HANDLE_DROP:
            continue
        _clone(h, made)
        var at = len(made) - 1
        if not classifier:  # (scikit-learn's StackingClassifier asks no type of its estimators)
            var other = _type_refusal(made[at], False)
            if other.byte_length() > 0:
                return _refused(kind, cap, other^, made, nested)
        var method = _stack_method(method_text, made[at], classifier)
        stack_kinds.append(method)
        # a regressor in a StackingClassifier is fitted on y's codes as numbers and its predictions are stacked
        if classifier and _of_type(made[at], False) and meta_nested_serves(
                made[at], MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | _stack_need(method), False):
            continue
        # a class_weight dict: over the codes (lane nested-meta P3 b; was `_cw_dict_refusal`)
        if not meta_nested_serves(made[at], base | _stack_need(method), classifier):
            var refusal = _unserved(e, made[at], "a stacked member must be a " + role + " with a native fit, predict and "
                + _stack_name(method))
            return _refused(kind, cap, refusal^, made, nested)
    var last_given = _final(e, given, "final_estimator")
    if last_given.kind == SCHEMA_VALUE_ESTIMATOR:
        _clone(_handle(last_given), made)
    elif last_given.kind == SCHEMA_VALUE_NONE:
        _clone_default(e, "final_estimator", made)
    else:
        return _refused(kind, cap, _not_estimator(e, last_given), made, nested)
    var last = len(made) - 1
    # the final estimator's class_weight dict: over the codes it is fitted on (lane nested-meta P3 b)
    # the final estimator is only fitted by a fit (wave 4i): its native fit is asked, as the door's clone set did
    if not _of_type(made[last], classifier):
        return _refused(kind, cap, "ValueError: 'final_estimator' parameter should be a " + role + ". Got "
                        + made[last].name + "()", made, nested)
    if not meta_nested_serves(made[last], MEMBER_CAN_FIT | (MEMBER_CAN_CLASSIFIER if classifier else 0), classifier):
        var final_refusal = _unserved(e, made[last], "the final estimator must be a " + role + " with a native fit")
        return _refused(kind, cap, final_refusal^, made, nested)
    var words = List[Float64]()
    if _is_text(cv, "prefit"):
        words.append(META_STACK_PREFIT)  # lane w931: the fitted estimators are adopted after the construction
    return _admitted(kind, flag, folds, cap, made, List[Float64](), stack_kinds^, words^, String(""), nested, spec)


def _admit_ovr(e: SchemaEstimator, given: SchemaGiven, cap: Int, mut nested: List[MetaNested]) raises -> MemberPlan:
    """OneVsRestClassifier (the Python admission's `_admit_unit` :2098-2108, a FIT admission): the base cloned and
    asked its native fit as a classifier (the target-free rule as the door's), its class's decision_function the
    settings word META_OVR_DECISION."""
    var made = List[MetaNested]()
    var base = _final(e, given, "estimator")
    if base.kind != SCHEMA_VALUE_ESTIMATOR:
        return _refused(META_OVR, cap, _not_estimator(e, base), made, nested)
    _clone(_handle(base), made)
    # a class_weight dict: over each unit's labels 0 / 1 (lane nested-meta P3 b; was `_cw_dict_refusal`)
    var decision = _class_has(made[0], "decision_function")
    # a regressor (multiclass.py `_predict_binary`: its predictions are the scores): the plan's flag word
    var regressor = _of_type(made[0], False) and meta_nested_serves(made[0], MEMBER_CAN_FIT | MEMBER_CAN_PREDICT, False)
    if not regressor and not meta_nested_serves(made[0], MEMBER_CAN_FIT | MEMBER_CAN_CLASSIFIER, True):
        var refusal = _unserved(e, made[0], String("the base must be a classifier or a regressor with a native fit, or an ")
            + "estimator whose fit reads no target")
        return _refused(META_OVR, cap, refusal^, made, nested)
    var words: List[Float64] = [1.0 if decision and not regressor else 0.0]  # META_OVR_DECISION
    return _admitted(META_OVR, 1.0 if regressor else 0.0, 0, cap, made, List[Float64](), List[Int](), words^, String(""),
                     nested, MselSplitSpec())


def _admit_calibrated(e: SchemaEstimator, given: SchemaGiven, packed: SchemaPacked, cap: Int,
                      mut nested: List[MetaNested]) raises -> MemberPlan:
    """CalibratedClassifierCV (the Python admission's `_admit_unit` :2109-2162, a FIT admission): the cv (an int, or
    None's 5; META_CAL_INT_CV when an int was given), the base (None: the schema's default_estimator, LinearSVC)
    cloned and asked its native fit as a classifier, method by the door's equality, ensemble the staged packing's
    word 3, the base class's decision_function: the settings words META_CAL_*."""
    var made = List[MetaNested]()
    var cv = _final(e, given, "cv")
    var spec = _split_of(cv)  # a SPLIT state as cv (lane p3-e0b; as `_admit_stack`)
    var folds = 0 if spec.kind != MSEL_SPEC_NONE else _cv_folds(cv)
    var int_cv = cv.kind == SCHEMA_VALUE_INT
    var base = _final(e, given, "estimator")
    if base.kind == SCHEMA_VALUE_ESTIMATOR:
        _clone(_handle(base), made)
    elif base.kind == SCHEMA_VALUE_NONE:
        _clone_default(e, "estimator", made)
    else:
        return _refused(META_CALIBRATED, cap, _not_estimator(e, base), made, nested)
    # a LabelPropagation / LabelSpreading base (lane p3-e0b: was refused, `_CAL_MARKER_PENDING`): its unlabeled
    # marker is read over each fit's labels by the fit-time admission (`meta_vote_renew`), as the Python admission
    # reads it at each fit (`_admit_cal_base`)
    # a class_weight dict: read over each fit's labels by the fit-time admission (nested-meta AUDIT H, was
    # `_cw_dict_refusal`): `_nested_cw_renew`, a lacking fold's over the classes it holds (ensemble_member `_fit_cal`)
    # method='sigmoid' unless the door's equality says 'isotonic' (a value the fit refuses reads as 'sigmoid')
    var sigmoid = not _is_text(_final(e, given, "method"), "isotonic")
    var whole = _word(packed, 3) != 0.0
    var decision = _class_has(made[0], "decision_function")
    if _frozen_base(made[0]) and _is_text(_final(e, given, "ensemble"), "auto"):
        whole = False  # lane w931: ensemble='auto' is False over a FrozenEstimator (scikit-learn's calibration.py `fit`)
    if not meta_nested_serves(made[0], MEMBER_CAN_FIT | MEMBER_CAN_CLASSIFIER, True):
        var refusal = _unserved(e, made[0], String("the base must be a classifier with a native fit, or an estimator whose ")
            + "fit reads no target")
        return _refused(META_CALIBRATED, cap, refusal^, made, nested)
    # THE SCORES' METHOD in the deleted door's words (old bindings/trees_public_meta_door.mojo:4637-4655
    # `meta_cal_scores_refuse`, lane deleted-doors-audit; the member's fit raised its internal status token
    # META_CAL_NO_SCORES untranslated): raised by the FIT before it reads anything (`_refused`), naming the base
    if not decision and not _class_has(made[0], "predict_proba"):
        var none_words = ("AttributeError: " + made[0].name
            + " has none of the following attributes: decision_function, predict_proba.")
        return _refused(META_CALIBRATED, cap, none_words^, made, nested)
    if not made[0].has(MEMBER_CAN_DECISION if decision else MEMBER_CAN_PREDICT_PROBA):
        var gap_words = ("NotImplementedError: CalibratedClassifierCV: " + made[0].name + "'s native member has no "
            + ("decision_function" if decision else "predict_proba")
            + " call, which the calibration scores read. Use a base whose member serves it.")
        return _refused(META_CALIBRATED, cap, gap_words^, made, nested)
    # META_CAL_SIGMOID, META_CAL_ENSEMBLE, META_CAL_DECISION, META_CAL_INT_CV
    var words: List[Float64] = [1.0 if sigmoid else 0.0, 1.0 if whole else 0.0, 1.0 if decision else 0.0,
                                1.0 if int_cv else 0.0]
    return _admitted(META_CALIBRATED, 0.0, folds, cap, made, List[Float64](), List[Int](), words^, String(""), nested,
                     spec)


def _admit_multi(e: SchemaEstimator, given: SchemaGiven, kind: Int, cap: Int,
                 mut nested: List[MetaNested]) raises -> MemberPlan:
    """MultiOutputClassifier / MultiOutputRegressor (the Python admission's `_admit_multi` :6703-6759 with the public
    fit's META_PUBLIC_UNITS, and `_admit_multi_outputs` :6624-6700 for a leaf classifier base whose class_weight
    is not a dict): one plan, the base asked its native fit (a classifier: the target-free rule; a regressor: fit and
    predict), META_MULTI_WORDS [0.0]."""
    var classifier = kind == META_MULTI_CLASSIFIER
    var made = List[MetaNested]()
    var base = _final(e, given, "estimator")
    if base.kind != SCHEMA_VALUE_ESTIMATOR:
        return _refused(kind, cap, _not_estimator(e, base), made, nested)
    _clone(_handle(base), made)
    # a class_weight dict: read over each output's labels by the fit-time admission (nested-meta AUDIT H, was
    # `_cw_dict_refusal`): `_nested_cw_renew`
    var needs = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT
    if classifier:
        # a SEARCH base is served (lane w22-meta, THE NESTED SEARCH RENEW): the carrier's fit-time admission admits it
        # once per output over that output's labels (ensemble/meta_admit_named.mojo `meta_carrier_renew`, THE OUTPUT
        # PLANS); another nested meta-estimator stays c_pending
        # a Pipeline base (lane w25-pipeline) is served: each output's unit is a Pipeline fitted on that output's codes
        # with its class count (its steps admit nothing per fit), as any classifier unit; a Pipeline holding a search is
        # renewed at the carrier's fit with the rest (`meta_carrier_renew`)
        # EVERY OTHER META-ESTIMATOR BASE is served too (lane w978; round r51: six verify tests of lanes w971, w973 and
        # w974 were refused here as `_MULTI_META_PENDING`, the construction gate those lanes left standing over the
        # fit-time admission they wrote): what the old door admitted once per output is read at each fit by
        # ensemble/meta_admit_named.mojo: a frozen classifier's classes an output (`_outputs_frozen`), the label -1 as
        # no label an output (`meta_semi_admit`), a plan an output for a meta-estimator that reads y's labels itself
        # (`_outputs_renew`, `_outputs_planned`), a search below any of them admitted an output (`meta_carrier_renew`);
        # any other meta-estimator is a unit fitted on an output's codes with its class count, as a Pipeline is. The
        # base still has to be a classifier with a native fit (`meta_nested_serves` below)
        needs = MEMBER_CAN_FIT | MEMBER_CAN_CLASSIFIER
    elif _of_type(made[0], True):
        # a classifier (multioutput.py `_fit_estimator` hands any estimator its output's numbers): it answers its labels
        var unread = meta_numbered(made, 0)
        if unread.byte_length() > 0:
            return _refused(kind, cap, unread^, made, nested)
    if not meta_nested_serves(made[0], needs, classifier):
        var refusal = _unserved(e, made[0], String("the base must be a ")
            + (String("classifier with a native fit, or an estimator whose fit reads no target") if classifier
               else String("regressor with a native fit and predict")))
        return _refused(kind, cap, refusal^, made, nested)
    var words: List[Float64] = [0.0]  # META_MULTI_WORDS
    # THE HOST DOOR'S DECODE GUARD (audit-p3-e0b; core/ensemble_member.mojo META_MULTI_HOST_DECODE): a C
    # MultiOutputClassifier's flag word says the C host door decodes its predict and codes its score's y, which reads
    # ONE label list (labels[0]) until RESULT audit-p3-e0b SHARED NEED F lands; the member refuses predict / score of
    # several outputs in words until then (never output 0's labels for every column). Every Python admission writes 0
    # (its door decodes each output itself); a MultiOutputRegressor's flag is its RIDGE-ONLY word and stays 0 here.
    var flag = META_MULTI_HOST_DECODE if classifier else 0.0
    return _admitted(kind, flag, 0, cap, made, List[Float64](), List[Int](), words^, String(""), nested,
                     MselSplitSpec())


def _of_type(n: MetaNested, classifier: Bool) raises -> Bool:
    """scikit-learn's `is_classifier` / `is_regressor` of a nested estimator: a leaf's by its class (the schema's role), a
    meta-estimator's by what it ends in or is over (its kind-exact mask), but a feature selector's, which predicts nothing.
    A few compares, once per nested estimator per construction."""
    if n.plan.family != MEMBER_FAMILY_ENSEMBLE:
        if n.index < 0:
            return n.classifier() == classifier
        var role = schema_estimator_ref(n.index)[].role
        return role == (SCHEMA_ESTIMATOR_CLASSIFIER if classifier else SCHEMA_ESTIMATOR_REGRESSOR)
    if not n.has(MEMBER_CAN_PREDICT) or n.name == "SelectFromModel" or n.name == "SequentialFeatureSelector":
        return False
    return n.kind_classifier() == classifier


def _type_refusal(n: MetaNested, classifier: Bool) raises -> String:
    """scikit-learn's words for an estimator of another type in a VotingClassifier, a VotingRegressor or a StackingRegressor
    (ensemble/_base.py `_validate_estimators`), raised by the fit; "" for one of the type asked."""
    if _of_type(n, classifier):
        return String("")
    return "ValueError: The estimator " + n.name + " should be a " + ("classifier." if classifier else "regressor.")


def _frozen_base(n: MetaNested) -> Bool:
    """Nested clone `n` is a FrozenEstimator (lane w931)."""
    return (n.plan.family == MEMBER_FAMILY_ENSEMBLE and len(n.plan.params) >= 1
            and Int(n.plan.params[0]) == META_FROZEN)


# (lane w978: `_pipe_base` and `_search_base` went with `_admit_multi`'s gate, their one caller)


# ------------------------------------------------------------------ the plan: admitted, or the door's refusal first


def _admitted(kind: Int, flag: Float64, folds: Int, cap: Int, mut made: List[MetaNested], var weights: List[Float64],
              var stack_kinds: List[Int], var words: List[Float64], var late: String,
              mut nested: List[MetaNested], spec: MselSplitSpec) raises -> MemberPlan:
    """The plan (`meta_admit_plan`: the clones adopted by its entry, the six NEW words) and, when the door refuses a
    value only after its nested fits (`late`: a vote's weights), that refusal raised by the FIT after them; a SPLIT
    cv's spec (`spec`, kind MSEL_SPEC_NONE: none) in the entry (core/ensemble_member.mojo `meta_plan_split`). The
    clones are handed to `nested` for the C owner's nested fit-stage checks once the plan holds them."""
    var plan = meta_admit_plan(kind, flag, folds, cap, False, made, weights^, stack_kinds^, words^,
                               List[List[Int32]](), List[List[Int32]]())
    try:
        if spec.kind != MSEL_SPEC_NONE:
            meta_plan_split(meta_admit_handle(plan), spec)
        if late.byte_length() > 0:
            meta_plan_refuse(meta_admit_handle(plan), late^, True)
    except error:
        meta_admit_release(plan)  # the entry and every clone it adopted
        raise error^
    for u in range(len(made)):  # small-loop(the nested estimators of one META, once per construction)
        nested.append(made[u].copy())
    return plan^


def _refused(kind: Int, cap: Int, var words: String, mut made: List[MetaNested],
             mut nested: List[MetaNested]) raises -> MemberPlan:
    """THE DOOR'S REFUSAL FIRST (the Python admission's `_refuse_first` :955): the clones made so far released, a plan
    entry with no member whose FIT raises `words` before it reads anything (core/ensemble_member.mojo
    `meta_plan_refuse`, `late` False; its NEW checks nothing, its capabilities are `_refused_mask`'s).
    native-fix3 (2026-12-09): their SETTINGS are handed to `nested`, marked settings_only (core/meta_admit.mojo
    `meta_nested_keep_settings`), so the META's record keeps a copy of each for clone, save and get_params after the
    caller frees its handles (they were dropped: such a META could not be cloned or saved once a handle was freed)."""
    meta_nested_keep_settings(made)
    for u in range(len(made)):  # small-loop(the settings of the clones made before the refusal)
        nested.append(made[u].copy())
    made = List[MetaNested]()
    var none = List[MetaNested]()
    var plan = meta_admit_plan(kind, 0.0, 0, cap, False, none, List[Float64](), List[Int](), List[Float64](),
                               List[List[Int32]](), List[List[Int32]]())
    try:
        meta_plan_refuse(meta_admit_handle(plan), words^, False)
    except error:
        meta_admit_release(plan)
        raise error^
    return plan^


def _release(mut made: List[MetaNested]):
    """The plan entries cloned for `made` go (a refused admission's cleanup; never raises)."""
    for u in range(len(made)):  # small-loop(the clones made so far)
        meta_nested_release(made[u])
    made = List[MetaNested]()


def _clone(handle: Int, mut made: List[MetaNested], keep: Bool = False) raises:
    """Nested state `handle` cloned (core/meta_admit.mojo `meta_nested_of_handle`, `keep` its) onto `made`; on its
    refusal the clones made before it are released and its words raised (at construction: the C library's words)."""
    try:
        # search_ok (lane w22-meta): a nested search is renewed at each fit of this carrier (`meta_carrier_renew`)
        # carrier_ok (lane w24-audit): a nested carrier of a search is renewed down the chain by the same walk
        made.append(meta_nested_of_handle(handle, 0, True, True, keep))
    except error:
        _release(made)
        raise error^


def _clone_default(e: SchemaEstimator, name: String, mut made: List[MetaNested]) raises:
    """The schema's `default_estimator` of parameter `name` (None given: Stacking's LogisticRegression / Ridge,
    Calibrated's LinearSVC, the Python door's `native_estimator_defaults` with no parameters) onto `made`."""
    try:
        var j = _at(e, name)
        if j < 0:
            raise Error("RuntimeError: mojolearn core: " + e.name + " has no parameter " + name)
        made.append(_default_nested(e.params[j]))
    except error:
        _release(made)
        raise error^


def _default_nested(p: SchemaParam) raises -> MetaNested:
    """A nested plan made from the schema estimator `p.est_default_name` with its named values, exactly as
    `mojolearn_estimator_new_named` would make it (core/member_host_door.mojo `member_host_new_named`: the staged
    words, this library's route, the route words), cloned as a nested estimator (core/meta_admit.mojo
    `meta_nested_of_plan`: its family union and kind mask). As a handle is: its fit options and flags carried on its
    plan; call-stage option words and lent arrays refused (core/meta_admit.mojo C_PENDING). Once per construction
    that leaves the parameter None."""
    var index = schema_find(p.est_default_name)
    if index < 0:
        raise Error("RuntimeError: mojolearn core: the default estimator " + p.est_default_name + " of " + p.name
            + " is not in the schema table")
    ref d = schema_estimator_ref(index)[]  # read in place (lane LOOP-SPINE)
    var packed = schema_words_staged_on(d, p.est_default_keys, p.est_default_values)
    # its lent array words (lane nested-meta P3 a3, was refused META_NESTED_AUX): the float32 copy a state by name
    # makes (core/member_host_door.mojo `member_host_aux_admit`: one body with `_new_made`), lent to every nested fit
    var aux = List[Float32]()
    var aux_parts = List[Int]()
    member_host_aux_admit(d, packed, aux, aux_parts)
    var plan = member_route(d.family, d.kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
    member_route_words(d.family, d.kind, plan, packed.words)
    var words = List[Float64]()
    swap(words, packed.words)  # moved, not copied
    plan.params = words^
    # one body with a nested handle's (audit doors-meta G: the fit option words and flags carried on the plan; a
    # call-stage word or a fit-word class_weight dict refused in words, as before)
    meta_nested_carry(plan, d.family, d.name, packed.fit_words, packed.fit_flags, packed.call_words,
                      p.est_default_keys, p.est_default_values, 0)
    plan.classes = 0
    var nested = meta_nested_of_plan(plan^)
    # THE CLASS'S TYPE (as core/meta_admit.mojo `meta_nested_of_state` sets it for a leaf): the schema role
    nested.type_classifier = d.role == SCHEMA_ESTIMATOR_CLASSIFIER
    nested.index = index
    nested.name = d.name.copy()
    nested.keys = p.est_default_keys.copy()
    nested.values = p.est_default_values.copy()
    if len(aux_parts) > 0:
        meta_nested_lend(nested, aux^, aux_parts, d.role, d.aux_eval_x)  # lane nested-meta P3 a3
    return nested^


# ------------------------------------------------------------------ the readings


def _at(e: SchemaEstimator, name: String) -> Int:
    """The index of parameter `name` of `e`, -1 when it has none."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per reading at construction)
        if e.params[j].name == name:
            return j
    return -1


def _final(e: SchemaEstimator, given: SchemaGiven, name: String) -> SchemaValue:
    """Parameter `name`'s final value (given, else its default; None for a parameter `e` does not have)."""
    var j = _at(e, name)
    if j < 0 or j >= len(given.finals):
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    return given.finals[j].copy()


def _word(packed: SchemaPacked, k: Int) -> Float64:
    """NEW word `k` of the staged packing (a value its stage refuses packs its default)."""
    if k < 0 or k >= len(packed.words):
        return 0.0
    return packed.words[k]


def _is_text(value: SchemaValue, text: String) -> Bool:
    return value.kind == SCHEMA_VALUE_TEXT and value.text == text


def _text_of(value: SchemaValue) -> String:
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    return String("")


def _handle(value: SchemaValue) -> Int:
    """The state handle of an ESTIMATOR value (`handles[0]`, else `integer`)."""
    if len(value.handles) > 0:
        return Int(value.handles[0])
    return Int(value.integer)


def _cap(value: SchemaValue) -> Int:
    """The nested sets' worker bound from n_jobs (the Python admission's `_cap_of` :1065: an exact int, else none)."""
    if value.kind == SCHEMA_VALUE_INT:
        return meta_admit_cap(Int(value.integer))
    return meta_admit_cap(-1)


def _cv_folds(cv: SchemaValue) -> Int:
    """The fold count of a cv the admission takes: an int (>= 2; one the fit refuses reads as None's), else 5."""
    if cv.kind == SCHEMA_VALUE_INT and cv.integer >= 2:
        return Int(cv.integer)
    return 5


def _split_of(cv: SchemaValue) raises -> MselSplitSpec:
    """A Stacking's or a CalibratedClassifierCV's cv given as a SPLIT state (an ESTIMATOR value): its typed spec (lane
    N-SPLIT's `split_spec_of_handle`: refused in the C library's words for a handle that is no splitter of this
    library), else none (kind MSEL_SPEC_NONE: an int or None cv). Once per construction or fit."""
    if cv.kind != SCHEMA_VALUE_ESTIMATOR:
        return MselSplitSpec()
    return split_spec_of_handle(_handle(cv))


# ------------------------------------------------------------------ THE FIT-TIME ADMISSION (lane p3-e0b)


# `meta_vote_renews` (two compares, asked by the shared code once per fit) moved unchanged to core/meta_words.mojo
# (lane split-seams-a); imported at the top


def meta_vote_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                    fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """THE FIT-TIME ADMISSION of this file's kinds (core/meta_admit_named.mojo `meta_admit_renew`), once per fit,
    BEFORE the member fit, as the Python admission reads them at every fit:
      * a MultiOutputClassifier fit on labels: each output's labels encoded once (core/meta_admit.mojo
        `meta_admit_encode_outputs`; the door encodes each output on its own), handed to the fit as rows x outputs
        class codes with each output's class count (`MetaAdmitFit.counts_address`);
      * a Stacking / CalibratedClassifierCV: the folds given with mojolearn_estimator_folds (the Python UNPACK's
        `_user_folds`: core/meta_admit.mojo `meta_admit_folds`) written into the state (core/ensemble_member.mojo
        `meta_state_folds`; the member's FIT checks them in the door's words), else a SPLIT cv read again while its
        handle lives (`meta_state_split`: a random_state=None splitter draws a fresh seed per fit, as Python reads its
        cv object at every fit; a freed handle keeps the construction's spec);
      * a CalibratedClassifierCV over an estimator that reads the label -1 as no label (`meta_calibrated_semi`).
    `y`, `classes`: as the caller gives them to the fit. Metadata only: one encode (parallel inside), a copy of the
    given folds; nothing per row here."""
    ref record = entry[].record
    var fit = MetaAdmitFit()
    var kind = Int(entry[].plan.params[0])
    var labelled = classes == MEMBER_CLASSES_LABELS and y.given()
    if kind == META_MULTI_CLASSIFIER:
        # each output's labels on its own (the door's per-output encode); class codes of several outputs too (one
        # `classes` word cannot carry each output's count: their unique codes are that output's classes, as
        # scikit-learn reads any labels)
        if y.given() and (labelled or y.cols > 1):
            meta_admit_encode_outputs(y, record.name, fit)
        _nested_cw_renew(entry, y, classes, labelled, fit, True)  # nested-meta AUDIT H: one compare without a dict
        meta_multi_label_one(entry[].state, fit, classes)
        return fit^
    ref e = schema_estimator_ref(record.index)[]
    if len(record.fold_test_ends) > 0:
        var fold_train = List[List[Int32]]()
        var fold_test = List[List[Int32]]()
        meta_admit_folds(record, fold_train, fold_test)
        meta_state_folds(entry[].state, fold_train^, fold_test^)
    else:
        var cv = _record_value(e, record.keys, record.values, "cv")
        if cv.kind == SCHEMA_VALUE_ESTIMATOR:
            var live = True
            try:
                _ = member_state_find(_handle(cv))
            except:
                live = False  # freed after construction (spec 3.3): the construction's spec stays
            if live:
                meta_state_split(entry[].state, _split_of(cv))
    if kind != META_CALIBRATED:
        return fit^
    # audit native-fix3 C: a construction refused first keeps its nested settings (`_refused`); its fit raises the door's
    # words before reading anything, so its base is not read here (its state holds no base plan: nothing ends in one)
    meta_calibrated_semi(entry[].state, y, labelled, record.name, fit)
    # (a FrozenEstimator base's classes are compared with y's for every kind in one place, lane w971:
    # ensemble/meta_frozen_admit.mojo)
    _nested_cw_renew(entry, y, classes, labelled, fit, False)  # nested-meta AUDIT H: one scan without a dict
    return fit^


def meta_calibrated_semi(state: Int, y: MemberMatrix, labelled: Bool, name: String, mut fit: MetaAdmitFit) raises:
    """A CalibratedClassifierCV over an estimator that reads the label -1 as no label (a SelfTrainingClassifier, a
    LabelPropagation, a LabelSpreading, at the end of a Pipeline or below a search too): its classes are all of y's, so it
    keeps y's codes, encoded once here, and its state is told where -1 is among them (ensemble/ensemble_member.mojo
    `_cal_semi_places`), or that it is nowhere. Refused in scikit-learn's own words for two labels with ensemble=False
    (META_CAL_BINARY_MARKER_WORDS). Two compares for a leaf base, once per fit."""
    var holder = 0
    var semi = meta_plan_semi(meta_state_first_plan(state), holder)
    if semi == SEMI_NONE:
        return
    var kept = List[Int]()
    if labelled:
        if not fit.encoded():
            meta_admit_encode(y, name, fit)
        kept = meta_unlabelled_kept(fit.labels[0])
        if len(kept) > 0 and semi == SEMI_BINARY:
            raise Error(meta_semi_binary_refusal(fit.labels[0].count()))
        if len(kept) > 0 and semi == SEMI_ENDS and fit.labels[0].count() == 2 and meta_state_calibrates_whole(state):
            raise Error(META_CAL_BINARY_MARKER_WORDS)
    if semi == SEMI_CALIBRATED:
        meta_plan_search_kept(holder, kept)
    elif semi == SEMI_ENDS:
        meta_state_class_places(state, kept, List[Int]())


def meta_frozen_refusal(name: String, reason: String) -> String:
    """The refusal of a y whose classes are not those a frozen classifier below meta-estimator `name` was fitted on, where
    scikit-learn 1.9.1 raises too (ensemble/meta_frozen_admit.mojo): `reason` says what `name` does with the answers."""
    return ("ValueError: mojolearn: " + name + ": y must hold the classes the frozen estimator was fitted on, no more and "
            + "no fewer: " + reason)


def meta_same_classes(a: MemberLabels, b: MemberLabels) -> Bool:
    """Two fits' sorted classes are the same values (text by its bytes, numbers by value whatever their dtype)."""
    if a.count() != b.count() or a.is_text() != b.is_text() or len(a.text) != len(b.text):
        return False
    for i in range(len(a.text)):  # small-loop(the text classes' NUL-ended bytes, in class order)
        if a.text[i] != b.text[i]:
            return False
    for c in range(0 if a.is_text() else a.count()):  # small-loop(the numeric classes)
        if _class_value(a, c) != _class_value(b, c):
            return False
    return True


def _class_order(a: MemberLabels, i: Int, b: MemberLabels, j: Int) -> Int:
    """Class `i` of `a` against class `j` of `b` (both text, or both numbers): -1 before, 0 the same, 1 after, in the
    order an encoder sorts them (text by its bytes, whose closing NUL is the least)."""
    if not a.is_text():
        var x = _class_value(a, i)
        var y = _class_value(b, j)
        return -1 if x < y else (1 if x > y else 0)
    var p = Int(a.words[i])
    var q = Int(b.words[j])
    while a.text[p] == b.text[q]:  # small-loop(one class's bytes)
        if a.text[p] == UInt8(0):
            return 0
        p += 1
        q += 1
    return -1 if a.text[p] < b.text[q] else 1


def meta_classes_as(known: MemberLabels, mut fit: MetaAdmitFit, mut scored: MemberLabels,
                    mut held: List[Int]) -> Bool:
    """`fit`'s one encoded output written over the classes that a search over a FrozenEstimator scores with (lanes w937a,
    w941a: that classifier answers ITS classes, `known`, whatever the fit's y holds): `scored`, which are `known` when y
    holds no other class, else the classes of both, sorted, with `held[k]` the place of `known`'s class k among them (left
    empty in the first case). The fit's own class list becomes `known`. False, nothing changed, when one is text and the
    other numbers. Once per such fit: one merge of the classes and one pass of the rows, over the host's cores."""
    ref own = fit.labels[0]
    if own.is_text() != known.is_text():
        return False
    var a = own.count()
    var b = known.count()
    var ordered = List[Int](capacity=b)  # `known`'s classes, sorted (they are, unless they were given in an order)
    for k in range(b):  # small-loop(the known classes, once per fit)
        var at = len(ordered)
        while at > 0 and _class_order(known, ordered[at - 1], known, k) > 0:
            at -= 1
        ordered.insert(at, k)
    var place = List[Int32](length=max(a, 1), fill=Int32(0))
    var places = List[Int](length=b, fill=0)
    var whole = own.dtype == MEMBER_I64 and known.dtype == MEMBER_I64
    var words = List[UInt64](capacity=a + b)
    var text = List[UInt8]()
    var i = 0
    var j = 0
    while i < a or j < b:  # small-loop(the classes of both, once per fit)
        var side = -1
        if i >= a:
            side = 1
        elif j < b:
            side = _class_order(own, i, known, ordered[j])
        if own.is_text():
            var item = own.text_item(i) if side <= 0 else known.text_item(ordered[j])
            var start = UInt64(len(text))
            text.extend(item^)
            if side <= 0:
                place[i] = Int32(len(words))
            if side >= 0:
                places[ordered[j]] = len(words)
            words.append(start)
        else:
            var word = own.words[i] if side <= 0 else known.words[ordered[j]]
            if not whole:
                word = bitcast[DType.uint64](_class_value(own, i) if side <= 0 else _class_value(known, ordered[j]))
            if side <= 0:
                place[i] = Int32(len(words))
            if side >= 0:
                places[ordered[j]] = len(words)
            words.append(word)
        if side <= 0:
            i += 1
        if side >= 0:
            j += 1
    if len(words) == b:
        for c in range(a):  # small-loop(this y's classes: `known` holds every one)
            place[c] = Int32(ordered[Int(place[c])])
        scored = known.copy()
    elif own.is_text():
        scored = MemberLabels(words^, text^)
        held = places^
    else:
        scored = MemberLabels(MEMBER_I64 if whole else MEMBER_F64, words^)
        held = places^
    var n = len(fit.codes)
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var codes = Int(fit.codes.unsafe_ptr())

    def recode(t: Int) {imm place, imm codes, imm chunk, imm n}:
        var at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
        for i in range(t * chunk, min((t + 1) * chunk, n)):
            at[unsafe_offset=i] = place[Int(at[unsafe_offset=i])]

    host_parallelize(recode, tasks)
    _ = len(fit.codes)  # written through its address above (AGENTS.md part 6)
    fit.labels[0] = known.copy()
    return True


def _class_value(labels: MemberLabels, c: Int) -> Float64:
    """Numeric class `c` as a float64."""
    if labels.dtype == MEMBER_I64:
        return Float64(Int(bitcast[DType.int64](labels.words[c])))
    return bitcast[DType.float64](labels.words[c])


def meta_multi_label_one(state: Int, fit: MetaAdmitFit, classes: Int) raises:
    """Each output's label words to a MultiOutputClassifier's nested linear classifier with a `scoring` (lane w708c;
    core/member_label_one.mojo, ensemble/ensemble_member.mojo `meta_state_label_one`): `fit`'s encoded labels, or those
    of a fit on class codes. A scan of each output's classes, once per fit."""
    var words = List[List[Float64]](capacity=max(len(fit.labels), 1))
    for j in range(len(fit.labels)):  # small-loop(the outputs)
        words.append(member_label_words_of(fit.labels[j]))
    if len(words) == 0:
        words.append(member_label_words(fit.labels, classes))
    meta_state_label_one(state, words)


def _nested_cw_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, labelled: Bool, mut fit: MetaAdmitFit,
                     multi: Bool) raises:
    """nested-meta AUDIT H (was refused at construction, `_cw_dict_refusal`): a CalibratedClassifierCV's or a
    MultiOutputClassifier's nested class_weight DICT read over THIS fit's labels, as scikit-learn's calibration folds
    and its per-output fits hand the estimator y as given: the dict re-keyed by class code (core/member_host_door.mojo
    `member_host_cw_codes_spec`) over the encoded labels (a calibration's labels encoded here once when the fit gave
    labels: the C owner then hands the member fit these codes, as for a LabelPropagation base; each output's labels),
    or over the class codes the caller gave, written onto the state's base plan(s) (core/ensemble_member.mojo
    `meta_state_nested_cw`). Nothing for a nested estimator without a dict (a scan of its named values). Once per
    fit."""
    ref record = entry[].record
    if len(record.nested_keys) == 0 or len(record.nested_values) == 0:
        return
    var at = -1
    for k in range(len(record.nested_keys[0])):  # small-loop(the nested estimator's named values, once per fit)
        if record.nested_keys[0][k] == "class_weight" and record.nested_values[0][k].kind == SCHEMA_VALUE_DICT:
            at = k
    if at < 0:
        return
    var specs = List[List[Float64]]()
    var names = List[List[String]]()
    if not multi and labelled and not fit.encoded():
        meta_admit_encode(y, record.name, fit)
    if fit.encoded():
        var outputs = len(fit.labels) if multi else 1
        for j in range(outputs):  # small-loop(the outputs: one spec each, once per fit)
            var one = List[MemberLabels]()
            one.append(fit.labels[j].copy())
            var printed = List[String]()
            specs.append(member_host_cw_codes_spec(record.nested_values[0][at], one, True, fit.labels[j].count(),
                                                   printed))
            names.append(printed^)
    elif classes > 0:
        var printed = List[String]()
        specs.append(member_host_cw_codes_spec(record.nested_values[0][at], List[MemberLabels](), False, classes,
                                               printed))
        names.append(printed^)
    if len(specs) > 0:
        meta_state_nested_cw(entry[].state, specs^, names^)


def _record_value(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], name: String) -> SchemaValue:
    """The state's named value `name`, else its schema default (None for a parameter `e` does not have)."""
    for i in range(len(keys)):  # small-loop(the state's named values, once per fit)
        if keys[i] == name:
            return values[i].copy()
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == name:
            return e.params[j].default_value.copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _class_has(nested: MetaNested, method: String) raises -> Bool:
    """scikit-learn's `hasattr(estimator, method)` of the nested estimator's CLASS, the Python door's
    `prep_estimator_has` (its plan's method table): its schema estimator names the method, and a method that exists
    only under a setting (`available_when`: VotingClassifier's predict_proba under voting='soft') holds for its named
    values. Once per nested estimator per construction."""
    if nested.index < 0:
        return False
    if _frozen_base(nested):
        # lane w931: a FrozenEstimator has the methods its estimator has (scikit-learn's `__getattr__`): its kind mask,
        # not its class's method table
        return ((method == "decision_function" and nested.has(MEMBER_CAN_DECISION))
                or (method == "predict_proba" and nested.has(MEMBER_CAN_PREDICT_PROBA))
                or (method == "predict" and nested.has(MEMBER_CAN_PREDICT)))
    ref n = schema_estimator_ref(nested.index)[]  # read in place
    for m in range(len(n.methods)):  # small-loop(the nested class's methods, once per question)
        if n.methods[m].name == method:
            var cond = n.methods[m].available_when
            if not (cond < 0 or schema_cond_holds(n, cond, nested.keys, nested.values)):
                return False
            # A META-ESTIMATOR'S decision_function AND predict_proba ARE ITS ESTIMATOR'S (lane w978; round r51: nine
            # verify tests refused "GridSearchCV's / SelfTrainingClassifier's / Pipeline's native member has no
            # decision_function call"): scikit-learn 1.9.1 declares them `available_if` the estimator below has the
            # method (a search's `_search_estimator_has`, a Pipeline's `_final_estimator_has`, a self-training's,
            # a threshold classifier's, a chain's and a Bagging's `_estimator_has`, a OneVsRest's, a stack's final
            # estimator), so `hasattr` is False over a tree and `_check_response_method` takes the next name
            # (predict_proba). The kind-exact mask is that rule (ensemble/ensemble_member.mojo `_kind_mask`,
            # `_more_mask`; ensemble/meta_pipeline_run.mojo's pipe mask), read here as for a FrozenEstimator above. A
            # VotingClassifier's predict_proba is by its `voting` alone (`_check_voting`: the schema condition above),
            # whatever its members answer. Two compares for a nested meta-estimator, once per question; a leaf pays one
            if nested.plan.family == MEMBER_FAMILY_ENSEMBLE and not _vote_base(nested):
                if method == "decision_function":
                    return nested.has(MEMBER_CAN_DECISION)
                if method == "predict_proba":
                    return nested.has(MEMBER_CAN_PREDICT_PROBA)
            return True
    return False


def _vote_base(n: MetaNested) -> Bool:
    """Nested clone `n` is a VotingClassifier (`_class_has`: its methods are by its settings, never its members')."""
    return len(n.plan.params) >= 1 and Int(n.plan.params[0]) == META_VOTE_CLASSIFIER


def _stack_method(given: String, nested: MetaNested, classifier: Bool) raises -> Int:
    """`_StackingBase._method` (the Python admission's `_stack_method` :297-317): a named method, else 'auto' (a value
    the fit refuses reads as 'auto'): a classifier's first of predict_proba, decision_function its class has, else
    predict; a regressor's predict."""
    if given == "predict_proba":
        return STACK_PROBA
    if given == "decision_function":
        return STACK_DECISION
    if given == "predict":
        return STACK_PREDICT
    if classifier:
        if _class_has(nested, "predict_proba"):
            return STACK_PROBA
        if _class_has(nested, "decision_function"):
            return STACK_DECISION
    return STACK_PREDICT


def _stack_need(method: Int) -> Int:
    """The capability a stack method reads (the Python admission's `_stack_need` :320)."""
    if method == STACK_PROBA:
        return MEMBER_CAN_PREDICT_PROBA
    if method == STACK_DECISION:
        return MEMBER_CAN_DECISION
    return MEMBER_CAN_PREDICT


def _stack_name(method: Int) -> String:
    if method == STACK_PROBA:
        return String("predict_proba")
    if method == STACK_DECISION:
        return String("decision_function")
    return String("predict")


def _list_refusal(e: SchemaEstimator, listed: SchemaValue) -> String:
    """The meta door's words for `estimators` (bindings/trees_meta_validate_unpack.mojo `meta_active_entries` :115-142,
    then `meta_active`'s `prep_estimator_admit` of each active entry, :104-112), in its order: empty, repeated names
    (over every entry, 'drop' too), every entry 'drop', 'passthrough' where an estimator is taken (a str to the
    door). "" when the list is served. A value that is no list (refused by the schema's kind texts at the fit first)
    answers the door's words for it."""
    if listed.kind == SCHEMA_VALUE_NONE or listed.kind == SCHEMA_VALUE_TEXT:
        return String(_LIST_EMPTY)
    if listed.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
        return "TypeError: '" + schema_type_name(listed) + "' object is not iterable"
    var n = len(listed.handles)
    if n == 0:
        return String(_LIST_EMPTY)
    for a in range(len(listed.keys)):  # small-loop(the names of one list, pairwise: a handful)
        for b in range(a):  # small-loop(the names before it)
            if listed.keys[a] == listed.keys[b]:
                return String(_LIST_NAMES)
    var active = 0
    for k in range(n):  # small-loop(the entries of one list)
        if Int(listed.handles[k]) != SCHEMA_HANDLE_DROP:
            active += 1
    if active == 0:
        return String(_LIST_ALL_DROP)
    for k in range(n):  # small-loop(the entries of one list)
        if Int(listed.handles[k]) == SCHEMA_HANDLE_PASSTHROUGH:
            return "TypeError: mojolearn: " + e.name + " requires a mojolearn estimator; got str"
    return String("")


def _vote_weights(value: SchemaValue, listed: SchemaValue, m: Int, mut weights: List[Float64]) -> String:
    """The vote's float weights over the `m` kept members of the `listed` estimators as the door reads them after its fits
    (bindings/trees_meta_validate_unpack.mojo `meta_voting_weights` :145-160: every item through float(), then the
    count): `weights` set (one 1.0 per member when None or refused) and the door's words of a refusal, "" when
    served. A str is a sequence of one-character items to Python: each a digit or float()'s refusal."""
    weights = List[Float64](length=m, fill=1.0)
    if value.kind == SCHEMA_VALUE_NONE:
        return String("")
    var items = List[Float64]()
    if value.kind == SCHEMA_VALUE_NUMBERS or (value.kind == SCHEMA_VALUE_ARRAY and value.cols == 0):
        items = value.numbers.copy()
    elif value.kind == SCHEMA_VALUE_TEXT:
        var bytes = value.text.as_bytes()
        for i in range(len(bytes)):  # small-loop(the characters of one str value)
            var c = Int(bytes[i])
            if c < 48 or c > 57:
                return "ValueError: could not convert string to float: '" + chr(c) + "'"
            items.append(Float64(c - 48))
    else:
        return "TypeError: '" + schema_type_name(value) + "' object is not iterable"
    # (lane w848) one weight per LISTED estimator, a 'drop' one's left out, as scikit-learn's `_weights_not_none`: the
    # count was the kept estimators', so the reference's list was refused once an estimator was dropped
    if len(items) != len(listed.handles):
        return ("weights has " + String(len(items)) + " entries, there are " + String(len(listed.handles))
            + " estimators")
    weights = List[Float64](capacity=m)
    for i in range(len(items)):  # small-loop(the listed estimators, once per construction)
        if Int(listed.handles[i]) != SCHEMA_HANDLE_DROP:
            weights.append(items[i])
    return String("")


# TOMBSTONE-free deletion (nested-meta AUDIT H, 2026-12-09): `_cw_dict_refusal` (the construction refusal of a nested
# class_weight dict) went with its last callers, CalibratedClassifierCV and MultiOutputClassifier, which now read the
# dict over each fit's labels (`_nested_cw_renew`); a refusal, not an experiment arm.


def _not_estimator(e: SchemaEstimator, value: SchemaValue) -> String:
    """The door's words for a value where an estimator is taken (bindings/prep_native_estimator_door.mojo
    `prep_estimator_admit` :83)."""
    return "TypeError: mojolearn: " + e.name + " requires a mojolearn estimator; got " + schema_type_name(value)


def _unserved(e: SchemaEstimator, nested: MetaNested, what: String) -> String:
    """THE FALLBACK LIST's item 1 (module note) in words: a nested estimator the meta member does not serve, which the
    Python package fits on the meta door's own path."""
    return ("NotImplementedError: mojolearn core C API: " + e.name + " does not serve its nested " + nested.name + " ("
        + what + "): this configuration is not supported through the C functions; pass a nested estimator "
        + "of this library")
