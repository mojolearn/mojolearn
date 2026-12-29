# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META ADMISSION OF THE MORE KINDS, BY NAME (lane w550-a7, 2026-12-20): scikit-learn 1.9.1's
OneVsOneClassifier(estimator, *, n_jobs=None), OutputCodeClassifier(estimator, *, code_size=1.5, random_state=None,
n_jobs=None), ClassifierChain(estimator, *, order=None, cv=None, chain_method='predict', random_state=None,
verbose=False), RegressorChain(estimator, *, order=None, cv=None, random_state=None, verbose=False),
SelfTrainingClassifier(estimator=None, threshold=0.75, criterion='threshold', k_best=10, max_iter=10, verbose=False),
FixedThresholdClassifier(estimator, *, threshold='auto', pos_label=None, response_method='auto'),
TunedThresholdClassifierCV(estimator, *, scoring='balanced_accuracy', response_method='auto', thresholds=100, cv=None,
refit=True, n_jobs=None, random_state=None, store_cv_results=False) and FrozenEstimator(estimator) made by the C
library from their checked named values (ensemble/meta_admit_named.mojo calls `meta_admit_more` when
`meta_admit_more_serves`). The base estimator handle is cloned here (ensemble/meta_admit.mojo `meta_nested_of_handle`);
the plan is the kind's settings words (ensemble/meta_more_run.mojo THE SETTINGS WORDS), read by the member
(ensemble/ensemble_member.mojo THE MORE KINDS).

THE CHECKS, in scikit-learn's words, raised by the FIT first (`_refused`, as scikit-learn validates its parameters when
it fits): a value that is no estimator, a base without the methods scikit-learn's constraint names, then the kind's own
values (code_size, order, cv, chain_method, threshold, criterion, k_best, max_iter, pos_label, response_method,
scoring, thresholds). What the core does not serve is refused in words naming what to pass instead: a scorer that does
not score labels (TunedThresholdClassifierCV scores the labels each threshold gives), a Python callable as scoring. A float cv and cv='prefit' of TunedThresholdClassifierCV and cv='prefit' of a chain are served as
scikit-learn serves them (audit w550-a7a).

THE FIT-TIME ADMISSION (`meta_more_renew`, core/meta_words.mojo `meta_more_renews`): a FixedThresholdClassifier's
pos_label and a TunedThresholdClassifierCV scorer's positive label 1 name classes by their LABELS, which only the fit
knows: the labels are encoded once there and the class codes written into the state.

SECOND BINARY: compiled into the C library only (it reads the C state table through ensemble/meta_admit.mojo); no state
of its own. Cost: once per construction (one clone, a few compares) and once per fit of a threshold classifier (one
encode of y, one compare per class); nothing per call or row.
"""
from std.memory import bitcast
from core.member_abi import (
    MemberPlan, MemberMatrix, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA,
    MEMBER_CAN_CLASSIFIER, MEMBER_I64, MEMBER_OP_PREDICT,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_route_rule import member_route_device_refusal
from core.member_schema import schema_given, schema_words_staged_on, SchemaGiven, schema_repr
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_NONE, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT,
    SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_types import schema_value_rank  # audit w550-a7a: an array parameter's rank (lane w560)
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_state_entry import MemberStatePtr
from core.member_device_io import member_is_handoff  # lane w1090i: `meta_more_renew`'s labels in a slot
from core.member_handed_y import handed_labels
from core.meta_words import (
    MetaNested, MetaAdmitFit, meta_more_kind, META_OVO, META_ECOC, META_CHAIN_CLASSIFIER, META_CHAIN_REGRESSOR,
    META_SELF_TRAINING, META_FIXED_THRESHOLD, META_TUNED_THRESHOLD, META_FROZEN,
)
from core.seed_u64 import seed_word_of
from core.msel_scorer_words import msel_scorer_code, msel_scorer_row, msel_scorer_positive_kind, SCORER_POSITIVE_LABEL_ONE
from ensemble.meta_admit import meta_nested_serves, meta_admit_encode, meta_numbered
from ensemble.meta_admit_vote import (
    _admitted, _refused, _clone, _final, _handle, _cap, _split_of, _class_has, _not_estimator, _unserved, _is_text,
    _text_of, _of_type,
)
from ensemble.meta_admit_boost import boost_seed
from ensemble.ensemble_member import meta_state_more_fit
# lane w971: a threshold classifier's classes are its estimator's (`_more_classes`)
from ensemble.ensemble_member import meta_state_base_answers, meta_state_prefit_classes, meta_state_class_places
from ensemble.meta_frozen_admit import meta_places_among
from ensemble.ensemble_member import (  # lane w973 (`_more_semi`)
    meta_plan_semi, meta_plan_search_kept, meta_state_first_plan, SEMI_NONE, SEMI_CALIBRATED,
)
from core.meta_words import meta_unlabelled_class, meta_unlabelled_kept, meta_semi_binary_refusal
from core.member_labels_types import MemberLabels
from ensemble.meta_admit_vote import meta_same_classes, meta_frozen_refusal
from core.member_label_one import member_label_number, member_label_one_word
from core.msel_scorer_words import SCORER_LABEL_NUMBER
from core.meta_words import META_PIPE_CLASSIFIER, META_PARAM_KIND_RENEW, META_PARAM_RENEW_ALONE
# lane w983: a OneVsOneClassifier over an estimator that reads a precomputed matrix
from core.meta_words import META_PARAM_PAIRWISE
from ensemble.meta_admit import meta_pairwise
from ensemble.meta_more_run import OVO_DECISION, OVO_PAIRWISE
from model_selection.msel_search_run import msel_keeps_classes
from ensemble.meta_more_run import (
    CHAIN_ORDER_RANDOM, CHAIN_ORDER_GIVEN, CHAIN_BY_PREDICT, CHAIN_BY_PROBA, CHAIN_BY_LOG_PROBA, CHAIN_BY_DECISION,
    MORE_RESPONSE_PROBA, MORE_RESPONSE_DECISION, TUN_CV_FOLDS, TUN_CV_SPLIT, TUN_CV_PREFIT,
)
from core.msel_scorer_words import msel_scorer_group_words
from model_selection.msel_scorer_spec import (
    msel_named_scorer, msel_scorer_spec_of_handle, msel_scorer_spec_resolve, msel_scorer_weights_into,
)
from model_selection.msel_split_spec_run import MselSplitSpec, MSEL_SPEC_NONE
# audit w550-a7a: a float cv of TunedThresholdClassifierCV as the library's StratifiedShuffleSplit spec
from core.msel_split_words import (
    MSEL_SPEC_LISTED, MSEL_SPEC_STRATIFIED_SHUFFLE, MSEL_SIZE_REAL, MselSizeWord, MselSeed, msel_size_none,
)
from model_selection.msel_route_entries import meta_route_entries


def meta_admit_more_serves(e: SchemaEstimator) -> Bool:
    """Whether this admission serves `e`: the more kinds (family ENSEMBLE, kinds META_OVO .. META_FROZEN)."""
    return e.family == MEMBER_FAMILY_ENSEMBLE and meta_more_kind(e.kind)


def _param_words(owner: String, name: String, what: String, value: SchemaValue) -> String:
    """scikit-learn's parameter-validation words (InvalidParameterError)."""
    return ("InvalidParameterError: The '" + name + "' parameter of " + owner + " must be " + what + ". Got "
            + schema_repr(value) + " instead.")


def _is_number(v: SchemaValue) -> Bool:
    return v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT


def _number(v: SchemaValue) -> Float64:
    return Float64(v.integer) if v.kind == SCHEMA_VALUE_INT else v.number


def _truthy(v: SchemaValue) -> Bool:
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_BOOL or v.kind == SCHEMA_VALUE_INT:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT:
        return v.number != 0.0
    return True


def _texts_of(v: SchemaValue) -> List[String]:
    """A str or a list of str (a TEXTS value: its items)."""
    var out = List[String]()
    if v.kind != SCHEMA_VALUE_TEXT:
        return out^
    if len(v.texts) > 0:
        for i in range(len(v.texts)):  # small-loop(the given names)
            out.append(v.texts[i].copy())
    else:
        out.append(v.text.copy())
    return out^


def _response(owner: String, nested: MetaNested, names: List[String]) raises -> String:
    """scikit-learn's `_check_response_method`: the first of `names` the estimator's class has, else its
    AttributeError."""
    for i in range(len(names)):  # small-loop(the response names)
        if _class_has(nested, names[i]):
            return names[i].copy()
    var shown = String("")
    for i in range(len(names)):  # small-loop(the response names)
        shown += ("" if i == 0 else ", ") + names[i]
    raise Error("AttributeError: " + nested.name + " has none of the following attributes: " + shown + ".")


#: what a chain's or a tuned threshold's cv names (`_cv_words`): None, folds (an int or a splitter), 'prefit'
comptime _CV_NONE = 0
comptime _CV_FOLDS = 1
comptime _CV_PREFIT = 2


#: scikit-learn's constraint words of cv (its parameter validation joins the constraints' words in their declared order:
#: "cv_object" is one constraint whose own words end "... an iterable or None")
comptime CHAIN_CV_WORDS = (
    "an int in the range [2, inf), an object implementing 'split' and 'get_n_splits', an iterable or None or a str "
    "among {'prefit'}"
)
comptime TUNED_CV_WORDS = (
    "an int in the range [2, inf), an object implementing 'split' and 'get_n_splits', an iterable or None, a str among "
    "{'prefit'} or a float in the range (0.0, 1.0)"
)


def _cv_words(owner: String, cv: SchemaValue, what: String, mut folds: Int, mut spec: MselSplitSpec) raises -> Int:
    """A chain's or a tuned threshold's cv (both constraints take "cv_object" and StrOptions({'prefit'})): None
    (_CV_NONE), an int >= 2 (its folds: scikit-learn's check_cv makes a StratifiedKFold for a classifier, a KFold
    otherwise) or one of this library's splitters (its spec) (_CV_FOLDS), or 'prefit' (_CV_PREFIT: what each kind does
    with it is its fit's, as scikit-learn's). Anything else is refused in scikit-learn's parameter words `what` (audit
    w550-a7a: an int below 2 included, which scikit-learn's Interval(Integral, 2, None) refuses before any split). A list
    of (train, test) index pairs is a splitter by the time it is read here (the C interface makes it one); an array of
    them, splits x 2 x rows, is read as those pairs."""
    if cv.kind == SCHEMA_VALUE_NONE:
        folds = 5
        return _CV_NONE
    if cv.kind == SCHEMA_VALUE_INT:
        if cv.integer < 2:
            raise Error(_param_words(owner, "cv", what, cv))
        folds = Int(cv.integer)
        return _CV_FOLDS
    if cv.kind == SCHEMA_VALUE_ESTIMATOR:
        spec = _split_of(cv)
        folds = 0
        return _CV_FOLDS
    if cv.kind == SCHEMA_VALUE_TEXT and cv.text == "prefit":
        folds = 0
        return _CV_PREFIT
    if cv.kind == SCHEMA_VALUE_NUMBERS or cv.kind == SCHEMA_VALUE_ARRAY:
        if len(cv.shape) != 3 or cv.shape[1] != 2 or len(cv.numbers) != 2 * cv.shape[0] * cv.shape[2]:
            raise Error("TypeError: mojolearn: " + owner + " takes cv as None, an int, a splitter or an iterable of "
                        + "(train, test) index pairs; these numbers are no pairs")
        spec = MselSplitSpec()
        spec.kind = MSEL_SPEC_LISTED
        var side = cv.shape[2]
        for s in range(2 * cv.shape[0]):  # small-loop(the splits' two sides, once per construction)
            var rows = List[Int64](capacity=side)
            for i in range(side):  # native input marshaling: one side's row numbers
                rows.append(Int64(Int(cv.numbers[s * side + i])))
            if s % 2 == 0:
                spec.listed_train.append(rows^)
            else:
                spec.listed_test.append(rows^)
        folds = 0
        return _CV_FOLDS
    raise Error(_param_words(owner, "cv", what, cv))


def meta_admit_more(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                    mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of a more kind (module note). Once per construction."""
    var packed = schema_words_staged_on(e, keys, values)
    var device_refusal = member_route_device_refusal(packed.device)
    if device_refusal.byte_length() > 0:
        raise Error(device_refusal)
    var given = schema_given(e, keys, values)
    var kind = e.kind
    var owner = e.name.copy()
    var cap = _cap(_final(e, given, "n_jobs"))
    var made = List[MetaNested]()
    var base = _final(e, given, "estimator")
    if base.kind != SCHEMA_VALUE_ESTIMATOR:
        if kind == META_SELF_TRAINING or kind == META_FROZEN:
            return _refused(kind, cap, _param_words(owner, "estimator", "an object implementing 'fit'", base), made,
                            nested)
        return _refused(kind, cap, _not_estimator(e, base), made, nested)
    _clone(_handle(base), made)
    var words = List[Float64]()
    var folds = 0
    var spec = MselSplitSpec()
    var refusal = String("")
    try:
        if kind == META_OVO:
            words = _ovo_words(e, made[0])
        elif kind == META_ECOC:
            words = _ecoc_words(e, given, made[0])
        elif kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
            if kind == META_CHAIN_REGRESSOR and _of_type(made[0], True):
                # a classifier (multioutput.py `_BaseChain.fit` hands any estimator its output's numbers)
                var unread = meta_numbered(made, 0)
                if unread.byte_length() > 0:
                    raise Error(unread)
            words = _chain_words(e, given, made[0], folds, spec)
        elif kind == META_SELF_TRAINING:
            words = _self_words(e, given, made[0])
        elif kind == META_FIXED_THRESHOLD:
            words = _fixed_words(e, given, made[0])
        elif kind == META_TUNED_THRESHOLD:
            words = _tuned_words(e, given, made[0], folds, spec)
        # FrozenEstimator: no settings words; its fitted copy is adopted after the construction
        # (core/member_state_ops.mojo `member_state_new_named`)
    except error:
        refusal = String(error)
    if refusal.byte_length() > 0:
        return _refused(kind, cap, refusal^, made, nested)
    var pairwise = kind == META_OVO and words[OVO_PAIRWISE] != 0.0
    var plan = _admitted(kind, 0.0, folds, cap, made, List[Float64](), List[Int](), words^, String(""), nested, spec)
    if pairwise:
        plan.params[META_PARAM_KIND_RENEW] = Float64(META_PARAM_PAIRWISE)
    return plan^


def _classifier_base(e: SchemaEstimator, nested: MetaNested, needs: Int) raises:
    """A classifier base with a native fit and `needs` (scikit-learn's HasMethods constraint), refused in words."""
    if not meta_nested_serves(nested, MEMBER_CAN_FIT | MEMBER_CAN_CLASSIFIER | needs, True):
        raise Error(_unserved(e, nested, String("the estimator must be a classifier with a native fit")
                              + (String(" and predict") if (needs & MEMBER_CAN_PREDICT) != 0 else String(""))))


def _ovo_words(e: SchemaEstimator, nested: MetaNested) raises -> List[Float64]:
    """OneVsOneClassifier: a classifier base, or a regressor, whose predictions `_predict_binary` reads; OVO_DECISION, its
    class's decision_function (`_predict_binary` reads it first); OVO_PAIRWISE, `meta_pairwise` (lane w983: such a base
    was refused)."""
    var regressor = _of_type(nested, False) and meta_nested_serves(nested, MEMBER_CAN_FIT | MEMBER_CAN_PREDICT, False)
    if not regressor:
        _classifier_base(e, nested, 0)
    var words: List[Float64] = [Float64(0.0), Float64(0.0)]
    if not regressor and _class_has(nested, "decision_function"):
        words[OVO_DECISION] = 1.0
    if meta_pairwise(nested.name, nested.plan.family, nested.plan.kind, nested.keys, nested.values):
        words[OVO_PAIRWISE] = 1.0
    return words^


def _ecoc_words(e: SchemaEstimator, given: SchemaGiven, nested: MetaNested) raises -> List[Float64]:
    """OutputCodeClassifier: a classifier with decision_function or predict_proba (scikit-learn's constraint),
    code_size a real > 0, random_state None or an int >= 0 (`boost_seed`'s words)."""
    var decision = _class_has(nested, "decision_function")
    if not decision and not _class_has(nested, "predict_proba"):
        raise Error("InvalidParameterError: The 'estimator' parameter of OutputCodeClassifier must be an object "
                    + "implementing 'fit' and 'decision_function' or an object implementing 'fit' and 'predict_proba'. "
                    + "Got " + nested.name + " instead.")
    _classifier_base(e, nested, 0)
    var size = _final(e, given, "code_size")
    if not _is_number(size) or _number(size) <= 0.0:
        raise Error(_param_words(e.name, "code_size", "a float in the range (0.0, inf)", size))
    var seed = boost_seed(_final(e, given, "random_state"))
    return [_number(size), seed_word_of(seed), 1.0 if decision else 0.0]


def _chain_words(e: SchemaEstimator, given: SchemaGiven, nested: MetaNested, mut folds: Int,
                 mut spec: MselSplitSpec) raises -> List[Float64]:
    """ClassifierChain / RegressorChain: a classifier (a regressor) with fit and predict, order None / 'random' / a
    list of the outputs, cv, chain_method (a classifier chain's: the first of its names the base's class has,
    `_check_response_method`), random_state."""
    var classifier = e.kind == META_CHAIN_CLASSIFIER
    if classifier:
        _classifier_base(e, nested, MEMBER_CAN_PREDICT)
    elif not meta_nested_serves(nested, MEMBER_CAN_FIT | MEMBER_CAN_PREDICT, False):
        raise Error(_unserved(e, nested, String("the estimator must be a regressor with a native fit and predict")))
    var order = _final(e, given, "order")
    var order_kind = 0
    var listed = List[Float64]()
    if order.kind == SCHEMA_VALUE_TEXT:
        if order.text != "random":
            raise Error(_param_words(e.name, "order", "an array-like, a str among {'random'} or None", order))
        order_kind = CHAIN_ORDER_RANDOM
    elif order.kind == SCHEMA_VALUE_NUMBERS or order.kind == SCHEMA_VALUE_ARRAY:
        order_kind = CHAIN_ORDER_GIVEN
        if schema_value_rank(order) > 1:
            # audit w550-a7a (the w560 rule: an array's rank reaches the admission; never read a matrix flat):
            # scikit-learn's `sorted(order) != list(range(n_outputs))` holds for any 2-D order
            raise Error("ValueError: invalid order")
        for i in range(len(order.numbers)):  # small-loop(the given order)
            var v = order.numbers[i]
            if v != Float64(Int(v)):
                raise Error("ValueError: invalid order")
            listed.append(v)
    elif order.kind != SCHEMA_VALUE_NONE:
        raise Error(_param_words(e.name, "order", "an array-like, a str among {'random'} or None", order))
    var cv = _cv_words(e.name, _final(e, given, "cv"), CHAIN_CV_WORDS, folds, spec)
    if cv != _CV_FOLDS:
        folds = 0
    var method = CHAIN_BY_PREDICT
    if classifier:
        var asked = _texts_of(_final(e, given, "chain_method"))
        var known: List[String] = ["predict", "predict_proba", "predict_log_proba", "decision_function"]
        for i in range(len(asked)):  # small-loop(the given names)
            var ok = False
            for j in range(len(known)):  # small-loop(the four methods)
                if asked[i] == known[j]:
                    ok = True
            if not ok:
                raise Error(_param_words(e.name, "chain_method", "an instance of 'list', an instance of 'tuple' or a "
                                         + "str among {'decision_function', 'predict', 'predict_log_proba', "
                                         + "'predict_proba'}", _final(e, given, "chain_method")))
        if len(asked) == 0:
            raise Error(_param_words(e.name, "chain_method", "a str or a list of str", _final(e, given, "chain_method")))
        var chosen = _response(e.name, nested, asked)
        if chosen == "predict_proba":
            method = CHAIN_BY_PROBA
        elif chosen == "predict_log_proba":
            method = CHAIN_BY_LOG_PROBA
        elif chosen == "decision_function":
            method = CHAIN_BY_DECISION
    var seed = boost_seed(_final(e, given, "random_state"))
    # CHAIN_CV: 0 cv=None, 1 folds, 2 'prefit' (ensemble/meta_more_run.mojo CHAIN_CV_PREFIT)
    var words: List[Float64] = [Float64(order_kind), seed_word_of(seed), Float64(cv), Float64(method),
                                Float64(len(listed))]
    for i in range(len(listed)):  # small-loop(the given order)
        words.append(listed[i])
    return words^


def _self_words(e: SchemaEstimator, given: SchemaGiven, nested: MetaNested) raises -> List[Float64]:
    """SelfTrainingClassifier: a classifier with predict_proba (each round reads it), threshold in [0, 1), criterion
    'threshold' or 'k_best', k_best an int >= 1, max_iter an int >= 0 or None."""
    _classifier_base(e, nested, 0)
    if not nested.has(MEMBER_CAN_PREDICT_PROBA):
        raise Error("AttributeError: '" + nested.name + "' object has no attribute 'predict_proba'")
    var threshold = _final(e, given, "threshold")
    if not _is_number(threshold) or _number(threshold) < 0.0 or _number(threshold) >= 1.0:
        raise Error(_param_words(e.name, "threshold", "a float in the range [0.0, 1.0)", threshold))
    var criterion = _final(e, given, "criterion")
    if not (_is_text(criterion, "threshold") or _is_text(criterion, "k_best")):
        raise Error(_param_words(e.name, "criterion", "a str among {'k_best', 'threshold'}", criterion))
    var k_best = _final(e, given, "k_best")
    if k_best.kind != SCHEMA_VALUE_INT or k_best.integer < 1:
        raise Error(_param_words(e.name, "k_best", "an int in the range [1, inf)", k_best))
    var max_iter = _final(e, given, "max_iter")
    var iterations = -1
    if max_iter.kind == SCHEMA_VALUE_INT and max_iter.integer >= 0:
        iterations = Int(max_iter.integer)
    elif max_iter.kind != SCHEMA_VALUE_NONE:
        raise Error(_param_words(e.name, "max_iter", "an int in the range [0, inf) or None", max_iter))
    return [_number(threshold), 1.0 if _is_text(criterion, "k_best") else 0.0, Float64(k_best.integer),
            Float64(iterations)]


def _response_words(e: SchemaEstimator, given: SchemaGiven, nested: MetaNested) raises -> Float64:
    """A threshold classifier's response_method: 'auto' the first of predict_proba, decision_function the base's class
    has; a named one must exist (`_check_response_method`'s AttributeError)."""
    var asked = _final(e, given, "response_method")
    var names = List[String]()
    if _is_text(asked, "auto"):
        names = ["predict_proba", "decision_function"]
    elif _is_text(asked, "predict_proba") or _is_text(asked, "decision_function"):
        names.append(asked.text.copy())
    else:
        raise Error(_param_words(e.name, "response_method", "a str among {'auto', 'decision_function', "
                                 + "'predict_proba'}", asked))
    var chosen = _response(e.name, nested, names)
    return Float64(MORE_RESPONSE_PROBA if chosen == "predict_proba" else MORE_RESPONSE_DECISION)


def _fixed_words(e: SchemaEstimator, given: SchemaGiven, nested: MetaNested) raises -> List[Float64]:
    """FixedThresholdClassifier: a classifier with predict_proba or decision_function, threshold 'auto' or a real,
    pos_label (its class code from the fit-time admission), response_method."""
    _classifier_base(e, nested, 0)
    var threshold = _final(e, given, "threshold")
    var auto = _is_text(threshold, "auto")
    if not auto and not _is_number(threshold):
        raise Error(_param_words(e.name, "threshold", "a str among {'auto'} or an instance of 'float'", threshold))
    var pos = _final(e, given, "pos_label")
    if not (pos.kind == SCHEMA_VALUE_NONE or _is_number(pos) or pos.kind == SCHEMA_VALUE_TEXT
            or pos.kind == SCHEMA_VALUE_BOOL):
        raise Error(_param_words(e.name, "pos_label", "an instance of 'float', an instance of 'str', an instance of "
                                 + "'bool' or None", pos))
    var response = _response_words(e, given, nested)
    return [1.0 if auto else 0.0, 0.0 if auto else _number(threshold), 0.0 if pos.kind == SCHEMA_VALUE_NONE else 1.0,
            response]


def _tuned_words(e: SchemaEstimator, given: SchemaGiven, nested: MetaNested, mut folds: Int,
                 mut spec: MselSplitSpec) raises -> List[Float64]:
    """TunedThresholdClassifierCV: the base as FixedThresholdClassifier's, scoring a scorer name (`_CurveScorer` hands its
    metric the labels each threshold gives, a metric of probabilities or decision values too), thresholds an int >= 1 or
    a list, cv None / an int / a splitter, refit, store_cv_results, random_state."""
    _classifier_base(e, nested, 0)
    var response = _response_words(e, given, nested)
    var scoring = _final(e, given, "scoring")
    if scoring.kind != SCHEMA_VALUE_TEXT and scoring.kind != SCHEMA_VALUE_ESTIMATOR:
        raise Error("NotImplementedError: mojolearn: TunedThresholdClassifierCV takes scoring as a scorer name (one of "
                    + "get_scorer_names()) or make_scorer(..) of a Mojolearn metric, got " + schema_repr(scoring)
                    + " (a Python callable does not run in the core)")
    # a make_scorer's metric, sign and keywords (lane w1073); its response_method is not read, as scikit-learn's
    # `_CurveScorer.from_scorer` replaces it with this estimator's
    var resolved = msel_scorer_spec_resolve(msel_named_scorer(scoring.text) if scoring.kind == SCHEMA_VALUE_TEXT
                                            else msel_scorer_spec_of_handle(Int(scoring.handles[0])))
    if resolved.refusal.byte_length() > 0:
        raise Error(resolved.refusal)
    if resolved.avg_none:
        raise Error("ValueError: " + e.name + "'s scoring gives one number a threshold, and " + resolved.shown
                    + " gives one a label; pass another average")
    var code = msel_scorer_code(resolved.name, False)
    if code < 0:
        raise Error("NotImplementedError: mojolearn: the scorer " + resolved.shown + " has no native scorer row")
    var row = msel_scorer_row(code)  # (a metric of scores reads the labels' numbers: `_fit_tuned`)
    var positive = 2.0 if resolved.pos_given else (
        1.0 if msel_scorer_positive_kind(row) == SCORER_POSITIVE_LABEL_ONE else 0.0)
    var thresholds = _final(e, given, "thresholds")
    var count = -1
    var listed = List[Float64]()
    if thresholds.kind == SCHEMA_VALUE_INT:
        if thresholds.integer < 1:
            raise Error(_param_words(e.name, "thresholds", "an int in the range [1, inf) or an array-like", thresholds))
        count = Int(thresholds.integer)
    elif thresholds.kind == SCHEMA_VALUE_NUMBERS or thresholds.kind == SCHEMA_VALUE_ARRAY:
        if schema_value_rank(thresholds) > 1:
            # audit w550-a7a (the w560 rule: never read a matrix flat): scikit-learn compares each score with each
            # candidate, so a candidate that is a row is no threshold
            raise Error("ValueError: TunedThresholdClassifierCV's thresholds are an int or a 1-D array-like of "
                        + "candidate thresholds, got an array of " + String(schema_value_rank(thresholds))
                        + " dimensions")
        if len(thresholds.numbers) == 0:
            # audit w550-a7a: scikit-learn's fit takes the argmax over no candidate (numpy's words); the fit would
            # read past an empty list here
            raise Error("ValueError: attempt to get argmax of an empty sequence")
        for i in range(len(thresholds.numbers)):  # small-loop(the given thresholds)
            listed.append(thresholds.numbers[i])
    else:
        raise Error(_param_words(e.name, "thresholds", "an int in the range [1, inf) or an array-like", thresholds))
    var refit = _final(e, given, "refit")
    if refit.kind != SCHEMA_VALUE_BOOL:
        raise Error(_param_words(e.name, "refit", "an instance of 'bool' or an instance of 'numpy.bool'", refit))
    var seed = boost_seed(_final(e, given, "random_state"))
    var cv = _final(e, given, "cv")
    var cv_kind = TUN_CV_FOLDS
    if cv.kind == SCHEMA_VALUE_FLOAT:
        # audit w550-a7a: scikit-learn's `_fit`: a float in (0, 1) is StratifiedShuffleSplit(n_splits=1,
        # test_size=cv, random_state=random_state), made here as the library's splitter spec (its sides are the
        # splitter's own body; random_state None is seed 0, as every unseeded fit: AGENTS.md "Unseeded calls")
        if not (cv.number > 0.0 and cv.number < 1.0):
            raise Error(_param_words(e.name, "cv", TUNED_CV_WORDS, cv))
        spec = MselSplitSpec()
        spec.kind = MSEL_SPEC_STRATIFIED_SHUFFLE
        spec.k = 1
        spec.test = MselSizeWord(MSEL_SIZE_REAL, 0, cv.number, 64, schema_repr(cv))
        spec.train = msel_size_none()
        spec.seed = MselSeed(UInt64(seed), False)
        spec.route = meta_route_entries().split
        folds = 0
        cv_kind = TUN_CV_SPLIT
    elif _cv_words(e.name, cv, TUNED_CV_WORDS, folds, spec) == _CV_PREFIT:
        # cv='prefit': refit must be False and the estimator fitted, both refused by the fit in scikit-learn's words
        # (ensemble/ensemble_member.mojo `_fit_tuned`); the fitted copy is adopted at the construction
        # (core/member_host_params.mojo `member_host_adopt_fitted`)
        cv_kind = TUN_CV_PREFIT
    var store = _final(e, given, "store_cv_results")
    if store.kind != SCHEMA_VALUE_BOOL:
        raise Error(_param_words(e.name, "store_cv_results", "an instance of 'bool' or an instance of 'numpy.bool'",
                                 store))
    var words: List[Float64] = [Float64(code), response, Float64(count), Float64(cv_kind), Float64(folds),
                                1.0 if refit.integer != 0 else 0.0, 1.0 if store.integer != 0 else 0.0,
                                seed_word_of(seed), positive, Float64(len(listed))]
    for i in range(len(listed)):  # small-loop(the given thresholds)
        words.append(listed[i])
    var opts = resolved.opts
    opts.pos_given = resolved.pos_given  # (its class code comes from the fit-time admission: `_more_fit_words`)
    var weights = List[Int32]()
    if resolved.weights.kind != SCHEMA_VALUE_NONE:
        msel_scorer_weights_into(resolved.weights, weights, opts)
    msel_scorer_group_words(words, code, -1, opts, weights)
    return words^


# ------------------------------------------------------------ THE FIT-TIME ADMISSION


def _given_value(entry: MemberStatePtr, name: String) -> SchemaValue:
    """The state's named value `name` (None when not given: the schema's default of pos_label)."""
    ref record = entry[].record
    for i in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[i] == name:
            return record.values[i].copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def meta_more_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int) raises -> MetaAdmitFit:
    """THE FIT-TIME ADMISSION of a threshold classifier (module note): the fit's labels ENCODED ONCE (the C owner's fit
    takes the codes), then [pos_label's class code, the class code of the label 1] (-2: no such class) and each class's
    repr written into the state (ensemble/ensemble_member.mojo `meta_state_more_fit`). Class codes given (`classes` >
    0) are their own labels. Once per fit: one encode, one compare per class. Labels in a hand-off slot (lane w1090i: a
    session's y for a FixedThresholdClassifier, ensemble/ensemble_member.mojo `_fit_slot_bit`) are coded where they lie,
    into a slot `fit` owns, as a search's are."""
    var fit = MetaAdmitFit()
    if classes == MEMBER_CLASSES_LABELS and member_is_handoff(y):
        var view = y
        var labels = handed_labels(entry[].plan.route, view, entry[].record.name, fit.left)
        fit.labels.append(labels^)
        fit.there = view
        fit.rows = y.rows
        fit.outputs = 1
        _more_semi(entry, fit.labels[0])
    elif classes == MEMBER_CLASSES_LABELS and y.given():
        meta_admit_encode(y, entry[].record.name, fit)
        _more_semi(entry, fit.labels[0])
    _more_classes(entry, fit, classes)
    return fit^


def _more_semi(entry: MemberStatePtr, labels: MemberLabels) raises:
    """A threshold classifier over an estimator that reads the label -1 as no label, whose y holds it (lane w973): refused,
    as that estimator knows one class of a binary y (`meta_semi_binary_refusal`). A calibration of one in between answers
    both of y's classes and is told where -1 is. Two compares for a leaf estimator, once per fit."""
    var holder = 0
    var semi = meta_plan_semi(meta_state_first_plan(entry[].state), holder)
    if semi == SEMI_NONE or (Int(entry[].plan.params[0]) == META_TUNED_THRESHOLD
                             and len(meta_state_prefit_classes(entry[].state)) > 0):
        return  # (cv='prefit' fits nothing: -1 is one more label its scorer compares)
    if semi == SEMI_CALIBRATED:
        meta_plan_search_kept(holder, meta_unlabelled_kept(labels))
    elif meta_unlabelled_class(labels) >= 0:
        raise Error(meta_semi_binary_refusal(labels.count()))


def meta_more_over_search(entry: MemberStatePtr, y: MemberMatrix, classes: Int, mut fit: MetaAdmitFit) raises:
    """`meta_more_renew` of a threshold classifier whose estimator is a search or a carrier of one (lane w965a), or that a
    frozen classifier below marks (lane w971): `fit` holds the labels the admission before this one encoded, which for a
    FixedThresholdClassifier over a search over a frozen classifier are that classifier's (scikit-learn: `classes_` is
    estimator_'s, and pos_label names one of them); none yet: encoded here. y itself must hold at most two classes, as
    every fit of these kinds asks. Once per such fit: one encode more for a FixedThresholdClassifier over a search."""
    if classes == MEMBER_CLASSES_LABELS and y.given():
        var holder = 0
        if not fit.encoded():
            meta_admit_encode(y, entry[].record.name, fit)
            _more_semi(entry, fit.labels[0])
        elif (Int(entry[].plan.params[0]) == META_FIXED_THRESHOLD
              or meta_plan_semi(meta_state_first_plan(entry[].state), holder) != SEMI_NONE):
            var own = MetaAdmitFit()
            meta_admit_encode(y, entry[].record.name, own)
            _more_semi(entry, own.labels[0])
            if own.classes() > 2:
                raise Error("ValueError: Only binary classification is supported. Unknown label type: multiclass")
    _more_classes(entry, fit, classes)


def _more_classes(entry: MemberStatePtr, mut fit: MetaAdmitFit, classes: Int) raises:
    """A threshold classifier's `classes_` are its estimator's (scikit-learn's BaseThresholdClassifier.classes_), so over a
    frozen classifier, or an estimator given fitted with cv='prefit', of other classes than y's the fit's labels become
    that one's, and pos_label names one of them (lane w971). `fit`'s codes stay y's own: a FixedThresholdClassifier's fit
    reads none, and a TunedThresholdClassifierCV scores the labels each threshold gives, the estimator's, against y's
    among the classes of both (`meta_state_class_places`), a scorer's positive label 1 being one of the estimator's. Then
    the words of `_more_fit_words`. A length test and a compare for a leaf estimator, once per fit."""
    var tuned = Int(entry[].plan.params[0]) == META_TUNED_THRESHOLD
    var base = MemberPlan()
    var known = meta_state_base_answers(entry[].state, base)
    var prefit = tuned and len(known) == 0
    if prefit:
        known = meta_state_prefit_classes(entry[].state)
        prefit = len(known) > 0
    if len(known) != 1 or len(fit.labels) != 1 or meta_same_classes(known[0], fit.labels[0]):
        if prefit:
            meta_state_class_places(entry[].state, List[Int](), List[Int]())  # (an earlier fit's)
        _more_fit_words(entry, fit, classes)
        return
    if fit.labels[0].count() > 2:
        raise Error("ValueError: Only binary classification is supported. Unknown label type: multiclass")
    if (base.family == MEMBER_FAMILY_ENSEMBLE and Int(base.params[0]) == META_PIPE_CLASSIFIER
            and not msel_keeps_classes(base) and (Int(base.params[META_PARAM_KIND_RENEW]) & META_PARAM_RENEW_ALONE) == 0):
        raise Error(meta_frozen_refusal(entry[].record.name, "another step of its Pipeline reads y as those classes"))
    if not tuned:
        fit.labels[0] = known[0].copy()
        _more_fit_words(entry, fit, classes)
        return
    if known[0].count() != 2:
        raise Error("ValueError: Expected 'estimator' to be a binary classifier. Got " + String(known[0].count())
                    + " classes instead.")
    var kept = List[Int]()
    var places = List[Int]()
    var scored = MetaAdmitFit()
    meta_places_among(known[0], fit.labels[0], entry[].record.name, kept, places, scored.labels)
    meta_state_class_places(entry[].state, kept, places)
    fit.labels[0] = known[0].copy()
    _more_fit_words(entry, scored, classes, member_label_one_word(known[0]) >= 0.0)


def _more_fit_words(entry: MemberStatePtr, fit: MetaAdmitFit, classes: Int, one: Bool = True) raises:
    """The words `meta_more_renew` writes, from the fit's encoded labels, or from `classes` class codes given. `one`: the
    label 1 among them is a class of the estimator's, so a scorer may take it as its positive label. After the two class
    codes, each class's label as a number and its kind (SCORER_LABEL_*), which a metric of scores reads the labels as."""
    var words: List[Float64] = [-2.0, -2.0]
    var shown = List[String]()
    var pos = _given_value(entry, String("pos_label"))
    # (lane w1073: TunedThresholdClassifierCV has no pos_label of its own; its scorer's, where make_scorer was given one)
    var scoring = _given_value(entry, String("scoring"))
    var scored = scoring.kind == SCHEMA_VALUE_ESTIMATOR and len(scoring.handles) > 0
    if scored:
        var resolved = msel_scorer_spec_resolve(msel_scorer_spec_of_handle(Int(scoring.handles[0])))
        scored = resolved.pos_given
        pos = resolved.pos.copy()
    if fit.encoded():
        ref labels = fit.labels[0]
        for c in range(labels.count()):  # small-loop(the fit's classes)
            var form = SCORER_LABEL_NUMBER
            words.append(member_label_number(labels, c, form))
            words.append(Float64(form))
            if labels.is_text():
                var item = labels.text_item(c)
                var text = String(StringSlice(unsafe_from_utf8=Span(item)))
                if pos.kind == SCHEMA_VALUE_TEXT and pos.text == text:
                    words[0] = Float64(c)
                shown.append("'" + text + "'")
                continue
            var value: Float64
            if labels.dtype == MEMBER_I64:
                var exact = bitcast[DType.int64](labels.words[c])
                value = Float64(exact)
                shown.append(String(exact))
            else:
                value = bitcast[DType.float64](labels.words[c])
                shown.append(String(value))
            if (_is_number(pos) and _number(pos) == value) or (pos.kind == SCHEMA_VALUE_BOOL
                                                               and Float64(pos.integer) == value):
                words[0] = Float64(c)
            if value == 1.0 and one:
                words[1] = Float64(c)
    elif classes > 0:
        for c in range(classes):  # small-loop(the fit's classes: their codes are their labels)
            words.append(Float64(c))
            words.append(Float64(SCORER_LABEL_NUMBER))
            shown.append(String(c))
            if (_is_number(pos) and _number(pos) == Float64(c)) or (pos.kind == SCHEMA_VALUE_BOOL
                                                                    and Int(pos.integer) == c):
                words[0] = Float64(c)
        if classes > 1:
            words[1] = 1.0
    if scored and words[0] < 0.0:
        var among = String("")
        for c in range(len(shown)):  # small-loop(the classes)
            among += ("" if c == 0 else ", ") + shown[c]
        raise Error("ValueError: pos_label=" + schema_repr(pos) + " is not a valid label. It should be one of [" + among + "]")
    meta_state_more_fit(entry[].state, words^, shown^)
