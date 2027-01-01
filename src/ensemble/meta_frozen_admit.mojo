# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FROZEN CLASSIFIER'S CLASSES INSIDE A META-ESTIMATOR (lane w971): the one comparison of the classes a frozen
classifier was fitted on with the classes of the y a meta-estimator hands it, and what each kind makes of a difference.

A FrozenEstimator's fit does nothing (scikit-learn 1.9.1 frozen/_frozen.py), so it answers the classes it was fitted on
whatever y holds. Every meta-estimator here runs on class codes and reads class c of a nested classifier as class c of its
own fit, so the two lists of classes are compared once per fit, before any member is fitted, wherever a frozen classifier
stands: directly, at the end of a Pipeline, below a search, a self-training or a threshold classifier, or in a
meta-estimator inside another. Nothing here runs for a meta-estimator over no frozen classifier: its plan has no mark
(ensemble/meta_admit_named.mojo `_carrier_marked`), and a mark is one compare.

WHERE THE CLASSES ARE THE SAME, as labels or as the codes scikit-learn hands the estimator, class c is class c. Where they
are not, the answer is scikit-learn 1.9.1's, read in its source:

  VotingClassifier       hands codes (_voting.py `fit`). voting='soft' averages the estimators' columns, whatever they are
                         named (`_collect_probas`): as many columns as y has classes, or NumPy refuses. voting='hard'
                         counts the labels predicted as codes (`np.bincount`) and decodes the winner: labels among the
                         codes, or the decoder refuses.
  BaggingClassifier      hands codes (_bagging.py `_validate_y`). `_parallel_predict_proba` adds the columns in place when
                         there are as many as classes, else at the codes classes_ names; without predict_proba each
                         predicted label is a code.
  StackingClassifier     hands codes. An estimator's columns are features, whatever they are named, but as many at a
                         predict as cross_val_predict laid out at the fit (_validation.py `_enforce_prediction_order`: y's
                         classes); by predict the feature is the label itself, where it is y's own label too. The final
                         estimator's labels are codes to decode, its probabilities handed out as it answers them.
  OneVsRestClassifier, OutputCodeClassifier, OneVsOneClassifier   hand 0 and 1 and read the decision value, or the
                         probability of the second class (multiclass.py `_predict_binary`), whatever the classes are
                         named: the second of three or more too (a decision value is then a row of them, whose raveled
                         column fits no row: refused). A OneVsOne also counts a vote where the label predicted is 0 or 1
                         (`_ovr_decision_function`).
  CalibratedClassifierCV hands y as given and looks each class of the estimator up among y's (calibration.py
                         `_fit_calibrator`): another class is refused there; some of y's classes are each calibrated
                         against their own, the rest have probability 0 (ensemble/ensemble_member.mojo
                         `_cal_some_classes`).
  SelfTrainingClassifier hands y as given; transduction_ holds y's labels and the ones predicted, in y's type, classes_
                         are the estimator's (_self_training.py).
  FixedThresholdClassifier, TunedThresholdClassifierCV   hand y as given; classes_ are the estimator's, and the tuned
                         threshold's scorer compares the estimator's labels with y's (_classification_threshold.py).
  MultiOutputClassifier, ClassifierChain   hand each column of y as given and answer what the estimators answer.

Refused where scikit-learn raises, and when it does: a hard vote's or a final estimator's whole-number label that is no
code of y's is refused at a predict it decides (a negative one at a predict that counts it), and answered over where it
does not. Refused at the fit where every predict raises there: such an estimator's text labels, or labels of a float type
that are no codes. A MultiOutputClassifier over a meta-estimator over one has a plan for each output
(ensemble/meta_admit_named.mojo `_outputs_renew`); a ClassifierChain over a search over one hands it each output's labels.

SECOND BINARY: compiled into the C library only (it reads the plan store); no state of its own. Cost: once per fit of a
marked meta-estimator, a locked read and a locked write per level and one per nested meta-estimator; nothing per row.
"""
from std.memory import bitcast
from core.abi.abi_core import MemberPlan, MemberMatrix, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION
from core.member_dtypes import MEMBER_I64
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_labels import member_labels_encode_unlabeled
from core.member_labels_types import MemberLabels
from core.meta_words import (
    MetaAdmitFit, meta_carrier_renews, meta_carrier_compares, META_PARAM_COUNT, META_PARAM_KIND_RENEW,
    META_PARAM_RENEW_ALONE, META_PARAM_RENEW_FROZEN, META_PIPE_CLASSIFIER, META_OVO, META_ECOC,
    META_SELF_TRAINING, META_FIXED_THRESHOLD, META_TUNED_THRESHOLD, META_CHAIN_CLASSIFIER, meta_unlabelled_class,
    meta_labels_without,
)
from ensemble.ensemble_member import (
    META_VOTE_CLASSIFIER, META_STACK_CLASSIFIER, META_BAG_CLASSIFIER, META_OVR, META_CALIBRATED, meta_plan_parts,
    meta_plan_frozen_answers, meta_plan_frozen_write, meta_plan_given_member, frozen_codes_within,
    frozen_codes_counted,
)
from ensemble.meta_admit import meta_admit_encode, meta_admit_encode_outputs
from ensemble.meta_admit_vote import meta_same_classes, meta_classes_as, meta_frozen_refusal
from xtrees.trees_meta_vote_run import STACK_PREDICT

#: What a nested frozen classifier's classes are to the meta-estimator around it.
comptime FROZEN_IN_PLACE = 0  # its class c is read as class c of the fit
comptime FROZEN_BY_VALUE = 1  # its labels are read as numbers: class codes, or a stack's feature
comptime FROZEN_AMONG = 2     # the fit runs on the classes of both
comptime FROZEN_SOME = 3      # its classes must be some of y's: their places and their labels are kept

#: How many meta-estimators deep the comparison walks, as the renewal of nested searches does.
comptime _FROZEN_DEPTH = 16


def meta_frozen_compares(kind: Int) -> Bool:
    """Whether a fit of `kind` compares a frozen classifier below it through its mark (`_carrier_marked`). The others
    compare them in the admission every fit of theirs has (MultiOutputClassifier, a Pipeline, FixedThresholdClassifier) or
    in the fit itself (ClassifierChain). A few compares, once per construction."""
    return (_codes_down(kind) or _binary_down(kind) or kind == META_CALIBRATED or kind == META_SELF_TRAINING
            or kind == META_TUNED_THRESHOLD)


def meta_frozen_below(plan: MemberPlan) -> Bool:
    """Whether an estimator fitted on `plan` answers a frozen classifier's classes (`meta_plan_frozen_answers`). Once per
    nested estimator of the kinds above, at a construction. Never raises."""
    try:
        return len(meta_plan_frozen_answers(plan)) == 1
    except:
        return False


def meta_code_labels(k: Int) -> MemberLabels:
    """The class codes 0 .. k-1 as labels: what scikit-learn's label encoder hands an estimator."""
    var words = List[UInt64](capacity=k)
    for c in range(k):  # small-loop(the classes)
        words.append(UInt64(c))
    return MemberLabels(MEMBER_I64, words^)


def meta_places_among(known: MemberLabels, handed: MemberLabels, name: String, mut kept: List[Int],
                      mut places: List[Int], mut both: List[MemberLabels]) raises:
    """The classes of `handed` and of `known` (a frozen classifier's) in one sorted list `both`: `kept` its length and the
    place of each of `known`'s in it, `places` the place of each of `handed`'s. `known`'s own order when `handed` has no
    other class. Refused when one is text and the other numbers, which scikit-learn cannot hold in one array. One merge of
    the classes, once per fit (`meta_classes_as`, the one body)."""
    var table = MetaAdmitFit()
    table.labels.append(handed.copy())
    for c in range(handed.count()):  # small-loop(the classes: a table of one row a class)
        table.codes.append(Int32(c))
    table.rows = handed.count()
    var scored = known.copy()
    var held = List[Int]()
    if not meta_classes_as(known, table, scored, held):
        raise Error("ValueError: mojolearn: " + name + ": y must hold classes the frozen estimator was fitted on")
    if len(held) == 0:
        for c in range(known.count()):  # small-loop(the classifier's classes, each its own place)
            held.append(c)
    kept = List[Int](capacity=len(held) + 1)
    kept.append(scored.count())
    kept.extend(held^)
    places = List[Int](capacity=len(table.codes))
    for c in range(len(table.codes)):  # small-loop(the handed classes)
        places.append(Int(table.codes[c]))
    both = List[MemberLabels]()
    both.append(scored^)


def meta_labels_as(labels: MemberLabels, like: MemberLabels, mut where: List[Int]) -> MemberLabels:
    """The classes `labels` (a frozen classifier's, sorted) in the type of `like`, y's: scikit-learn's transduction_ is a
    copy of y into which the predicted labels are written, so a whole-number y cuts a predicted 0.5 to 0, as NumPy's
    assignment does; classes cut to one are one, and `where[c]` is what class c of `labels` became. Once per such fit."""
    where = List[Int](capacity=labels.count())
    if labels.is_text() or labels.dtype == like.dtype:
        for c in range(labels.count()):  # small-loop(the classes)
            where.append(c)
        return labels.copy()
    var words = List[UInt64](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the classes)
        var word: UInt64
        if like.dtype == MEMBER_I64:
            word = bitcast[DType.uint64](Int64(Int(bitcast[DType.float64](labels.words[c]))))
        else:
            word = bitcast[DType.uint64](Float64(bitcast[DType.int64](labels.words[c])))
        var at = -1
        for e in range(len(words)):  # small-loop(the classes made so far)
            if words[e] == word:
                at = e
        if at < 0:
            at = len(words)
            words.append(word)
        where.append(at)
    return MemberLabels(like.dtype, words^)


@always_inline
def _codes_down(kind: Int) -> Bool:
    """The kinds that hand their estimators a label encoder's codes. Three compares."""
    return kind == META_VOTE_CLASSIFIER or kind == META_BAG_CLASSIFIER or kind == META_STACK_CLASSIFIER


@always_inline
def _binary_down(kind: Int) -> Bool:
    """The kinds that hand their estimators 0 and 1. Three compares."""
    return kind == META_OVR or kind == META_OVO or kind == META_ECOC


def _place_or_value(within: Bool, name: String) raises -> Int:
    if not within:
        raise Error(meta_frozen_refusal(name, "it reads the labels its estimators predict as the codes 0, 1, .. of y's "
                                              + "classes, and the frozen estimator answers labels that are none"))
    return FROZEN_BY_VALUE


def _frozen_rule(kind: Int, flag: Float64, marks: Int, method: Int, mask: Int, k: Int, known: MemberLabels,
                 name: String) raises -> Int:
    """What a kind makes of a frozen classifier whose classes `known` are not those of its y, which has `k` (the module
    note): one of the FROZEN_* words, or its refusal. `flag`, `marks`: its NEW words 2 and 3;
    `method`: a stacked member's method, -1 for the final estimator; `mask`: the nested estimator's."""
    var count = known.count()
    if kind == META_VOTE_CLASSIFIER:
        if flag == 0.0:
            return _place_or_value(frozen_codes_counted(known, k), name)
        if count == k:
            return FROZEN_IN_PLACE
        raise Error(meta_frozen_refusal(name, "voting='soft' averages its estimators' probabilities column by column"))
    if kind == META_BAG_CLASSIFIER:
        if count == k and (mask & MEMBER_CAN_PREDICT_PROBA) != 0:
            return FROZEN_IN_PLACE
        return _place_or_value(frozen_codes_within(known, k), name)
    if kind == META_STACK_CLASSIFIER:
        if method == STACK_PREDICT:
            if known.is_text():
                raise Error(meta_frozen_refusal(name, "it stacks the labels the estimator predicts, and texts are no "
                                                      + "features"))
            return FROZEN_BY_VALUE
        if method >= 0 and count == k:
            return FROZEN_IN_PLACE
        if method < 0:
            return _place_or_value(frozen_codes_counted(known, k), name)
        raise Error(meta_frozen_refusal(name, "it stacks one column a class of y"))
    if _binary_down(kind):
        if count < 2 or (count > 2 and (mask & MEMBER_CAN_DECISION) != 0):
            raise Error("ValueError: mojolearn: " + name + " fits its estimators on y written as 0 and 1 and reads one "
                        + "value a row of each, and the frozen estimator was fitted on " + String(count) + " classes: "
                        + ("it has no second class" if count < 2 else "its decision_function answers a column a class"))
        return FROZEN_BY_VALUE if kind == META_OVO or count > 2 else FROZEN_IN_PLACE
    if kind == META_SELF_TRAINING:
        return FROZEN_AMONG
    if kind == META_TUNED_THRESHOLD:
        if count != 2:
            raise Error("ValueError: Expected 'estimator' to be a binary classifier. Got " + String(count)
                        + " classes instead.")
        return FROZEN_AMONG
    if kind == META_FIXED_THRESHOLD or kind == META_CHAIN_CLASSIFIER:
        return FROZEN_IN_PLACE  # (its classes are its estimator's: compared by the kind around it, a chain's by its fit)
    if kind == META_PIPE_CLASSIFIER and (marks & (META_PARAM_RENEW_ALONE | META_PARAM_RENEW_FROZEN)) != 0:
        # (so are a Pipeline's its last step's, which alone reads y; or is frozen itself, the others fitted on y's own)
        return FROZEN_IN_PLACE
    if kind == META_CALIBRATED:
        if count >= 2 and count < k:
            return FROZEN_SOME
        raise Error(meta_frozen_refusal(name, "it calibrates each class of the frozen estimator against the same class of "
                                              + "y"))
    raise Error(meta_frozen_refusal(name, "it reads its estimator's answers as the classes of y, one for one"))


struct _Level(Copyable, Movable):
    """One meta-estimator of the walk: its plan store entry, its kind, its NEW words 2 and 3, whether the y it is handed is
    codes, and the classes that y's codes stand for."""
    var handle: Int
    var kind: Int
    var flag: Float64
    var marks: Int
    var coded: Bool
    var names: MemberLabels

    def __init__(out self, handle: Int, kind: Int, flag: Float64, marks: Int, coded: Bool, var names: MemberLabels):
        self.handle = handle
        self.kind = kind
        self.flag = flag
        self.marks = marks
        self.coded = coded
        self.names = names^


def meta_frozen_admit(plan: MemberPlan, handle: Int, names: List[MemberLabels], owner: String) raises -> Bool:
    """THE COMPARISON of a fit (the module note): `plan` the meta-estimator's NEW words, `handle` the plan store entry its
    fit reads (its own, or the copy this fit renews), `names` the classes of this fit's y (one list; none: a fit on class
    codes, whose labels nobody knows, so class c is class c and another count is refused by the frozen classifier's own
    fit). Walks down the marked meta-estimators, a work list and no recursion, and writes what each reads by value and the
    classes of both into its entry (`meta_plan_frozen_write`), over whatever an earlier fit wrote. `owner` names the
    meta-estimator in a refusal. After the searches below were admitted for this fit, whose classes their entries hold.
    Answers whether any level reads its frozen classifier otherwise than class c as class c."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT:
        return False
    var known_y = len(names) == 1
    var any_words = False
    var level = List[_Level]()
    level.append(_Level(handle, Int(plan.params[0]), plan.params[2], Int(plan.params[META_PARAM_KIND_RENEW]), False,
                        names[0].copy() if known_y else meta_code_labels(0)))
    for _ in range(_FROZEN_DEPTH):  # small-loop(the meta-estimators one inside another)
        if len(level) == 0:
            return any_words
        var below = List[_Level]()
        for i in range(len(level)):  # small-loop(the meta-estimators of one depth)
            any_words = _level_admit(level[i], known_y, owner, below) or any_words
        level = below^
    raise Error("ValueError: mojolearn core C API: " + owner + " nests meta-estimators over a frozen estimator more than "
                + String(_FROZEN_DEPTH) + " deep")


def _level_admit(at: _Level, known_y: Bool, owner: String, mut below: List[_Level]) raises -> Bool:
    """One meta-estimator of `meta_frozen_admit`'s walk; the marked ones it nests are appended to `below`. Answers whether
    its words say anything."""
    var parts = meta_plan_parts(at.handle)
    var reads = List[List[MemberLabels]]()
    var any_read = False
    var kept = List[Int]()
    var places = List[Int]()
    var binary = _binary_down(at.kind)
    var coded = not binary and (at.coded or _codes_down(at.kind))
    var names = meta_code_labels(2) if binary else at.names.copy()
    # the class of y's codes that is the label -1, no label to a self-training handed y as given: none of the classes it
    # hands on (where it is among the codes, their placing takes it out: `places`)
    var mark = meta_unlabelled_class(names) if at.kind == META_SELF_TRAINING and not coded else -1
    if mark >= 0:
        names = meta_labels_without(names, mark)
    var k = names.count()
    for u in range(len(parts.plans)):  # small-loop(the nested estimators)
        reads.append(List[MemberLabels]())
        ref nested = parts.plans[u]
        if nested.family != MEMBER_FAMILY_ENSEMBLE or len(nested.params) != META_PARAM_COUNT or not parts.owns(u):
            continue
        if meta_carrier_renews(nested) or meta_carrier_compares(nested):
            below.append(_Level(Int(nested.params[1]), Int(nested.params[0]), nested.params[2],
                                Int(nested.params[META_PARAM_KIND_RENEW]), coded, names.copy()))
        if not (known_y or binary):
            continue
        if at.kind == META_PIPE_CLASSIFIER and u != len(parts.plans) - 1:
            continue  # (a transformer step)
        if at.kind == META_STACK_CLASSIFIER and meta_plan_given_member(at.handle, u):
            continue  # (cv='prefit' stacks what its estimators answer, by their own classes: `_fit_stack_prefit`)
        var known = meta_plan_frozen_answers(nested)
        if len(known) != 1:
            continue
        var method = -1
        if at.kind == META_STACK_CLASSIFIER and u < len(parts.stack_kinds):
            method = parts.stack_kinds[u]
        # as labels or, where codes are handed down, as codes; a stack by predict takes the labels for its feature, so y's
        # own labels are not its codes there (lane w971a: 0 and 1 were stacked for a frozen classifier's 3 and 8)
        if mark < 0 and ((meta_same_classes(known[0], names) and method != STACK_PREDICT) or (
                coded and meta_same_classes(known[0], meta_code_labels(k)))):
            continue
        var how = _frozen_rule(at.kind, at.flag, at.marks, method, parts.masks[u], k, known[0], owner)
        if how == FROZEN_BY_VALUE:
            reads[u].append(known[0].copy())
            any_read = True
        elif how == FROZEN_AMONG or how == FROZEN_SOME:
            var both = List[MemberLabels]()
            var handed = meta_code_labels(k) if coded else names.copy()
            if at.kind == META_SELF_TRAINING and not known[0].is_text() and not handed.is_text():
                # its rounds write the labels the classifier predicts into a y of y's type (`meta_labels_as`)
                var where = List[Int]()
                var written = meta_labels_as(known[0], handed, where)
                meta_places_among(written, handed, owner, kept, places, both)
                var spread = List[Int](capacity=len(where) + 1)
                spread.append(kept[0])
                for c in range(len(where)):  # small-loop(the classifier's classes)
                    spread.append(kept[1 + where[c]])
                kept = spread^
                if mark >= 0:
                    places.insert(mark, -1)
                reads[u].append(both[0].copy())  # (what transduction_'s codes name)
                any_read = True
                continue
            meta_places_among(known[0], handed, owner, kept, places, both)
            if how == FROZEN_SOME:
                if both[0].count() != k:
                    raise Error(meta_frozen_refusal(owner, "it calibrates each class of the frozen estimator against the "
                                                           + "same class of y"))
                reads[u].append(known[0].copy())
                any_read = True
            elif at.kind == META_SELF_TRAINING:
                reads[u].append(both[0].copy())  # (texts)
                any_read = True
    if not any_read:
        reads = List[List[MemberLabels]]()
    meta_plan_frozen_write(at.handle, reads, kept, places)
    return any_read or len(kept) > 0


def meta_labels_encode(kind: Int, y: MemberMatrix, name: String, mut fit: MetaAdmitFit) raises:
    """A classifier's fit's labels encoded once into `fit`, as the C owner's fit would encode them: a
    SelfTrainingClassifier's label -1 is no class (its code is -1), several outputs each on its own. Nothing for a kind
    that is no classifier of y's labels (a selector, a union, a chain, which reads y's values). Once per fit."""
    if not (_codes_down(kind) or _binary_down(kind) or kind == META_SELF_TRAINING or kind == META_TUNED_THRESHOLD
            or kind == META_FIXED_THRESHOLD or kind == META_PIPE_CLASSIFIER or kind == META_CALIBRATED):
        return
    if kind == META_SELF_TRAINING:
        var labelled = member_labels_encode_unlabeled(y, name, fit.codes)
        fit.labels.append(labelled^)
        fit.rows = len(fit.codes)
        fit.outputs = 1
    elif y.cols > 1:
        meta_admit_encode_outputs(y, name, fit)
    else:
        meta_admit_encode(y, name, fit)


def meta_outputs_admit(plan: MemberPlan, handle: Int, labels: List[MemberLabels], owner: String) raises:
    """`meta_frozen_admit` of a MultiOutputClassifier: every output's estimator is a copy of its one base plan, so the
    base's words are one for all: outputs of different classes are refused where a frozen classifier below reads any of
    them by value. Once per fit, one walk per output of other classes than the first's: the same classes say the same."""
    var any_words = False
    var alike = True
    for j in range(len(labels)):  # small-loop(the outputs)
        if j > 0 and meta_same_classes(labels[0], labels[j]):
            continue
        alike = j == 0
        var one = List[MemberLabels]()
        one.append(labels[j].copy())
        any_words = meta_frozen_admit(plan, handle, one, owner) or any_words
    if any_words and not alike:
        raise Error(meta_frozen_refusal(owner, "its outputs hold different classes, and one estimator is copied for each"))
