# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META ADMISSION OF PIPELINE, BY NAME (lane w25-pipeline, 2026-12-12): scikit-learn's Pipeline(steps, *,
transform_input=None, memory=None, verbose=False) made by the C library from its checked named values
(ensemble/meta_admit_named.mojo calls `meta_admit_pipeline` when `meta_admit_pipeline_serves`), every step given as a
STATE HANDLE of this library (an ESTIMATOR_LIST: the step names in `keys`, the handles in `handles`, None as
SCHEMA_HANDLE_DROP, 'passthrough' as SCHEMA_HANDLE_PASSTHROUGH) and cloned here (ensemble/meta_admit.mojo, the same
clones Voting and Stacking make). The plan: THE PIPELINE KIND's words (ensemble/meta_pipeline_run.mojo: the step count,
then each step's nested plan index or PIPE_PASSTHROUGH), the fitted steps' plans and masks in step order, the six NEW
words of `meta_admit_plan`. ONE BODY: fit, predict, transform, score, inverse_transform are ensemble/ensemble_member.mojo
over ensemble/meta_pipeline_run.mojo; save / load, clone, results and `step__param` get / set_params are the META
machinery's (an ESTIMATOR_LIST named "steps" is a _BaseComposition list: core/member_host_params.mojo `_member_value`).

THE CHECKS, IN SCIKIT-LEARN'S ORDER AND WORDS (Pipeline.fit: `_validate_params`, then `_validate_steps`, which calls
`_validate_names`), raised by the FIT first (core/ensemble_member.mojo `meta_plan_refuse(handle, words, False)`, the
clones' settings kept for clone, save and get_params: ensemble/meta_admit_vote.mojo `_refused`):
  * memory, transform_input, verbose: the schema's fit-stage checks (core/schema/pipeline.json), before this;
  * no steps: "not enough values to unpack (expected 2, got 0)" (`names, estimators = zip(*self.steps)`);
  * repeated names, a name that is a constructor argument, a name holding "__" (`_validate_names`);
  * an intermediate step that is not passthrough / None and has no transform, or a final step without fit
    (`_validate_steps`), named by the class (the C path holds no Python repr; the class name is its repr's head).
Refused HERE, in the C library's words: a nested handle the clone refuses (ensemble/meta_admit.mojo
`meta_nested_of_handle`: 0, freed, made up, of another library, not made by name).

THE KIND: META_PIPE_CLASSIFIER when the final step's class is a classifier (scikit-learn's Pipeline `_estimator_type`
is its last step's), else META_PIPE_REGRESSOR; the record's role follows it (core/member_host_params.mojo
`member_host_meta_new_named`: the final step's role, a transformer for a passthrough final).

SECOND BINARY: compiled into the C library only (it reads the C state table through ensemble/meta_admit.mojo); no
state of its own. Cost: once per Pipeline construction: one reading of the named values, one clone per step, a few
compares per step; nothing per fit, call or row. Serial by nature (a handful of steps, metadata only).
"""
from core.member_abi import MemberPlan, MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema import schema_given
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH,
)
from core.py_str_repr import py_str_repr
from core.meta_words import MetaNested, META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR
from ensemble.meta_admit import meta_admit_cap
# THE SHARED ADMISSION TAIL of the list kinds (Voting / Stacking): one body, reused (never a second copy)
from ensemble.meta_admit_vote import _admitted, _refused, _clone, _final
from model_selection.msel_split_spec_run import MselSplitSpec
from ensemble.meta_pipeline_run import PIPE_PASSTHROUGH
# lane w28-compose: a classifier pipeline's step that reads y as numbers (`meta_pipe_renew`)
from std.memory import bitcast
from core.member_abi import MemberMatrix, MEMBER_IGNORES_Y, MEMBER_CAN_CLASSIFIER, MEMBER_I32, MEMBER_I64
from core.member_labels import MEMBER_CLASSES_LABELS, MemberLabels
from core.member_state_entry import MemberStatePtr
from core.meta_words import META_PARAM_COUNT, META_PARAM_KIND_RENEW, META_PARAM_RENEW_LABELS, MetaAdmitFit
from core.meta_words import META_PARAM_RENEW_NESTED_NAMES, meta_columns_renews
from ensemble.meta_admit import meta_admit_encode
from ensemble.ensemble_member import meta_state_label_values, values_form, VALUES_NUMBERS, VALUES_LABELS
# audit w1055a: an estimator that is handed codes and reads which labels they are (`meta_labels_readers`)
from core.member_abi import MEMBER_LABELS_ANY
from core.member_label_texts import member_label_reads, member_label_texts, LABEL_READS_NONE, LABEL_READS_NUMBERS
from core.meta_words import META_PARAM_LABELS_READ, meta_labels_read
from ensemble.ensemble_member import meta_state_pipe_own  # y's own classes beside a frozen last step's
from core.member_convert import member_convert
# lane w931a: a FrozenEstimator as the last step
from core.meta_words import META_FROZEN, META_PARAM_RENEW_FROZEN, META_PARAM_RENEW_FROZEN_Y, meta_admit_handle
from core.meta_words import META_PARAM_RENEW_ALONE  # lane w965a: a meta-estimator as the one step that reads y
from ensemble.ensemble_member import meta_plan_given_labels
from ensemble.meta_admit_vote import meta_same_classes
# lane w973: the label -1 below the last step
from core.meta_words import META_PARAM_RENEW_TEXTS  # a Pipeline of steps that read y as classes and no classifier last
from core.member_labels_types import MEMBER_LABELS_TEXT
from ensemble.meta_union_run import meta_reads_classes
from core.meta_words import META_PARAM_RENEW_SEMI, meta_unlabelled_class
from ensemble.ensemble_member import meta_plan_semi, meta_plan_last, meta_state_kepts, SEMI_NONE, SEMI_ENDS
from ensemble.meta_admit import meta_admit_encode_outputs
from ensemble.meta_unlabelled import meta_semi_admit


def meta_admit_pipeline_serves(e: SchemaEstimator) -> Bool:
    """Whether this admission serves schema estimator `e`: Pipeline (family ENSEMBLE, kinds 17 / 18). Two compares."""
    return e.family == MEMBER_FAMILY_ENSEMBLE and (e.kind == META_PIPE_CLASSIFIER or e.kind == META_PIPE_REGRESSOR)


def _names_repr(names: List[String]) -> String:
    """Python's repr of a list of str (`['a', 'b']`)."""
    var text = String("[")
    for i in range(len(names)):  # small-loop(the step names, a refusal path only)
        if i > 0:
            text += ", "
        text += py_str_repr(names[i])
    return text + "]"


def meta_names_refusal(names: List[String], params: List[String]) -> String:
    """scikit-learn's `_BaseComposition._validate_names` in its order and words (repeated names, a name that is one of
    the class's constructor arguments `params`, given sorted, a name holding "__"); empty when the names pass. ONE BODY
    for Pipeline, FeatureUnion and ColumnTransformer (ensemble/meta_admit_union.mojo)."""
    for i in range(len(names)):  # small-loop(the step names)
        for j in range(i + 1, len(names)):  # small-loop(the later names)
            if names[i] == names[j]:
                return "ValueError: Names provided are not unique: " + _names_repr(names)
    var conflict = List[String]()
    for p in range(len(params)):  # small-loop(the class's constructor arguments)
        for i in range(len(names)):  # small-loop(the step names)
            if names[i] == params[p]:
                conflict.append(params[p].copy())
                break
    if len(conflict) > 0:
        return "ValueError: Estimator names conflict with constructor arguments: " + _names_repr(conflict)
    var dunder = List[String]()
    for i in range(len(names)):  # small-loop(the step names)
        if names[i].find("__") >= 0:
            dunder.append(names[i].copy())
    if len(dunder) > 0:
        return "ValueError: Estimator names must not contain __: got " + _names_repr(dunder)
    return String("")


def meta_labels_readers(mut made: List[MetaNested]) raises -> Bool:
    """Whether an estimator of a composition (a Pipeline's steps, a FeatureUnion's or a ColumnTransformer's entries `made`)
    is handed y as class codes and reads which labels they are, itself (UMAP's target_metric 'categorical' and 'string') or
    below it: scikit-learn's compositions hand every one of them y as given. Such an estimator reads y as classes, which its
    mask here says from now on, as a SelectKBest(f_classif)'s does (its own state's says nothing: its public fit takes y by
    `target_metric`); a Pipeline of such steps that ends in no classifier too. Once per construction: two compares an
    estimator."""
    var reads = False
    for u in range(len(made)):  # small-loop(the nested estimators)
        if made[u].settings_only or not values_form(made[u].plan, VALUES_LABELS):
            continue
        reads = True
        var what = member_label_reads(made[u].plan.family, made[u].plan.params)
        if what != LABEL_READS_NONE:
            # ('categorical' takes any number as a class, as umap-learn's does)
            made[u].mask |= MEMBER_CAN_CLASSIFIER | (MEMBER_LABELS_ANY if what == LABEL_READS_NUMBERS else 0)
        elif Int(made[u].plan.params[0]) == META_PIPE_REGRESSOR and (
                Int(made[u].plan.params[META_PARAM_KIND_RENEW]) & META_PARAM_RENEW_TEXTS) != 0:
            made[u].mask |= MEMBER_CAN_CLASSIFIER
    return reads


def meta_admit_pipeline(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                        mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of a Pipeline from its named values (module note). Every clone the plan holds is appended to
    `nested` (the C owner keeps each one's fit-stage checks). Once per construction."""
    var given = schema_given(e, keys, values)
    var cap = meta_admit_cap(-1)  # Pipeline has no n_jobs: the steps run one after the other
    var made = List[MetaNested]()
    var listed = _final(e, given, "steps")
    if listed.kind != SCHEMA_VALUE_ESTIMATOR_LIST or len(listed.handles) == 0:
        return _refused(META_PIPE_REGRESSOR, cap, String("ValueError: not enough values to unpack (expected 2, got 0)"),
                        made, nested)
    var count = len(listed.handles)
    var names = List[String](capacity=count)
    for s in range(count):  # small-loop(the steps, once per construction)
        names.append(listed.keys[s].copy() if s < len(listed.keys) else String(""))
    # Pipeline's constructor arguments (scikit-learn 1.6+: `get_params(deep=False)`'s keys), sorted
    var params: List[String] = ["memory", "steps", "transform_input", "verbose"]
    var bad_names = meta_names_refusal(names, params)
    if bad_names.byte_length() > 0:
        return _refused(META_PIPE_REGRESSOR, cap, bad_names^, made, nested)
    var words = List[Float64](capacity=1 + count)
    words.append(Float64(count))
    for s in range(count):  # small-loop(the steps: one clone each, once per construction)
        var h = Int(listed.handles[s])
        if h == SCHEMA_HANDLE_DROP or h == SCHEMA_HANDLE_PASSTHROUGH:
            words.append(Float64(PIPE_PASSTHROUGH))  # None and 'passthrough' alike (scikit-learn's `_iter`)
            continue
        # keep (lane w931a): scikit-learn's Pipeline fits its steps, not clones of them (no `memory`), so a
        # SelectFromModel(prefit=True) step and a cv='prefit' one use the fitted estimators they were given
        _clone(h, made, True)
        words.append(Float64(len(made) - 1))
    # the final step's class decides the kind (Pipeline._estimator_type is its last step's)
    var final_at = Int(words[count])  # the last step's word
    var kind = META_PIPE_REGRESSOR
    if final_at >= 0 and made[final_at].classifier():
        kind = META_PIPE_CLASSIFIER
    # `_validate_steps`: every intermediate step that is not passthrough transforms; the final one fits
    for s in range(count - 1):  # small-loop(the intermediate steps)
        var u = Int(words[1 + s])
        if u >= 0 and not made[u].has(MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM):
            var t = made[u].name.copy()
            var words_bad = ("TypeError: All intermediate steps should be transformers and implement fit and transform "
                + "or be the string 'passthrough' '" + t + "()' (type <class 'mojolearn." + t + "'>) doesn't")
            return _refused(kind, cap, words_bad^, made, nested)
    if final_at >= 0 and not made[final_at].has(MEMBER_CAN_FIT):
        var t = made[final_at].name.copy()
        var final_bad = ("TypeError: Last step of Pipeline should implement fit or be the string 'passthrough'. '" + t
            + "()' (type <class 'mojolearn." + t + "'>) doesn't")
        return _refused(kind, cap, final_bad^, made, nested)
    # lane w28-compose: a classifier pipeline with a step that reads y and is no classifier (a transformer that reads
    # the target as numbers) is fitted on the labels' VALUES: its fit-time admission writes them (`meta_pipe_renew`)
    var marks = META_PARAM_LABELS_READ if meta_labels_readers(made) else 0
    if kind == META_PIPE_CLASSIFIER:
        for u in range(len(made)):  # small-loop(the fitted steps)
            if (made[u].mask & MEMBER_IGNORES_Y) == 0 and (made[u].mask & MEMBER_CAN_CLASSIFIER) == 0:
                marks |= META_PARAM_RENEW_LABELS
            elif values_form(made[u].plan, VALUES_NUMBERS):
                marks |= META_PARAM_RENEW_LABELS  # lane w983: such a step is in a Pipeline below this step
        if (final_at >= 0 and made[final_at].plan.family == MEMBER_FAMILY_ENSEMBLE
                and len(made[final_at].plan.params) == META_PARAM_COUNT
                and Int(made[final_at].plan.params[0]) == META_FROZEN):
            # lane w931a: the last step is a FrozenEstimator: its classes are its estimator's (`meta_pipe_renew`)
            marks |= META_PARAM_RENEW_FROZEN
            for u in range(len(made)):  # small-loop(the fitted steps)
                if u != final_at and (made[u].mask & MEMBER_IGNORES_Y) == 0:
                    marks |= META_PARAM_RENEW_FROZEN_Y
        elif final_at >= 0 and made[final_at].plan.family == MEMBER_FAMILY_ENSEMBLE:
            var alone = True
            for u in range(len(made)):  # small-loop(the fitted steps)
                alone = alone and (u == final_at or (made[u].mask & MEMBER_IGNORES_Y) != 0)
            if alone:
                marks |= META_PARAM_RENEW_ALONE
        var holder = 0
        if final_at >= 0 and meta_plan_semi(made[final_at].plan, holder) != SEMI_NONE:
            marks |= META_PARAM_RENEW_SEMI  # lane w973: the last step reads the label -1 as no label
    else:
        var masks = List[Int](capacity=len(made))
        var valued = False
        for u in range(len(made)):  # small-loop(the fitted steps)
            masks.append(made[u].mask)
            valued = valued or ((made[u].mask & MEMBER_IGNORES_Y) == 0 and values_form(made[u].plan, VALUES_NUMBERS))
        if meta_reads_classes(masks) and not valued:
            marks |= META_PARAM_RENEW_TEXTS
    # a ColumnTransformer by name as the FIRST fitted step reads the pipeline's own X: its columns are resolved from the
    # pipeline fit's feature names (ensemble/meta_admit_union.mojo `meta_nested_columns_renew`)
    for s in range(count):  # small-loop(the steps: the first fitted one)
        var u = Int(words[1 + s])
        if u < 0:
            continue
        if meta_columns_renews(made[u].plan):
            marks |= META_PARAM_RENEW_NESTED_NAMES
        break
    var plan = _admitted(kind, 0.0, 0, cap, made, List[Float64](), List[Int](), words^, String(""), nested,
                         MselSplitSpec())
    if marks != 0 and len(plan.params) == META_PARAM_COUNT:
        plan.params[META_PARAM_KIND_RENEW] = Float64(marks)  # its own word (word 5 may mark a nested search)
    # (the last step that is an estimator: the nested plans are in step order)
    plan.answers_sparse = len(made) > 0 and made[len(made) - 1].plan.answers_sparse
    return plan^


def _pipe_frozen_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, others: Bool, numbers: Bool,
                       mut fit: MetaAdmitFit) raises -> Bool:
    """A classifier Pipeline whose last step is a FrozenEstimator (lane w931a): `fit` leaves that classifier as it is, so
    the pipeline answers ITS classes (scikit-learn's `Pipeline.classes_` is its last step's). y with the same classes,
    or as many class codes: the usual fit (False). Another y, or none, when no other step reads it (`others` False): the
    classifier's classes are handed out as the fit's, with one code a row in y's place (True); where another step reads y
    (`others`; `numbers`: as numbers), its own codes and values go into the state for those steps. Once per such fit."""
    var known = meta_plan_given_labels(meta_admit_handle(entry[].plan))
    if len(known) == 0:
        return False
    if y.given():
        if classes != MEMBER_CLASSES_LABELS:
            # (class codes: as many classes as the classifier's are its codes; lane w937a: another number was handed to
            # the classifier's fit, which refused it)
            if classes <= 0 or classes == known[0].count():
                return False
        else:
            var own = MetaAdmitFit()
            meta_admit_encode(y, entry[].record.name, own)
            if meta_same_classes(known[0], own.labels[0]):
                return False
        if others:
            # the steps before the last are fitted on y as it is: its own classes and codes (`_pipe_step_codes`)
            var own = MetaAdmitFit()
            var values = List[Float32]()
            if classes == MEMBER_CLASSES_LABELS:
                meta_admit_encode(y, entry[].record.name, own)
                if numbers:
                    meta_label_texts_refused(own.labels[0])
                if numbers or meta_labels_read(entry[].plan):
                    values = meta_label_numbers(own.labels[0])
            else:
                own.codes = List[Int32](length=max(rows, 1), fill=Int32(0))
                member_convert(y.data, y.dtype, 1, Int(own.codes.unsafe_ptr()), MEMBER_I32, rows, 1, False)
                for c in range(classes if numbers else 0):  # small-loop(the classes: their codes are their values)
                    values.append(Float32(c))
            var count = own.labels[0].count() if len(own.labels) == 1 else classes
            meta_state_pipe_own(entry[].state, own.codes.copy(), count)
            meta_state_label_values(entry[].state, values^)
            # (audit w1087a: those steps' held-out labels are labels of this y, never of the frozen classifier's classes,
            # by which they were refused, or coded where the two share a label)
            if len(own.labels) == 1:
                fit.scored.append(own.labels[0].copy())
            else:
                var numbered = List[UInt64](capacity=classes)
                for c in range(classes):  # small-loop(the classes: their codes are their labels)
                    numbered.append(UInt64(c))
                fit.scored.append(MemberLabels(MEMBER_I64, numbered^))
    fit.labels.append(known[0].copy())
    fit.codes = List[Int32](length=max(rows, 1), fill=Int32(0))
    fit.rows = rows
    fit.outputs = 1
    return True


def meta_pipe_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int) raises -> MetaAdmitFit:
    """THE FIT-TIME ADMISSION OF A CLASSIFIER PIPELINE WITH A STEP THAT READS y AS NUMBERS (lane w28-compose;
    core/meta_words.mojo `meta_pipe_renews`): scikit-learn hands every step the pipeline's y as given, so such a step
    (a transformer reading the target) sees the labels' values. The fit's labels are ENCODED ONCE here (the C owner's
    fit takes the codes from the answer, as every renew's) and each class's value written into the state as float32
    (ensemble/ensemble_member.mojo `meta_state_label_values`); class codes given (`classes` > 0) are their own values.
    TEXT labels have no numeric value: refused in Python's float() words. Once per fit: one encode, one value per
    class. A step that is handed the codes and reads which labels they are (UMAP; META_PARAM_LABELS_READ) is told them the
    same way, texts included.
    A last step that reads the label -1 as no label (lane w973; META_PARAM_RENEW_SEMI): the fit's codes are written so,
    -1 for such a row, and its classes are the others (ensemble/meta_unlabelled.mojo), whose values these are; the steps
    before it read -1 as the class it is, their first, whose value the fit puts before them (ensemble/ensemble_member.mojo
    `_fit_pipe`, `_pipe_step_codes`)."""
    var fit = MetaAdmitFit()
    var marks = Int(entry[].plan.params[META_PARAM_KIND_RENEW])
    if (marks & META_PARAM_RENEW_FROZEN_Y) != 0:
        meta_state_pipe_own(entry[].state, List[Int32](), 0)  # (an earlier fit's)
    if (marks & META_PARAM_RENEW_FROZEN) != 0 and _pipe_frozen_renew(
            entry, y, classes, rows, (marks & META_PARAM_RENEW_FROZEN_Y) != 0, (marks & META_PARAM_RENEW_LABELS) != 0, fit):
        return fit^
    var numbers = (marks & META_PARAM_RENEW_LABELS) != 0
    var semi = (marks & META_PARAM_RENEW_SEMI) != 0
    var reads = (marks & META_PARAM_LABELS_READ) != 0  # (a step that reads which labels its codes are: UMAP)
    if (marks & META_PARAM_RENEW_TEXTS) != 0:
        # (a y of numbers, or none: `_own_codes` codes it at the fit, and says what the codes stand for)
        if y.given() and (y.dtype & 255) == MEMBER_LABELS_TEXT:
            meta_admit_encode(y, entry[].record.name, fit)  # (the steps are handed the codes: `pipe_fit_check`)
            if reads:
                meta_state_label_values(entry[].state, meta_label_numbers(fit.labels[0]))
        return fit^
    if not (numbers or semi or reads):
        return fit^  # (no step reads y as numbers: the C owner's fit encodes the labels)
    var values = List[Float32]()
    if classes == MEMBER_CLASSES_LABELS and y.given():
        if semi and y.cols > 1:
            meta_admit_encode_outputs(y, entry[].record.name, fit)  # (a MultiOutputClassifier at its end)
        else:
            meta_admit_encode(y, entry[].record.name, fit)
        if numbers:
            meta_label_texts_refused(fit.labels[0])
        for j in range(len(fit.labels) if numbers or reads else 0):  # small-loop(the outputs: one's after another)
            values.extend(meta_label_numbers(fit.labels[j]))
        if semi:
            var u = meta_unlabelled_class(fit.labels[0])
            var kepts = List[List[Int]]()
            var ends = meta_semi_admit(meta_plan_last(meta_admit_handle(entry[].plan)), fit, kepts)
            meta_state_kepts(entry[].state, kepts)
            if ends == SEMI_ENDS and u >= 0 and (numbers or reads):
                _ = values.pop(u)
    else:
        if semi:  # (no label is -1 to a fit on class codes: an earlier fit's words go)
            var kepts = List[List[Int]]()
            _ = meta_semi_admit(meta_plan_last(meta_admit_handle(entry[].plan)), fit, kepts)
            meta_state_kepts(entry[].state, kepts)
        for c in range(classes if numbers or reads else 0):  # small-loop(the fit's classes: their codes are their values)
            values.append(Float32(c))
    if numbers or reads:
        meta_state_label_values(entry[].state, values^)
    return fit^


def meta_label_texts_refused(labels: MemberLabels) raises:
    """Texts are refused in Python's float() words: the fit has a step that reads y as numbers. One compare for labels that
    are numbers, once per such fit."""
    if labels.is_text():
        var first = labels.text_item(0)
        raise Error("ValueError: could not convert string to float: '"
            + String(StringSlice(unsafe_from_utf8=Span(first))) + "'")


def meta_label_numbers(labels: MemberLabels) raises -> List[Float32]:
    """What each class is, as core/label_values.mojo says it: its number as float32, or the classes' texts (which only an
    estimator that reads them is told: `meta_label_texts_refused` first where a step reads y as numbers). Once per fit of a
    Pipeline with a step that reads either, or of what hands its y on to one (ensemble/meta_admit_named.mojo
    `_values_given`)."""
    if labels.is_text():
        return member_label_texts(labels)
    var values = List[Float32](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the fit's classes)
        if labels.dtype == MEMBER_I64:
            values.append(Float32(Float64(bitcast[DType.int64](labels.words[c]))))
        else:
            values.append(Float32(bitcast[DType.float64](labels.words[c])))
    return values^


def meta_pipe_final_index(plan: MemberPlan, nested: List[MetaNested]) -> Int:
    """The position in `nested` of the clone whose class role a Pipeline's record takes (scikit-learn's
    `_estimator_type`, its last step's): the last clone (the final step's, or with a passthrough final the last
    fitted step's, a transformer by `_validate_steps`); -1 for a plan that is no Pipeline or holds no clone (the
    schema's role, transformer, stays). Two compares."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) < 1:
        return -1
    var kind = Int(plan.params[0])
    if (kind != META_PIPE_CLASSIFIER and kind != META_PIPE_REGRESSOR) or len(nested) == 0:
        return -1
    return len(nested) - 1
