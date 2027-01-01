# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NESTED ESTIMATOR'S class_weight DICT OVER THE CODES ITS META FITS IT ON (lane nested-meta, P3 b; 2026-12-09).

scikit-learn's Voting / Stacking (its bases and its final estimator) and Bagging classifiers fit their nested estimators
on the label encoder's codes 0 .. k-1, and OneVsRestClassifier fits each unit on its indicator column, the labels 0 and 1 (the deleted door's `_child_labels`, e8b04101e1^ bindings/member_ensemble_boundary_door.mojo:349-371;
its table was `member_cw_fill` over those labels, bindings/member_class_weight_unpack.mojo). A nested estimator's
class_weight DICT is therefore read over those codes: a numeric key equal to code c weighs class c (Python's `1 ==
1.0`; a str key names the code whose number it spells, else none: `member_plan_cw_spec`), and scikit-learn 1.9.1
`compute_class_weight` refuses the dict only when a key names no class AND some class is left unweighted
(core/class_weight_plan.mojo `class_weight_dict_refused`, its words `class_weight_absent_words`, the codes listed as
ints).

  member_plan_cw_spec(value)       at CONSTRUCTION (ensemble/meta_admit.mojo `meta_nested_carry`), once per nested
                                   estimator with a dict: its keys and weights as plan words (`MemberPlan.cw_keys`):
                                   [text keys that are no number, n, (key, weight) x n, then per text key (weight, 1 when
                                   it is one of the n numbers too, its count of characters, its characters)]
  member_plan_cw_codes(spec, k)    at the META's FIT, once per nested plan per fit (or per unit of a unit kind): the k
                                   weights in code order, refused in scikit-learn's words; `all_one` beside them

A DICT IS KEYED BY THE LABELS OF THE y ITS ESTIMATOR IS FITTED ON. Every other kind (a Pipeline, an AdaBoost, a search, RFE
and its selectors, a calibration, a self-training, a threshold classifier, a chain, each output of a
MultiOutputClassifier) hands its own y on, so its codes stand for labels ({1: 5.0} on y in {1, 2} weighs the class of
code 0). Such a fit is told what they stand for (core/label_values.mojo; core/meta_words.mojo `meta_values_tell` down any
number of meta-estimators), and `member_plan_cw_rekey` turns the dict's keys into those codes, once per nested plan per
fit, before any table is made of them: THE ONE MATCHING of every nested dict, at any depth. A search's own candidates are
matched to its admission's labels (core/member_host_door.mojo `member_host_cw_codes_spec`), a standalone fit's dict to its
own (`_cw_match` there).
No Python, no state. Serial by nature: a dict holds a handful of keys and a fit a handful of classes.
"""
from core.class_weight_plan import class_weight_dict_refused, class_weight_absent_words, class_weight_text_key
from core.label_values import label_values_places, label_values_texts
from core.member_schema_text import schema_repr_text
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_DICT
from core.member_schema_types import (  # a nested DummyClassifier's constant
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS,
    SCHEMA_VALUE_TEXT,
)
from core.dummy_constant_text import DUMMY_FORM_OUTLIER, OUTLIER_LABEL_MARK  # a nested outlier_label
from core.dummy_constant_text import DUMMY_FORM_LISTED, dummy_constant_form, dummy_label_text, dummy_number_text
from core.member_family_dummy import DUMMY_CONSTANT_DICT, DUMMY_CONSTANT_WEIGHT
from core.member_schema_types import SCHEMA_DICT_NAMES  # lane w80-r-adapter: a dict of the language's names
# nested-meta AUDIT C / H
from core.abi.abi_core import MemberPlan
from core.abi.abi_nested import MEMBER_CW_FORM_OPTION, MEMBER_CW_FORM_GIVEN
from core.member_schema_text import schema_float_repr  # nested-meta AUDIT H: a step value in the refusal words
from core.member_class_weight import member_cw_given_wide  # lane core-owed-f: the GIVEN table's reading dtype
from core.member_families import (  # lane w652: the trees' monotonic_cst (ExtraTrees': lane w707)
    MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_TREE,
)


#: (lane w652) the fit option word of the trees' `monotonic_cst` count (core/schema/tree.json, forest.json: pack
#: fit_option 8; the constraints follow it), read by the forest member as FM_OPTION_MONOTONIC
#: (ensemble/forest_member_run.mojo, which takes this constant). A class_weight dict's table after option word 1
#: reaches it only past four classes, where scikit-learn refuses the constraint (`member_plan_cw_monotonic_refuse`).
comptime MEMBER_TREE_MONOTONIC_WORD = 8


def member_plan_cw_monotonic_refuse(family: Int, options: List[Float64], outputs: Int, classes: Int) raises:
    """(lane w652) Before a class_weight dict's table is written over a tree's or a forest's option words: a fit
    given `monotonic_cst` (its count word nonzero) on several outputs or more than two classes is refused in
    scikit-learn's words (sklearn/tree/_classes.py:390-417), before the table could cover the constraint's words.
    Two compares for every other table write; nothing for a fit without a dict class_weight."""
    if family != MEMBER_FAMILY_TREE and family != MEMBER_FAMILY_FOREST and family != MEMBER_FAMILY_EXTRA_TREES:
        return
    if len(options) <= MEMBER_TREE_MONOTONIC_WORD or options[MEMBER_TREE_MONOTONIC_WORD] == 0.0:
        return
    if outputs > 1:
        raise Error("ValueError: Monotonicity constraints are not supported with multiple outputs.")
    if classes > 2:
        raise Error("ValueError: Monotonicity constraints are not supported with multiclass classification")

#: `MemberPlan.cw_keys` words before the pairs: the count of str keys (they name no code), then the numeric pairs. A
#: DummyClassifier's constant (DUMMY_CONSTANT_DICT) has -1 less that count (`_cw_unknown`).
comptime CW_SPEC_TEXT = 0
comptime CW_SPEC_COUNT = 1
comptime CW_SPEC_HEAD = 2


def member_nested_class_dict(keys: List[String], values: List[SchemaValue]) -> SchemaValue:
    """What a nested classifier's named values say of the classes of its fit, as a DICT matched to them: its class_weight
    dict, or a DummyClassifier's constant under strategy='constant' ({constant: DUMMY_CONSTANT_WEIGHT}, one label; one an
    output is no dict), or a RadiusNeighborsClassifier's outlier_label given as a label, in the same form. A NONE without
    any. One scan of a handful of names, once per construction or per fit of a meta-estimator that reads the labels."""
    var constant = -1
    var asked = False
    var outlier = 0
    for k in range(len(keys)):  # small-loop(the nested estimator's named values)
        if keys[k] == "class_weight" and values[k].kind == SCHEMA_VALUE_DICT:
            return values[k].copy()
        if keys[k] == "outlier_label":
            if values[k].kind == SCHEMA_VALUE_TEXT and len(values[k].texts) == 0 and values[k].text == "most_frequent":
                continue  # (the fit's own rule, no label)
            constant = k
            asked = True
            outlier = DUMMY_FORM_OUTLIER
            continue
        if keys[k] == "constant":
            constant = k
        elif keys[k] == "strategy":
            asked = values[k].kind == SCHEMA_VALUE_TEXT and values[k].text == "constant"
    var made = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if constant < 0 or not asked:
        return made^
    ref given = values[constant]
    if given.kind == SCHEMA_VALUE_TEXT and len(given.texts) == 0:
        made.keys.append(given.text)
    elif given.kind == SCHEMA_VALUE_INT or given.kind == SCHEMA_VALUE_BOOL:
        made.numbers.append(Float64(Int(given.integer)))
    elif given.kind == SCHEMA_VALUE_FLOAT:
        made.numbers.append(given.number)
    elif given.kind == SCHEMA_VALUE_TEXT and len(given.texts) == 1:  # (a list of one label)
        made.keys.append(given.texts[0])
    elif (given.kind == SCHEMA_VALUE_NUMBERS or given.kind == SCHEMA_VALUE_ARRAY) and len(given.numbers) == 1:
        made.numbers.append(given.numbers[0])
    else:
        return made^
    made.numbers.append(DUMMY_CONSTANT_WEIGHT)
    made.numbers.append(Float64(dummy_constant_form(given) + outlier))  # (one word past the pair: how the refusal prints the label)
    made.kind = SCHEMA_VALUE_DICT
    made.integer = DUMMY_CONSTANT_DICT
    return made^


def member_cw_absent_words(constant: String, listed: String) -> String:
    """scikit-learn's refusal of a dict's key that names no class, `listed` the classes it leaves out: compute_class_weight's,
    or (`constant`: the one given; "" for a dict) DummyClassifier.fit's (sklearn/dummy.py), where those are all of them; or
    of an outlier_label that is no class (OUTLIER_LABEL_MARK): scikit-learn answers such a label itself, which the
    estimator around it, whose answers are classes, has no code for."""
    if constant.startswith(OUTLIER_LABEL_MARK):
        return ("RadiusNeighborsClassifier inside another estimator takes an outlier_label that is a class of its fit, or "
                + "'most_frequent'; got " + String(constant.removeprefix(OUTLIER_LABEL_MARK)) + " and the classes " + listed)
    if constant.byte_length() > 0:
        return ("The constant target value must be present in the training data. You provided constant=" + constant
                + ". Possible values are: " + listed + ".")
    return class_weight_absent_words(listed)


def member_cw_number_repr(v: Float64) -> String:
    """A numeric label as scikit-learn's refusals print it (`np.array(unweighted).tolist()`): an integral one as an int."""
    if v == v and v > -9.2e18 and v < 9.2e18 and v == Float64(Int(v)):
        return String(Int(v))
    return schema_float_repr(v)


def _points_text(words: List[Float64], first: Int, count: Int) -> String:
    """The text of `count` code points from word `first`. Refusal words and printed classes only."""
    var text = String("")
    for i in range(count):  # small-loop(the characters of one label)
        text += chr(Int(words[first + i]))
    return text^


def member_cw_constant_repr(spec: List[Float64]) -> String:
    """The DummyClassifier constant that the spec (`member_plan_cw_spec`) `spec` holds as its one key, "" for a
    class_weight dict's, printed in the form the spec's last word names (core/dummy_constant_text.mojo; a spec by class code
    has no such word, and its constant stands last among the plan's `cw_names`). An empty label of text is '' here, where
    scikit-learn prints nothing. Refusal words only."""
    if len(spec) < CW_SPEC_HEAD or spec[CW_SPEC_TEXT] >= 0.0:
        return String("")
    var shown = String("None")
    var form = 0
    if spec[CW_SPEC_COUNT] > 0.0 and len(spec) > CW_SPEC_HEAD:
        form = Int(spec[CW_SPEC_HEAD + 2]) if len(spec) > CW_SPEC_HEAD + 2 else 0
        shown = dummy_number_text(spec[CW_SPEC_HEAD], form)
    elif len(spec) > CW_SPEC_HEAD + 2:
        var count = Int(spec[CW_SPEC_HEAD + 2])
        form = Int(spec[CW_SPEC_HEAD + 3 + count]) if len(spec) > CW_SPEC_HEAD + 3 + count else 0
        shown = dummy_label_text(_points_text(spec, CW_SPEC_HEAD + 3, count), form)
    if (form & DUMMY_FORM_OUTLIER) != 0:
        return OUTLIER_LABEL_MARK + shown
    if (form & DUMMY_FORM_LISTED) != 0:
        return "[" + shown + "]"
    if shown.byte_length() == 0:
        return String("''")
    return shown^


@always_inline
def _cw_unknown(spec: List[Float64]) -> Int:
    """The keys of `spec` that are no number."""
    var texts = Int(spec[CW_SPEC_TEXT])
    return texts if texts >= 0 else -1 - texts


def member_plan_cw_spec(value: SchemaValue) -> List[Float64]:
    """A class_weight DICT value as plan words (module note): its str keys counted, its numeric keys with their
    weights in the dict's order (the schema's DICT form: `keys` the str keys and `numbers` their values, else
    `numbers` the n keys then the n values: core/member_host_door.mojo `_cw_match`'s reading). Empty for any other
    value. Once per construction. Lane w64-r-classweight (wave54 C1), narrowed by lane w80-r-adapter: a key of a dict
    of R's NAMES (SCHEMA_DICT_NAMES) that spells a number names that code (core/class_weight_plan.mojo
    `class_weight_text_key`, the rule `_cw_key_is` applies to every numeric class), kept as a numeric pair; any other
    str key (a Python str, a Julia String, a MATLAB char key: those languages have numeric keys) and a name spelling no
    number are counted (they name no code)."""
    var spec = List[Float64]()
    if value.kind != SCHEMA_VALUE_DICT:
        return spec^
    if len(value.keys) > 0:
        var pairs = List[Float64]()
        var texts = 0
        # lane w80-r-adapter: only a dict of the language's names (an R named list, SCHEMA_DICT_NAMES) reads a str key
        # as the code it spells; a str key the caller chose names no code (scikit-learn's lookup, as before w64)
        var names = value.integer == SCHEMA_DICT_NAMES
        for key in range(len(value.keys)):  # small-loop(the dict's keys, once per construction)
            if not names:
                texts += 1
                continue
            var spelled = Int64(0)
            var is_whole = False
            var ok = False
            var number = class_weight_text_key(value.keys[key], spelled, is_whole, ok)
            if not ok:
                texts += 1
                continue
            pairs.append(number)
            pairs.append(value.numbers[key] if key < len(value.numbers) else 0.0)
        spec.append(Float64(texts) if value.integer != DUMMY_CONSTANT_DICT else Float64(-1 - texts))
        spec.append(Float64(len(pairs) // 2))
        for i in range(len(pairs)):  # small-loop(the numeric pairs)
            spec.append(pairs[i])
        # and every text key as it is spelled, for a fit whose labels are texts (`member_plan_cw_rekey`)
        for key in range(len(value.keys)):  # small-loop(the dict's keys, once per construction)
            var spelled = Int64(0)
            var is_whole = False
            var ok = False
            if names:
                _ = class_weight_text_key(value.keys[key], spelled, is_whole, ok)
            spec.append(value.numbers[key] if key < len(value.numbers) else 0.0)
            spec.append(1.0 if ok else 0.0)
            var count_at = len(spec)
            spec.append(0.0)
            for point in value.keys[key].codepoints():  # small-loop(one key's characters)
                spec.append(Float64(Int(point)))
            spec[count_at] = Float64(len(spec) - count_at - 1)
        if value.integer == DUMMY_CONSTANT_DICT:
            spec.append(value.numbers[len(value.numbers) - 1])  # its form (`member_nested_class_dict`), too short for a key
        return spec^
    var n = len(value.numbers) // 2
    spec.append(0.0 if value.integer != DUMMY_CONSTANT_DICT else -1.0)
    spec.append(Float64(n))
    for key in range(n):  # small-loop(the dict's keys, once per construction)
        spec.append(value.numbers[key])
        spec.append(value.numbers[n + key])
    if value.integer == DUMMY_CONSTANT_DICT:
        spec.append(value.numbers[len(value.numbers) - 1])  # its form, as above
    return spec^


def member_plan_cw_rekey(mut plan: MemberPlan, told: List[Float64]):
    """`plan`'s dict, keyed by the labels of the y its estimator is fitted on, keyed by that fit's class codes: `told` says
    what code 0, 1, .. stands for (core/label_values.mojo; empty: the codes are the labels, and nothing is done), and
    `cw_names` is then the classes as scikit-learn prints them, in code order (after them a DummyClassifier's constant as
    it was given), which also says that the keys are codes: a second call does nothing. A number names the class it equals,
    a text the class of the same characters, and a key that names none is counted, for scikit-learn's absent-key rule over
    the classes each fit holds (`_cw_over`). Once per nested plan with a dict per fit; two length tests for any other."""
    if len(plan.cw_names) > 0 or len(told) == 0 or len(plan.cw_keys) < CW_SPEC_HEAD:
        return
    var names = List[String]()
    var spec = _cw_rekeyed(plan.cw_keys, told, names)
    plan.cw_keys = spec^
    plan.cw_names = names^


def _cw_rekeyed(spec: List[Float64], told: List[Float64], mut names: List[String]) -> List[Float64]:
    """The keys of `spec` as the class codes of the labels `told` (`member_plan_cw_rekey`), and those labels' printed form."""
    var constant = member_cw_constant_repr(spec)
    var n = Int(spec[CW_SPEC_COUNT])
    var pairs = List[Float64]()
    var unknown = 0
    if label_values_texts(told):
        var starts = List[Int]()
        var counts = List[Int]()
        label_values_places(told, starts, counts)
        for c in range(len(starts)):  # small-loop(the classes)
            names.append(schema_repr_text(_points_text(told, starts[c], counts[c])))
        unknown = n  # (a number names no text; a name that spells one is counted below)
        var at = CW_SPEC_HEAD + 2 * n
        while at + 2 < len(spec):  # small-loop(the dict's text keys)
            var length = Int(spec[at + 2])
            unknown -= Int(spec[at + 1])
            var found = -1
            for c in range(len(starts)):  # small-loop(the classes)
                if counts[c] != length:
                    continue
                var same = True
                for i in range(length):  # small-loop(one text's characters)
                    same = same and told[starts[c] + i] == spec[at + 3 + i]
                if same:
                    found = c
                    break
            if found >= 0:
                pairs.append(Float64(found))
                pairs.append(spec[at])
            else:
                unknown += 1
            at += 3 + length
    else:
        for c in range(len(told)):  # small-loop(the classes)
            names.append(member_cw_number_repr(told[c]))
        unknown = _cw_unknown(spec)
        for key in range(n):  # small-loop(the dict's numeric keys)
            var v = spec[CW_SPEC_HEAD + 2 * key]
            var found = -1
            for c in range(len(told) if v > -9007199254740992.0 and v < 9007199254740992.0 else 0):  # small-loop(the classes)
                if told[c] == v:
                    found = c
                    break
            if found >= 0:
                pairs.append(Float64(found))
                pairs.append(spec[CW_SPEC_HEAD + 2 * key + 1])
            else:
                unknown += 1
    if constant.byte_length() > 0:
        names.append(constant.copy())
    var by_code = List[Float64](capacity=CW_SPEC_HEAD + len(pairs))
    by_code.append(Float64(unknown) if constant.byte_length() == 0 else Float64(-1 - unknown))
    by_code.append(Float64(len(pairs) // 2))
    by_code.extend(pairs^)
    return by_code^


def member_plan_cw_codes(spec: List[Float64], k: Int, mut all_one: Bool) raises -> List[Float64]:
    """The class weights of a fit on codes 0 .. k-1 from `spec` (`member_plan_cw_spec`), in code order (module note):
    a class no key names weighs 1.0; raises scikit-learn's ValueError when a key names no code while a code is left
    unweighted (the codes listed as ints, as `np.array(unweighted).tolist()` prints them). `all_one`: every weight is
    1.0 (the forest member then fits unweighted, core/forest_member_run.mojo FM_OPTION_CW_TABLE). Once per nested plan
    per META fit."""
    return _cw_over(spec, _code_list(k), List[String](), all_one)


def member_plan_cw_told_codes(spec: List[Float64], told: List[Float64], k: Int,
                              mut all_one: Bool) raises -> List[Float64]:
    """`member_plan_cw_codes` of a fit whose codes stand for the labels `told` (`member_plan_cw_rekey`'s matching; empty: the
    codes themselves), for a kind that weighs the rows itself (a Bagging's and an AdaBoost's tree). Once per fit."""
    if len(told) == 0 or len(spec) < CW_SPEC_HEAD:
        return member_plan_cw_codes(spec, k, all_one)
    var names = List[String]()
    var by_code = _cw_rekeyed(spec, told, names)
    return _cw_over(by_code, _code_list(k), names, all_one)


def _code_list(k: Int) -> List[Int]:
    """The codes 0 .. k-1 (lane core-owed-f: one body for `member_plan_cw_codes` and `member_plan_cw_table`)."""
    var codes = List[Int](capacity=max(k, 0))
    for c in range(k):  # small-loop(the fit's classes)
        codes.append(c)
    return codes^


def member_plan_cw_held(spec: List[Float64], held: List[Int32], names: List[String],
                        mut all_one: Bool) raises -> List[Float64]:
    """The class weights of a fit on the RE-CODED classes of a fold that lacks some (nested-meta AUDIT C: a stack's
    fold, ensemble/ensemble_member.mojo `_add_held`; a calibration fold, `_cal_cw_narrow`): re-coded class c' is the
    META's code `held[c']`, so its weight is the dict's value for that code, and the absent-key rule runs over the held
    codes (scikit-learn fits the base on the fold's slice of y: its classes are the held ones, listed in the refusal
    by `names[code]` when given, else as the codes). Once per nested plan per lacking fold."""
    var codes = List[Int](capacity=len(held))
    for c in range(len(held)):  # small-loop(the fold's held classes)
        codes.append(Int(held[c]))
    return _cw_over(spec, codes, names, all_one)


def member_plan_cw_write(mut plan: MemberPlan, weights: List[Float64], all_one: Bool) raises:
    """A nested dict's weights onto `plan` in its form (nested-meta AUDIT C / H: one body for every META kind): the
    option table after their class_weight option word (`member_plan_cw_option_table`), or the MEMBER_CW_GIVEN table
    in the member's reading dtype (`MemberPlan.cw_given`, core/member_abi.mojo `MemberCwGiven`: the standalone fit's
    one holder, float64 for SVC / LogisticRegression / LinearSVC, float32 for x_linear / SGD; lent by
    `member_fit_lent`)."""
    if plan.cw_form == MEMBER_CW_FORM_OPTION:
        # (lane w652) a nested tree given monotonic_cst: scikit-learn's refusal before the table (the weights' count
        # is the classes the nested fit sees). Asked before the first table alone: a table of five classes or more covers
        # that word, and a lacking fold's, written over it, read a class weight as the constraint's count
        if len(plan.fit_options) <= plan.cw_word + 1 or plan.fit_options[plan.cw_word + 1] == 0.0:
            member_plan_cw_monotonic_refuse(plan.family, plan.fit_options, 1, len(weights))
        member_plan_cw_option_table(plan.fit_options, plan.cw_word, weights, all_one)
    elif plan.cw_form == MEMBER_CW_FORM_GIVEN:
        plan.cw_given.set(weights.copy(), member_cw_given_wide(plan.family))


def member_plan_cw_dict(plan: MemberPlan) -> Bool:
    """`plan` carries a class_weight dict whose table this core writes per fit (cw_form OPTION or GIVEN). Two
    compares."""
    return plan.cw_form == MEMBER_CW_FORM_OPTION or plan.cw_form == MEMBER_CW_FORM_GIVEN


def member_plan_cw_table(mut plan: MemberPlan, classes: Int) raises:
    """`plan`'s dict table over the codes 0 .. classes-1 its META fits it on (`member_plan_cw_codes` over its spec,
    refusals naming `cw_names` when its keys were labels), written in its form. Once per unit per fit."""
    if classes <= 0:
        return
    var all_one = True
    var weights = _cw_over(plan.cw_keys, _code_list(classes), plan.cw_names, all_one)
    member_plan_cw_write(plan, weights, all_one)


def member_plan_cw_narrow(mut plan: MemberPlan, held: List[Int32]) raises:
    """`plan`'s dict table over a lacking fold's re-coded classes (`member_plan_cw_held`), written in its form. Once
    per nested plan per lacking fold."""
    var all_one = True
    var weights = member_plan_cw_held(plan.cw_keys, held, plan.cw_names, all_one)
    member_plan_cw_write(plan, weights, all_one)


def member_plan_cw_within(mut plan: MemberPlan, held: List[Int32]) raises:
    """`member_plan_cw_narrow`, and the dict itself keyed by the held classes' own numbers 0, 1, .. (its key of a class not
    held names none), for a search fitted on rows that lack a class of its admission, whose folds may lack more. Once per
    candidate per such fit."""
    member_plan_cw_narrow(plan, held)
    if len(plan.cw_keys) < CW_SPEC_HEAD:
        return
    var constant = plan.cw_keys[CW_SPEC_TEXT] < 0.0
    var unknown = _cw_unknown(plan.cw_keys)
    var pairs = List[Float64]()
    for key in range(Int(plan.cw_keys[CW_SPEC_COUNT])):  # small-loop(the dict's keys)
        var found = -1
        for c in range(len(held)):  # small-loop(the held classes)
            if Float64(Int(held[c])) == plan.cw_keys[CW_SPEC_HEAD + 2 * key]:
                found = c
                break
        if found < 0:
            unknown += 1
            continue
        pairs.append(Float64(found))
        pairs.append(plan.cw_keys[CW_SPEC_HEAD + 2 * key + 1])
    var names = List[String]()
    for c in range(len(held)):  # small-loop(the held classes)
        var h = Int(held[c])
        names.append(plan.cw_names[h].copy() if h >= 0 and h < len(plan.cw_names) else String(h))
    if constant:
        names.append(plan.cw_names[len(plan.cw_names) - 1].copy() if len(plan.cw_names) > 0 else (
            member_cw_constant_repr(plan.cw_keys)))
    var spec: List[Float64] = [Float64(-1 - unknown) if constant else Float64(unknown), Float64(len(pairs) // 2)]
    spec.extend(pairs^)
    plan.cw_keys = spec^
    plan.cw_names = names^


def member_plan_cw_values(mut plan: MemberPlan, told: List[Float64], classes: Int) raises:
    """`plan`'s dict table over the `classes` classes of a fit whose codes stand for `told` (`member_plan_cw_rekey`; empty:
    the codes are the labels): a Pipeline's step, an AdaBoost's round, a threshold classifier's estimator, an
    IterativeImputer's step over its target's values. Once per fit of a plan with a dict; nothing for any other plan (the
    caller tests `member_plan_cw_dict`)."""
    member_plan_cw_rekey(plan, told)
    member_plan_cw_table(plan, classes)


def _cw_over(spec: List[Float64], codes: List[Int], names: List[String], mut all_one: Bool) raises -> List[Float64]:
    """The one body of `member_plan_cw_codes` / `member_plan_cw_held`: class c of the fit holds the META's code
    `codes[c]` (ascending); a numeric key equal to that code weighs it. The refusal lists class c as `names[codes[c]]`
    when `names` covers it (a labels fit's classes as scikit-learn prints them), else as the code. Serial by nature: a
    handful of keys and classes."""
    var k = len(codes)
    var weights = List[Float64](length=max(k, 0), fill=1.0)
    var named = List[Bool](length=max(k, 0), fill=False)
    var unknown = 0
    if len(spec) >= CW_SPEC_HEAD:
        unknown = _cw_unknown(spec)
        var n = Int(spec[CW_SPEC_COUNT])
        for key in range(n):  # small-loop(the dict's numeric keys, once per fit)
            var at = CW_SPEC_HEAD + 2 * key
            if at + 1 >= len(spec):
                break
            var v = spec[at]
            var found = False
            if v == v and v >= 0.0 and v < 9007199254740992.0 and v == Float64(Int(v)):
                for c in range(k):  # small-loop(the fit's classes)
                    if codes[c] == Int(v):
                        weights[c] = spec[at + 1]
                        named[c] = True
                        found = True
                        break
            if not found:
                unknown += 1
    var unweighted = 0
    for c in range(k):  # small-loop(the fit's classes)
        if not named[c]:
            unweighted += 1
    if class_weight_dict_refused(unknown, unweighted):
        var listed = String("[")
        var shown = 0
        for c in range(k):  # small-loop(the unweighted classes, refusal words only)
            if not named[c]:
                var code = codes[c]
                listed += (", " if shown > 0 else "") + (names[code] if code >= 0 and code < len(names)
                                                         else String(code))
                shown += 1
        var constant = member_cw_constant_repr(spec)
        if constant.byte_length() > 0 and len(names) > 0:
            constant = names[len(names) - 1].copy()  # (as it was given: `member_plan_cw_rekey`)
        raise Error("ValueError: " + member_cw_absent_words(constant, listed + "]"))
    all_one = True
    for c in range(k):  # small-loop(the fit's classes)
        all_one = all_one and weights[c] == 1.0
    return weights^


def member_plan_cw_option_table(mut options: List[Float64], word: Int, weights: List[Float64], all_one: Bool):
    """A tree, forest or extra-trees fit's dict table after its class_weight option word `word` (which holds
    MEMBER_CW_DICT): [k, all-one, k weights in class order] (core/forest_member_run.mojo FM_OPTION_CW_TABLE), the
    layout core/member_host_door.mojo `_class_weight_table` writes for a standalone fit, the same writes (the caller
    hands a fresh copy of the construction's words each fit). Over a longer table (a fold's that lacks classes) the words
    past the new one are 0 again: a tree reads a constraint's count there. Once per nested plan per fit."""
    var count = len(weights)
    var at = word + 1
    var before = Int(options[at]) if len(options) > at else 0
    while len(options) < at + 2 + count:  # small-loop(the table's option words)
        options.append(0.0)
    for c in range(count, before):  # small-loop(the longer table's other classes)
        options[at + 2 + c] = 0.0
    options[at] = Float64(count)
    options[at + 1] = 1.0 if all_one else 0.0
    for c in range(count):  # small-loop(the fit's classes)
        options[at + 2 + c] = weights[c]
