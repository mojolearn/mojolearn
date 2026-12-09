# SPDX-License-Identifier: Apache-2.0
"""A NESTED ESTIMATOR'S class_weight DICT OVER THE CODES ITS META FITS IT ON (lane nested-meta, P3 b; 2026-12-09).

scikit-learn's Voting / Stacking (its bases and its final estimator), Bagging and AdaBoost classifiers fit their nested
estimators on the label encoder's codes 0 .. k-1, and OneVsRestClassifier fits each unit on its indicator column, the
labels 0 and 1 (the deleted door's `_child_labels`, e8b04101e1^ bindings/member_ensemble_boundary_door.mojo:349-371;
its table was `member_cw_fill` over those labels, bindings/member_class_weight_unpack.mojo). A nested estimator's
class_weight DICT is therefore read over those codes: a numeric key equal to code c weighs class c (Python's `1 ==
1.0`), a str key never names a code, and scikit-learn 1.9.1 `compute_class_weight` refuses the dict only when a key
names no class AND some class is left unweighted (core/class_weight_plan.mojo `class_weight_dict_refused`, its words
`class_weight_absent_words`, the codes listed as ints).

  member_plan_cw_spec(value)       at CONSTRUCTION (ensemble/meta_admit.mojo `meta_nested_carry`), once per nested
                                   estimator with a dict: its keys and weights as plan words (`MemberPlan.cw_keys`):
                                   [text keys, n, (key, weight) x n]
  member_plan_cw_codes(spec, k)    at the META's FIT, once per nested plan per fit (or per unit of a unit kind): the k
                                   weights in code order, refused in scikit-learn's words; `all_one` beside them

The kinds that fit their nested estimators on the META's own labels (CalibratedClassifierCV, a search, RFE) match the
dict to those labels instead (core/member_host_door.mojo `member_host_cw_match`, the standalone fit's one body).
No Python, no state. Serial by nature: a dict holds a handful of keys and a fit a handful of classes.
"""
from core.class_weight_plan import class_weight_dict_refused, class_weight_absent_words
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_DICT

#: `MemberPlan.cw_keys` words before the pairs: the count of str keys (they name no code), then the numeric pairs.
comptime CW_SPEC_TEXT = 0
comptime CW_SPEC_COUNT = 1
comptime CW_SPEC_HEAD = 2


def member_plan_cw_spec(value: SchemaValue) -> List[Float64]:
    """A class_weight DICT value as plan words (module note): its str keys counted, its numeric keys with their
    weights in the dict's order (the schema's DICT form: `keys` the str keys and `numbers` their values, else
    `numbers` the n keys then the n values: core/member_host_door.mojo `_cw_match`'s reading). Empty for any other
    value. Once per construction."""
    var spec = List[Float64]()
    if value.kind != SCHEMA_VALUE_DICT:
        return spec^
    if len(value.keys) > 0:
        spec.append(Float64(len(value.keys)))
        spec.append(0.0)
        return spec^
    var n = len(value.numbers) // 2
    spec.append(0.0)
    spec.append(Float64(n))
    for key in range(n):  # small-loop(the dict's keys, once per construction)
        spec.append(value.numbers[key])
        spec.append(value.numbers[n + key])
    return spec^


def member_plan_cw_codes(spec: List[Float64], k: Int, mut all_one: Bool) raises -> List[Float64]:
    """The class weights of a fit on codes 0 .. k-1 from `spec` (`member_plan_cw_spec`), in code order (module note):
    a class no key names weighs 1.0; raises scikit-learn's ValueError when a key names no code while a code is left
    unweighted (the codes listed as ints, as `np.array(unweighted).tolist()` prints them). `all_one`: every weight is
    1.0 (the forest member then fits unweighted, core/forest_member_run.mojo FM_OPTION_CW_TABLE). Once per nested plan
    per META fit."""
    var codes = List[Int](capacity=max(k, 0))
    for c in range(k):  # small-loop(the fit's classes)
        codes.append(c)
    return _cw_over(spec, codes, all_one)


def member_plan_cw_held(spec: List[Float64], held: List[Int32], mut all_one: Bool) raises -> List[Float64]:
    """The class weights of a fit on the RE-CODED classes of a fold that lacks some (nested-meta AUDIT C: a stack's
    fold, ensemble/ensemble_member.mojo `_add_held`): re-coded class c' is the META's code `held[c']`, so its weight is
    the dict's value for that code, and the absent-key rule runs over the held codes (scikit-learn's
    cross_val_predict fits the base on the fold's slice of the encoded y: its classes are the held codes, listed as
    such in the refusal). Once per nested plan per lacking fold."""
    var codes = List[Int](capacity=len(held))
    for c in range(len(held)):  # small-loop(the fold's held classes)
        codes.append(Int(held[c]))
    return _cw_over(spec, codes, all_one)


def _cw_over(spec: List[Float64], codes: List[Int], mut all_one: Bool) raises -> List[Float64]:
    """The one body of `member_plan_cw_codes` / `member_plan_cw_held`: class c of the fit holds the META's code
    `codes[c]` (ascending); a numeric key equal to that code weighs it. Serial by nature: a handful of keys and
    classes."""
    var k = len(codes)
    var weights = List[Float64](length=max(k, 0), fill=1.0)
    var named = List[Bool](length=max(k, 0), fill=False)
    var unknown = 0
    if len(spec) >= CW_SPEC_HEAD:
        unknown = Int(spec[CW_SPEC_TEXT])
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
                listed += (", " if shown > 0 else "") + String(codes[c])
                shown += 1
        raise Error("ValueError: " + class_weight_absent_words(listed + "]"))
    all_one = True
    for c in range(k):  # small-loop(the fit's classes)
        all_one = all_one and weights[c] == 1.0
    return weights^


def member_plan_cw_option_table(mut options: List[Float64], word: Int, weights: List[Float64], all_one: Bool):
    """A tree, forest or extra-trees fit's dict table after its class_weight option word `word` (which holds
    MEMBER_CW_DICT): [k, all-one, k weights in class order] (core/forest_member_run.mojo FM_OPTION_CW_TABLE), the
    layout core/member_host_door.mojo `_class_weight_table` writes for a standalone fit, the same writes (the caller
    hands a fresh copy of the construction's words each fit). Once per nested plan per fit."""
    var count = len(weights)
    var at = word + 1
    while len(options) < at + 2 + count:  # small-loop(the table's option words)
        options.append(0.0)
    options[at] = Float64(count)
    options[at + 1] = 1.0 if all_one else 0.0
    for c in range(count):  # small-loop(the fit's classes)
        options[at + 2 + c] = weights[c]
