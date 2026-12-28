# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A MONOTONE CONSTRAINT GIVEN BY COLUMN NAME, RESOLVED AT THE FIT (lane w1056): HistGradientBoosting's
`monotonic_cst={name: -1 | 0 | 1}` (scikit-learn 1.9.1, sklearn/utils/validation.py `_check_monotonic_cst`) and
GradientBoosting's `monotone_constraints={name: sign}`. Both were refused at every fit: the column names of X did not
reach it.

How the names travel (the path a ColumnTransformer's columns by name take, capi/mojolearn_core_capi.mojo
`_feature_names_before_fit`): a caller's table gives its column names as the fit call's reserved keyword
"feature_names_in"; the C entry keeps them on the state's record BEFORE the fit of a Gbdt state (and forgets a last
fit's when this one has none, as scikit-learn's `_check_feature_names(reset=True)` does at the start of a fit); the
core's fit (core/member_host_door.mojo `_fit_steps`) calls `gbdt_named_constraint_words` below with the estimator's
final values and those names, once per fit of a Gbdt state; it appends

    option word GBDT_FIT_NAMES_AT: n, the dict's entries; then n pairs (column index, sign)

to the fit's option words (word 0 is `eval_at`'s, 0 when not given), and the member (gbdt/gbdt_member.mojo `_fit`)
writes the pairs into this one fit's constraint request in place of the named features.

At construction a name has no column: the packer (gbdt/gbdt_schema.mojo `_constraint_feature`) writes
GBDT_NAMED_FEATURE for it, an index no table has, so a fit that the names did not reach (a nested estimator fitted by
a meta-estimator on an array) can never read a named constraint as another column's: the member refuses it in words.

Cost: one parameter lookup per fit of a Gbdt state; for a dict by name, one scan of the fit's names per entry. Nothing
in any loop of the fit. GPU-free; no state."""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT, SCHEMA_VALUE_TEXT
from core.member_schema_text import schema_param_index

#: The column index the packer writes for a feature given by name (no table has it: a compressed index holds at
#: most 2^30 - 2 columns of this width).
comptime GBDT_NAMED_FEATURE = 1073741823
#: The fit option word that holds the resolved entries' count; word 0 is the fit keyword `eval_at`'s.
comptime GBDT_FIT_NAMES_AT = 1


def gbdt_scoring_given(e: SchemaEstimator, finals: List[SchemaValue]) -> Bool:
    """(lane w1068) Whether estimator `e` has a `scoring` and it is not 'loss' (HistGradientBoosting's): its fit then
    reads the labels a scorer names (core/member_label_one.mojo), which the core's fit lends. One parameter lookup per
    fit of a Gbdt state on labels."""
    var j = schema_param_index(e, "scoring")
    return j >= 0 and j < len(finals) and not (finals[j].kind == SCHEMA_VALUE_TEXT and finals[j].text == "loss")


def gbdt_named_constraint_words(e: SchemaEstimator, finals: List[SchemaValue], names: List[String],
                                mut options: List[Float64]) raises:
    """The module note's option words for estimator `e`'s monotone constraint when it is a dict keyed by column
    names (`finals`: the constructor's final values; `names`: THIS fit's column names, empty when X has none);
    nothing for any other value. Refused in scikit-learn's words for `monotonic_cst` (no names: "<Class> was not
    fitted on data with feature names. Pass monotonic_cst as an integer array instead."; names X does not hold:
    "monotonic_cst contains N unexpected feature names: [...]." with the names sorted and at most five shown), in
    this library's for `monotone_constraints`."""
    var sk = True
    var j = schema_param_index(e, "monotonic_cst")
    if j < 0:
        sk = False
        j = schema_param_index(e, "monotone_constraints")
    if j < 0 or j >= len(finals):
        return
    ref mono = finals[j]
    var n = len(mono.keys)
    if mono.kind != SCHEMA_VALUE_DICT or n == 0 or len(mono.numbers) < n:
        return
    if len(names) == 0:
        if sk:
            raise Error("ValueError: " + e.name + " was not fitted on data with feature names. Pass monotonic_cst as "
                + "an integer array instead.")
        raise Error("ValueError: mojolearn: monotone_constraints names feature '" + mono.keys[0]
            + "', but X has no column names; fit a pandas DataFrame with string column names or give column indices")
    var found = List[Int](capacity=n)
    var unexpected = List[String]()
    for i in range(n):  # small-loop(the dict's entries, once per fit)
        var at = -1
        for c in range(len(names)):  # small-loop(the fit's column names)
            if names[c] == mono.keys[i]:
                at = c
                break
        found.append(at)
        if at < 0:
            # kept sorted, as scikit-learn sorts them for a message that does not depend on the dict's order
            var pos = 0
            while pos < len(unexpected) and unexpected[pos] < mono.keys[i]:  # small-loop(the unexpected names)
                pos += 1
            if pos < len(unexpected) and unexpected[pos] == mono.keys[i]:
                continue
            unexpected.append(mono.keys[i].copy())
            var k = len(unexpected) - 1
            while k > pos:  # small-loop(the unexpected names)
                unexpected[k] = unexpected[k - 1].copy()
                k -= 1
            unexpected[pos] = mono.keys[i].copy()
    if len(unexpected) > 0:
        if not sk:
            raise Error("ValueError: mojolearn: monotone_constraints names feature '" + unexpected[0]
                + "', which is not a column of X")
        var listed = String("[")
        for k in range(min(len(unexpected), 5)):  # small-loop(at most five names, refusal words only)
            if k > 0:
                listed += ", "
            listed += "'" + unexpected[k] + "'"
        if len(unexpected) > 5:
            listed += ", '...'"
        raise Error("ValueError: monotonic_cst contains " + String(len(unexpected)) + " unexpected feature names: "
            + listed + "].")
    while len(options) < GBDT_FIT_NAMES_AT:  # small-loop(the option words before this one: eval_at's)
        options.append(0.0)
    if len(options) != GBDT_FIT_NAMES_AT:
        raise Error("mojolearn: internal error (please report it): a Gbdt fit's option words hold "
            + String(len(options)) + " words before its named constraints, " + String(GBDT_FIT_NAMES_AT)
            + " expected")
    options.append(Float64(n))
    for i in range(n):  # small-loop(the dict's entries, once per fit)
        options.append(Float64(found[i]))
        options.append(mono.numbers[i])
