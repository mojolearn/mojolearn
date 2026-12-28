# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A make_scorer's METRIC READS PAST (audit w1073a): a pos_label given beside an average other than 'binary'.
scikit-learn's precision, recall, F and Jaccard scores ignore it and warn (metrics/_classification.py
`_check_set_wise_labels`); so does every reader of the scorer here: a search, a scorer called on an estimator and a tuned
threshold. The words are that warning's, a UserWarning, once a fit or a call, as Python's default filter shows it. A leaf:
words in, words out; once per scorer per notice read. No state."""
from core.member_schema_text import schema_text_repr
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SchemaValue
from core.member_state_entry import member_state_find


def scorer_ignored_words(metric: String, keys: List[String], values: List[SchemaValue]) -> String:
    """The warning of a make_scorer over `metric` with these keywords; empty: it has none."""
    if (metric != "precision_score" and metric != "recall_score" and metric != "f1_score" and metric != "fbeta_score"
            and metric != "jaccard_score"):
        return String("")
    var average = -1
    var positive = -1
    for i in range(len(keys)):  # small-loop(the scorer's keywords)
        if keys[i] == "average":
            average = i
        elif keys[i] == "pos_label":
            positive = i
    if average < 0 or positive < 0 or (values[average].kind == SCHEMA_VALUE_TEXT and values[average].text == "binary"):
        return String("")
    ref pos = values[positive]
    var one = pos.kind == SCHEMA_VALUE_NONE  # (Python's `pos_label in (None, 1)`: True and 1.0 are 1)
    if pos.kind == SCHEMA_VALUE_INT or pos.kind == SCHEMA_VALUE_BOOL:
        one = pos.integer == 1
    elif pos.kind == SCHEMA_VALUE_FLOAT:
        one = pos.number == 1.0
    if one:
        return String("")
    return ("Note that pos_label (set to " + schema_text_repr(pos) + ") is ignored when average != 'binary' (got "
            + schema_text_repr(values[average]) + "). You may use labels=[pos_label] to specify a single positive class.")


def scorer_ignored_text(handle: Int) -> String:
    """`scorer_ignored_words` of the make_scorer state `handle`; empty for a handle that is freed or no such state."""
    try:
        ref record = member_state_find(handle)[].record
        for i in range(len(record.keys)):  # small-loop(the specification's named values)
            if record.keys[i] == "score_func":
                return scorer_ignored_words(record.values[i].text, record.keys, record.values)
    except:
        pass
    return String("")
