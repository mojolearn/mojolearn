# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Which families' classifiers take a multilabel indicator y (rows x labels, 0 / 1) as ONE target of one logistic output
a label: MLPClassifier (scikit-learn's), CNNClassifier and, lane w1065, the recurrent classifiers. A leaf: the host door
and the state operations read it, no library unit's shared table does. Three compares, once per fit or score."""
from core.member_families import MEMBER_FAMILY_CNN, MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE


@always_inline
def member_labels_indicator_family(family: Int, fit_words: List[Float64]) -> Bool:
    """`fit_words` the record's fit option words: a recurrent classifier made with output='sequence' (its word 1) reads a
    y of several columns as one label a STEP, never as an indicator."""
    return (family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_CNN
            or (family == MEMBER_FAMILY_SEQUENCE and not (len(fit_words) > 1 and fit_words[1] != 0.0)))
