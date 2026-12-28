# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Which families' classifiers take a multilabel indicator y (rows x labels, 0 / 1) as ONE target of one logistic output
a label: MLPClassifier (scikit-learn's) and CNNClassifier. A leaf: the host door and the state operations read it, no
library unit's shared table does. Two compares, once per fit or score."""
from core.member_families import MEMBER_FAMILY_CNN, MEMBER_FAMILY_MLP


@always_inline
def member_labels_indicator_family(family: Int) -> Bool:
    return family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_CNN
