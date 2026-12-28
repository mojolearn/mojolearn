# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1001, 2026-12-28). No import, no state: one
constant, imported by its producer (model_selection/msel_scorer_other.mojo) and by core/member_notice_text.mojo (its category
and words) only."""

#: A clustering metric scored over numbers that are not whole: scikit-learn's UserWarning "Clustering metrics expects
#: discrete values but received .. values for label, and .. values for target" (sklearn/metrics/cluster/_supervised.py
#: `check_clusterings`, scikit-learn 1.9.1). a, b: the kind of the true labels and of the answer: 0 binary, 1 multiclass,
#: 2 continuous.
comptime MEMBER_NOTICE_CLUSTER_CONTINUOUS = 53
