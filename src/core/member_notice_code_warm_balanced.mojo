# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w665, 2026-12-23). No import, no
state: one constant, imported by its producer (ensemble/forest_member_run.mojo `_fit`, `_warm_plan`) and by
core/member_notice_text.mojo (its category and words) only."""

#: A forest classifier's fit with warm_start=True and class_weight='balanced' (RandomForestClassifier,
#: ExtraTreesClassifier): scikit-learn's UserWarning that the preset is not recommended for warm_start
#: (sklearn/ensemble/_forest.py ForestClassifier._validate_y_class_weight, scikit-learn 1.9.1), raised at every such
#: fit, the first included. a, b unused.
comptime MEMBER_NOTICE_WARM_BALANCED = 33
