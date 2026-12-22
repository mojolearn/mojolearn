# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w665, 2026-12-23). No import, no
state: one constant, imported by its producer (ensemble/forest_member_run.mojo `_warm_plan`) and by
core/member_notice_text.mojo (its category and words) only."""

#: A forest's warm fit with n_estimators unchanged (warm_start=True on a fitted RandomForest / ExtraTrees classifier or
#: regressor, RandomTreesEmbedding or IsolationForest): no tree is fitted; scikit-learn's UserWarning "Warm-start fitting
#: without increasing n_estimators does not fit new trees." (sklearn/ensemble/_forest.py BaseForest.fit,
#: sklearn/ensemble/_iforest.py through it; scikit-learn 1.9.1). a, b unused.
comptime MEMBER_NOTICE_WARM_NO_TREES = 32
