# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w708a). No import, no state: one
constant, imported by its producer (x_linear/ridge_scoring.mojo) and by core/member_notice_text.mojo only."""

#: RidgeCV / RidgeClassifierCV with a `scoring` and a cv whose metric refused one split's predictions: that score is
#: NaN (GridSearchCV's error_score=nan and its "Scoring failed" UserWarning, sklearn/model_selection/_validation.py
#: `_score`, scikit-learn 1.9.1). a: the split's index, b: the alpha's index in `alphas`.
comptime MEMBER_NOTICE_CV_SCORE_FAILED = 35
