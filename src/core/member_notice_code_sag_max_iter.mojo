# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1336). No import, no state: one
constant, imported by its producers (glm/linear_member.mojo, x_linear/xlinear_member.mojo `_cls_named`) and by
core/member_notice_text.mojo (its category and words) only."""

#: A 'sag' or 'saga' fit whose epochs reached max_iter: scikit-learn's ConvergenceWarning "The max_iter was reached which
#: means the coef_ did not converge" (sklearn/linear_model/_sag.py `sag_solver`, scikit-learn 1.10.0). a, b: 0.
comptime MEMBER_NOTICE_SAG_MAX_ITER = 74  # 72 and 73 are MEMBER_NOTICE_RIDGE_SINGULAR and MEMBER_NOTICE_RIDGE_HOME
