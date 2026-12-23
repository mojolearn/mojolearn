# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w708). No import, no state: one
constant, imported by its producers (x_linear/xlinear_member.mojo `_cls_ridge`, glm/linear_member.mojo) and by
core/member_notice_text.mojo (its category and words) only."""

#: A ridge fit with positive=True that max_iter cut: scikit-learn's ConvergenceWarning (a UserWarning subclass there)
#: "The lbfgs solver did not converge. Try increasing max_iter or tol. Currently: max_iter=... and tol=..."
#: (sklearn/linear_model/_ridge.py `_solve_lbfgs`, scikit-learn 1.9.1). a: max_iter (-1: None), b: tol.
comptime MEMBER_NOTICE_RIDGE_POSITIVE_CUT = 34
