# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1289d). No import, no state: one
constant, imported by its producers (glm/logistic_member.mojo, x_linear/xlinear_member.mojo `_logcv_fit`) and by
core/member_notice_text.mojo (its category and words) only."""

#: A fit by solver='sag' or 'saga' whose passes over the rows came to max_iter: scikit-learn's ConvergenceWarning (a
#: UserWarning subclass there) "The max_iter was reached which means the coef_ did not converge"
#: (sklearn/linear_model/_sag.py `sag_solver`: n_iter_ == max_iter, so a fit that its last pass settled says it too). No
#: operands; one a fit, however many of a cross-validation's fits it holds for.
comptime MEMBER_NOTICE_SAG_CUT = 74
