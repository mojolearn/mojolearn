# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1096, 2026-12-29). No import, no
state: one constant, imported by its producer (kernel_methods/kernel_ridge_member.mojo `_fit`) and by
core/member_notice_text.mojo (its category and words) only."""

#: A KernelRidge fit whose K + alpha I did not factor (no operands): scikit-learn's UserWarning
#: (sklearn/linear_model/_ridge.py `_solve_cholesky_kernel`, scikit-learn 1.9.1).
comptime MEMBER_NOTICE_RIDGE_SINGULAR = 72  # 70 and 71 are MEMBER_NOTICE_FRIEDMAN_MSE and MEMBER_NOTICE_SPEARMAN_SPANS_ZERO
