# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w732). No import, no state: one
constant, imported by its producer (x_linear/cd_member.mojo) and by core/member_notice_text.mojo (its category and
words) only."""

#: Lasso / ElasticNet given a Gram matrix as precompute, whose fit_intercept centered the columns: scikit-learn's
#: UserWarning "Gram matrix was provided but X was centered to fit intercept: recomputing Gram matrix."
#: (sklearn/linear_model/_base.py `_pre_fit`, scikit-learn 1.9.1).
comptime MEMBER_NOTICE_GRAM_RECOMPUTED = 36
