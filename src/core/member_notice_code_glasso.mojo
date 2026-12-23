# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w734). No import, no state: one
constant, imported by its producer (covariance/covariance_member.mojo) and by core/member_notice_text.mojo (its
category and words) only."""

#: A graphical lasso that max_iter cut: scikit-learn's ConvergenceWarning (a UserWarning subclass there)
#: "graphical_lasso: did not converge after ... iteration: dual gap: ..." (sklearn/covariance/_graph_lasso.py
#: `_graphical_lasso`, scikit-learn 1.9.1). a: max_iter, b: the last dual gap.
#: (37 and 38 are lane w735's.)
comptime MEMBER_NOTICE_GLASSO_CUT = 39
