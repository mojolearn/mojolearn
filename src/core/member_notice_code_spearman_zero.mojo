# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"). No import, no state: one constant,
imported by its producer (x_linear/xlinear_member.mojo `_isotonic_fit`) and by core/member_notice_text.mojo only."""

#: IsotonicRegression(increasing='auto'): scikit-learn's UserWarning that the 95% interval of the rank correlation spans
#: zero (sklearn/isotonic.py `check_increasing`, scikit-learn 1.9.1).
comptime MEMBER_NOTICE_SPEARMAN_SPANS_ZERO = 71
