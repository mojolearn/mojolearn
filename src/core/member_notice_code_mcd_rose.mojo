# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w1037a, 2026-12-28). No import, no
state: one constant, imported by its producer (decomposition/xdecomp_member.mojo `_fit_mcd`), by signal/csp.mojo, which
reads it among the notices of the fits it asked for, and by core/member_notice_text.mojo (its category and words)."""

#: C-step searches of a minimum covariance determinant fit whose determinant went up between two steps, so that the step
#: before was kept (a: how many): scikit-learn's RuntimeWarning (sklearn/covariance/_robust_covariance.py `_c_step`,
#: scikit-learn 1.9.1), one for all of them.
comptime MEMBER_NOTICE_MCD_ROSE = 62
