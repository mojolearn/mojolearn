# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w1005a, 2026-12-28). No import, no
state: one constant, imported by its producer (mixedmodels/mixedmodels_member.mojo `_fit_gee`) and by
core/member_notice_text.mojo (its category and words) only."""

#: GEE with cov_struct Nested: a group's working correlation had no Cholesky factor in some iteration (statsmodels'
#: SingularMatrixWarning, genmod/cov_struct.py `covariance_matrix_solve`, statsmodels 0.15.0). a = 1: every such one was
#: brought to a factor; a = 2: for one, none was found and the identity was taken.
comptime MEMBER_NOTICE_GEE_PROJECTION = 55  # 53 and 54 are lane w1001's (cluster labels, unweighted scores): two lanes took 53 the same day; the merge moved this one
