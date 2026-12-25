# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w850). No import, no state: one
constant, imported by its producer (x_linear/xlinear_member.mojo) and by core/member_notice_text.mojo only."""

#: LarsCV (a = 0) / LassoLarsCV (a = 1) given a Gram matrix as precompute: scikit-learn's warning that it cannot be an
#: array there (sklearn/linear_model/_least_angle.py LarsCV.fit, scikit-learn 1.9.1).
comptime MEMBER_NOTICE_LARS_CV_GRAM = 52
