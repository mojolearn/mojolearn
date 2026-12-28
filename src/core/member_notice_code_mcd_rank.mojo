# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w1037a, 2026-12-28). No import, no
state: one constant, imported by its producer (decomposition/xdecomp_member.mojo `_fit_mcd`) and by
core/member_notice_text.mojo (its category and words) only."""

#: A MinCovDet or EllipticEnvelope fit on rows whose X'X is not of full rank (no operands): scikit-learn's UserWarning
#: (sklearn/covariance/_robust_covariance.py MinCovDet.fit, scikit-learn 1.9.1).
comptime MEMBER_NOTICE_MCD_RANK = 61  # 59 and 60 are another lane's of the same day (CALIBRATION_WEIGHTS, BOOST_OVERFLOW)
