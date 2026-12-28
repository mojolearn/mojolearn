# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w1034a, 2026-12-28). No import, no state:
one constant, imported by its producer (xtrees/trees_ada_fit_run.mojo) and by core/member_notice_text.mojo (its category and
words) only."""

#: AdaBoost's weights summed to infinity after round a, and the rounds stopped (sklearn/ensemble/_weight_boosting.py `fit`,
#: scikit-learn 1.9.1). b unused.
comptime MEMBER_NOTICE_BOOST_OVERFLOW = 60  # 59 is MEMBER_NOTICE_CALIBRATION_WEIGHTS
