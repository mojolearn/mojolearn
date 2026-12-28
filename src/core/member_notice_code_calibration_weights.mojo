# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1034, 2026-12-28). No import, no state: one
constant, imported by its producer (ensemble/ensemble_member.mojo `_fit_cal`) and by core/member_notice_text.mojo (its
category and words) only."""

#: CalibratedClassifierCV.fit(sample_weight=) over an estimator whose fit takes none: scikit-learn's UserWarning "Since ..
#: does not appear to accept sample_weight, sample weights will only be used for the calibration itself. .."
#: (sklearn/calibration.py fit, scikit-learn 1.9.1). a, b unused; the estimator's name is the record's.
comptime MEMBER_NOTICE_CALIBRATION_WEIGHTS = 59  # 58 is another lane's of the same day (MEMBER_NOTICE_PROBA_SUM)
