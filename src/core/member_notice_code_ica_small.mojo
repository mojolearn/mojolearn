# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w768a). No import, no state: one
constant, imported by its producer (decomposition/xdecomp_member.mojo `_export_notices`) and by
core/member_notice_text.mojo (its category and words) only."""

#: A FastICA fit with whiten_solver='eigh' that raised an eigenvalue of the centred X^T X to its floor: scikit-learn's
#: UserWarning (sklearn/decomposition/_fastica.py `_fit_transform`, scikit-learn 1.9.1). No operand.
comptime MEMBER_NOTICE_ICA_SMALL_VALUES = 44
