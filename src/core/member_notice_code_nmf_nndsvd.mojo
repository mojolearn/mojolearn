# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w736a). No import, no state: one
constant, imported by its producer (decomposition/xdecomp_member.mojo `_export_notices`) and by
core/member_notice_text.mojo (its category and words) only."""

#: An NMF fit with solver='mu' and init='nndsvd': scikit-learn's UserWarning that the multiplicative update keeps the
#: start's zeros (sklearn/decomposition/_nmf.py NMF._check_params, scikit-learn 1.9.1). No operand.
comptime MEMBER_NOTICE_NMF_NNDSVD_ZEROS = 42
