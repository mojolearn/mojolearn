# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w1012a). No import, no state: one
constant, imported by its producer (hdbscan/hdbscan_member.mojo `_fit_owned`) and by core/member_notice_text.mojo (its
category and words) only."""

#: HDBSCAN(metric='precomputed') whose minimum spanning tree holds an edge of infinite weight: the matrix's missing distances
#: leave the rows unconnected at this min_samples; scikit-learn's UserWarning (sklearn/cluster/_hdbscan/hdbscan.py
#: `_hdbscan_brute`, scikit-learn 1.9.1). a, b unused.
comptime MEMBER_NOTICE_HDBSCAN_MISSING = 57  # 56 is another lane's of the same day (MEMBER_NOTICE_NOT_SYMMETRIC)
