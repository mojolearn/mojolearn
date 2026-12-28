# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w1025a, 2026-12-28). No import, no
state: one constant, imported by its producer (spectral/spectral_member.mojo) and by core/member_notice_text.mojo (its
category and words) only."""

#: SpectralClustering or SpectralEmbedding given an affinity matrix that is not symmetric, solved as its average with its
#: transpose (no operands): scikit-learn's UserWarning "Array is not symmetric, and will be converted to symmetric by
#: average with its transpose." (sklearn/utils/validation.py `check_symmetric`, scikit-learn 1.9.1).
comptime MEMBER_NOTICE_NOT_SYMMETRIC = 56
