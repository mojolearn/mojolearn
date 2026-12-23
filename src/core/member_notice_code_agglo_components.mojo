# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w735). No import, no state: one
constant, imported by its producer (hierarchy/hierarchy_member.mojo) and by core/member_notice_text.mojo (its category
and words) only."""

#: AgglomerativeClustering or FeatureAgglomeration given a connectivity matrix of several connected components (a = how
#: many), which the tree joins: scikit-learn's UserWarning "the number of connected components of the connectivity matrix is
#: %d > 1. Completing it to avoid stopping the tree early." (sklearn/cluster/_agglomerative.py `_fix_connectivity`,
#: scikit-learn 1.9.1).
comptime MEMBER_NOTICE_AGGLO_COMPONENTS = 38
