# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w735). No import, no state: one
constant, imported by its producer (hierarchy/hierarchy_member.mojo) and by core/member_notice_text.mojo (its category
and words) only."""

#: Birch whose tree holds fewer subclusters than n_clusters (a = the subclusters, b = n_clusters): the subclusters are the
#: clusters. scikit-learn's ConvergenceWarning (a UserWarning subclass there) "Number of subclusters found (%d) by BIRCH is
#: less than (%d). Decrease the threshold." (sklearn/cluster/_birch.py `_global_clustering`, scikit-learn 1.9.1).
#: (37 is the graphical lasso's notice.)
comptime MEMBER_NOTICE_BIRCH_SUBCLUSTERS = 40
