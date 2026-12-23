# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w748). No import, no state: one
constant, imported by its producer (hierarchy/hierarchy_member.mojo) and by core/member_notice_text.mojo (its category
and words) only."""

#: Birch fitted by a GPU library (a = the rows put into the tree): the clustering feature tree's insertion ran on the
#: CPU, one row after the other, because each row's place depends on every row before it (hierarchy/cf_tree.mojo); the
#: grouping of the subclusters, the labels and the distances ran on the GPU. Said once per fit and per partial_fit
#: with rows, never silent (AGENTS.md "A GPU request is never silently served on the CPU"). Not scikit-learn's.
comptime MEMBER_NOTICE_BIRCH_TREE_HOST = 43
