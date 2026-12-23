# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w748). No import, no state: one
constant and its one sentence, imported by its producer (hierarchy/hierarchy_member.mojo) and by
core/member_notice_text.mojo (its category and words) only.

ONE WAY TO SAY "RAN ON THE CPU FOR THIS GPU REQUEST" (audit w748a). Lane w749 (not yet in this branch's base) brings
the shared words of every family: core/host_ran.mojo `host_ran_text` and the notice MEMBER_NOTICE_HOST_RAN (50),
whose part HOST_RAN_PART_CF_TREE is this very fact. Until the two branches meet, this code stays and its sentence
is made by ONE function, `birch_tree_host_text`, in that lane's exact form of words (so a test that looks for "ran
on the CPU for this GPU request" passes before and after). AT THE MERGE: Birch's producer adds
MEMBER_NOTICE_HOST_RAN with HOST_RAN_PART_CF_TREE in place of this code, and this file and its branch of
core/member_notice_text.mojo are deleted; nothing else names them."""

#: Birch fitted by a GPU library (a = the rows put into the tree): the clustering feature tree's insertion ran on the
#: CPU, one row after the other, because each row's place depends on every row before it (hierarchy/cf_tree.mojo); the
#: grouping of the subclusters, the labels and the distances ran on the GPU. Said once per fit and per partial_fit
#: with rows, never silent (AGENTS.md "A GPU request is never silently served on the CPU"). Not scikit-learn's.
comptime MEMBER_NOTICE_BIRCH_TREE_HOST = 43


def birch_tree_host_text() -> String:
    """The notice's one sentence: core/host_ran.mojo `host_ran_text("Birch", "the insertion of the rows into the CF
    tree", "each row is inserted into the tree the rows before it made, so the insertion is sequential")`, word for
    word (module note)."""
    return ("mojolearn Birch: the insertion of the rows into the CF tree ran on the CPU for this GPU request: each "
        + "row is inserted into the tree the rows before it made, so the insertion is sequential")
