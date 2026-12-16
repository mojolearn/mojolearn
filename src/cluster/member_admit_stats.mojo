# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATS UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branch of core/member_host_surface.mojo's
`member_host_admit_shape` for Graph (cluster/graph_member.mojo: the door's graph admission, empty X in
admit_family's words, square, before FIT_X; audit-p3-n-graph SHARED NEED 2), moved here unchanged
(core/member_admit_linear.mojo's note). Family code (the stats unit's). Once per public call."""
from core.member_abi import MemberMatrix
from core.member_families import MEMBER_FAMILY_GRAPH
from cluster.graph_admit import graph_member_admit_shape  # split-stack-nbr W8 (the admission without the member)
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_SHAPE

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]


def stats_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """`member_host_admit_shape`: a Graph state made by name (`kind` >= 0). True: the family's rule ran."""
    if family == MEMBER_FAMILY_GRAPH and kind >= 0:
        graph_member_admit_shape(kind, x)
        return True
    return False


def member_admit_stats_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The stats unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_SHAPE:
        var ran = stats_admit_shape(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = 1 if ran else 0
        return True
    return False
