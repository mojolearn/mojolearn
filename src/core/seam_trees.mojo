# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FRONT'S CALLS INTO THE TREES FAMILIES (lane split-seams-a, round 3, 2026-12-08; the form of core/seam_neural.mojo):
the places the core's shared code calls a trees member's own body. In the single library they are these direct calls,
inlined (@always_inline: the same code as before, no call added). A split build stages
capi/split/front/core/seam_trees.mojo over this file: the same names, each call made through the trees unit's entry
(core/split_unit.mojo SPLIT_OP_SEAM; ids in core/seam_ids_a.mojo), so the front compiles no trees member.

Each is called once per construction or late-bound family's first construction (each wrapper says which); none is on
a fit's, a predict's or a step's path.
"""
from core.member_families import MEMBER_FAMILY_EXPLAIN
from core.member_late_entry import member_late_publish
from xtrees.explain_member import explain_member_v1


@always_inline
def seam_explain_publish_late() raises:
    """Explain's member entry, late-bound (core/member_late_entry.mojo), as core/member_state_ops.mojo
    `member_state_publish_late` publishes it before a construction. A split build publishes it at the HELLO of
    the unit that holds the family instead (capi/split/unit_explain.mojo since lane w981), before any route of the unit."""
    member_late_publish(MEMBER_FAMILY_EXPLAIN, explain_member_v1)
