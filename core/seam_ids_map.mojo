# SPDX-License-Identifier: Apache-2.0
"""THE SEAM IDS OF LANE UNTANGLE2-MAP (2026-12-09; its range 500-539, core/split_unit.mojo SPLIT_OP_SEAM). A leaf: no
imports, so the single forms, their split forms (capi/split/front/**) and the unit roots read the same words. Id 500
(the nbr stack's whole host k-NN search) is core/seam_ids_nbr.mojo's, beside the stack's other searches.

THE RULE: each seam here is crossed once per function plan or once per whole operation, never per row, element,
iteration or step; the split form resolves its answer through the owning unit and the caller keeps it (a function
plan holds its row for the process)."""

# ---- pkpd/seam_pkpd.mojo: the pkpd operations table of this column, the linalg function table's companion
#: (decomposition/function_rows_f3a.mojo `fn_f3a_route`, once per function plan). Layout: addresses [the caller's Int
#: the unit writes the entry's code address into] | ints [] . Answered by the stats unit (pkpd/seam_pkpd_answer.mojo).
comptime SEAM_STATS_PKPD_ENTRY = 501
