# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE w55-schema-tables (2026-12-13), in its range 700-709: the ids a unit answers under
core/split_unit.mojo SPLIT_OP_SEAM for the estimator schema's packed tables. A LEAF: constants only, no import
(tools/ops/check_split_seams.py reads the seam ids from core/seam_ids*.mojo)."""

#: an estimator's packed schema row (core/member_schema_seam.mojo; asked by the split form of
#: core/member_schema_rows.mojo, answered by the root of the unit that holds the estimator's family with its own
#: core/member_schema_rows_<unit>.mojo): ints [seam, the estimator's table index], addresses [an Int[4] the unit
#: fills: the row's address and byte count, its pool's address and byte count]. Once per estimator per binary.
comptime SEAM_SCHEMA_ROWS = 700
