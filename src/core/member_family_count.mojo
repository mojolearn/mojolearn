# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER FAMILY COUNT (lane w622-untangle-hubs, 2026-12-21; moved unchanged out of core/member_families.mojo):
the highest family number of the record (core/member_families.mojo) and its leaves (core/member_family_<name>.mojo)
plus one, the C header's MOJOLEARN_FAMILY_COUNT. Raised with every family added. NO LIBRARY UNIT IMPORTS IT: a
bound every image checks is core/member_families.mojo MEMBER_FAMILIES_LIMIT (fixed), so a family added rebuilds no
unit through this word; the checks and the tools (tools/ops/check_capi_header.py, tools/ops/check_hand_numbers.py)
read it. A leaf: constants only, no import."""

comptime MEMBER_FAMILY_COUNT = 82
