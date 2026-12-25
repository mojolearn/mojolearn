# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHARED STATE OPERATIONS' CALLS INTO A FAMILY (lane split-seams-b, 2026-12-08): core/member_state_ops.mojo asks
the NLME family for a from_nmtran construction's merged values (core/state_ops_nlme.mojo). In the single library the
direct call below; a split build stages capi/split/front/core/seam_state.mojo over this file (the same name, through the
pharma unit's entry, SEAM_NMTRAN_VALUES). Once per from_nmtran construction."""
from core.member_schema_types import SchemaEstimator, SchemaValue
from nlme.state_ops_nlme import nlme_nmtran_values


@always_inline
def seam_nmtran_values(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], mut names: List[String],
                       mut settings: List[SchemaValue]) raises -> Bool:
    """core/state_ops_nlme.mojo `nlme_nmtran_values`."""
    return nlme_nmtran_values(e, keys, values, names, settings)
