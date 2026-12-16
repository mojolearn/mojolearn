# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHARED CONSTRUCTION'S CALL INTO THE SAVED-FOREST LOADER (lane split-seams-b, 2026-12-08):
core/member_host_params.mojo makes HostForest, HostForest.from_file and HostGBDT.from_file by name through the trees
family's loader (core/host_forest_admit.mojo `host_forest_new_named`). In the single library the direct call below; a
split build stages capi/split/front/core/seam_host_forest.mojo over this file (the same name through the trees unit,
SEAM_HOST_FOREST_NEW). Which constructions go here: core/host_forest_words.mojo `host_forest_serves`. Once per such
construction."""
from core.member_schema_types import SchemaEstimator, SchemaValue
from core.member_host_door import MemberNamed
from ensemble.host_forest_admit import host_forest_new_named


@always_inline
def seam_host_forest_new_named(index: Int, e: SchemaEstimator, keys: List[String],
                               values: List[SchemaValue]) raises -> MemberNamed:
    """core/host_forest_admit.mojo `host_forest_new_named`."""
    return host_forest_new_named(index, e, keys, values)
