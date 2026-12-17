# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH CONSTRUCTIONS BY NAME THE FOREST-FROM-ARRAYS LOADER MAKES (lane split-seams-b, 2026-12-08; 2026-12-17: the
four forest classes' `from_arrays`, which replaced HostForest; HostForest.from_file and HostGBDT.from_file are gone,
load_model reads those files): ensemble/host_forest_admit.mojo `host_forest_new_named` makes them, and the shared
construction (core/member_host_params.mojo) asks this file without compiling the trees family's loader
(core/seam_host_forest.mojo makes the construction). Compares only; once per construction by name."""
from core.member_families import MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES
from core.member_schema_types import SchemaEstimator

#: The named constructors' method name (core/schema/forest.json and extra_trees.json "<Class>.from_arrays").
comptime FOREST_FROM_ARRAYS = ".from_arrays"


def host_forest_serves(e: SchemaEstimator) -> Bool:
    """RandomForestClassifier / RandomForestRegressor (family 14) and ExtraTreesClassifier / ExtraTreesRegressor
    (family 15) `.from_arrays`: one family compare for every construction by name, then the name's suffix for those two
    families only."""
    if e.family != MEMBER_FAMILY_FOREST and e.family != MEMBER_FAMILY_EXTRA_TREES:
        return False
    return e.name.endswith(FOREST_FROM_ARRAYS)
