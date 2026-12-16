# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH CONSTRUCTIONS BY NAME THE SAVED-FOREST LOADER MAKES (lane split-seams-b, 2026-12-08): core/host_forest_admit.mojo
`host_forest_serves`, moved here unchanged so that the shared construction (core/member_host_params.mojo) asks it
without compiling the trees family's loader (core/seam_host_forest.mojo makes the construction). host_forest_admit
imports it back. Compares only; once per construction by name."""
from core.member_families import MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_GBDT
from core.member_schema_types import SchemaEstimator


def host_forest_serves(e: SchemaEstimator) -> Bool:
    """The constructions this file makes: HostForest (core/schema/trees_extra.json: ExtraTrees family 15, kind 2) and
    the two saved-model files' named constructors (lane parity-classic2): "HostForest.from_file" (family 15, kind 2)
    and "HostGBDT.from_file" (core/schema/gbdt.json: Gbdt family 16, kind 6). Lane audit-wire: two integer compares
    per construction by name; a name is compared only for those families and kinds (no new compare for any other
    construction: the GBDT pair is tested only after the ExtraTrees pair fails)."""
    if e.family == MEMBER_FAMILY_EXTRA_TREES and e.kind == 2:
        return e.name == "HostForest" or e.name == "HostForest.from_file"
    return e.family == MEMBER_FAMILY_GBDT and e.kind == 6 and e.name == "HostGBDT.from_file"
