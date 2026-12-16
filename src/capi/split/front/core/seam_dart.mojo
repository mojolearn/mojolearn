# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_dart.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same name through the trees unit's entry (core/split_unit.mojo SPLIT_OP_SEAM;
capi/split/unit_trees.mojo answers with the direct call). Once per DART construction. Imports no trees module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_TREES
from core.seam_ids_a import SEAM_DART_SCHEMA_FINISH


def seam_dart_schema_finish(kind: Int, mut words: List[Float64]) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=words))]
    var ints: List[Int] = [kind]
    _ = split_unit_seam(SPLIT_UNIT_TREES, SEAM_DART_SCHEMA_FINISH, addresses, ints^)
    _ = words
