# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""spectral/seam_sparse_linalg.mojo IN A SPLIT BUILD (lane w768a, 2026-12-23; staged over it by tools/ops/capi_split.py,
overlay "spectral/seam_sparse_linalg.mojo", for the front and every unit): the same name, one call of the spectral unit
(capi/split/unit_spectral.mojo answers SEAM_SPARSE_LINALG with the direct call; the cluster unit's until lane w981). Once per solve (the single form's note).
The three request lists cross by address and are read during the call; the RESULT is minted in the process's one store.
Imports no spectral module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_SPECTRAL
from core.seam_ids_u3 import SEAM_SPARSE_LINALG


def seam_sparse_linalg(operation: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    var answer = List[Int](length=1, fill=0)
    var at: List[Int] = [Int(addresses.unsafe_ptr()), Int(ints.unsafe_ptr()), Int(floats.unsafe_ptr()),
                         Int(answer.unsafe_ptr())]
    var words: List[Int] = [operation, len(addresses), len(ints), len(floats)]
    _ = split_unit_seam(SPLIT_UNIT_SPECTRAL, SEAM_SPARSE_LINALG, at, words^)
    _ = len(addresses)  # read through their addresses during the call
    _ = len(ints)
    _ = len(floats)
    return answer[0]
