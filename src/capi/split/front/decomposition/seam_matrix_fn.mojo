# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""decomposition/seam_matrix_fn.mojo IN A SPLIT BUILD (lane w811, 2026-12-24; staged over it by tools/ops/capi_split.py,
overlay "decomposition/seam_matrix_fn.mojo", for the front and every unit): the same name, one call of the decomposition
unit (capi/split/unit_decomposition.mojo answers SEAM_MATRIX_FN with the direct call). Once per restart cycle of a
funm_multiply_krylov call (the single form's note). The three request lists cross by address and are read during the
call; the RESULT is minted in the process's one store. Imports no decomposition module but the request's words."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_DECOMPOSITION
from core.seam_ids_u3 import SEAM_MATRIX_FN


def seam_matrix_fn(operation: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises -> Int:
    var answer = List[Int](length=1, fill=0)
    var at: List[Int] = [Int(addresses.unsafe_ptr()), Int(ints.unsafe_ptr()), Int(floats.unsafe_ptr()),
                         Int(answer.unsafe_ptr())]
    var words: List[Int] = [operation, len(addresses), len(ints), len(floats)]
    _ = split_unit_seam(SPLIT_UNIT_DECOMPOSITION, SEAM_MATRIX_FN, at, words^)
    _ = len(addresses)  # read through their addresses during the call
    _ = len(ints)
    _ = len(floats)
    return answer[0]
