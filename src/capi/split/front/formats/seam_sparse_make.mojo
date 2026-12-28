# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""formats/seam_sparse_make.mojo IN A SPLIT BUILD (lane w1046, 2026-12-28; staged over it by tools/ops/capi_split.py, overlay
"formats/seam_sparse_make.mojo", for the front and every unit): the same name, one call of the sparse constructors' unit
(capi/split/unit_sparsemake.mojo answers SEAM_SPARSE_FORMATTED with the direct call). Once per call that asks for a format
beside csr. The RESULT is minted in the process's one store. Imports no formats module."""
from core.seam_ids_u3 import SEAM_SPARSE_FORMATTED
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_SPARSEMAKE


def seam_sparse_formatted(descriptor: Int, rows: Int, cols: Int, format: Int) raises -> Int:
    var answer = List[Int](length=1, fill=0)
    var at: List[Int] = [descriptor, Int(answer.unsafe_ptr())]
    var words: List[Int] = [rows, cols, format]
    _ = split_unit_seam(SPLIT_UNIT_SPARSEMAKE, SEAM_SPARSE_FORMATTED, at, words^)
    return answer[0]
