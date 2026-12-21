# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""training/seam_byte_parallel.mojo IN A SPLIT BUILD (lane w540-p4, NO_DUPLICATES P4, 2026-12-20; staged over it by
tools/ops/capi_split.py, overlay "training/seam_byte_parallel.mojo", for the front and every unit): the same name, one
call of the meta unit (capi/split/unit_meta.mojo answers SEAM_BYTE_PARALLEL with training/byte_parallel_entry.mojo
`byte_parallel_run` over the same words). Imports no family or stack module: every word is an int."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_META
from core.seam_ids_w57 import SEAM_BYTE_PARALLEL


def byte_parallel_call(words: List[Int]) raises -> Int:
    var addresses = List[Int]()
    return split_unit_seam(SPLIT_UNIT_META, SEAM_BYTE_PARALLEL, addresses, words.copy())
