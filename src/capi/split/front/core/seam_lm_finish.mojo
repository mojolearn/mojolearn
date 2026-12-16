# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_lm_finish.mojo IN A SPLIT BUILD (lane split-build round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same name through the lmbyte unit's entry (core/split_unit.mojo SPLIT_OP_SEAM;
capi/split/unit_lmbyte.mojo answers with the direct call). Once per ByteLanguageModelConfig construction. Imports no
byte-LM module."""
from core.split_unit import split_unit_seam, SEAM_BYTE_LM_CONFIG_FINISH
from core.split_unit_names import SPLIT_UNIT_LMBYTE


def seam_byte_lm_config_finish(kind: Int, mut words: List[Float64]) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=words))]
    var ints: List[Int] = [kind]
    _ = split_unit_seam(SPLIT_UNIT_LMBYTE, SEAM_BYTE_LM_CONFIG_FINISH, addresses, ints^)
    _ = words
