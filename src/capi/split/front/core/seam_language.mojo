# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_language.mojo IN A SPLIT BUILD (lane split-build round 2; staged over it by tools/ops/capi_split.py): the
same names, each call through the language unit's entry (core/split_unit.mojo SPLIT_OP_SEAM; capi/split/unit_language.mojo
answers with the direct call). Once per save, load, format question or digest_ read. Imports no language-model module."""
from core.device_route import DeviceRoute
from core.split_unit import (
    split_unit_seam, SEAM_BYTE_LM_MODEL_SAVE, SEAM_BYTE_LM_FROM_CHECKPOINT, SEAM_BYTE_LM_DIGEST,
)
from core.byte_lm_format import byte_lm_model_format_is  # lane untangle-front: words, moved to core/ (rule d)
from core.split_unit_names import SPLIT_UNIT_LMBYTE


def seam_byte_lm_model_save(state: Int) raises -> List[UInt8]:
    var out = List[UInt8]()
    var addresses: List[Int] = [Int(UnsafePointer(to=out))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_LMBYTE, SEAM_BYTE_LM_MODEL_SAVE, addresses, ints^)
    return out^


@always_inline
def seam_byte_lm_model_format_is(bytes: Int, length: Int) raises -> Bool:
    """The format test itself (training/byte_lm_format.mojo, model-free): no unit is opened to ask a file's format."""
    return byte_lm_model_format_is(bytes, length)


def seam_byte_lm_trainer_from_checkpoint_bytes(bytes: Int, length: Int, resident: Int, route: DeviceRoute) raises -> Int:
    var addresses: List[Int] = [Int(UnsafePointer(to=route))]
    var ints: List[Int] = [bytes, length, resident]
    var trainer = split_unit_seam(SPLIT_UNIT_LMBYTE, SEAM_BYTE_LM_FROM_CHECKPOINT, addresses, ints^)
    _ = route
    return trainer


def seam_byte_lm_member_digest(state: Int, training: Bool) raises -> String:
    var out = String("")
    var addresses: List[Int] = [Int(UnsafePointer(to=out))]
    var ints: List[Int] = [state, 1 if training else 0]
    _ = split_unit_seam(SPLIT_UNIT_LMBYTE, SEAM_BYTE_LM_DIGEST, addresses, ints^)
    return out^
