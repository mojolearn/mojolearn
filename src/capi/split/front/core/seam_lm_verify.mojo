# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_lm_verify.mojo IN A SPLIT BUILD (lane split-build round 2; staged over it by tools/ops/capi_split.py): the
two language-model verify commands through the language unit's entry. Once per command. Imports no model."""
from core.split_unit import split_unit_seam, SEAM_VERIFY_GENERATION, SEAM_VERIFY_CAUSAL_LM
from core.split_unit_names import SPLIT_UNIT_LMCAUSAL


def seam_verify_generation(device: String, out_path: String, expect_path: String) raises -> String:
    var out = String("")
    var addresses: List[Int] = [Int(UnsafePointer(to=device)), Int(UnsafePointer(to=out_path)),
                                Int(UnsafePointer(to=expect_path)), Int(UnsafePointer(to=out))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_LMCAUSAL, SEAM_VERIFY_GENERATION, addresses, ints^)
    _ = device
    _ = out_path
    _ = expect_path
    return out^


def seam_verify_causal_lm(device: String, formats_text: String, out_path: String, left_path: String,
                          right_path: String) raises -> String:
    var out = String("")
    var addresses: List[Int] = [Int(UnsafePointer(to=device)), Int(UnsafePointer(to=formats_text)),
                                Int(UnsafePointer(to=out_path)), Int(UnsafePointer(to=left_path)),
                                Int(UnsafePointer(to=right_path)), Int(UnsafePointer(to=out))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_LMCAUSAL, SEAM_VERIFY_CAUSAL_LM, addresses, ints^)
    _ = device
    _ = formats_text
    _ = out_path
    _ = left_path
    _ = right_path
    return out^
