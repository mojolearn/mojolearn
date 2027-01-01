# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_split.mojo IN A SPLIT BUILD (lane split-seams-b, 2026-12-08; staged over it by tools/ops/capi_split.py):
the same name, through the entry of the unit that holds the SPLIT family (SPLIT_OP_SEAM with SEAM_SPLIT_SPEC; the unit
answers with core/split_member.mojo `split_member_answer`). Once per construction that reads a splitter cv. Imports
no family module.

Lane seams (2026-12-10): `seam_split_resample_of_handle` the same way (SEAM_SPLIT_RESAMPLE, core/seam_ids_w3.mojo),
once per stats call with `method=`."""
from core.msel_split_words import MselSplitSpec  # lane untangle-front (rule d: was model_selection/msel_split_spec_run)
from core.msel_split_words import StBootstrap, StResample  # lane seams: the resampling words' types (a core word module)
from core.member_families import MEMBER_FAMILY_SPLIT
from core.split_unit import split_unit_seam
# (the map of the one family this form asks, not the whole map: tools/ops/capi_split.py SPLIT_FAMILY_LEAVES)
from core.split_unit_map_families_split import split_unit_of_family
from core.seam_ids_b import SEAM_SPLIT_SPEC
from core.seam_ids_w3 import SEAM_SPLIT_BOOTSTRAP, SEAM_SPLIT_RESAMPLE, SEAM_SPLIT_WORD_SPLITS
from core.abi.abi_core import MemberCall, MemberMatrix
from core.seam_front_words import PrepSplitsHeld


def seam_split_spec_of_handle(handle: Int) raises -> MselSplitSpec:
    var spec = MselSplitSpec()
    var addresses: List[Int] = [Int(Pointer(to=spec))]
    var ints: List[Int] = [handle]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_SPLIT), SEAM_SPLIT_SPEC, addresses, ints^)
    return spec^


def seam_split_resample_of_handle(handle: Int, allow_mc: Bool, who: String) raises -> StResample:
    var resample = StResample(False, 0, 0)
    var addresses: List[Int] = [Int(Pointer(to=resample)), Int(Pointer(to=who))]
    var ints: List[Int] = [handle, 1 if allow_mc else 0]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_SPLIT), SEAM_SPLIT_RESAMPLE, addresses, ints^)
    return resample^


def seam_split_word_splits(word: Float64, call: MemberCall, n: Int, mut held: PrepSplitsHeld) raises -> MemberMatrix:
    """Once per nested fit given a splitter."""
    var rows = MemberMatrix()
    var cv = word
    var addresses: List[Int] = [Int(Pointer(to=call)), Int(Pointer(to=held)), Int(Pointer(to=rows)), Int(Pointer(to=cv))]
    var ints: List[Int] = [n]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_SPLIT), SEAM_SPLIT_WORD_SPLITS, addresses, ints^)
    _ = call
    _ = held
    _ = cv
    return rows


def seam_split_bootstrap_of_handle(handle: Int, who: String) raises -> StBootstrap:
    """Lane w816: once per bootstrap interval with `method=`."""
    var held = StBootstrap(0, 0, 0, 0)
    var addresses: List[Int] = [Int(Pointer(to=held)), Int(Pointer(to=who))]
    var ints: List[Int] = [handle]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_SPLIT), SEAM_SPLIT_BOOTSTRAP, addresses, ints^)
    return held^
