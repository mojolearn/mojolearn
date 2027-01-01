# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META UNIT'S ANSWER TO THE C ROOT'S CONFORMAL HELD-MODEL SEAM (lane untangle-front, 2026-12-09; asked by
capi/split/unit_meta.mojo `_seam`): the split form of core/seam_capi_results.mojo sends a conformal class's
estimator_ / estimators_ read here (core/seam_ids_front.mojo layout: addresses [plan, name, the caller's
List[ResultArray]], ints [seam, state]), answered with the direct call the single form makes. Once per read."""
from core.split_unit import split_int
from core.abi.abi_core import MemberPlan
from core.result_store import ResultArray
from core.seam_ids_front import SEAM_CONFORMAL_HELD
from conformal.conformal_held_result import conformal_held_result


def front_seam_meta_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is the conformal held-model read (answered); False otherwise."""
    if seam == SEAM_CONFORMAL_HELD:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var name = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = (
            conformal_held_result(plan[], split_int(pp, np, 1), name[]))
        return True
    return False
