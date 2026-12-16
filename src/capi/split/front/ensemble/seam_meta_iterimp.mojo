# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ensemble/seam_meta_iterimp.mojo IN A SPLIT BUILD (lane untangle3, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "ensemble/seam_meta_iterimp.mojo", for the front and every unit): the same names, each
one call of the meta unit (capi/split/unit_meta.mojo answers SEAM_META_ENSEMBLE_ENTRY with the code address of its own
`ensemble_member_v2`, SEAM_META_ITERIMP_ADOPT with the direct call on the caller's list by address). Once per
IterativeImputer construction / per fit of a supplied estimator (the single form's note). Imports no family or stack
module; the entry the owner keeps points into the meta unit's code, which is never closed."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_META
from core.seam_ids_u3 import SEAM_META_ENSEMBLE_ENTRY, SEAM_META_ITERIMP_ADOPT
from core.seam_ids_u3 import SEAM_META_ITERIMP_WRAPPED  # lane w35-core
from core.member_abi import MemberPlan


def seam_ensemble_member_entry() raises -> NativeDescriptorCall:
    var word = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=word))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_ENSEMBLE_ENTRY, addresses, ints^)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the meta unit answered no META member entry")
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def seam_meta_iterimp_adopt_at(state: Int, steps: Int, gil: Int) raises:
    var addresses: List[Int] = [steps]
    var ints: List[Int] = [state, gil]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_ITERIMP_ADOPT, addresses, ints^)


def seam_meta_iterimp_wrapped(store: Int, mut foreign: Int) raises -> MemberPlan:
    var plan = MemberPlan()
    var held = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=held))]
    var ints: List[Int] = [store]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_ITERIMP_WRAPPED, addresses, ints^)
    _ = len(plan.params)  # assigned through its address by the unit
    foreign = held
    return plan^
