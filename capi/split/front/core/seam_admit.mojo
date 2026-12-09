# SPDX-License-Identifier: Apache-2.0
"""core/seam_admit.mojo IN A SPLIT BUILD (lane split-seams-b, 2026-12-08; staged over it by tools/ops/capi_split.py):
the same names, each call made through the entry of the unit that holds the family (core/split_unit_map.mojo
`split_unit_of_family`; SPLIT_OP_SEAM with SEAM_ADMIT_* / SEAM_X_DEFERRED / SEAM_HOST_SHAPE, answered by the unit's
core/member_admit_<unit>.mojo `member_admit_<unit>_answer`). The shared surface calls them only for the families whose
old branch called family code, once per public call or shape read (the single form's note): here one acquire load, one
indirect call and the two small request lists per call. Imports no family module."""
from core.member_abi import MemberMatrix, MemberPlan
from core.member_families import MEMBER_FAMILY_KERNEL_SVM
from core.split_unit import split_unit_seam
from core.split_unit_map import split_unit_of_family
from core.seam_ids_b import (
    SEAM_ADMIT_SHAPE, SEAM_ADMIT_VALUE, SEAM_ADMIT_SETTINGS, SEAM_ADMIT_AFTER_XY, SEAM_ADMIT_WEIGHTS,
    SEAM_X_DEFERRED, SEAM_HOST_SHAPE, SEAM_KSVM_FP_SHAPE, SEAM_KSVM_FP_FIT,
)


def seam_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    var unit = split_unit_of_family(family)
    if unit < 0:
        return False
    var ran = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=x)), Int(UnsafePointer(to=est)), Int(UnsafePointer(to=ran))]
    var ints: List[Int] = [family, kind, operation]
    _ = split_unit_seam(unit, SEAM_ADMIT_SHAPE, addresses, ints^)
    _ = x
    _ = est
    return ran != 0


def seam_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                     weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    var unit = split_unit_of_family(family)
    if unit < 0:
        return
    var addresses: List[Int] = [Int(UnsafePointer(to=x)), Int(UnsafePointer(to=y)), Int(UnsafePointer(to=weights)),
                                Int(UnsafePointer(to=est))]
    var ints: List[Int] = [family, kind, kind_mask, operation, classes, 1 if x_deferred else 0]
    _ = split_unit_seam(unit, SEAM_ADMIT_VALUE, addresses, ints^)
    _ = x
    _ = y
    _ = weights
    _ = est


def seam_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                        settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    var unit = split_unit_of_family(family)
    if unit < 0:
        return
    var addresses: List[Int] = [Int(UnsafePointer(to=x)), Int(UnsafePointer(to=est)), Int(UnsafePointer(to=settings))]
    var ints: List[Int] = [family, kind, operation, 1 if precomputed else 0, mode, fitted_n]
    _ = split_unit_seam(unit, SEAM_ADMIT_SETTINGS, addresses, ints^)
    _ = x
    _ = est
    _ = settings


def seam_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                        est: String, settings: List[Float64]) raises:
    var unit = split_unit_of_family(family)
    if unit < 0:
        return
    var addresses: List[Int] = [Int(UnsafePointer(to=x)), Int(UnsafePointer(to=y)), Int(UnsafePointer(to=est)),
                                Int(UnsafePointer(to=settings))]
    var ints: List[Int] = [family, kind, kind_mask, operation]
    _ = split_unit_seam(unit, SEAM_ADMIT_AFTER_XY, addresses, ints^)
    _ = x
    _ = y
    _ = est
    _ = settings


def seam_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    var unit = split_unit_of_family(family)
    if unit < 0:
        return
    var addresses: List[Int] = [Int(UnsafePointer(to=weights))]
    var ints: List[Int] = [family, kind, rows]
    _ = split_unit_seam(unit, SEAM_ADMIT_WEIGHTS, addresses, ints^)
    _ = weights


def seam_ksvm_fp_admit_shape(x: MemberMatrix, est: String) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=x)), Int(UnsafePointer(to=est))]
    var ints = List[Int]()
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_KERNEL_SVM), SEAM_KSVM_FP_SHAPE, addresses, ints^)
    _ = x
    _ = est


def seam_ksvm_fp_admit_fit(plan: MemberPlan, settings: List[Float64], x: MemberMatrix, est: String) raises -> Int:
    var flags = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=settings)), Int(UnsafePointer(to=x)),
                                Int(UnsafePointer(to=est)), Int(UnsafePointer(to=flags))]
    var ints = List[Int]()
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_KERNEL_SVM), SEAM_KSVM_FP_FIT, addresses, ints^)
    _ = plan
    _ = settings
    _ = x
    _ = est
    return flags


def seam_x_deferred(plan: MemberPlan, operation: Int) raises -> Bool:
    var unit = split_unit_of_family(plan.family)
    if unit < 0:
        return False
    var deferred = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=deferred))]
    var ints: List[Int] = [operation]
    _ = split_unit_seam(unit, SEAM_X_DEFERRED, addresses, ints^)
    _ = plan
    return deferred != 0


def seam_host_shape(plan: MemberPlan, state: Int, kind: Int) raises -> List[Int]:
    var unit = split_unit_of_family(plan.family)
    var shape = List[Int]()
    if unit < 0:
        return shape^
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=shape))]
    var ints: List[Int] = [state, kind]
    _ = split_unit_seam(unit, SEAM_HOST_SHAPE, addresses, ints^)
    _ = plan
    return shape^
