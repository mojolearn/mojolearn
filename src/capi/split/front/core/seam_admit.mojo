# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_admit.mojo IN A SPLIT BUILD (lane split-seams-b, 2026-12-08; staged over it by tools/ops/capi_split.py):
the same names, each call made through the entry of the unit that holds the family (core/split_unit_map.mojo
`split_unit_of_family`; SPLIT_OP_SEAM with SEAM_ADMIT_* / SEAM_X_DEFERRED / SEAM_HOST_SHAPE, answered by the unit's
core/member_admit_<unit>.mojo `member_admit_<unit>_answer`). The shared surface calls them only for the families whose
old branch called family code, once per public call or shape read (the single form's note): here one acquire load, one
indirect call and the two small request lists per call. Imports no family module."""
from std.atomic import Atomic, Ordering
from core.abi.abi_core import (
    MemberMatrix, MemberPlan, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE,
)
from core.member_families import (
    MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_ISOLATION_FOREST, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_TREE,
    MEMBER_FAMILY_EXTRA_TREES,
)
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
# (the map of the families this form asks, not the whole map: tools/ops/capi_split.py SPLIT_FAMILY_LEAVES)
from core.split_unit_map_families_admit import split_unit_of_family
# lane split-wiring (2026-12-09): the single form's family map, so a unit is asked exactly when the single form calls
# family code (core/seam_family_map.mojo note); a family the map names no module for is answered here as the single
# form answers it (no call)
from core.seam_family_map import (
    seam_admit_module, ADMIT_AT_LINEAR, ADMIT_AT_KERNEL, ADMIT_AT_PREPSEL, ADMIT_AT_PROB, ADMIT_AT_DECOMPOSITION,
    ADMIT_AT_NNMODELS, ADMIT_AT_STATS, ADMIT_AT_CLUSTER, ADMIT_AT_TREES, ADMIT_AT_NEIGHBORS, ADMIT_AT_DENSITY,
    ADMIT_AT_SPECTRAL,
)
from core.seam_ids_b import (
    SEAM_ADMIT_SHAPE, SEAM_ADMIT_VALUE, SEAM_ADMIT_SETTINGS, SEAM_ADMIT_AFTER_XY, SEAM_ADMIT_WEIGHTS,
    SEAM_X_DEFERRED, SEAM_HOST_SHAPE, SEAM_KSVM_FP_SHAPE, SEAM_KSVM_FP_FIT,
)

#: x_deferred answers kept per section: 4 families (IsolationForest, Forest, Tree, ExtraTrees) x 4 operations
comptime _XD_SLOTS = 16


struct SplitXDeferred(Defaultable, Movable):
    """audit-round3 (2026-12-09): SEAM_X_DEFERRED's answers per section (core/split_unit.mojo SPLIT_SECTION). The
    answer is a pure function of the state's route entry (its capability word: xtrees/member_admit_trees.mojo
    `trees_x_deferred`) and the operation, so it is asked of the trees unit once per (entry, family, operation) and
    kept: `entries[section * _XD_SLOTS + family slot * 4 + operation slot]` holds ONE word, (entry code address << 2)
    | (answer << 1) | 1 (0: not asked), published with a release store and read with an acquire load, so the
    address and its answer are always read together. A state on another entry of the same family (none today: the
    rows name one entry per family and column) misses and asks the unit, as before."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * _XD_SLOTS, fill=Int64(0))


comptime _X_DEFERRED = SharedSlot[SplitXDeferred, "MojolearnSplitXDeferredV1", 1]


@always_inline
def _xd_slot(family: Int, operation: Int) -> Int:
    """The answer's slot (-1: not kept). IsolationForest's answer does not read the operation (one slot)."""
    var f = -1
    if family == MEMBER_FAMILY_ISOLATION_FOREST:
        return 0
    if family == MEMBER_FAMILY_FOREST:
        f = 1
    elif family == MEMBER_FAMILY_TREE:
        f = 2
    elif family == MEMBER_FAMILY_EXTRA_TREES:
        f = 3
    else:
        return -1
    if operation == MEMBER_OP_FIT:
        return f * 4
    if operation == MEMBER_OP_PREDICT:
        return f * 4 + 1
    if operation == MEMBER_OP_PREDICT_PROBA:
        return f * 4 + 2
    if operation == MEMBER_OP_SCORE:
        return f * 4 + 3
    return -1


def seam_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    var at = seam_admit_module(family)
    if not (at == ADMIT_AT_LINEAR or at == ADMIT_AT_PREPSEL or at == ADMIT_AT_PROB or at == ADMIT_AT_DECOMPOSITION
            or at == ADMIT_AT_NNMODELS or at == ADMIT_AT_STATS):
        return False  # the single form calls no family code for it
    var unit = split_unit_of_family(family)
    if unit < 0:
        return False
    var ran = 0
    var addresses: List[Int] = [Int(Pointer(to=x)), Int(Pointer(to=est)), Int(Pointer(to=ran))]
    var ints: List[Int] = [family, kind, operation]
    _ = split_unit_seam(unit, SEAM_ADMIT_SHAPE, addresses, ints^)
    _ = x
    _ = est
    return ran != 0


def seam_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                     weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    var at = seam_admit_module(family)
    if not (at == ADMIT_AT_LINEAR or at == ADMIT_AT_PREPSEL or at == ADMIT_AT_KERNEL or at == ADMIT_AT_PROB
            or at == ADMIT_AT_TREES or at == ADMIT_AT_CLUSTER or at == ADMIT_AT_NEIGHBORS or at == ADMIT_AT_DENSITY
            or at == ADMIT_AT_DECOMPOSITION):
        return  # the single form calls no family code for it
    var unit = split_unit_of_family(family)
    if unit < 0:
        return
    var addresses: List[Int] = [Int(Pointer(to=x)), Int(Pointer(to=y)), Int(Pointer(to=weights)),
                                Int(Pointer(to=est))]
    var ints: List[Int] = [family, kind, kind_mask, operation, classes, 1 if x_deferred else 0]
    _ = split_unit_seam(unit, SEAM_ADMIT_VALUE, addresses, ints^)
    _ = x
    _ = y
    _ = weights
    _ = est


def seam_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                        settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    var at = seam_admit_module(family)
    if not (at == ADMIT_AT_NEIGHBORS or at == ADMIT_AT_SPECTRAL or at == ADMIT_AT_DECOMPOSITION):
        return  # the single form calls no family code for it
    var unit = split_unit_of_family(family)
    if unit < 0:
        return
    var addresses: List[Int] = [Int(Pointer(to=x)), Int(Pointer(to=est)), Int(Pointer(to=settings))]
    var ints: List[Int] = [family, kind, operation, 1 if precomputed else 0, mode, fitted_n]
    _ = split_unit_seam(unit, SEAM_ADMIT_SETTINGS, addresses, ints^)
    _ = x
    _ = est
    _ = settings


def seam_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                        est: String, settings: List[Float64]) raises:
    var at = seam_admit_module(family)
    if not (at == ADMIT_AT_PREPSEL or at == ADMIT_AT_TREES or at == ADMIT_AT_DENSITY or at == ADMIT_AT_DECOMPOSITION):
        return  # the single form calls no family code for it
    var unit = split_unit_of_family(family)
    if unit < 0:
        return
    var addresses: List[Int] = [Int(Pointer(to=x)), Int(Pointer(to=y)), Int(Pointer(to=est)),
                                Int(Pointer(to=settings))]
    var ints: List[Int] = [family, kind, kind_mask, operation]
    _ = split_unit_seam(unit, SEAM_ADMIT_AFTER_XY, addresses, ints^)
    _ = x
    _ = y
    _ = est
    _ = settings


def seam_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    var at = seam_admit_module(family)
    if not (at == ADMIT_AT_LINEAR or at == ADMIT_AT_KERNEL or at == ADMIT_AT_PROB or at == ADMIT_AT_TREES
            or at == ADMIT_AT_NEIGHBORS):
        return  # the single form calls no family code for it
    var unit = split_unit_of_family(family)
    if unit < 0:
        return
    var addresses: List[Int] = [Int(Pointer(to=weights))]
    var ints: List[Int] = [family, kind, rows]
    _ = split_unit_seam(unit, SEAM_ADMIT_WEIGHTS, addresses, ints^)
    _ = weights


def seam_ksvm_fp_admit_shape(x: MemberMatrix, est: String) raises:
    var addresses: List[Int] = [Int(Pointer(to=x)), Int(Pointer(to=est))]
    var ints = List[Int]()
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_KERNEL_SVM), SEAM_KSVM_FP_SHAPE, addresses, ints^)
    _ = x
    _ = est


def seam_ksvm_fp_admit_fit(plan: MemberPlan, settings: List[Float64], x: MemberMatrix, est: String) raises -> Int:
    var flags = 0
    var addresses: List[Int] = [Int(Pointer(to=plan)), Int(Pointer(to=settings)), Int(Pointer(to=x)),
                                Int(Pointer(to=est)), Int(Pointer(to=flags))]
    var ints = List[Int]()
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_KERNEL_SVM), SEAM_KSVM_FP_FIT, addresses, ints^)
    _ = plan
    _ = settings
    _ = x
    _ = est
    return flags


def seam_x_deferred(plan: MemberPlan, operation: Int) raises -> Bool:
    """The trees unit's answer, kept per (entry, family, operation) in `SplitXDeferred`: one acquire load per public
    call after the first ask (it was one unit call and two request lists per public call)."""
    if seam_admit_module(plan.family) != ADMIT_AT_TREES:
        return False  # the single form calls no family code for it
    var unit = split_unit_of_family(plan.family)
    if unit < 0:
        return False
    var call = plan.route.entry.call
    var code = Pointer(to=call).unsafe_bitcast[Int]()[]
    _ = call
    var at = _xd_slot(plan.family, operation)
    var slot = _X_DEFERRED.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(
        SPLIT_SECTION * _XD_SLOTS + max(at, 0))
    if at >= 0:
        var kept = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
        if kept != 0 and (kept >> 2) == code:
            return ((kept >> 1) & 1) != 0
    var deferred = 0
    var addresses: List[Int] = [Int(Pointer(to=plan)), Int(Pointer(to=deferred))]
    var ints: List[Int] = [operation]
    _ = split_unit_seam(unit, SEAM_X_DEFERRED, addresses, ints^)
    _ = plan
    if at >= 0:
        Atomic.store[ordering=Ordering.RELEASE](word, Int64((code << 2) | ((1 if deferred != 0 else 0) << 1) | 1))
    return deferred != 0


def seam_host_shape(plan: MemberPlan, state: Int, kind: Int) raises -> List[Int]:
    var at = seam_admit_module(plan.family)
    var shape = List[Int]()
    if not (at == ADMIT_AT_DECOMPOSITION or at == ADMIT_AT_NNMODELS):
        return shape^  # the single form calls no family code for it
    var unit = split_unit_of_family(plan.family)
    if unit < 0:
        return shape^
    var addresses: List[Int] = [Int(Pointer(to=plan)), Int(Pointer(to=shape))]
    var ints: List[Int] = [state, kind]
    _ = split_unit_seam(unit, SEAM_HOST_SHAPE, addresses, ints^)
    _ = plan
    return shape^
