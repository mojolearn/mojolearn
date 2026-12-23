# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_verify.mojo IN A SPLIT BUILD (audit verify-parts, 2026-12-09; staged over it by tools/ops/capi_split.py,
tools/ops/capi_units.json front.overlay): the same names, each one call through a unit's entry (core/split_unit.mojo
SPLIT_OP_SEAM, ids core/seam_ids_verify.mojo): the steps through the prep unit (capi/split/unit_prep.mojo, lane seams),
the socket through the meta unit (capi/split/unit_meta.mojo), each answering with the single form's direct call. Once
per digest of a fitted IterativeImputer state, once per loopback peer knock: never in a loop over steps, members or
elements. Imports no family module: the type is core/meta_iterimp_words.mojo's."""
from core.member_abi import MemberPlan
from core.meta_iterimp_words import MetaIterImpSteps
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_META, SPLIT_UNIT_PREP
from core.split_unit_names import SPLIT_UNIT_EVIDENCE  # lane w703a: a verify lane's device arrays
from core.seam_ids_verify import SEAM_VERIFY_LEND
from core.seam_ids_verify import SEAM_META_ITERIMP_STEPS, SEAM_CROSS_SOCKET_OPEN
from core.seam_ids_verify import SEAM_META_ITERIMP_NESTED_PLAN  # lane iterimp-save


def seam_meta_iterimp_steps(state: Int) raises -> MetaIterImpSteps:
    # lane seams (2026-12-10): asked of the PREP unit, the one that compiles the IterativeImputer owner (its store is a
    # process slot by name, so the steps read are the same); the meta unit no longer imports the owner (rule b)
    var steps = MetaIterImpSteps()
    var addresses: List[Int] = [Int(UnsafePointer(to=steps))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_META_ITERIMP_STEPS, addresses, ints^)
    return steps^


def seam_meta_iterimp_nested_plan(state: Int) raises -> MemberPlan:
    """(lane iterimp-save) Once per loaded IterativeImputer with step states (core/member_meta_archive.mojo). Lane
    seams (merge, 2026-12-10): asked of the PREP unit, which compiles the owner, as the steps are."""
    var plan = MemberPlan()
    var addresses: List[Int] = [Int(UnsafePointer(to=plan))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_META_ITERIMP_NESTED_PLAN, addresses, ints^)
    return plan^


def seam_cross_socket_open(host: String, port: Int, timeout: Float64, listening: Bool) raises -> Int:
    var fd = 0
    var wait = timeout
    var addresses: List[Int] = [Int(UnsafePointer(to=host)), Int(UnsafePointer(to=wait)), Int(UnsafePointer(to=fd))]
    var ints: List[Int] = [port, 1 if listening else 0]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_CROSS_SOCKET_OPEN, addresses, ints^)
    _ = host
    _ = wait
    return fd


def seam_verify_lend(source: Int, n: Int, handle: Int, lent: MutPointer[Int, MutUntrackedOrigin]) raises:
    """Lane w703a: a verify lane's device array made or freed by the evidence unit (sequence/verify_lend_run.mojo)."""
    var addresses: List[Int] = [Int(lent)]
    var ints: List[Int] = [source, n, handle]
    _ = split_unit_seam(SPLIT_UNIT_EVIDENCE, SEAM_VERIFY_LEND, addresses, ints^)
