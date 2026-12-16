# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_meta_state.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names through the meta unit's entry (core/split_unit.mojo SPLIT_OP_SEAM;
capi/split/unit_meta.mojo answers with the direct call). A state's free asks core/par_twin_cache.mojo `par_twin_held`
first, so a process that never ran a parallel call never opens the meta unit at a free. Imports no META member."""
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.par_twin_cache import par_twin_held
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_META
from core.seam_ids_a import SEAM_PARALLEL_MEMBER_ATTACH, SEAM_PAR_TWIN_RELEASE


def seam_parallel_member_attach(state: Int, mut record: MemberSchemaRecord, keys: List[String],
                                values: List[SchemaValue]) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=record)), Int(UnsafePointer(to=keys)),
        Int(UnsafePointer(to=values))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_PARALLEL_MEMBER_ATTACH, addresses, ints^)
    _ = record
    _ = keys
    _ = values


def seam_par_twin_release_handle(handle: Int):
    if not par_twin_held(handle):
        return  # no twin of this state: what `par_twin_release_handle` finds too, without the meta unit
    try:
        var addresses = List[Int]()
        var ints: List[Int] = [handle]
        _ = split_unit_seam(SPLIT_UNIT_META, SEAM_PAR_TWIN_RELEASE, addresses, ints^)
    except:
        pass  # never raises, as `par_twin_release_handle`


def seam_meta_publish_late(family: Int) raises:
    """Nothing here: the meta unit publishes Parallel's and Conformal's member entries at its HELLO, before any route
    or load of them."""
    pass


def seam_meta_iterimp_publish() raises:
    """Nothing here (lane w42-compile-fix): the meta unit publishes the IterativeImputer per-step renew's entry
    (II_RENEW_LATE_KEY) at its HELLO, which an IterativeImputer's admission (made in that unit) always ran first."""
    pass
