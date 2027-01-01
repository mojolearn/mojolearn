# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILE OF THE CHOLESKY MEMBER, `mojolearn-cholesky-1`: SAVE (a fitted C state -> the ONE writer) and LOAD (the
ONE reader -> core/archive_member_common.mojo `ArchiveLoad`), over cholesky/native_archive_cholesky.mojo. Read by the
decomposition unit only (decomposition/archive_unit_decomposition.mojo), which therefore compiles no other family's file
for it. Imports layouts only, never the fit.

The member (cholesky/cholesky_member.mojo): NEW words [1] 1 when jitter is given (0: None), [3] the jitter; blocks
SCALARS float64 [n, info_, nb_, logdet, jitter_], FAMILY float32 n x n (L_). Once per save or load; nothing per row.
"""
from cholesky.native_archive_cholesky import (
    NativeCholeskyArchiveSaved, native_cholesky_archive_plan, native_cholesky_archive_error,
    native_cholesky_archive_members,
)
from core.archive_member_common import (
    ArchiveLoad, archive_block, archive_block_f64, archive_block_of, archive_f64_at, archive_fitted, archive_is_fast,
    archive_named_value, archive_saved_text, archive_value_float, archive_value_none, archive_view_member,
)
from core.abi.abi_core import MemberPlan, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_text import schema_repr_text
from core.member_schema_types import SCHEMA_VALUE_NONE
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember


def archive_save_cholesky(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    archive_fitted(plan, state, String("RuntimeError: mojolearn Cholesky: call fit before save"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var factor = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var saved = NativeCholeskyArchiveSaved()
    saved.mode = String("fast") if archive_is_fast(plan) else String("identical")
    saved.n = Int(archive_f64_at(scalars, 0, est))
    saved.info = Int(archive_f64_at(scalars, 1, est))
    saved.nb = Int(archive_f64_at(scalars, 2, est))
    saved.logdet = archive_f64_at(scalars, 3, est)
    saved.jitter = archive_f64_at(scalars, 4, est)
    var jitter = archive_named_value(record, String("jitter"))
    saved.jitter_parameter = -1.0 if jitter.kind == SCHEMA_VALUE_NONE else jitter.number
    var member = archive_view_member(String("L"), factor, [factor.rows, factor.cols])
    return native_cholesky_archive_members(member^, saved)


def archive_load_cholesky(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    var saved = archive_saved_text(members, String("estimator"))
    if saved != "Cholesky":
        raise Error("mojolearn: the model bytes were saved by " + saved + ", which mojolearn-cholesky-1 does not hold")
    var plan = native_cholesky_archive_plan(members, False, 0)
    if plan.failure != 0:
        var quoted = String("")
        if plan.failure == 1:
            quoted = schema_repr_text(archive_saved_text(members, String("numeric_mode")))
        raise Error(native_cholesky_archive_error(plan, String("mojolearn: the model bytes"), quoted))
    var load = ArchiveLoad(saved^)
    load.mode = 0 if plan.mode == "fast" else 1
    load.put(String("jitter"), archive_value_none() if plan.default_jitter else archive_value_float(plan.jitter_parameter))
    var scalars: List[Float64] = [Float64(plan.n), Float64(plan.info), Float64(plan.nb), plan.logdet, plan.jitter]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, scalars))
    load.block(archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.factor], plan.n, plan.n))
    return load^
