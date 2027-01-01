# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR UNIT'S MODEL FILES (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for the classes of the linear unit's families (StandardScaler, MinMaxScaler,
LinearRegression, Ridge, ElasticNet, Lasso, LogisticRegression), moved here unchanged, in their order. Reached through
core/seam_archive.mojo: in the single library from core/archive_member_dispatch.mojo, in a split build from the linear
unit's SPLIT_OP_SEAM answer. Family code (the linear unit's). Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_archive_answers import seam_archive_save_into, seam_archive_load_into
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from glm.archive_member_linear import (
    archive_save_standard, archive_load_standard, archive_save_minmax, archive_load_minmax, archive_save_linear,
    archive_load_linear, archive_save_cd, archive_load_cd, archive_save_logistic, archive_load_logistic,
)


def archive_save_unit_linear(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "StandardScaler":
        return archive_save_standard(plan, record, state)
    if name == "MinMaxScaler":
        return archive_save_minmax(plan, record, state)
    if name == "LinearRegression" or name == "Ridge":
        return archive_save_linear(plan, record, state)
    if name == "ElasticNet" or name == "Lasso":
        return archive_save_cd(plan, record, state)
    if name == "LogisticRegression":
        return archive_save_logistic(plan, record, state)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_linear(members: List[NativeArchiveDecoded], tag: String, saved: String,
                             index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-scaler-1":
        if saved == "StandardScaler":
            return archive_load_standard(members)
        if saved == "MinMaxScaler":
            return archive_load_minmax(members)
        raise _not_held(saved, tag)
    if tag == "mojolearn-linear-2":
        if saved != "LinearRegression" and saved != "Ridge":
            raise _not_held(saved, tag)
        return archive_load_linear(members)
    if tag == "mojolearn-cd-1":
        if saved != "ElasticNet" and saved != "Lasso":
            raise _not_held(saved, tag)
        return archive_load_cd(members, index)
    if tag == "mojolearn-logistic-1":
        if saved != "LogisticRegression":
            raise _not_held(saved, tag)
        return archive_load_logistic(members)
    raise Error(archive_pending(tag))


def archive_unit_linear_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The linear unit's answer to the front's model file seams (core/seam_archive.mojo's split form; called by the
    unit root's `_seam`): True when `seam` is one of them."""
    if seam == SEAM_ARCHIVE_SAVE:
        seam_archive_save_into(archive_save_unit_linear, aa, na, pp, np)
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        seam_archive_load_into(archive_load_unit_linear, aa, na, pp, np)
        return True
    return False
