# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ARIMA'S MODEL FILES (lane split-seams-b, 2026-12-08; moved unchanged from tsa/archive_unit_series.mojo by lane
layer-seq, 2026-12-10, so each unit's answer module is that unit's code alone): the branches of
core/archive_member_entry.mojo `_save_members` / `_load_of` for ARIMA (family FORECAST: the nnmodels unit, which holds
its rows, tsa/member_route_rows_forecast.mojo). ExponentialSmoothing's (the series unit's) stay in
tsa/archive_unit_series.mojo; both bodies are core/archive_member_forecast.mojo's. Family code. Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_archive_answers import seam_archive_save_into, seam_archive_load_into
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from tsa.archive_member_forecast import archive_save_arima, archive_load_arima


def archive_save_unit_arima(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for ARIMA (the nnmodels unit)."""
    var name = record.name.copy()
    if name == "ARIMA":
        return archive_save_arima(plan, record, state)  # lane lack-a2 (arima-1, or arima-2 with regressors)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_arima(members: List[NativeArchiveDecoded], tag: String, saved: String,
                            index: Int) raises -> ArchiveLoad:
    """`_load_of` for arima-1 / arima-2 (the nnmodels unit)."""
    if tag == "mojolearn-arima-1" or tag == "mojolearn-arima-2":
        if saved != "ARIMA":
            raise _not_held(saved, tag)
        return archive_load_arima(members, tag == "mojolearn-arima-2", saved)
    raise Error(archive_pending(tag))


def archive_unit_arima_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The nnmodels unit's answer to the front's model file seams, ARIMA (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        seam_archive_save_into(archive_save_unit_arima, aa, na, pp, np)
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        seam_archive_load_into(archive_load_unit_arima, aa, na, pp, np)
        return True
    return False
