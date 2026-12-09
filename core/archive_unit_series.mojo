# SPDX-License-Identifier: Apache-2.0
"""THE FORECASTERS' MODEL FILES (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for ARIMA (family FORECAST: the nnmodels unit, which holds fam2g's rows) and
ExponentialSmoothing (family FORECAST_X: the series unit), moved here unchanged (core/archive_unit_linear.mojo's note).
One module for both because both bodies are core/archive_member_forecast.mojo's; each unit calls its own function.
Family code. Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from core.archive_member_forecast import archive_save_arima, archive_load_arima
from core.archive_member_forecast import archive_save_holtwinters, archive_load_holtwinters  # lane lack-a3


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


def archive_save_unit_series(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for ExponentialSmoothing (the series unit)."""
    var name = record.name.copy()
    if name == "ExponentialSmoothing":
        return archive_save_holtwinters(plan, record, state)  # lane lack-a3 (the component file, no endog)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_series(members: List[NativeArchiveDecoded], tag: String, saved: String,
                             index: Int) raises -> ArchiveLoad:
    """`_load_of` for holtwinters-1 (the series unit)."""
    if tag == "mojolearn-holtwinters-1":
        if saved != "ExponentialSmoothing":
            raise _not_held(saved, tag)
        return archive_load_holtwinters(members, saved)  # lane lack-a3
    raise Error(archive_pending(tag))


def archive_unit_arima_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The nnmodels unit's answer to the front's model file seams, ARIMA (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_arima(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_arima(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False


def archive_unit_series_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The series unit's answer to the front's model file seams, ExponentialSmoothing (core/archive_unit_linear.mojo's
    form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_series(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_series(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
