# SPDX-License-Identifier: Apache-2.0
"""THE ROUTE OF THE LM_BYTE MEMBER FAMILY IN CORE (lane LM2, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md section 8
row 71): for (family, device, numeric mode, vendor), the filled `MemberPlan` of a byte language model state on this
library's column, or a refusal in words (core/member_route_rule.mojo, the same three refusals in the same order as
`member_route_refusal`). The resolver core/member_route_resolve.mojo `member_route` calls `lm2_route` for a family
`lm2_route_serves` answers (the wiring lane's dispatch lines: WIRING of ~/mojolearn-evidence/briefs-20261207/
lm2-RESULT.md).

  family (kinds)              CPU column                                GPU column (one vendor, one mode)
  LM_BYTE (0 trainer,         entry  byte_lm_host_sessions_v1           entry  byte_lm_sessions_v1
   1 LanguageModelInference,  second host_trainer_native_v1             second byte_lm_native_v1
   2 ByteLanguageModelConfig) third  byte_lm_host_glue_v1               third  byte_lm_glue_v1
                              (training/byte_lm_host_*: the host        (training/byte_lm_session_entry.mojo,
                              column of `_mojolearn_byte_lm_host`)      byte_lm_native_dispatch.mojo, byte_lm_glue_entry.mojo:
                                                                        the device column of `_mojolearn_byte_lm`)

The three entries are the ones the Python door resolves through the byte-LM tables (core/byte_lm_entry_table.mojo) of
the image it admitted; here they are this library's own compiled functions, so nothing is published or read from a
table. The member (training/byte_lm_member.mojo) keeps them in its trainer state at NEW (resolved once). One row for
every kind: the kind decides nothing here (LanguageModelInference's NEW refuses on a GPU column, naming the CPU
library: it runs on the CPU only, bindings/mojolearn/_byte_lm_host.py:82-86; the config spec reads no entry).
`fast`: a fast library compiles the same entries in fast mode (GLOBAL_NUMERIC_MODE); an identical library answers
`fast` with its identical kernels (core/member_route_rule.mojo). Every device call sits under `comptime if` on the
column. Cost: resolution is a few word writes, once per state at its construction; nothing per call.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_LM_BYTE, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from training.byte_lm_member import byte_lm_member_v2
from training.byte_lm_entry_table_sessions import BS_OP_COUNT
from training.byte_lm_glue_abi import BYTE_LM_TRAINER_OPS, BG_OP_COUNT
from training.byte_lm_host_session_entry import byte_lm_host_sessions_v1
from training.byte_lm_host_trainer_dispatch import host_trainer_native_v1
from training.byte_lm_host_glue_entry import byte_lm_host_glue_v1
from training.byte_lm_session_entry import byte_lm_sessions_v1
from training.byte_lm_native_dispatch import byte_lm_native_v1
from training.byte_lm_glue_entry import byte_lm_glue_v1

#: The families these rows route, for a refusal's words (the wiring lane adds "LmByte (71)" to
#: core/member_route_resolve.mojo MEMBER_ROUTE_FAMILIES).
comptime LM2_ROUTE_FAMILIES = "LmByte"


def lm2_route_serves(family: Int) -> Bool:
    """Whether these rows route `family` (the LM_BYTE family, on both columns)."""
    return family == MEMBER_FAMILY_LM_BYTE


def lm2_route_row(mode: Int, vendor: Int) -> DeviceRoute:
    """The LM_BYTE route (module note): the column's resident session entry, trainer dispatch and glue entry."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.entry = EntryRef(byte_lm_host_sessions_v1, entry_ref_word(mode, vendor, BS_OP_COUNT))
        route.second = EntryRef(host_trainer_native_v1, entry_ref_word(mode, vendor, BYTE_LM_TRAINER_OPS))
        route.third = EntryRef(byte_lm_host_glue_v1, entry_ref_word(mode, vendor, BG_OP_COUNT))
    else:
        route.entry = EntryRef(byte_lm_sessions_v1, entry_ref_word(mode, vendor, BS_OP_COUNT))
        route.second = EntryRef(byte_lm_native_v1, entry_ref_word(mode, vendor, BYTE_LM_TRAINER_OPS))
        route.third = EntryRef(byte_lm_glue_v1, entry_ref_word(mode, vendor, BG_OP_COUNT))
    route.has_second = True
    route.has_third = True
    return route^


def lm2_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can: a family they do not route, then
    the device, vendor and mode rule in `member_route_refusal`'s order. No state, no call."""
    if not lm2_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in these rows; they route " + LM2_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    return String("")


def lm2_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`member_route`'s signature and meaning for the LM_BYTE family: `plan.family`, `plan.member` (the family's
    member entry, capabilities 0) and `plan.route`. Raises `lm2_route_refusal`'s words otherwise. Once per
    construction; word writes only."""
    var refusal = lm2_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    plan.route = lm2_route_row(m, v)
    plan.member = MemberRef(EntryRef(byte_lm_member_v2, 0), 0)
    return plan^
