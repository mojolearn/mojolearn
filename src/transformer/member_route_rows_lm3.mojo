# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LM_CAUSAL ROUTE ROW (lane LM3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 8, 14 row LM3): the member
family LM_CAUSAL (72) on this library's column (host or one GPU vendor) and numeric mode, with NO Python and NO table a
Python image publishes. The signature and meaning of core/member_route_resolve.mojo `member_route` (as
core/member_route_rows_p3nlme.mojo; the wiring lane adds the dispatch lines: RESULT "WIRING"):

  lm3_route_serves(family) -> Bool                       LM_CAUSAL (72)
  lm3_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  lm3_route(family, device, mode, vendor) -> MemberPlan  the plan: `plan.member` the LM_CAUSAL member entry
                                                         (transformer/causal_member.mojo `lm_causal_member_v2`),
                                                         `plan.route` the library's mode and vendor words

The member's readers and records (the safetensors readers, HFConfig, TensorInfo, ModelPlan) are host work by nature
(file headers, one tensor's bytes, a JSON document): the same entry on every column, as the Python door runs them on
every installation. Its models (CausalLM, its states and streams; lane lm3b) and models.Tokenizer run the column's own
images, chosen at compile time inside the member (MEMBER_ROUTE_COLUMN_HOST: transformer/causal_lm_core.mojo,
transformer/hf_tokenizer_core.mojo), so the row is the same on every column.
Both modes: nothing here depends on the numeric mode (an identical library answers `fast` with the same reads: the one
mode rule of core/member_route_rule.mojo).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_LM_CAUSAL, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from transformer.causal_member import lm_causal_member_v2

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime LM3_ROUTE_FAMILIES = "LmCausal (72)"


def lm3_route_serves(family: Int) -> Bool:
    """Whether `lm3_route` routes `family` (on either column): LM_CAUSAL only."""
    return family == MEMBER_FAMILY_LM_CAUSAL


def lm3_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not lm3_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + LM3_ROUTE_FAMILIES + ")")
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


def lm3_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an LM_CAUSAL member on this library's column: `plan.family`, `plan.member` (lm_causal_member_v2,
    capabilities 0: the caller asks), `plan.route` (the library's mode and vendor). Raises `lm3_route_refusal`'s
    words otherwise."""
    var refusal = lm3_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    plan.route = route
    plan.member = MemberRef(EntryRef(lm_causal_member_v2, 0), 0)
    return plan^
