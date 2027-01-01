# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LM_TOKENIZER ROUTE ROW (lane LM1, pass 3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md section 8 row 70,
section 14 row LM1): the member family LM_TOKENIZER (70: BpeTokenizer, BpeVocabularyTrainer, TrainedBpeVocabulary,
lm_corpus.TokenizedCorpus, lm_corpus.TokenBatches) on this library's column (host or one GPU vendor) and numeric mode,
with NO Python and NO table a Python image publishes. The signature and meaning of core/member_route_resolve.mojo
`member_route` (as core/member_route_rows_p3rand.mojo; the wiring lane adds the dispatch lines, RESULT "WIRING"):

  lm1_route_serves(family) -> Bool                       LM_TOKENIZER (70)
  lm1_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  lm1_route(family, device, mode, vendor) -> MemberPlan  the plan: `plan.member` tokenizer/tokenizer_member.mojo
                                                         `tok_member_v2`, `plan.route` the library's mode and vendor

The member reads no slot of the route: it names its column's bodies at compile time (the CPU column's host tokenizer,
a GPU column's tokenizer/gpu bodies: what `device='gpu'` runs in Python). Both columns, both modes: integer work, the
same ids on every column, and an identical library answers `fast` with its identical entries (the one mode rule of
core/member_route_rule.mojo).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from tokenizer.tokenizer_member import TOK_FAMILY, tok_member_v2

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime LM1_ROUTE_FAMILIES = "LmTokenizer (70)"


def lm1_route_serves(family: Int) -> Bool:
    """Whether `lm1_route` routes `family` (on either column): LM_TOKENIZER."""
    return family == TOK_FAMILY


def lm1_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this row cannot route, or "" when it can, in the resolver's order
    (core/member_route_resolve.mojo `member_route_refusal`: family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not lm1_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + LM1_ROUTE_FAMILIES + ")")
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


def lm1_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an LM_TOKENIZER member on this library's column: `plan.family`, `plan.member` (the family's entry,
    capabilities 0: the caller asks), `plan.route` (the library's mode and vendor). Raises `lm1_route_refusal`'s words
    otherwise."""
    var refusal = lm1_route_refusal(family, device, mode, vendor)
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
    plan.member = MemberRef(EntryRef(tok_member_v2, 0), 0)
    return plan^
