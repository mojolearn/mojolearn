# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TEXT_FEATURES ROUTE ROW (lane w550-a17, 2026-12-20): the member family TEXT_FEATURES (78: CountVectorizer,
TfidfVectorizer, HashingVectorizer, TfidfTransformer, FeatureHasher, DictVectorizer) on this library's column (host or
one GPU vendor) and numeric mode, the form of tokenizer/member_route_rows_lm1.mojo (core/member_route_resolve.mojo
`member_route`'s signature and meaning):

  textfeat_route_serves(family) -> Bool                       TEXT_FEATURES (78)
  textfeat_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  textfeat_route(family, device, mode, vendor) -> MemberPlan  `plan.member` tokenizer/text_features_member.mojo
                                                              `tf_member_v1`, `plan.route` the library's mode and vendor

The member reads no slot of the route: it names its column's TF-IDF body at compile time (x_prep/tfidf_body.mojo's
host rows on the CPU column, its kernel on a GPU column). Both columns, both modes: the text work is integer work and
the weights are the identical body's, so an identical library answers `fast` with its identical entry (the one mode
rule of core/member_route_rule.mojo).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILIES_LIMIT, MEMBER_FAMILY_TEXT_FEATURES
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal, member_route_mode_refusal,
    member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from tokenizer.text_features_member import tf_member_v1

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime TEXTFEAT_ROUTE_FAMILIES = "TextFeatures (78)"


def textfeat_route_serves(family: Int) -> Bool:
    """Whether `textfeat_route` routes `family` (on either column): TEXT_FEATURES."""
    return family == MEMBER_FAMILY_TEXT_FEATURES


def textfeat_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this row cannot route, or "" when it can, in the resolver's order (family, device,
    vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not textfeat_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + TEXTFEAT_ROUTE_FAMILIES + ")")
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


def textfeat_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a TEXT_FEATURES member on this library's column; raises `textfeat_route_refusal`'s words otherwise."""
    var refusal = textfeat_route_refusal(family, device, mode, vendor)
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
    plan.member = MemberRef(EntryRef(tf_member_v1, 0), 0)
    return plan^
