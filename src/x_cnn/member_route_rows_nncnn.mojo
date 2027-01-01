# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE ROWS OF LANE nn-cnn (2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 8 family 64): the member family
NN_LAYER (64) on this library's column and mode, with NO Python and NO table a Python image publishes. Same signature
and meaning as core/member_route_rows_nn2a.mojo; the wiring lane puts `nncnn_route_serves` BEFORE nn2a's in
core/member_route_resolve.mojo, so NN_LAYER is routed here (RESULT "WIRING").

  family     member                                               route.entry                route.second
  NN_LAYER   x_cnn/nn_cnn_layer_member.mojo                       the column's layer         the column's x_cnn
             `nn_layer_family_member_v2` (kinds 0-11 here; the    operations (LayerNorm's,   entry (the CNN
             others to sequence/nn_layer_member.mojo)             as nn2a's row)             layers')

  CPU column: layer operations sequence/layer_ops_host_dispatch.mojo `layer_ops_native_v1`, x_cnn entry
              x_cnn/host/entry_runs_host.mojo `x_cnn_host_entry_v1` (the `_mojolearn_x_cnn_host` image's).
  GPU column: sequence/layer_ops_device_dispatch.mojo `layer_ops_native_v1`, x_cnn/entry_runs.mojo `x_cnn_entry_v1`.
(audit w981a: the entry is the group the LayerNorm member calls, SEQ_LAYER_NORM; the row named the whole-model group,
which refuses it, and a Conv2d's construction opened that library for nothing.)
`word` 0: the x_cnn entries keep no workspace (their runs allocate per call, as for the Python doors). A GPU column's
entries are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`).

Cost: metadata, once per state's construction. Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_NN_LAYER, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal,
    member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from x_cnn.nn_cnn_layer_member import nn_layer_family_member_v2
# the column's model and x_cnn tables through the nn stack's seam (sub-lane split-stack-nn: once per route; the same
# pointers in the single library)
from autograd.seam_nnrt_entries import nnrt_entry_seq_ops, nnrt_entry_xcnn

comptime NNCNN_ROUTE_FAMILIES = "NnLayer (64)"


def nncnn_route_serves(family: Int) -> Bool:
    return family == MEMBER_FAMILY_NN_LAYER


@always_inline
def nncnn_kind_served(kind: Int) -> Bool:
    """The NN_LAYER kinds these rows route (lane wire-core2: family 64 is asked BY KIND in core/member_route_resolve.mojo
    `_nn_layer_rows`): Conv2d .. BasicBlock, kinds 0-11. Two compares, once per construction."""
    return kind >= 0 and kind <= 11


def nncnn_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not nncnn_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + NNCNN_ROUTE_FAMILIES + ")")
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


def nncnn_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    var refusal = nncnn_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    route.entry = EntryRef(nnrt_entry_seq_ops(), 0)  # the column's tables (chosen inside the getters)
    route.second = EntryRef(nnrt_entry_xcnn(), 0)
    route.has_second = True
    plan.route = route^
    plan.member = MemberRef(EntryRef(nn_layer_family_member_v2, 0), 0)
    return plan^
