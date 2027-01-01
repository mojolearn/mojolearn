# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE ROWS OF LANE NN2a (2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 8, 14 row NN2a): the member family
NN_SEQUENTIAL (63) on this library's column (host or one GPU vendor) and numeric mode, with NO Python and NO table a
Python image publishes. The signature and meaning of core/member_route_resolve.mojo `member_route` (as
core/member_route_rows_p3rand.mojo; the wiring lane adds the dispatch lines, RESULT "WIRING"):

  nn2a_route_serves(family) -> Bool                       NN_SEQUENTIAL (63)
  nn2a_route_refusal(family, device, mode, vendor)        the request rule's refusal in words, or ""
  nn2a_route(family, device, mode, vendor) -> MemberPlan  `plan.member` sequence/sequential_member.mojo
                                                          `sequential_member_v2`; `plan.route.entry` the model entry
                                                          of the column

  family         CPU column (-D MOJOLEARN_COLUMN_CPU)            GPU column (one vendor, one mode)
  NN_SEQUENTIAL  entry: model_native_v1                         entry: model_native_v1
                 (sequence/model_host_dispatch.mojo)            (sequence/model_device_dispatch.mojo)

The entries are the ones the CNNClassifier member's route names (core/member_route_rows_fam2g.mojo): the Python
Sequential door's provider is the same entry of the `_mojolearn_x_sequence` image of its column and mode
(bindings/sequential_route_door.mojo). `word` 0: a private call workspace per descriptor call (no owner; safe for
concurrent calls; one small allocation per fit or predict call, never per row). Both columns, both modes: an
identical library answers `fast` with its identical entries (core/member_route_rule.mojo). A GPU column's entry is
compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.abi.abi_core import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_NN_SEQUENTIAL, MEMBER_FAMILY_NN_LAYER, MEMBER_FAMILIES_LIMIT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal,
    member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from sequence.sequential_member import sequential_member_v2
from sequence.nn_layer_member import nn_layer_member_v2
# the column's model table through the nn stack's seam (sub-lane split-stack-nn: once per route; the same pointer in
# the single library)
from autograd.seam_nnrt_entries import nnrt_entry_seq_model, nnrt_entry_seq_ops, nnrt_entry_seq_member_store
from core.transport_abi import XP_OP_COUNT

#: The families these rows route, for the resolver's words.
comptime NN2A_ROUTE_FAMILIES = "NnSequential (63), NnLayer (64)"


def nn2a_route_serves(family: Int) -> Bool:
    """Whether `nn2a_route` routes `family` (on either column): NN_SEQUENTIAL and NN_LAYER (LayerNorm and the layer
    specifications, sequence/nn_layer_member.mojo)."""
    return family == MEMBER_FAMILY_NN_SEQUENTIAL or family == MEMBER_FAMILY_NN_LAYER


@always_inline
def nn2a_layer_kind_served(kind: Int) -> Bool:
    """The NN_LAYER kinds these rows route (lane wire-core2: family 64 is asked BY KIND in core/member_route_resolve.mojo
    `_nn_layer_rows`; nn-cnn's rows own kinds 0-11, nn-graph's 12, 13, 15, 16): LayerNorm (14) and the layer
    specifications Conv3d .. AFNO2D (17-21), the layer declarations (128-1023, lane w640: autograd/sequential_admit.mojo
    SEQ_DECL_FIRST .. SEQ_DECL_LAST), and a question naming no kind (MEMBER_ROUTE_KIND_ANY: the family's union
    capabilities and refusals). Lane w650 (S6): the loss objects of mojolearn.nn, kinds 1024 .. 1087
    (autograd/sequential_loss_spec.mojo SEQ_LOSS_KIND_FIRST .. SEQ_LOSS_KIND_LAST). A few compares, once per
    construction."""
    return kind == 14 or (kind >= 17 and kind <= 21) or (kind >= 128 and kind <= 1087) or kind == -2


def nn2a_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (family, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not nn2a_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one of the families these rows route (" + NN2A_ROUTE_FAMILIES + ")")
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


def nn2a_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an NN_SEQUENTIAL member on this library's column: `plan.family`, `plan.member` (capabilities 0:
    the caller asks), `plan.route` (the library's mode and vendor, `entry` the column's model entry). Raises
    `nn2a_route_refusal`'s words otherwise."""
    var refusal = nn2a_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    # lane w981 (2026-12-28): the model table's group the family's member calls (sequence/neural_model_ops.mojo THE
    # TABLE'S THREE GROUPS): a Sequential the whole-model engine, a layer (LayerNorm's SEQ_LAYER_NORM) the layer
    # operations; the column's instance is chosen inside the getter. One compare per route, no call added.
    if family == MEMBER_FAMILY_NN_SEQUENTIAL:
        route.entry = EntryRef(nnrt_entry_seq_model(), 0)
    else:
        route.entry = EntryRef(nnrt_entry_seq_ops(), 0)
    plan.route = route
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_NN_SEQUENTIAL:
            # lane w833: the image's member device store, which adopts a prediction's hand-off X
            # (sequence/sequential_member.mojo `_predict_from`); no SEQ_ROUTE_STORE: a Sequential reads no row index
            plan.route.fifth = EntryRef(nnrt_entry_seq_member_store(), entry_ref_word(m, v, XP_OP_COUNT))
            plan.route.has_fifth = True
    if family == MEMBER_FAMILY_NN_SEQUENTIAL:
        plan.member = MemberRef(EntryRef(sequential_member_v2, 0), 0)
    else:
        # NN_LAYER: LayerNorm and the layer specifications (sequence/nn_layer_member.mojo), the same model entry
        plan.member = MemberRef(EntryRef(nn_layer_member_v2, 0), 0)
    return plan^
