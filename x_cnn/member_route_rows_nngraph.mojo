# SPDX-License-Identifier: Apache-2.0
"""THE ROUTE ROWS OF LANE NN-GRAPH (2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2, 8, 12): four KINDS of the
member family NN_LAYER (64) on this library's column (host or one GPU vendor) and numeric mode, with NO Python and NO
table a Python image publishes. Family 64's other kinds (LayerNorm 14, the layer specifications 17-21) keep lane
NN2a's row (core/member_route_rows_nn2a.mojo); these rows are asked FIRST, by kind, in core/member_route_resolve.mojo
(the wiring lane adds the dispatch lines, RESULT "WIRING"):

  nngraph_route_serves(family, kind) -> Bool                     NN_LAYER kinds 12, 13, 15, 16
  nngraph_route_refusal(family, kind, device, mode, vendor)      the request rule's refusal in words, or ""
  nngraph_route(family, kind, device, mode, vendor) -> MemberPlan `plan.member` sequence/nn_graph_layer_member.mojo
                                                                 `nn_graph_layer_member_v2`; `plan.route.entry` below

  kind              CPU column (-D MOJOLEARN_COLUMN_CPU)              GPU column (one vendor, one mode)
  12 GCNConv        entry: x_cnn_host_entry_v1                       entry: x_cnn_entry_v1
  13 SAGEConv       (x_cnn/host/entry_runs_host.mojo)                (x_cnn/entry_runs.mojo)
  15 MoEBlock       entry: model_native_v1                           entry: model_native_v1
                    (sequence/model_host_dispatch.mojo)              (sequence/model_device_dispatch.mojo)
  16 Embedding      entry: none (the member calls the embedding bodies directly, chosen at compile time by the
                    column: embedding/host/embedding_host_words_run.mojo on the CPU column,
                    embedding/embedding_words_run.mojo on a GPU column)

The entries are the functions the Python doors reach for the same layers: GCNConv / SAGEConv's door resolves the
connected x_cnn image's table entry (bindings/xcnn_graph_native_door.mojo `xcnn_ref(entries)`), MoEBlock's the
x_sequence image's model entry (bindings/sequence_moe_native_door.mojo `seq_ops_call`), Embedding's the embedding
image's neural table entry (bindings/embedding_layer_native_door.mojo `_emb_ref`), whose word functions call the
bodies named above. The door resolves its entry once per operation from the layer's binding; here it is resolved
ONCE per state, at construction (`member_route` runs once per state), and the member reads it from the call's
route words (no lookup per call).

`word` 0: x_cnn's entries read no word; the model entry's 0 is a private call workspace per descriptor call (as
core/member_route_rows_nn2a.mojo). Both columns, both modes: an identical library answers `fast` with its identical
entries (core/member_route_rule.mojo). A GPU column's entries are compiled only in a GPU build (`comptime if not
MEMBER_ROUTE_COLUMN_HOST`).

Cost: a metadata operation, no call, no lookup, no allocation but the plan's own; once per state's construction.
Serial by nature.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_NN_LAYER, MEMBER_FAMILY_COUNT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_device_refusal,
    member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from sequence.nn_graph_layer_member import (
    nn_graph_layer_member_v2, NN_GRAPH_KIND_GCN, NN_GRAPH_KIND_SAGE, NN_GRAPH_KIND_MOE, NN_GRAPH_KIND_EMBEDDING,
)
from sequence.model_host_dispatch import model_native_v1 as nngraph_model_host_v1
from sequence.model_device_dispatch import model_native_v1 as nngraph_model_device_v1
from x_cnn.host.entry_runs_host import x_cnn_host_entry_v1 as nngraph_xcnn_host_v1
from x_cnn.entry_runs import x_cnn_entry_v1 as nngraph_xcnn_device_v1

#: The kinds these rows route, for the resolver's words.
comptime NNGRAPH_ROUTE_KINDS = "NnLayer (64) kinds GCNConv (12), SAGEConv (13), MoEBlock (15), Embedding (16)"


@always_inline
def nngraph_kind_served(kind: Int) -> Bool:
    return (kind == NN_GRAPH_KIND_GCN or kind == NN_GRAPH_KIND_SAGE or kind == NN_GRAPH_KIND_MOE
            or kind == NN_GRAPH_KIND_EMBEDDING)


def nngraph_route_serves(family: Int, kind: Int) -> Bool:
    """Whether `nngraph_route` routes (`family`, `kind`) (on either column): NN_LAYER of kind 12, 13, 15 or 16. Two
    compares, once per state's construction or route question. A question with no kind (MEMBER_ROUTE_KIND_NONE /
    _ANY, negative) is NN2a's row's (its union capabilities and refusals)."""
    return family == MEMBER_FAMILY_NN_LAYER and nngraph_kind_served(kind)


def nngraph_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "" when they can, in the resolver's order
    (family, kind, device, vendor, mode) and words."""
    if family < 0 or family >= MEMBER_FAMILY_COUNT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not nngraph_route_serves(family, kind):
        return ("NotImplementedError: mojolearn core: member family " + String(family) + " kind " + String(kind)
            + " is not one of the kinds these rows route (" + NNGRAPH_ROUTE_KINDS + ")")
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


def nngraph_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of an NN_LAYER member of `kind` (12, 13, 15, 16) on this library's column: `plan.family`,
    `plan.kind`, `plan.member` (capabilities 0: the caller asks), `plan.route` (the library's mode and vendor,
    `entry` the kind's entry of the column, module note). Raises `nngraph_route_refusal`'s words otherwise."""
    var refusal = nngraph_route_refusal(family, kind, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    plan.kind = kind
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    if kind == NN_GRAPH_KIND_GCN or kind == NN_GRAPH_KIND_SAGE:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.entry = EntryRef(nngraph_xcnn_host_v1, 0)
        else:
            route.entry = EntryRef(nngraph_xcnn_device_v1, 0)
    elif kind == NN_GRAPH_KIND_MOE:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.entry = EntryRef(nngraph_model_host_v1, 0)
        else:
            route.entry = EntryRef(nngraph_model_device_v1, 0)
    # Embedding: no entry (module note); `route.entry` stays the DeviceRoute's unresolved default and is never read
    plan.route = route
    plan.member = MemberRef(EntryRef(nn_graph_layer_member_v2, 0), 0)
    return plan^
