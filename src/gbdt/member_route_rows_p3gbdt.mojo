# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GBDT MEMBER ROUTES IN CORE ON BOTH COLUMNS (lane M-GBDT, pass 3 wave 1, 2026-12-06; docs/plans/
C_LIBRARY_PASS3_SPEC.md 7.1 row M-GBDT "the GBDT GPU route"): Gbdt 16 on this library's column (host or one GPU vendor)
and numeric mode, with NO Python and NO image loaded by Python. These rows REPLACE the Gbdt part of
core/member_route_rows_fam2c.mojo (its host row and THE GBDT GPU GUARD; SHARED NEED of the lane's RESULT: the wiring
lane removes Gbdt from fam2c and dispatches it here). Entry points with the signature and meaning of
core/member_route_resolve.mojo `member_route` (the wiring lane adds them to its dispatch):

  p3gbdt_route_serves(family) -> Bool                               Gbdt, on either column
  p3gbdt_route_refusal(family, kind, device, mode, vendor) -> String  the request rule's refusal in words, "" when served
  p3gbdt_route(family, kind, device, mode, vendor) -> MemberPlan      the plan, or that refusal

  column       entry                                              member
  CPU          gbdt_host_entry_native                             gbdt_member_v2[GbdtMemberHostNativeImage]
               (gbdt/gbdt_host_native_entry.mojo:265)             (the host image holds no resident model)
  GPU          gbdt_gpu_entry_native                              gbdt_member_v2[_GbdtMemberGpuImage]
               (gbdt/gbdt_gpu_native_entry.mojo:391)              (its resident models released under the image's lock)

Both rows are `gbdt_route_row` (entry, mode, vendor: gbdt/gbdt_member.mojo "Route slots"), word for word the Python
door's (bindings/member_gbdt_boundary_door.mojo:284-291), plus `third`, the column's metrics R^2 entry, which
GradientBoostingRegressor's own SCORE reads (lane fix-trees-meta: the C path reaches that score); no `fourth` (the forest host entry of
the CPU CTR apply: a CTR model's raw predict without it runs the entry's own XG_PREDICT, which expands CTR itself).

THE GPU ROW RESTORES WHAT THE GBDT GPU GUARD HELD BACK (core/member_route_rows_fam2c.mojo module note, lane afam2-c):
the GPU C library now carries the GBDT kernels. The guard's reason stands as a RUN OWED check, not a refusal: the
Mojo defect that drops kernels as one module grows (bindings/_mojolearn_gbdt.mojo:8-28), so the GPU C library's GBDT
kernel count is compared against the `_mojolearn_gbdt` image's before the GPU library ships (the lane's RESULT, RUN
OWED; the L40S digests of the C smoke equal the host's).

HostGBDT (NEW kind word 6, core/schema/gbdt.json): CPU inference for a saved model, as its Python class: routed on the
CPU column; a GPU library refuses it in words naming the CPU library (the kind rule below). Every other kind is served
on both columns.

`fast`: Gbdt has a fast tier (docs/plans/FAST_PASS_TREES_2026-12-02.tsv row GradientBoosting): a fast library compiles
these entries in fast mode; an identical library answers `fast` with its identical kernels (core/member_route_rule.mojo).

Cost: a metadata operation (a handful of word writes, no call, no lookup); resolved once per member construction and
per public call where the C library re-plans, never per row. Serial by nature. SECOND BINARY: none of this holds state
(the member's state store is gbdt/gbdt_member.mojo's own, one per image, as before).
"""
from core.device_route import DeviceRoute, DEVICE_CPU
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_GBDT, MEMBER_FAMILY_COUNT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from gbdt.fit_request import XG_OP_COUNT
from metrics.metrics_entry_table import MR_OP_COUNT
# the prep stack's metrics entries (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split
# build), as glm/member_route_rows_fam2a.mojo takes them
from x_prep.seam_prep import seam_metrics_r2_host, seam_metrics_r2_device
from gbdt.gbdt_member import gbdt_member_v2
from gbdt.gbdt_host_native_entry import gbdt_host_entry_native, GbdtMemberHostNativeImage
from gbdt.gbdt_gpu_native_entry import gbdt_gpu_entry_native, _GbdtMemberGpuImage

#: The families these rows route, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime P3GBDT_ROUTE_FAMILIES = "Gbdt (16)"
#: core/schema/gbdt.json HostGBDT "kind" (gbdt/gbdt_member.mojo `_KIND_HOST_MODEL`)
comptime _KIND_HOST_MODEL = 6


def p3gbdt_route_serves(family: Int) -> Bool:
    """Gbdt on either column (one compare)."""
    return family == MEMBER_FAMILY_GBDT


@always_inline
def p3gbdt_route_row(mode: Int, vendor: Int, entry: EntryRef) -> DeviceRoute:
    """The GradientBoosting member route (gbdt/gbdt_member.mojo reads `entry`, `mode`, `vendor`); fam2c's
    `gbdt_route_row`, moved here with the family."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = entry
    return route^


def p3gbdt_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request these rows cannot route, or "": the resolver's own order (family, device,
    vendor, mode), then the kind rule (HostGBDT on a GPU column). No state, no call."""
    if family < 0 or family >= MEMBER_FAMILY_COUNT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if not p3gbdt_route_serves(family):
        return ("NotImplementedError: mojolearn core: member family " + String(family)
            + " is not one these rows route (" + P3GBDT_ROUTE_FAMILIES + ")")
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kind == _KIND_HOST_MODEL:
            # HostGBDT is CPU inference for a saved model: it runs in the CPU column's library. Lane dev-cpu-audit
            # (2026-12-09; decided item 8): the shared device='cpu' words, which carry MEMBER_ROUTE_CPU_FORWARD_MARK, so
            # the GPU library's C entries forward the call (a construction AND a load of a HostGBDT model file) to the
            # CPU column's library beside it, as the old package ran it on the host images beside a GPU set (was a
            # NotImplementedError of its own: a load through a GPU library was refused)
            return member_route_device_refusal(DEVICE_CPU)
    return String("")


def p3gbdt_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a Gbdt member on this library's column: `plan.family`, `plan.kind`, `plan.member` (the member
    entry over the column's image, capabilities 0) and `plan.route` (the column's gbdt entry, the library's mode and
    vendor words); params, devices, scope and pins are the caller's. Raises `p3gbdt_route_refusal`'s words
    otherwise."""
    var refusal = p3gbdt_route_refusal(family, kind, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    plan.kind = kind
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        plan.route = p3gbdt_route_row(m, v, EntryRef(gbdt_host_entry_native, entry_ref_word(m, v, XG_OP_COUNT)))
        plan.member = MemberRef(EntryRef(gbdt_member_v2[GbdtMemberHostNativeImage], 0), 0)
        plan.route.third = EntryRef(seam_metrics_r2_host(), entry_ref_word(m, v, MR_OP_COUNT))
    else:
        plan.route = p3gbdt_route_row(m, v, EntryRef(gbdt_gpu_entry_native, entry_ref_word(m, v, XG_OP_COUNT)))
        plan.member = MemberRef(EntryRef(gbdt_member_v2[_GbdtMemberGpuImage], 0), 0)
        plan.route.third = EntryRef(seam_metrics_r2_device(), entry_ref_word(m, v, MR_OP_COUNT))
    # lane fix-trees-meta (smoke 2afcec3334 identity.cross-val, relayed by fix-classical: "the GradientBoostingRegressor
    # member's score needs the R^2 entry on its route"): GradientBoostingRegressor's own SCORE (gbdt/gbdt_member.mojo
    # `route.third`, MR_R2) is reached through the C path too (cross_val_score's scoring=None, a search's score), so
    # the route carries the metrics R^2 entry of this column, as the XLinear rows do (glm/member_route_rows_fam2a.mojo
    # `xlinear_route_row`, through the prep stack's seam). Once per plan; nothing per call
    plan.route.has_third = True
    return plan^
