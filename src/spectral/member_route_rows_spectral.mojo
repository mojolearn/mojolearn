# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE OF THE SPECTRAL FAMILY IN CORE (lane w981, 2026-12-28: moved out of
cluster/member_route_rows_fam2d.mojo, the same statements, so that the spectral family is a library unit of its own
with the sparse solvers it shares its Lanczos and LOBPCG with, capi/split/unit_spectral.mojo; lane fam2-d, 2026-12-06,
wrote them): for (family, kind, device, numeric mode, vendor), the filled `MemberPlan` a member call needs on this
library's column, or a refusal in words; and, once per construction, the NEW word the member reads from the IMAGE.

The resolver core/member_route_resolve.mojo `member_route` calls `spectral_rows_route` for a family
`spectral_rows_serves` answers; the request rule (device, mode, vendor) is core/member_route_rule.mojo's, the same
three refusals in the same order as `member_route_refusal`. The entries are named at compile time (the host files' on
the CPU column, the device files' on a GPU column):

  family               CPU column                                   GPU column (one vendor, one mode)
  SPECTRAL 30          entry = second spectral_native_v1[SpectralHostKernels], flags SPECTRAL_CAPABILITIES; third
                       spectral_assign_native_v1[SpectralAssignmentHost] (the cluster unit's: asked
                       through x_cluster/seam_spectral_assign.mojo); fourth
                       spectral_preparation_native_v1[SpectralPreparationHost]; fifth x_decomp_host_v1 of the linalg
                       stack (the member reads third / fourth / fifth only for the affinity that needs them:
                       spectral/spectral_member.mojo)

Every kind routes with the one row. The route is resolved ONCE per state, at its construction, and kept with the
state; nothing here runs per call, per fit or per row.

THE GPU PATH: the device entries upload the caller's host buffers themselves, once per call, on their process-lifetime
contexts; no host step is added; the family is never routed to a CPU entry on a GPU column.

Cost: resolution is a metadata operation (a few word writes and one capability call of a compiled entry), serial by
nature, never per row; once per state. `spectral_rows_words` runs once per construction.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_SPECTRAL, member_family_name
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
# the metrics store table of the SpectralClustering member's resident scope (lane w74-tables)
from metrics.metrics_store_ref import metrics_store_find
from core.seam_metrics_store import seam_metrics_store_publish
# the x_decomp table, the linalg stack's coarse entry (x_decomp/seam_linalg.mojo: once per route; a split build asks the
# linalg unit)
from x_decomp.seam_linalg import seam_xd_table
from x_decomp.descriptor_schema import XD_OPERATION_COUNT
# Spectral (30)
from spectral.spectral_member import spectral_member_v2
from spectral.spectral_native_api import SpectralDriver, SPECTRAL_CAPABILITIES, SPECTRAL_NATIVE_COUNT, SPECTRAL_CAP_DENSE
from spectral.spectral_native_provider import spectral_native_v1
from spectral.spectral_native_host import SpectralHostKernels
from spectral.spectral_native_device import SpectralDeviceKernels
from x_cluster.spectral_assignment_api import SPECTRAL_ASSIGN_COUNT
# the label assignment's entry, the cluster unit's (lane w1083: once per route)
from x_cluster.seam_spectral_assign import seam_spectral_assign_entry
from spectral.spectral_preparation_api import spectral_preparation_native_v1, SPECTRAL_PREPARATION_COUNT
from spectral.spectral_preparation_host import SpectralPreparationHost
from spectral.spectral_preparation_device import SpectralPreparationDevice

#: The family this file routes, for the refusal's words.
comptime SPECTRAL_ROUTE_FAMILIES = "Spectral (30)"


def spectral_rows_serves(family: Int) -> Bool:
    """Whether this file routes `family` on this library's column."""
    return family == MEMBER_FAMILY_SPECTRAL


def spectral_rows_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this file cannot route, or "" when it can: the device, vendor and mode rule of
    core/member_route_rule.mojo in `member_route_refusal`'s order (the family has no kind rule). No state, no call;
    the success path builds nothing."""
    if not spectral_rows_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not the route of spectral/member_route_rows_spectral.mojo: "
            + SPECTRAL_ROUTE_FAMILIES)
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


@always_inline
def _host_slots(mut route: DeviceRoute) raises:
    """The CPU column's slots (module note). Called only under `comptime if MEMBER_ROUTE_COLUMN_HOST` in
    `spectral_rows_route`."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    route.entry = EntryRef(spectral_native_v1[SpectralHostKernels], entry_ref_word(m, v, SPECTRAL_NATIVE_COUNT))
    route.second = route.entry
    route.has_second = True
    route.flags = SpectralDriver(route.entry.call).metadata(SPECTRAL_CAPABILITIES)
    route.third = EntryRef(seam_spectral_assign_entry(), entry_ref_word(m, v, SPECTRAL_ASSIGN_COUNT))
    route.has_third = True
    route.fourth = EntryRef(spectral_preparation_native_v1[SpectralPreparationHost],
        entry_ref_word(m, v, SPECTRAL_PREPARATION_COUNT))
    route.has_fourth = True
    route.fifth = EntryRef(seam_xd_table(), entry_ref_word(m, v, XD_OPERATION_COUNT))  # the linalg stack's
    route.has_fifth = True


@always_inline
def _device_slots(mut route: DeviceRoute) raises:
    """The GPU column's slots (module note). Called only under the `else` of `comptime if MEMBER_ROUTE_COLUMN_HOST` in
    `spectral_rows_route`, in a GPU build: a host build would elaborate the device kernels."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    # the metrics store table the member resolves its resident store from (metrics/metrics_store_ref.mojo
    # `metrics_store_find`, by these route words), published before any member of this route asks: no image
    # publishes it in the C library (core/seam_metrics_store.mojo; lane w74-tables). One table read after the first.
    if not metrics_store_find(m, v):
        seam_metrics_store_publish()
    route.entry = EntryRef(spectral_native_v1[SpectralDeviceKernels], entry_ref_word(m, v, SPECTRAL_NATIVE_COUNT))
    route.second = route.entry
    route.has_second = True
    route.flags = SpectralDriver(route.entry.call).metadata(SPECTRAL_CAPABILITIES)
    route.third = EntryRef(seam_spectral_assign_entry(), entry_ref_word(m, v, SPECTRAL_ASSIGN_COUNT))
    route.has_third = True
    route.fourth = EntryRef(spectral_preparation_native_v1[SpectralPreparationDevice],
        entry_ref_word(m, v, SPECTRAL_PREPARATION_COUNT))
    route.has_fourth = True
    route.fifth = EntryRef(seam_xd_table(), entry_ref_word(m, v, XD_OPERATION_COUNT))  # the linalg stack's
    route.has_fifth = True


def spectral_rows_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a Spectral member of `kind` on this library's column: `plan.family`, `plan.kind` (when named),
    `plan.member` (the member entry, capabilities 0) and `plan.route` (its kernel entries, the library's mode and
    vendor words, the slots and capability flags); params, devices, scope and pins are the caller's. Raises
    `spectral_rows_refusal`'s words otherwise. Once per state, at its construction."""
    var refusal = spectral_rows_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    if kind >= 0:
        plan.kind = kind
    var route = DeviceRoute(member_route_row_device(v))
    route.mode = m
    route.vendor = v
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_slots(route)
    else:
        _device_slots(route)
    plan.member = MemberRef(EntryRef(spectral_member_v2, 0), 0)
    plan.route = route
    return plan^


@always_inline
def _grow(mut words: List[Float64], count: Int):
    """`words` at least `count` long (the member's NEW layout ends in words the schema does not pack: reserved and
    image words, 0 unless written below)."""
    while len(words) < count:  # small-loop(at most a handful of trailing NEW words, once per construction)
        words.append(0.0)


def spectral_rows_words(family: Int, plan: MemberPlan, mut words: List[Float64]) raises:
    """The NEW word a Spectral member reads from its IMAGE, written into the schema's packed `words` once per
    construction (spec C20, route words; `plan` is `spectral_rows_route`'s): [11] the fit entry serves a dense
    affinity (SPECTRAL_CAP_DENSE of the fit entry's capability word, which is the route's: one entry here;
    spectral/spectral_member.mojo:394)."""
    if family == MEMBER_FAMILY_SPECTRAL:
        _grow(words, 12)
        words[11] = 1.0 if (plan.route.flags & SPECTRAL_CAP_DENSE) != 0 else 0.0
