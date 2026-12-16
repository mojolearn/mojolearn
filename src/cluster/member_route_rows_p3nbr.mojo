# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEIGHBORS FAMILY'S KIND SLOTS (lane M-NBR, pass 3; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-NBR "rows
file"): the route slots a neighbors member state reads beyond the family's entry (core/member_route_rows_fam2d.mojo
routes NEIGHBORS 11 to the neighbors operations table, `route.entry`), filled by THE KIND, on this library's column:

  every kind      second  the x_neighbors entry (`xn_native_v1` of the column's image), whose segmented row sort
                          serves radius_neighbors(sort_results=True) and radius_neighbors_graph(sort_results=True)
                          (neighbors/radius_run.mojo `radius_sort_run`; the Python doors set the same entry for the
                          call: bindings/parallel_neighbor_worker_door.mojo `radius_query_csr`)
  IVFIndex (6)    third   the IVF-Flat operations table (core/ivf_entry_table.mojo): the GPU column's
                          `ivf_ops_device_v1` (ivf/ops_entry_device.mojo, the `_mojolearn_ivf` image's entry); the CPU
                          column's `ivf_ops_host_v1` (ivf/ops_entry_host_build.mojo, `_mojolearn_ivf_host`'s), whose
                          host build serves a fit on the CPU column (lane nf-pa: no longer refused)
  ANN (7 to 10)   third   the ANN operations table (core/neighbors_entry_table_ann.mojo): `ann_ops_device_v1`
                          (x_ann/ops_entry_device.mojo) on a GPU column, `ann_ops_host_v1` (x_ann/ops_entry_host.mojo)
                          on the CPU column: the tables the Python doors read through the `_mojolearn_x_ann` images

Called by core/member_route_rows_fam2d.mojo `_host_slots` / `_device_slots` for MEMBER_FAMILY_NEIGHBORS (the wiring
lines are in the lane's RESULT: that file is not this lane's), each under the same `comptime if
MEMBER_ROUTE_COLUMN_HOST` as its caller, so a host build never elaborates a device kernel. The device entries hold
the core's device-work lock around their bodies (core/device_work_lock.mojo), which serializes the resident
registries the Python doors serialize with the GIL.

Cost: a few word writes, once per state at its construction (the route is resolved once and kept with the state);
nothing per call, fit or row. Serial by nature (metadata).
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from ivf.ivf_entry_table import IVF_OPERATION_COUNT
from x_ann.neighbors_entry_table_ann import ANN_OPERATION_COUNT
# the x_neighbors, IVF and ANN entries, handed out by the nbr stack (inlined in the single library; the nbr unit's in a
# split build)
from neighbors.seam_entries import (
    nbr_xn_host_entry, nbr_xn_device_entry, nbr_ivf_host_entry, nbr_ivf_device_entry, nbr_ann_host_entry,
    nbr_ann_device_entry,
)

#: The neighbors member's index kinds (core/neighbors_member.mojo: NB_KIND_IVF 6, NB_KIND_ANN_PQ 7 ..
#: NB_KIND_ANN_CAGRA 10), repeated here so this file does not import the member.
comptime P3NBR_KIND_IVF = 6
comptime P3NBR_KIND_ANN_FIRST = 7
comptime P3NBR_KIND_ANN_LAST = 10


@always_inline
def p3nbr_host_slots(mut route: DeviceRoute, kind: Int) raises:
    """The CPU column's slots of a neighbors state of `kind` (module note)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    route.second = EntryRef(nbr_xn_host_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
    route.has_second = True
    if kind == P3NBR_KIND_IVF:
        route.third = EntryRef(nbr_ivf_host_entry(), entry_ref_word(m, v, IVF_OPERATION_COUNT))
        route.has_third = True
    elif kind >= P3NBR_KIND_ANN_FIRST and kind <= P3NBR_KIND_ANN_LAST:
        route.third = EntryRef(nbr_ann_host_entry(), entry_ref_word(m, v, ANN_OPERATION_COUNT))
        route.has_third = True


@always_inline
def p3nbr_device_slots(mut route: DeviceRoute, kind: Int) raises:
    """The GPU column's slots of a neighbors state of `kind` (module note)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    route.second = EntryRef(nbr_xn_device_entry(), entry_ref_word(m, v, XN_OPERATION_COUNT))
    route.has_second = True
    if kind == P3NBR_KIND_IVF:
        route.third = EntryRef(nbr_ivf_device_entry(), entry_ref_word(m, v, IVF_OPERATION_COUNT))
        route.has_third = True
    elif kind >= P3NBR_KIND_ANN_FIRST and kind <= P3NBR_KIND_ANN_LAST:
        route.third = EntryRef(nbr_ann_device_entry(), entry_ref_word(m, v, ANN_OPERATION_COUNT))
        route.has_third = True
