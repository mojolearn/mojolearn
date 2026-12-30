# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUTE ROWS OF THE ROUTED MEMBER FAMILIES, ONCE (lane CAPI-DEVICES, 2026-12-06): what a family's `DeviceRoute`
holds (which slots, their layout words, its family flags) given the kernel entries a caller resolved. TWO callers,
ONE row per family:

  * the C library and the Mojo API (core/member_route_resolve.mojo `member_route`): the entries are the kernel tables
    compiled into the library, named at compile time, on the library's column (host or one GPU vendor);
  * the Python adapter's member doors (bindings/member_scaler_boundary_door.mojo `scaler_member_route`,
    bindings/member_kmeans_boundary_door.mojo `_kmeans_route`, bindings/forest_member_common_boundary_door.mojo
    `forest_member_route` / `forest_member_host_admit`, bindings/linear_route_boundary_door.mojo's TSQR slot): the
    entries are the ones the loaded images published (the image the adapter's device and mode rule chose).

So the words a member reads from its route are the same whichever adapter resolved it; only WHERE the entries came
from differs (compiled-in names vs an image's publication). The Linear family's fit / predict / weighted slots are
filled by glm/linear_route.mojo (`linear_route_slots`, shared the same way).

  scaler_route_row(mode, vendor, kernel, transport, direct, store, has_store)
      entry the scaler kernel table, second the x_prep transport; flags SCALER_ROUTE_DIRECT when the kernel table
      answers its direct route (the device kernels do, the host kernels do not), SCALER_ROUTE_STORE with the
      fifth slot when the column has a preprocessing member store (a GPU image)
  kmeans_route_row(mode, vendor, entry, capabilities)
      entry the KMeans native table; flags its capability word (KMEANS_CAPABILITIES, read once by the caller)
  forest_route_row(mode, vendor, entry)
      entry the forest entry (core/forest_calls.mojo's word)

The device of a route is its vendor's: 0 is the CPU column, any other a GPU (`member_route_row_device`).
Resolution is a metadata operation: a few word writes per route, once per member construction (Python) or per
public call (C, compile-time names), never per row. Serial by nature.
"""
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef
from core.scaler_route_words import SCALER_ROUTE_DIRECT, SCALER_ROUTE_STORE  # lane untangle-front: moved unchanged


@always_inline
def member_route_row_device(vendor: Int) -> Int:
    """The device of a route resolved for `vendor` (0: the CPU column)."""
    return DEVICE_CPU if vendor == 0 else DEVICE_GPU


@always_inline
def scaler_route_row(mode: Int, vendor: Int, kernel: EntryRef, transport: EntryRef, direct: Bool, store: EntryRef,
                     has_store: Bool) -> DeviceRoute:
    """The StandardScaler / MinMaxScaler member route (preprocessing/scaler_member.mojo reads `entry`, `second`, `fifth` and
    the two flags). `direct`: the kernel table's own answer to SCALER_OP_DIRECT, which the caller already holds."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = kernel
    route.second = transport
    route.has_second = True
    route.flags = SCALER_ROUTE_DIRECT if direct else 0
    if has_store:
        route.fifth = store
        route.has_fifth = True
        route.flags |= SCALER_ROUTE_STORE
    return route^


@always_inline
def kmeans_route_row(mode: Int, vendor: Int, entry: EntryRef, capabilities: Int) -> DeviceRoute:
    """The KMeans member route (core/kmeans_member.mojo reads `entry` and its capability word in `flags`)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = entry
    route.flags = capabilities
    return route^


@always_inline
def forest_route_row(mode: Int, vendor: Int, entry: EntryRef) -> DeviceRoute:
    """The RandomForest / ExtraTrees member route (core/forest_member_run.mojo reads `entry`, `mode`, `vendor`)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = entry
    return route^
