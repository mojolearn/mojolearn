# SPDX-License-Identifier: Apache-2.0
"""THE RESOLVER'S OWN CLASSICAL ROUTE ROWS (Scaler, KMeans, Linear): moved unchanged from
core/member_route_resolve.mojo `_own_route` by lane split-build, 2026-12-08, into a rows file of their own, so the
classical unit of the split C library (core/split_unit.mojo) can hold them (Forest's row, the fourth, is
core/member_route_rows_forest.mojo, in the trees unit); the resolver keeps their refusal and calls `own_route_row`
exactly where `_own_route` built the plan. core/member_route_resolve.mojo's module note gives the
entries of each column (its table "family / CPU column / GPU column").

A GPU column's names are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`), as before. Like
every rows file this module never imports the resolver.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.member_route_rows import scaler_route_row, kmeans_route_row, member_route_row_device
from glm.linear_route import linear_route_slots, linear_route_weighted_slot, linear_route_tsqr_slot
# StandardScaler / MinMaxScaler
<<<<<<< HEAD
from preprocessing.scaler_member import scaler_member_v2
from preprocessing.scaler_native_api import scaler_native_v1, SCALER_OP_COUNT
from preprocessing.scaler_native_host import ScalerHostKernels
from preprocessing.scaler_native_device import ScalerDeviceKernels
from preprocessing.prep_member_store import prep_member_store_v1
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_device import x_prep_transport_device_v1
=======
from core.scaler_member import scaler_member_v2
from core.scaler_native_api import SCALER_OP_COUNT
# the prep stack's entries (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import (
    seam_scaler_native_host, seam_scaler_native_device, seam_scaler_host_direct, seam_scaler_device_direct,
    seam_prep_member_store, seam_xp_transport_host, seam_xp_transport_device, seam_metrics_program_host,
    seam_metrics_program_device,
)
>>>>>>> origin/lane/split-build
from x_prep.transport_abi import XP_OP_COUNT
# KMeans
from core.kmeans_member import kmeans_member_v2
from core.kmeans_native_api import KMeansNativeDriver, KMEANS_CAPABILITIES, KMEANS_NATIVE_COUNT
from core.kmeans_native_host import kmeans_host_native_v1
from core.kmeans_native_device import kmeans_device_native_v1
# LinearRegression / Ridge
from glm.linear_member import linear_member_v2
from glm.host.linear_fit_native import linear_fit_host_v1
from glm.host.linear_predict_native import linear_predict_host_v1
from glm.linear_fit_device import linear_fit_device_v1
from glm.linear_predict_device import linear_predict_device_v1
from x_linear.ridge_descriptor_host import ridge_fit_host_v1
from x_linear.ridge_descriptor_device import ridge_fit_device_v1
from x_linear.tsqr_descriptor_host import x_linear_tsqr_host_v1
from x_linear.tsqr_descriptor_device import x_linear_tsqr_device_v1
# LinearRegression / Ridge score (fifth: the x_metrics R^2 program, lane M-NB SHARED NEED 2)
from x_metrics.descriptor_schema import MP_OPERATION_COUNT
#: The families of this rows file (the resolver's refusal words list them in MEMBER_ROUTE_FAMILIES).
comptime OWN_ROUTE_FAMILIES = "Scaler (34), KMeans (24), Linear (0)"


def own_route_serves(family: Int) -> Bool:
    """The three families with their row in this file (Forest's is core/member_route_rows_forest.mojo)."""
    return family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_LINEAR


def own_route_row(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of one of this file's three families (the request already admitted by the resolver's refusal rule:
    core/member_route_resolve.mojo `_own_route`). Once per state, at its construction."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_SCALER:
            var transport = EntryRef(seam_xp_transport_host(), entry_ref_word(m, v, XP_OP_COUNT))
            route = scaler_route_row(m, v,
                EntryRef(seam_scaler_native_host(), entry_ref_word(m, v, SCALER_OP_COUNT)),
                transport, seam_scaler_host_direct() == 1, transport, False)
        elif family == MEMBER_FAMILY_KMEANS:
            var entry = EntryRef(kmeans_host_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
            route = kmeans_route_row(m, v, entry, KMeansNativeDriver(entry.call).metadata(KMEANS_CAPABILITIES))
        elif family == MEMBER_FAMILY_LINEAR:
            route.device = MEMBER_ROUTE_DEVICE
            linear_route_slots(route, m, v, linear_fit_host_v1, linear_predict_host_v1, m, v)
            linear_route_weighted_slot(route, ridge_fit_host_v1, m, v)
            linear_route_tsqr_slot(route, x_linear_tsqr_host_v1, m, v)
            # LinearRegression / Ridge score: the x_metrics R^2 program (lane M-NB SHARED NEED 2; the Python door's
            # bindings/member_linear_boundary_door.mojo:83 `linear_member_metrics`)
            route.fifth = EntryRef(seam_metrics_program_host(), entry_ref_word(m, v, MP_OPERATION_COUNT))
            route.has_fifth = True
    else:
        if family == MEMBER_FAMILY_SCALER:
            route = scaler_route_row(m, v,
                EntryRef(seam_scaler_native_device(), entry_ref_word(m, v, SCALER_OP_COUNT)),
                EntryRef(seam_xp_transport_device(), entry_ref_word(m, v, XP_OP_COUNT)),
                seam_scaler_device_direct() == 1,
                EntryRef(seam_prep_member_store(), entry_ref_word(m, v, XP_OP_COUNT)), True)
        elif family == MEMBER_FAMILY_KMEANS:
            var entry = EntryRef(kmeans_device_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
            route = kmeans_route_row(m, v, entry, KMeansNativeDriver(entry.call).metadata(KMEANS_CAPABILITIES))
        elif family == MEMBER_FAMILY_LINEAR:
            route.device = MEMBER_ROUTE_DEVICE
            linear_route_slots(route, m, v, linear_fit_device_v1, linear_predict_device_v1, m, v)
            linear_route_weighted_slot(route, ridge_fit_device_v1, m, v)
            linear_route_tsqr_slot(route, x_linear_tsqr_device_v1, m, v)
            # score: the x_metrics R^2 program of this column (lane M-NB SHARED NEED 2)
            route.fifth = EntryRef(seam_metrics_program_device(), entry_ref_word(m, v, MP_OPERATION_COUNT))
            route.has_fifth = True
    if family == MEMBER_FAMILY_SCALER:
        plan.member = MemberRef(EntryRef(scaler_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_KMEANS:
        plan.member = MemberRef(EntryRef(kmeans_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(linear_member_v2, 0), 0)
    plan.route = route
    return plan^
