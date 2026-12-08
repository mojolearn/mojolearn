# SPDX-License-Identifier: Apache-2.0
"""THE FIRST FOUR FAMILIES' ROUTE ROWS (Scaler, KMeans, Linear, Forest): moved unchanged from
core/member_route_resolve.mojo `_own_route` by lane split-build, 2026-12-08, into a rows file of their own, so a
family unit of the split C library (core/split_unit.mojo) can hold them; the resolver keeps their refusal and calls
`own_route_row` exactly where `_own_route` built the plan. core/member_route_resolve.mojo's module note gives the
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
from core.linear_route import linear_route_slots, linear_route_weighted_slot, linear_route_tsqr_slot
# StandardScaler / MinMaxScaler
from core.scaler_member import scaler_member_v2
from core.scaler_native_api import scaler_native_v1, SCALER_OP_COUNT
from preprocessing.scaler_native_host import ScalerHostKernels
from preprocessing.scaler_native_device import ScalerDeviceKernels
from preprocessing.prep_member_store import prep_member_store_v1
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_device import x_prep_transport_device_v1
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
# RandomForest
from ensemble.forest_member import forest_member_v2
from ensemble.mojolearn_rf_host_run import rf_host_forest_entry_native
from ensemble.mojolearn_rf_gpu_run import rf_gpu_forest_entry_native
from core.forest_fit_request import XF_OP_COUNT
# LinearRegression / Ridge score (fifth: the x_metrics R^2 program, lane M-NB SHARED NEED 2)
from x_metrics.descriptor_schema import MP_OPERATION_COUNT
from x_metrics.descriptor_host import metrics_program_host_v1
from x_metrics.descriptor_device import metrics_program_device_v1
# lane M-TREES: the Forest row's x_trees glue (`third`: apply, staged_predict, predict_with_leaves)
from core.member_route_rows_fam2c import forest_auxiliary_route
from xtrees.glue_runs import x_trees_glue_v1
from xtrees.glue_abi import XT_OP_COUNT

#: The families of this rows file (the resolver's refusal words list them in MEMBER_ROUTE_FAMILIES).
comptime OWN_ROUTE_FAMILIES = "Scaler (34), KMeans (24), Linear (0), Forest (14)"


def own_route_serves(family: Int) -> Bool:
    """The four families with their row in this file."""
    return (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_LINEAR
            or family == MEMBER_FAMILY_FOREST)


def own_route_row(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of one of this file's four families (the request already admitted by the resolver's refusal rule:
    core/member_route_resolve.mojo `_own_route`). Once per state, at its construction."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_SCALER:
            route = scaler_route_row(m, v,
                EntryRef(scaler_native_v1[ScalerHostKernels], entry_ref_word(m, v, SCALER_OP_COUNT)),
                EntryRef(x_prep_transport_host_v1, entry_ref_word(m, v, XP_OP_COUNT)),
                ScalerHostKernels.direct() == 1,
                EntryRef(x_prep_transport_host_v1, entry_ref_word(m, v, XP_OP_COUNT)), False)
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
            route.fifth = EntryRef(metrics_program_host_v1, entry_ref_word(m, v, MP_OPERATION_COUNT))
            route.has_fifth = True
        else:
            # `third` the x_trees glue: RandomForest's apply / staged_predict / predict_with_leaves (lane M-TREES)
            route = forest_auxiliary_route(m, v,
                EntryRef(rf_host_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                EntryRef(x_trees_glue_v1, entry_ref_word(m, v, XT_OP_COUNT)))
    else:
        if family == MEMBER_FAMILY_SCALER:
            route = scaler_route_row(m, v,
                EntryRef(scaler_native_v1[ScalerDeviceKernels], entry_ref_word(m, v, SCALER_OP_COUNT)),
                EntryRef(x_prep_transport_device_v1, entry_ref_word(m, v, XP_OP_COUNT)),
                ScalerDeviceKernels.direct() == 1,
                EntryRef(prep_member_store_v1, entry_ref_word(m, v, XP_OP_COUNT)), True)
        elif family == MEMBER_FAMILY_KMEANS:
            var entry = EntryRef(kmeans_device_native_v1, entry_ref_word(m, v, KMEANS_NATIVE_COUNT))
            route = kmeans_route_row(m, v, entry, KMeansNativeDriver(entry.call).metadata(KMEANS_CAPABILITIES))
        elif family == MEMBER_FAMILY_LINEAR:
            route.device = MEMBER_ROUTE_DEVICE
            linear_route_slots(route, m, v, linear_fit_device_v1, linear_predict_device_v1, m, v)
            linear_route_weighted_slot(route, ridge_fit_device_v1, m, v)
            linear_route_tsqr_slot(route, x_linear_tsqr_device_v1, m, v)
            # score: the x_metrics R^2 program of this column (lane M-NB SHARED NEED 2)
            route.fifth = EntryRef(metrics_program_device_v1, entry_ref_word(m, v, MP_OPERATION_COUNT))
            route.has_fifth = True
        else:
            route = forest_auxiliary_route(m, v,
                EntryRef(rf_gpu_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)),
                EntryRef(x_trees_glue_v1, entry_ref_word(m, v, XT_OP_COUNT)))
    if family == MEMBER_FAMILY_SCALER:
        plan.member = MemberRef(EntryRef(scaler_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_KMEANS:
        plan.member = MemberRef(EntryRef(kmeans_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_LINEAR:
        plan.member = MemberRef(EntryRef(linear_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(forest_member_v2, 0), 0)
    plan.route = route
    return plan^
