# SPDX-License-Identifier: Apache-2.0
"""THE MEMBER ROUTE IN CORE (lane CAPI, 2026-12-05; GPU column and both numeric modes: lane CAPI-DEVICES,
2026-12-06): for (family, device, numeric mode, vendor), the filled `MemberPlan` (the family's member entry and its
`DeviceRoute`) a member call needs, with NO Python and NO image loaded by Python, or a refusal in words.

ONE LIBRARY PER COLUMN AND MODE (core/member_route_rule.mojo, the GPU wheels' mechanism): the kernel tables of the
library's own column are compiled into it and named here at compile time; the request rule (device, mode, vendor)
is core/member_route_rule.mojo's. The route's WORDS (which slots, their layout words, the family flags) are the
family's ONE route row, shared with the Python adapter's member doors (core/member_route_rows.mojo;
core/linear_route.mojo `linear_route_slots` / `_weighted_slot` / `_tsqr_slot`): the doors fill the same rows from
the entries the loaded images published, this resolver from the tables compiled in. The entries named here are
exactly the ones those images publish (the host images on the CPU column, the GPU images on a GPU column):

  family   CPU column (-D MOJOLEARN_COLUMN_CPU)              GPU column (one vendor, one mode)
  SCALER   scaler_native_v1[ScalerHostKernels]               scaler_native_v1[ScalerDeviceKernels]
           + x_prep_transport_host_v1                        + x_prep_transport_device_v1
                                                             + prep_member_store_v1 (fifth; SCALER_ROUTE_STORE)
           flags: the kernels' own direct answer (host 0, device SCALER_ROUTE_DIRECT)
  KMEANS   kmeans_host_native_v1                             kmeans_device_native_v1
           flags: the entry's KMEANS_CAPABILITIES word (one metadata call)
  LINEAR   linear_fit_host_v1, linear_predict_host_v1,       linear_fit_device_v1, linear_predict_device_v1,
           ridge_fit_host_v1, x_linear_tsqr_host_v1          ridge_fit_device_v1, x_linear_tsqr_device_v1
           (both kinds get both solver slots; each kind reads only its own; no fifth, the R^2 metrics entry:
           SCORE refuses in the member's words "needs the metrics entry"; a caller predicts and scores)
  FOREST   rf_host_forest_entry_native                       rf_gpu_forest_entry_native
           (ensemble/mojolearn_rf_host_run.mojo)             (ensemble/mojolearn_rf_gpu_run.mojo)
           under the word entry_ref_word(mode, vendor, XF_OP_COUNT) that core/forest_calls.mojo `xf_ref` builds

The device kernels upload the caller's host buffers themselves, once per call, on their process-lifetime context
(`process_ctx[...]`: created at the first GPU member, kept for the process, never per call), exactly as they do under
the Python door: the library owns the device context through those named slots. A family with no row on this
column is refused in words naming the routed ones; nothing substitutes a CPU route for a missing GPU kernel.

A GPU column's names are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`): a host build
would elaborate the device kernels ("target 'unknown' is not supported"), as checks/native_tests/kmeans_member_scope.mojo
guards them.

Callers: the C library root (capi/mojolearn_core_capi.mojo) and the Mojo API (mojo_api/member.mojo, through
core/member_host_door.mojo). An image that does not import this file compiles none of the tables it names.

`MemberPlan.member.capabilities` is left 0 (no probe): a caller that wants the mask asks MEMBER_OP_CAPABILITIES
itself. Resolution is a metadata operation with no independent numerical work to split: a handful of word writes
and, for KMeans, one metadata call.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_COUNT,
    member_family_name,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal, member_route_column_name,
)
from core.member_route_rows import scaler_route_row, kmeans_route_row, forest_route_row, member_route_row_device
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

#: The families this resolver routes (on either column), for the refusal's words. tools/ops/gen_member_schema.py
#: checks that every schema family is one of them (a schema family needs its row here).
comptime MEMBER_ROUTE_FAMILIES = "Scaler (34), KMeans (24), Linear (0), Forest (14)"


def member_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this library cannot route, or "" when it can (core/member_route_rule.mojo:
    device -1 / DEVICE_INSTALL, mode -1 and vendor -1 are the library's own). No state, no call; the success path
    builds nothing."""
    if family < 0 or family >= MEMBER_FAMILY_COUNT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    if (family != MEMBER_FAMILY_SCALER and family != MEMBER_FAMILY_KMEANS and family != MEMBER_FAMILY_LINEAR
            and family != MEMBER_FAMILY_FOREST):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in this library (" + member_route_column_name() + "); routed: "
            + MEMBER_ROUTE_FAMILIES)
    return String("")


def member_route_serves(family: Int) -> Bool:
    """Whether this library routes `family` on its column (the four families with a row on both columns)."""
    return (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_LINEAR
            or family == MEMBER_FAMILY_FOREST)


def member_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member on this library's column: `plan.family`, `plan.member` (the family's member
    entry, capabilities 0) and `plan.route` (its kernel entries, the library's mode and vendor words, the family's
    row); params, devices, scope and pins are the caller's. Raises `member_route_refusal`'s words otherwise. The
    route's mode is the library's (a `fast` an identical library answers runs the identical kernels)."""
    var refusal = member_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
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
        else:
            route = forest_route_row(m, v, EntryRef(rf_host_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)))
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
        else:
            route = forest_route_row(m, v, EntryRef(rf_gpu_forest_entry_native, entry_ref_word(m, v, XF_OP_COUNT)))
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
