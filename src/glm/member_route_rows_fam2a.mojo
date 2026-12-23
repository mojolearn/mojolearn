# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR-MODEL FAMILIES' ROUTES IN CORE (lane fam2-a, family wave pass 2, 2026-12-06): Logistic (1), XLinear
(2), Sgd (3), Cd (4) and LinearSvm (5) on this library's column (the CPU, or one GPU vendor) and numeric mode, with
NO Python and no image loaded by Python. Linear (0) is core/member_route_resolve.mojo's own row (LinearRegression and
Ridge: its HostLinearRegression / HostRidge subclasses have no constructor of their own and are the CPU column).

The orchestrator wires this file into core/member_route_resolve.mojo (`fam2a_route_serves` beside
`member_route_serves`, `fam2a_route` from `member_route`). It imports nothing of that file (no cycle).

WHAT EACH ROW HOLDS: exactly the slots and words the Python adapter's member door writes into the same member's
route from the entries its loaded images published (cited per row), here from the tables compiled into the library:

  family     entry (CPU column / GPU column)                        fifth (score)                          flags
  LOGISTIC   qn_host_native_v1 / qn_device_native_v1                metrics_program_host_v1 / _device_v1    multiclass
             (glm/host/logistic_native_host.mojo,                   (x_metrics: the program QNRegressor's
             glm/logistic_native_device.mojo)                       own score runs)
  XLINEAR    x_linear_ops_host_v1 / x_linear_ops_device_v1          metrics_r2_host_v1 / _device_v1         0
             fourth: base_helpers_host_v1 / base_helpers_device_v1 (the base helper table the split path reads)
  SGD        the same as XLINEAR                                    the same as XLINEAR                     0
  CD         solver_ops_host_v1 / solver_ops_device_v1              metrics_program_host_v1 / _device_v1    0
  LINEARSVM  linear_svc_host_v1 / linear_svc_device_v1              metrics_program_host_v1 / _device_v1    rows | multiclass

Python sources of the words: Logistic bindings/logistic_route_boundary_door.mojo `_logistic_route_build` +
core/logistic_route.mojo `logistic_route_pack` (LogisticRegression), bindings/qn_boundary_unpack.mojo `_qn_route_build`
+ bindings/member_qn_regressor_boundary_door.mojo:79-83 (QNRegressor's fifth); XLinear
bindings/x_linear_route_unpack.mojo `_xl_resolve_ops` + bindings/member_xlinear_boundary_door.mojo:672-684; Sgd the same
route + bindings/member_sgd_boundary_door.mojo:254-266; Cd `_xl_resolve_cd` + bindings/member_cd_boundary_door.mojo:86-96;
LinearSvm bindings/linear_svc_boundary_unpack.mojo `linear_svc_connection` / `_linear_svc_route_build` +
bindings/member_linear_svm_boundary_door.mojo:100-104.

ONE ROW PER FAMILY, every kind (the resolver gets no kind): the Python doors fill a slot for some kinds only, and the
kinds that do not read it are unaffected by it (each member file searched for every read of its route):
  * Logistic: LogisticRegression's member reads `entry` only (its typed view's multiclass / fold flags are read by
    no body; glm/logistic_member.mojo), QNRegressor's (core/qn_regressor_member.mojo) `entry` and `fifth` (SCORE and
    its capability bit). Python packs flags 1 (multiclass) for LogisticRegression and 0 for QNRegressor; the row packs
    1 for both (read by neither). The fold flag and the resident-fold `second` are a Python scope's (a CV fold on the
    device, published by the Python image): the C API has no scope or row index, so False / empty, as a CPU route.
  * Sgd: the classifier kinds and SGDOneClassSVM never read `fifth` (core/sgd_member.mojo:667, :797 read it for a
    regressor kind only), so every kind gets it; Python fills it for the two regressor kinds.
  * LinearSvm: LinearSVC never reads `fifth` (core/linear_svm_member.mojo:446, :241); Python fills it for LinearSVR.
    `flags` is read by no member body (core/linear_svm_member.mojo:13); the row writes the Python door's word anyway.
  * XLinear: Python fills `fifth` for every kind (the classifier kinds score by accuracy in the member). The
    `fourth` helper table and the MEMBER_SPLITS_GIVEN / XL_MEMBER_FOLDS_GIVEN routes are the Python door's own CV
    splits: never reached from C (core/xlinear_member.mojo `_ridge_cv_fit` refuses RidgeCV's split path in words).
  * Cd: every kind reads `fifth` for its score.

THE METRICS ENTRY'S MODE: the Python Cd / Sgd / XLinear doors take the PROCESS's default mode for the metrics entry,
the Logistic / LinearSvm doors the route's; in a C library both are the library's mode, so one word.

NUMERIC MODES: a library is one mode (core/member_route_rule.mojo); `fast` routes to the same entries compiled in
the fast library, whose kernels carry the fast relaxations at compile time (docs/plans/FAST_PASS_CLASSICAL_2026-12-02.tsv
rows 3-7, 23, 24 are defines inside these kernels, not other entries). An identical library answers `fast` with its
identical kernels (the one rule, core/member_route_rule.mojo).

VENDORS: every entry above has a device form compiled for every GPU vendor the Python GPU sets build (bindings/
merged_groups.json `_mojolearn_native_linear` (estimators, x_linear, solver) and the metrics / x_metrics groups in
both tier directories; on macOS the estimators, x_linear, metrics and x_metrics members are Metal (darwin_metal1),
the solver a default-class Metal file): no vendor is refused.

COST (AGENTS.md "Care"): every word is a compile-time name or a static answer of the compiled kernels
(`QnHostKernels.multiclass()`, `py2mojo_linear_flags()`): no metadata call, no lookup, no allocation. The C library
resolves a route per public call (capi `_plan`): a handful of word writes, never per row. Serial by nature.

A GPU column's names are compiled only in a GPU build (`comptime if not MEMBER_ROUTE_COLUMN_HOST`), as the resolver's.
"""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD, MEMBER_FAMILY_LINEAR_SVM,
    member_family_name,
)
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
from core.member_route_rows import member_route_row_device
from core.native_descriptor_abi import NativeDescriptorCall
# the score entries (fifth)
from core.xmetrics_descriptor_schema import MP_OPERATION_COUNT
from metrics.metrics_entry_table import MR_OP_COUNT
# the prep stack's entries (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import (
    seam_metrics_program_host, seam_metrics_program_device, seam_metrics_r2_host, seam_metrics_r2_device,
    seam_metrics_cluster_host, seam_metrics_cluster_device,
)
from metrics.metrics_cluster_table import CLUSTER_OPERATION_COUNT
# Logistic: LogisticRegression, QNRegressor
from glm.logistic_member import logistic_member_v2
from glm.logistic_native_api import QnNativeDriver
from glm.logistic_route import LogisticRoute, logistic_route_pack
from glm.host.logistic_native_host import qn_host_native_v1, QnHostKernels
from glm.logistic_native_device import qn_device_native_v1, QnDeviceKernels
# XLinear (15 classes) and Sgd (6 classes): the x_linear operations entry
from x_linear.xlinear_member import xlinear_member_v2
from x_linear.sgd_member import sgd_member_v2
from x_linear.linear_entry_table_ext import XL_OPERATION_COUNT
from x_linear.ops_entry_host import x_linear_ops_host_v1
from x_linear.ops_entry_device import x_linear_ops_device_v1
from core.base_entry_table import BH_OP_COUNT  # lane fix-verify: the XLinear route's base helper table (`fourth`)
from core.base_helpers_host import base_helpers_host_v1
from core.base_helpers_device import base_helpers_device_v1
# Cd: ElasticNet, Lasso (the coordinate-descent solver entry)
from x_linear.cd_member import cd_member_v2
from solver.solver_entry_table import SV_OPERATION_COUNT
from solver.ops_entry_host import solver_ops_host_v1
from solver.ops_entry_device import solver_ops_device_v1
# LinearSvm: LinearSVC, LinearSVR
from glm.linear_svm_member import linear_svm_member_v2
from glm.linear_svc_native_api import LINEAR_SVC_NATIVE_COUNT
from core.py2mojo_linear import py2mojo_linear_flags, PY2MOJO_ROWS
from glm.host.linear_svc_native_host import linear_svc_host_v1
from glm.linear_svc_native_device import linear_svc_device_v1

#: The families this file routes, for the resolver's MEMBER_ROUTE_FAMILIES words.
comptime FAM2A_ROUTE_FAMILIES = "Logistic (1), XLinear (2), Sgd (3), Cd (4), LinearSvm (5)"

# The words of a LinearSvm route's `flags`, as the Python door packs them (bindings/linear_svc_boundary_unpack.mojo:
# 28-29 LINEAR_SVC_ROUTE_ROWS / _MULTICLASS; a core file cannot import bindings/: the Python pass moves those two
# constants into core/linear_svc_native_api.mojo and both read them there). No member body reads them.
comptime _LINEAR_SVC_ROUTE_ROWS = 1
comptime _LINEAR_SVC_ROUTE_MULTICLASS = 2


@always_inline
def _score_slot(mut route: DeviceRoute, entry: NativeDescriptorCall, operations: Int):
    """The route's score entry (`fifth`), under the route's own mode and vendor words."""
    route.fifth = EntryRef(entry, entry_ref_word(route.mode, route.vendor, operations))
    route.has_fifth = True


@always_inline
def logistic_route_row(mode: Int, vendor: Int, entry: NativeDescriptorCall, multiclass: Bool,
                       program: NativeDescriptorCall) -> DeviceRoute:
    """LogisticRegression / QNRegressor: the QN entry as core/logistic_route.mojo packs it (`entry`, the
    multiclass flag; no resident fold), and the x_metrics program entry QNRegressor's score runs (`fifth`)."""
    var route = logistic_route_pack(LogisticRoute(member_route_row_device(vendor), mode, vendor, multiclass, False,
        QnNativeDriver(entry)))
    _score_slot(route, program, MP_OPERATION_COUNT)
    return route^


@always_inline
def xlinear_route_row(mode: Int, vendor: Int, entry: NativeDescriptorCall, r2: NativeDescriptorCall,
                      helpers: NativeDescriptorCall, program: NativeDescriptorCall,
                      cluster: NativeDescriptorCall) -> DeviceRoute:
    """The XLinear and Sgd members: the x_linear operations entry (`entry`), the metrics R^2 entry (`fifth`) and the
    base helper table (`fourth`: the split path's fold ids and row gathers, x_linear/door_run.mojo XlRidgeCvRequest
    `helpers`). Lane fix-verify (round 1: identity.doors.ridgecv-splitter refused "MEMBER_SPLITS_GIVEN needs ... the
    route's helper table (fourth)", identity.doors.ridgecv-int-weighted "RidgeCV's split path needs the route's helper
    table (fourth)"): the deleted Python door handed the table it resolved from its base binding; no row here did, so
    RidgeCV with a splitter, a weighted integer cv and the CV classifiers' given splits were refused on every column."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(entry, entry_ref_word(mode, vendor, XL_OPERATION_COUNT))
    route.fourth = EntryRef(helpers, entry_ref_word(mode, vendor, BH_OP_COUNT))
    route.has_fourth = True
    # RidgeCV's and RidgeClassifierCV's `scoring` (lane w708a, x_linear/ridge_scoring.mojo): the x_metrics program
    # entry and the clustering scorers' entry
    route.third = EntryRef(program, entry_ref_word(mode, vendor, MP_OPERATION_COUNT))
    route.has_third = True
    route.second = EntryRef(cluster, entry_ref_word(mode, vendor, CLUSTER_OPERATION_COUNT))
    route.has_second = True
    _score_slot(route, r2, MR_OP_COUNT)
    return route^


@always_inline
def cd_route_row(mode: Int, vendor: Int, entry: NativeDescriptorCall, program: NativeDescriptorCall) -> DeviceRoute:
    """ElasticNet / Lasso: the solver operations entry (`entry`) and the x_metrics program entry (`fifth`)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(entry, entry_ref_word(mode, vendor, SV_OPERATION_COUNT))
    _score_slot(route, program, MP_OPERATION_COUNT)
    return route^


@always_inline
def linear_svm_route_row(mode: Int, vendor: Int, entry: NativeDescriptorCall, rows: Bool, multiclass: Bool,
                         program: NativeDescriptorCall) -> DeviceRoute:
    """LinearSVC / LinearSVR: the linear_svc entry (`entry`), its flag word (the binary's PY2MOJO rows bit, the QN
    multiclass answer: bindings/linear_svc_boundary_unpack.mojo `linear_svc_connection`) and the x_metrics program
    entry LinearSVR's score runs (`fifth`)."""
    var route = DeviceRoute(member_route_row_device(vendor))
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(entry, entry_ref_word(mode, vendor, LINEAR_SVC_NATIVE_COUNT))
    route.flags = (_LINEAR_SVC_ROUTE_ROWS if rows else 0) | (_LINEAR_SVC_ROUTE_MULTICLASS if multiclass else 0)
    _score_slot(route, program, MP_OPERATION_COUNT)
    return route^


def fam2a_route_serves(family: Int) -> Bool:
    """Whether this file routes `family` (on either column: every family here has a row on both)."""
    return (family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD
            or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM)


def _fam2a_request_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The request rule of core/member_route_rule.mojo in core/member_route_resolve.mojo `member_route_refusal`'s
    order (device, vendor, mode), "" when routed. The success path builds nothing."""
    if not fam2a_route_serves(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") is not one of " + FAM2A_ROUTE_FAMILIES)
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    return member_route_mode_refusal(mode)


def fam2a_route(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member on this library's column, as core/member_route_resolve.mojo `member_route`
    gives it: `plan.family`, `plan.member` (the family's member entry, capabilities 0) and `plan.route` (its kernel
    entries under the library's mode and vendor words, the family's row); params, devices, scope and pins are the
    caller's. Raises the request rule's words otherwise. The route's mode is the library's."""
    var refusal = _fam2a_request_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var plan = MemberPlan()
    plan.family = family
    var route = DeviceRoute(member_route_row_device(v))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if family == MEMBER_FAMILY_LOGISTIC:
            route = logistic_route_row(m, v, qn_host_native_v1, QnHostKernels.multiclass(),
                seam_metrics_program_host())
        elif family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD:
            route = xlinear_route_row(m, v, x_linear_ops_host_v1, seam_metrics_r2_host(), base_helpers_host_v1,
                seam_metrics_program_host(), seam_metrics_cluster_host())
        elif family == MEMBER_FAMILY_CD:
            route = cd_route_row(m, v, solver_ops_host_v1, seam_metrics_program_host())
        else:
            route = linear_svm_route_row(m, v, linear_svc_host_v1, (py2mojo_linear_flags() & PY2MOJO_ROWS) != 0,
                QnHostKernels.multiclass(), seam_metrics_program_host())
    else:
        if family == MEMBER_FAMILY_LOGISTIC:
            route = logistic_route_row(m, v, qn_device_native_v1, QnDeviceKernels.multiclass(),
                seam_metrics_program_device())
        elif family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD:
            route = xlinear_route_row(m, v, x_linear_ops_device_v1, seam_metrics_r2_device(), base_helpers_device_v1,
                seam_metrics_program_device(), seam_metrics_cluster_device())
        elif family == MEMBER_FAMILY_CD:
            route = cd_route_row(m, v, solver_ops_device_v1, seam_metrics_program_device())
        else:
            route = linear_svm_route_row(m, v, linear_svc_device_v1, (py2mojo_linear_flags() & PY2MOJO_ROWS) != 0,
                QnDeviceKernels.multiclass(), seam_metrics_program_device())
    if family == MEMBER_FAMILY_LOGISTIC:
        plan.member = MemberRef(EntryRef(logistic_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_XLINEAR:
        plan.member = MemberRef(EntryRef(xlinear_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_SGD:
        plan.member = MemberRef(EntryRef(sgd_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_CD:
        plan.member = MemberRef(EntryRef(cd_member_v2, 0), 0)
    else:
        plan.member = MemberRef(EntryRef(linear_svm_member_v2, 0), 0)
    plan.route = route
    return plan^
