# SPDX-License-Identifier: Apache-2.0
"""THE MEMBER ROUTE IN CORE (lane CAPI, 2026-12-05): for (family, device, numeric mode, vendor), the filled
`MemberPlan` (the family's member entry and its `DeviceRoute`) a member call needs, with NO Python and NO
image loaded by Python, or a refusal in words.

What the Python adapter does at UNPACK (bindings/member_boundary_door.mojo `member_admit`: the family's door
reads its image's published tables, core/member_abi.mojo `member_resolve_family` / `member_publish`,
core/entry_table.mojo `entry_table_publish`) needs a CPython module init to have run. On the HOST column the
kernel tables are compiled into the calling binary itself, so this resolver names them directly, exactly as
the Mojo-only member test does by hand (core/tests/core_member_smoke.mojo `_scaler_route`, `_kmeans_route`)
and as the native checks do (checks/native_tests/py2mojo_host_members.mojo `host_route`,
checks/native_tests/linear_entry_production.mojo, checks/native_tests/bm_rest_boost_fits.mojo):

  SCALER  entry `scaler_native_v1[ScalerHostKernels]` (SCALER_OP_COUNT), second the host x_prep transport
          `x_prep_transport_host_v1` (XP_OP_COUNT), flags 0: the words providers' `_route_admit` writes for
          the host images.
  KMEANS  entry `kmeans_host_native_v1`, flags the entry's own KMEANS_CAPABILITIES word (one metadata call).
  LINEAR  entry the host fit table `linear_fit_host_v1`, second the host predict `linear_predict_host_v1`,
          third Ridge's weighted / one-column / multi-target solve `ridge_fit_host_v1`, fourth
          LinearRegression's TSQR table `x_linear_tsqr_host_v1`: the four slots core/linear_route.mojo and
          bindings/linear_route_boundary_door.mojo fill from the estimators and x_linear host images (both
          kinds get both solver slots; each kind reads only its own). No fifth (the R^2 metrics entry):
          SCORE refuses in the member's words ("needs the metrics entry"); a caller predicts and scores.
  FOREST  entry the RandomForest host image's forest entry in its Python-free form
          `rf_host_forest_entry_native` (ensemble/mojolearn_rf_host_run.mojo: the same
          `forest_entry_dispatch[RfHostForestImage]` the binding's entry runs, with no GIL release) under
          the word `entry_ref_word(mode, 0, XF_OP_COUNT)` that core/forest_calls.mojo `xf_ref` builds.

Every other family refuses here, in words naming the four it routes: its host tables are not named by this
resolver yet (adding one is a branch below plus its imports). A device other than the CPU, a vendor other
than 0 and a numeric mode other than the one this binary was compiled for are refused too.

Nobody but the C library root (capi/mojolearn_core_capi.mojo) imports this module: the Python adapter keeps
its own UNPACK (`member_admit`) unchanged, and an image that does not import this file compiles none of the
host tables it names.

`MemberPlan.member.capabilities` is left 0 (no probe): a caller that wants the mask asks
MEMBER_OP_CAPABILITIES itself. Resolution is a metadata operation with no independent numerical work to
split: a handful of word writes and, for KMeans, one metadata call.
"""
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_COUNT,
    MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_LINEAR_SVM, MEMBER_FAMILY_NAIVE_BAYES,
    MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS, MEMBER_FAMILY_TREE,
    MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_MIXTURE, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT,
    member_family_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
# StandardScaler / MinMaxScaler
from core.scaler_member import scaler_member_v2
from core.scaler_native_api import scaler_native_v1, SCALER_OP_COUNT
from preprocessing.scaler_native_host import ScalerHostKernels
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_abi import XP_OP_COUNT
# KMeans
from core.kmeans_member import kmeans_member_v2
from core.kmeans_native_api import KMeansNativeDriver, KMEANS_CAPABILITIES
from core.kmeans_native_host import kmeans_host_native_v1
# LinearRegression / Ridge
from glm.linear_member import linear_member_v2
from glm.host.linear_fit_native import linear_fit_host_v1
from glm.host.linear_predict_native import linear_predict_host_v1
from x_linear.ridge_descriptor_host import ridge_fit_host_v1
from x_linear.tsqr_descriptor_host import x_linear_tsqr_host_v1
from core.linear_fit_types import LINEAR_FIT_OPERATION_COUNT
from x_decomp.descriptor_schema import XD_OPERATION_COUNT
# RandomForest
from ensemble.forest_member import forest_member_v2
from ensemble.mojolearn_rf_host_run import rf_host_forest_entry_native
from core.forest_fit_request import XF_OP_COUNT
# THE ROUTE ROWS ADDED FROM COMPILED PRECEDENTS (lane CAPI, 2026-12-05; each row copies the route a Mojo-only
# native check builds for the same member, cited beside it). A family lane adds its schema, admission and smoke
# case for these (capi-family-brief.md).
from glm.logistic_member import logistic_member_v2
from core.logistic_native_api import QnNativeDriver
from core.logistic_route import LogisticRoute, logistic_route_pack
from glm.host.logistic_native_host import qn_host_native_v1
from core.xlinear_member import xlinear_member_v2
from x_linear.ops_entry_host import x_linear_ops_host_v1
from core.linear_svm_member import linear_svm_member_v2
from core.linear_svc_native_api import LINEAR_SVC_NATIVE_COUNT
from glm.host.linear_svc_native_host import linear_svc_host_v1
from core.naive_bayes_member import naive_bayes_member_v2
from core.discriminant_member import discriminant_member_v2
from core.neighbors_member import neighbors_member_v2
from neighbors.ops_entry_host import neighbors_ops_host_v1
from core.xneighbors_member import xneighbors_member_v2
from x_neighbors.native_descriptor_host import xn_native_v1
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from xtrees.tree_member import tree_member_v2
from extratrees.extra_trees_member import extra_trees_member_v2
from extratrees.mojolearn_et_host_run import et_host_forest_entry_native
from mixture.mixture_member import mixture_member_v2
from core.mixture_native_api import GmmDriver, MIXTURE_NATIVE_CAPABILITIES
from mixture.host.gmm_native_host import gmm_native_host_v1
from core.prep_member import prep_member_v2
from core.select_member import select_member_v2

#: The families this resolver routes on the host column, for the refusal's words.
comptime MEMBER_ROUTE_HOST_FAMILIES = ("Linear (0), Logistic (1), XLinear (2), LinearSvm (5), NaiveBayes (9), "
    + "Discriminant (10), Neighbors (11), XNeighbors (12), Tree (13), Forest (14), ExtraTrees (15), KMeans (24), "
    + "Mixture (26), Scaler (34), Prep (35), Select (36)")


def member_route_host_routed(family: Int) -> Bool:
    """True for a family this resolver has a host route row for."""
    return (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_LINEAR
        or family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR
        or family == MEMBER_FAMILY_LINEAR_SVM or family == MEMBER_FAMILY_NAIVE_BAYES
        or family == MEMBER_FAMILY_DISCRIMINANT or family == MEMBER_FAMILY_NEIGHBORS
        or family == MEMBER_FAMILY_XNEIGHBORS or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES
        or family == MEMBER_FAMILY_MIXTURE or family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT)


def member_route_refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this binary cannot route, or "" when it can. No state, no call."""
    if family < 0 or family >= MEMBER_FAMILY_COUNT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    if device != DEVICE_CPU:
        return ("ValueError: mojolearn core: this library serves the CPU (host) column only; device "
            + String(device) + (String(" (gpu)") if device == DEVICE_GPU else String("")) + " needs a GPU build of the core library")
    if vendor != 0:
        return "ValueError: mojolearn core: the host column's vendor is 0 (cpu), got " + String(vendor)
    if mode != Int(GLOBAL_NUMERIC_MODE):
        return ("ValueError: mojolearn core: this library is compiled for numeric mode " + String(Int(GLOBAL_NUMERIC_MODE))
            + " (1 identical, 0 fast), got " + String(mode))
    if not member_route_host_routed(family):
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no host route in this library; routed: " + MEMBER_ROUTE_HOST_FAMILIES)
    return String("")


def member_route_host(family: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member on the host column of this binary: `plan.family`, `plan.member` (the
    family's member entry, capabilities 0) and `plan.route` (its kernel entries, mode and vendor words);
    params, devices, scope and pins are the caller's. Raises `member_route_refusal`'s words otherwise."""
    var refusal = member_route_refusal(family, device, mode, vendor)
    if refusal.byte_length() > 0:
        raise Error(refusal)
    var route = DeviceRoute(DEVICE_CPU)
    route.mode = mode
    route.vendor = 0
    route.flags = 0
    var plan = MemberPlan()
    plan.family = family
    if family == MEMBER_FAMILY_SCALER:
        route.entry = EntryRef(scaler_native_v1[ScalerHostKernels], entry_ref_word(mode, 0, SCALER_OP_COUNT))
        route.second = EntryRef(x_prep_transport_host_v1, entry_ref_word(mode, 0, XP_OP_COUNT))
        route.has_second = True
        plan.member = MemberRef(EntryRef(scaler_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_KMEANS:
        route.entry = EntryRef(kmeans_host_native_v1, 0)
        route.flags = KMeansNativeDriver(route.entry.call).metadata(KMEANS_CAPABILITIES)
        plan.member = MemberRef(EntryRef(kmeans_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_LINEAR:
        route.entry = EntryRef(linear_fit_host_v1, entry_ref_word(mode, 0, LINEAR_FIT_OPERATION_COUNT))
        route.second = EntryRef(linear_predict_host_v1, entry_ref_word(mode, 0, 1))
        route.has_second = True
        route.third = EntryRef(ridge_fit_host_v1, entry_ref_word(mode, 0, 1))
        route.has_third = True
        route.fourth = EntryRef(x_linear_tsqr_host_v1, entry_ref_word(mode, 0, XD_OPERATION_COUNT))
        route.has_fourth = True
        plan.member = MemberRef(EntryRef(linear_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_FOREST:
        route.entry = EntryRef(rf_host_forest_entry_native, entry_ref_word(mode, 0, XF_OP_COUNT))
        plan.member = MemberRef(EntryRef(forest_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_TREE:
        # bindings/member_tree_boundary_door.mojo:151: the RF image's forest entry.
        route.entry = EntryRef(rf_host_forest_entry_native, entry_ref_word(mode, 0, XF_OP_COUNT))
        plan.member = MemberRef(EntryRef(tree_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_EXTRA_TREES:
        # extratrees/mojolearn_et_host_run.mojo: the Python-free twin of the trees host image's entry.
        route.entry = EntryRef(et_host_forest_entry_native, entry_ref_word(mode, 0, XF_OP_COUNT))
        plan.member = MemberRef(EntryRef(extra_trees_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_LOGISTIC:
        # checks/native_tests/mf_split5_spec.mojo:404 (the QN host entry, no fold, binary/multiclass by fit).
        route = logistic_route_pack(LogisticRoute(DEVICE_CPU, mode, 0, False, False, QnNativeDriver(qn_host_native_v1)))
        plan.member = MemberRef(EntryRef(logistic_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_XLINEAR:
        # checks/native_tests/mf_lin6_cv.mojo:98-101 (no R^2 entry: SCORE of a regressor kind refuses in words).
        route.entry = EntryRef(x_linear_ops_host_v1, entry_ref_word(mode, 0, 0))
        plan.member = MemberRef(EntryRef(xlinear_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_LINEAR_SVM:
        # checks/native_tests/member_class_weight.mojo:357-361.
        route.entry = EntryRef(linear_svc_host_v1, entry_ref_word(mode, 0, LINEAR_SVC_NATIVE_COUNT))
        route.flags = 3
        plan.member = MemberRef(EntryRef(linear_svm_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        # checks/native_tests/prep_naive_bayes.mojo:408-412, mf_meta5_rfe_kind.mojo:67-71 (route flags 0).
        route.entry = EntryRef(x_prep_transport_host_v1, entry_ref_word(mode, 0, XP_OP_COUNT))
        if family == MEMBER_FAMILY_NAIVE_BAYES:
            plan.member = MemberRef(EntryRef(naive_bayes_member_v2, 0), 0)
        else:
            plan.member = MemberRef(EntryRef(discriminant_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_NEIGHBORS:
        # checks/native_tests/neighbors_member_scope.mojo:84 (host entry, word 0).
        route.entry = EntryRef(neighbors_ops_host_v1, 0)
        plan.member = MemberRef(EntryRef(neighbors_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_XNEIGHBORS:
        # checks/native_tests/xneighbors_member_label_prop.mojo:61-64.
        route.entry = EntryRef(xn_native_v1, entry_ref_word(mode, 0, XN_OPERATION_COUNT))
        plan.member = MemberRef(EntryRef(xneighbors_member_v2, 0), 0)
    elif family == MEMBER_FAMILY_MIXTURE:
        # checks/native_tests/mixture_member_scope.mojo:74-78 (host entry, its capability word).
        route.entry = EntryRef(gmm_native_host_v1, 0)
        route.flags = GmmDriver(route.entry.call).metadata(MIXTURE_NATIVE_CAPABILITIES)
        plan.member = MemberRef(EntryRef(mixture_member_v2, 0), 0)
    else:
        # PREP / SELECT: checks/native_tests/py2mojo_host_members.mojo:50-60, mf_ens6_select.mojo:58-63.
        route.second = EntryRef(x_prep_transport_host_v1, entry_ref_word(mode, 0, XP_OP_COUNT))
        route.has_second = True
        if family == MEMBER_FAMILY_PREP:
            plan.member = MemberRef(EntryRef(prep_member_v2, 0), 0)
        else:
            plan.member = MemberRef(EntryRef(select_member_v2, 0), 0)
    plan.route = route
    return plan^
