# SPDX-License-Identifier: Apache-2.0
"""HOST ROUTE ROWS PENDING THEIR FAMILY LANES (lane CAPI, 2026-12-05): twelve member families' host routes, each copied
from the route a compiled Mojo-only native check builds for the same member (cited beside the row). NOT IMPORTED by
the C library: they were in core/member_route_resolve.mojo at 5edba9925b, and the C library built from that head
failed its LinearRegression / Ridge fits (span-count refusals of the linear fit and TSQR entries, a dylib-only
failure: the Mojo-only mojo_api smoke over the same resolver passed); they are parked here, out of the library's
closure, until a build with them wired back (one import and one branch in `member_route_host`) shows whether they
were the cause. A family lane wires its own row when its schema, admission and C smoke case land.

Slots: every row fills exactly the slots its member reads (the member file's docstring) as its precedent does.
"""
from core.device_route import DeviceRoute, DEVICE_CPU
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import MemberPlan, MemberRef
from core.member_families import (
    MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_LINEAR_SVM, MEMBER_FAMILY_NAIVE_BAYES,
    MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS, MEMBER_FAMILY_TREE,
    MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_MIXTURE, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT,
)
from x_prep.transport_host import x_prep_transport_host_v1
from x_prep.transport_abi import XP_OP_COUNT
from ensemble.mojolearn_rf_host_run import rf_host_forest_entry_native
from core.forest_fit_request import XF_OP_COUNT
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


def member_route_host_more(family: Int, mode: Int) raises -> MemberPlan:
    """The host plan of one of the twelve parked families (`mode` this binary's numeric mode)."""
    var route = DeviceRoute(DEVICE_CPU)
    route.mode = mode
    route.vendor = 0
    route.flags = 0
    var plan = MemberPlan()
    plan.family = family
    if False:
        pass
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
