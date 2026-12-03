# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the LEAF families (every family but the META ones:
Ensemble, Search, Pipeline), lane mf-meta3, 2026-11-23.

`bindings/member_boundary_door.mojo` dispatches a leaf family here; a META
family's boundary admits, packs and imports its NESTED members here. The call
graph is a tree (member_admit -> a meta's admit -> member_leaf_admit), never
a cycle: AGENTS.md part 6, "no mutual recursion across admission helpers". A
class whose mark names a META family is not a leaf member (`published`
False): a meta of metas keeps its doors.

SERIAL BY NATURE: one member's admission.
"""
from std.python import PythonObject
from bindings.member_owner_unpack import MemberOwner, member_mark, member_labels_hold, member_labels_take
from bindings.py_balanced import py_setitem, py_get
from bindings.classical_attributes_door import classical_connect_numpy
from core.member_abi import MemberPlan, member_resolve_family
from core.member_families import (
    MEMBER_FAMILY_LINEAR,
    MEMBER_FAMILY_LOGISTIC,
    MEMBER_FAMILY_XLINEAR,
    MEMBER_FAMILY_SGD,
    MEMBER_FAMILY_CD,
    MEMBER_FAMILY_LINEAR_SVM,
    MEMBER_FAMILY_KERNEL_SVM,
    MEMBER_FAMILY_KERNEL_RIDGE,
    MEMBER_FAMILY_KERNEL_APPROX,
    MEMBER_FAMILY_NAIVE_BAYES,
    MEMBER_FAMILY_DISCRIMINANT,
    MEMBER_FAMILY_NEIGHBORS,
    MEMBER_FAMILY_XNEIGHBORS,
    MEMBER_FAMILY_TREE,
    MEMBER_FAMILY_FOREST,
    MEMBER_FAMILY_EXTRA_TREES,
    MEMBER_FAMILY_GBDT,
    MEMBER_FAMILY_DART,
    MEMBER_FAMILY_ISOLATION_FOREST,
    MEMBER_FAMILY_MLP,
    MEMBER_FAMILY_SEQUENCE,
    MEMBER_FAMILY_CNN,
    MEMBER_FAMILY_PLS,
    MEMBER_FAMILY_GP,
    MEMBER_FAMILY_KMEANS,
    MEMBER_FAMILY_XCLUSTER,
    MEMBER_FAMILY_MIXTURE,
    MEMBER_FAMILY_DENSITY,
    MEMBER_FAMILY_HDBSCAN,
    MEMBER_FAMILY_HIERARCHY,
    MEMBER_FAMILY_SPECTRAL,
    MEMBER_FAMILY_DECOMPOSITION,
    MEMBER_FAMILY_XDECOMP,
    MEMBER_FAMILY_MANIFOLD,
    MEMBER_FAMILY_SCALER,
    MEMBER_FAMILY_PREP,
    MEMBER_FAMILY_SELECT,
    MEMBER_FAMILY_FORECAST,
    MEMBER_FAMILY_CHOLESKY,
    MEMBER_FAMILY_TSNE,
    MEMBER_FAMILY_FORECAST_SEQ,
)
from providers.python.member_linear_boundary_door import linear_member_admit, linear_member_pack, linear_member_state
from providers.python.member_logistic_boundary_door import logistic_member_admit, logistic_member_pack, logistic_member_state
from providers.python.member_xlinear_boundary_door import xlinear_member_admit, xlinear_member_pack, xlinear_member_state
from providers.python.member_sgd_boundary_door import sgd_member_admit, sgd_member_pack, sgd_member_state
from providers.python.member_cd_boundary_door import cd_member_admit, cd_member_pack, cd_member_state
from providers.python.member_linear_svm_boundary_door import linear_svm_member_admit, linear_svm_member_pack, linear_svm_member_state
from providers.python.member_kernel_svm_boundary_door import kernel_svm_member_admit, kernel_svm_member_pack, kernel_svm_member_state
from providers.python.member_kernel_ridge_boundary_door import kernel_ridge_member_admit, kernel_ridge_member_pack, kernel_ridge_member_state
from providers.python.member_kernel_approx_boundary_door import kernel_approx_member_admit, kernel_approx_member_pack, kernel_approx_member_state
from providers.python.member_naive_bayes_boundary_door import naive_bayes_member_admit, naive_bayes_member_pack, naive_bayes_member_state
from providers.python.member_discriminant_boundary_door import discriminant_member_admit, discriminant_member_pack, discriminant_member_state
from providers.python.member_neighbors_boundary_door import neighbors_member_admit, neighbors_member_pack, neighbors_member_state
from providers.python.member_xneighbors_boundary_door import xneighbors_member_admit, xneighbors_member_pack, xneighbors_member_state
from providers.python.member_tree_boundary_door import tree_member_admit, tree_member_pack, tree_member_state
from providers.python.member_forest_boundary_door import forest_member_admit, forest_member_pack, forest_member_state
from providers.python.member_extra_trees_boundary_door import extra_trees_member_admit, extra_trees_member_pack, extra_trees_member_state
from providers.python.member_gbdt_boundary_door import gbdt_member_admit, gbdt_member_pack, gbdt_member_state
from providers.python.member_dart_boundary_door import dart_member_admit, dart_member_pack, dart_member_state
from providers.python.member_isolation_forest_boundary_door import isolation_forest_member_admit, isolation_forest_member_pack, isolation_forest_member_state
from providers.python.member_mlp_boundary_door import mlp_member_admit, mlp_member_pack, mlp_member_state
from providers.python.member_sequence_boundary_door import sequence_member_admit, sequence_member_pack, sequence_member_state
from providers.python.member_cnn_boundary_door import cnn_member_admit, cnn_member_pack, cnn_member_state
from providers.python.member_pls_boundary_door import pls_member_admit, pls_member_pack, pls_member_state
from providers.python.member_gp_boundary_door import gp_member_admit, gp_member_pack, gp_member_state
from providers.python.member_kmeans_boundary_door import kmeans_member_admit, kmeans_member_pack, kmeans_member_state
from providers.python.member_xcluster_boundary_door import xcluster_member_admit, xcluster_member_pack, xcluster_member_state
from providers.python.member_mixture_boundary_door import mixture_member_admit, mixture_member_pack, mixture_member_state
from providers.python.member_density_boundary_door import density_member_admit, density_member_pack, density_member_state
from providers.python.member_hdbscan_boundary_door import hdbscan_member_admit, hdbscan_member_pack, hdbscan_member_state
from providers.python.member_hierarchy_boundary_door import hierarchy_member_admit, hierarchy_member_pack, hierarchy_member_state
from providers.python.member_spectral_boundary_door import spectral_member_admit, spectral_member_pack, spectral_member_state
from providers.python.member_decomposition_boundary_door import decomposition_member_admit, decomposition_member_pack, decomposition_member_state
from providers.python.member_xdecomp_boundary_door import xdecomp_member_admit, xdecomp_member_pack, xdecomp_member_state
from providers.python.member_manifold_boundary_door import manifold_member_admit, manifold_member_pack, manifold_member_state
from providers.python.member_scaler_boundary_door import scaler_member_admit, scaler_member_pack, scaler_member_state
from providers.python.member_prep_boundary_door import prep_member_admit, prep_member_pack, prep_member_state
from providers.python.member_select_boundary_door import select_member_admit, select_member_pack, select_member_state
from providers.python.member_forecast_boundary_door import forecast_member_admit, forecast_member_pack, forecast_member_state
from providers.python.member_cholesky_boundary_door import cholesky_member_admit, cholesky_member_pack, cholesky_member_state
from providers.python.member_tsne_boundary_door import tsne_member_admit, tsne_member_pack, tsne_member_state
from providers.python.member_forecast_seq_boundary_door import forecast_seq_member_admit, forecast_seq_member_pack, forecast_seq_member_state


def member_leaf_fill(model: PythonObject, fields: PythonObject, family: Int, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """The leaf family's admit (route, parameter words, pins); False: not a
    leaf family, or the family keeps the estimator's own doors."""
    if family == MEMBER_FAMILY_LINEAR:
        return linear_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_LOGISTIC:
        return logistic_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_XLINEAR:
        return xlinear_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_SGD:
        return sgd_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_CD:
        return cd_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_LINEAR_SVM:
        return linear_svm_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_KERNEL_SVM:
        return kernel_svm_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_KERNEL_RIDGE:
        return kernel_ridge_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_KERNEL_APPROX:
        return kernel_approx_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_NAIVE_BAYES:
        return naive_bayes_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_DISCRIMINANT:
        return discriminant_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_NEIGHBORS:
        return neighbors_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_XNEIGHBORS:
        return xneighbors_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_TREE:
        return tree_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_FOREST:
        return forest_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_EXTRA_TREES:
        return extra_trees_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_GBDT:
        return gbdt_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_DART:
        return dart_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_ISOLATION_FOREST:
        return isolation_forest_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_MLP:
        return mlp_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_SEQUENCE:
        return sequence_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_CNN:
        return cnn_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_PLS:
        return pls_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_GP:
        return gp_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_KMEANS:
        return kmeans_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_XCLUSTER:
        return xcluster_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_MIXTURE:
        return mixture_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_DENSITY:
        return density_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_HDBSCAN:
        return hdbscan_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_HIERARCHY:
        return hierarchy_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_SPECTRAL:
        return spectral_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_DECOMPOSITION:
        return decomposition_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_XDECOMP:
        return xdecomp_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_MANIFOLD:
        return manifold_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_SCALER:
        return scaler_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_PREP:
        return prep_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_SELECT:
        return select_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_FORECAST:
        return forecast_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_CHOLESKY:
        return cholesky_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_TSNE:
        return tsne_member_admit(model, fields, kind, context, b, owner)
    elif family == MEMBER_FAMILY_FORECAST_SEQ:
        return forecast_seq_member_admit(model, fields, kind, context, b, owner)
    return False


def member_leaf_admit(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject) raises -> MemberOwner:
    """`member_admit` (bindings/member_boundary_door.mojo) for a LEAF member:
    an owner with `published` False for an unmarked class or a META mark."""
    return member_leaf_admit_labeled(model, fields, plan, context, b, PythonObject(None))


def _member_context_connect(member_context: PythonObject) raises:
    """LANE w3f5-b: connect loaded NumPy's native types in the member's OWN
    owner context (its plan's `context`) before its leaf admission reads an
    ndarray parameter there (GaussianNB's `priors`, a class_weight array).
    A context no public call of that estimator connected yet (a cold process,
    or the context copy python/mojolearn/_native_msel_more.py `owner_for`
    takes at import) refused every ndarray in the shared admission
    ("Sequential requires native input types"), which a search or cv tool
    then raised as the candidate's words. RFE's door made the same
    connection for its member (providers/python/member_rfe_boundary_door.mojo
    `rfe_member_context_connect`). Connected: one dict probe per admission."""
    if member_context is None:
        return
    if py_get(member_context, "native_value_types") is None or py_get(member_context, "modules") is None:
        return
    classical_connect_numpy(member_context)


def member_leaf_admit_labeled(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject, labels: PythonObject) raises -> MemberOwner:
    """`member_leaf_admit` for a FIT caller that holds the labels of its codes (`owner.labels`, as
    `member_admit_labeled` sets them; None: none known; an empty list: the caller encodes after the
    admission and completes the plan itself: lane mf-meta5b, RFE's door)."""
    var owner = MemberOwner()
    owner.labels = labels
    var mark = member_mark(plan, b)
    if mark.family < 0:
        return owner^
    owner.plan.family = mark.family
    owner.plan.kind = mark.kind
    _member_context_connect(context)
    if not member_leaf_fill(model, fields, mark.family, mark.kind, context, b, owner):
        return owner^
    owner.plan.member = member_resolve_family(owner.plan.family, owner.plan.route)
    owner.published = True
    return owner^


def member_leaf_admit_serving(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject, needs: Int) -> MemberOwner:
    """`member_admit_serving` for a LEAF member: never raises; not served
    (`published` False) when the family lacks a bit of `needs` or refuses."""
    return member_leaf_admit_serving_labeled(model, fields, plan, context, b, needs, PythonObject(None))


def member_leaf_admit_serving_labeled(model: PythonObject, fields: PythonObject, plan: PythonObject,
    context: PythonObject, b: PythonObject, needs: Int, labels: PythonObject) -> MemberOwner:
    """`member_leaf_admit_serving` with the caller's labels (`member_leaf_admit_labeled`)."""
    try:
        var owner = member_leaf_admit_labeled(model, fields, plan, context, b, labels)
        if owner.published and not owner.plan.member.has(needs):
            owner.published = False
        return owner^
    except:
        return MemberOwner()


def member_leaf_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK of a LEAF member state (`member_pack`)."""
    if plan.family == MEMBER_FAMILY_LINEAR:
        linear_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_LOGISTIC:
        logistic_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_XLINEAR:
        xlinear_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_SGD:
        sgd_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_CD:
        cd_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_LINEAR_SVM:
        linear_svm_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_KERNEL_SVM:
        kernel_svm_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_KERNEL_RIDGE:
        kernel_ridge_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_KERNEL_APPROX:
        kernel_approx_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_NAIVE_BAYES:
        naive_bayes_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_DISCRIMINANT:
        discriminant_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_NEIGHBORS:
        neighbors_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_XNEIGHBORS:
        xneighbors_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_TREE:
        tree_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_FOREST:
        forest_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_EXTRA_TREES:
        extra_trees_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_GBDT:
        gbdt_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_DART:
        dart_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_ISOLATION_FOREST:
        isolation_forest_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_MLP:
        mlp_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_SEQUENCE:
        sequence_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_CNN:
        cnn_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_PLS:
        pls_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_GP:
        gp_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_KMEANS:
        kmeans_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_XCLUSTER:
        xcluster_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_MIXTURE:
        mixture_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_DENSITY:
        density_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_HDBSCAN:
        hdbscan_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_HIERARCHY:
        hierarchy_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_SPECTRAL:
        spectral_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_DECOMPOSITION:
        decomposition_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_XDECOMP:
        xdecomp_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_MANIFOLD:
        manifold_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_SCALER:
        scaler_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_PREP:
        prep_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_SELECT:
        select_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_FORECAST:
        forecast_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_CHOLESKY:
        cholesky_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_TSNE:
        tsne_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_FORECAST_SEQ:
        forecast_seq_member_pack(model, fields, context, b, plan, state)
        return
    raise Error("RuntimeError: mojolearn: unknown member family number " + String(plan.family))


def member_leaf_pack_labeled(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int, labels: PythonObject) raises:
    """`member_pack_labeled` of a LEAF classifier member."""
    # LANE w3-fix-6: the pack reads the labels array in the member's OWN
    # context (providers/python/member_neighbors_boundary_door.mojo
    # `neighbors_member_pack`: `admit_c_view(labels, "classes", context)`), so
    # it is connected as the admission connects it (`_member_context_connect`).
    # A cold context (no public call of that class yet) refused the labels in
    # the Sequential admission's words at a search's refit PACK: every refit
    # search over a KNeighborsClassifier in a fresh process (test_mf_rows8d
    # seed_as_given, the multi-output StratifiedShuffleSplit row). Once per pack.
    # LANE w3f7-c: that refusal was the labels' TYPE (ClassLabels, a list
    # subclass), fixed in `neighbors_member_pack` (classifier_label_list); the
    # connection stays for the decoded label array the pack views there.
    _member_context_connect(context)
    member_labels_hold(fields, labels)
    member_leaf_pack(model, fields, context, b, plan, state)
    var left = member_labels_take(fields, b)
    if left is not None:
        py_setitem(fields, PythonObject("classes_"), left)


def member_leaf_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK of a fitted LEAF member (`member_state`)."""
    if plan.family == MEMBER_FAMILY_LINEAR:
        return linear_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_LOGISTIC:
        return logistic_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_XLINEAR:
        return xlinear_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_SGD:
        return sgd_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_CD:
        return cd_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_LINEAR_SVM:
        return linear_svm_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_KERNEL_SVM:
        return kernel_svm_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_KERNEL_RIDGE:
        return kernel_ridge_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_KERNEL_APPROX:
        return kernel_approx_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_NAIVE_BAYES:
        return naive_bayes_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_DISCRIMINANT:
        return discriminant_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_NEIGHBORS:
        return neighbors_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_XNEIGHBORS:
        return xneighbors_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_TREE:
        return tree_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_FOREST:
        return forest_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_EXTRA_TREES:
        return extra_trees_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_GBDT:
        return gbdt_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_DART:
        return dart_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_ISOLATION_FOREST:
        return isolation_forest_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_MLP:
        return mlp_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_SEQUENCE:
        return sequence_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_CNN:
        return cnn_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_PLS:
        return pls_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_GP:
        return gp_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_KMEANS:
        return kmeans_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_XCLUSTER:
        return xcluster_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_MIXTURE:
        return mixture_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_DENSITY:
        return density_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_HDBSCAN:
        return hdbscan_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_HIERARCHY:
        return hierarchy_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_SPECTRAL:
        return spectral_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_DECOMPOSITION:
        return decomposition_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_XDECOMP:
        return xdecomp_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_MANIFOLD:
        return manifold_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_SCALER:
        return scaler_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_PREP:
        return prep_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_SELECT:
        return select_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_FORECAST:
        return forecast_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_CHOLESKY:
        return cholesky_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_TSNE:
        return tsne_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_FORECAST_SEQ:
        return forecast_seq_member_state(model, fields, context, b, plan)
    raise Error("RuntimeError: mojolearn: unknown member family number " + String(plan.family))
