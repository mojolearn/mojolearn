# SPDX-License-Identifier: Apache-2.0
"""AgglomerativeClustering's settings validation (`_validate_params`) and
the FAST-on-Apple MST switch read, moved unchanged out of
bindings/cfb_agglo_door.mojo (lane typed-core-L4 wave 4d) so the hierarchy
member boundary (providers/python/member_hierarchy_boundary_door.mojo) and
the door share them without an import cycle (the door now imports that
boundary's public adapter)."""
from std.os import getenv
from std.python import PythonObject
from bindings.agglo_native_boundary_door import agglo_scalar_repr, agglo_hash_admitted
from bindings.decomp_scalar_compare_unpack import decomp_equal_admitted
from bindings.family_common_unpack import family_repr, family_str, family_is_str
from bindings.native_loaded_module_door import native_loaded_module
from core.agglo_native_state import AggloOptions, agglo_metric_code, agglo_linkage_code
from cluster.cfb_agglo_run import (
    AGGLO_METRIC_UNKNOWN, agglo_linkage_refusal, agglo_check_connectivity, agglo_metric_refusal,
    agglo_ward_accepts, agglo_ward_refusal, agglo_check_cluster_choice, agglo_check_threshold_tree,
    agglo_full_tree_mode,
)
from providers.python.hierarchy_settings_pyapi_unpack import AggloSettings


def _truth(value: PythonObject) raises -> Bool:
    """Truth conversion of the already admitted exact public scalar."""
    return Bool(py=value)


def _eq(a: PythonObject, b: PythonObject) raises -> Bool:
    """`a == b` as a truth value."""
    return decomp_equal_admitted(a, b)


def _agglo_validate(settings: AggloSettings, context: PythonObject) raises -> AggloOptions:
    """`AgglomerativeClustering._validate_params`: the normalized
    connectivity and compute_distances go to `_connectivity` and
    `_compute_distances`."""
    var n_clusters = settings.n_clusters
    var metric = settings.metric
    var connectivity = settings.connectivity
    var linkage = settings.linkage
    var c = settings.c
    var memory = settings.memory
    var compute_full_tree = settings.compute_full_tree
    var distance_threshold = settings.distance_threshold
    agglo_hash_admitted(linkage)
    var linkage_code = agglo_linkage_code(String(linkage)) if family_is_str(linkage) else -1
    if linkage_code < 0:
        raise agglo_linkage_refusal(agglo_scalar_repr(linkage, context))
    if connectivity is None:
        # scikit-learn's spelling of "no connectivity constraint": the full
        # dense graph, cuML's 'pairwise'.
        connectivity = PythonObject("pairwise")
    if family_is_str(connectivity):
        agglo_check_connectivity(String(connectivity))
    agglo_hash_admitted(metric)
    var metric_code = agglo_metric_code(String(metric)) if family_is_str(metric) else AGGLO_METRIC_UNKNOWN
    if metric_code == AGGLO_METRIC_UNKNOWN:
        raise agglo_metric_refusal(agglo_scalar_repr(metric, context))
    if not agglo_ward_accepts(linkage_code, metric_code):
        raise agglo_ward_refusal(family_str(metric))
    if not _eq(c, PythonObject(15)):
        raise Error("NotImplementedError: mojolearn AgglomerativeClustering: c=" + agglo_scalar_repr(c, context) + " is refused. It "
                    + "tunes k = log(n) + c for the k-NN graph, cuML forwards it "
                    + "only when connectivity='knn' (linkage.cu:40, "
                    + "'use_knn ? c : 0'), and that arm is refused by name here, "
                    + "so any value you pass would reach nothing")
    if memory is not None:
        raise Error("NotImplementedError: mojolearn AgglomerativeClustering: memory is refused; it is "
                    + "scikit-learn's joblib cache for a host tree build and there "
                    + "is no host tree here")
    if not (_eq(compute_full_tree, PythonObject("auto")) or _eq(compute_full_tree, PythonObject(True)) or _eq(compute_full_tree, PythonObject(False))):
        raise Error("compute_full_tree must be 'auto', True or False, got " + agglo_scalar_repr(compute_full_tree, context))
    var has_threshold = distance_threshold is not None
    agglo_check_cluster_choice(n_clusters is not None, has_threshold)
    # compute_full_tree's truth is read only where the pre-split door read it:
    # with a threshold set, and for a non-'auto' tree mode.
    if has_threshold:
        agglo_check_threshold_tree(True, _truth(compute_full_tree))
    var distances = _truth(settings.compute_distances)
    var auto_tree = family_is_str(compute_full_tree) and String(compute_full_tree) == "auto"
    var tree_mode = agglo_full_tree_mode(auto_tree, False if auto_tree else _truth(compute_full_tree))
    return AggloOptions(linkage_code, metric_code, not family_is_str(connectivity),
        distance_threshold is not None, distances, False, tree_mode)


def _fast_mst(n_cols: Int) raises -> Bool:
    """`_backend.requested_mode() == "fast" and sys.platform == "darwin" and
    n_cols <= 64`: FAST on Apple builds the Euclidean MST from Boruvka rounds
    without the dense graph."""
    var mode = String(getenv("MOJOLEARN_NUMERIC_MODE", "identical").strip()).lower()
    if mode != "fast" and mode != "identical":
        raise Error("ImportError: mojolearn: MOJOLEARN_NUMERIC_MODE=" + family_repr(PythonObject(mode))
                    + "; it must be 'fast', or 'identical' (the default)")
    return mode == "fast" and String(py=native_loaded_module("sys").platform) == "darwin" and n_cols <= 64
