# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE k-NEIGHBORS MODEL FILE READER (lane split-seams-b, 2026-12-08): core/native_archive_reader.mojo
`native_archive_knn_plan`, moved here unchanged so that the shared archive reader imports none of the neighbors
family (its metric tables: neighbors/neighbors_knn_run.mojo `knn_metric_code` / `knn_rbc_metric_code`). Its caller is
the cluster unit's core/archive_member_neighbors.mojo. Family code. Once per load."""
from std.math import isfinite
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import (
    NativeArchivePlan, ArchiveClass, archive_count, archive_f64, archive_i64, archive_text_points, archive_text,
    archive_lower, archive_shape_saved, archive_dims, archive_ancestry, archive_mode, _archive_words_i64,
    archive_member, archive_rank, archive_has,
)
from core.host_finite_scan import host_finite_status
from neighbors.neighbors_knn_run import knn_metric_code, knn_rbc_metric_code


def native_archive_knn_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int, kind: Int,
                            ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """The k-neighbors loaders (the old `host_archive_neighbors`, in its order;
    kind 0 nearest, 1 classifier, 2 regressor): meta (6) and p, the
    algorithm, the metric and p for that search, the weights, a nonempty
    index of the saved shape and finite, the saving class, the mode, the
    targets, and a classifier's class counts, which must name its class table.
    blocks: index, y_cols (-1 for kind 0), then (kind 1) the class table;
    ints: the six meta words, then (kind 1) the per-output class counts;
    reals: p, then (kind 0) the radius."""
    var plan = NativeArchivePlan()
    var meta = archive_count(members, "meta", "<i8", 6, True)
    var parameter = archive_count(members, "p", "<f8", 1, True)
    var p = archive_f64(members[parameter], 0)
    var nf = archive_i64(members[meta], 0)
    var n = archive_i64(members[meta], 1)
    var metric = archive_text_points(members, "metric", numpy, print_mode)
    var algorithm = archive_text(members, "algorithm", numpy, print_mode)
    var rbc = algorithm == "rbc"
    # round r27c: a model fitted with a tree word loads (the member builds the tree at its first search; a metric that
    # tree does not search is refused by its completing import, cluster/neighbors_member.mojo `_search_admit`)
    if (algorithm != "auto" and algorithm != "brute" and algorithm != "rbc" and algorithm != "kd_tree"
            and algorithm != "ball_tree"):
        raise Error("saved neighbors require brute, auto, kd_tree, ball_tree or rbc search")
    if rbc and (kind == 1 or kind == 2):
        raise Error("saved neighbor classifiers and regressors have no rbc search")
    if archive_has(members, "leaf_size"):
        var leaf = archive_i64(members[archive_count(members, "leaf_size", "<i8", 1)], 0)
        if leaf < 1 or leaf > 2147483647:
            raise Error("saved neighbors leaf_size must be at least 1")
    # `host_archive_neighbor_metric`, moved: the typed tables of neighbors/neighbors_knn_run.mojo.
    var key = archive_lower(metric)
    var code = knn_rbc_metric_code(key) if rbc else knn_metric_code(key)
    if code < 0 and (key == "seuclidean" or key == "mahalanobis") and archive_has(members, "metric_params"):
        code = 1  # lane w709: the euclidean search over rows metric_params' map moves
    if code < 0:
        raise Error("saved neighbor metric is unsupported by its search algorithm")
    if code == 9:
        if not isfinite(p) or (p < 1.0 if rbc else p < 1.1754943508222875e-38):
            raise Error("saved Minkowski p is outside the supported search algorithm range")
    elif p != 2.0:
        raise Error("saved p is read only by the Minkowski metric")
    if kind == 1 or kind == 2:
        var weights = archive_text(members, "weights", numpy, print_mode)
        if weights != "uniform" and weights != "distance":
            raise Error("saved neighbor weights must be uniform or distance")
        if weights == "distance" and key == "inner_product":
            raise Error("distance weights require a distance rather than inner product similarity")
    if n < 1 or nf < 1:
        raise Error("saved neighbor index must be nonempty")
    var index = archive_shape_saved(members, "index", "<f4", archive_dims(n, nf))
    # Lane a8b-device-x-neighbors-rest: tested once at load, as a fit tests it (one parallel SIMD scan of
    # the member's words: core/host_finite_scan.mojo); a query's resident prepare does not test it again.
    if host_finite_status(members[index].layout.payload.address, members[index].layout.count) != 0:
        raise Error("saved neighbor index contains NaN or infinity")
    archive_ancestry(members, ancestry, numpy, print_mode)
    plan.flags = archive_mode(members, numpy, print_mode)
    plan.ints = _archive_words_i64(members[meta])
    plan.reals = [p]
    plan.blocks = [index, -1]
    if kind == 0:
        # w520-s2: NearestNeighbors' radius (radius_neighbors' default), reals[1]
        var saved_radius = archive_count(members, "radius", "<f8", 1)
        var r = archive_f64(members[saved_radius], 0)
        if not isfinite(r) or not (r > 0.0):
            raise Error("saved NearestNeighbors radius must be positive and finite")
        plan.reals.append(r)
        return plan^
    var outputs = plan.ints[5]
    if outputs < 1:
        raise Error("saved neighbor targets must have at least one output")
    plan.blocks[1] = archive_shape_saved(members, "y_cols", "<i4" if kind == 1 else "<f4", archive_dims(outputs, n))
    if kind == 2:
        return plan^
    # the targets are class codes 0 .. count-1 of their output (the completing import refuses any other code, over the
    # host's cores: cluster/neighbors_member.mojo `_present_codes`), the classes each output's table in turn
    var counts = archive_count(members, "class_counts", "<i8", outputs, True)
    var classes = archive_member(members, "classes")
    if archive_rank(members[classes]) != 1:
        raise Error("saved neighbor classes must be a one-dimensional vector")
    plan.blocks.append(classes)
    var left = members[classes].layout.count
    for output in range(outputs):  # driver-loop: saved classifier output columns
        var count = archive_i64(members[counts], output)
        if count < 1 or count > left:  # each count against what is left, so no sum wraps
            raise Error("neighbor class_counts does not match saved classes")
        plan.ints.append(count)
        left -= count
    if left != 0:
        raise Error("neighbor class_counts does not consume saved classes")
    return plan^
