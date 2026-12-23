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
    archive_exact, archive_rank, archive_has,
)
from core.host_finite_scan import host_finite_status
from core.host_archive_impl import host_archive_unique_i32
from core.native_archive_fields import native_archive_field_index  # lane audit-roundtrip: the class-codes mark
from neighbors.neighbors_knn_run import knn_metric_code, knn_rbc_metric_code


def native_archive_knn_plan(members: List[NativeArchiveDecoded], numpy: Bool, print_mode: Int, kind: Int,
                            ancestry: ArchiveClass) raises -> NativeArchivePlan:
    """The k-neighbors loaders (the old `host_archive_neighbors`, in its order;
    kind 0 nearest, 1 classifier, 2 regressor): meta (6) and p, the
    algorithm, the metric and p for that search, the weights, a nonempty
    index of the saved shape and finite, the saving class, the mode, the
    targets, and a classifier's per-output sorted distinct labels.
    blocks: index, y_cols (-1 for kind 0); ints: the six meta words, then
    (kind 1) the per-output class counts and the labels in output order;
    reals: p."""
    var plan = NativeArchivePlan()
    var meta = archive_count(members, "meta", "<i8", 6, True)
    var parameter = archive_count(members, "p", "<f8", 1, True)
    var p = archive_f64(members[parameter], 0)
    var nf = archive_i64(members[meta], 0)
    var n = archive_i64(members[meta], 1)
    var metric = archive_text_points(members, "metric", numpy, print_mode)
    var algorithm = archive_text(members, "algorithm", numpy, print_mode)
    var rbc = algorithm == "rbc"
    if algorithm != "auto" and algorithm != "brute" and algorithm != "rbc":
        raise Error("saved neighbors require brute, auto or rbc search")
    if rbc and (kind == 1 or kind == 2):
        raise Error("saved neighbor classifiers and regressors require brute search")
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
        # w520-s2: NearestNeighbors' radius (radius_neighbors' default), reals[1] when the file holds it (files of
        # before have none: the loaded model keeps the constructor's default)
        if archive_has(members, "radius"):
            var saved_radius = archive_count(members, "radius", "<f8", 1)
            var r = archive_f64(members[saved_radius], 0)
            if not isfinite(r) or not (r > 0.0):
                raise Error("saved NearestNeighbors radius must be positive and finite")
            plan.reals.append(r)
        return plan^
    var outputs = plan.ints[5]
    var y = archive_shape_saved(members, "y_cols", "<i4" if kind == 1 else "<f4", archive_dims(outputs, n))
    plan.blocks[1] = y
    if kind == 2:
        return plan^
    var counts = archive_count(members, "class_counts", "<i8", outputs, True)
    var saved_classes = archive_exact(members, "classes", "<i8")
    if archive_rank(members[saved_classes]) != 1:
        raise Error("saved neighbor classes must be a one-dimensional vector")
    var available = members[saved_classes].layout.count
    # Element (o, j) of y_cols, read where the old loader read it from its C-order copy.
    ref y_layout = members[y].layout
    var row_step = 4 if y_layout.fortran else 4 * n
    var col_step = 4 * outputs if y_layout.fortran else 4
    var labels = List[Int]()
    var off = 0
    # lane audit-roundtrip: a file marked `class_codes` (a fit on class codes, core/archive_member_common.mojo
    # `archive_mark_class_codes`) lists each output's DECLARED codes 0 .. count-1, of which the targets may use a
    # subset (a code the fit was given and no row has): its table must be exactly 0 .. count-1 and every target a code
    # below count. An unmarked file keeps the rule below (the table is the targets' distinct labels). One name scan
    var coded = native_archive_field_index(members, "class_codes") >= 0
    for output in range(outputs):  # driver-loop: saved classifier output columns
        var count = archive_i64(members[counts], output)
        if count < 0 or count > available - off:
            raise Error("neighbor class_counts does not match saved classes")
        var unique = host_archive_unique_i32(y_layout.payload.address + output * row_step, col_step, n)
        if coded:
            if len(unique) > 0 and (Int(unique[0]) < 0 or Int(unique[len(unique) - 1]) >= count):
                raise Error("saved neighbor targets are not class codes below the saved class count")
            for i in range(count):  # driver-loop: the declared class codes
                if archive_i64(members[saved_classes], off + i) != i:
                    raise Error("saved neighbor classes of a class-codes file are not the codes 0 .. count-1")
                labels.append(i)
            plan.ints.append(count)
            off += count
            continue
        if len(unique) != count:
            raise Error("saved neighbor classes do not match distinct labels")
        for i in range(count):  # driver-loop: sorted distinct class label metadata
            var label = Int(unique[i])
            if archive_i64(members[saved_classes], off + i) != label:
                raise Error("saved neighbor classes are not the sorted unique labels")
            labels.append(label)
        plan.ints.append(count)
        off += count
    if off != available:
        raise Error("neighbor class_counts does not consume saved classes")
    for label in labels:  # small-loop(labels): the restored labels after the counts
        plan.ints.append(label)
    return plan^
