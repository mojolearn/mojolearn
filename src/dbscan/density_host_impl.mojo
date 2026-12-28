# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed host work of the KernelDensity, DBSCAN and labeled-reference entries
of the CPU column (`bindings/_mojolearn_density_host.mojo`,
`dbscan/dbscan_native_host.mojo`, `kde/kde_native_host.mojo`).

Moved whole out of `glm/estimators_host_impl.mojo` by lane binding-split-2
(2026-11-28): these entries left the estimators host binding (release family
linear) for the density binding (release family cluster). The bodies below are
that file's, character for character (`kde_score_samples_host_run`,
`labeled_reference_predict_host_run`, `dbscan_fit_host_run`), so the bits are
unchanged.
"""
from core.hostptr import f32_ptr, i32_ptr, read_f32
from std.memory import unsafe_memcpy  # lane w749b
from core.hostptr import read_i32  # lane w749b: the given neighbourhoods' CSR words
from dbscan.host.dbscan_oracle import host_dbscan_fit_given  # lane w749b
from core.device_fold import host_sum_f32_fixed
from core.host_predict_threads import host_predict_task_count_work
from dbscan.labeled_reference_host_predict import (
    host_labeled_reference_predict,
    labeled_reference_threshold,
    labeled_reference_validate,
)
from dbscan.host.dbscan_oracle import host_dbscan_fit
from kde.host.kde_oracle import oracle_score_samples_into
from kde.impl.neighbors.kernel_density import (
    kde_fit_validate,
    kde_validate_data_ptr,
    kernel_from_name,
    metric_from_name,
)
from kde.kde_power_words import kde_metric_power

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]




def kde_score_samples_host_run(
    tp: _F32P, qp: _F32P, op: _F32P, weights: List[Float32], has_weights: Bool,
    n_train: Int, n_query: Int, n_features: Int, bandwidth: Float32,
    kname: String, mname: String, want_total: Bool,
) raises -> Float64:
    """`kde_score_samples`' checks and scoring; returns the scores'
    `host_sum_f32_fixed` as binary64 when `want_total`, else 0."""
    # The GPU entry's checks, in its order, so a bad call raises the
    # same error before anything is read or written.
    var k = kernel_from_name(kname)
    var m = metric_from_name(mname)
    kde_fit_validate(n_train, n_features, bandwidth, k, m, weights, has_weights)
    if n_query <= 0:
        raise Error("kde: X must have at least one row (n_query)")
    kde_validate_data_ptr(tp, n_train, n_features, m, "train")
    kde_validate_data_ptr(qp, n_query, n_features, m, "query")
    # THE ONE CALL THAT COMPUTES ANYTHING. metric_arg is Minkowski's p: the
    # metric name's (kde/kde_power_words.mojo), else 2.0, as the GPU entry's.
    # DEVIATION 2920: read in place and scored straight into `out`, the
    # query rows split across the host thread policy; the per-row
    # arithmetic is `oracle_score_samples`'s, which the checks keep.
    oracle_score_samples_into(
        tp, qp, weights, has_weights, n_train, n_query, n_features,
        bandwidth, k, m, op, host_predict_task_count_work(n_query, n_query * n_train * (2 * n_features + 32)), kde_metric_power(mname, Float32(2.0)),
    )
    if want_total:
        var scores = List[Float32](capacity=n_query)
        for i in range(n_query):
            scores.append(op[unsafe_offset=i])
        return Float64(host_sum_f32_fixed(scores, n_query))
    return 0.0


def labeled_reference_predict_host_run(
    refs_address: Int, keys_address: Int, labels_address: Int,
    queries_address: Int, olp: _I32P, orp: _I32P,
    n_refs: Int, n_queries: Int, n_features: Int, metric: Int,
    eps: Float64, has_thresh: Bool,
) raises:
    """`labeled_reference_predict` on the host: labels and reference
    indices written."""
    labeled_reference_validate(n_refs, n_queries, n_features, metric)
    var refs = read_f32(refs_address, n_refs * n_features)
    var queries = read_f32(queries_address, n_queries * n_features)
    var kp = i32_ptr(keys_address)
    var lp = i32_ptr(labels_address)
    var keys = List[Int32](capacity=n_refs)
    var ref_labels = List[Int32](capacity=n_refs)
    for i in range(n_refs):
        keys.append(kp[unsafe_offset=i])
        ref_labels.append(lp[unsafe_offset=i])
    var thresh = Float32(0.0)
    if has_thresh:
        thresh = labeled_reference_threshold(metric, eps)
    var out = host_labeled_reference_predict(
        refs, n_refs, keys, ref_labels, queries, n_queries, n_features,
        metric, thresh, has_thresh,
    )
    for i in range(n_queries):
        olp[unsafe_offset=i] = out.labels[i]
        orp[unsafe_offset=i] = out.refs[i]


def dbscan_fit_host_run(
    x_address: Int, lp: _I32P, wa: Int, core_address: Int,
    nr: Int, nf: Int, eps: Float64, min_samples: Int, max_iter: Int,
    eps_nn_method: Int, metric: Int,
) raises -> Int:
    """`dbscan_fit` on the host: labels (and the core mask when
    `core_address != 0`) written; returns the propagation pass count."""
    if nr < 1 or nf < 1:
        raise Error(
            "dbscan_fit needs n_samples and n_features >= 1: got "
            + String(nr)
            + ", "
            + String(nf)
        )
    var x = read_f32(x_address, nr * nf)
    var weights = List[Float32]()
    if wa != 0:
        weights = read_f32(wa, nr)
    var fit = host_dbscan_fit(
        x, nr, nf, eps, min_samples, max_iter, eps_nn_method, metric,
        weights, wa != 0,
    )
    for i in range(nr):
        lp[unsafe_offset=i] = fit.labels[i]
    if core_address != 0:
        var cp = MutPointer[UInt8, MutUntrackedOrigin](
            unsafe_from_address=core_address
        )
        for i in range(nr):
            cp.unsafe_store(i, fit.core[i])
    return fit.passes


def dbscan_fit_given_host_run(
    starts_address: Int, cols_address: Int, lp: _I32P, wa: Int, core_address: Int, nr: Int, edges: Int,
    min_samples: Int, max_iter: Int,
) raises -> Int:
    """DBSCAN_FIT_GIVEN on the host (lane w749b; dbscan/host/dbscan_oracle.mojo `host_dbscan_fit_given`): the CSR of
    the eps-neighbourhoods at `starts_address` (nr + 1 int32) and `cols_address` (`edges` int32), the weights at
    `wa` (0: none); labels (and the core mask when `core_address != 0`) written, each in one copy; returns the
    propagation pass count."""
    if nr < 1 or edges < 0:
        raise Error("dbscan_fit needs n_samples >= 1 and a neighbour count >= 0: got " + String(nr) + ", "
            + String(edges))
    var starts = read_i32(starts_address, nr + 1)
    var cols = read_i32(cols_address, edges)
    var weights = List[Float32]()
    if wa != 0:
        weights = read_f32(wa, nr)
    var fit = host_dbscan_fit_given(starts, cols, nr, min_samples, max_iter, weights, wa != 0)
    unsafe_memcpy(dest=lp, src=fit.labels.unsafe_ptr(), count=nr)
    if core_address != 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=core_address),
                      src=fit.core.unsafe_ptr(), count=nr)
    return fit.passes


