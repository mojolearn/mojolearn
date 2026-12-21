# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""k-means hyper-parameters, with cuVS's names and cuVS's defaults.

Reference: `cuvs::cluster::kmeans::params` (`cpp/include/cuvs/cluster/
kmeans.hpp:28-121`, cuVS `94c2819`).

Every default here matches the reference, including the ones that look arbitrary, for the
same reason `gbdt/options/catboost_options.mojo` matches CatBoost's: if a
measurement comes out badly we have to be able to say it is the reference
configuration that is slow and not a different choice of defaults.

Two of these defaults decide which algorithm actually runs and are worth
reading before changing:

- `init = INIT_KMEANS_PLUS_PLUS` together with `oversampling_factor = 2.0`
  selects SCALABLE k-means++ (k-means||), not the classic sequential one.
  `oversampling_factor == 0` is overloaded as an algorithm switch to the
  classic variant (`detail/kmeans.cuh:910-915`). It is not a tuning knob with
  a neutral value; zero means "different algorithm".
- `n_init = 1`, where scikit-learn's default is 10. Seeded restarts are the
  single biggest quality lever in k-means, so an accuracy comparison against
  scikit-learn that leaves both at their defaults is comparing one restart
  against ten and is not a comparison of the implementations.
"""


from checks.numerics import GLOBAL_NUMERIC_MODE as _KP_MODE, NUMERIC_IDENTICAL as _KP_IDENTICAL

#: lane gap-ivf (2026-10-08, plan plan gaps-2026-10-08 (git history) section 6 item 3):
#: the lazy convergence read (`KMEANS_LAZY_SHIFT`, cluster/impl/detail/kmeans.mojo)
#: in IDENTICAL on EVERY column, the device columns (NVIDIA, AMD, Apple) and the
#: host restatement (`cluster/host/kmeans_oracle.mojo::host_fit_main`) together,
#: so the four columns still stop on the same iteration. Honored only by fits
#: whose caller sets `KMeansParams.lazy_shift` (IVF-Flat's coarse quantizer, its
#: k-means|| recluster, IVF-PQ's codebooks), untraced, without the inertia check.
#: The shift is tested every `KMEANS_LAZY_EVERY` iterations and at max_iter: a
#: fit that runs to max_iter is bit for bit the eager fit; one that converged at
#: iteration i now stops at the next multiple of KMEANS_LAZY_EVERY (at most 3
#: more Lloyd steps, which never raise the objective), so IDENTICAL bits move
#: only for fits that converge early, on every column at once.
# TOMBSTONE: MOJOLEARN_KMEANS_LAZY_SHIFT_IDN_OFF (old path beside the IDENTICAL default, the per-iteration read; no A/B
# recorded within four weeks) deleted 2026-11-18 by lane/fx-env-dead; code recoverable at 0c65d61fed.
# Restore: git apply experiments/removed/MOJOLEARN_KMEANS_LAZY_SHIFT_IDN_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IVF_KMEANS_LAZY_SHIFT_OFF (old path, EXP:352 KEPT FAST+Apple default) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at f1d1f0f0b6.
# Restore: git apply experiments/removed/MOJOLEARN_IVF_KMEANS_LAZY_SHIFT_OFF.patch; record in docs/TOMBSTONES.md.
comptime KMEANS_LAZY_SHIFT_IDN = _KP_MODE == _KP_IDENTICAL
#: The lazy read's period, shared by the device loop and the host restatement.
comptime KMEANS_LAZY_EVERY = 4


# `params::InitMethod` (`kmeans.hpp:44-60`). Mojo has no scoped enum, so
# these are the codes, in their declaration order.
comptime INIT_KMEANS_PLUS_PLUS = 0
comptime INIT_RANDOM = 1
comptime INIT_ARRAY = 2


# `cuvs::distance::DistanceType`, only the members this implementation implements.
#
# NOT A DEVIATION. cuVS REFUSES A NON-L2 METRIC TOO (lane/kmeans-cosine-
# capability, 2026-09-18). The paragraph that stood here until then said their
# `kmeans_fit` does not restrict the metric and that "any metric with a
# `pairwise_distance` reaches their unfused arm (`kmeans_common.cuh:450-491`)",
# and concluded "The refusal is ours; do not attribute it to them." The second
# half of that is false, and it was checked at the exact commit this file
# cites (`94c2819`) at the exact lines it cites:
#
#   `kmeans_common.cuh:468`, INSIDE the cited range `:450-491`, is
#       pairwise_distance_kmeans<DataT, IndexT>(
#         handle, datasetView, centroidsView, pairwiseDistanceView, metric);
#
#   and `pairwise_distance_kmeans` (`:292-321`) is a k-means-private wrapper,
#   NOT the generic `cuvs::distance::pairwise_distance`. It has two arms and
#   an else, and the else is `:320`
#       RAFT_FAIL("kmeans requires L2Expanded or L2SqrtExpanded distance,
#                  have %i", metric);
#
# So their unfused arm is reachable by dispatch (`is_fused` is false for
# cosine) and then dead-ends in a runtime failure. cuVS ships no cosine
# k-means. The first half of the old paragraph is still true: their
# `RAFT_EXPECTS` block really does not name the metric. The refusal simply
# lives one level down, in the distance wrapper instead of the validator.
#
# The refusal below therefore MATCHES the reference. What is ours is its
# LOCATION (a validator, so the message names the metric at the call rather
# than aborting mid-fit), not its substance.
#
# AND THE ARM IS NOT MERELY UNWRITTEN, IT IS UNDEFINED BY THE UPDATE STEP.
# Lloyd's algorithm descends only when the update minimizes the same distance
# the assignment uses. The update here and in cuVS is the weighted ARITHMETIC
# MEAN, which minimizes summed SQUARED EUCLIDEAN distance. The minimizer of
# summed cosine distance is the direction of the sum of the UNIT rows
# (spherical k-means), and the two differ whenever the row norms do. Measured
# (`~/mojolearn-evidence/kmeans-cosine/descent_probe.py`, 600 x 8, k=5, row
# norms spread 0.0030 to 304.05): cosine assignment with the mean update
# raised its own objective on 5 of 40 iterations and finished at 325.91 having
# passed through 324.63, where the spherical update fell monotonically to
# 287.59. On the SAME directions with the rows L2-normalized both updates rose
# on 0 of 40 and agreed. Controls in `descent_controls.py`: true L2 Lloyd rose
# on 0 of 40, and a deliberately shrunk update rose on 4 (L2) and 18 (cosine),
# so the probe can return both verdicts.
#
# THE TRAP THIS CLOSES. `fit_predict` reassigns against the FINAL centroids
# (`cluster/impl/kmeans.mojo`), so the returned `labels_` are the argmin to
# the returned centers BY CONSTRUCTION, on every one of those non-descending
# runs. An oracle that checks "every label is the argmin over the returned
# centers" therefore PASSES on all of them, and so does a bitwise identity
# check across all three vendors. Neither one can see this defect. Lifting
# the refusal needs a decision about the UPDATE step, not another column.
comptime METRIC_L2_EXPANDED = 0
comptime METRIC_L2_SQRT_EXPANDED = 1


@fieldwise_init
struct KMeansParams(Copyable, ImplicitlyCopyable, Movable):
    """`cuvs::cluster::kmeans::params`, field for field, default for default.

    `verbosity` is dropped: it selects a rapids_logger level and we have no
    logger. That is the only field of theirs with no counterpart here.
    """

    var metric: Int
    var n_clusters: Int
    var init: Int
    var max_iter: Int
    var tol: Float64
    var seed: UInt64
    var n_init: Int
    var oversampling_factor: Float64
    var batch_samples: Int
    var batch_centroids: Int
    var inertia_check: Bool
    # Not a cuVS field. The caller's request for the lazy convergence read
    # (`KMEANS_LAZY_SHIFT`, cluster/impl/detail/kmeans.mojo): honored in
    # FAST on Apple and FAST on NVIDIA/AMD, and in IDENTICAL on every column
    # (`KMEANS_LAZY_SHIFT_IDN`, lane gap-ivf 2026-10-08). IVF's coarse quantizer and IVF-PQ's codebooks set it; the
    # KMeans estimator leaves it False (its opt-in define was deleted 2026-10-09).
    var lazy_shift: Bool
    # Not a cuVS field (lane fg-ivf B2, `IVF_IDN_RECLUSTER_CAP`): when > 0,
    # the k-means|| recluster (`init_scalable_kmeans_plus_plus`) runs at most
    # this many Lloyd iterations instead of `KMeansParams.default()`'s 300.
    # 0 (the default, every caller but the IVF builds) leaves it uncapped.
    var recluster_max_iter: Int
    # Not a cuVS field (lane w530-t11, store_history): the host address of the member state's core FitHistory
    # (core/member_history.mojo); each restart appends one row per Lloyd iteration [centre shift, restart, its final
    # inertia] after the inertia readback it already makes, the device form's shifts kept on the device until then
    # (lane w530-t11b; cluster/impl/detail/kmeans.mojo, cluster/host/kmeans_oracle.mojo). 0 (the default,
    # and every inner fit: the k-means|| recluster builds its own default params) keeps none.
    var history: Int

    @staticmethod
    def default() -> Self:
        """Their defaults, from the field initializers in `kmeans.hpp:28-121`.

        `inertia_check = False` (`kmeans.hpp:120`) is the one to read twice.
        It gates a WHOLE STEP of the Lloyd iteration, not a diagnostic: with
        it off, their loop never computes the cluster cost and never applies
        the `delta > 1 - tol` ratio test, and the only convergence criterion
        is the centroid shift (`detail/kmeans.cuh:468-492`). Turning it on
        adds a full-length reduction and a second stopping rule, so a fit run
        with it on can stop on a different iteration than the default fit.
        """
        return Self(
            metric=METRIC_L2_EXPANDED,
            n_clusters=8,
            init=INIT_KMEANS_PLUS_PLUS,
            max_iter=300,
            tol=1e-4,
            seed=0,
            n_init=1,
            oversampling_factor=2.0,
            batch_samples=1 << 15,
            batch_centroids=0,
            inertia_check=False,
            lazy_shift=False,
            recluster_max_iter=0,
            history=0,
        )

    def uses_scalable_plus_plus(self) -> Bool:
        """`detail/kmeans.cuh:910-915`. Zero picks classic sequential k-means++.
        """
        return self.init == INIT_KMEANS_PLUS_PLUS and (
            self.oversampling_factor != 0.0
        )

    def needs_row_norms(self) -> Bool:
        """The `rowNorm` gate at `detail/kmeans.cuh:395-399`.

        The expanded metrics need `||x||^2` per row because they compute
        `||x||^2 + ||c||^2 - 2 x.c` from a matrix product rather than a
        difference. That identity is the reason a GEMM can do the work, and
        also the reason the result can come out slightly negative and has to
        be clamped downstream.
        """
        return (
            self.metric == METRIC_L2_EXPANDED
            or self.metric == METRIC_L2_SQRT_EXPANDED
        )

    def validate(self) raises:
        """`RAFT_EXPECTS` block at `detail/kmeans.cuh:825-835`.

        Theirs checks n_clusters, tol and oversampling_factor exactly as
        below. The metric refusal is not in THEIR validator, but they refuse
        the same two-metric set one level down, in `pairwise_distance_kmeans`
        (`kmeans_common.cuh:320`, `RAFT_FAIL`). Only the LOCATION is ours.
        Read the note at the metric codes above before lifting it: the
        blocker is the centroid update, not a missing kernel.
        """
        kmeans_validate_params(self.metric, self.n_clusters, self.tol, self.oversampling_factor)


def kmeans_validate_params(metric: Int, n_clusters: Int, tol: Float64, oversampling_factor: Float64) raises:
    """THE one KMeans parameter check (`KMeansParams.validate` and the host
    fit's `host_validate_params` both call it, so a CPU-only install refuses in
    the words a GPU install does; audit-o1, 2026-12-05: the host kept its own
    copy, held byte-equal by a test reading both files).

    scikit-learn's KMeans takes tol >= 0 (Interval(Real, 0, None,
    closed="left")); cuVS's tol <= 0 refusal refused the reference's own
    KMeans(tol=0) (oracle-1, 2026-12-05). tol 0 never stops on the shift
    (`kmeans_shift_threshold` gives 0, no shift is below it): the fit runs
    max_iter steps. A NaN tol is refused with the negative one (the
    Interval refuses it; `tol < 0` admitted it and the fit then never
    stopped on the shift)."""
    if metric != METRIC_L2_EXPANDED and metric != METRIC_L2_SQRT_EXPANDED:
        raise Error(
            "kmeans supports only the L2Expanded (0) and L2SqrtExpanded"
            " (1) distance metrics; got metric="
            + String(metric)
        )
    if n_clusters <= 0:
        raise Error("invalid parameter (n_clusters<=0)")
    if not (tol >= 0.0):
        raise Error("invalid parameter (tol<0)")
    if oversampling_factor < 0.0:
        raise Error("invalid parameter (oversampling_factor<0)")


def get_data_batch_size(batch_samples: Int, n_samples: Int) -> Int:
    """`getDataBatchSize`, `detail/kmeans_common.cuh:176-181`.

    Zero means "do not tile", which is spelled as "tile by the whole thing".

    Note their own dispatch bypasses this on the fused arm:
    `dataBatchSize = is_fused ? n_samples : getDataBatchSize(...)`
    (`kmeans_common.cuh:380`), and `kmeans_fit` logs a debug line saying so
    (`detail/kmeans.cuh:837-846`). `batch_samples` therefore has NO effect on
    the L2Expanded path in cuVS, and it has none here either.
    """
    var min_val = min(batch_samples, n_samples)
    return n_samples if min_val == 0 else min_val


def get_centroids_batch_size(batch_centroids: Int, n_local_clusters: Int) -> Int:
    """`getCentroidsBatchSize`, `detail/kmeans_common.cuh:183-188`."""
    var min_val = min(batch_centroids, n_local_clusters)
    return n_local_clusters if min_val == 0 else min_val


# THE WEIGHTED CENTROID SUM'S OWN BOUND (DEVIATION 5112, 2026-09-27) is no longer a serial float64 host chain
# over host X here: it is the device fold of `weighted_sum_scale_term` (cluster/impl/sum_scale_plan.mojo),
# `plan_weighted_sum_scale` on the device and `host_plan_weighted_sum_scale` in the host column (lane
# vdf-scope-cluster2a, 2026-11-24; bits change on every column together). The fit still takes the SMALLER of
# it and the unweighted scale.
