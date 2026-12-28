# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""Out-of-sample labels for the transductive clusterings, on the host
(lane/inference-transductive-predict, 2026-09-15).

NEW CAPABILITY, NOT A REFERENCE FEATURE. Neither cuML nor scikit-learn
labels a new row under a fitted DBSCAN or AgglomerativeClustering
(DEVIATION 2740). This file is the CPU spelling of
`core/labeled_reference_predict.mojo`, the device pass; the two are held
to the same bytes by the core verify (core/schema/verify_lanes*.json; the old
`tools/identity_break.py`'s infer and batch parts are at 838ad63a2e).

THE RULE, ONE FUNCTION FOR BOTH ESTIMATORS. Given reference rows `R`
(`n_refs x n_features`), one Int32 `key` and one Int32 `label` per
reference row, a query row `q` gets the label of the reference row that is
FIRST in the total order `(distance, key, reference index)`, among the
reference rows whose distance passes the radius test when there is one; a
query no reference row passes gets `-1`.

    distance   the DBSCAN eps predicate's own accumulator
               (`dbscan/impl/neighbors/epsilon_neighborhood.mojo::_eps_acc`,
               restated here as `dbscan/host/dbscan_oracle.mojo::
               host_brute_eps_row` restates it): features ascending,
               `diff = ftz(q_k - ftz(r_k))`, then on the L2 arm
               `acc = ftz(identical_mul_add(diff, diff, acc))` (a SQUARED
               distance, never rooted) and on the L1 arm
               `acc = ftz(acc + abs(diff))`; a Minkowski power p: the sum
               of `(|q_k - r_k| / eps)^p` (neighbors/minkowski_cells.mojo).
    radius     `acc <= thresh`, `thresh` the square of `Float32(eps)` on L2 and
               `Float32(eps)` on L1 (`dbscan_metric_threshold`); 1 for a
               Minkowski power.
    NaN        a reference row whose accumulator is NaN is never chosen.

DBSCAN passes its core samples as the references, each core sample's
training index as its key and the fit's eps: the label of the nearest core
sample within eps, ties to the lowest (distance, index), else noise.
AgglomerativeClustering (single linkage) passes every training row, the
fit's label as the key and no radius: the cluster at the smallest
single-linkage distance (the smallest distance to any member), ties to the
lowest cluster label, then the lowest training index.

THE NEGATIVE CONTROL. `-D MOJOLEARN_HOST_SABOTAGE=1` (the estimators
family's define) or `-D MOJOLEARN_TRANSDUCTIVE_PREDICT_SABOTAGE=1` (this
pass alone) XORs 1 into every non-noise predicted label, so any held-out
call with one clustered row moves.
"""
from std.sys.compile import is_defined

from checks.numerics import ftz, identical_mul_add
from neighbors.impl.distance.detail.distance_cells import l1_core, l2_unexp_core  # the one distance body (audit w530-t3a)
from neighbors.impl.ball_cover.common import RBC_METRIC_DEFAULT, rbc_cmp_bound  # audit w1011a: the one radius bound
from dbscan.cosine_rows import cosine_unit_rows
from neighbors.minkowski_cells import (  # lane w709a: the Minkowski metric of any power
    DBSCAN_METRIC_MINKOWSKI, DBSCAN_MINKOWSKI_RADIUS, dbscan_is_minkowski, dbscan_minkowski_core,
    dbscan_minkowski_per_eps, dbscan_minkowski_power,
)
from x_decomp.host_cells import host_cells


comptime LABELED_PREDICT_HOST_SABOTAGE = (
    is_defined["MOJOLEARN_HOST_SABOTAGE"]()
    or is_defined["MOJOLEARN_TRANSDUCTIVE_PREDICT_SABOTAGE"]()
)

#: The metric ids of `dbscan/impl/neighbors/epsilon_neighborhood.mojo`,
#: restated because that file imports the GPU.
comptime LABELED_METRIC_L2 = 0
comptime LABELED_METRIC_L1 = 1
#: DEVIATION 5113: cosine is L2 on unit rows (`dbscan/cosine_rows.mojo`)
#: against `Float32(2 * eps)`; the fit's own rows and threshold.
comptime LABELED_METRIC_COSINE = 2


def labeled_reference_threshold(metric: Int, eps: Float64) -> Float32:
    """`dbscan_metric_threshold`: the square of `Float32(eps)` on L2,
    `Float32(eps)` on L1."""
    if metric == LABELED_METRIC_L1:
        return Float32(eps)
    if metric == LABELED_METRIC_COSINE:
        return Float32(2.0 * eps)
    if dbscan_is_minkowski(metric):
        # the factor 1 / eps of every difference (neighbors/minkowski_cells.mojo); its predict always has a radius
        return dbscan_minkowski_per_eps(eps)
    return rbc_cmp_bound(RBC_METRIC_DEFAULT, Float32(eps))


def labeled_reference_validate(
    n_refs: Int, n_queries: Int, n_features: Int, metric: Int
) raises:
    """The refusals both bindings raise, in one order and one wording."""
    if n_refs < 1:
        raise Error(
            "labeled_reference_predict: the fitted model holds no reference"
            " rows (a DBSCAN fit with no core sample predicts every row as"
            " noise in Python and never calls this); refused by name"
        )
    if n_queries < 1:
        raise Error(
            "labeled_reference_predict: X has no rows; refused by name"
        )
    if n_features < 1:
        raise Error(
            "labeled_reference_predict: X has no features; refused by name"
        )
    if (
        metric != LABELED_METRIC_L2
        and metric != LABELED_METRIC_L1
        and metric != LABELED_METRIC_COSINE
        and not dbscan_is_minkowski(metric)
    ):
        raise Error(
            "labeled_reference_predict: metric must be 0 (L2), 1 (L1), 2"
            " (cosine) or a Minkowski power's word, got " + String(metric)
        )


@fieldwise_init
struct LabeledReferencePrediction(Movable):
    var labels: List[Int32]
    var refs: List[Int32]


def _host_nearest[ARM: Int](
    refs: List[Float32], keys: List[Int32], queries: List[Float32], q: Int, n_refs: Int, d: Int, metric: Int,
    thresh: Float32, has_thresh: Bool,
) -> Int:
    """The chosen reference row of query `q` (module docstring THE RULE), -1 where none passed. `ARM` the
    accumulator, a compile-time choice made once per query."""
    var best = -1
    var best_acc = Float32(0.0)
    var best_key = Int32(0)
    var radius = thresh
    var power = Float32(0.0)
    comptime if ARM == DBSCAN_METRIC_MINKOWSKI:
        radius = DBSCAN_MINKOWSKI_RADIUS
        power = dbscan_minkowski_power(metric)
    for r in range(n_refs):  # native data loop (this query's reference rows)
        var acc = Float32(0.0)
        for k in range(d):  # native data loop (one pair's features)
            # the one distance body (distance_cells.mojo; audit w530-t3a): the same statements per arm
            comptime if ARM == LABELED_METRIC_L1:
                acc = l1_core(acc, queries[q * d + k], ftz(refs[r * d + k]))
            elif ARM == DBSCAN_METRIC_MINKOWSKI:
                acc = dbscan_minkowski_core(acc, queries[q * d + k], refs[r * d + k], power, thresh)
            else:
                acc = l2_unexp_core(acc, queries[q * d + k], ftz(refs[r * d + k]))
        if has_thresh and not (acc <= radius):
            continue
        var key = keys[r]
        if (best < 0 and acc == acc) or acc < best_acc or (
            acc == best_acc and key < best_key
        ):
            best = r
            best_acc = acc
            best_key = key
    return best


def host_labeled_reference_predict(
    refs: List[Float32],
    n_refs: Int,
    keys: List[Int32],
    ref_labels: List[Int32],
    queries: List[Float32],
    n_queries: Int,
    n_features: Int,
    metric: Int,
    thresh: Float32,
    has_thresh: Bool,
) raises -> LabeledReferencePrediction:
    """The rule in the module docstring, one query at a time. `refs` is the
    index of the chosen reference row per query, -1 where none passed."""
    labeled_reference_validate(n_refs, n_queries, n_features, metric)
    if (
        len(refs) < n_refs * n_features
        or len(keys) < n_refs
        or len(ref_labels) < n_refs
        or len(queries) < n_queries * n_features
    ):
        raise Error(
            "labeled_reference_predict: a buffer is shorter than its shape;"
            " refused by name"
        )
    var d = n_features
    if metric == LABELED_METRIC_COSINE:
        # DEVIATION 5113: both sides as unit rows, then the L2 arm below.
        var ur = cosine_unit_rows(refs, n_refs, d, "labeled_reference_predict")
        var uq = cosine_unit_rows(queries, n_queries, d, "labeled_reference_predict")
        return host_labeled_reference_predict(
            ur, n_refs, keys, ref_labels, uq, n_queries, d,
            LABELED_METRIC_L2, thresh, has_thresh,
        )
    var out_labels = List[Int32](length=n_queries, fill=Int32(-1))
    var out_refs = List[Int32](length=n_queries, fill=Int32(-1))
    var lp = out_labels.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rp = out_refs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    # every query is independent: the queries are split over the host's cores (lane w709a), each into its own words
    def _query(q: Int) {imm refs, imm keys, imm ref_labels, imm queries, imm lp, imm rp, imm n_refs, imm d, imm metric,
                        imm thresh, imm has_thresh}:
        var best: Int
        if metric == LABELED_METRIC_L2:
            best = _host_nearest[LABELED_METRIC_L2](refs, keys, queries, q, n_refs, d, metric, thresh, has_thresh)
        elif metric == LABELED_METRIC_L1:
            best = _host_nearest[LABELED_METRIC_L1](refs, keys, queries, q, n_refs, d, metric, thresh, has_thresh)
        else:
            best = _host_nearest[DBSCAN_METRIC_MINKOWSKI](refs, keys, queries, q, n_refs, d, metric, thresh, has_thresh)
        if best < 0:
            return
        var label = ref_labels[best]
        comptime if LABELED_PREDICT_HOST_SABOTAGE:
            if label >= Int32(0):
                label = label ^ Int32(1)
        lp[unsafe_offset=q] = label
        rp[unsafe_offset=q] = Int32(best)

    host_cells(_query, n_queries, 3 * n_refs * d)
    return LabeledReferencePrediction(out_labels^, out_refs^)
