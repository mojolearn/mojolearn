# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OLDER RBF UNDER ANOTHER DISTANCE (lane w806, 2026-12-23): the system of the radial functions of scipy's named metrics
(interpolate/norm_cells.mojo), without a polynomial, and its values. The nodes' distances, the system, its LU
(interpolate/run.mojo `solve_full`) and the values are launches on the call's column; an interpolator may be asked for at
once at every point, so one factorization serves a call.

WHAT A METRIC TAKES OF THE DATA. 'seuclidean' divides by the variances and 'mahalanobis' by the covariance of the NODES (one
degree of freedom less), as scipy's pdist(nodes) finds them for its system, in the system and in the values alike: one
function of space is interpolated. (scipy's Rbf finds them anew from the nodes and the points asked for at each call, so
its answer does not meet the data.) Those two sums are made on the host, one pass over the nodes: nodes on the device come home
for them, under these two names alone (lane w912). No state."""
from core.d64_words import D64_ZERO, dadd, ddiv, dfrom_int, dmul, dsub, dv, dw
from interpolate.admit import Held, InterpArray
from interpolate.run import InterpRun
from interpolate.words import (
    IC_LAY, IC_LINES, IC_NORM_AT, IC_NORM_DOT, IC_NORM_FLAG, IC_NORM_LOG, IC_NORM_ROW, IC_NORM_SUM, IP_BLOCK, InterpArgs,
    NORM_COSINE, NORM_DICE, NORM_JENSENSHANNON, NORM_MAHALANOBIS, NORM_SEUCLIDEAN, RBF_EXP, RBF_GAUSSIAN, RBF_LOG, RBF_PLAIN,
    RBF_THIN_PLATE, ip_blocks,
)


def _covariance(nodes: List[Float64], n: Int, d: Int, whole: Bool) -> List[Float64]:
    """The nodes' covariances, d x d (whole), or their variances: S / (n - 1)."""
    var means = List[UInt64](length=d, fill=D64_ZERO)
    for i in range(n):  # admission: one pass over the nodes
        for e in range(d):
            means[e] = dadd(means[e], dw(nodes[i * d + e]))
    for e in range(d):  # small-loop(the coordinates)
        means[e] = ddiv(means[e], dfrom_int(n))
    var made = List[Float64]()
    var over = dfrom_int(n - 1)  # (one node: 0 / 0, which the caller refuses)
    for e in range(d):  # small-loop(the coordinates)
        for g in range(d if whole else 1):
            var other = g if whole else e
            var sum = D64_ZERO
            for i in range(n):  # admission: one pass over the nodes
                sum = dadd(sum, dmul(dsub(dw(nodes[i * d + e]), means[e]), dsub(dw(nodes[i * d + other]), means[other])))
            made.append(dv(ddiv(sum, over)))
    return made^


def _distances[DEVICE: Bool](run: InterpRun[DEVICE], norm: Int, units: Int, d: Int, words: InterpArgs) raises:
    """The metric's family, chosen once a launch."""
    if norm >= NORM_DICE:
        run.run[IC_NORM_FLAG](units, 20 + 4 * d, words)
    elif norm == NORM_JENSENSHANNON:
        run.run[IC_NORM_LOG](units, 20 + 60 * d, words)
    elif norm >= NORM_COSINE:
        run.run[IC_NORM_DOT](units, 30 + 8 * d * (d if norm == NORM_MAHALANOBIS else 1), words)
    else:
        run.run[IC_NORM_SUM](units, 20 + 6 * d, words)


def _system[DEVICE: Bool](run: InterpRun[DEVICE], kind: Int, units: Int, words: InterpArgs) raises:
    if kind == RBF_THIN_PLATE:
        run.run[IC_NORM_ROW + RBF_LOG](units, 30, words)
    elif kind == RBF_GAUSSIAN:
        run.run[IC_NORM_ROW + RBF_EXP](units, 30, words)
    else:
        run.run[IC_NORM_ROW + RBF_PLAIN](units, 30, words)


def _values[DEVICE: Bool](run: InterpRun[DEVICE], kind: Int, units: Int, work: Int, words: InterpArgs) raises:
    if kind == RBF_THIN_PLATE:
        run.run[IC_NORM_AT + RBF_LOG](units, work, words)
    elif kind == RBF_GAUSSIAN:
        run.run[IC_NORM_AT + RBF_EXP](units, work, words)
    else:
        run.run[IC_NORM_AT + RBF_PLAIN](units, work, words)


def rbf_with_norm[DEVICE: Bool](nodes: InterpArray, values: InterpArray, points: InterpArray, n: Int, curves: Int,
                                count: Int, d: Int, norm: Int, kind: Int, scale2: Float64,
                                smooth: Float64) raises -> Held[DEVICE]:
    """The values (count, curves) at `points` of the sum over the n nodes of the radial function `kind` (RBF_*) at sqrt(scale2)
    times the distance `norm` (NORM_*), which meets `values` (n, curves) with `smooth` added to the diagonal. The three
    arrays are the caller's to name after the answer's end (`Held.write`)."""
    var facts = 0
    if norm == NORM_SEUCLIDEAN:
        facts = d
    elif norm == NORM_MAHALANOBIS:
        facts = d * d
    var points_at = n * d
    var values_at = points_at + count * d
    var words_at = values_at + n * curves  # the scale's square, the smoothing
    var facts_at = words_at + 2
    var own_at = facts_at + facts
    var far_at = own_at + n * n
    var out_at = far_at + count * n
    var run = InterpRun[DEVICE](out_at + count * curves + facts)
    run.load(0, nodes.address, n * d, nodes.lent)
    run.load(points_at, points.address, count * d, points.lent)
    run.load(values_at, values.address, n * curves, values.lent)
    var two: List[Float64] = [scale2, smooth]
    run.put(words_at, two^)
    if norm == NORM_SEUCLIDEAN:
        var spread = _covariance(nodes.numbers(), n, d, False)
        for e in range(d):  # small-loop(the coordinates)
            if not (spread[e] > 0.0):
                raise Error("ValueError: mojolearn.interpolate.rbf: norm='seuclidean': coordinate " + String(e)
                            + " is the same at every node")
            spread[e] = dv(ddiv(dw(1.0), dw(spread[e])))
        run.put(facts_at, spread^)
    elif norm == NORM_MAHALANOBIS:
        # the covariance's inverse: the solutions for the unit columns, laid at facts_at row by row
        var unit = List[Float64](length=d * d, fill=0.0)
        for e in range(d):  # small-loop(the coordinates)
            unit[e * d + e] = 1.0
        run.put(facts_at, _covariance(nodes.numbers(), n, d, True))
        run.put(out_at + count * curves, unit^)
        run.system(d * d, d * d)
        run.run[IC_LAY](d * d, 1, InterpArgs(facts_at))
        run.run[IC_LINES](d * d, 2, InterpArgs(0, out_at + count * curves, 0, 0, d, d, 0, 0, 0, d, d, 0))
        if not run.solve_full(1, d, d):
            raise Error("LinAlgError: Singular matrix: the nodes do not determine a covariance (norm='mahalanobis')")
        run.run[IC_LINES](d * d, 2, InterpArgs(0, 0, 0, facts_at, 0, d, 0, 0, 0, d, d, 1))
    _distances(run, norm, n * n, d, InterpArgs(0, 0, own_at, 0, n, d, norm, facts_at, words_at))
    _distances(run, norm, count * n, d, InterpArgs(0, points_at, far_at, 0, n, d, norm, facts_at, words_at))
    run.system(n * n, curves * n)
    _system(run, kind, n * n, InterpArgs(own_at, 0, 0, words_at + 1, n, 0, 0, kind))
    run.run[IC_LINES](curves * n, 2, InterpArgs(0, values_at, 0, 0, n, n, 0, 0, 0, curves, curves, 0))
    if not run.solve_full(1, n, curves):
        raise Error("LinAlgError: Matrix is singular.")
    _values(run, kind, count * ip_blocks(curves), n * (30 + IP_BLOCK),
            InterpArgs(far_at, 0, 0, 0, n, 0, 0, kind, 0, 0, curves, out_at))
    return Held[DEVICE](run^, out_at, count * curves)
