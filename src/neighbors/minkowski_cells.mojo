# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# SHIPS: compiled into the CPU host column and the GPU column; product, not only a check.
"""DBSCAN's Minkowski metric of any power p > 0, THE ONE BODY OF BOTH COLUMNS (lane w709a; scikit-learn's
DBSCAN(metric='minkowski', p=...), whose p of 1 and 2 are the manhattan and euclidean arms).

THE METRIC WORD. Every DBSCAN entry carries its metric as one Int (0 L2, 1 L1, 2 cosine, 3 precomputed). This metric's
word is DBSCAN_METRIC_MINKOWSKI in the low eight bits with the bits of the float32 p above them, so the power reaches
the kernels through the arguments every entry already has, and two powers are two metrics wherever the word is compared
(a resident reference set). It is made once per state (dbscan/density_member.mojo `_mint`).

THE TEST. A pair is a neighbour when sum_k (|x_k - y_k| / eps)^p <= 1. Dividing by eps before the power keeps the
radius inside float32 for every p (eps^p leaves it at eps 100, p 20) and makes a pair at exactly eps along one feature
the exact power of 1. The accumulator orders the reference rows of a predict as the distance does.

Beside the other metric words and bodies (neighbors/metric_space.mojo), since the one `metric_params` hook of the
neighbours and of DBSCAN writes the word (neighbors/metric_params_schema.mojo). Imports nothing of the GPU. State:
none."""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul
from neighbors.impl.distance.detail.distance_cells import lp_unexp_core

comptime DBSCAN_METRIC_MINKOWSKI = 4
#: what the accumulator is compared with, whatever eps and p
comptime DBSCAN_MINKOWSKI_RADIUS = Float32(1)
#: float32's largest value
comptime _F32_MAX = 3.4028234663852886e38


def dbscan_minkowski_metric(p: Float64) -> Int:
    """The metric word of the power `p` (finite and positive in float32: the schema's hook refuses the rest)."""
    return DBSCAN_METRIC_MINKOWSKI | (Int(bitcast[DType.uint32](Float32(p))) << 8)


def dbscan_is_minkowski(metric: Int) -> Bool:
    """Whether a metric word is this metric's (a bare 4 names no power)."""
    return metric > 255 and (metric & 255) == DBSCAN_METRIC_MINKOWSKI


def dbscan_minkowski_power(metric: Int) -> Float32:
    """The power a metric word carries."""
    return bitcast[DType.float32](UInt32(metric >> 8))


def dbscan_minkowski_per_eps(eps: Float64) -> Float32:
    """1 / eps, the factor of every coordinate difference; an eps below 1 / float32's largest value takes that."""
    return ftz(Float32(min(1.0 / eps, _F32_MAX)))


@always_inline
def dbscan_minkowski_core(acc: Float32, x: Float32, y: Float32, p: Float32, per_eps: Float32) -> Float32:
    """`acc += (|x - y| / eps)^p`, the power and the sum by the one distance body (`lp_unexp_core`)."""
    return lp_unexp_core(acc, ftz(identical_mul(ftz(x - ftz(y)), per_eps)), Float32(0), p)
