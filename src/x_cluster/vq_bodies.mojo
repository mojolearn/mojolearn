# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS scipy.cluster.vq ADDS TO THE CLUSTER FAMILY'S (lane w780, 2026-12-23): the mean of a code's observations
from the sums and counts `fs_sums_part` / `fs_fold_cell` make (x_cluster/flowsom_bodies.mojo, FlowSOM's), and the
standard deviation of a centered column. The nearest code is `bodies.nearest_row`, the drivers x_cluster/vq_fn.mojo.
float32, every operation rounded once in one order; host and device call the same cells. No state."""
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from x_cluster.bodies import FPtr
from x_cluster.harmony_bodies import hm_chunk, hm_fold


@always_inline
def vq_mean_cell(sums: FPtr, d: Int, codes: FPtr, t: Int):
    """t = c * d + f: code c's feature f = the mean of its observations (sums: k x (d + 1), the count last); a code
    without one keeps its value."""
    var c = t // d
    var count = sums[unsafe_offset=c * (d + 1) + d]
    if count > Float32(0):
        codes[unsafe_offset=t] = ftz(identical_div(ftz(sums[unsafe_offset=c * (d + 1) + t - c * d]), count))


@always_inline
def vq_square_part(z: FPtr, n: Int, d: Int, np: Int, parts: FPtr, t: Int):
    """t = p * d + f: parts[t] = the sum of chunk p's z[i, f]^2, ascending."""
    var p = t // d
    var f = t - p * d
    var ln = hm_chunk(n, np)
    var s = Float32(0)
    for i in range(p * ln, min(n, (p + 1) * ln)):
        var v = ftz(z[unsafe_offset=i * d + f])
        s = ftz(s + ftz(identical_mul(v, v)))
    parts[unsafe_offset=t] = s


@always_inline
def vq_spread_cell(parts: FPtr, n: Int, d: Int, np: Int, dst: FPtr, f: Int):
    """dst[f] = column f's standard deviation (over n); 1 for a column that does not vary, whose dst[d + f] is 1 (0 for
    every other)."""
    var s = ftz(identical_sqrt(ftz(identical_div(hm_fold(parts, d, np, f), Float32(n)))))
    var flat = s == Float32(0)
    dst[unsafe_offset=f] = Float32(1) if flat else s
    dst[unsafe_offset=d + f] = Float32(1) if flat else Float32(0)
