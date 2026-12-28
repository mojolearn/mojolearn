# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`precisions_` of a Gaussian mixture from its precision Cholesky factors (lane w520-s2, scikit-learn alignment;
scikit-learn 1.9.1 sklearn/mixture/_gaussian_mixture.py `_set_parameters` and _bayesian_mixture.py, the same rule):
  covariance_type 'full' (0): P_k = L_k L_k^T for each component's d x d factor (row-major), k x (d * d) words;
  'tied' (1): one d x d P = L L^T;
  'diag' (2) and 'spherical' (3): each word squared (k x d, 1 x k).
Shared by two families' members (mixture/mixture_member.mojo, GaussianMixture; x_cluster/xcluster_member.mojo,
BayesianGaussianMixture), so it lives in the core (AGENTS.md: shared only when more than one family needs it).

ONE ARITHMETIC: each entry is a float64 sum in index order of pinned float64 products (`identical_mul64`, never fused
into the add on any target: docs/CONTRACTION.md), rounded once to float32, so every column writes the same words.
Host code, read only by an attribute read (never on a fit's, a predict's or a row's path); one parallel pass over the
components (host_parallelize), per read. No state."""
from checks.numerics import identical_mul64
from core.host_parallel import host_parallelize

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def mixture_precisions(chol: Int, count: Int, components: Int, features: Int, covariance: Int,
                       mut dst: List[Float32]) raises:
    """Writes `precisions_` of the `count` float32 factor words at `chol` into `dst` (resized to `count`), for
    `covariance` 0 full, 1 tied, 2 diag, 3 spherical over `components` x `features`. A factor block of another length
    than the type's is refused in words (never a shifted read)."""
    var d = features
    var blocks = components if covariance == 0 else 1
    var square = covariance == 0 or covariance == 1
    var want = blocks * d * d if square else (components * d if covariance == 2 else components)
    if covariance < 0 or covariance > 3 or count != want:
        raise Error("RuntimeError: mojolearn core: a mixture's precision factors hold " + String(count)
            + " values, not the " + String(want) + " of its covariance type " + String(covariance))
    dst = List[Float32](length=max(count, 1), fill=Float32(0.0))
    if count == 0:
        return
    var src = _F32P(unsafe_from_address=chol)
    var out = _F32P(unsafe_from_address=Int(dst.unsafe_ptr()))
    if not square:
        for i in range(count):  # small-loop(k x d or k factor words, one square each, once per read)
            var v = Float64(src[unsafe_offset=i])
            out[unsafe_offset=i] = Float32(identical_mul64(v, v))
        return

    def _block(c: Int) {imm src, imm out, imm d}:
        var base = c * d * d
        for i in range(d):
            for j in range(d):
                var s = Float64(0.0)
                for m in range(d):  # in index order: the one sum of row i of L by row j of L
                    s = s + identical_mul64(Float64(src[unsafe_offset=base + i * d + m]), Float64(src[unsafe_offset=base + j * d + m]))
                out[unsafe_offset=base + i * d + j] = Float32(s)

    if blocks <= 1:
        _block(0)
    else:
        host_parallelize(_block, blocks, 2 * blocks * d * d * d)  # a component: d x d sums of d products
