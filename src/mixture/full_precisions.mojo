# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The precision Cholesky factors of any covariance type as the full k x d x d block the sample kernel reads.

`GaussianMixture.sample` draws through `gmm_sample_kernel` / `gmm_sample_host` (mixture/checks/sample.mojo), which
read `precisions_cholesky_` as k upper-triangular d x d factors, row-major. A model fitted with
covariance_type 'tied', 'diag' or 'spherical' holds its factors in scikit-learn's shapes: tied one d x d factor,
diag k x d diagonals, spherical k scalars. Each is the full factor with the same values: tied is the one factor
repeated for every component, diag the diagonal matrix of its row, spherical its scalar times the identity. The
forward substitution then reads zero off-diagonal terms, so a draw from the full block equals the draw of a full
model with the same parameters (same rows, same components, same bits).
"""
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr


def gmm_factor_count(covariance_code: Int, k: Int, d: Int) -> Int:
    """The number of values a precision Cholesky block holds for covariance code 0 full (k * d * d), 1 tied
    (d * d), 2 diag (k * d) or 3 spherical (k); -1 for any other code."""
    if covariance_code == 0:
        return k * d * d
    if covariance_code == 1:
        return d * d
    if covariance_code == 2:
        return k * d
    if covariance_code == 3:
        return k
    return -1


def gmm_full_precisions(covariance_code: Int, k: Int, d: Int, values: Int) raises -> List[Float32]:
    """The k x (d * d) full precision Cholesky block of the factors at address `values` (float32, in the shape of
    `covariance_code`, `gmm_factor_count` values). One component per item across the host cores."""
    if gmm_factor_count(covariance_code, k, d) < 0:
        raise Error("mojolearn GaussianMixture: covariance type code " + String(covariance_code)
            + " is not one of 0 'full', 1 'tied', 2 'diag', 3 'spherical'")
    if k < 1 or d < 1:
        raise Error("mojolearn GaussianMixture: a model with " + String(k) + " components and " + String(d)
            + " features has no precision factors")
    var dd = d * d
    var full = List[Float32](length=k * dd, fill=Float32(0.0))
    var src = f32_ptr(values)
    var dst = full.unsafe_ptr()
    var code = covariance_code
    def component(c: Int) {imm src, imm dst, imm code, imm d, imm dd}:
        var at = c * dd
        if code == 0:
            for i in range(dd):
                dst.unsafe_store(at + i, src.unsafe_load(at + i))
        elif code == 1:
            for i in range(dd):
                dst.unsafe_store(at + i, src.unsafe_load(i))
        elif code == 2:
            for i in range(d):
                dst.unsafe_store(at + i * d + i, src.unsafe_load(c * d + i))
        else:
            var s = src.unsafe_load(c)
            for i in range(d):
                dst.unsafe_store(at + i * d + i, s)
    host_parallelize(component, k, k * dd)
    return full^
