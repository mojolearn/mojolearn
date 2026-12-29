# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The kernel methods' own cells that are not a pairwise kernel, one body for the device kernels
(kernel_methods/estimator.mojo, kernel_methods/rbf_fused.mojo) and the host column
(kernel_methods/host/km_host_oracle.mojo): the sample-weight cell of KernelRidge and the random-feature projection and
feature map of RBFSampler. The pairwise kernel cells that lived here (the polynomial and sigmoid epilogues, the dot
chain and dot cell, the chi2 cell) are kernel_methods/kernel_cells.mojo, the one pairwise kernel body (lane w530-t4;
every importer moved, no second name). No GPU import: the CPU bindings import this file."""
from checks.numerics import ftz, identical_cos, identical_div, identical_mul, identical_mul_add

comptime _KMC_F32P = MutPointer[Float32, MutAnyOrigin]


@always_inline
def krr_weight_cell(kij: Float32, si: Float32, sj: Float32) -> Float32:
    """`K *= outer(sw, sw)`'s cell in float32: ftz(ftz(K_ij) * ftz(ftz(s_i) * ftz(s_j))), the pair product rounded
    first (DEVIATION 1688)."""
    var w = ftz(ftz(si) * ftz(sj))
    return ftz(ftz(kij) * w)


@always_inline
def krr_inverse_value(value: Float32, top: Float32, n: Int) -> Float32:
    """The inverse of one eigenvalue in KernelRidge's least-squares solution, 0 where its magnitude is at most
    n 2^-23 of the largest, `top` (the rank rule of numpy.linalg.lstsq, the machine precision times the order)."""
    var size = -value if value < Float32(0.0) else value
    if size <= ftz(identical_mul(ftz(Float32(n) * Float32(1.1920929e-07)), top)):
        return Float32(0.0)
    return ftz(identical_div(Float32(1.0), value))


def krr_penalties(values: MutPointer[Float64, MutUntrackedOrigin], targets: Int) -> List[Float32]:
    """KernelRidge's penalties, one a target, each rounded once to float32 as the one alpha is. The member tested
    them (kernel_methods/kernel_ridge_member.mojo `_alphas_admit`)."""
    var alphas = List[Float32](capacity=max(targets, 0))
    for c in range(targets):  # small-loop(one penalty a target)
        alphas.append(Float32(values[unsafe_offset=c]))
    return alphas^


def krr_penalty_groups(alphas: List[Float32]) -> List[List[Int]]:
    """The targets of each different penalty, in the order the penalties first appear: one factorization a group, on
    both columns."""
    var groups = List[List[Int]]()
    for c in range(len(alphas)):  # small-loop(one penalty a target, once per fit)
        var at = len(groups)
        for g in range(len(groups)):
            if alphas[groups[g][0]] == alphas[c]:
                at = g
                break
        if at == len(groups):
            groups.append(List[Int]())
        groups[at].append(c)
    return groups^


def krr_target_singular() -> Error:
    """The refusal of a target whose penalized kernel matrix does not factor: scikit-learn solves each target with
    `scipy.linalg.solve(assume_a="pos")` there and has no least-squares step, so SciPy's words reach the caller."""
    return Error("LinAlgError: A singular matrix detected: slice(s) [0] are singular.")


@always_inline
def rbf_proj_chain(x: _KMC_F32P, x_off: Int, w: _KMC_F32P, j: Int, q: Int, d: Int) -> Float32:
    """The random-feature projection's cell: one chain over the d features ascending of
    ftz(fma(ftz(x_f), ftz(w[f, j])), acc) from +0.0, w row-major d x q (kernel_methods/rbf_fused.mojo)."""
    var acc = Float32(0.0)
    for f in range(d):  # one cell's features
        acc = ftz(identical_mul_add(ftz(x.unsafe_load(x_off + f)), ftz(w.unsafe_load(f * q + j)), acc))
    return acc


@always_inline
def rbf_feature_cell(p: Float32, offset: Float32, scale: Float32) -> Float32:
    """The feature map's epilogue of one projected cell: ftz(cos(ftz(ftz(p) + ftz(offset))) * scale)."""
    var shifted = ftz(ftz(p) + ftz(offset))
    return ftz(identical_mul(identical_cos(shifted), scale))
