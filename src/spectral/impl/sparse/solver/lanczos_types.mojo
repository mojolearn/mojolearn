# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`raft/sparse/solver/lanczos_types.hpp`: `LANCZOS_WHICH` and
`lanczos_solver_config<ValueTypeT>`, field for field.

`seed` is `std::optional<uint64_t>` in theirs; here `has_seed` + `seed`.
An absent seed means `std::random_device{}()` at
`detail/lanczos.cuh:781` -- a non-reproducible start vector -- and is
REFUSED BY NAME by `lanczos_compute_eigenpairs` (DEVIATION 772 in
`detail/lanczos.mojo`), so `has_seed` exists to carry the refusal, not a
second behavior.
"""

#: `LANCZOS_WHICH`, `lanczos_types.hpp:20-29`. `LA` is the only arm cuVS
#: reaches; sparse.linalg.eigsh (lane w740) asks for all of them and for BE.
comptime LANCZOS_LA = 0  # largest algebraic -- the only arm cuVS reaches
comptime LANCZOS_LM = 1  # largest magnitude
comptime LANCZOS_SA = 2  # smallest algebraic
comptime LANCZOS_SM = 3  # smallest magnitude
#: Not RAFT's (lane w699e, 2026-12-22): the largest |1 + value|. The operator the solver is given is T - I, T the
#: diffusion map's transition matrix, and Scanpy's `compute_eigen` keeps T's eigenvalues of largest MAGNITUDE
#: (`eigsh(..., which="LM")`), a negative one included, listed in decreasing order. A Krylov space is the same for
#: T - I and T, so only which Ritz pairs are kept differs from LA.
comptime LANCZOS_LM_PLUS_ONE = 4
#: SciPy's 'BE' (lane w740): half from each end of the spectrum, one more from the high end when k is odd.
comptime LANCZOS_BE = 5


def lanczos_low_count[dt: DType](evals: List[Scalar[dt]], count: Int, k: Int, shift: Int = 1) -> Int:
    """LANCZOS_LM_PLUS_ONE among the `count` ascending values: the k with the largest |shift + value| are the first
    `low` and the last k - low of them; returns `low` (LANCZOS_LM: shift 0). A tie keeps the larger value. k steps, once
    per projected solve."""
    var moved = Scalar[dt](shift)
    var lo = 0
    var hi = count - 1
    for _ in range(k):  # small-loop(k: the requested eigenpairs)
        if abs(moved + evals[lo]) > abs(moved + evals[hi]):
            lo += 1
        else:
            hi -= 1
    return lo


#: WHICH EIGENSOLVER AN EMBEDDING RUNS, AND ITS SIGNS (lane w709; `solver` of the spectral configs). RAW: the Lanczos,
#: its vectors as they come (the diffusion map and UMAP's start, whose references set no sign). The three of
#: SpectralEmbedding and SpectralClustering give each vector scikit-learn's sign (utils/extmath.py
#: `_deterministic_vector_sign_flip`: the entry of the largest size, the lowest index of a tie, is positive): LANCZOS,
#: scikit-learn's eigen_solver None and 'arpack' (ARPACK is the implicitly restarted Lanczos: one method class, one
#: Krylov solver for the same eigenpairs), LOBPCG, 'lobpcg' (spectral/lobpcg.mojo), and AMG, 'amg': LOBPCG preconditioned by a
#: multigrid cycle of the Laplacian (multigrid/seam_laplacian_cycle.mojo). TSVD (lane w1289d), UMAP's init='tswspectral':
#: LOBPCG from the block a truncated SVD answers (spectral/lobpcg.mojo `LOBPCG_SVD_PASSES`), of the normalized Laplacian.
comptime SPECTRAL_SOLVER_RAW = 0
comptime SPECTRAL_SOLVER_LANCZOS = 1
comptime SPECTRAL_SOLVER_LOBPCG = 2
comptime SPECTRAL_SOLVER_AMG = 3
comptime SPECTRAL_SOLVER_TSVD = 4


@always_inline
def spectral_solver_is_block(solver: Int) -> Bool:
    """Whether the solver is one of LOBPCG's three."""
    return solver >= SPECTRAL_SOLVER_LOBPCG


def lanczos_which_name(which: Int) -> String:
    if which == LANCZOS_LA:
        return String("LA")
    if which == LANCZOS_LM:
        return String("LM")
    if which == LANCZOS_SA:
        return String("SA")
    if which == LANCZOS_SM:
        return String("SM")
    if which == LANCZOS_LM_PLUS_ONE:
        return String("LM of 1 + value")
    if which == LANCZOS_BE:
        return String("BE")
    return String("WHICH?")


def lanczos_which_split[dt: DType](evals: List[Scalar[dt]], count: Int, k: Int, which: Int) raises -> Tuple[Int, Int]:
    """THE SELECTION OF THE WANTED PAIRS among `count` ascending values, one rule for both columns (lane w740):
    (low, first), where wanted pair c < k is value c while c < low and value first + c from there on, so the pairs stay
    ascending. SA and LA one end; LM and LM of 1 + value both ends by magnitude; BE both ends by count; SM the k
    neighbours around zero, dropping from either end the larger magnitude (the lower value on a tie). Once per
    projected solve."""
    if which == LANCZOS_SA:
        return (0, 0)
    if which == LANCZOS_LA:
        return (0, count - k)
    if which == LANCZOS_LM_PLUS_ONE:
        return (lanczos_low_count[dt](evals, count, k), count - k)
    if which == LANCZOS_LM:
        return (lanczos_low_count[dt](evals, count, k, 0), count - k)
    if which == LANCZOS_BE:
        return (k // 2, count - k)
    if which == LANCZOS_SM:
        var lo = 0
        var hi = count - 1
        for _ in range(count - k):  # small-loop(the projected problem's values)
            if abs(evals[lo]) >= abs(evals[hi]):
                lo += 1
            else:
                hi -= 1
        return (0, lo)
    raise Error("lanczos: which=" + lanczos_which_name(which) + " is not one of LA, SA, LM, SM and BE")


@fieldwise_init
struct LanczosSolverConfig(Copyable, Movable):
    """`lanczos_solver_config<float>`, `lanczos_types.hpp:39-68`.

    Their `ncv` doc note (`:50`) is `n_components + 1 < ncv < n`, STRICT at
    both ends, and this lane's guard in `detail/lanczos.mojo` admits
    `ncv == n` -- DEVIATION 780 (b), one of the two clauses that survive
    that deviation's correction. UNREACHABLE through the implemented driver:
    cuVS 26.08 computes `ncv = min(n - n_components, max(2k + 1, 20))`
    (`detail/spectral_embedding.cuh:67`), which is always below `n`. Only a
    direct caller of `lanczos_smallest` can reach it."""

    var n_components: Int
    var max_iterations: Int
    var ncv: Int
    var tolerance: Float32
    var which: Int
    var has_seed: Bool
    var seed: UInt64


@fieldwise_init
struct LanczosStatus(Copyable, Movable):
    """How a Lanczos solve ended (lane sc-ann-1-spectral, 2026-11-27): the
    restarts taken, the iteration count at exit, whether `res <= tol` held,
    and the final residual `res = ||beta_k||`. The solver used to keep this
    only in the identity trace, so a caller could not tell a converged
    solve from one stopped by `max_iterations`."""

    var restarts: Int
    var iterations: Int
    var converged: Bool
    var residual: Float32

    @staticmethod
    def empty() -> Self:
        return Self(restarts=0, iterations=0, converged=False, residual=Float32(0.0))
