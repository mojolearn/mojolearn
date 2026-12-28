# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""The host oracle for the spectral lane: the SAME Lanczos on the host (its
products over the host's cores), in Float32 through the IDENTICAL helpers (the bit-for-bit reference
the device arm is gated against) and in Float64 (the tolerance reference).

NO REFERENCE FILE. cuVS ships one backend and needs no second opinion. This file
is `spectral/impl/sparse/solver/detail/lanczos.mojo` re-spelled with
every device launch replaced by a host loop that performs the SAME
ARITHMETIC IN THE SAME ORDER:

  device `spmv_enqueue`         -> `host_spmv`: per row, under
                                   `IDN_SPMV_LANES` the lane order of
                                   `spectral/spmv_order.mojo` (else ascending
                                   over the sorted entries), `fma` from
                                   `+0.0`, flushed
  `identical_gemm` (the dots,   -> `host_dot`: the contract's leaf partition
  the gemvs, the Ritz product)     (`contract_leaf_size(k)`) with the
                                   serial ascending leaf and the fixed
                                   balanced tree across leaves -- written
                                   here generically over dtype, and
                                   `check_oracle_dot_is_the_gemm_contract`
                                   asserts the Float32 arm equals
                                   `gemm_oracle` bit for bit
  `axpy_kernel`/`sub_kernel`/   -> one `hfma`/subtraction/division per
  `scale_vector_kernel`/           element, flushed
  `kernel_normalize`/
  `clamp_down_vector_kernel`    -> the same select
  the host scalars              -> the same host code, through the same
                                   helpers
  the projected solve           -> `symmetric_eig_host` -- SHARED with the
                                   device arm (the host is part of the plan)

The Float64 arm is the same function instantiated at `DType.float64` with
plain operations (see `symmetric_eig_host.mojo`'s `hfma`/`hflush`/`hsqrt`):
it says how far the Float32 answer is from the converged eigenpairs, which
a bit-compare cannot. `dense_laplacian_eigenvalues_f64` is the third
opinion: `decomposition/checks/jacobi_eigh.mojo` (Float64 cyclic Jacobi,
read-only import) on the DENSE Laplacian for `n <= 64`, so the Lanczos
Ritz values have a closed, independent reference on a graph with no closed
form.
"""

from std.math import isfinite
from std.memory import unsafe_memcpy
from std.sys.compile import is_defined

from checks.fixed_point import choose_scale
from checks.numerics import ftz
from cluster.host.kmeans_oracle import (
    INIT_KMEANS_PLUS_PLUS,
    KMeansHostTrace,
    METRIC_L2_EXPANDED,
    host_assign,
    host_fit_main,
    host_plan_sum_scale,
    host_row_norms,
)
from neighbors.knn_host_words import KNN_HOST_METRIC_FROM_IS_SQRT
from neighbors.seam_knn import seam_host_knn_search  # the nbr stack's whole host search (seam 500), once per search
from gemm.host.identical_gemm import contract_leaf_size
from spectral.checks.symmetric_eig_host import (
    hflush,
    hfma,
    hsqrt,
    symmetric_eig_host,
)
from x_decomp.rr_solve import host_eigh_rr_sorted
from x_decomp.eigh_ops_host import eigh_op_sym_host
from x_decomp.cells import F32Ptr
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from gemm.contract import OP_NT, OP_TN
from gemm.host.gemm_host_rows import GhrPtr, gemm_host_rows_into
from spectral.host.spectral_predict_host import (
    SpectralPredictionState,
    spectral_keep_embedding_order,
)
from spectral.impl.sparse.coo import CooGraph
from spectral.spmv_order import IDN_LAP_DEGREE_LANES, IDN_SPMV_LANES, SPMV_LANES, degree_strided_sum
from spectral.lap_cells import lap_degree, lap_diag_value, lap_sqrt_one, lap_scale_recip
from spectral.impl.sparse.op.coo_ops import (
    coo_remove_diagonal,
    coo_remove_scalar,
    coo_sort,
    refuse_repeated_keys,
    sorted_coo_to_csr,
)
from spectral.impl.sparse.solver.lanczos_types import (
    LANCZOS_LA, LANCZOS_LM_PLUS_ONE, lanczos_low_count, lanczos_which_split, SPECTRAL_SOLVER_LOBPCG,
    SPECTRAL_SOLVER_RAW,
)
# lane w709: eigen_solver='lobpcg' and scikit-learn's signs
from spectral.lobpcg import LOB_S, lobpcg_direct, lobpcg_largest
from spectral.host.lobpcg_host import _I32, _spmv_row, LobpcgHostOps
from x_decomp.cells import absmax_sign_cell
from spectral.diffmap_words import diffmap_density_value, diffmap_eigenvalue
from spectral.diffmap_words import (
    DptPtr, dpt_distance_cell, dpt_max_step, dpt_max_pair, dpt_scale, dpt_weights, DPT_NO_SCALE,
)
from core.hostptr import f32_ptr


# THE HOST FILE (workstream E batch 2, lane/cpu-training-e2, 2026-09-14).
# This oracle moved here from spectral/checks/spectral_oracle.mojo, which
# re-exports it, because it SHIPS in the metrics CPU host binding
# (bindings/_mojolearn_metrics_host.mojo) as the spectral lane's training
# path. The four constants below and `lanczos_v0` are spelled here rather
# than imported from spectral/impl/sparse/solver/detail/lanczos.mojo, which
# imports std.gpu; `check_spectral_host_constants_match` in
# spectral/checks/spectral_check.mojo would be the place to hold them to
# the device file's values. `dense_laplacian_eigenvalues_f64` stays in the
# checks file (it imports decomposition/checks/jacobi_eigh.mojo).

#: `LANCZOS_ALPHA_CLAMP`, `LANCZOS_U_CLAMP`, `LANCZOS_BETA_CLAMP`,
#: `lanczos.mojo:259-261`.
comptime LANCZOS_ALPHA_CLAMP = Float32(1e-9)
comptime LANCZOS_U_CLAMP = Float32(1e-7)
comptime LANCZOS_BETA_CLAMP = Float32(1e-6)

#: The gate's negative control for the spectral fit (see
#: `host_spectral_fit_predict_dataset`).
comptime SPECTRAL_ORACLE_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def lanczos_v0(seed: UInt64, n: Int) -> List[Float32]:
    """`lanczos_v0`, `lanczos.mojo:920` (DEVIATION 772's start vector):
    hashed uniform `[0, 1)`, 24 bits, exact."""
    var out = List[Float32]()
    for i in range(n):
        var z = seed * UInt64(0x9E3779B97F4A7C15) + UInt64(i) + UInt64(1)
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        z = z ^ (z >> 31)
        var top = UInt32((z >> 40) & UInt64(0xFFFFFF))
        out.append(Float32(top) * Float32(5.9604644775390625e-08))
    return out^


# ---------------------------------------------------------------------------
# The contract's dot, generic over dtype
# ---------------------------------------------------------------------------


def host_leaf_partial[
    dt: DType
](a: List[Scalar[dt]], b: List[Scalar[dt]], p_begin: Int, p_end: Int) -> Scalar[dt]:
    """Contract 7.1: serial ascending, seeded `+0.0`, one fma per step,
    flushed at every seam."""
    var acc = Scalar[dt](0)
    for p in range(p_begin, p_end):
        acc = hflush[dt](hfma[dt](hflush[dt](a[p]), hflush[dt](b[p]), acc))
    return hflush[dt](acc)


def host_fold_tree[dt: DType](partials: List[Scalar[dt]]) -> Scalar[dt]:
    """Contract 7.2: adjacent pairing, ascending, odd tail carried, no
    padding, every node flushed. Character for character
    `gemm_oracle.mojo::fold_balanced_tree`, generic."""
    var p = len(partials)
    if p == 0:
        return Scalar[dt](0)
    var current = partials.copy()
    while len(current) > 1:
        var width = len(current)
        var pairs = width // 2
        var nxt = List[Scalar[dt]]()
        for q in range(pairs):
            nxt.append(hflush[dt](hflush[dt](current[2 * q]) + hflush[dt](current[2 * q + 1])))
        if width % 2 != 0:
            nxt.append(current[width - 1])
        current = nxt^
    return hflush[dt](current[0])


def host_dot[dt: DType](a: List[Scalar[dt]], b: List[Scalar[dt]], k: Int) -> Scalar[dt]:
    """`identical_gemm` at one cell, `k` terms: leaves of
    `contract_leaf_size(k)`, the tree across them."""
    var leaf = contract_leaf_size(k)
    var partials = List[Scalar[dt]]()
    var p0 = 0
    while p0 < k:
        var p1 = p0 + leaf
        if p1 > k:
            p1 = k
        partials.append(host_leaf_partial[dt](a, b, p0, p1))
        p0 = p1
    return host_fold_tree[dt](partials)


# ---------------------------------------------------------------------------
# The Laplacian on the host
# ---------------------------------------------------------------------------


struct HostLaplacian[dt: DType](Movable):
    """The negated (normalized or plain) Laplacian as a sorted COO with
    row offsets, plus `diag` (sqrt degree, zeros to one; empty when not
    normalized). Mirrors `DeviceCoo` + `diagonal`."""

    var n: Int
    var rows: List[Int32]
    var cols: List[Int32]
    var vals: List[Scalar[Self.dt]]
    var indptr: List[Int32]
    var diag: List[Scalar[Self.dt]]

    def __init__(out self, n: Int):
        self.n = n
        self.rows = List[Int32]()
        self.cols = List[Int32]()
        self.vals = List[Scalar[Self.dt]]()
        self.indptr = List[Int32]()
        self.diag = List[Scalar[Self.dt]]()


def host_laplacian[dt: DType](g: CooGraph, norm_laplacian: Bool) raises -> HostLaplacian[dt]:
    """`create_laplacian` on the host: mark/insert the diagonal, sort, the
    per-row ascending degree fold (DEVIATION 776), `D - A`, then (normalized)
    `diagonal`, `sqrt`, zero-to-one, the symmetric scale, the diagonal set to
    one; then negate. Same order of operations as the device kernels."""
    var n = g.n
    var marked = List[Bool]()
    for _ in range(n):
        marked.append(True)
    for i in range(g.nnz()):
        if g.rows[i] == g.cols[i]:
            marked[Int(g.rows[i])] = False
    var rows = g.rows.copy()
    var cols = g.cols.copy()
    var vals32 = g.vals.copy()
    for idx in range(n):
        if marked[idx]:
            rows.append(Int32(idx))
            cols.append(Int32(idx))
            vals32.append(Float32(0.0))
    var sorted_g = coo_sort(CooGraph(n, rows^, cols^, vals32^))
    refuse_repeated_keys(sorted_g)
    var out = HostLaplacian[dt](n)
    out.rows = sorted_g.rows.copy()
    out.cols = sorted_g.cols.copy()
    out.indptr = sorted_coo_to_csr(sorted_g)
    var nnz = sorted_g.nnz()
    for i in range(nnz):
        out.vals.append(Scalar[dt](sorted_g.vals[i]))
    # degrees, D - A and the normalization through the Laplacian's one body (spectral/lap_cells.mojo, lane w530-t7):
    # the degree in THE degree order (the device lanes kernel's adds), the diagonal's flushed subtraction, sqrt with
    # zero to one, RAFT's symmetric scale; the same cells the device kernels call. Each pass is one item per row or
    # per entry, independent, over the host's workers (lane w530-t7 audit: these were serial loops)
    var degrees = List[Scalar[dt]](length=max(n, 1), fill=Scalar[dt](0))
    var vp = MutPointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(out.vals.unsafe_ptr()))
    var dgp = MutPointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(degrees.unsafe_ptr()))
    var ipp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(out.indptr.unsafe_ptr()))
    var rwp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(out.rows.unsafe_ptr()))
    var clp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(out.cols.unsafe_ptr()))

    def degree_row(r: Int) {imm vp, imm dgp, imm ipp}:
        var lo = Int(ipp[unsafe_offset=r])
        dgp[unsafe_offset=r] = lap_degree[dt](vp, lo, Int(ipp[unsafe_offset=r + 1]) - lo, 1)

    host_parallelize(degree_row, n, nnz + n)

    def d_minus_a(i: Int) {imm vp, imm dgp, imm rwp, imm clp}:
        var r = rwp[unsafe_offset=i]
        if r == clp[unsafe_offset=i]:
            vp[unsafe_offset=i] = lap_diag_value[dt](dgp[unsafe_offset=Int(r)], vp[unsafe_offset=i])
        else:
            vp[unsafe_offset=i] = -vp[unsafe_offset=i]

    host_parallelize(d_minus_a, nnz, nnz)
    if norm_laplacian:
        out.diag = List[Scalar[dt]](length=max(n, 1), fill=Scalar[dt](0))
        var sp = MutPointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(out.diag.unsafe_ptr()))

        def take_diag(i: Int) {imm vp, imm sp, imm rwp, imm clp}:
            if rwp[unsafe_offset=i] == clp[unsafe_offset=i]:
                sp[unsafe_offset=Int(rwp[unsafe_offset=i])] = vp[unsafe_offset=i]  # one diagonal entry per row (refuse_repeated_keys)

        host_parallelize(take_diag, nnz, nnz)

        def sqrt_row(r: Int) {imm sp}:
            sp[unsafe_offset=r] = lap_sqrt_one[dt](sp[unsafe_offset=r])

        host_parallelize(sqrt_row, n, n)

        def scale(i: Int) {imm vp, imm sp, imm rwp, imm clp}:
            if rwp[unsafe_offset=i] == clp[unsafe_offset=i]:
                vp[unsafe_offset=i] = Scalar[dt](1)
            else:
                vp[unsafe_offset=i] = lap_scale_recip[dt](vp[unsafe_offset=i], sp[unsafe_offset=Int(rwp[unsafe_offset=i])], sp[unsafe_offset=Int(clp[unsafe_offset=i])])

        host_parallelize(scale, nnz, nnz)
        if n == 0:
            out.diag = List[Scalar[dt]]()

    def negate(i: Int) {imm vp}:
        vp[unsafe_offset=i] = -vp[unsafe_offset=i]

    host_parallelize(negate, nnz, nnz)
    _ = len(degrees)
    return out^


def host_spmv[dt: DType](L: HostLaplacian[dt], x: List[Scalar[dt]]) -> List[Scalar[dt]]:
    """`spmv_enqueue`'s row fold: under `IDN_SPMV_LANES` the lane order of
    `spectral/spmv_order.mojo` (SPMV_LANES strided `fma` chains from `+0.0`,
    then the fixed pairwise tree); otherwise `spmv_kernel`'s ascending
    chain. Flushed either way. Float32: that row as `_spmv_row`, the rows
    over the host's cores (lane w740)."""
    comptime if dt == DType.float32:
        var y = List[Scalar[dt]](unsafe_uninit_length=L.n)
        var offsets = _I32(unsafe_from_address=Int(L.indptr.unsafe_ptr()))
        var columns = _I32(unsafe_from_address=Int(L.cols.unsafe_ptr()))
        var values = F32Ptr(unsafe_from_address=Int(L.vals.unsafe_ptr()))
        var px = F32Ptr(unsafe_from_address=Int(x.unsafe_ptr()))
        var py = F32Ptr(unsafe_from_address=Int(y.unsafe_ptr()))
        var rows = L.n
        var tasks = max(host_predict_task_count_work(rows, len(L.vals) + rows), 1)
        var chunk = host_predict_chunk(rows, tasks)

        def part(t: Int) {imm offsets, imm columns, imm values, imm px, imm py, imm rows, imm chunk}:
            for r in range(t * chunk, min(t * chunk + chunk, rows)):  # native data loop (this task's rows)
                py.unsafe_store(r, _spmv_row(offsets, columns, values, px, r))

        host_parallelize(part, tasks)
        _ = len(L.vals)  # read through their addresses above
        _ = len(x)
        return y^
    var out = List[Scalar[dt]]()
    comptime if IDN_SPMV_LANES:
        for r in range(L.n):
            var lo = Int(L.indptr[r])
            var hi = Int(L.indptr[r + 1])
            var part = List[Scalar[dt]](length=SPMV_LANES, fill=Scalar[dt](0))
            for l in range(SPMV_LANES):
                var acc = Scalar[dt](0)
                var j = lo + l
                while j < hi:
                    acc = hflush[dt](hfma[dt](L.vals[j], x[Int(L.cols[j])], acc))
                    j += SPMV_LANES
                part[l] = acc
            var w = SPMV_LANES // 2
            while w >= 1:
                for l in range(w):
                    part[l] = hflush[dt](part[l] + part[l + w])
                w = w // 2
            out.append(part[0])
    else:
        for r in range(L.n):
            var acc = Scalar[dt](0)
            for j in range(Int(L.indptr[r]), Int(L.indptr[r + 1])):
                acc = hflush[dt](hfma[dt](L.vals[j], x[Int(L.cols[j])], acc))
            out.append(acc)
    return out^


# ---------------------------------------------------------------------------
# The Lanczos on the host
# ---------------------------------------------------------------------------


struct OracleResult[dt: DType](Movable):
    """Every recorded stage of one host run, in the order the device arm
    records them, so a gate can compare stage by stage."""

    var step_alpha: List[Scalar[Self.dt]]
    var step_beta: List[Scalar[Self.dt]]
    var restart_res: List[Scalar[Self.dt]]
    var restart_ritz: List[Scalar[Self.dt]]
    """`k` Ritz values per restart (restart 0 = the first pass), flat."""
    var restart_sweeps: List[Int32]
    """Jacobi sweeps the projected solve took, one per restart."""
    var ritz: List[Scalar[Self.dt]]
    var ritz_vectors: List[Scalar[Self.dt]]
    var embedding: List[Scalar[Self.dt]]
    var n_out: Int
    var restarts: Int
    var converged: Bool
    var v0: List[Scalar[Self.dt]]
    var diag: List[Scalar[Self.dt]]
    """The Laplacian's `diag` (sqrt degree, zeros to one) when normalized,
    kept for `SpectralClustering(prediction_data=True)`."""

    def __init__(out self):
        self.step_alpha = List[Scalar[Self.dt]]()
        self.step_beta = List[Scalar[Self.dt]]()
        self.restart_res = List[Scalar[Self.dt]]()
        self.restart_ritz = List[Scalar[Self.dt]]()
        self.restart_sweeps = List[Int32]()
        self.ritz = List[Scalar[Self.dt]]()
        self.ritz_vectors = List[Scalar[Self.dt]]()
        self.embedding = List[Scalar[Self.dt]]()
        self.n_out = 0
        self.restarts = 0
        self.converged = False
        self.v0 = List[Scalar[Self.dt]]()
        self.diag = List[Scalar[Self.dt]]()


def _clamp[dt: DType](value: Scalar[dt], thr: Scalar[dt]) -> Scalar[dt]:
    if abs(value) < thr:
        return Scalar[dt](0)
    return value


def _norm2[dt: DType](x: List[Scalar[dt]], n: Int) -> Scalar[dt]:
    return hflush[dt](hsqrt[dt](host_dot[dt](x, x, n)))


def _row[dt: DType](V: List[Scalar[dt]], j: Int, n: Int) -> List[Scalar[dt]]:
    var out = List[Scalar[dt]]()
    for p in range(n):
        out.append(V[j * n + p])
    return out^


#: The BREAKDOWN rule of `spectral/impl/sparse/solver/detail/lanczos.mojo`
#: (DEVIATION 774, lane r17-diffmap-lanczos 2026-12-01), spelled here for the
#: host column: the salt of the fixed breakdown vector and the one refusal's
#: words, which must equal the device file's character for character.
comptime LANCZOS_BREAKDOWN_SALT = UInt64(0xD1B54A32D192ED03)


def lanczos_exhausted_message(rows: Int, n: Int) -> String:
    """`lanczos_exhausted_message`, `lanczos.mojo`: the same words."""
    return (
        "lanczos: the Krylov space is exhausted: no direction is left"
        " orthogonal to the first " + String(rows) + " Lanczos vectors (n = "
        + String(n) + ")"
    )


def lanczos_breakdown_start(seed: UInt64, n: Int) -> List[Float32]:
    """`lanczos_breakdown_kernel`: `lanczos_v0`'s hash, `(top - 2^23) *
    2^-24` (exact)."""
    var out = List[Float32]()
    for i in range(n):
        var z = seed * UInt64(0x9E3779B97F4A7C15) + UInt64(i) + UInt64(1)
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        z = z ^ (z >> 31)
        var top = Int32(UInt32((z >> 40) & UInt64(0xFFFFFF))) - Int32(8388608)
        out.append(Float32(top) * Float32(5.9604644775390625e-08))
    return out^


# THE GEMVS (lane w740, 2026-12-23): in Float32 `gemm_host_rows_into`, the contract's product over the host's cores (bit
# for bit `gemm_oracle`, hence `host_dot`: `check_oracle_dot_is_the_gemm_contract`); the Float64 reference keeps
# `host_dot`, one cell at a time.


@always_inline
def _words[dt: DType](l: List[Scalar[dt]]) -> GhrPtr:
    """A float32 list's words for the product (called where dt is float32; the caller names the list again after)."""
    return GhrPtr(unsafe_from_address=Int(l.unsafe_ptr()))


def _host_take_off[dt: DType](V: List[Scalar[dt]], c: List[Scalar[dt]], mut u: List[Scalar[dt]], rows: Int,
                              n: Int) raises:
    """`u = u - V^T c`: one `rows`-term contract dot per coordinate."""
    comptime if dt == DType.float32:
        var t = List[Scalar[dt]](unsafe_uninit_length=n)
        gemm_host_rows_into(_words(V), _words(c), _words(t), OP_TN, n, 1, rows)
        _ = len(V)  # read through their addresses above
        _ = len(c)
        for p in range(n):
            u[p] = hflush[dt](u[p] - t[p])
    else:
        for p in range(n):
            var col = List[Scalar[dt]]()
            for j in range(rows):
                col.append(V[j * n + p])
            u[p] = hflush[dt](u[p] - host_dot[dt](col, c, rows))


def _host_project_out[dt: DType](V: List[Scalar[dt]], mut u: List[Scalar[dt]], rows: Int,
                                 n: Int) raises -> List[Scalar[dt]]:
    """One pass of the orthogonalization: `uu = V[0..rows) u` (one contract dot per row), `u = u - V^T uu`; answers
    `uu`."""
    var uu = List[Scalar[dt]](length=rows, fill=Scalar[dt](0))
    comptime if dt == DType.float32:
        gemm_host_rows_into(_words(V), _words(u), _words(uu), OP_NT, rows, 1, n)
        _ = len(V)  # read through their addresses above
        _ = len(u)
    else:
        for j in range(rows):
            var vj = _row[dt](V, j, n)
            uu[j] = host_dot[dt](vj, u, n)
    _host_take_off[dt](V, uu, u, rows, n)
    return uu^


def _host_reorth_twice[
    dt: DType
](V: List[Scalar[dt]], mut u: List[Scalar[dt]], rows: Int, n: Int) raises:
    """`_reorth_twice`: `_host_project_out`, twice."""
    for _ in range(2):
        _ = _host_project_out[dt](V, u, rows, n)


def _host_breakdown_vector[
    dt: DType
](mut V: List[Scalar[dt]], j: Int, n: Int) raises:
    """`_breakdown_vector`: V[j + 1] = the fixed vector for slot `j + 1`,
    orthogonalized twice against V[0..j], divided by its norm."""
    var rows = j + 1
    var e32 = lanczos_breakdown_start(LANCZOS_BREAKDOWN_SALT + UInt64(rows), n)
    var w = List[Scalar[dt]]()
    for p in range(n):
        w.append(Scalar[dt](e32[p]))
    _host_reorth_twice[dt](V, w, rows, n)
    var nrm = _norm2[dt](w, n)
    if _clamp[dt](nrm, Scalar[dt](LANCZOS_BETA_CLAMP)) == Scalar[dt](0):
        raise Error(lanczos_exhausted_message(rows, n))
    for p in range(n):
        V[rows * n + p] = hflush[dt](w[p] / nrm)


def _host_lanczos_aux[
    dt: DType
](
    L: HostLaplacian[dt],
    mut V: List[Scalar[dt]],
    mut u: List[Scalar[dt]],
    mut alpha: List[Scalar[dt]],
    mut beta: List[Scalar[dt]],
    start_idx: Int,
    end_idx: Int,
    ncv: Int,
    mut res: OracleResult[dt],
) raises:
    var n = L.n
    var v = _row[dt](V, start_idx, n)
    for i in range(start_idx, end_idx):
        u = host_spmv[dt](L, v)
        var alpha_i = host_dot[dt](v, u, n)
        var prev = (i - 1 + ncv) % ncv
        var b = beta[prev]
        # vv = 0; vv += alpha_i * v; vv += b * V[prev]; u += -1 * vv
        var vv = List[Scalar[dt]]()
        for p in range(n):
            var t = hflush[dt](hfma[dt](alpha_i, v[p], Scalar[dt](0)))
            t = hflush[dt](hfma[dt](b, V[prev * n + p], t))
            vv.append(t)
        for p in range(n):
            u[p] = hflush[dt](hfma[dt](Scalar[dt](-1), vv[p], u[p]))
        # uu[0..i] = V[0..i] u; u = u - V^T uu
        var uu = _host_project_out[dt](V, u, i + 1, n)
        alpha_i = hflush[dt](alpha_i + uu[i])
        alpha_i = _clamp[dt](alpha_i, Scalar[dt](LANCZOS_ALPHA_CLAMP))
        alpha[i] = alpha_i
        # DEVIATION 774 (BREAKDOWN): clamp u, re-orthogonalize a second
        # time (not added to alpha), beta is the norm after it
        for p in range(n):
            u[p] = _clamp[dt](u[p], Scalar[dt](LANCZOS_U_CLAMP))
        _ = _host_project_out[dt](V, u, i + 1, n)
        var beta_i = _clamp[dt](_norm2[dt](u, n), Scalar[dt](LANCZOS_BETA_CLAMP))
        beta[i] = beta_i
        res.step_alpha.append(alpha_i)
        res.step_beta.append(beta_i)
        if i >= end_idx - 1:
            break
        if beta_i == Scalar[dt](0):
            _host_breakdown_vector[dt](V, i, n)
            for p in range(n):
                v[p] = V[(i + 1) * n + p]
            continue
        for p in range(n):
            var val = hflush[dt](u[p] / beta_i)
            v[p] = val
            V[(i + 1) * n + p] = val


def _host_solve_ritz[
    dt: DType
](
    alpha: List[Scalar[dt]],
    beta: List[Scalar[dt]],
    beta_k: List[Scalar[dt]],
    has_beta_k: Bool,
    k: Int,
    which: Int,
    ncv: Int,
    mut eigenvalues_k: List[Scalar[dt]],
    mut eigenvectors_k: List[Scalar[dt]],
) raises -> Int:
    var t = List[Scalar[dt]]()
    for _ in range(ncv * ncv):
        t.append(Scalar[dt](0))
    for i in range(ncv):
        t[i * ncv + i] = alpha[i]
    for row in range(ncv):
        if row < ncv - 1:
            t[row * ncv + (row + 1)] = beta[row]
        if row > 0:
            t[row * ncv + (row - 1)] = beta[row - 1]
    if has_beta_k:
        for tid in range(k):
            t[k * ncv + tid] = beta_k[tid]
            t[tid * ncv + k] = beta_k[tid]
    var evals = List[Scalar[dt]]()
    var evecs = List[Scalar[dt]]()
    var sweeps: Int
    comptime if dt == DType.float32:
        # the host column: the device's round-robin rounds and sign rule
        # (x_decomp/rr_solve.mojo; lanczos_solve_ritz runs them on the
        # device, cgr-decomp 2026-10-03)
        var t32 = List[Float32](capacity=ncv * ncv)
        for i in range(ncv * ncv):
            t32.append(Float32(t[i]))
        var w32 = List[Float32]()
        var v32 = List[Float32]()
        sweeps = host_eigh_rr_sorted(t32, ncv, w32, v32)
        for i in range(ncv):
            evals.append(Scalar[dt](w32[i]))
        for i in range(ncv * ncv):
            evecs.append(Scalar[dt](v32[i]))
    else:
        # the float64 reference keeps the cyclic host Jacobi
        sweeps = symmetric_eig_host[dt](t, ncv, evals, evecs)
    # `lanczos_ritz_slice`, the device's twin, reads the same rule
    var split = lanczos_which_split[dt](evals, ncv, k, which)
    var low = split[0]
    var first = split[1]
    eigenvalues_k.clear()
    eigenvectors_k.clear()
    for c in range(low):
        eigenvalues_k.append(evals[c])
    for c in range(low, k):
        eigenvalues_k.append(evals[first + c])
    for j in range(ncv):
        for c in range(low):
            eigenvectors_k.append(evecs[j * ncv + c])
        for c in range(low, k):
            eigenvectors_k.append(evecs[j * ncv + (first + c)])
    return sweeps


def _host_ritz_vectors[
    dt: DType
](E: List[Scalar[dt]], V: List[Scalar[dt]], k: Int, n: Int, ncv: Int) raises -> List[Scalar[dt]]:
    """`ritz = E^T V`, `k x n`, each cell a `ncv`-term contract dot."""
    comptime if dt == DType.float32:
        var ritz = List[Scalar[dt]](unsafe_uninit_length=k * n)
        gemm_host_rows_into(_words(E), _words(V), _words(ritz), OP_TN, k, n, ncv)
        _ = len(E)  # read through their addresses above
        _ = len(V)
        return ritz^
    var out = List[Scalar[dt]]()
    for c in range(k):
        var ecol = List[Scalar[dt]]()
        for j in range(ncv):
            ecol.append(E[j * k + c])
        for p in range(n):
            var vcol = List[Scalar[dt]]()
            for j in range(ncv):
                vcol.append(V[j * n + p])
            out.append(host_dot[dt](ecol, vcol, ncv))
    return out^


def _host_residual[
    dt: DType
](beta_last: Scalar[dt], E: List[Scalar[dt]], k: Int, ncv: Int, mut beta_k: List[Scalar[dt]]) -> Scalar[dt]:
    beta_k.clear()
    for c in range(k):
        var s = E[(ncv - 1) * k + c]
        beta_k.append(hflush[dt](hfma[dt](beta_last, s, Scalar[dt](0))))
    return hflush[dt](hsqrt[dt](host_dot[dt](beta_k, beta_k, k)))


#: THE COMPONENTS RULE (audit-o1, 2026-12-05; spectral_assignment, the
#: three-component 180-row graph: block 2's embedding column was ~0 and the
#: k-means merged two blocks). A graph with c connected components has a
#: c-fold eigenvalue 0 of its Laplacian (normalized: the vectors D^(1/2) 1_C,
#: plain: 1_C), and a single-vector Krylov space holds ONE direction of a
#: repeated eigenvalue: the Lanczos returned one null vector and the next
#: eigenvalues of single blocks in place of the others. The null space is
#: known exactly, so it is LOCKED: when the graph has two or more
#: components that carry it (normalized: components with an edge; an
#: isolated vertex's row is the identity there; plain: every component, an
#: isolated vertex's row is zero), their min(c, k) null vectors, components
#: in ascending order of their lowest vertex, each orthogonalized twice
#: against the ones before (`_host_reorth_twice`, the breakdown vector's
#: statements; the supports are disjoint, so the dots are 0) and normalized,
#: are V[0..locked). The component labels are integers (each vertex's lowest
#: connected vertex), the same on every column whatever the algorithm: here
#: union-find over the operator's stored off-diagonal nonzeros (serial by
#: nature, O(nnz) once per fit), on the device hook-and-jump rounds
#: (`lanczos_null_lock`). A connected graph locks nothing and keeps every
#: statement and bit; it pays the labeling once per fit.
def host_null_lock[dt: DType](L: HostLaplacian[dt], norm_laplacian: Bool, k: Int) raises -> List[Scalar[dt]]:
    """The locked null vectors (`locked x n`, row-major), empty when fewer
    than two components carry the null space (the rule above)."""
    var n = L.n
    var par = List[Int](length=n, fill=0)
    var has_edge = List[Bool](length=n, fill=False)
    for p in range(n):
        par[p] = p
    for e in range(len(L.vals)):  # serial by nature: union-find over the edges, once per fit
        var r = Int(L.rows[e])
        var c = Int(L.cols[e])
        if r == c or L.vals[e] == Scalar[dt](0):
            continue
        has_edge[r] = True
        has_edge[c] = True
        var a = r
        while par[a] != a:
            a = par[a]
        var b = c
        while par[b] != b:
            b = par[b]
        if a < b:
            par[b] = a
        elif b < a:
            par[a] = b
    for p in range(n):  # roots only point lower: one ascending pass resolves every vertex
        par[p] = par[par[p]]
    var roots = List[Int]()
    for p in range(n):
        if par[p] == p and (has_edge[p] or not norm_laplacian):
            roots.append(p)
    var lock = List[Scalar[dt]]()
    if len(roots) < 2 or k < 1:
        return lock^
    var take = min(len(roots), k)
    lock = List[Scalar[dt]](length=take * n, fill=Scalar[dt](0))
    # one work vector for every locked component, each element written by the component's pass (care-classical
    # 2026-12-08: was a fresh n-word list per component)
    var w = List[Scalar[dt]](length=n, fill=Scalar[dt](0))
    for j in range(take):  # driver-loop: over the locked components (at most k)
        for p in range(n):
            w[p] = (L.diag[p] if norm_laplacian else Scalar[dt](1)) if par[p] == roots[j] else Scalar[dt](0)
        if j > 0:
            _host_reorth_twice[dt](lock, w, j, n)
        var nrm = _norm2[dt](w, n)
        for p in range(n):
            lock[j * n + p] = hflush[dt](w[p] / nrm)
    return lock^


def host_lanczos_smallest[
    dt: DType
](
    L: HostLaplacian[dt],
    k: Int,
    maxIter: Int,
    ncv: Int,
    tol: Scalar[dt],
    which: Int,
    v0: List[Scalar[dt]],
    mut res: OracleResult[dt],
    lock: List[Scalar[dt]],
) raises:
    """`lanczos_smallest` on the host; fills `res.ritz`, `res.ritz_vectors`
    (`k x n`), the per-step scalars, the restart residuals. `lock`: the
    exact null vectors of a graph with several components (`host_null_lock`,
    `locked x n`, orthonormal; empty for a connected graph): they are
    V[0..locked) with alpha = beta = 0 (T decouples there exactly), the start
    vector is orthogonalized twice against them and becomes V[locked], and
    the Lanczos runs from step `locked`; every later step and restart
    re-orthogonalizes against them as against any Lanczos vector. With
    `locked == k` they are the answer (eigenvalue 0) and no step runs.
    Empty `lock`: the old statements exactly. The device twin is
    `lanczos_smallest_dev` with `lanczos_null_lock`."""
    var n = L.n
    var locked = len(lock) // n if n > 0 else 0
    if locked >= k and k > 0:
        res.ritz = List[Scalar[dt]](length=k, fill=Scalar[dt](0))
        res.ritz_vectors = List[Scalar[dt]](length=k * n, fill=Scalar[dt](0))
        for i in range(k * n):
            res.ritz_vectors[i] = lock[i]
        res.restarts = 0
        res.converged = True
        return
    var V = List[Scalar[dt]]()
    for _ in range(ncv * n):
        V.append(Scalar[dt](0))
    for i in range(locked * n):
        V[i] = lock[i]
    var u = v0.copy()
    if locked > 0:
        _host_reorth_twice[dt](V, u, locked, n)
    var v0nrm = _norm2[dt](u, n)
    for p in range(n):
        V[locked * n + p] = hflush[dt](u[p] / v0nrm)
    var alpha = List[Scalar[dt]]()
    var beta = List[Scalar[dt]]()
    for _ in range(ncv):
        alpha.append(Scalar[dt](0))
        beta.append(Scalar[dt](0))
    _host_lanczos_aux[dt](L, V, u, alpha, beta, locked, ncv, ncv, res)
    var eigenvalues_k = List[Scalar[dt]]()
    var E = List[Scalar[dt]]()
    var beta_k = List[Scalar[dt]]()
    for _ in range(k):
        beta_k.append(Scalar[dt](0))
    res.restart_sweeps.append(
        Int32(_host_solve_ritz[dt](alpha, beta, beta_k, False, k, which, ncv, eigenvalues_k, E))
    )
    var ritz = _host_ritz_vectors[dt](E, V, k, n, ncv)
    var r = _host_residual[dt](beta[ncv - 1], E, k, ncv, beta_k)
    res.restart_res.append(r)
    for c in range(k):
        res.restart_ritz.append(eigenvalues_k[c])
    var restarts = 0
    var iter = ncv
    while r > tol and iter < maxIter:
        restarts += 1
        for c in range(k):
            beta[c] = Scalar[dt](0)
            alpha[c] = eigenvalues_k[c]
        for i in range(k * n):
            V[i] = ritz[i]
        # uu = V[0..k) u; u -= V^T uu, twice (DEVIATION 774)
        _host_reorth_twice[dt](V, u, k, n)
        var unrm = _norm2[dt](u, n)
        if _clamp[dt](unrm, Scalar[dt](LANCZOS_BETA_CLAMP)) == Scalar[dt](0):
            _host_breakdown_vector[dt](V, k - 1, n)
        else:
            for p in range(n):
                V[k * n + p] = hflush[dt](u[p] / unrm)
        var vk = _row[dt](V, k, n)
        u = host_spmv[dt](L, vk)
        var alpha_k = host_dot[dt](vk, u, n)
        alpha[k] = alpha_k
        for p in range(n):
            u[p] = hflush[dt](hfma[dt](-alpha_k, V[k * n + p], u[p]))
        _host_take_off[dt](V, beta_k, u, k, n)
        # the residual orthogonalized twice against V[0..k] (DEVIATION 774)
        _host_reorth_twice[dt](V, u, k + 1, n)
        var beta_kk = _clamp[dt](_norm2[dt](u, n), Scalar[dt](LANCZOS_BETA_CLAMP))
        beta[k] = beta_kk
        res.step_alpha.append(alpha_k)
        res.step_beta.append(beta_kk)
        if beta_kk == Scalar[dt](0):
            _host_breakdown_vector[dt](V, k, n)
        else:
            for p in range(n):
                V[(k + 1) * n + p] = hflush[dt](u[p] / beta_kk)
        _host_lanczos_aux[dt](L, V, u, alpha, beta, k + 1, ncv, ncv, res)
        iter += ncv - k
        res.restart_sweeps.append(
            Int32(_host_solve_ritz[dt](alpha, beta, beta_k, True, k, which, ncv, eigenvalues_k, E))
        )
        ritz = _host_ritz_vectors[dt](E, V, k, n, ncv)
        r = _host_residual[dt](beta[ncv - 1], E, k, ncv, beta_k)
        res.restart_res.append(r)
        for c in range(k):
            res.restart_ritz.append(eigenvalues_k[c])
    res.ritz = eigenvalues_k.copy()
    res.ritz_vectors = ritz^
    res.restarts = restarts
    res.converged = r <= tol


def _direct_embedding_eigenpairs[dt: DType](
    lap: HostLaplacian[dt], k: Int, mut res: OracleResult[dt], which: Int = LANCZOS_LA,
) raises:
    var n = lap.n
    var dense = List[Scalar[dt]](length=n * n, fill=Scalar[dt](0))
    var ap = dense.unsafe_ptr()
    var rp = lap.rows.unsafe_ptr()
    var cp = lap.cols.unsafe_ptr()
    var xp = lap.vals.unsafe_ptr()
    def scatter(i: Int) {imm ap, imm rp, imm cp, imm xp, imm n}:
        ap.unsafe_store(Int(rp[unsafe_offset=i]) * n + Int(cp[unsafe_offset=i]), xp[unsafe_offset=i])
    host_parallelize(scatter, len(lap.vals), 4 * len(lap.vals))
    var w = List[Scalar[dt]](length=n, fill=Scalar[dt](0))
    var v = List[Scalar[dt]](length=n * n, fill=Scalar[dt](0))
    comptime if dt == DType.float32:
        # DevExec.eigh_into's host-column implementation, including sign and tie order.
        if eigh_op_sym_host(F32Ptr(unsafe_from_address=Int(ap)), F32Ptr(unsafe_from_address=Int(w.unsafe_ptr())),
                            F32Ptr(unsafe_from_address=Int(v.unsafe_ptr())), n) != 0:
            raise Error("spectral: the symmetric eigensolver did not converge")
    else:
        _ = symmetric_eig_host[dt](dense, n, w, v)
    res.ritz = List[Scalar[dt]](unsafe_uninit_length=k)
    res.ritz_vectors = List[Scalar[dt]](unsafe_uninit_length=k * n)
    var out_v = res.ritz_vectors.unsafe_ptr()
    var out_w = res.ritz.unsafe_ptr()
    var wp = w.unsafe_ptr()
    var vp = v.unsafe_ptr()
    # columns [0, low) of the ascending pairs, then the top k - low (low 0: the k largest)
    var low = lanczos_low_count[dt](w, n, k) if which == LANCZOS_LM_PLUS_ONE else 0
    def gather(i: Int) {imm out_v, imm out_w, imm vp, imm wp, imm n, imm k, imm low}:
        var c = i // n
        out_v.unsafe_store(i, vp[unsafe_offset=(i % n) * n + (c if c < low else c + n - k)])
        if i < k:
            out_w.unsafe_store(i, wp[unsafe_offset=i if i < low else i + n - k])
    host_parallelize(gather, n * k, 16 * n * k)
    res.converged = True
    _ = dense^
    _ = v^
    _ = w^


def oracle_embedding[
    dt: DType
](
    g: CooGraph,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    tolerance: Scalar[dt],
    seed: UInt64,
    which: Int = LANCZOS_LA,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> OracleResult[dt]:
    """`transform_graph` on the host: the Laplacian, the Lanczos with cuVS's
    config (`max_iterations = 10n`, `ncv = min(n - k, max(2k + 1, 20))`,
    `LA`), the division by `diag`, the reversed gather."""
    return oracle_embedding_capped[dt](g, n_components, norm_laplacian, drop_first, tolerance, seed, 0, which, solver)


def _host_block_eigenpairs[dt: DType](L: HostLaplacian[dt], k: Int, tolerance: Float32, seed: UInt64,
                                      norm_laplacian: Bool, mut res: OracleResult[dt]) raises:
    """eigen_solver='lobpcg' (lane w709): spectral/lobpcg.mojo over this host's cores; `res.ritz` / `res.ritz_vectors`
    (k x n) ascending, as the Lanczos leaves them. The device twin: `lobpcg_eigenpairs_device`. `dt` is float32 (the
    caller's compile-time branch): the operator's values are read at their address."""
    var n = L.n
    var diag = List[Float32](capacity=len(L.diag))
    for p in range(len(L.diag)):  # native data loop (one copy of n words, once per fit)
        diag.append(Float32(L.diag[p]))
    var ops = LobpcgHostOps(n, len(L.vals), Int(L.indptr.unsafe_ptr()), Int(L.cols.unsafe_ptr()),
        Int(L.vals.unsafe_ptr()), diag, 3 * (k + 1))
    var values = List[Float32]()
    var status = lobpcg_largest(ops, n, k, tolerance, seed, norm_laplacian, values)
    res.converged = status.converged
    res.ritz = List[Scalar[dt]](capacity=k)
    for c in range(k):  # small-loop(the k eigenvalues)
        res.ritz.append(Scalar[dt](values[c]))
    res.ritz_vectors = List[Scalar[dt]](unsafe_uninit_length=k * n)
    unsafe_memcpy(dest=F32Ptr(unsafe_from_address=Int(res.ritz_vectors.unsafe_ptr())),
                  src=F32Ptr(unsafe_from_address=Int(ops.buffers[LOB_S].unsafe_ptr()) + 4 * (2 * k + 3) * n),
                  count=k * n)
    _ = ops^
    _ = len(L.vals)  # the operator, read through its addresses
    _ = len(L.indptr)
    _ = len(L.cols)


def _host_embedding_signs[dt: DType](mut res: OracleResult[dt], n: Int):
    """scikit-learn's signs (lane w709; the device's `embedding_sign_kernel`): each embedding column's entry of the
    largest size is positive, and the Ritz vector it came from takes the same sign. One column a task. `dt` is float32
    (the caller's compile-time branch)."""
    var n_out = res.n_out
    var emb = F32Ptr(unsafe_from_address=Int(res.embedding.unsafe_ptr()))
    var vecs = F32Ptr(unsafe_from_address=Int(res.ritz_vectors.unsafe_ptr()))

    def column(c: Int) {imm emb, imm vecs, imm n, imm n_out}:
        if absmax_sign_cell(emb, c, n, n_out, True) < Float32(0):
            var source = (n_out - 1 - c) * n
            for p in range(n):  # native data loop (one column)
                emb.unsafe_store(p * n_out + c, -emb.unsafe_load(p * n_out + c))
                vecs.unsafe_store(source + p, -vecs.unsafe_load(source + p))

    host_parallelize(column, n_out, n * n_out)
    _ = len(res.embedding)  # written through the addresses above
    _ = len(res.ritz_vectors)


def oracle_embedding_capped[
    dt: DType
](
    g: CooGraph,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    tolerance: Scalar[dt],
    seed: UInt64,
    max_restarts: Int,
    which: Int = LANCZOS_LA,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> OracleResult[dt]:
    """`oracle_embedding` with the device's restart bound
    (`compute_eigenpairs_status_device`): `max_restarts > 0` makes
    `max_iterations = min(10 n, ncv + max_restarts (ncv - k))`; `0` is
    cuVS's `10 n`. `res.converged` and the last `res.restart_res` say how
    the solve ended, the words the device's `LanczosStatus` carries."""
    var n = g.n
    var k = n_components
    if n - k <= 0:
        raise Error("Please set `ncv` to a value in (0, n_samples)")
    var ncv_hi = 2 * k + 1
    if ncv_hi < 20:
        ncv_hi = 20
    var ncv = n - k
    if ncv_hi < ncv:
        ncv = ncv_hi
    # Small n: cuVS's min(n - k, max(2k + 1, 20)) leaves no Krylov room
    # past k + 1 when n <= 2k + 1 (cuVS refuses those shapes). The full
    # space, ncv = n, is exact after one build and takes every n > k + 1,
    # as scikit-learn's eigensolvers do on a handful of rows.
    if ncv <= k + 1 and n > k + 1:
        ncv = n
    var L = host_laplacian[dt](g, norm_laplacian)
    var res = OracleResult[dt]()
    res.diag = L.diag.copy()
    var block = solver == SPECTRAL_SOLVER_LOBPCG
    if k >= 1 and (k == n - 1 or (block and lobpcg_direct(n, k))):
        _direct_embedding_eigenpairs[dt](L, k, res, which)
    elif block:
        comptime if dt == DType.float32:
            _host_block_eigenpairs[dt](L, k, Float32(tolerance), seed, norm_laplacian, res)
        else:
            raise Error("oracle: LOBPCG has no float64 reference arm")
    else:
        var v0_32 = lanczos_v0(seed, n)
        var v0 = List[Scalar[dt]]()
        for i in range(n):
            v0.append(Scalar[dt](v0_32[i]))
        res.v0 = v0.copy()
        var max_iterations = 10 * n
        if max_restarts > 0:
            var cap = ncv + max_restarts * (ncv - k)
            if cap < max_iterations:
                max_iterations = cap
        var lock = host_null_lock[dt](L, norm_laplacian, k)
        host_lanczos_smallest[dt](L, k, max_iterations, ncv, tolerance, which, v0, res, lock)
    var vecs = res.ritz_vectors.copy()
    if norm_laplacian:
        for c in range(k):
            for p in range(n):
                vecs[c * n + p] = hflush[dt](vecs[c * n + p] / L.diag[p])
    var n_out = k - 1 if drop_first else k
    res.n_out = n_out
    res.embedding.clear()
    for p in range(n):
        for c_out in range(n_out):
            var src = n_out - 1 - c_out
            res.embedding.append(vecs[src * n + p])
    if solver != SPECTRAL_SOLVER_RAW and n_out > 0:
        comptime if dt == DType.float32:
            _host_embedding_signs[dt](res, n)
    return res^


# ---------------------------------------------------------------------------
# The spectral clustering FIT on the host (workstream E batch 2)
# ---------------------------------------------------------------------------
#
# `spectral/impl/cluster/detail/spectral.mojo::fit_predict_dataset` then
# `fit_predict_graph`, restated: `create_connectivity_graph`
# (`spectral/impl/preprocessing/detail/spectral_embedding.mojo:130`) is
# the host k-NN self-join (`core/knn_host_predict.mojo::host_knn_search`
# at L2SqrtExpanded, the row itself its first neighbor), the `(i,
# neighbor, 1.0)` COO, `coo_symmetrize_kernel` (`spectral/impl/sparse/
# linalg/detail/symmetrize.mojo:44`, one row segment at a time over the
# row-sorted input, the transposed lookup, `ftz(0.5 * ftz(a + b))`, the
# two writes into a zero-filled `2 * nnz` output), `coo_sort` and
# `coo_remove_scalar(0)`; then `oracle_embedding` (the host oracle above,
# `norm_laplacian` true, `drop_first` false, the seed); then k-means on
# the row-major embedding exactly as `fit_predict_graph` sets it up:
# `plan_sum_scale` over the embedding, `choose_scale(n, n)` for the
# weights, unit weights, `KMeansParams.default()` with `n_clusters`,
# `INIT_KMEANS_PLUS_PLUS`, L2 expanded, the seed, `n_init` and
# `oversampling_factor = 0.0` (the classic sequential k-means++), through
# `cluster/host/kmeans_oracle.mojo::host_fit_main`, then `predict`'s fresh
# assignment with the row norms `spectral.mojo` computes (`take_sqrt` 0).
#
# THE NEGATIVE CONTROL. `-D MOJOLEARN_HOST_SABOTAGE=1` hands the k-means
# `seed + 1`, a different restart draw on every fixture, on top of the
# core family's extra unit per quantized cell that `host_fit_main`
# carries. Read back by `metrics_host_sabotage`.


def host_coo_symmetrize(g_in: CooGraph) -> CooGraph:
    """`coo_symmetrize_kernel` over every row of the ROW-SORTED `g_in`
    (module comment above): the RAW `2 * nnz` output with its zero slots,
    as theirs returns it."""
    var n = g_in.n
    var nnz = g_in.nnz()
    var row_ind = sorted_coo_to_csr(g_in)
    var out_n = 2 * nnz if nnz > 0 else 1
    var orows = List[Int32](length=out_n, fill=Int32(0))
    var ocols = List[Int32](length=out_n, fill=Int32(0))
    var ovals = List[Float32](length=out_n, fill=Float32(0.0))
    for row in range(n):
        var start_idx = Int(row_ind[row])
        var stop_idx = Int(row_ind[row + 1])
        var row_nnz = 0
        var out_start_idx = start_idx * 2
        for idx in range(0, stop_idx - start_idx):
            var cur_row = g_in.rows[start_idx + idx]
            var cur_col = g_in.cols[start_idx + idx]
            var cur_val = g_in.vals[start_idx + idx]
            var lookup_row = Int(cur_col)
            var t_start = Int(row_ind[lookup_row])
            var t_stop = Int(row_ind[lookup_row + 1])
            var transpose = Float32(0.0)
            var found_match = False
            for t_idx in range(t_start, t_stop):
                if g_in.cols[t_idx] == cur_row and g_in.rows[t_idx] == cur_col:
                    transpose = g_in.vals[t_idx]
                    found_match = True
                    break
            var res = ftz(Float32(0.5) * ftz(cur_val + transpose))
            if (not found_match) and cur_val != Float32(0.0):
                orows[out_start_idx + row_nnz] = cur_col
                ocols[out_start_idx + row_nnz] = cur_row
                ovals[out_start_idx + row_nnz] = res
                row_nnz += 1
            if res != Float32(0.0):
                orows[out_start_idx + row_nnz] = cur_row
                ocols[out_start_idx + row_nnz] = cur_col
                ovals[out_start_idx + row_nnz] = res
                row_nnz += 1
    # the device reads back exactly 2 * nnz slots
    var rows2 = List[Int32]()
    var cols2 = List[Int32]()
    var vals2 = List[Float32]()
    for i in range(2 * nnz):
        rows2.append(orows[i])
        cols2.append(ocols[i])
        vals2.append(ovals[i])
    return CooGraph(n, rows2^, cols2^, vals2^)


def host_create_connectivity_graph(
    dataset: List[Float32], n_samples: Int, n_features: Int, k_search: Int
) raises -> CooGraph:
    """`create_connectivity_graph` (module comment above): the refusals in
    its words, the k-NN self-join, the COO, symmetrize, sort, drop zeros."""
    if n_samples <= 0 or n_features <= 0:
        raise Error("spectral: dataset must be n_samples x n_features with both positive")
    if len(dataset) != n_samples * n_features:
        raise Error("spectral: dataset length does not match n_samples x n_features")
    if k_search < 1 or k_search > n_samples:
        raise Error(
            "spectral: n_neighbors=" + String(k_search)
            + " must satisfy 1 <= n_neighbors <= n_samples (" + String(n_samples) + ")"
        )
    for i in range(len(dataset)):
        var x = dataset[i]
        if not isfinite(x):
            raise Error(
                "spectral: dataset has a non-finite value at index " + String(i)
                + " -- refused by name (a NaN may not reach a card)"
            )
    var nnz = n_samples * k_search
    var dist = List[Float32](length=nnz, fill=Float32(0.0))
    var idx = List[UInt32](length=nnz, fill=UInt32(0))
    # brute_force (L2SqrtExpanded), dataset against itself
    seam_host_knn_search(
        dataset, n_samples, dataset, n_samples, n_features, k_search,
        KNN_HOST_METRIC_FROM_IS_SQRT, True, dist, idx,
    )
    var rows = List[Int32]()
    var cols = List[Int32]()
    var vals = List[Float32]()
    for e in range(nnz):
        rows.append(Int32(e // k_search))
        cols.append(Int32(idx[e]))
        vals.append(Float32(1.0))
    var knn = CooGraph(n_samples, rows^, cols^, vals^)
    var sym_raw = host_coo_symmetrize(knn)
    var sym_sorted = coo_sort(sym_raw)
    return coo_remove_scalar(sym_sorted, Float32(0.0))


def host_spectral_config_validate(
    n_init: Int, n_neighbors: Int, eigen_tol: Float32
) raises:
    """`_config`'s refusals, `spectral/estimator.mojo`, in its words."""
    if n_init < 1:
        raise Error(
            "spectral clustering: n_init must be at least 1, got "
            + String(n_init)
        )
    if n_neighbors < 1:
        raise Error(
            "spectral clustering: n_neighbors must be at least 1, got "
            + String(n_neighbors)
        )
    if not (eigen_tol > Float32(0.0)):
        raise Error(
            "spectral clustering: eigen_tol must be positive, got "
            + String(eigen_tol)
        )


def host_spectral_fit_predict_graph(
    graph: CooGraph,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
) raises -> Int:
    """`host_spectral_fit_predict_graph_keep` keeping nothing."""
    var state = SpectralPredictionState()
    return host_spectral_fit_predict_graph_keep(
        graph, n_clusters, n_components, n_init, eigen_tol, seed, labels,
        embedding_out, state, False,
    )


def host_spectral_fit_predict_graph_keep(
    graph: CooGraph,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`fit_predict_graph_keep` (module comment above). Returns `n_out`.
    With `keep`, `state` receives copies of the Ritz values, the undivided
    Ritz vectors, `diag` and the final centroids (lane/spectral-predict)."""
    var n_samples = graph.n
    if n_clusters < 1 or n_clusters > n_samples:
        raise Error(
            "spectral clustering: n_clusters=" + String(n_clusters)
            + " must satisfy 1 <= n_clusters <= n_samples"
        )
    var res = oracle_embedding[DType.float32](
        graph, n_components, True, False, eigen_tol, seed, solver=solver
    )
    var n_out = res.n_out
    if keep:
        spectral_keep_embedding_order(res.ritz, res.ritz_vectors, n_components, n_samples, state)
        state.diag = res.diag.copy()
    embedding_out.clear()
    for i in range(len(res.embedding)):
        embedding_out.append(res.embedding[i])
    var n_features = n_out
    var sum_scale = host_plan_sum_scale(embedding_out, n_samples, n_features)
    var weight_scale = choose_scale(Float64(n_samples), n_samples)
    var ones = List[Float32](length=n_samples, fill=Float32(1.0))
    var centroids = List[Float32](length=n_clusters * n_features, fill=Float32(0.0))
    var u_labels = List[UInt32](length=n_samples, fill=UInt32(0))
    var kmeans_seed = seed
    comptime if SPECTRAL_ORACLE_HOST_SABOTAGE:
        # THE SABOTAGE ARM: a different restart draw. Wrong on purpose; see
        # SPECTRAL_ORACLE_HOST_SABOTAGE.
        kmeans_seed = seed + UInt64(1)
    var trace = KMeansHostTrace()
    _ = host_fit_main(
        embedding_out, n_samples, n_features, ones, n_clusters, centroids,
        u_labels, INIT_KMEANS_PLUS_PLUS, kmeans_seed, n_init, 300, Float64(1e-4),
        METRIC_L2_EXPANDED, Float64(0.0), Float32(sum_scale),
        Float32(weight_scale), trace, String("spectral."),
    )
    if keep:
        state.centroids = centroids.copy()
    # kmeans::fit_predict's fresh assignment, with the row norms
    # spectral.mojo computes (take_sqrt 0, the L2 expanded metric)
    var x_norm = host_row_norms(embedding_out, n_samples, n_features, False)
    var c_norm = host_row_norms(centroids, n_clusters, n_features, False)
    var min_dist = List[Float32](length=n_samples, fill=Float32(0.0))
    host_assign(
        embedding_out, n_samples, x_norm, centroids, n_clusters, c_norm,
        n_features, False, u_labels, min_dist,
    )
    labels.clear()
    for i in range(n_samples):
        labels.append(Int32(u_labels[i]))
    return n_out


# TOMBSTONE: host_spectral_fit_predict_dataset (its only callers were the deleted by-name spectral exports) deleted 2026-11-23 on lane/sab-host-missed-cls; code recoverable at 4519097d38.


def host_spectral_fit_predict_dataset_keep(
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`spectral_fit_predict_dataset_host`, `spectral/estimator.mojo`, then
    `fit_predict_dataset` (module comment above). Returns `n_out`."""
    if n_samples <= 0 or n_features <= 0:
        raise Error(
            "spectral clustering: X must be n_samples x n_features with both"
            " positive, got " + String(n_samples) + " x " + String(n_features)
        )
    if len(dataset) < n_samples * n_features:
        raise Error(
            "spectral clustering: X holds " + String(len(dataset))
            + " floats, needs " + String(n_samples * n_features)
        )
    host_spectral_config_validate(n_init, n_neighbors, eigen_tol)
    var graph = host_create_connectivity_graph(
        dataset, n_samples, n_features, n_neighbors
    )
    return host_spectral_fit_predict_graph_keep(
        graph, n_clusters, n_components, n_init, eigen_tol, seed, labels,
        embedding_out, state, keep, solver,
    )


def host_validate_connectivity_coo(
    rows: List[Int32],
    cols: List[Int32],
    vals: List[Float32],
    n_samples: Int,
    n_components: Int,
) raises:
    """The device path's refusals on a given COO, in its words:
    `transform_graph`'s non-finite and negative values,
    `compute_graph_laplacian`'s index range and the Lanczos entry's shape
    (`host_spectral_fit_predict_coo_keep` names the files)."""
    var nnz = len(vals)
    for i in range(nnz):
        var v = vals[i]
        if not isfinite(v):
            raise Error(
                "spectral: connectivity_graph has a non-finite value at entry "
                + String(i) + " -- refused by name"
            )
        if v < Float32(0.0):
            raise Error(
                "spectral: connectivity_graph has a negative value at entry "
                + String(i) + " -- refused by name (sqrt of a negative degree is NaN in theirs)"
            )
    for i in range(nnz):
        var r = Int(rows[i])
        var c = Int(cols[i])
        if r < 0 or r >= n_samples or c < 0 or c >= n_samples:
            raise Error(
                "connectivity_graph: entry " + String(i) + " has (row, col) = ("
                + String(r) + ", " + String(c) + ") outside [0, "
                + String(n_samples) + ")"
            )
    if n_components < 1 and n_samples > n_components:
        raise Error(
            "lanczos: need 1 <= n_components < n, got " + String(n_components)
            + " for n=" + String(n_samples)
        )


# TOMBSTONE: host_spectral_fit_predict_coo (its only callers were the deleted by-name spectral exports) deleted 2026-11-23 on lane/sab-host-missed-cls; code recoverable at 4519097d38.


def host_spectral_fit_predict_coo_keep(
    rows: List[Int32],
    cols: List[Int32],
    vals: List[Float32],
    n_samples: Int,
    n_clusters: Int,
    n_components: Int,
    n_init: Int,
    n_neighbors: Int,
    eigen_tol: Float32,
    seed: UInt64,
    mut labels: List[Int32],
    mut embedding_out: List[Float32],
    mut state: SpectralPredictionState,
    keep: Bool,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`spectral_fit_predict_graph_host`, `spectral/estimator.mojo:189`, then
    `fit_predict_graph` (the spectral-precomputed lane, 2026-09-14): the
    affinity graph is GIVEN as COO triples, so no k-NN runs and
    `n_neighbors` is validated and read by nobody. Returns `n_out`.

    The refusals are the device path's, in its words: the estimator's
    three and `_config`'s, `fit_predict_graph`'s `n_clusters` (inside
    `host_spectral_fit_predict_graph`), `transform_graph`'s non-finite and
    negative value refusals (`spectral/impl/preprocessing/detail/
    spectral_embedding.mojo:328-339`), `compute_graph_laplacian`'s index
    range (`spectral/impl/sparse/linalg/detail/laplacian.mojo:183-191`),
    and the solver's component count. With fewer eigenpairs than rows,
    `oracle_embedding` can choose its basis from the input size. The repeated-key refusal is `host_laplacian`'s. The one order
    difference: the device reaches the repeated-key refusal before the
    Lanczos shape refusal, the host after, so an input wrong in both ways
    names the other one first. No value moves.

    The arithmetic is `host_spectral_fit_predict_graph` on a `CooGraph` of
    copies, exactly as the device entry builds its graph; the sabotage
    arms (`seed + 1` for the recluster, the extra quantized unit in
    `host_fit_main`) are reached on this path as on the dataset one."""
    if n_samples <= 0:
        raise Error(
            "spectral clustering: n_samples must be positive, got "
            + String(n_samples)
        )
    var nnz = len(vals)
    if nnz <= 0:
        raise Error(
            "spectral clustering: the connectivity graph has no entries"
        )
    if len(rows) != nnz or len(cols) != nnz:
        raise Error(
            "spectral clustering: rows, cols and vals must be the same"
            " length, got " + String(len(rows)) + ", " + String(len(cols))
            + ", " + String(nnz)
        )
    host_spectral_config_validate(n_init, n_neighbors, eigen_tol)
    if n_clusters < 1 or n_clusters > n_samples:
        raise Error(
            "spectral clustering: n_clusters=" + String(n_clusters)
            + " must satisfy 1 <= n_clusters <= n_samples"
        )
    host_validate_connectivity_coo(rows, cols, vals, n_samples, n_components)
    var r_copy = rows.copy()
    var c_copy = cols.copy()
    var v_copy = vals.copy()
    var graph = CooGraph(n_samples, r_copy^, c_copy^, v_copy^)
    return host_spectral_fit_predict_graph_keep(
        graph, n_clusters, n_components, n_init, eigen_tol, seed, labels,
        embedding_out, state, keep, solver,
    )


# ---------------------------------------------------------------------------
# SpectralEmbedding on the host (lane/expose-spectral-embedding, 2026-09-20)
# ---------------------------------------------------------------------------
#
# `spectral/impl/spectral_embedding.mojo::transform` and
# `transform_connectivity` restated: the connectivity graph above (dataset
# arm only), then `oracle_embedding` at cuVS's default tolerance `1e-5`,
# with `norm_laplacian` and `drop_first` the caller's. No k-means runs, so
# the negative control is its own: `-D MOJOLEARN_HOST_SABOTAGE=1` negates
# embedding column 0.

comptime SPECTRAL_EMBEDDING_TOLERANCE = Float32(1e-5)


def _host_embedding_from_graph(
    graph: CooGraph,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding_out: List[Float32],
    tolerance: Float32 = SPECTRAL_EMBEDDING_TOLERANCE,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    var res = oracle_embedding[DType.float32](
        graph, n_components, norm_laplacian, drop_first,
        tolerance, seed, solver=solver,
    )
    var n_out = res.n_out
    embedding_out.clear()
    for i in range(len(res.embedding)):
        embedding_out.append(res.embedding[i])
    comptime if SPECTRAL_ORACLE_HOST_SABOTAGE:
        # THE SABOTAGE ARM: column 0 negated. Wrong on purpose.
        for p in range(graph.n):
            embedding_out[p * n_out] = -embedding_out[p * n_out]
    return n_out


def host_spectral_embedding_dataset(
    dataset: List[Float32],
    n_samples: Int,
    n_features: Int,
    n_components: Int,
    n_neighbors: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding_out: List[Float32],
    tolerance: Float32 = SPECTRAL_EMBEDDING_TOLERANCE,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`spectral_embedding_dataset_host`, `spectral/estimator.mojo`, on the
    host. `n_components` is the Lanczos count (the caller's plus one when
    `drop_first`). Returns `n_out`."""
    var graph = host_create_connectivity_graph(
        dataset, n_samples, n_features, n_neighbors
    )
    host_validate_connectivity_coo(
        graph.rows, graph.cols, graph.vals, n_samples, n_components
    )
    return _host_embedding_from_graph(
        graph, n_components, norm_laplacian, drop_first, seed, embedding_out,
        tolerance, solver,
    )


def host_spectral_embedding_coo(
    rows: List[Int32],
    cols: List[Int32],
    vals: List[Float32],
    n_samples: Int,
    n_components: Int,
    norm_laplacian: Bool,
    drop_first: Bool,
    seed: UInt64,
    mut embedding_out: List[Float32],
    tolerance: Float32 = SPECTRAL_EMBEDDING_TOLERANCE,
    solver: Int = SPECTRAL_SOLVER_RAW,
) raises -> Int:
    """`spectral_embedding_graph_host`, `spectral/estimator.mojo`, on the
    host: the affinity graph is GIVEN as COO triples, its diagonal entries
    dropped first. Returns `n_out`."""
    if n_samples <= 0:
        raise Error(
            "spectral embedding: n_samples must be positive, got "
            + String(n_samples)
        )
    var nnz = len(vals)
    if nnz <= 0:
        raise Error("spectral embedding: the connectivity graph has no entries")
    if len(rows) != nnz or len(cols) != nnz:
        raise Error(
            "spectral embedding: rows, cols and vals must be the same"
            " length, got " + String(len(rows)) + ", " + String(len(cols))
            + ", " + String(nnz)
        )
    host_validate_connectivity_coo(rows, cols, vals, n_samples, n_components)
    var r_copy = rows.copy()
    var c_copy = cols.copy()
    var v_copy = vals.copy()
    var graph = coo_remove_diagonal(CooGraph(n_samples, r_copy^, c_copy^, v_copy^))
    return _host_embedding_from_graph(
        graph, n_components, norm_laplacian, drop_first, seed, embedding_out,
        tolerance, solver,
    )


# ---------------------------------------------------------------------------
# The diffusion map on the host (lane sc-graph-1, 2026-11-28)
# ---------------------------------------------------------------------------
#
# `spectral_diffmap_graph_host` (spectral/estimator.mojo) restated: W's
# diagonal dropped, W's Laplacian (`host_laplacian`, negated: the diagonal
# holds -q, the rest w), the density normalization of
# `spectral/diffmap_words.mojo` on that canonical COO (its zero diagonal
# entries kept), then `oracle_embedding` on K with `norm_laplacian` true and
# `drop_first` false: the same Laplacian, Lanczos and Ritz pairs as the
# device arm. `-D MOJOLEARN_HOST_SABOTAGE=1` negates eigenvector column 0.


def host_spectral_diffmap_coo(
    var rows: List[Int32],
    var cols: List[Int32],
    var vals: List[Float32],
    n_samples: Int,
    n_comps: Int,
    seed: UInt64,
    mut eigenvectors: List[Float32],
    mut eigenvalues: List[Float32],
    tolerance: Float32 = SPECTRAL_EMBEDDING_TOLERANCE,
) raises -> Int:
    """The host column of `spectral_diffmap_graph_host`. Returns
    `n_comps`."""
    if n_samples <= 0:
        raise Error("diffusion map: n_samples must be positive, got " + String(n_samples))
    var nnz = len(vals)
    if nnz <= 0:
        raise Error("diffusion map: the connectivity graph has no entries")
    if len(rows) != nnz or len(cols) != nnz:
        raise Error(
            "diffusion map: rows, cols and vals must be the same length, got " + String(len(rows)) + ", "
            + String(len(cols)) + ", " + String(nnz)
        )
    host_validate_connectivity_coo(rows, cols, vals, n_samples, n_comps)
    # lane perf-leftovers-1: the caller's owned lists move into the graph (the copy of each is gone)
    var graph = coo_remove_diagonal(CooGraph(n_samples, rows^, cols^, vals^))
    var lw = host_laplacian[DType.float32](graph, False)
    var n = n_samples
    var m = len(lw.vals)
    var q = List[Float32](length=n, fill=Float32(0))
    var kv = List[Float32](length=max(m, 1), fill=Float32(0))
    var qp = q.unsafe_ptr()
    var kp = kv.unsafe_ptr()
    var rp = lw.rows.unsafe_ptr()
    var cp = lw.cols.unsafe_ptr()
    var vp = lw.vals.unsafe_ptr()
    def degree(i: Int) {imm qp, imm rp, imm cp, imm vp}:
        if rp[unsafe_offset=i] == cp[unsafe_offset=i]:
            qp.unsafe_store(Int(rp[unsafe_offset=i]), -vp[unsafe_offset=i])
    host_parallelize(degree, m, 4 * m)
    def density(i: Int) {imm qp, imm kp, imm rp, imm cp, imm vp}:
        var r = Int(rp[unsafe_offset=i])
        var c = Int(cp[unsafe_offset=i])
        if r == c:
            kp.unsafe_store(i, Float32(0))
        else:
            kp.unsafe_store(i, diffmap_density_value(vp[unsafe_offset=i], qp[unsafe_offset=r], qp[unsafe_offset=c]))
    host_parallelize(density, m, 32 * m)
    var kr = lw.rows.copy()
    var kc = lw.cols.copy()
    var k_graph = CooGraph(n, kr^, kc^, kv^)
    var res = oracle_embedding[DType.float32](k_graph, n_comps, True, False, tolerance, seed, LANCZOS_LM_PLUS_ONE)
    var k = n_comps
    eigenvalues = List[Float32](capacity=k)
    for c in range(k):  # small-loop(the n_comps eigenvalues): 1 + the Ritz value, decreasing
        eigenvalues.append(diffmap_eigenvalue(res.ritz[k - 1 - c]))
    eigenvectors = List[Float32](length=n * k, fill=Float32(0))
    var ep = eigenvectors.unsafe_ptr()
    var wp = res.ritz_vectors.unsafe_ptr()
    def gather(i: Int) {imm ep, imm wp, imm n, imm k}:
        var p = i // k
        var c = i - p * k
        ep.unsafe_store(i, wp[unsafe_offset=(k - 1 - c) * n + p])
    host_parallelize(gather, n * k, 16 * n * k)
    comptime if SPECTRAL_ORACLE_HOST_SABOTAGE:
        # THE SABOTAGE ARM: eigenvector column 0 negated. Wrong on purpose.
        for p in range(n):
            eigenvectors[p * k] = -eigenvectors[p * k]
    _ = q^
    _ = lw^
    _ = res^
    return k


# ---------------------------------------------------------------------------
# The diffusion pseudotime on the host (lane sc-dpt-1, 2026-11-28)
# ---------------------------------------------------------------------------
#
# `spectral_dpt_host` (spectral/estimator.mojo) restated: the same `dpt_*` words of `spectral/diffmap_words.mojo`
# per cell, split across the host's cores; the scale is the maximum of DPT_HOST_PARTS fixed chunks of cells, each
# chunk's running maximum on one task, folded in chunk order (a maximum is exact in any grouping: the device's
# word); then the scale per cell, split across the cores.

#: The fixed chunks of the host column's maximum (cells split as evenly as `ceil(n / parts)` allows).
comptime DPT_HOST_PARTS = 64


def host_spectral_dpt(
    eigenvalues: Int,
    eigenvectors: Int,
    n_samples: Int,
    stride: Int,
    n_dcs: Int,
    root: Int,
    mut pseudotime: List[Float32],
    mut scale: List[Float32],
) raises -> Int:
    """The host column of `spectral_dpt_host`. Returns 1."""
    var n = n_samples
    var pp: DptPtr = f32_ptr(eigenvectors).unsafe_origin_cast[MutAnyOrigin]()
    var lp: DptPtr = f32_ptr(eigenvalues).unsafe_origin_cast[MutAnyOrigin]()
    pseudotime = List[Float32](length=n, fill=Float32(0))
    var dp: DptPtr = pseudotime.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    # the components' coefficients once per call, as the device arm forms them (`dpt_weights`)
    var w_host = dpt_weights(lp, n_dcs)
    var wp: DptPtr = w_host.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def distance(x: Int) {imm pp, imm lp, imm wp, imm dp, imm stride, imm n_dcs, imm root}:
        dp.unsafe_store(x, dpt_distance_cell(pp, lp, wp, stride, n_dcs, root, x))

    host_parallelize(distance, n, 4 * n * n_dcs)
    _ = len(w_host)  # read by every task above
    var parts = min(DPT_HOST_PARTS, n)
    var chunk = (n + parts - 1) // parts
    var partial = List[Float32](length=parts, fill=DPT_NO_SCALE)
    var mp: DptPtr = partial.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def chunk_max(c: Int) {imm dp, imm mp, imm chunk, imm n}:
        var m = DPT_NO_SCALE
        var hi = min(n, (c + 1) * chunk)
        for x in range(c * chunk, hi):  # the chunk's cells, ascending
            m = dpt_max_step(m, dp[unsafe_offset=x])
        mp.unsafe_store(c, m)

    host_parallelize(chunk_max, parts, 2 * n)
    var m = DPT_NO_SCALE
    for c in range(parts):  # driver-loop: over the DPT_HOST_PARTS fixed chunks, in order
        m = dpt_max_pair(m, partial[c])

    def scaled(x: Int) {imm dp, imm m}:
        dp.unsafe_store(x, dpt_scale(dp[unsafe_offset=x], m))

    host_parallelize(scaled, n, 8 * n)
    scale = List[Float32](length=1, fill=m)
    _ = partial^
    return 1
