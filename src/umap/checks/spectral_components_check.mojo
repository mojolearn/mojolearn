# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP spectral initialization with connected components (lane
sc-ann-1-spectral, 2026-11-27): native checks on hand-sized graphs.

THE COMPONENT START IS OPT-IN (lane umap-optin-1, 2026-11-28: the public
`init="multi_component"`, `UMAPParams.spectral_components`). Cases 1 to 3
call its two forms directly (`spectral_initialize_device_coo_report`,
`host_spectral_initialize_report`), so they reach it as before; case 2 also
holds the DEFAULT start (`spectral_initialize_device_coo`) to the previous
route's bits; case 5 sets the option on the fit itself, on both columns.

1. TWO COMPONENTS (the even and the odd vertices of a 32-vertex graph, so
   the grouping is exercised): the report says two components, both solved,
   none fallen back; every cell finite; the components' means in the first
   coordinate are apart (centroids at +-e_0); the host column
   (`host_spectral_initialize_report`) gives the same bits.
2. ONE COMPONENT (the same graph with one bridging edge pair): the report
   says one component; the embedding has the bits of the previous route
   (`transform_device_coo_device` at cuVS's bound, then the post-pass), so a
   connected graph that converges inside the restart bound is unchanged;
   the host column agrees.
3. FALLBACK, under `-D MOJOLEARN_UMAP_SPECTRAL_SABOTAGE_SOLVE`: every solve
   counts as failed, `n_fallback` equals the solvable components, the
   message is set, every cell finite, and the host column agrees. Without
. MANY COMPONENTS, SPLIT (host only): 120,000 vertices in uneven components, edges scrambled; the host
   labelling, split across the host cores, gives the serial union-find's component ids.
5. THE OPTION THROUGH THE FIT (`fit_option`): the default fit (one group of rows) writes no notice word; the
   opt-in fit over two groups of rows with no neighbor in common reports two components; on the device and on the
   host column.

Run (CPU column and any GPU):
  mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I . umap/checks/spectral_components_check.mojo
  mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_UMAP_SPECTRAL_SABOTAGE_SOLVE=1 -I . umap/checks/spectral_components_check.mojo
Each prints SPECTRAL_COMPONENTS_PASS <case> and exits non-zero on a failure.
"""

from max.gpu.host import DeviceContext
from std.memory import bitcast
from std.math import isfinite, sqrt
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

from core.identity_trace import IdentityTrace
from spectral.checks.device_io import upload_f32, upload_i32
from spectral.impl.sparse.coo import CooGraph
from spectral.impl.preprocessing.detail.spectral_embedding import transform_device_coo_device
from spectral.host.umap_spectral_components_host import host_spectral_initialize_report, _host_components  # lane untangle3: moved
from umap.spectral_components_math import SC_SABOTAGE_SOLVE, sc_noise, sc_seed_lo
from spectral.umap_spectral_init import (  # lane untangle3: moved unchanged to the cluster family
    _sc_params,
    _spectral_post_pass_device,
    spectral_initialize_device_coo,
    spectral_initialize_device_coo_report,
)
from umap.host.umap_oracle import host_umap_fit_transform
from umap.params import UMAPParams, UMAP_SPECTRAL_COMPONENTS
from umap.sparse_estimator import sparse_fit_transform


def _weight(a: Int, b: Int) -> Float32:
    """A symmetric, uneven positive weight (no two rows alike)."""
    var lo = a if a < b else b
    var hi = b if a < b else a
    return Float32(1.0) / Float32(1 + ((lo * 7 + hi * 3) % 5))


def _graph(n_half: Int, bridge: Bool) -> CooGraph:
    """Component A = even vertices, B = odd vertices; inside each, local
    vertex `l` links to `l + 1`, `l + 2`, `l + 3` (both directions). With
    `bridge`, vertices 0 and 1 are linked too. Row-major, columns ascending."""
    var n = 2 * n_half
    var adj = List[Float32](length=n * n, fill=Float32(0.0))
    for parity in range(2):
        for l in range(n_half):
            for step in range(1, 4):
                var m = l + step
                if m >= n_half:
                    continue
                var a = 2 * l + parity
                var b = 2 * m + parity
                var w = _weight(a, b)
                adj[a * n + b] = w
                adj[b * n + a] = w
    if bridge:
        adj[0 * n + 1] = Float32(0.25)
        adj[1 * n + 0] = Float32(0.25)
    var rows = List[Int32]()
    var cols = List[Int32]()
    var vals = List[Float32]()
    for r in range(n):
        for c in range(n):
            if adj[r * n + c] > Float32(0.0):
                rows.append(Int32(r))
                cols.append(Int32(c))
                vals.append(adj[r * n + c])
    return CooGraph(n, rows^, cols^, vals^)


def _same_bits(a: List[Float32], b: List[Float32], tag: String) raises:
    if len(a) != len(b):
        raise Error("spectral components: length differs " + tag)
    for i in range(len(a)):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            raise Error("spectral components: bits differ " + tag + " at " + String(i))


#: THE `fast` JUDGMENT OF A SOLVED START (lanes w491, w491a, 2026-12-18). `fast` promises a correct answer, not the
#: host's or another route's bits, so a fast build does not compare cells: it asks each start (device, host column,
#: previous and default routes) whether its columns ARE the wanted eigenvectors, by the residual, which needs no
#: estimate of the eigenvalue spacing, and holds the eigenvalues of two starts together.
#:
#: WHAT THE COLUMNS ARE. With `norm_laplacian` every solve returns `y = u / sqrt(deg)` for unit eigenvectors `u` of
#: `L_sym = I - D^-1/2 W D^-1/2` (spectral_embedding.mojo `embedding_gather_kernel`; `diagonal = sqrt(degree)`,
#: laplacian.mojo `laplacian_normalized`), so `(D - W) y = lambda D y`. Inside one component and one column the
#: start then applies an affine map: the component's data_range scale, its centring and centroid, the post-pass's
#: signed scale to magnitude 10 and its box. The check undoes the offset by removing the column's degree-weighted mean (every
#: non-trivial `y` is D-orthogonal to the trivial vector 1) and is blind to the scale and the sign.
#:
#: THE RESIDUAL BOUND. Lanczos stops when `||beta_k|| <= tol` (lanczos.mojo, module note); `||beta_k||` bounds
#: `||L_sym u_j - theta_j u_j||` for every unit Ritz vector. `tol` is `_sc_params`' 1e-5; a component solve stopped at
#: `SC_MAX_RESTARTS` is still accepted up to `SC_ACCEPT_RESIDUAL` = 1e-4, the larger, taken here. The checked
#: quantity `rho = ||D^-1/2 ((D - W) y - theta D y)|| / sqrt(y^T D y)` is exactly that residual in `u`, with the
#: Rayleigh quotient `theta` (which minimises it). Removing the mean projects `u` off the trivial eigenvector, which
#: can only lower the residual's numerator; the denominator falls by sqrt(1 - c^2) for the column's trivial share c.
#: The Ritz vectors are orthonormal and the dropped first one (`drop_first`) is the trivial one, so the shares of
#: all of them sum to at most 1 and a kept column's c^2 is at most 1/2: the denominator falls by at most
#: sqrt(1/2), a factor sqrt(2) = 1.415 at most. The fp32 words add about n * 2^-24 * ||L|| <= 32 * 6e-8 * 2 = 4e-6
#: (a matvec in fp32, the divide by sqrt(deg), the post-pass), and the solver's own fp32 products about 3e-6 more
#: (lane w495, recounted by audit w495a: the Ritz product `E_k^T V` over ncv <= 20 vectors, ncv * 2^-24 *
#: ||L - theta|| <= 20 * 6e-8 * 2 = 2.4e-6 relative to a unit vector; the gap between `||beta_k||` and the true
#: residual left by V's orthogonality after two Gram-Schmidt passes, about sqrt(ncv) * 2^-24 * ||L|| = 5e-7):
#: 6.9e-6 in all, so `rho <= sqrt(2) * (1e-4 + 6.9e-6)` = 1.52e-4, held at 2.1e-4 (the room above it is for the
#: worst-case sums being estimates, not a measured run). THE PREMISE IS FP32 PRODUCTS, on every column: identical
#: (the pinned fp32 kernels), the host column, AMD `fast` (MAX's matmul on fp32 MFMA: full fp32 operands), Apple
#: `fast` (no TF32 operand rounding on Apple) and NVIDIA `fast` since lane w495. A solver product with TF32
#: operands (2^-11 per term) moves a Ritz vector by about 1e-3 and leaves the residual there whatever `||beta_k||`
#: reads (the NVIDIA `fast` gate at 26f7ee572c measured 2.6e-4 here), so the NVIDIA `fast` Lanczos keeps fp32
#: operands (spectral/impl/sparse/solver/detail/lanczos.mojo `LZ_FAST_FP32_PRODUCTS`, the body
#: gemm/fp32_operands_fast.mojo); this bound is not widened to TF32. The ONE-COMPONENT starts (the report's
#: whole-graph route, the previous route, the default start) stop at `tol` = 1e-5 or at cuVS's 10 n iterations with
#: no acceptance test: converged, they sit far inside the bound; a start that ran out of iterations unconverged is
#: a wrong answer and fails here, as it should.
#:
#: THE EIGENVALUES. By Bauer-Fike for a symmetric matrix each `theta` is within `rho` of an eigenvalue of `L_sym`, so
#: two starts that found the same eigenpairs give per-component sorted `theta`s within `2 * 2.1e-4`. A start that took
#: another part of the spectrum fails there. `identical` keeps the bit-for-bit comparison.
#:
#: THE NOISE. The post-pass adds 1e-4 times a seeded normal draw a cell to the column of magnitude 10 before it lays the
#: column into [0, 10] (a factor of 10 over a span of at least 10, so at most 1). The draws are known (`sc_noise`), so
#: the check takes them out of the residual: the multiple of the draws' own residual, between 0 and
#: SC_FAST_NOISE_MOST, that lowers it most. The bound above is then the solve's, as it was.
comptime SC_FAST_RESIDUAL_TOL = Float64(2.1e-4)
comptime SC_FAST_NOISE_MOST = Float64(1.01e-4)
comptime SC_FAST_THETA_TOL = Float64(4.2e-4)
#: The sabotaged component solves fall back to the uniform draw (no eigenvectors to judge): integer draws, then at
#: most nine fp32 roundings (draw scale, data_range, centring, centroid, the post-pass divide, multiply and noise), each
#: at most half an ulp of a word below 16 (2^-20), in the cell and in both ends of its column's span, then four of the
#: box: 31 * 2^-20 = 3.0e-5 per cell, held at 4e-5.
comptime SC_FAST_FALLBACK_TOL = Float32(4.0e-5)


def _eigen_thetas(g: CooGraph, emb: List[Float32], dim: Int, n_comp: Int, seed: UInt64,
                  tag: String) raises -> List[Float64]:
    """The Rayleigh quotient of every column in every component (vertex `v` is in component `v % n_comp`, the
    fixtures' grouping), each component's `dim` values sorted ascending at `[k * dim ..]`, after refusing a column
    whose residual passes `SC_FAST_RESIDUAL_TOL` or that is (almost) the trivial vector. Float64 throughout."""
    var n = g.n
    if len(emb) != n * dim:
        raise Error("spectral components: length differs " + tag)
    var deg = List[Float64](length=n, fill=Float64(0.0))
    for e in range(g.nnz()):
        deg[Int(g.rows[e])] += Float64(g.vals[e])
    var thetas = List[Float64](length=n_comp * dim, fill=Float64(0.0))
    var y = List[Float64](length=n, fill=Float64(0.0))
    var ly = List[Float64](length=n, fill=Float64(0.0))
    var z_draw = List[Float64](length=n, fill=Float64(0.0))
    var l_draw = List[Float64](length=n, fill=Float64(0.0))
    for k in range(n_comp):
        for c in range(dim):
            var dsum = Float64(0.0)
            var dz = Float64(0.0)
            var dzz = Float64(0.0)
            for v in range(n):
                if v % n_comp == k:
                    var z = Float64(emb[v * dim + c])
                    if not isfinite(z):
                        raise Error("spectral components: non-finite cell " + tag + " at " + String(v * dim + c))
                    dsum += deg[v]
                    dz += deg[v] * z
                    dzz += deg[v] * z * z
            var mean_d = dz / dsum
            for v in range(n):
                if v % n_comp == k:
                    y[v] = Float64(emb[v * dim + c]) - mean_d
                else:
                    y[v] = Float64(0.0)
                ly[v] = deg[v] * y[v]
            # the start's own noise in this column, its weighted mean removed as the column's is (THE NOISE above)
            var draw_mean = Float64(0.0)
            for v in range(n):
                if v % n_comp == k:
                    draw_mean += deg[v] * Float64(sc_noise(v * dim + c, sc_seed_lo(seed))) / dsum
            for v in range(n):
                z_draw[v] = Float64(sc_noise(v * dim + c, sc_seed_lo(seed))) - draw_mean if v % n_comp == k else Float64(0.0)
                l_draw[v] = deg[v] * z_draw[v]
            for e in range(g.nnz()):
                ly[Int(g.rows[e])] -= Float64(g.vals[e]) * y[Int(g.cols[e])]
                l_draw[Int(g.rows[e])] -= Float64(g.vals[e]) * z_draw[Int(g.cols[e])]
            var ydy = Float64(0.0)
            var yly = Float64(0.0)
            for v in range(n):
                ydy += deg[v] * y[v] * y[v]
                yly += y[v] * ly[v]
            # a column that is constant over the component (nothing left after the mean) is no eigenvector
            if not (ydy > Float64(1e-12) * dzz):
                raise Error("spectral components: column " + String(c) + " of component " + String(k)
                            + " is constant " + tag)
            var theta = yly / ydy
            var share = Float64(0.0)
            var draw_square = Float64(0.0)
            for v in range(n):
                if v % n_comp == k and deg[v] > Float64(0.0):
                    var r = ly[v] - theta * deg[v] * y[v]
                    var q = l_draw[v] - theta * deg[v] * z_draw[v]
                    share += r * q / deg[v]
                    draw_square += q * q / deg[v]
            share = min(max(share / draw_square, Float64(0.0)), SC_FAST_NOISE_MOST) if draw_square > 0.0 else Float64(0.0)
            var rr = Float64(0.0)
            for v in range(n):
                if v % n_comp == k and deg[v] > Float64(0.0):
                    var r = ly[v] - theta * deg[v] * y[v] - share * (l_draw[v] - theta * deg[v] * z_draw[v])
                    rr += r * r / deg[v]
            var rho = sqrt(rr / ydy)
            if not (rho <= SC_FAST_RESIDUAL_TOL):
                raise Error("spectral components: fast column " + String(c) + " of component " + String(k)
                            + " is not an eigenvector " + tag + " (residual " + String(rho) + " above the bound "
                            + String(SC_FAST_RESIDUAL_TOL) + ")")
            thetas[k * dim + c] = theta
        # sort this component's dim values (dim is 2 or 3 in the fixtures): insertion
        for i in range(1, dim):
            var j = i
            while j > 0 and thetas[k * dim + j - 1] > thetas[k * dim + j]:
                var t = thetas[k * dim + j]
                thetas[k * dim + j] = thetas[k * dim + j - 1]
                thetas[k * dim + j - 1] = t
                j -= 1
    return thetas^


def _agree(
    a: List[Float32], b: List[Float32], g: CooGraph, dim: Int, n_comp: Int, solved: Bool, seed: UInt64, tag: String
) raises:
    """Bit for bit in an `identical` build. In a `fast` one: a solved start's columns are eigenvectors on both sides
    (`SC_FAST_RESIDUAL_TOL`) with the same eigenvalues (`SC_FAST_THETA_TOL`); a fallen-back start's cells agree
    within `SC_FAST_FALLBACK_TOL`."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        _same_bits(a, b, tag)
    else:
        if len(a) != len(b):
            raise Error("spectral components: length differs " + tag)
        if not solved:
            for i in range(len(a)):
                if not isfinite(a[i]) or not isfinite(b[i]):
                    raise Error("spectral components: non-finite cell " + tag + " at " + String(i))
                var gap = a[i] - b[i]
                if gap < Float32(0.0):
                    gap = -gap
                if gap > SC_FAST_FALLBACK_TOL:
                    raise Error("spectral components: fast fallback cell " + tag + " at " + String(i)
                                + " (" + String(a[i]) + " vs " + String(b[i]) + ")")
            return
        var ta = _eigen_thetas(g, a, dim, n_comp, seed, tag + ".a")
        var tb = _eigen_thetas(g, b, dim, n_comp, seed, tag + ".b")
        for i in range(len(ta)):
            var d = ta[i] - tb[i]
            if d < Float64(0.0):
                d = -d
            if d > SC_FAST_THETA_TOL:
                raise Error("spectral components: fast eigenvalue " + String(i) + " differs " + tag + " ("
                            + String(ta[i]) + " vs " + String(tb[i]) + ")")


def _all_finite(a: List[Float32], tag: String) raises:
    for i in range(len(a)):
        if not isfinite(a[i]):
            raise Error("spectral components: non-finite cell " + tag + " at " + String(i))


def two_components(ctx: DeviceContext) raises:
    var dim = 2
    var seed = UInt64(23)
    var g = _graph(16, False)
    var rep = spectral_initialize_device_coo_report(
        ctx, g.n, g.nnz(), upload_i32(ctx, g.rows), upload_i32(ctx, g.cols), upload_f32(ctx, g.vals),
        dim, 15, seed,
    )
    if rep.n_graph_components != 2:
        raise Error("two components: found " + String(rep.n_graph_components))
    comptime if SC_SABOTAGE_SOLVE:
        if rep.n_fallback != 2 or rep.n_solved != 0 or rep.message.byte_length() == 0:
            raise Error("two components: the sabotaged solves did not fall back")
    else:
        if rep.n_solved != 2 or rep.n_fallback != 0:
            raise Error("two components: solved " + String(rep.n_solved) + " fallback " + String(rep.n_fallback))
    _all_finite(rep.embedding, "two")
    var mean_a = Float32(0.0)
    var mean_b = Float32(0.0)
    for v in range(g.n):
        if v % 2 == 0:
            mean_a += rep.embedding[v * dim]
        else:
            mean_b += rep.embedding[v * dim]
    mean_a /= Float32(16)
    mean_b /= Float32(16)
    var gap = mean_a - mean_b
    if gap < Float32(0.0):
        gap = -gap
    if not (gap > Float32(2.0)):
        raise Error("two components: not separated, mean gap " + String(gap))
    var host = host_spectral_initialize_report(g, dim, seed)
    _agree(rep.embedding, host.embedding, g, dim, 2, not SC_SABOTAGE_SOLVE, seed, "two.host")
    print("SPECTRAL_COMPONENTS_PASS two_components gap", gap)


def one_component(ctx: DeviceContext) raises:
    var dim = 2
    var seed = UInt64(23)
    var g = _graph(16, True)
    var rep = spectral_initialize_device_coo_report(
        ctx, g.n, g.nnz(), upload_i32(ctx, g.rows), upload_i32(ctx, g.cols), upload_f32(ctx, g.vals),
        dim, 15, seed,
    )
    if rep.n_graph_components != 1:
        raise Error("one component: found " + String(rep.n_graph_components))
    _all_finite(rep.embedding, "one")
    comptime if SC_SABOTAGE_SOLVE:
        # lane sc-hotpath-fix-1: one component is the whole-graph route as it was, with its errors and
        # no fallback; the sabotage reaches component solves only (case 1)
        if rep.n_fallback != 0 or rep.n_solved != 1:
            raise Error("one component: the whole-graph route fell back")
    else:
        if rep.n_fallback != 0:
            raise Error("one component: fell back")
        # the previous route: the whole-graph solve at cuVS's bound, the post-pass
        var cp = _sc_params(dim, 15, seed)
        var trace = IdentityTrace.disabled()
        var d_emb = ctx.enqueue_create_buffer[DType.float32](1)
        var n_out = transform_device_coo_device(
            ctx, cp, g.n, g.nnz(), upload_i32(ctx, g.rows), upload_i32(ctx, g.cols), upload_f32(ctx, g.vals),
            d_emb, trace,
        )
        if n_out != dim:
            raise Error("one component: previous route shape")
        var before = _spectral_post_pass_device(ctx, d_emb, g.n, dim, seed)
        _agree(rep.embedding, before, g, dim, 1, True, seed, "one.previous")
        # the DEFAULT start (lane umap-optin-1): the previous route itself
        var plain = spectral_initialize_device_coo(
            ctx, g.n, g.nnz(), upload_i32(ctx, g.rows), upload_i32(ctx, g.cols), upload_f32(ctx, g.vals),
            dim, 15, seed,
        )
        _agree(plain, before, g, dim, 1, True, seed, "one.default")
    var host = host_spectral_initialize_report(g, dim, seed)
    _agree(rep.embedding, host.embedding, g, dim, 1, True, seed, "one.host")
    print("SPECTRAL_COMPONENTS_PASS one_component")


def _oracle_components(g: CooGraph) -> List[Int32]:
    """A serial union-find with the smaller root kept (the host column's former body, test-only): component ids
    in order of their smallest vertex."""
    var parent = List[Int](capacity=g.n)
    for i in range(g.n):
        parent.append(i)
    for e in range(g.nnz()):
        var a = Int(g.rows[e])
        while parent[a] != a:
            a = parent[a]
        var b = Int(g.cols[e])
        while parent[b] != b:
            b = parent[b]
        if a < b:
            parent[b] = a
        elif b < a:
            parent[a] = b
    var comp = List[Int32](length=g.n, fill=Int32(0))
    var count = 0
    for i in range(g.n):
        var r = i
        while parent[r] != r:
            r = parent[r]
        if r == i:
            comp[i] = Int32(count)
            count += 1
        else:
            comp[i] = comp[r]
    return comp^


def many_components_host() raises:
    """4. MANY COMPONENTS, SPLIT (lane sc-leftovers-1): 120,000 vertices in components of uneven size (vertex v
    links to v + 7 and v + 11 inside blocks of 5 + v // 1000 % 37 vertices, edges in a scrambled order, both
    directions), enough edges and vertices for the host labelling to run on many tasks: the component ids equal
    the serial union-find's."""
    var n = 120000
    var rows = List[Int32]()
    var cols = List[Int32]()
    var vals = List[Float32]()
    var start = 0
    while start < n:
        var size = 5 + (start // 1000) % 37
        var stop = min(start + size, n)
        for v in range(start, stop):
            for step in range(2):
                var u = v + (7 if step == 0 else 11)
                if u < stop:
                    rows.append(Int32(v))
                    cols.append(Int32(u))
                    vals.append(Float32(1.0))
                    rows.append(Int32(u))
                    cols.append(Int32(v))
                    vals.append(Float32(1.0))
        start = stop
    var m = len(rows)
    for e in range(m):  # a fixed scramble: the labelling must not depend on the edge order
        var f = (e * 7919) % m
        var tr = rows[e]
        rows[e] = rows[f]
        rows[f] = tr
        var tc = cols[e]
        cols[e] = cols[f]
        cols[f] = tc
    var g = CooGraph(n, rows^, cols^, vals^)
    var want = _oracle_components(g)
    var got = List[Int32]()
    var count = _host_components(g, got)
    var want_count = 0
    for i in range(n):
        if Int(want[i]) + 1 > want_count:
            want_count = Int(want[i]) + 1
    if count != want_count:
        raise Error("spectral components: host component count " + String(count) + " != " + String(want_count))
    for i in range(n):
        if got[i] != want[i]:
            raise Error("spectral components: host component id differs at vertex " + String(i))
    print("SPECTRAL_COMPONENTS_PASS many_components_host")


def _blobs(groups: Int) -> List[Float32]:
    """32 rows x 2 in `groups` groups (1 or 2) a thousand apart: inside a
    group the rows step by 1 along the first coordinate (a chain), so the
    k-NN graph (k = 5) has exactly `groups` connected components."""
    var x = List[Float32]()
    var size = 32 // groups
    for g in range(groups):
        for i in range(size):
            x.append(Float32(i) + Float32(1000 * g))
            x.append(Float32((i * i) % 7) / Float32(4))
    return x^


def _notice(ab: List[Float32], word: Int) -> Int:
    """The Int32 notice word `word` (0, 1) after the curve's two float32."""
    return Int(bitcast[DType.int32](ab[2 + word]))


def fit_option(ctx: DeviceContext) raises:
    """5. THE OPTION THROUGH THE FIT (lane umap-optin-1, 2026-11-28), on the
    device and on the host column: `UMAPParams.spectral_components` at its
    default takes the whole-graph start and writes NO notice word (the two
    words after the curve keep the caller's fill; a connected graph, the
    released start's own ground); `UMAP_SPECTRAL_COMPONENTS`, over a graph
    of two components, takes the component start, which always writes them:
    its fallback count and the graph's two components. Both columns take the
    same branch for the same word."""
    var n = 32
    var d = 2
    var fill = bitcast[DType.float32](Int32(-7))
    for option in range(2):
        var x = _blobs(1 + option)
        var params = UMAPParams(n_neighbors=5, n_components=2, n_epochs=2, random_seed=UInt64(11))
        if option == 1:
            params.spectral_components = UMAP_SPECTRAL_COMPONENTS
        var ab_dev = List[Float32](length=4, fill=fill)
        var ab_host = List[Float32](length=4, fill=fill)
        var emb_dev = sparse_fit_transform(ctx, x, n, d, params, out_ab=Int(ab_dev.unsafe_ptr()))
        var emb_host = host_umap_fit_transform(x, n, d, params, out_ab=Int(ab_host.unsafe_ptr()))
        _all_finite(emb_dev, "fit.device")
        _all_finite(emb_host, "fit.host")
        if option == 0:
            if _notice(ab_dev, 0) != -7 or _notice(ab_dev, 1) != -7:
                raise Error("fit option: the default device fit wrote a notice word")
            if _notice(ab_host, 0) != -7 or _notice(ab_host, 1) != -7:
                raise Error("fit option: the default host fit wrote a notice word")
        else:
            if _notice(ab_dev, 1) != 2 or _notice(ab_host, 1) != 2:
                raise Error("fit option: the component start did not report two components (device "
                            + String(_notice(ab_dev, 1)) + ", host " + String(_notice(ab_host, 1)) + ")")
            if _notice(ab_dev, 0) != _notice(ab_host, 0):
                raise Error("fit option: the fallback counts differ between the columns")
            comptime if SC_SABOTAGE_SOLVE:
                if _notice(ab_dev, 0) != 2:
                    raise Error("fit option: the sabotaged solves did not fall back")
            else:
                if _notice(ab_dev, 0) != 0:
                    raise Error("fit option: a component fell back")
    print("SPECTRAL_COMPONENTS_PASS fit_option")


def run_checks() raises:  # lane w47-orphans: was main(); its TestSuite entry is checks/native_tests/umap_device_checks.mojo
    var ctx = DeviceContext()
    many_components_host()
    two_components(ctx)
    one_component(ctx)
    fit_option(ctx)
    print("SPECTRAL_COMPONENTS_PASS all")
