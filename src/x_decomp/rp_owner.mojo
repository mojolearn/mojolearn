# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`GaussianRandomProjection` / `SparseRandomProjection` fit, transform and
inverse_transform as ONE native operation each (lane mca2-decomp-a,
2026-10-22): the steps `_expansion_decomp._RandomProjection.fit`,
`_fused_fit`, `_make`, `_rp_rand`, `_pinv_rows`, `transform` / `_project`
and `inverse_transform` sequenced from Python with the decomp kit, on `RKit`
(x_decomp/decomp_owner_kit.mojo): the same entries' typed bodies, Philox
streams and kinds, float32 scalars, the route the binding's switches chose
(`DecompDev.grp_flags`: the FAST Apple fused fit and SRP strata), the
resident draws and the tiled projection where the Python kit used them.
The LAZY switch's deferred download is the same words downloaded at fit
(the state between calls is the published matrix)."""
from std.math import sqrt

from core.host_finite_scan import host_all_finite_f32
from x_decomp.api import rand_run
from x_decomp.cells import F32Ptr
from x_decomp.exec_trait import Exec
from x_decomp.pca_randomized import RDev, RKit
from x_decomp.decomp_owner_kit import DecompDev, OP_SCALE, OP_SELECT, kit_pinv_rows

#: the projection's rejection threshold offset (`2.0 ** -25`)
comptime _SRP_EPS: Float64 = 2.9802322387695312e-08


def _rp_rand[E: Exec, D: RDev, RES: Bool](
    mut kit: RKit[E, D, RES], rows: Int, cols: Int, seed: Int, stream: Int, kind: Int
) raises -> Int:
    """`_rp_rand(k, rows, cols, seed, stream, kind, dev)`: drawn into a device
    matrix on a GPU binding (every size), else on the host."""
    var count = rows * cols
    var s = seed & 0xFFFFFFFF
    var st = stream & 0xFFFFFFFF
    comptime if RES:
        if count:
            var out = kit.device_output(rows, cols)
            D.rand(kit.mats[out].dev, count, s, st, kind)
            return out
    var out = kit.zeros(rows, cols)
    if count:
        rand_run[E](kit.ptr(out), count, s, st, kind)
    return out


def srp_grid_count(thr: Float64) -> Int:
    """`_srp_grid_count(thr)`: the uniforms k 2^-24 at or below float32(thr)."""
    var t32 = Float64(Float32(thr))
    if t32 < 0:
        return 0
    return min(Int(t32 * 16777216.0) + 1, 16777216)


def rp_fit_run[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    x: F32Ptr, n: Int, d: Int, kc: Int, sparse: Bool, density: Float64, seed: Int, inverse: Bool, fused_ok: Bool,
    components_out: F32Ptr, inverse_out: F32Ptr,
) raises -> Int:
    """The projection matrix (kc x d) and, with `inverse`, its
    pseudo-inverse (d x kc). `fused_ok`: n_components is an int, no inverse
    and a dense X, so a FUSED build takes `_fused_fit` (X scanned for a
    non-finite value there). Returns the first non-finite index the fused
    scan found (or -1)."""
    var flags = X.grp_flags()
    var kit = RKit[E, D, RES]()
    try:
        var fused = False
        comptime if RES:
            fused = (flags & 8) != 0 and fused_ok
        if fused:
            var mode = 0
            var sc = 1.0 / sqrt(Float64(kc))
            var thr = 0.0
            var sd = 1
            var sgrid = 0
            if sparse:
                mode = 2 if density == 1.0 else 1
                sc = sqrt(1.0 / density) / sqrt(Float64(kc))
                thr = density - _SRP_EPS
                if mode == 1 and (flags & 16) != 0:
                    mode = 3
                    sd = d
                    sgrid = srp_grid_count(thr)
            var c = kit.device_output(kc, d)
            var bad = X.grp_fit_fused(x, n * d, kit.mats[c].dev, components_out, kc * d, seed & 0xFFFFFFFF, mode,
                                      sd, sgrid, sc, thr)
            kit.close()
            return bad
        var comps: Int
        if not sparse:
            var drawn = _rp_rand(kit, kc, d, seed, 1, 1)
            comps = kit.ew(OP_SCALE, drawn, scalar=1.0 / sqrt(Float64(kc)))
        else:
            var u = _rp_rand(kit, kc, d, seed, 2, 0)
            var signs = _rp_rand(kit, kc, d, seed, 3, 2)
            var sgn = kit.ew(OP_SCALE, signs, scalar=sqrt(1.0 / density) / sqrt(Float64(kc)))
            if density == 1.0:
                comps = sgn
            else:
                # u < density keeps the signed value, else 0 (select: x > s -> y else z)
                var zero = kit.zeros(1, 1)
                comps = kit.ew(OP_SELECT, u, zero, sgn, scalar=density - _SRP_EPS)
        kit.copy_out(comps, components_out, kc * d)
        if inverse:
            var inv = kit_pinv_rows[E, D, RES, X](kit, comps)
            kit.copy_out(inv, inverse_out, d * kc)
        kit.close()
        return -1
    except error:
        kit.close()
        raise error^


def rp_project_run[E: Exec, D: RDev, RES: Bool, X: DecompDev](
    x: F32Ptr, m: Int, d: Int, matrix: F32Ptr, rows: Int, tiled: Bool, out_buf: F32Ptr, matrix_dev: Int = -1,
    unchecked: Bool = False, x_dev: Int = -1, pinv: Bool = False,
) raises -> Int:
    """X (m x d) times matrix^T (matrix rows x d) into out (m x rows):
    with `tiled` (transform on a dense X) the tiled projection on a GPU
    binding (`_project`), else `_Kit.mm(M, B, tb=True)`. Returns 1 when the
    tiled projection flagged a non-finite X, else 0. `matrix_dev`: the pool
    id of a resident device copy of the matrix's words (lane
    ne1-a-decomp-resident, N350; the caller owns it, so it is not in this
    kit's ledger), or -1 to upload it here. Every step above is on the
    device on a GPU binding either way, so the route and the bits are the
    same; the host words stay attached and equal. `unchecked` (with
    `tiled`): no one has tested X finite yet. The tiled projection's flag
    is that test; where the tile does not run, X's host words are scanned
    here once (across the host's cores, core/host_finite_scan.mojo) before
    the product, and 1 is returned for a non-finite X as the flag would."""
    # `x_dev` (lane vdf-scope-neural3): X's resident pool id (a fold taken on the device by the member store,
    # x_decomp/member_store.mojo; the caller owns it, so it is not in this kit's ledger), or -1 for the host X.
    # The same words in the same order either way; the tiled projection reads the id in place (no upload).
    # `pinv` (Andrew 2026-12-06: inverse_transform without compute_inverse_components; audit-decisions: the
    # orchestrator's decision, computed ONCE per fitted state and kept, not per call): no product. `matrix` is the
    # COMPONENTS (d x rows: n_components x n_features; `matrix_dev` their pool id) and `out_buf` receives their
    # pseudo-inverse (rows x d), made by the fit's own routine and order (x_decomp/decomp_owner_kit.mojo
    # `kit_pinv_rows`: C^T (C C^T)^-1 through the LU solve of the Gram, on this binding's kit), so it holds the words
    # a compute_inverse_components=True fit stores as inverse_components_; X (`x`, `m`) is not read. The member
    # keeps them (core/xdecomp_member.mojo `_rp_lazy_inverse`) and every inverse_transform then takes the product
    # below with them, as with a stored inverse.
    if x_dev >= 0 and (not RES or unchecked):
        raise Error("x_decomp_rp_project: a resident X needs a GPU binding and an admitted (tested) X")
    if pinv and (tiled or x_dev >= 0):
        raise Error("x_decomp_rp_project: the pseudo-inverse is made alone, from the components only")
    var kit = RKit[E, D, RES]()
    try:
        var resident = -1
        comptime if RES:
            resident = matrix_dev
        if pinv:
            var components = kit.add(Int(matrix), resident, d, rows)
            var inv = kit_pinv_rows[E, D, RES, X](kit, components)   # rows x d: the inverse_components_ words
            kit.copy_out(inv, out_buf, rows * d)
            kit.close()
            return 0
        var a = kit.add(Int(x) if x_dev < 0 else 0, x_dev, m, d)
        var b = kit.add(Int(matrix), resident, rows, d)
        comptime if RES:
            if tiled:
                var c = kit.device_output(m, rows)
                var flag = kit.device_output(1, 1)
                var da = kit.device(a)
                var db = kit.device(b)
                if X.dev_project(da, db, kit.mats[c].dev, kit.mats[flag].dev, m, d, rows) >= 0:
                    kit.copy_out(c, out_buf, m * rows)
                    var bad = kit.word(flag)
                    kit.close()
                    return 1 if bad != 0 else 0
        if unchecked:
            if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(x)), m * d):
                kit.close()
                return 1
        var y = kit.mm(a, b, tb=True)
        kit.copy_out(y, out_buf, m * rows)
        kit.close()
        return 0
    except error:
        kit.close()
        raise error^
