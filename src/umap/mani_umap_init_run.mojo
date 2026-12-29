# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN piece of UMAP's `_initial` (lane entangled-mkit, 2026-11-12): the
'random' and 'pca' starts and a start given as an array, on the typed manifold
kit (x_decomp/mani_kit_run.mojo): the identical-mode image `k`, `_svd_flip_v` and
the transposes on the default-mode image `hk`.

THE ONE RULE OF EVERY START, umap-learn's (umap_.py `simplicial_set_embedding`, the
compatibility pipeline a call without optimizer= takes): the start as made, its
noise, then each component laid into [0, 10] by its least and greatest value
(`umap_boxed_run`). The spectral starts end in the same two steps on the cells of
umap/spectral_components_math.mojo (THE START'S LAST STEPS). So every layout takes
its start as it is handed one.

THE NOISE is umap-learn's in place and size and ours in its draws, which are seeded
by random_state and the same on every run and column: N(0, 1e-4) beside a largest
coordinate of 10 for 'pca' (stream 91) and the spectral starts (92), and
N(0, 0.001 m) for an array that holds two equal rows (93), m the mean distance of a
row to its nearest other row. 'random' (90) takes none."""
from x_decomp.mani_kit_run import MRun, OP_SUB, OP_SCALE, OP_DIV, OP_MUL, OP_ABS, OP_ADD
from x_decomp.mani_decomp_run import mani_col_range
from x_decomp.select_ops import SEL_MAX, SEL_MIN
from x_ann.mani_umap_run import umap_check_pca_components, umap_check_singular_values, umap_check_spread


def umap_boxed_run(mut run: MRun, k: Int, m: Int, n: Int, nc: Int) raises -> Int:
    """The n x nc start `m` with each component moved and stretched onto [0, 10]:
    10 (y - its least) / (its greatest - its least). A component of one value is 0."""
    var lowest = List[Float64](capacity=nc)
    var spans = List[Float64](capacity=nc)
    var found = List[Int](capacity=2 * nc)
    for j in range(nc):  # driver-loop: over the embedding's components, two reductions each, once per fit
        var column = run.strided(k, m, n, nc, j)
        found.append(run.reduce(k, column, SEL_MIN))
        found.append(run.reduce(k, column, SEL_MAX))
    var ends = run.vstack(k, found)  # 2 nc x 1: every component's two words come down in one read
    for j in range(nc):  # small-loop(the embedding's components)
        var low = run.at(ends, 2 * j)
        var span = run.at(ends, 2 * j + 1) - low
        lowest.append(low)
        # below the least normal float32 the kernels read 0: one value
        spans.append(span if span >= 1.1754943508222875e-38 else 1.0)
    var moved = run.ew(k, OP_SUB, m, run.of(lowest, 1, nc))
    var stretched = run.ew(k, OP_SCALE, moved, s=10.0)
    return run.ew(k, OP_DIV, stretched, run.of(spans, 1, nc))


def umap_random_start_run(mut run: MRun, k: Int, n: Int, nc: Int, seed: Int) raises -> Int:
    """'random': uniform draws (stream 90), boxed. (umap-learn draws in [-10, 10); the box leaves nothing of the
    ends drawn between.)"""
    return umap_boxed_run(run, k, run.rand(k, n, nc, seed, 90, 0), n, nc)


def umap_array_start_run(mut run: MRun, k: Int, address: Int, nearest: Int, n: Int, nc: Int, seed: Int) raises -> Int:
    """An array given as the start (n x nc C-order float32 words at `address`), boxed. `nearest`: the address of n
    float32 words, each row's distance to its nearest other row; when one is 0 two rows are equal, and every
    coordinate first takes the noise (module note), so that equal rows are laid out apart."""
    var m = run.from_snapshot(k, address, n, nc, 2, "UMAP init array")
    var near = run.from_snapshot(k, nearest, n, 1, 2, "the distances between the rows of the UMAP init array")
    if run.word(k, run.reduce(k, near, SEL_MIN), 0) == 0.0:
        var mean = run.word(k, run.total(k, near), 0) / Float64(n)
        var noise = run.ew(k, OP_SCALE, run.rand(k, n, nc, seed, 93, 1), s=0.001 * mean)
        m = run.ew(k, OP_ADD, m, noise)
    return umap_boxed_run(run, k, m, n, nc)


def umap_pca_start_run(mut run: MRun, k: Int, hk: Int, m: Int, n: Int, nc: Int, seed: Int) raises -> Int:
    """'pca': umap-learn's PCA of the data, the run's matrix `m` (the caller's host rows, or a slot's, taken on the device),
    scaled to max |coordinate| 10 plus N(0, 1e-4) noise (stream 91), boxed."""
    umap_check_pca_components(nc, run.r(m), run.c(m))
    # k.center(M, k.colmean(M))
    var sums = run.colsum(k, m)
    var mean = run.ew(k, OP_SCALE, sums, s=1.0 / Float64(run.r(m)))
    var xc = run.ew(k, OP_SUB, m, mean)
    var vt: Int
    if run.r(m) >= run.c(m):
        var got = run.svd(k, xc, hk)
        vt = got[1]
    else:
        # wide data: the SVD of Xc^T gives Xc's left vectors U (its Vt rows);
        # Xc's right vectors are then U^T Xc / S
        var xct = run.t(xc, hk)
        var got = run.svd(k, xct, hk)
        var s = got[0]
        var ut = got[1]
        umap_check_singular_values(run.addr(s), nc)
        var head = run.rows(ut, 0, nc)
        vt = run.mm(k, head, xc, False, False)
        var kept = run.take_cols(s, mani_col_range(0, nc))
        vt = run.ew(k, OP_DIV, vt, run.t(kept, hk))
    # _svd_flip_v(Vt.rows(0, nc)) on the default-mode image
    var top = run.rows(vt, 0, nc)
    var signs = run.absmax_signs(hk, top, False)
    vt = run.ew(hk, OP_MUL, top, signs)
    var coords = run.mm(k, xc, vt, False, True)
    # max |coords| in Mojo: the positions of the minimum of -|coords|
    var mag = run.ew(k, OP_ABS, coords)
    var at = run.argmin_all(k, run.ew(k, OP_SCALE, mag, s=-1.0))
    var peak = 0.0
    if run.r(at) > 0:
        var where = Int(run.at(at, 0))
        peak = run.at(mag, where)
    umap_check_spread(peak)
    coords = run.ew(k, OP_SCALE, coords, s=10.0 / peak)
    var noise = run.ew(k, OP_SCALE, run.rand(k, n, nc, seed, 91, 1), s=1e-4)
    return umap_boxed_run(run, k, run.ew(k, OP_ADD, coords, noise), n, nc)
