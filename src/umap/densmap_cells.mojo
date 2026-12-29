# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""densMAP, THE ONE BODY OF EVERY STEP (lane w1008, 2026-12-28): the density-augmented layout of UMAP(densmap=True) and
the local radii of UMAP(output_dens=True), as per-vertex, per-block and final cells over typed pointers. The device
kernels (umap/densmap_device.mojo, one thread a vertex or a block) and the CPU column (umap/host/densmap_host.mojo,
the same cells over the same words on the host's cores) call these and nothing else, so the two columns run the same
statements in the same order. No device import, no allocation, no state.

THE METHOD is the published one: A. Narayan, B. Berger, H. Cho, "Assessing single-cell transcriptomic variability
through density-preserving data visualization", Nature Biotechnology 39 (2021), 765-774 (the local radius, its
logarithm's correlation between the two spaces as a term of the objective, the gradient of that term for one edge).
The parameters' meaning and defaults are umap-learn 0.6.1's (BSD-3-Clause; read for behaviour only, nothing copied):
dens_lambda the weight of the term, dens_frac the last fraction of the epochs that carry it, dens_var_shift the
number added to the variance of the embedding's log radii.

THE QUANTITIES, with G the layout's graph (the kept edges of the fuzzy simplicial set, both directions stored, row
major; edge e = (v, u) has the weight mu_e, here its weight over the graph's greatest, s_e: every use below is a
ratio in which the common factor cancels) WITHOUT its edges of s_e below `floor`, one over the layout's epochs
(umap/params.mojo `UmapDensity.edge_floor`): umap-learn drops those from the graph before it computes a radius, and
phi below counts every edge alike, whatever its weight. "An edge" below is an edge of that graph; the layout samples
no other (s_e times the epochs is below 1, so its count of samples never reaches 1), so both ends of an edge that
moves have a radius:

  original radius   R_o(v) = sum_e s_e D_e^2 / sum_e s_e over the edges of v's row, D_e the distance of the edge's two
                    rows in the input space: the larger of the two directed distances of the k-NN the graph was built
                    from, 0 where neither row lists the other (an edge a supervised target added). r_o(v) = log(1e-8 +
                    R_o(v)). A vertex without an edge has no radius and takes no part in any mean below.
  reported radius   output_dens reports r_o, and for the embedding log(1e-8 + sum_e s_e D_e / sum_e s_e) over every
                    edge of the embedding's own graph: the distances there are NOT squared, as UMAP(output_dens=True)
                    of umap-learn answers it (umap_.py `_densmap_embedding_densities`, the route a call without
                    `optimizer` takes; its other route squares both).
  R(v)              (r_o(v) - mean r_o) / std r_o, the population standard deviation; 0 where it is 0 or v has no edge.
  embedding radius  at the start of an epoch that carries the term, from the epoch's snapshot y: phi_e = 1 / (1 + a
                    d_e^(2b)) with d_e^2 = |y_v - y_u|^2; R_e(v) = 1e-8 + sum_e phi_e d_e^2 / sum_e phi_e;
                    r_e(v) = log R_e(v); S(v) = 2 sum_e phi_e (each edge counted at both its ends).
  the epoch's words mean r_e, sigma = sqrt(var r_e + dens_var_shift) (population variance), cov = sum_v r_e(v) R(v) /
                    (m - 1), m the vertices with an edge. The term is carried when m > 1 and sigma > 0.
  the edge's term   for an eligible edge (v, u) at squared distance t > 0, added to the attraction's coefficient
                    before the clip of each coordinate:
                      dphi = a b t^(b - 1) / (1 + a t^b)
                      dr(x) = (phi / S(x)) ((1 - b (1 - phi)) / R_e(x) + dphi)             for x = u and x = v
                      w(x)  = R(x) - cov (r_e(x) - mean) / sigma^2
                      c     = dens_lambda (sum_e s_e) (w(u) dr(u) + w(v) dr(v)) / (s_e sigma) / n
                      move  = alpha (clip(coefficient (y_v - y_u)) + clip(2 c (y_v - y_u)))
                    The two products are added tail first; the mirror edge (u, v) adds the same two numbers the other
                    way round, the same float32, so its tail move is this head move from the same snapshot, as the
                    attraction's is (umap/optimizer_identical_device.mojo: the move is added twice).

THE EDGE'S TERM, DERIVED. The objective gains dens_lambda times the correlation of the log radii, corr = cov / sigma
with cov = sum_v r_e(v) R(v) / (m - 1) (R has mean 0 and deviation 1). For x fixed write N = sum_e phi_e d_e^2 and
P = sum_e phi_e over x's row, R_e(x) = N / P. With phi = 1 / (1 + a t^b), phi' = -a b t^(b-1) phi^2, so t phi' = -b
phi (1 - phi) and phi' / phi = -dphi. One edge's t moves N by phi + t phi' and P by phi', so
  d log R_e(x) / dt = (phi + t phi') / N - phi' / P = (phi / P) ((1 - b (1 - phi)) / R_e(x) + dphi),
which is dr(x) with S(x) = 2 P: half of it at each of the edge's two stored directions. And d corr / d r_e(x) =
(R(x) - cov (r_e(x) - mean) / sigma^2) / (m sigma), to the published method's m for m - 1. An epoch samples edge e
with a frequency proportional to s_e, so the term is divided by s_e / sum s; the published method scales it by
sum s / n. t = |y_v - y_u|^2 has the gradient 2 (y_v - y_u) in y_v: the 2 c (y_v - y_u) above, added (the correlation
is raised). Every factor is umap-learn's (layouts.py, the densmap branch of the epoch).

A DESIGNED ORDER, the same on every column (AGENTS.md "Identity and bits"): a vertex folds its own row in edge order
from zero; a sum over the vertices is a two-level blocked fold, `dm_block(n)` vertices a block in vertex order from
zero, then the blocks' partials in block order from zero (one thread); every float step is a rounded multiply, a
rounded add or one of checks/numerics.mojo's functions, flushed. The block is a power of two B with B * B >= n, so a
block's thread and the final thread each read at most B numbers: the bound of every loop here is the vertex's row
(at most `umap_graph_capacity` edges over all rows), the k of the k-NN, B, or n_components.

WHAT IT DOES NOT DO: nothing here reads the clock, an address or a thread's number but the vertex or block it is
given; a vertex writes only its own words."""
from std.memory import bitcast
from checks.kernel_matrix import TARGET_COLUMN, umap_device_optimizer_live_row_for
from checks.numerics import (
    GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_div, identical_log, identical_mul, identical_mul_add,
    identical_pow, identical_sqrt,
)
from neighbors.impl.distance.detail.distance_cells import l2_sq_fold  # the one squared euclidean fold
from core.philox4x32 import philox4x32_10
from umap.layout_cells import umap_clip

comptime DM_F32P = MutPointer[Float32, MutAnyOrigin]
comptime DM_U32P = MutPointer[UInt32, MutAnyOrigin]

#: the number added to a radius before its logarithm (the published method's and umap-learn's 1e-8)
comptime DM_EPSILON = Float32(1.0e-8)
#: the widest embedding row a vertex holds (umap/params.mojo UMAP_MAX_COMPONENTS)
comptime DM_WIDTH = 32

#: THE DENSITY WORDS of one layout, one float32 buffer `dens` of `dm_words(n)` words. Six arrays of n words, then the
#: scalar words, then the folds' partials (two words a block).
comptime DM_PHI = 0      # S(v): twice the sum of phi over v's row, of the epoch's snapshot
comptime DM_ERAD = 1     # R_e(v), the embedding radius with its epsilon
comptime DM_RE = 2       # r_e(v) = log R_e(v); 0 for a vertex without an edge
comptime DM_R = 3        # R(v), the standardized original log radius
comptime DM_RO = 4       # r_o(v), the original log radius; NaN for a vertex without an edge (never read there)
comptime DM_WSUM = 5     # the sum of s_e over v's row
comptime DM_ARRAYS = 6
#: the scalar words, after the arrays
comptime DM_S_COUNT = 0      # m, the vertices with an edge: an Int32's bits
comptime DM_S_MEAN_O = 1     # mean r_o over them
comptime DM_S_STD_O = 2      # their population standard deviation
comptime DM_S_MU_TOT = 3     # the sum of s_e over every kept edge (both directions)
comptime DM_S_MEAN_E = 4     # mean r_e of the epoch
comptime DM_S_STD_E = 5      # sigma of the epoch
comptime DM_S_COV = 6        # cov of the epoch
comptime DM_S_ON = 7         # 1.0 when the epoch carries the term, else 0.0
comptime DM_SCALARS = 8

# the live-row fold of umap/optimizer_identical_device.mojo (DEVIATION 2668), the same switch
comptime DM_LIVE_ROW = umap_device_optimizer_live_row_for[TARGET_COLUMN, GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL]()


@always_inline
def dm_block(n: Int) -> Int:
    """The vertices a block of the blocked folds holds: the least power of two B with B * B >= n (module note). A
    rule from n alone: at most 16 doublings for n below 2^31, the same answer wherever it is asked."""
    var block = Int64(1)  # (int64: the square passes 2^31, and an Int is narrower on some GPUs)
    while block * block < Int64(n):  # small-loop(at most 16 doublings for n below 2^31)
        block *= Int64(2)
    return Int(block)


@always_inline
def dm_blocks(n: Int) -> Int:
    """The blocks of n vertices."""
    var block = dm_block(n)
    return (n + block - 1) // block


@always_inline
def dm_words(n: Int) -> Int:
    """The float32 words of THE DENSITY WORDS of n vertices."""
    return DM_ARRAYS * n + DM_SCALARS + 2 * dm_blocks(n)


@always_inline
def dm_scalar_at(n: Int, word: Int) -> Int:
    return DM_ARRAYS * n + word


@always_inline
def dm_part_at(n: Int) -> Int:
    return DM_ARRAYS * n + DM_SCALARS


@always_inline
def _connected(dens: DM_F32P, n: Int, v: Int) -> Bool:
    """Whether vertex v has an edge at or above the floor (module note): its row's weights sum to more than 0."""
    return dens.unsafe_load(DM_WSUM * n + v) > Float32(0.0)


@always_inline
def _knn_distance(knn_i: DM_U32P, knn_d: DM_F32P, row: Int, col: Int, k: Int) -> Float32:
    """The distance at which row `row` of the n x k k-NN lists `col`, 0 when it does not (its first listing: an exact
    search lists a row once)."""
    for j in range(k):  # one row's k neighbours
        if Int(knn_i.unsafe_load(row * k + j)) == col:
            return knn_d.unsafe_load(row * k + j)
    return Float32(0.0)


@always_inline
def dm_radius_row[SQUARED: Bool](offsets: DM_U32P, tails: DM_U32P, weights: DM_F32P, knn_i: DM_U32P, knn_d: DM_F32P,
                                 dst: DM_F32P, rad_at: Int, wsum_at: Int, v: Int, k: Int, floor: Float32):
    """Vertex v's local radius in the space of the k-NN over its edges of weight at least `floor`: its logarithm into
    dst[rad_at + v], NaN for a vertex without such an edge, and the sum of their weights into dst[wsum_at + v].
    `SQUARED`: the mean of the squared distances (module note "original radius"), else of the distances (module note
    "reported radius", the embedding's)."""
    var num = Float32(0.0)
    var den = Float32(0.0)
    for e in range(Int(offsets.unsafe_load(v)), Int(offsets.unsafe_load(v + 1))):  # v's row, in edge order
        var u = Int(tails.unsafe_load(e))
        var mu = weights.unsafe_load(e)
        if mu < floor:
            continue
        var forth = _knn_distance(knn_i, knn_d, v, u, k)
        var back = _knn_distance(knn_i, knn_d, u, v, k)
        var dd = forth
        if back > forth:
            dd = back
        comptime if SQUARED:
            dd = ftz(identical_mul(dd, dd))
        num = ftz(identical_mul_add(mu, dd, num))
        den = ftz(den + mu)
    dst.unsafe_store(wsum_at + v, den)
    if den > Float32(0.0):
        dst.unsafe_store(rad_at + v, identical_log(ftz(DM_EPSILON + identical_div(num, den))))
    else:
        # no edge, no radius: NaN, as umap-learn reports it (no cell reads the radius of such a vertex)
        dst.unsafe_store(rad_at + v, bitcast[DType.float32](UInt32(0x7FC00000)))


@always_inline
def dm_part_weights(dens: DM_F32P, n: Int, blk: Int):
    """Block blk of the fold of the rows' weight sums (DM_WSUM; a vertex without an edge holds 0): their sum in vertex
    order from zero into the block's first partial word."""
    var block = dm_block(n)
    var lo = blk * block
    var hi = min(lo + block, n)
    var t = Float32(0.0)
    for v in range(lo, hi):  # one block's vertices
        t = ftz(t + dens.unsafe_load(DM_WSUM * n + v))
    dens.unsafe_store(dm_part_at(n) + 2 * blk, t)


@always_inline
def dm_fin_weights(dens: DM_F32P, n: Int):
    """After `dm_part_weights` of every block (ONE thread): the sum of every kept edge's weight, the blocks' partials
    in block order from zero, into DM_S_MU_TOT."""
    var part = dm_part_at(n)
    var t = Float32(0.0)
    for j in range(dm_blocks(n)):  # the blocks' partials
        t = ftz(t + dens.unsafe_load(part + 2 * j))
    dens.unsafe_store(dm_scalar_at(n, DM_S_MU_TOT), t)


@always_inline
def dm_part_sum(dens: DM_F32P, x_at: Int, n: Int, blk: Int):
    """Block blk of the fold of dens[x_at ..] over the vertices with an edge: their sum in vertex order from zero into
    the block's first partial word and their count (an Int32's bits) into its second."""
    var block = dm_block(n)
    var lo = blk * block
    var hi = min(lo + block, n)
    var s = Float32(0.0)
    var c = Int32(0)
    for v in range(lo, hi):  # one block's vertices
        if _connected(dens, n, v):
            s = ftz(s + dens.unsafe_load(x_at + v))
            c += Int32(1)
    var part = dm_part_at(n)
    dens.unsafe_store(part + 2 * blk, s)
    dens.unsafe_store(part + 2 * blk + 1, bitcast[DType.float32](c))


@always_inline
def dm_fin_mean(dens: DM_F32P, n: Int, mean_word: Int):
    """After `dm_part_sum` of every block (ONE thread): the count m into DM_S_COUNT and the mean (the blocks' sums in
    block order from zero, over m; 0 for m = 0) into scalar word `mean_word`."""
    var part = dm_part_at(n)
    var s = Float32(0.0)
    var c = Int32(0)
    for j in range(dm_blocks(n)):  # the blocks' partials
        s = ftz(s + dens.unsafe_load(part + 2 * j))
        c += bitcast[DType.int32](dens.unsafe_load(part + 2 * j + 1))
    dens.unsafe_store(dm_scalar_at(n, DM_S_COUNT), bitcast[DType.float32](c))
    var mean = Float32(0.0)
    if c > Int32(0):
        mean = identical_div(s, Float32(Int(c)))
    dens.unsafe_store(dm_scalar_at(n, mean_word), mean)


@always_inline
def dm_part_spread(dens: DM_F32P, x_at: Int, n: Int, blk: Int, mean_word: Int):
    """Block blk of the second fold over the vertices with an edge: the sum of (x - mean)^2 into the block's first
    partial word and the sum of x R into its second (x = dens[x_at ..], the mean scalar word `mean_word`)."""
    var block = dm_block(n)
    var lo = blk * block
    var hi = min(lo + block, n)
    var mean = dens.unsafe_load(dm_scalar_at(n, mean_word))
    var sq = Float32(0.0)
    var dot = Float32(0.0)
    for v in range(lo, hi):  # one block's vertices
        if _connected(dens, n, v):
            var x = dens.unsafe_load(x_at + v)
            var dv = ftz(x - mean)
            sq = ftz(identical_mul_add(dv, dv, sq))
            dot = ftz(identical_mul_add(x, dens.unsafe_load(DM_R * n + v), dot))
    var part = dm_part_at(n)
    dens.unsafe_store(part + 2 * blk, sq)
    dens.unsafe_store(part + 2 * blk + 1, dot)


@always_inline
def dm_fin_spread_original(dens: DM_F32P, n: Int):
    """After `dm_part_spread(.., DM_RO * n, .., DM_S_MEAN_O)` of every block (ONE thread): the population standard
    deviation of the original log radii into DM_S_STD_O (0 for m = 0)."""
    var part = dm_part_at(n)
    var sq = Float32(0.0)
    for j in range(dm_blocks(n)):  # the blocks' partials
        sq = ftz(sq + dens.unsafe_load(part + 2 * j))
    var m = bitcast[DType.int32](dens.unsafe_load(dm_scalar_at(n, DM_S_COUNT)))
    var std = Float32(0.0)
    if m > Int32(0):
        std = identical_sqrt(identical_div(sq, Float32(Int(m))))
    dens.unsafe_store(dm_scalar_at(n, DM_S_STD_O), std)


@always_inline
def dm_fin_spread_epoch(dens: DM_F32P, n: Int, var_shift: Float32):
    """After `dm_part_spread(.., DM_RE * n, .., DM_S_MEAN_E)` of every block (ONE thread): the epoch's sigma, cov and
    whether it carries the term (module note "the epoch's words")."""
    var part = dm_part_at(n)
    var sq = Float32(0.0)
    var dot = Float32(0.0)
    for j in range(dm_blocks(n)):  # the blocks' partials
        sq = ftz(sq + dens.unsafe_load(part + 2 * j))
        dot = ftz(dot + dens.unsafe_load(part + 2 * j + 1))
    var m = bitcast[DType.int32](dens.unsafe_load(dm_scalar_at(n, DM_S_COUNT)))
    var std = Float32(0.0)
    var cov = Float32(0.0)
    var on = Float32(0.0)
    if m > Int32(1):
        std = identical_sqrt(ftz(identical_div(sq, Float32(Int(m))) + var_shift))
        cov = identical_div(dot, Float32(Int(m) - 1))
        if std > Float32(0.0):
            on = Float32(1.0)
    dens.unsafe_store(dm_scalar_at(n, DM_S_STD_E), std)
    dens.unsafe_store(dm_scalar_at(n, DM_S_COV), cov)
    dens.unsafe_store(dm_scalar_at(n, DM_S_ON), on)


@always_inline
def dm_scale_row(dens: DM_F32P, n: Int, v: Int):
    """R(v) from r_o(v) and the two original scalar words (module note); 0 without an edge or without a spread."""
    var std = dens.unsafe_load(dm_scalar_at(n, DM_S_STD_O))
    var r = Float32(0.0)
    if std > Float32(0.0) and _connected(dens, n, v):
        r = identical_div(ftz(dens.unsafe_load(DM_RO * n + v) - dens.unsafe_load(dm_scalar_at(n, DM_S_MEAN_O))), std)
    dens.unsafe_store(DM_R * n + v, r)


@always_inline
def dm_embed_row(source: DM_F32P, offsets: DM_U32P, tails: DM_U32P, scaled: DM_F32P, dens: DM_F32P, n: Int, v: Int,
                 width: Int, a: Float32, b: Float32, floor: Float32):
    """Vertex v's embedding radius of the epoch's snapshot `source` (n x width): S(v), R_e(v) and r_e(v) into THE
    DENSITY WORDS (module note "embedding radius"). Every edge of the row at or above `floor`, eligible this epoch or
    not."""
    var num = Float32(0.0)
    var den = Float32(0.0)
    for e in range(Int(offsets.unsafe_load(v)), Int(offsets.unsafe_load(v + 1))):  # v's row, in edge order
        if scaled.unsafe_load(e) < floor:
            continue
        var u = Int(tails.unsafe_load(e))
        var d2 = Float32(0.0)
        for c in range(width):  # the embedding's columns
            d2 = l2_sq_fold(d2, ftz(source.unsafe_load(v * width + c) - source.unsafe_load(u * width + c)))
        var dp = Float32(0.0)
        if d2 > Float32(0.0):
            dp = identical_pow(d2, b)
        var phi = identical_div(Float32(1.0), ftz(identical_mul_add(a, dp, Float32(1.0))))
        num = ftz(identical_mul_add(phi, d2, num))
        den = ftz(den + phi)
    dens.unsafe_store(DM_PHI * n + v, ftz(den + den))
    if den > Float32(0.0):
        var rad = ftz(DM_EPSILON + identical_div(num, den))
        dens.unsafe_store(DM_ERAD * n + v, rad)
        dens.unsafe_store(DM_RE * n + v, identical_log(rad))
    else:
        dens.unsafe_store(DM_ERAD * n + v, Float32(1.0))
        dens.unsafe_store(DM_RE * n + v, Float32(0.0))


@always_inline
def _dm_pull(dens: DM_F32P, n: Int, x: Int, phi: Float32, lean: Float32, dphi: Float32, mean: Float32,
             cov: Float32, std2: Float32) -> Float32:
    """w(x) dr(x) of one end x of an edge (module note "the edge's term"); `lean` = 1 - b (1 - phi)."""
    var dr = identical_mul(
        identical_div(phi, dens.unsafe_load(DM_PHI * n + x)),
        ftz(identical_div(lean, dens.unsafe_load(DM_ERAD * n + x)) + dphi),
    )
    var w = ftz(dens.unsafe_load(DM_R * n + x)
                - identical_div(identical_mul(cov, ftz(dens.unsafe_load(DM_RE * n + x) - mean)), std2))
    return identical_mul(w, dr)


@always_inline
def dm_epoch_vertex(source: DM_F32P, offsets: DM_U32P, tails: DM_U32P, scaled: DM_F32P, destination: DM_F32P,
                    dens: DM_F32P, v: Int, n: Int, width: Int, epoch: Int, alpha: Float32, rate: Int,
                    neg2ab: Float32, rep2b: Float32, a: Float32, b: Float32, seed: UInt64, dens_lambda: Float32,
                    floor: Float32):
    """ONE VERTEX OF ONE EPOCH of the density-augmented layout: the statements of
    umap/optimizer_identical_device.mojo `umap_identical_epoch_kernel_rt` at thread v, in their order (the edge's
    eligibility, the attraction added as the head's move and as the mirror edge's tail move, the Philox draws of the
    negative samples keyed (edge, epoch, slot), the repulsion, the row written once), with the edge's density term
    added to the attraction before its clip when the epoch carries it (DM_S_ON; module note "the edge's term").
    With DM_S_ON 0 the words written are that kernel's: the term's statements are not executed. Reads the snapshot
    and THE DENSITY WORDS; writes destination's row v only."""
    var epoch_f = Float32(epoch)
    var next_f = Float32(epoch + 1)
    var epoch_u = UInt32(epoch)
    var n_u = UInt32(n)
    var key = SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32((seed >> 32) & 0xFFFFFFFF))
    var x = Array[Float32, DM_WIDTH](fill=Float32(0.0))
    var acc = Array[Float32, DM_WIDTH](fill=Float32(0.0))
    # the differences to an edge's end and to a negative sample: filled once, each pair writes the coordinates it reads
    var delta = Array[Float32, DM_WIDTH](fill=Float32(0.0))
    var nd = Array[Float32, DM_WIDTH](fill=Float32(0.0))
    for c in range(width):
        x[c] = source.unsafe_load(v * width + c)
    var on = dens.unsafe_load(dm_scalar_at(n, DM_S_ON)) != Float32(0.0)
    var mean = dens.unsafe_load(dm_scalar_at(n, DM_S_MEAN_E))
    var std = dens.unsafe_load(dm_scalar_at(n, DM_S_STD_E))
    var cov = dens.unsafe_load(dm_scalar_at(n, DM_S_COV))
    var std2 = identical_mul(std, std)
    var ab = identical_mul(a, b)
    # dens_lambda (sum_e s_e) / n, the part of the edge's term that no edge changes
    var scale = identical_div(identical_mul(dens_lambda, dens.unsafe_load(dm_scalar_at(n, DM_S_MU_TOT))),
                              Float32(n))
    var begin = Int(offsets.unsafe_load(v))
    var end = Int(offsets.unsafe_load(v + 1))
    for e in range(begin, end):
        var s = scaled.unsafe_load(e)
        if Int(next_f * s) <= Int(epoch_f * s):
            continue
        var u = Int(tails.unsafe_load(e))
        var d2 = Float32(0.0)
        for c in range(width):
            delta[c] = ftz(x[c] - source.unsafe_load(u * width + c))
            d2 = l2_sq_fold(d2, delta[c])
        if d2 > Float32(0.0):
            var dp = identical_pow(d2, b)
            var base = ftz(identical_mul_add(a, dp, Float32(1.0)))
            var ratio = identical_div(dp, d2)
            var coeff = identical_div(identical_mul(neg2ab, ratio), base)
            var twice = Float32(0.0)
            # (an eligible edge is at or above the floor but for a rounding of s times the epoch at exactly one over
            # the epochs: such an edge is in no radius, so it carries no term and divides by no empty sum)
            var pulls = on and not (s < floor)
            if pulls:
                var phi = identical_div(Float32(1.0), base)
                var dphi = identical_div(identical_mul(ab, ratio), base)
                var lean = ftz(Float32(1.0) - identical_mul(b, ftz(Float32(1.0) - phi)))
                var pull = ftz(_dm_pull(dens, n, u, phi, lean, dphi, mean, cov, std2)
                               + _dm_pull(dens, n, v, phi, lean, dphi, mean, cov, std2))
                var term = identical_div(identical_mul(scale, pull), identical_mul(s, std))
                twice = ftz(term + term)
            for c in range(width):
                var held = umap_clip(ftz(identical_mul(coeff, delta[c])))
                if pulls:
                    held = ftz(held + umap_clip(ftz(identical_mul(twice, delta[c]))))
                var g = ftz(identical_mul(alpha, held))
                comptime if DM_LIVE_ROW:
                    x[c] = ftz(x[c] + g)
                    acc[c] = ftz(acc[c] + g)
                else:
                    acc[c] = ftz(acc[c] + g)
                    acc[c] = ftz(acc[c] + g)
        var draw = SIMD[DType.uint32, 4](0)
        for j in range(rate):
            var lane = j & 3
            if lane == 0:
                draw = philox4x32_10(
                    SIMD[DType.uint32, 4](UInt32(e & 0xFFFFFFFF), UInt32((e >> 32) & 0xFFFFFFFF), epoch_u,
                                          UInt32(j >> 2)),
                    key,
                )
            var other = Int(draw[lane] % n_u)
            if other == v:
                continue
            var n2 = Float32(0.0)
            for c in range(width):
                nd[c] = ftz(x[c] - source.unsafe_load(other * width + c))
                n2 = l2_sq_fold(n2, nd[c])
            if n2 > Float32(0.0):
                var np_ = identical_pow(n2, b)
                var push = identical_div(
                    rep2b,
                    identical_mul(ftz(Float32(0.001) + n2), ftz(identical_mul_add(a, np_, Float32(1.0)))),
                )
                for c in range(width):
                    var g = ftz(identical_mul(alpha, umap_clip(ftz(identical_mul(push, nd[c])))))
                    comptime if DM_LIVE_ROW:
                        x[c] = ftz(x[c] + g)
                    else:
                        acc[c] = ftz(acc[c] + g)
    for c in range(width):
        destination.unsafe_store(v * width + c, ftz(x[c] + acc[c]))
