# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE k-means++ SEEDING, ONE BODY (lane w520-s3a, 2026-12-20), and the cells it and the cluster lane's folds run.

`kmeans_plusplus_indices` is scikit-learn's `_kmeans_plusplus` (cluster/_kmeans.py): the first center uniform (with
sample weights: drawn with probability proportional to them, `kmeans_plusplus_slots`), then
`2 + int(log(n_clusters))` candidates per pick drawn by `searchsorted(cumsum(closest), u * pot)` (side left,
clipped), each candidate's potential `sum(min(closest, d_cand))` (times the sample weights when given), the lowest
potential under a strict `<`. It is generic over `KmeansPlusPlusOps`, the primitives it needs, and EVERY k-means++
seeding runs it: KMeans (cluster/impl/detail/kmeans.mojo: its classic arm and k-means||'s recluster, on the device
through x_cluster's DeviceOps over the fit's own buffers; cluster/host/kmeans_oracle.mojo: the host column, through
`KmeansPlusPlusHostOps` below), MiniBatchKMeans, BisectingKMeans, BayesianGaussianMixture's k-means++ init and the
kmeans_plusplus function (x_cluster/common.mojo `greedy_kmeans_pp_indices_slot`, over x_cluster's ClusterOps, which
refines this trait). KMeans's former own seeding (cuVS's `kmeansPlusPlus`: `2 + ceil(log(k))` trials, Float32
block sums) is gone with this: bits change on every column together.

The cells below are the ones both columns of that seeding read, moved here unchanged so the host column of KMeans (a
leaf other groups import) runs the same words as the device:
  sqdist_cell                  squared euclidean distance by difference, features ascending (was x_cluster/bodies.mojo;
                               the matrix layout of distance_cells.mojo `sqeuclidean_rows`, the one distance body;
                               the wrapper sq_dist_rows beside it deleted by lane w530-t4)
  centre_distance              KMeans.transform's cell: the root of `sqeuclidean_rows`
  the float-float fold         FOLD_CHUNK / FOLD_LANES, the FM_* element modes, ff_elem .. ff_of_f64 and
                               kpp_search_cell (was x_cluster/post_bodies.mojo, whose module note describes the fold)
  pp_chunk_lane_sum .. pp_scan_value   the k-means|| selection scan's per-lane steps (lane one-body-2, 2026-12-02):
                               block-cooperative on the device (`cluster/checks/plus_plus.mojo`), replayed lane by lane
                               on the host (`cluster/host/kmeans_oracle.mojo::host_inclusive_scan`); `tpb` is the
                               block width, `PLUS_PLUS_TPB` on both sides

Nothing here imports a GPU module; imports only the floor (checks/), the decomposition leaves x_decomp/ff.mojo and
x_decomp/host_cells.mojo, the cluster leaf cluster/impl/detail/host_rng.mojo and the neighbors leaf
neighbors/impl/distance/detail/distance_cells.mojo (the one distance body).
"""
from checks.numerics import ftz, identical_mul, identical_sqrt, identical_log64
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows  # lane w530-t3: the one distance body
from x_decomp.ff import FF, ff_add, ff_div, ff_f32, ff_mul, two_prod
from x_decomp.host_cells import host_cells
from cluster.impl.detail.host_rng import HostRng

comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]


@always_inline
def pp_chunk_lane_sum[tpb: Int](
    a: MutPointer[Float32, MutAnyOrigin], begin: Int, end: Int, tid: Int
) -> Float32:
    """Stage 1, lane `tid` of a chunk `[begin, end)`: `acc += a[i]` for `i = begin + tid, + tpb, ... < end`, from
    0.0, unflushed (the block sum follows)."""
    var acc = Float32(0.0)
    var i = begin + tid
    while i < end:
        acc += a.unsafe_load(i)
        i += tpb
    return acc


@always_inline
def pp_scan_lane_live(n: Int, begin: Int, c0: Int, tid: Int, chunk: Int) -> Bool:
    """Stage 3: whether lane `tid` of step `c0` of the chunk starting at `begin` holds an element."""
    return begin + c0 + tid < n and c0 + tid < chunk


@always_inline
def pp_scan_value(base: Float32, carry: Float32, inc: Float32) -> Float32:
    """Stage 3, one element: the chunk's exclusive offset, the carry of the chunk's earlier steps, then the lane's
    inclusive block prefix, added in that order."""
    return base + carry + inc


# DEVIATION 5100 (fold order: features ascending). IDENTITY_PATHS row 110; check x_cluster/checks/dist_check.mojo.
# Lane w530-t3 (2026-12-20): THE ONE pairwise distance body, neighbors/impl/distance/detail/distance_cells.mojo
# `sqeuclidean_rows` (one fused multiply-add per term; the copy with the product rounded before the add, DEVIATION
# 5101, is gone: OPTICS, MeanShift, Affinity Propagation, FlowSOM, the bisecting tree, k-means++ and every x_cluster
# kernel take the by-difference chain every other family takes; BITS CHANGE on every column together). The cell below
# is the matrix layout of that body (no arithmetic of its own); its fault arms are neighbors/sabotage/distance_*. Lane
# w530-t4 (the w530-t3 audit's leftover): the wrapper `sq_dist_rows(a, i, b, j, d)`, a second name for the body, is
# deleted; every caller calls `sqeuclidean_rows(a, i * d, b, j * d, d)` itself (no alias kept).
@always_inline
def sqdist_cell(a: FPtr, na: Int, b: FPtr, nb: Int, d: Int, dst: FPtr, cell: Int):
    """out[i * nb + j] = the squared euclidean distance of row i of `a` to row j of `b` (distance_cells.mojo
    `sqeuclidean_rows`)."""
    var i = cell // nb
    var j = cell - i * nb
    dst[unsafe_offset=cell] = sqeuclidean_rows(a, i * d, b, j * d, d)


@always_inline
def centre_distance(x: FPtr, x_at: Int, c: FPtr, c_at: Int, d: Int) -> Float32:
    """THE ONE cell of KMeans.transform, on the host and on every device: the euclidean distance of the row x[x_at ..]
    to the centre c[c_at ..], the root of the one distance body's sum (`sqeuclidean_rows`), the words MiniBatchKMeans,
    BisectingKMeans and Birch answer.

    BY DIFFERENCES, not |x|^2 + |c|^2 - 2 x.c (lane w920a): the expansion loses a distance that is small beside the
    norms. The row (30003, 40004) is 5 from the centre (30000, 40000), and in float32 the expansion answers 0. The
    assignment keeps the expansion, where only the order of the costs is read."""
    return identical_sqrt(sqeuclidean_rows(x, x_at, c, c_at, d))


comptime FOLD_CHUNK = 1024
comptime FOLD_LANES = 256

#: the element of a fold: a[t]
comptime FM_VAL = 0
#: sqrt(a[t])
comptime FM_SQRT = 1
#: a[t] * b[t], exact (two-product)
comptime FM_PROD = 2
#: min(a[t], b[t]) (`a if a < b else b`)
comptime FM_MIN = 3
#: c[t] * min(a[t], b[t]), exact
comptime FM_WMIN = 4
#: the float-float value (a[t], b[t]) (a fold of chunk totals)
comptime FM_FF = 5
#: (a[t] - b[t])^2, the difference rounded once (float32), its square exact
#: (two-product): MiniBatchKMeans' squared center shift (lane n3)
comptime FM_SQDIFF = 6


@always_inline
def _min_sel(v: Float32, c: Float32) -> Float32:
    return v if v < c else c


@always_inline
def ff_elem(mode: Int, a: FPtr, b: FPtr, c: FPtr, t: Int) -> FF:
    if mode == FM_VAL:
        return FF(ftz(a[unsafe_offset=t]), Float32(0))
    if mode == FM_SQRT:
        return FF(identical_sqrt(a[unsafe_offset=t]), Float32(0))
    # (a product's operands are flushed first: the Apple GPU reads a subnormal weight as zero, and another column's
    # product of it with a large value is a normal number)
    if mode == FM_PROD:
        return two_prod(ftz(a[unsafe_offset=t]), ftz(b[unsafe_offset=t]))
    if mode == FM_MIN:
        return FF(ftz(_min_sel(a[unsafe_offset=t], b[unsafe_offset=t])), Float32(0))
    if mode == FM_WMIN:
        return two_prod(ftz(c[unsafe_offset=t]), ftz(_min_sel(a[unsafe_offset=t], b[unsafe_offset=t])))
    if mode == FM_SQDIFF:
        var e = ftz(a[unsafe_offset=t] - b[unsafe_offset=t])
        return two_prod(e, e)
    return FF(a[unsafe_offset=t], b[unsafe_offset=t])


@always_inline
def ff_lane(mode: Int, a: FPtr, b: FPtr, c: FPtr, base: Int, end: Int, lane: Int) -> FF:
    """Lane `lane` of the chunk [base, end): its values ascending."""
    var acc = FF(Float32(0), Float32(0))
    var t = base + lane
    while t < end:
        acc = ff_add(acc, ff_elem(mode, a, b, c, t))
        t += FOLD_LANES
    return acc


def ff_chunk_host(mode: Int, a: FPtr, b: FPtr, c: FPtr, base: Int, end: Int) -> FF:
    """The device block's chunk total, walked on the host: the same lanes,
    the same tree."""
    var hi = List[Float32](length=FOLD_LANES, fill=Float32(0))
    var lo = List[Float32](length=FOLD_LANES, fill=Float32(0))
    for q in range(FOLD_LANES):
        var v = ff_lane(mode, a, b, c, base, end, q)
        hi[q] = v.hi
        lo[q] = v.lo
    var off = FOLD_LANES // 2
    while off > 0:
        for q in range(off):
            var v = ff_add(FF(hi[q], lo[q]), FF(hi[q + off], lo[q + off]))
            hi[q] = v.hi
            lo[q] = v.lo
        off //= 2
    return FF(hi[0], lo[0])


def ff_fold_host(mode: Int, a: FPtr, b: FPtr, c: FPtr, n: Int) -> FF:
    """The whole fold of n elements on the host (chunks, then the chunk
    totals again until one is left)."""
    if n <= 0:
        return FF(Float32(0), Float32(0))
    var nch = (n + FOLD_CHUNK - 1) // FOLD_CHUNK
    var th = List[Float32](length=nch, fill=Float32(0))
    var tl = List[Float32](length=nch, fill=Float32(0))
    for q in range(nch):
        var v = ff_chunk_host(mode, a, b, c, q * FOLD_CHUNK, min(n, (q + 1) * FOLD_CHUNK))
        th[q] = v.hi
        tl[q] = v.lo
    while nch > 1:
        var m = (nch + FOLD_CHUNK - 1) // FOLD_CHUNK
        var nh = List[Float32](length=m, fill=Float32(0))
        var nl = List[Float32](length=m, fill=Float32(0))
        var ph = th.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pl = tl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        for q in range(m):
            var v = ff_chunk_host(FM_FF, ph, pl, ph, q * FOLD_CHUNK, min(nch, (q + 1) * FOLD_CHUNK))
            nh[q] = v.hi
            nl[q] = v.lo
        th = nh^
        tl = nl^
        nch = m
    return FF(th[0], tl[0])


@always_inline
def ff_strided_lane(
    ff_in: Bool, a: FPtr, b: FPtr, off: Int, step: Int, base: Int, end: Int, lane: Int
) -> FF:
    """`ff_lane` over the strided sequence s[t] = a[off + t * step]: FM_VAL
    elements (`ff_in` False) or FM_FF elements (a, b) (`ff_in` True), lane
    `lane` of the chunk [base, end), ascending (lane fix-c1-cluster: a
    column of a row-major matrix, or one column's chunk totals)."""
    var acc = FF(Float32(0), Float32(0))
    var t = base + lane
    while t < end:
        var i = off + t * step
        if ff_in:
            acc = ff_add(acc, FF(a[unsafe_offset=i], b[unsafe_offset=i]))
        else:
            acc = ff_add(acc, FF(ftz(a[unsafe_offset=i]), Float32(0)))
        t += FOLD_LANES
    return acc


def ff_strided_chunk_host(
    ff_in: Bool, a: FPtr, b: FPtr, off: Int, step: Int, base: Int, end: Int
) -> FF:
    """`ff_chunk_host` over `ff_strided_lane`: the device block's chunk
    total (`device_post.ff_cols_chunk_kernel`), walked on the host."""
    var hi = List[Float32](length=FOLD_LANES, fill=Float32(0))
    var lo = List[Float32](length=FOLD_LANES, fill=Float32(0))
    for q in range(FOLD_LANES):
        var v = ff_strided_lane(ff_in, a, b, off, step, base, end, q)
        hi[q] = v.hi
        lo[q] = v.lo
    var o = FOLD_LANES // 2
    while o > 0:
        for q in range(o):
            var v = ff_add(FF(hi[q], lo[q]), FF(hi[q + o], lo[q + o]))
            hi[q] = v.hi
            lo[q] = v.lo
        o //= 2
    return FF(hi[0], lo[0])


def ff_col_fold_host(a: FPtr, n: Int, d: Int, f: Int) -> FF:
    """The float-float fold of column f of the row-major n x d matrix a,
    the levels `DeviceOps.center_cols` launches: chunks of FOLD_CHUNK rows,
    then the chunk totals of the column the same way until one is left
    (`ff_fold_host`'s levels on the column)."""
    if n <= 0:
        return FF(Float32(0), Float32(0))
    var nch = (n + FOLD_CHUNK - 1) // FOLD_CHUNK
    var th = List[Float32](length=nch, fill=Float32(0))
    var tl = List[Float32](length=nch, fill=Float32(0))
    for q in range(nch):
        var v = ff_strided_chunk_host(
            False, a, a, f, d, q * FOLD_CHUNK, min(n, (q + 1) * FOLD_CHUNK)
        )
        th[q] = v.hi
        tl[q] = v.lo
    while nch > 1:
        var m = (nch + FOLD_CHUNK - 1) // FOLD_CHUNK
        var nh = List[Float32](length=m, fill=Float32(0))
        var nl = List[Float32](length=m, fill=Float32(0))
        var ph = th.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pl = tl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        for q in range(m):
            var v = ff_strided_chunk_host(
                True, ph, pl, 0, 1, q * FOLD_CHUNK, min(nch, (q + 1) * FOLD_CHUNK)
            )
            nh[q] = v.hi
            nl[q] = v.lo
        th = nh^
        tl = nl^
        nch = m
    return FF(th[0], tl[0])


@always_inline
def ff_mean_cell(hi: Float32, lo: Float32, n: Int) -> Float32:
    """The float32 mean of a float-float sum (hi, lo) over n values: the
    float-float quotient by n (n as float-float, exact below 2^48), rounded
    once to float32. One body for the device kernel and the host column."""
    var nh = Float32(n)
    var nl = Float32(n - Int(nh))
    return ff_f32(ff_div(FF(hi, lo), FF(nh, nl)))


@always_inline
def center_cell(x: Float32, mean: Float32) -> Float32:
    """`bisect_fit`'s centered word: ftz(ftz(x) - ftz(mean))."""
    return ftz(ftz(x) - ftz(mean))


@always_inline
def ff_ge(x: FF, y: FF) -> Bool:
    """x >= y, (hi, lo) lexicographic: the one comparison both columns use."""
    if x.hi != y.hi:
        return x.hi > y.hi
    return x.lo >= y.lo


def ff_to_f64(x: FF) -> Float64:
    """hi + lo, exact in a double (48 significant bits)."""
    return Float64(x.hi) + Float64(x.lo)


def ff_of_f64(v: Float64) -> FF:
    """A double as float-float (host scalar): the nearest float, then the
    nearest float of the rest."""
    var hi = Float32(v)
    return FF(hi, Float32(v - Float64(hi)))


@always_inline
def kpp_search_cell(
    mode: Int, a: FPtr, b: FPtr, th: FPtr, tl: FPtr, n: Int, vh: Float32, vl: Float32
) -> Int:
    """searchsorted(cum, v, side='left') clipped to n - 1, where cum is the
    fold's running table: the first chunk whose running total (the chunk
    totals summed ascending) reaches v, then that chunk's values summed
    ascending from the total before it; the chunk's last index when the walk
    falls short by rounding. `mode` FM_VAL (a = closest) or FM_PROD
    (a = closest, b = weights)."""
    var v = FF(vh, vl)
    var nch = (n + FOLD_CHUNK - 1) // FOLD_CHUNK
    var acc = FF(Float32(0), Float32(0))
    var ch = -1
    for q in range(nch):
        var nxt = ff_add(acc, FF(th[unsafe_offset=q], tl[unsafe_offset=q]))
        if ff_ge(nxt, v):
            ch = q
            break
        acc = nxt
    if ch < 0:
        return n - 1
    var end = min(n, (ch + 1) * FOLD_CHUNK)
    for t in range(ch * FOLD_CHUNK, end):
        acc = ff_add(acc, ff_elem(mode, a, b, a, t))
        if ff_ge(acc, v):
            return t
    return end - 1


# ---- THE RULE'S CELLS (lane w520-s3a): scikit-learn's `_kmeans_plusplus` step by step, one body each, inlined by the
# device kernels (x_cluster/kpp_device.mojo) and run by the host columns (below)


@always_inline
def kpp_draw_cell(u_hi: Float32, u_lo: Float32, pot_hi: Float32, pot_lo: Float32) -> FF:
    """One candidate's target `u * pot` (scikit-learn: `random_state.uniform(size=n_local_trials) * current_pot`):
    the uniform (a double of the splitmix64 stream, carried as float-float) times the current potential, in
    float-float, so the device needs no double and the host column computes the same words."""
    return ff_mul(FF(u_hi, u_lo), FF(pot_hi, pot_lo))


@always_inline
def kpp_less(x: FF, y: FF) -> Bool:
    """x < y on normalized float-float values ((hi, lo) lexicographic: the exact sums' order)."""
    return not ff_ge(x, y)


@always_inline
def kpp_best_cell(ph: FPtr, pl: FPtr, nt: Int) -> Int:
    """scikit-learn's `best_candidate = np.argmin(candidates_pot)`: the FIRST strictly smallest candidate potential."""
    var best = 0
    for t in range(1, nt):
        if kpp_less(FF(ph[unsafe_offset=t], pl[unsafe_offset=t]), FF(ph[unsafe_offset=best], pl[unsafe_offset=best])):
            best = t
    return best


@always_inline
def kpp_take_cell(dc_best: FPtr, closest: FPtr, j: Int):
    """`closest_dist_sq = np.minimum(closest_dist_sq, distance_to_candidates[best_candidate])` for row j."""
    var v = dc_best[unsafe_offset=j]
    if v < closest[unsafe_offset=j]:
        closest[unsafe_offset=j] = v


@always_inline
def kpp_uniforms(k: Int, n_trials: Int, mut rng: HostRng) -> List[Float32]:
    """Every pick's uniforms drawn up front, in the stream's order (the picks draw nothing else), each double carried
    as float-float: (k - 1) * n_trials pairs (hi, lo). Once per seeding."""
    var us = List[Float32](capacity=2 * max(k - 1, 0) * n_trials)
    for _q in range(max(k - 1, 0) * n_trials):  # small-loop((k - 1) x (2 + log k) host draws)
        var u = ff_of_f64(rng.next_unit())
        us.append(u.hi)
        us.append(u.lo)
    return us^


# ---- the host column's primitives (x_cluster/host/host_ops.mojo's HostOps and `KmeansPlusPlusHostOps` run these)


def kpp_draw_search_host(closest: FPtr, w: FPtr, weighted: Bool, m: Int, us: FPtr, pick: Int, nt: Int, pot: FPtr,
                         ids: IPtr):
    """ids[t] = `kpp_search_cell` of `kpp_draw_cell(us[pick, t], pot)` over the running table of `closest` (times `w`
    when weighted): the chunk totals first (`ff_chunk_host`, the device's first stage), then each draw's walk."""
    var mode = FM_PROD if weighted else FM_VAL
    var nch = (m + FOLD_CHUNK - 1) // FOLD_CHUNK
    var th = List[Float32](length=max(nch, 1), fill=Float32(0))
    var tl = List[Float32](length=max(nch, 1), fill=Float32(0))
    for q in range(nch):  # small-loop(the fold's chunks: m / 1024)
        var v = ff_chunk_host(mode, closest, w, closest, q * FOLD_CHUNK, min(m, (q + 1) * FOLD_CHUNK))
        th[q] = v.hi
        tl[q] = v.lo
    var pth = th.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ptl = tl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for t in range(nt):  # small-loop(the pick's 2 + log(k) draws)
        var at = 2 * (pick * nt + t)
        var v = kpp_draw_cell(us[unsafe_offset=at], us[unsafe_offset=at + 1], pot[unsafe_offset=0], pot[unsafe_offset=1])
        ids[unsafe_offset=t] = Int32(kpp_search_cell(mode, closest, w, pth, ptl, m, v.hi, v.lo))
    _ = th^  # read through their addresses above (AGENTS.md part 6)
    _ = tl^


def kpp_choose_host(dc: FPtr, closest: FPtr, w: FPtr, weighted: Bool, nt: Int, m: Int, ids: IPtr, pot: FPtr,
                    picks: IPtr, c: Int):
    """Each candidate's potential (the fold of min(dc, closest), times `w` when weighted), the first strict minimum,
    then pot = its potential, picks[c] = its row, closest = min(closest, its distances)."""
    var ph = List[Float32](length=nt, fill=Float32(0))
    var pl = List[Float32](length=nt, fill=Float32(0))
    for t in range(nt):  # small-loop(the pick's candidates)
        var v = ff_fold_host(FM_WMIN if weighted else FM_MIN, dc.unsafe_offset(t * m), closest, w, m)
        ph[t] = v.hi
        pl[t] = v.lo
    var pph = ph.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ppl = pl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var best = kpp_best_cell(pph, ppl, nt)
    pot[unsafe_offset=0] = ph[best]
    pot[unsafe_offset=1] = pl[best]
    picks[unsafe_offset=c] = ids[unsafe_offset=best]
    for j in range(m):  # small-loop(m: one compare per row, once per pick; the host column)
        kpp_take_cell(dc.unsafe_offset(best * m), closest, j)
    _ = ph^
    _ = pl^


def kpp_pot0_host(closest: FPtr, w: FPtr, weighted: Bool, m: Int, pot: FPtr):
    """The first potential: the fold of closest (times `w` when weighted) into pot[0], pot[1]."""
    var v = ff_fold_host(FM_PROD if weighted else FM_VAL, closest, w, closest, m)
    pot[unsafe_offset=0] = v.hi
    pot[unsafe_offset=1] = v.lo


# ---- the one body


trait KmeansPlusPlusOps(Movable):
    """The primitives `kmeans_plusplus_slots` runs, over numbered float / int SLOTS (x_cluster/ops.mojo's model: a slot
    stays where the column keeps it, on the device or the host). Nothing here reads a slot back to the host: the
    loop's state (the potential, the candidates, the picks) stays in the column."""

    def put(mut self, v: List[Float32]) raises -> Int:
        """A new float slot holding `v`."""
        ...

    def zeros_i(mut self, n: Int) raises -> Int:
        ...

    def alloc(mut self, n: Int) raises -> Int:
        """A new float slot of `n` values that a primitive is about to fill
        completely (`sqdist`, `pdist`): on the device NOT initialized, where
        `zeros` writes n zeros first; on the host `zeros`."""
        ...

    def get_i(mut self, slot: Int, n: Int) raises -> List[Int32]:
        ...

    def set_i(mut self, slot: Int, v: List[Int32]) raises:
        """Writes v into the first len(v) words of the int slot (lane/neural-pass133)."""
        ...

    def gather_rows(mut self, src: Int, d: Int, idx: Int, m: Int, dst: Int) raises:
        """dst[t * d + f] = src[idx[t] * d + f], t < m (lane/neural-pass108)."""
        ...

    def sqdist(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, dst: Int) raises:
        """out[i, j] = squared distance of a[i] and b[j] (`sqdist_cell`)."""
        ...

    def kpp_prepare(mut self, m: Int, nt: Int) raises:
        """Every scratch buffer the loop over picks needs, made once before it (the host columns: nothing)."""
        ...

    def kpp_pot0(mut self, closest: Int, w: Int, m: Int, pot: Int) raises:
        """pot[0..1] = the fold of closest (times w when w >= 0): `kpp_pot0_host`'s words."""
        ...

    def kpp_draw_search(mut self, closest: Int, w: Int, m: Int, us: Int, pick: Int, nt: Int, pot: Int,
                        ids: Int) raises:
        """ids[t] = the row the pick's draw t lands on (`kpp_draw_search_host`'s words)."""
        ...

    def kpp_choose(mut self, dc: Int, closest: Int, w: Int, nt: Int, m: Int, ids: Int, pot: Int, picks: Int,
                   c: Int) raises:
        """The pick's best candidate taken (`kpp_choose_host`'s words): pot, picks[c] and closest updated in place."""
        ...


def kmeans_plusplus_slots[O: KmeansPlusPlusOps](
    mut ops: O, xs: Int, m: Int, d: Int, k: Int, mut rng: HostRng, w: List[Float32] = List[Float32](),
    local_trials: Int = 0, w_slot: Int = -1,
) raises -> Int:
    """scikit-learn's `_kmeans_plusplus` over the m x d float32 rows already in slot `xs` (module note): the int slot
    holding the k picked row indices, in pick order, left where the column keeps it. `w`: the sample weights (empty:
    unit). `rng`: the splitmix64 stream the caller draws from (x_cluster's SplitMix64 and KMeans's HostRng are the same
    generator; the caller hands its state in and takes it back): the first index, then every pick's 2 + log(k)
    uniforms, drawn up front in that order. `local_trials` (lane w849): the candidates a pick, scikit-learn's
    n_local_trials; 0 its default, 2 + log(k).

    CARE: before the loop one upload of the uniforms ((k - 1)(2 + log k) float-float pairs) and the first row; per pick
    one search launch per draw set, one gather of 2 + log(k) rows, one (2 + log(k)) x m distance block, one fold per
    candidate and one choose-and-take: NO read-back inside the loop (the potential, the candidates' rows and the picks
    stay in the column; the tuned no-sync form of lane/gap-nv-classical2). Serial by nature over the k picks (each
    reads the previous pick's closest distances); parallel inside each primitive."""
    # `w_slot` (lane w997; OPEN_WORK E0 w913b (5): `kmeans_plusplus`' sample_weight read where it lies): the m weights
    # already in a float slot of `ops` (a device array lent to the column, or the caller's host words put there
    # once), in place of the list `w`; -1 for every other caller. The search and choose cells read the slot as they
    # read the list's. One compare a call.
    var weighted = len(w) > 0 or w_slot >= 0
    # audit w95a-census-ab (2026-12-14): the owned binary64 log, not the stdlib's (whose polynomial the default build
    # fused on its own); scikit-learn: n_local_trials = 2 + int(np.log(n_clusters))
    var n_trials = local_trials if local_trials > 0 else 2 + Int(identical_log64(Float64(k)))
    var ws = w_slot if w_slot >= 0 else (ops.put(w) if weighted else -1)
    var us = -1
    var picks = -1
    var ids = -1
    var cslot = -1
    var closest = -1
    var pot = -1
    var dc_s = -1
    if weighted:
        # THE FIRST CENTRE UNDER sample_weight (audit w997a's finding, fixed by lane w1008; BITS CHANGE for every
        # weighted seeding, on every column together): scikit-learn 1.9.1 `_kmeans_plusplus` draws it with
        # probability proportional to the weights (`random_state.choice(n_samples, p=sample_weight /
        # sample_weight.sum())`), where this body drew it uniformly. The stream's first draw is one uniform u in
        # the place of the uniform index; the row is the search of u * sum(w) in the running table of the weights,
        # by the picks' own cells (`kpp_pot0` and `kpp_draw_search` over a slot of ones times w), in the column: no
        # weight and no index comes to the host. Then the pick's own choose with its one candidate writes picks[0],
        # the closest distances and the potential. Paid by a weighted seeding only: one upload of m ones, one more
        # 1 x m distance launch, once.
        var u0 = ff_of_f64(rng.next_unit())
        us = ops.put(kpp_uniforms(k, n_trials, rng))
        picks = ops.zeros_i(k)
        ids = ops.zeros_i(n_trials)
        cslot = ops.alloc(n_trials * d)
        closest = ops.alloc(m)
        pot = ops.alloc(2)
        ops.kpp_prepare(m, n_trials)
        dc_s = ops.alloc(n_trials * m)
        var first_u: List[Float32] = [u0.hi, u0.lo]
        var u0s = ops.put(first_u)
        var ones = ops.put(List[Float32](length=m, fill=Float32(1.0)))
        ops.kpp_pot0(ones, ws, m, pot)
        ops.kpp_draw_search(ones, ws, m, u0s, 0, 1, pot, ids)
        ops.gather_rows(xs, d, ids, 1, cslot)
        ops.sqdist(cslot, 1, xs, m, d, closest)
        ops.sqdist(cslot, 1, xs, m, d, dc_s)
        ops.kpp_choose(dc_s, closest, ws, 1, m, ids, pot, picks, 0)
    else:
        var first = rng.next_index(m)
        us = ops.put(kpp_uniforms(k, n_trials, rng))
        picks = ops.zeros_i(k)
        ops.set_i(picks, [Int32(first)])
        ids = ops.zeros_i(n_trials)
        ops.set_i(ids, [Int32(first)])
        cslot = ops.alloc(n_trials * d)
        ops.gather_rows(xs, d, ids, 1, cslot)
        closest = ops.alloc(m)
        ops.sqdist(cslot, 1, xs, m, d, closest)
        pot = ops.alloc(2)
        ops.kpp_prepare(m, n_trials)  # every scratch buffer of the loop over picks, once (the device columns)
        ops.kpp_pot0(closest, ws, m, pot)
        dc_s = ops.alloc(n_trials * m)
    for c in range(1, k):  # driver-loop: over the k picks (serial by nature: each reads the last pick's distances)
        ops.kpp_draw_search(closest, ws, m, us, c - 1, n_trials, pot, ids)
        ops.gather_rows(xs, d, ids, n_trials, cslot)
        # TOMBSTONE: MOJOLEARN_XCLUSTER_KPP_DISTINCT (dropped, EXP:1517) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-05-base); code recoverable at 8abbc66aef.
        # Restore: git apply experiments/removed/MOJOLEARN_XCLUSTER_KPP_DISTINCT.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: MOJOLEARN_XCLUSTER_KPP_DISTINCT (dropped / unmeasured arm; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 59bcf4d7c7.
        # Restore: git apply experiments/removed/MOJOLEARN_XCLUSTER_KPP_DISTINCT.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
        ops.sqdist(cslot, n_trials, xs, m, d, dc_s)
        ops.kpp_choose(dc_s, closest, ws, n_trials, m, ids, pot, picks, c)
    return picks


def kmeans_plusplus_indices[O: KmeansPlusPlusOps](
    mut ops: O, xs: Int, m: Int, d: Int, k: Int, mut rng: HostRng, w: List[Float32] = List[Float32](),
    local_trials: Int = 0,
) raises -> List[Int]:
    """`kmeans_plusplus_slots` with the k indices read back ONCE, after the loop (for a caller that needs them on the
    host: MiniBatchKMeans' candidates, BGMM's init, the kmeans_plusplus function)."""
    var picks = kmeans_plusplus_slots(ops, xs, m, d, k, rng, w, local_trials)
    var got = ops.get_i(picks, k)
    var out = List[Int](capacity=k)
    for c in range(k):  # small-loop(k: the picked ids, widened once)
        out.append(Int(got[c]))
    return out^


struct KmeansPlusPlusHostOps(KmeansPlusPlusOps):
    """The seeding's host primitives for a column that has no x_cluster HostOps (KMeans's host column, a leaf other
    groups import): slot 0 is the caller's m x d rows LENT by address (never copied), every other float slot owned.
    Each primitive is the host body x_cluster's HostOps runs (`kpp_draw_search_host`, `kpp_choose_host`,
    `kpp_pot0_host`, `sqdist_cell` over the host's cores), so the picks are the device's."""
    var lent: Int
    var f: List[List[Float32]]
    var i: List[List[Int32]]

    def __init__(out self, x: FPtr):
        """Slot 0: the caller's float32 words at `x`, read in place (the caller keeps them alive and unchanged while
        this value lives)."""
        self.lent = Int(x)
        self.f = List[List[Float32]]()
        self.f.append(List[Float32]())
        self.i = List[List[Int32]]()

    def _fp(mut self, slot: Int) -> FPtr:
        if slot == 0:
            return FPtr(unsafe_from_address=self.lent)
        return self.f[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def _fp_or(mut self, slot: Int) -> FPtr:
        return self._fp(slot) if slot >= 0 else self._fp(0)

    def _ip(mut self, slot: Int) -> IPtr:
        return self.i[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def put(mut self, v: List[Float32]) raises -> Int:
        var c = v.copy()
        if len(c) == 0:
            c.append(Float32(0))
        self.f.append(c^)
        return len(self.f) - 1

    def zeros_i(mut self, n: Int) raises -> Int:
        self.i.append(List[Int32](length=max(n, 1), fill=Int32(0)))
        return len(self.i) - 1

    def alloc(mut self, n: Int) raises -> Int:
        self.f.append(List[Float32](length=max(n, 1), fill=Float32(0)))
        return len(self.f) - 1

    def get_i(mut self, slot: Int, n: Int) raises -> List[Int32]:
        if n > len(self.i[slot]):
            raise Error("k-means++ host: get_i of " + String(n) + " values from a slot of " + String(len(self.i[slot])))
        var out = List[Int32](capacity=n)
        for t in range(n):  # small-loop(n: the picked ids)
            out.append(self.i[slot][t])
        return out^

    def set_i(mut self, slot: Int, v: List[Int32]) raises:
        if len(v) > len(self.i[slot]):
            raise Error("k-means++ host: set_i of " + String(len(v)) + " values into a slot of "
                + String(len(self.i[slot])))
        for t in range(len(v)):  # small-loop(len(v): a pick's ids)
            self.i[slot][t] = v[t]

    def gather_rows(mut self, src: Int, d: Int, idx: Int, m: Int, dst: Int) raises:
        var ps = self._fp(src)
        var pi = self._ip(idx)
        var pd = self._fp(dst)
        for t in range(m):  # small-loop(m: the pick's 2 + log(k) rows)
            var r = Int(pi[unsafe_offset=t])
            for f in range(d):
                pd[unsafe_offset=t * d + f] = ps[unsafe_offset=r * d + f]

    def sqdist(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, dst: Int) raises:
        var pa = self._fp(a)
        var pb = self._fp(b)
        var po = self._fp(dst)

        def body(t: Int) {imm pa, imm pb, imm po, imm na, imm nb, imm d}:
            sqdist_cell(pa, na, pb, nb, d, po, t)

        host_cells(body, na * nb, 3 * d)

    def kpp_prepare(mut self, m: Int, nt: Int) raises:
        """Every scratch buffer the loop over picks needs, made once before it (the host columns: nothing)."""
        pass

    def kpp_pot0(mut self, closest: Int, w: Int, m: Int, pot: Int) raises:
        kpp_pot0_host(self._fp(closest), self._fp_or(w), w >= 0, m, self._fp(pot))

    def kpp_draw_search(mut self, closest: Int, w: Int, m: Int, us: Int, pick: Int, nt: Int, pot: Int,
                        ids: Int) raises:
        kpp_draw_search_host(self._fp(closest), self._fp_or(w), w >= 0, m, self._fp(us), pick, nt, self._fp(pot),
                             self._ip(ids))

    def kpp_choose(mut self, dc: Int, closest: Int, w: Int, nt: Int, m: Int, ids: Int, pot: Int, picks: Int,
                   c: Int) raises:
        kpp_choose_host(self._fp(dc), self._fp(closest), self._fp_or(w), w >= 0, nt, m, self._ip(ids),
                        self._fp(pot), self._ip(picks), c)


def kmeans_plusplus_host_centers(x: FPtr, n: Int, d: Int, k: Int, mut rng: HostRng, centers: FPtr) raises:
    """KMeans's host column: `kmeans_plusplus_indices` over the n x d rows at `x` (read in place), the k picked rows
    written to `centers` (k x d). Once per seeding."""
    var ops = KmeansPlusPlusHostOps(x)
    var picks = kmeans_plusplus_indices(ops, 0, n, d, k, rng)
    for c in range(k):  # small-loop(k: the picked rows' copy)
        for f in range(d):
            centers[unsafe_offset=c * d + f] = x[unsafe_offset=picks[c] * d + f]
