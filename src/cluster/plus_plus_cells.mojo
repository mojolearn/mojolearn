# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE k-means++ SEEDING, ONE BODY (lane w520-s3a, 2026-12-20), and the cells it and the cluster lane's folds run.

`kmeans_plusplus_indices` is scikit-learn's `_kmeans_plusplus` (cluster/_kmeans.py): the first center uniform, then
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
  sq_dist_rows / sqdist_cell   squared euclidean distance by difference, features ascending (was x_cluster/bodies.mojo)
  the float-float fold         FOLD_CHUNK / FOLD_LANES, the FM_* element modes, ff_elem .. ff_of_f64 and
                               kpp_search_cell (was x_cluster/post_bodies.mojo, whose module note describes the fold)
  pp_chunk_lane_sum .. pp_scan_value   the k-means|| selection scan's per-lane steps (lane one-body-2, 2026-12-02):
                               block-cooperative on the device (`cluster/checks/plus_plus.mojo`), replayed lane by lane
                               on the host (`cluster/host/kmeans_oracle.mojo::host_inclusive_scan`); `tpb` is the
                               block width, `PLUS_PLUS_TPB` on both sides

Nothing here imports a GPU module; imports only the floor (checks/), the decomposition leaves x_decomp/ff.mojo and
x_decomp/host_cells.mojo, and the cluster leaf cluster/impl/detail/host_rng.mojo.
"""
from checks.numerics import ftz, identical_mul, identical_sqrt, identical_log64
from x_decomp.ff import FF, ff_add, ff_div, ff_f32, two_prod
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


# DEVIATION 5100 (fold order: features ascending) and 5101 (contraction:
# the product pinned, never fused into the chain). IDENTITY_PATHS row 110;
# check x_cluster/checks/dist_check.mojo.
@always_inline
def sq_dist_rows[REV: Bool = False](a: FPtr, i: Int, b: FPtr, j: Int, d: Int) -> Float32:
    """Squared euclidean distance of row `i` of `a` to row `j` of `b`, by
    DIFFERENCE (never the expanded norm form), one ascending chain over the
    features: `acc = ftz(acc + ftz(t * t))`, `t = ftz(ftz(a) - ftz(b))`."""
    var acc = Float32(0)
    for q in range(d):
        var f = d - 1 - q if REV else q
        var t = ftz(ftz(a[i * d + f]) - ftz(b[j * d + f]))
        acc = ftz(acc + ftz(identical_mul(t, t)))
    return acc


@always_inline
def sqdist_cell[REV: Bool = False](a: FPtr, na: Int, b: FPtr, nb: Int, d: Int, dst: FPtr, cell: Int):
    """out[i * nb + j] = sq_dist_rows(a, i, b, j)."""
    var i = cell // nb
    var j = cell - i * nb
    dst[cell] = sq_dist_rows[REV](a, i, b, j, d)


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
        return FF(ftz(a[t]), Float32(0))
    if mode == FM_SQRT:
        return FF(identical_sqrt(a[t]), Float32(0))
    if mode == FM_PROD:
        return two_prod(a[t], b[t])
    if mode == FM_MIN:
        return FF(ftz(_min_sel(a[t], b[t])), Float32(0))
    if mode == FM_WMIN:
        return two_prod(c[t], _min_sel(a[t], b[t]))
    if mode == FM_SQDIFF:
        var e = ftz(a[t] - b[t])
        return two_prod(e, e)
    return FF(a[t], b[t])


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
            acc = ff_add(acc, FF(a[i], b[i]))
        else:
            acc = ff_add(acc, FF(ftz(a[i]), Float32(0)))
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
        var nxt = ff_add(acc, FF(th[q], tl[q]))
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


# ---- the seeding's host primitives (lane w520-s3a): x_cluster/host/host_ops.mojo's HostOps and KMeans's host column
# (`KmeansPlusPlusHostOps`) both run these, so the two host columns and the device's kernels read the same cells


def kpp_search_host(closest: FPtr, w: FPtr, weighted: Bool, m: Int, vs: List[Float64], ids: IPtr):
    """ids[t] = `kpp_search_cell` of vs[t] over the running table of `closest` (times `w` when weighted): the chunk
    totals first (`ff_chunk_host`, the device's first stage), then each draw's walk. Once per pick."""
    var mode = FM_PROD if weighted else FM_VAL
    var nch = (m + FOLD_CHUNK - 1) // FOLD_CHUNK
    var th = List[Float32](length=nch, fill=Float32(0))
    var tl = List[Float32](length=nch, fill=Float32(0))
    for q in range(nch):  # small-loop(the fold's chunks: m / 1024)
        var v = ff_chunk_host(mode, closest, w, closest, q * FOLD_CHUNK, min(m, (q + 1) * FOLD_CHUNK))
        th[q] = v.hi
        tl[q] = v.lo
    var pth = th.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ptl = tl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for t in range(len(vs)):  # small-loop(the pick's 2 + log(k) draws)
        var v = ff_of_f64(vs[t])
        ids[t] = Int32(kpp_search_cell(mode, closest, w, pth, ptl, m, v.hi, v.lo))
    _ = th^  # read through their addresses above (AGENTS.md part 6)
    _ = tl^


def kpp_pots_host(dc: FPtr, closest: FPtr, w: FPtr, weighted: Bool, nt: Int, m: Int) -> List[Float64]:
    """Each candidate row t of `dc` (nt x m): the fold of min(dc, closest) (times `w` when weighted)."""
    var out = List[Float64](capacity=nt)
    for t in range(nt):  # small-loop(the pick's candidates)
        out.append(ff_to_f64(ff_fold_host(FM_WMIN if weighted else FM_MIN, dc + t * m, closest, w, m)))
    return out^


def kpp_take_host(dc_best: FPtr, closest: FPtr, m: Int):
    """closest = min(closest, the chosen candidate's row of distances)."""
    for j in range(m):  # small-loop(m: one compare per row, once per pick; the host column)
        var v = dc_best[j]
        if v < closest[j]:
            closest[j] = v


# ---- the one body


trait KmeansPlusPlusOps(Movable):
    """The primitives `kmeans_plusplus_indices` runs, over numbered float / int SLOTS (x_cluster/ops.mojo's model:
    a slot stays where the column keeps it, on the device or the host)."""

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

    def sum_ff(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int) raises -> Float64:
        """The float-float fold of n elements of `mode` over
        slots a, b, c (-1 when unused), as a double."""
        ...

    def kpp_search(mut self, closest: Int, w: Int, m: Int, vs: List[Float64], ids: Int) raises:
        """ids[t] = `kpp_search_cell` of vs[t] over the running
        table of closest (times w when w >= 0)."""
        ...

    def kpp_pots(mut self, dc: Int, closest: Int, w: Int, nt: Int, m: Int) raises -> List[Float64]:
        """Each candidate row t of dc (nt x m): the fold of min(dc, closest)
        (times w when w >= 0)."""
        ...

    def kpp_take(mut self, dc: Int, closest: Int, best: Int, m: Int) raises:
        """closest = min(closest, dc row best)."""
        ...


def kmeans_plusplus_indices[O: KmeansPlusPlusOps](
    mut ops: O, xs: Int, m: Int, d: Int, k: Int, mut rng: HostRng, w: List[Float32] = List[Float32](),
) raises -> List[Int]:
    """scikit-learn's `_kmeans_plusplus` over the m x d float32 rows already in slot `xs` (module note): the indices of
    the k picked rows, in pick order. `w`: the sample weights (empty: unit). `rng`: the splitmix64 stream the caller
    draws from (x_cluster's SplitMix64 and KMeans's HostRng are the same generator; the caller hands its state in and
    takes it back). Everything n-sized is the column's (the distances, the potentials' float-float fold, the search of
    the cumulative table, the closest distances); the host draws the uniforms and keeps the k-sized picks.

    CARE: per pick one gather of 2 + log(k) rows, one (2 + log(k)) x m distance block, one fold per candidate and one
    take; the uniforms and the argmin over the candidates on the host (2 + log(k) values). Serial by nature over the
    k picks (each pick's potentials read the previous pick's closest distances); parallel inside each primitive."""
    var weighted = len(w) > 0
    # audit w95a-census-ab (2026-12-14): the owned binary64 log, not the stdlib's (whose polynomial the default build
    # fused on its own)
    var n_trials = 2 + Int(identical_log64(Float64(k)))
    var ws = ops.put(w) if weighted else -1
    var picks = List[Int](capacity=k)
    var first = rng.next_index(m)
    picks.append(first)
    var ids = ops.zeros_i(n_trials)
    ops.set_i(ids, [Int32(first)])
    var cslot = ops.alloc(n_trials * d)
    ops.gather_rows(xs, d, ids, 1, cslot)
    var closest = ops.alloc(m)
    ops.sqdist(cslot, 1, xs, m, d, closest)
    var pot = ops.sum_ff(closest, ws, -1, m, FM_PROD if weighted else FM_VAL)
    var dc_s = ops.alloc(n_trials * m)
    for _c in range(1, k):  # driver-loop: over the k picks (serial by nature: each reads the last pick's distances)
        var vs = List[Float64](capacity=n_trials)
        for _t in range(n_trials):  # small-loop(n_trials: the pick's uniforms)
            vs.append(rng.next_unit() * pot)
        ops.kpp_search(closest, ws, m, vs, ids)
        ops.gather_rows(xs, d, ids, n_trials, cslot)
        # TOMBSTONE: MOJOLEARN_XCLUSTER_KPP_DISTINCT (dropped, EXP:1517) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-05-base); code recoverable at 8abbc66aef.
        # Restore: git apply experiments/removed/MOJOLEARN_XCLUSTER_KPP_DISTINCT.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: MOJOLEARN_XCLUSTER_KPP_DISTINCT (dropped / unmeasured arm; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 59bcf4d7c7.
        # Restore: git apply experiments/removed/MOJOLEARN_XCLUSTER_KPP_DISTINCT.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
        ops.sqdist(cslot, n_trials, xs, m, d, dc_s)
        var pots = ops.kpp_pots(dc_s, closest, ws, n_trials, m)
        var best = 0
        for t in range(1, n_trials):  # small-loop(n_trials: the candidates' potentials)
            if pots[t] < pots[best]:
                best = t
        ops.kpp_take(dc_s, closest, best, m)
        pot = pots[best]
        picks.append(Int(ops.get_i(ids, n_trials)[best]))
    return picks^


struct KmeansPlusPlusHostOps(KmeansPlusPlusOps):
    """The seeding's host primitives for a column that has no x_cluster HostOps (KMeans's host column, a leaf other
    groups import): slot 0 is the caller's m x d rows LENT by address (never copied), every other float slot owned.
    Each primitive is the host body x_cluster's HostOps runs (`kpp_search_host`, `kpp_pots_host`, `kpp_take_host`,
    `ff_fold_host`, `sqdist_cell` over the host's cores), so the picks are the device's."""
    var lent: Int
    var lent_n: Int
    var f: List[List[Float32]]
    var i: List[List[Int32]]

    def __init__(out self, x: FPtr, n: Int):
        """Slot 0: the caller's `n` float32 words at `x`, read in place (the caller keeps them alive and unchanged
        while this value lives)."""
        self.lent = Int(x)
        self.lent_n = n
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
        for t in range(n):  # small-loop(n: the pick's candidate ids)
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
            var r = Int(pi[t])
            for f in range(d):
                pd[t * d + f] = ps[r * d + f]

    def sqdist(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, dst: Int) raises:
        var pa = self._fp(a)
        var pb = self._fp(b)
        var po = self._fp(dst)

        def body(t: Int) {imm pa, imm pb, imm po, imm na, imm nb, imm d}:
            sqdist_cell(pa, na, pb, nb, d, po, t)

        host_cells(body, na * nb, 3 * d)

    def sum_ff(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int) raises -> Float64:
        return ff_to_f64(ff_fold_host(mode, self._fp(a), self._fp_or(b), self._fp_or(c), n))

    def kpp_search(mut self, closest: Int, w: Int, m: Int, vs: List[Float64], ids: Int) raises:
        kpp_search_host(self._fp(closest), self._fp_or(w), w >= 0, m, vs, self._ip(ids))

    def kpp_pots(mut self, dc: Int, closest: Int, w: Int, nt: Int, m: Int) raises -> List[Float64]:
        return kpp_pots_host(self._fp(dc), self._fp(closest), self._fp_or(w), w >= 0, nt, m)

    def kpp_take(mut self, dc: Int, closest: Int, best: Int, m: Int) raises:
        kpp_take_host(self._fp(dc) + best * m, self._fp(closest), m)


def kmeans_plusplus_host_centers(x: FPtr, n: Int, d: Int, k: Int, mut rng: HostRng, centers: FPtr) raises:
    """KMeans's host column: `kmeans_plusplus_indices` over the n x d rows at `x` (read in place), the k picked rows
    written to `centers` (k x d). Once per seeding."""
    var ops = KmeansPlusPlusHostOps(x, n * d)
    var picks = kmeans_plusplus_indices(ops, 0, n, d, k, rng)
    for c in range(k):  # small-loop(k: the picked rows' copy)
        for f in range(d):
            centers[c * d + f] = x[picks[c] * d + f]
