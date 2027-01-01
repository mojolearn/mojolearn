# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Doublet detection (Scrublet; Wolock, Lopez and Klein 2019, Cell Systems 8:281), the bodies (lane
sc-scrublet-1, 2026-11-28). One source: the device kernels (x_prep/scrublet_device.mojo) launch one thread per
work item of each body and the host column (x_prep/host/scrublet_host.mojo) runs the same bodies over its pool, so
the host and every GPU vendor give the same words by construction. No device and no Python import here.

Reference: the `scrublet` package 0.2.3 (`Scrublet.scrub_doublets`, `simulate_doublets`, `pipeline_normalize`,
`pipeline_zscore`, `pipeline_pca`, `_nearest_neighbor_classifier`, `call_doublets`) and scikit-image's
`threshold_minimum` (the automatic threshold Scrublet calls).

THE PIPELINE, the steps implemented and their defaults (n observed cells, G genes, g selected genes, m = floor(n *
sim_doublet_ratio) simulated doublets, N = n + m):
  1. totals: each observed cell's total count over ALL G genes (Scrublet's `_total_counts_obs`).
  2. doublets: pair i draws its two parents from the splitmix64 stream seeded by `random_state` (words 2i and
     2i + 1 of the stream, `db_draw`); its raw counts are the parents' counts added (parent 1 first), its total the
     parents' totals added (Scrublet: `E1 + E2`, `tots1 + tots2`; no UMI subsampling).
  3. normalise: every cell (observed and simulated) scaled to the observed cells' mean total (`target`):
     x * (target / total); a zero total scales by 0. Optionally log10(1 + x) (`log_transform`, default off, as
     Scrublet). Scrublet's own second normalisation uses a fixed 1e6 target: only `log_transform` sees the
     difference (the z-score is scale free).
  4. genes: the caller's boolean mask (None: every gene); Scrublet's own count / variability filter is not run.
  5. z-score: each gene's mean and standard deviation (ddof 0) over the OBSERVED cells, applied to every cell; a
     zero deviation scales by one.
  6. PCA: fitted on the observed cells' z-scores (the project's PCA, through its native table: on the device its
     device-view op over the fit's own buffers), every cell projected with the fitted mean and components
     (`db_project`).
  7. k-NN: the project's exact k-NN over all N cells in PCA space (squared euclidean), k_adj + 1 neighbours, the
     cell itself left out (`db_score`; on the device the neighbors table's device-view search).
  8. scores: Scrublet's Bayesian score from the fraction of simulated neighbours, with its standard error.
  9. threshold: given, or THE AUTOMATIC THRESHOLD (`db_threshold_minimum`, below).

THE FOLD ORDER. Every sum runs in ascending index order. A sum over cells is cut into fixed chunks of DB_CHUNK
cells (a constant, never a hardware or data quantity): one item per chunk sums its cells ascending, then one item
folds the chunk sums ascending. Every float a body stores goes through the x_prep prims (`add`, `sub`, `mul`,
`div`, `sqrtf`: the flush, the pinned product and the portable division and root), so no step depends on a vendor
math call or on fused arithmetic.
"""
from checks.numerics import ftz, portable_log1pf
from x_prep.prims import add, sub, mul, div, sqrtf
from core.splitmix64 import splitmix64

comptime DbF32P = MutPointer[Float32, MutAnyOrigin]
comptime DbI32P = MutPointer[Int32, MutAnyOrigin]
comptime DbU32P = MutPointer[UInt32, MutAnyOrigin]
comptime DbU8P = MutPointer[UInt8, MutAnyOrigin]


@always_inline
def db_f32(address: Int) -> DbF32P:
    return DbF32P(unsafe_from_address=address)


@always_inline
def db_i32(address: Int) -> DbI32P:
    return DbI32P(unsafe_from_address=address)


#: Cells one partial sum covers (THE FOLD ORDER above).
comptime DB_CHUNK = 1024
#: The automatic threshold's histogram bins and smoothing cap (scikit-image `threshold_minimum` defaults).
comptime DB_BINS = 256
comptime DB_MAX_ITER = 10000
#: The automatic threshold's outcome words.
comptime DB_THRESHOLD_OK = 0
comptime DB_THRESHOLD_NO_MODES = 1
#: ln(10), the log10 of `log_transform`.
comptime _DB_LN10 = Float32(2.3025851)


@always_inline
def db_chunks(count: Int) -> Int:
    """The fixed chunks of `count` cells (at least one)."""
    var c = (count + DB_CHUNK - 1) // DB_CHUNK
    return c if c > 0 else 1


@always_inline
def db_draw(seed: UInt64, k: Int, n: Int) -> Int:
    """Word k (from 0) of the splitmix64 stream seeded `seed` (core/splitmix64.mojo `splitmix64`, which adds
    the stream increment before it mixes), as a cell index in [0, n): the same word a serial walk of the stream
    reaches at its k-th step, so every item draws its own words."""
    return Int(splitmix64(seed + UInt64(k) * UInt64(0x9E3779B97F4A7C15)) % UInt64(n))


# ---------------------------------------------------------------- 1, 2: totals and doublets


@always_inline
def db_total_dense(x: DbF32P, genes_all: Int, r: Int) -> Float32:
    """Row r's total over its G words, ascending."""
    var s = Float32(0)
    var base = r * genes_all
    for c in range(genes_all):
        s = add(s, x.unsafe_load(base + c))
    return s


@always_inline
def db_total_csr(data: DbF32P, indptr: DbI32P, r: Int) -> Float32:
    """Row r's total over its stored words, in stored order."""
    var s = Float32(0)
    for e in range(Int(indptr.unsafe_load(r)), Int(indptr.unsafe_load(r + 1))):
        s = add(s, data.unsafe_load(e))
    return s


@always_inline
def db_pair(seed: UInt64, n: Int, i: Int, pairs: DbI32P, tot: DbF32P):
    """Doublet i: its two parents (stream words 2i, 2i + 1) into pairs[2i], pairs[2i + 1], and its total
    tot[n + i] = tot[p1] + tot[p2] (the observed totals are written by an earlier stage)."""
    var p1 = db_draw(seed, 2 * i, n)
    var p2 = db_draw(seed, 2 * i + 1, n)
    pairs.unsafe_store(2 * i, Int32(p1))
    pairs.unsafe_store(2 * i + 1, Int32(p2))
    tot.unsafe_store(n + i, add(tot.unsafe_load(p1), tot.unsafe_load(p2)))


@always_inline
def db_sum_part(src: DbF32P, count: Int, b: Int) -> Float32:
    """Chunk b's sum of src[b * DB_CHUNK ..), ascending."""
    var s = Float32(0)
    var lo = b * DB_CHUNK
    var hi = min(lo + DB_CHUNK, count)
    for r in range(lo, hi):
        s = add(s, src.unsafe_load(r))
    return s


@always_inline
def db_sum_fold(parts: DbF32P, np: Int) -> Float32:
    """The chunk sums folded ascending."""
    var s = Float32(0)
    for b in range(np):
        s = add(s, parts.unsafe_load(b))
    return s


@always_inline
def db_target(parts: DbF32P, np: Int, n: Int) -> Float32:
    """The observed cells' mean total."""
    return div(db_sum_fold(parts, np), Float32(n))


@always_inline
def db_scale(target: Float32, total: Float32) -> Float32:
    """A cell's normalisation factor: target / total, 0 for a zero total (its counts are all zero)."""
    if not (ftz(total) > Float32(0)):
        return Float32(0)
    return div(target, total)


# ---------------------------------------------------------------- 3, 4: the normalised rows of the selected genes


@always_inline
def db_finish(v: Float32, scale: Float32, log_transform: Bool) -> Float32:
    """A cell's normalised value: v * scale, then log10(1 + .) when asked."""
    var y = mul(v, scale)
    if log_transform:
        y = div(ftz(portable_log1pf(y)), _DB_LN10)
    return y


@always_inline
def db_value_dense(x: DbF32P, genes_all: Int, genes: DbI32P, g: Int, pairs: DbI32P, scale: DbF32P, n: Int,
                   log_transform: Bool, t: Int) -> Float32:
    """Item t = r * g + j of the N x g block: gene genes[j] of cell r, from 0 plus the cell's word (an observed
    cell) or plus parent 1's word then parent 2's (a doublet), normalised."""
    var r = t // g
    var c = Int(genes.unsafe_load(t - r * g))
    var v = Float32(0)
    if r < n:
        v = add(v, x.unsafe_load(r * genes_all + c))
    else:
        var i = r - n
        v = add(v, x.unsafe_load(Int(pairs.unsafe_load(2 * i)) * genes_all + c))
        v = add(v, x.unsafe_load(Int(pairs.unsafe_load(2 * i + 1)) * genes_all + c))
    return db_finish(v, scale.unsafe_load(r), log_transform)


@always_inline
def db_colmap_clear(colmap: DbI32P, c: Int):
    colmap.unsafe_store(c, Int32(-1))


@always_inline
def db_colmap_set(colmap: DbI32P, genes: DbI32P, j: Int):
    colmap.unsafe_store(Int(genes.unsafe_load(j)), Int32(j))


@always_inline
def _db_scatter(z: DbF32P, base: Int, data: DbF32P, indices: DbI32P, indptr: DbI32P, colmap: DbI32P, row: Int):
    for e in range(Int(indptr.unsafe_load(row)), Int(indptr.unsafe_load(row + 1))):
        var j = Int(colmap.unsafe_load(Int(indices.unsafe_load(e))))
        if j >= 0:
            z.unsafe_store(base + j, add(z.unsafe_load(base + j), data.unsafe_load(e)))


@always_inline
def db_row_csr(z: DbF32P, data: DbF32P, indices: DbI32P, indptr: DbI32P, colmap: DbI32P, g: Int, pairs: DbI32P,
               scale: DbF32P, n: Int, log_transform: Bool, r: Int):
    """Row r of the N x g block from a CSR X: zeros, then the stored words of the selected genes added in stored
    order (an observed cell's row, or parent 1's row then parent 2's), then normalised. For a CSR X with one
    stored word per (row, gene) these are `db_value_dense`'s words: the same adds from 0 in the same order."""
    var base = r * g
    for j in range(g):
        z.unsafe_store(base + j, Float32(0))
    if r < n:
        _db_scatter(z, base, data, indices, indptr, colmap, r)
    else:
        var i = r - n
        _db_scatter(z, base, data, indices, indptr, colmap, Int(pairs.unsafe_load(2 * i)))
        _db_scatter(z, base, data, indices, indptr, colmap, Int(pairs.unsafe_load(2 * i + 1)))
    var s = scale.unsafe_load(r)
    for j in range(g):
        z.unsafe_store(base + j, db_finish(z.unsafe_load(base + j), s, log_transform))


# ---------------------------------------------------------------- 5: the z-score over the observed cells


@always_inline
def db_mean_part(z: DbF32P, g: Int, n: Int, t: Int) -> Float32:
    """Item t = b * g + j: chunk b's sum of gene j over the observed cells, ascending."""
    var b = t // g
    var j = t - b * g
    var s = Float32(0)
    var lo = b * DB_CHUNK
    var hi = min(lo + DB_CHUNK, n)
    for r in range(lo, hi):
        s = add(s, z.unsafe_load(r * g + j))
    return s


@always_inline
def db_dev_part(z: DbF32P, mean: DbF32P, g: Int, n: Int, t: Int) -> Float32:
    """Item t = b * g + j: chunk b's sum of (z - mean_j)^2 of gene j over the observed cells, ascending."""
    var b = t // g
    var j = t - b * g
    var mj = mean.unsafe_load(j)
    var s = Float32(0)
    var lo = b * DB_CHUNK
    var hi = min(lo + DB_CHUNK, n)
    for r in range(lo, hi):
        var d = sub(z.unsafe_load(r * g + j), mj)
        s = add(s, mul(d, d))
    return s


@always_inline
def db_gene_fold(parts: DbF32P, g: Int, np: Int, j: Int) -> Float32:
    """Gene j's chunk sums folded ascending."""
    var s = Float32(0)
    for b in range(np):
        s = add(s, parts.unsafe_load(b * g + j))
    return s


@always_inline
def db_gene_mean(parts: DbF32P, g: Int, np: Int, n: Int, j: Int) -> Float32:
    return div(db_gene_fold(parts, g, np, j), Float32(n))


@always_inline
def db_gene_std(parts: DbF32P, g: Int, np: Int, n: Int, j: Int) -> Float32:
    """The deviation with ddof 0 (Scrublet's `sparse_var`); one for a constant gene."""
    var sd = sqrtf(div(db_gene_fold(parts, g, np, j), Float32(n)))
    if sd == Float32(0):
        return Float32(1)
    return sd


@always_inline
def db_zscore(z: DbF32P, mean: DbF32P, std: DbF32P, g: Int, t: Int):
    var j = t - (t // g) * g
    z.unsafe_store(t, div(sub(z.unsafe_load(t), mean.unsafe_load(j)), std.unsafe_load(j)))


# ---------------------------------------------------------------- 6: the projection


@always_inline
def db_project(z: DbF32P, mean: DbF32P, comp: DbF32P, g: Int, c: Int, t: Int) -> Float32:
    """Item t = r * c + q: cell r's coordinate on component q, sum over the genes ascending of
    (z - mean_j) * comp[q, j] (PCA's `transform` with the fitted mean and components)."""
    var r = t // c
    var q = t - r * c
    var s = Float32(0)
    var zr = r * g
    var cq = q * g
    for j in range(g):
        s = add(s, mul(sub(z.unsafe_load(zr + j), mean.unsafe_load(j)), comp.unsafe_load(cq + j)))
    return s


# ---------------------------------------------------------------- 7, 8: the scores


@always_inline
def db_score(ids: DbU32P, kq: Int, k: Int, n: Int, m: Int, rho: Float32, se_rho: Float32, r: Int,
             scores: DbF32P, errors: DbF32P):
    """Cell r's score and standard error. Its neighbour row holds kq = k + 1 ids nearest first: the cell itself
    is left out (the first entry equal to r; when the search did not return it, the last entry), and of the first
    k others the simulated ones (id >= n) are counted. Then Scrublet's Bayesian form:
      q = (nd + 1) / (k + 2), r_s = m / n,
      Ld = q rho / r_s / (1 - rho - q (1 - rho - rho / r_s)),
      se_q = sqrt(q (1 - q) / (k + 3)),
      se_Ld = q rho / r_s / (1 - rho - q (1 - rho - rho / r_s))^2 * sqrt((se_q / q (1 - rho))^2 + (se_rho / rho (1 - q))^2)."""
    var base = r * kq
    var taken = 0
    var sim = 0
    var skipped = False
    for e in range(kq):
        var cell = Int(ids.unsafe_load(base + e))
        if not skipped and cell == r:
            skipped = True
            continue
        if taken < k:
            taken += 1
            if cell >= n:
                sim += 1
    var one = Float32(1)
    var kf = Float32(k)
    var q = div(add(Float32(sim), one), add(kf, Float32(2)))
    var rs = div(Float32(m), Float32(n))
    var a = div(mul(q, rho), rs)
    var den = sub(sub(one, rho), mul(q, sub(sub(one, rho), div(rho, rs))))
    scores.unsafe_store(r, div(a, den))
    var se_q = sqrtf(div(mul(q, sub(one, q)), add(kf, Float32(3))))
    var t1 = mul(div(se_q, q), sub(one, rho))
    var t2 = mul(div(se_rho, rho), sub(one, q))
    errors.unsafe_store(r, mul(div(a, mul(den, den)), sqrtf(add(mul(t1, t1), mul(t2, t2)))))


# ---------------------------------------------------------------- 9: THE AUTOMATIC THRESHOLD


@always_inline
def db_minmax_part(scores: DbF32P, n: Int, m: Int, b: Int, parts: DbF32P):
    """Chunk b of the m simulated scores (scores[n ..]): its minimum and maximum into parts[2b], parts[2b + 1]
    (exact, any order)."""
    var lo = b * DB_CHUNK
    var hi = min(lo + DB_CHUNK, m)
    var mn = scores.unsafe_load(n + lo)
    var mx = mn
    for i in range(lo + 1, hi):
        var v = scores.unsafe_load(n + i)
        if v < mn:
            mn = v
        if v > mx:
            mx = v
    parts.unsafe_store(2 * b, mn)
    parts.unsafe_store(2 * b + 1, mx)


@always_inline
def db_minmax_fold(parts: DbF32P, np: Int, range_out: DbF32P):
    var mn = parts.unsafe_load(0)
    var mx = parts.unsafe_load(1)
    for b in range(1, np):
        var a = parts.unsafe_load(2 * b)
        var c = parts.unsafe_load(2 * b + 1)
        if a < mn:
            mn = a
        if c > mx:
            mx = c
    range_out.unsafe_store(0, mn)
    range_out.unsafe_store(1, mx)


@always_inline
def db_bin(v: Float32, lo: Float32, hi: Float32) -> Int:
    """The histogram bin of v in [lo, hi]: floor((v - lo) * DB_BINS / (hi - lo)), the top edge in the last bin.
    Called only when hi > lo."""
    var t = div(mul(sub(v, lo), Float32(DB_BINS)), sub(hi, lo))
    # audit-9: the float bounds are tested before the conversion, so it only ever sees a value in (0, DB_BINS):
    # Int() of a NaN, an infinity or an out-of-range float is vendor-defined (the host's cvttss2si, PTX cvt.rzi
    # and AMD's v_cvt_i32_f32 give different words), and a score of 0 / 0 or x / 0 makes one. NaN goes to bin 0.
    if not (t > Float32(0)):
        return 0
    if not (t < Float32(DB_BINS)):
        return DB_BINS - 1
    return Int(t)


@always_inline
def db_hist_part(scores: DbF32P, n: Int, m: Int, range_in: DbF32P, b: Int, parts: DbI32P):
    """Chunk b's counts of the simulated scores per bin into parts[b * DB_BINS ..] (integers: exact)."""
    var row = b * DB_BINS
    for k in range(DB_BINS):
        parts.unsafe_store(row + k, Int32(0))
    var lo = range_in.unsafe_load(0)
    var hi = range_in.unsafe_load(1)
    if not (hi > lo):
        return
    var first = b * DB_CHUNK
    var last = min(first + DB_CHUNK, m)
    for i in range(first, last):
        var k = db_bin(scores.unsafe_load(n + i), lo, hi)
        parts.unsafe_store(row + k, parts.unsafe_load(row + k) + Int32(1))


@always_inline
def db_hist_fold(parts: DbI32P, np: Int, k: Int) -> Int32:
    var s = Int32(0)
    for b in range(np):
        s += parts.unsafe_load(b * DB_BINS + k)
    return s


@always_inline
def _db_smooth(h: DbF32P, i: Int) -> Float32:
    """scipy `uniform_filter1d(h, 3)` at bin i, mode 'reflect' (the edge bin repeated): (left + h_i + right) / 3,
    added left to right."""
    var left = h.unsafe_load(i - 1) if i > 0 else h.unsafe_load(0)
    var right = h.unsafe_load(i + 1) if i + 1 < DB_BINS else h.unsafe_load(DB_BINS - 1)
    return div(add(add(left, h.unsafe_load(i)), right), Float32(3))


@always_inline
def _db_maxima(h: DbF32P, first_two: DbI32P) -> Int:
    """scikit-image's `find_local_maxima_idx`: walk the bins with a direction that starts rising; a fall while
    rising records a maximum and turns the direction, a rise while falling turns it back (plateaus are one
    maximum, at their last bin). Returns the count; the first two indices go to first_two."""
    var count = 0
    var rising = True
    for i in range(DB_BINS - 1):
        var a = h.unsafe_load(i)
        var c = h.unsafe_load(i + 1)
        if rising:
            if c < a:
                rising = False
                if count < 2:
                    first_two.unsafe_store(count, Int32(i))
                count += 1
        elif c > a:
            rising = True
    return count


def db_threshold_minimum(hist: DbI32P, range_in: DbF32P, h: DbF32P, nh: DbF32P, first_two: DbI32P,
                         dst: DbF32P) -> Int:
    """scikit-image `threshold_minimum(scores, nbins=256)`: the histogram (counts in `hist`, bins of equal width
    over [lo, hi] = range_in) smoothed by `_db_smooth` until it has fewer than three maxima (at most DB_MAX_ITER
    rounds); exactly two maxima give the threshold, the centre lo + (bin + 0.5) (hi - lo) / DB_BINS of the
    lowest smoothed bin between them (the first one on a tie). Returns DB_THRESHOLD_OK and writes dst[0], or
    DB_THRESHOLD_NO_MODES (one value, not two maxima, or the round cap reached, scikit-image's two refusals).
    `h`, `nh` are DB_BINS words of scratch, `first_two` two.

    A FIXED-SIZE SERIAL UNIT, NOT A PASS OVER CELLS: each smoothing round reads the whole previous round and the
    rounds run until the maxima count settles, over the DB_BINS-word histogram only (at most DB_MAX_ITER rounds of
    DB_BINS words), so its cost is independent of the number of cells. Every pass over cells before it (the
    scores, their range, the per-chunk histograms and their fold) is parallel. The device runs this body as ONE
    launch of ONE thread inside the fit (x_prep/scrublet_device.mojo `db_threshold_kernel`; its outcome word stays
    on the device), the host on the calling thread: the same body, the same words."""
    var lo = range_in.unsafe_load(0)
    var hi = range_in.unsafe_load(1)
    if not (hi > lo):
        return DB_THRESHOLD_NO_MODES
    for k in range(DB_BINS):
        h.unsafe_store(k, Float32(Int(hist.unsafe_load(k))))
    var count = 0
    var counter = 0
    var now = h  # the last round's histogram: the two scratch rows change places a round, no word is copied back
    var then = nh
    for it in range(DB_MAX_ITER):  # driver-loop: over smoothing rounds of a DB_BINS-word histogram
        counter = it
        for k in range(DB_BINS):
            then.unsafe_store(k, _db_smooth(now, k))
        swap(now, then)
        count = _db_maxima(now, first_two)
        if count < 3:
            break
    if count != 2 or counter == DB_MAX_ITER - 1:
        return DB_THRESHOLD_NO_MODES
    var m0 = Int(first_two.unsafe_load(0))
    var m1 = Int(first_two.unsafe_load(1))
    var best = m0
    var low = now.unsafe_load(m0)
    for k in range(m0 + 1, m1 + 1):
        var v = now.unsafe_load(k)
        if v < low:
            low = v
            best = k
    var width = div(sub(hi, lo), Float32(DB_BINS))
    dst.unsafe_store(0, add(lo, mul(add(Float32(best), Float32(0.5)), width)))
    return DB_THRESHOLD_OK


@always_inline
def db_above_part(scores: DbF32P, total: Int, threshold: DbF32P, b: Int) -> Int32:
    """Chunk b of `total` scores: how many exceed the threshold (integers: exact)."""
    var thr = threshold.unsafe_load(0)
    var c = Int32(0)
    var lo = b * DB_CHUNK
    var hi = min(lo + DB_CHUNK, total)
    for i in range(lo, hi):
        if scores.unsafe_load(i) > thr:
            c += 1
    return c


@always_inline
def db_count_fold(parts: DbI32P, np: Int) -> Int32:
    var s = Int32(0)
    for b in range(np):
        s += parts.unsafe_load(b)
    return s


@always_inline
def db_call(scores: DbF32P, errors: DbF32P, threshold: DbF32P, r: Int, z: DbF32P, predicted: DbU8P):
    """Observed cell r's call: predicted[r] = 1 when its score exceeds the threshold, and Scrublet's z-score
    (Ld - threshold) / se."""
    var thr = threshold.unsafe_load(0)
    var v = scores.unsafe_load(r)
    predicted.unsafe_store(r, UInt8(1) if v > thr else UInt8(0))
    z.unsafe_store(r, div(sub(v, thr), errors.unsafe_load(r)))


# ---------------------------------------------------------------- the plan (the door and both columns)


def db_round_half_even(x: Float64) -> Int:
    """numpy `round` (half to even) of a non-negative value, as Scrublet's `int(round(.))`."""
    var f = Int(x)
    var frac = x - Float64(f)
    if frac > 0.5:
        return f + 1
    if frac < 0.5:
        return f
    return f + 1 if f % 2 == 1 else f


def db_check(n: Int, genes_all: Int, g: Int, m: Int, k: Int, k_adj: Int, c: Int) raises:
    """The size refusals, before any allocation."""
    if n < 2 or genes_all < 1:
        raise Error("ValueError: mojolearn Scrublet: X needs at least 2 cells and 1 gene")
    if g < 1:
        raise Error("ValueError: mojolearn Scrublet: gene_mask selects no gene")
    if m < 1:
        raise Error("ValueError: mojolearn Scrublet: sim_doublet_ratio * n_samples must give at least one "
                    "simulated doublet, got " + String(m))
    if k < 1:
        raise Error("ValueError: mojolearn Scrublet: n_neighbors must be >= 1, got " + String(k))
    if k_adj + 1 > n + m:
        raise Error("ValueError: mojolearn Scrublet: the adjusted neighbour count (" + String(k_adj)
                    + ") must be below the number of observed and simulated cells (" + String(n + m) + ")")
    if c < 1 or c > n or c > g:
        raise Error("ValueError: mojolearn Scrublet: n_prin_comps must be in [1, min(n_samples, n_genes)] = [1, "
                    + String(min(n, g)) + "], got " + String(c))
    var big = 2147483647
    # the kernels' item counts are Int32 words (N x g, N x (k_adj + 1), N x n_prin_comps)
    if (n + m) > big // g or (n + m) > big // (k_adj + 1) or (n + m) > big // c:
        raise Error("ValueError: mojolearn Scrublet: the cell, gene and neighbour counts exceed the native "
                    "Int32 indexing bound")
