# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SPECTRAL CO-CLUSTERING AND SPECTRAL BICLUSTERING (lane w738, 2026-12-23): scikit-learn 1.9.1's
sklearn/cluster/_bicluster.py SpectralCoclustering (Dhillon 2001) and SpectralBiclustering (Kluger et al. 2003), their
steps on bodies the library already has:

  the matrix steps (normalisations, projections, stacking)   x_decomp/decomp_kit_run.mojo `DKit`, the decomposition
                                                             family's kit: every operation on the device of a GPU
                                                             library, on the host's cores of a CPU one
  the singular vectors   'randomized': the one randomized_svd driver (XD_RANDOMIZED_SVD); 'arpack': the spectral
                         family's Lanczos on the smaller side's Gram matrix (cluster/bicluster_lanczos.mojo), as
                         scipy.sparse.linalg.svds runs ARPACK
  the k-means            KMeans' fit, or MiniBatchKMeans' (mini_batch=True), through their own entries

so nothing numerical is defined here and the answer has the same bits wherever those bodies do.

WHERE THIS DEPARTS FROM scikit-learn, and why:
  * the leading singular vectors are the ones left out with either solver, as in both papers and scikit-learn's own
    'randomized' route. scipy's svds answers its values ascending and `_svd` drops the first vectors of either order,
    so scikit-learn's 'arpack' route drops the smallest one it asked for and keeps the constant one: its labels for two
    co-clusters are that vector's rounding, another on each machine. Here both solvers keep the same vectors.
  * a row or a column that sums to zero is scaled by zero (its normalised words are zero); scikit-learn divides by the
    root of zero and then refuses the infinity it made.
  * the bistochastic iteration stops at the reference's change of 1e-5 or, since these words are float32, when the
    change no longer shrinks and is within the matrix's own rounding.
One co-cluster is refused as scikit-learn refuses it: its one singular vector is the one left out, and the k-means asks
for a column.

A word read back decides the bistochastic loop's end once per iteration; the k-means fits take their rows from host
words, so the few columns they cluster come down once. No loop over rows here. No module state."""
from core.device_route import DeviceRoute
from core.host_finite_scan import host_all_finite_f32
from core.host_predict_threads import host_list_ptr
from cluster.bicluster_lanczos import bicluster_ncv, bicluster_top_eigenpairs
from cluster.kmeans_native_api import KMeansFitRequest, KMeansFoldStore, KMeansNativeDriver
from cluster.kmeans_variants_api import (
    KMeansVariantsDriver, MiniBatchFitRequest, VariantsResultSlot, VariantsSpan,
)
from x_decomp.cells import OP_SQDIFF
from x_decomp.decomp_kit_run import (
    DKit, DK_ADDS, DK_DIV, DK_LOGS, DK_MUL, DK_RECIP, DK_SCALE, DK_SQ, DK_SQRT, DK_SUB,
)
from x_decomp.linalg_decomp_run import ld_rsvd_run

comptime BC_METHOD_BISTOCHASTIC = 0
comptime BC_METHOD_SCALE = 1
comptime BC_METHOD_LOG = 2
comptime BC_SVD_RANDOMIZED = 0
comptime BC_SVD_ARPACK = 1
comptime BC_INIT_KMEANSPP = 0
comptime BC_INIT_RANDOM = 1
comptime BC_INIT_ARRAY = 2

#: scikit-learn's _bistochastic_normalize(max_iter=1000, tol=1e-5)
comptime _BALANCE_STEPS = 1000
comptime _BALANCE_TOL = 1e-5
#: scikit-learn's KMeans and MiniBatchKMeans defaults (sklearn/cluster/_kmeans.py), which its biclusterings keep; the
#: oversampling factor is this library's KMeans default (core/schema/kmeans.json)
comptime _KMEANS_STEPS = 300
comptime _KMEANS_TOL = 1e-4
comptime _KMEANS_OVERSAMPLING = 2.0
comptime _MINIBATCH_STEPS = 100
comptime _MINIBATCH_ROWS = 1024
comptime _MINIBATCH_PATIENCE = 10
comptime _MINIBATCH_REASSIGN = 0.01


struct BiclusterOptions(Copyable, Movable):
    """The settings both classes share (their constructor's words)."""
    var svd_method: Int
    var svd_vectors: Int  # n_svd_vecs, -1 for None
    var mini_batch: Bool
    var init: Int
    var restarts: Int
    var seed: Int
    # an array given as init: its rows x columns words
    var start: List[Float32]
    var start_rows: Int
    var start_cols: Int

    def __init__(out self):
        self.svd_method = BC_SVD_RANDOMIZED
        self.svd_vectors = -1
        self.mini_batch = False
        self.init = BC_INIT_KMEANSPP
        self.restarts = 10
        self.seed = 0
        self.start = List[Float32]()
        self.start_rows = 0
        self.start_cols = 0


struct _Vectors(ImplicitlyCopyable, Movable):
    """The kept singular vectors as kit matrices: `left` rows x width (one vector a column), `right` width x columns
    (one vector a row)."""
    var left: Int
    var right: Int
    var width: Int

    def __init__(out self, left: Int, right: Int, width: Int):
        self.left = left
        self.right = right
        self.width = width


# ---------------------------------------------------------------- the k-means


def _shape(rows: Int, cols: Int) -> String:
    return "(" + String(rows) + ", " + String(cols) + ")"


def _cluster(route: DeviceRoute, options: BiclusterOptions, address: Int, rows: Int, cols: Int, k: Int,
             mut labels: List[Int32]) raises -> Float64:
    """k-means of the `rows` x `cols` float32 words at `address` (the caller keeps them alive): the row labels, and
    the sum of the squared distances to their centres. scikit-learn's `_k_means`, its refusals in its words."""
    if rows < k:
        raise Error("ValueError: n_samples=" + String(rows) + " should be >= n_clusters=" + String(k) + ".")
    var given = options.init == BC_INIT_ARRAY
    if given:
        if options.start_rows != k:
            raise Error("ValueError: The shape of the initial centers " + _shape(options.start_rows,
                options.start_cols) + " does not match the number of clusters " + String(k) + ".")
        if options.start_cols != cols:
            raise Error("ValueError: The shape of the initial centers " + _shape(options.start_rows,
                options.start_cols) + " does not match the number of features of the data " + String(cols) + ".")
    # scikit-learn: explicit centres run once whatever n_init says
    var restarts = 1 if given else options.restarts
    if options.mini_batch:
        var auxiliary = VariantsSpan(Int(options.start.unsafe_ptr()), k * cols) if given else VariantsSpan(0, 0)
        var batches = MiniBatchFitRequest(VariantsSpan(address, rows * cols), auxiliary, rows, cols, k,
            _MINIBATCH_STEPS, _MINIBATCH_ROWS, _MINIBATCH_PATIENCE, 0, restarts, given, options.seed,
            options.init == BC_INIT_RANDOM, False, False, 0.0, _MINIBATCH_REASSIGN)
        var answer = VariantsResultSlot()
        KMeansVariantsDriver(route.fifth.call).minibatch_fit(batches, answer)
        swap(labels, answer.storage[0].labels)
        return answer.storage[0].inertia
    # the kernel refines the centres in place: a copy of the caller's, as KMeans' member makes
    var centres = options.start.copy() if given else List[Float32](length=k * cols, fill=Float32(0.0))
    labels = List[Int32](length=rows, fill=Int32(0))
    var request = KMeansFitRequest(address, Int(centres.unsafe_ptr()), Int(labels.unsafe_ptr()), 0, 0, rows, cols, k,
        0, _KMEANS_STEPS, options.seed, restarts, options.init, 0, False, _KMEANS_TOL, _KMEANS_OVERSAMPLING,
        KMeansFoldStore(), 0)
    var result = KMeansNativeDriver(route.fourth.call).fit(request)
    _ = len(centres)  # written through the request
    return result.inertia


# ---------------------------------------------------------------- the normalisations


def _drop(mut kit: DKit, a: Int) raises:
    """A matrix of a finished iteration given back: its device buffer to the pool, its host words freed. The kit keeps
    every other matrix until it closes, and the bistochastic loop makes a few full-size ones an iteration."""
    var handle = kit.release_device(a)
    if handle >= 0:
        kit.dev_free(handle)
    var store = kit.matrices[a].store
    if store >= 0:
        kit.stores[store].words = List[Float32](length=1, fill=Float32(0.0))


def _raised(mut kit: DKit, x: Int, floor: Float64) raises -> Int:
    """scikit-learn's make_nonnegative: x shifted so that its least value is `floor`, when it is below it."""
    var least = kit.reduce(x, 2)
    var value = kit.word(least)
    if value < floor:
        return kit.ew(DK_ADDS, x, scalar=floor - value)
    return x


def _root_recip(mut kit: DKit, sums: Int) raises -> Int:
    """1 / sqrt(sums), zero where the sum is zero (the kit's division)."""
    var roots = kit.ew(DK_SQRT, sums)
    var out = kit.ew(DK_RECIP, roots)
    _drop(kit, roots)
    return out


def _scaled(mut kit: DKit, x: Int, mut rows: Int, mut cols: Int) raises -> Int:
    """scikit-learn's _scale_normalize of a nonnegative x: D_r^(-1/2) x D_c^(-1/2); `rows` / `cols` the two
    diagonals."""
    var row_sums = kit.rowsum(x)
    var col_sums = kit.colsum(x)
    rows = _root_recip(kit, row_sums)
    cols = _root_recip(kit, col_sums)
    _drop(kit, row_sums)
    _drop(kit, col_sums)
    var half = kit.ew(DK_MUL, x, rows)
    var out = kit.ew(DK_MUL, half, cols)
    _drop(kit, half)
    return out


def _total(mut kit: DKit, squares: Int) raises -> Float64:
    """The sum of the words of `squares` (`DKit.total_word`), the matrix and its row sums given back: the balancing
    loop takes one an iteration (audit w761: the row sums, a word a row, stayed in the kit each time)."""
    var row_sums = kit.rowsum(squares)
    var sum = kit.colsum(row_sums)
    var value = kit.word(sum)
    _drop(kit, row_sums)
    _drop(kit, squares)
    return value


def _balanced(mut kit: DKit, x: Int) raises -> Int:
    """scikit-learn's _bistochastic_normalize of a nonnegative x: scaled until it stops changing (module note)."""
    var current = x
    var last = -1.0
    for _ in range(_BALANCE_STEPS):  # driver-loop: over the balancing iterations (one word read back each)
        var rows = -1
        var cols = -1
        var scaled = _scaled(kit, current, rows, cols)
        _drop(kit, rows)
        _drop(kit, cols)
        var distance = _total(kit, kit.ew(OP_SQDIFF, current, scaled))
        if current != x:
            _drop(kit, current)
        current = scaled
        if distance < _BALANCE_TOL * _BALANCE_TOL:
            break
        if last >= 0.0 and distance >= last:
            # float32 cannot bring the change below the rounding of the words themselves (2^-24 each, squared)
            var size = _total(kit, kit.ew(DK_SQ, current))
            if distance <= 1e-12 * size:
                break
        last = distance
    return current


def _log_interactions(mut kit: DKit, x: Int) raises -> Int:
    """scikit-learn's _log_normalize: the logarithm of x (raised to at least 1) less its row and column means plus the
    grand mean."""
    var m = kit.ncols(x)
    var raised = _raised(kit, x, 1.0)
    var logs = kit.ew(DK_LOGS, raised, scalar=1.0)
    var row_sums = kit.rowsum(logs)
    var row_means = kit.ew(DK_SCALE, row_sums, scalar=1.0 / Float64(m))
    var col_means = kit.colmean(logs)
    var mean = kit.colmean(row_means)
    var grand = kit.word(mean)
    var less_rows = kit.ew(DK_SUB, logs, row_means)
    var less_both = kit.ew(DK_SUB, less_rows, col_means)
    return kit.ew(DK_ADDS, less_both, scalar=grand)


# ---------------------------------------------------------------- the singular vectors


def _randomized(mut kit: DKit, a: Int, count: Int, options: BiclusterOptions, mut left: Int, mut right: Int) raises:
    """scikit-learn's randomized_svd(a, count): the one driver, on the pool's matrices of a GPU library."""
    var rows = kit.nrows(a)
    var cols = kit.ncols(a)
    var oversamples = options.svd_vectors if options.svd_vectors >= 0 else 10
    # n_iter 'auto', transpose 'auto', the signs flipped, no finite test (the words were made here)
    var params: List[Int] = [rows, cols, count, oversamples, 0, 1, Int(rows < cols), 1, options.seed & 0xFFFFFFFF, 0,
                             -1, -1, -1, -1, 0]  # (0: power_iteration_normalizer 'auto')
    if kit.resident:
        left = kit.device_output(rows, count)
        var s = kit.device_output(1, count)
        right = kit.device_output(count, cols)
        params[10] = kit.device(a)
        params[11] = kit.matrices[left].device
        params[12] = kit.matrices[s].device
        params[13] = kit.matrices[right].device
        ld_rsvd_run(kit, [0, 0, 0, 0], params)
        return
    left = kit.zeros(rows, count)
    var s = kit.zeros(1, count)
    right = kit.zeros(count, cols)
    var source = kit.at(a)
    var u_at = kit.at(left)
    var s_at = kit.at(s)
    var vt_at = kit.at(right)
    var addresses: List[Int] = [source, u_at, s_at, vt_at]
    ld_rsvd_run(kit, addresses, params)


def _by_lanczos[DEVICE: Bool](mut kit: DKit, a: Int, count: Int, options: BiclusterOptions, mut left: Int,
                              mut right: Int) raises:
    """The `count` largest singular triplets' vectors from the eigenvectors of the smaller side's Gram matrix, as
    scipy.sparse.linalg.svds(solver='arpack') takes them: the Gram matrix scaled to trace 1, its largest eigenpairs,
    and the other side's vectors as a times these over the singular values. The largest of them first, as
    randomized_svd gives them. Each smaller-side vector's largest-magnitude component is positive, ties to the lower
    index, so no eigensolver's sign reaches the k-means."""
    var rows = kit.nrows(a)
    var cols = kit.ncols(a)
    var tall = rows >= cols
    var q = min(rows, cols)
    if count >= q:
        raise Error("ValueError: `k` must be an integer satisfying `0 < k < min(A.shape)`: svd_method='arpack' asks "
            + "for " + String(count) + " singular vectors of a " + _shape(rows, cols)
            + " matrix; use svd_method='randomized'")
    var gram = kit.mm(a, a, ta=tall, tb=not tall)
    var diagonal = kit.strided(gram, q, q + 1, 0)
    var trace = kit.total_word(diagonal)
    if not (trace > 0.0):
        raise Error("ValueError: the normalized matrix is zero: it has no singular vectors")
    var scaled = kit.ew(DK_SCALE, gram, scalar=1.0 / trace)
    var ncv = bicluster_ncv(q, count, options.svd_vectors)
    # the eigenvectors one a row, ascending: every one of a matrix solved whole, else the `count` largest
    var ascending: Int
    var held = q
    var vectors = List[Float32]()  # a CPU library's: a GPU's stay in the kit's pool
    if ncv == 0:
        var pairs = kit.eigh(scaled)
        ascending = kit.transpose(pairs[1])
    else:
        ascending = bicluster_top_eigenpairs[DEVICE](kit, scaled, q, count, ncv, UInt64(options.seed & 0xFFFFFFFF), vectors)
        held = count
    # `found` count x q: the `count` largest eigenvalues' vectors, the largest first
    var order = kit.zeros(count, 1)
    var picks = kit.ptr(order)
    for c in range(count):  # small-loop(the few kept pairs)
        picks[unsafe_offset=c] = Float32(held - 1 - c)
    var taken = kit.take_rows(ascending, order)
    var signs = kit.absmax_signs(taken, False)
    var found = kit.ew(DK_MUL, taken, signs)
    # the other side: a v / s, or a' u / s; its lengths are the singular values
    var images: Int
    if tall:
        images = kit.mm(a, found, tb=True)
    else:
        images = kit.mm(found, a)
    var squares = kit.ew(DK_SQ, images)
    var sums = kit.colsum(squares) if tall else kit.rowsum(squares)
    var lengths = kit.ew(DK_SQRT, sums)
    var other = kit.ew(DK_DIV, images, lengths)
    if tall:
        left = other
        right = found
    else:
        left = kit.transpose(found)
        right = other
    _ = len(vectors)  # borrowed by the kit up to here


def _singular[DEVICE: Bool](mut kit: DKit, a: Int, asked: Int, discard: Int,
                            options: BiclusterOptions) raises -> _Vectors:
    """scikit-learn's `_svd`: the leading `asked` singular vectors less the first `discard`, the same ones in the same
    descending order for both solvers (module note). A matrix has at most min(rows, columns) of them, and 'randomized'
    answers what there is."""
    var rows = kit.nrows(a)
    var cols = kit.ncols(a)
    var count = asked
    var left = -1
    var right = -1
    if options.svd_method == BC_SVD_ARPACK:
        _by_lanczos[DEVICE](kit, a, count, options, left, right)
    else:
        count = min(asked, min(rows, cols))
        _randomized(kit, a, count, options, left, right)
    var width = count - discard
    if width < 1:
        raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(rows) + ", 0)) while a minimum of 1 "
            + "is required by KMeans: a " + _shape(rows, cols) + " matrix has no singular vector past the leading one")
    if discard == 0:
        return _Vectors(left, right, width)
    var kept_left = kit.cols_of(left, discard, count)
    var kept_right = kit.rows_of(right, discard, count)
    return _Vectors(kept_left, kept_right, width)


# ---------------------------------------------------------------- the two fits


def cocluster_fit[DEVICE: Bool](mut kit: DKit, route: DeviceRoute, x_address: Int, rows: Int, cols: Int, k: Int,
                                options: BiclusterOptions, mut row_labels: List[Int32],
                                mut col_labels: List[Int32]) raises:
    """SpectralCoclustering's `_fit`: the scaled matrix's singular vectors past the leading one, each side
    multiplied by its own scaling, the two sides stacked and clustered together."""
    if k == 1:  # (1 + ceil(log2(1)) = 1 vector, the leading one: nothing is left to cluster)
        raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(rows + cols) + ", 0)) while a minimum "
            + "of 1 is required by " + (String("MiniBatchKMeans.") if options.mini_batch else String("KMeans.")))
    var given = kit.borrow(x_address, rows, cols)
    var x = _raised(kit, given, 0.0)
    var row_scale = -1
    var col_scale = -1
    var scaled = _scaled(kit, x, row_scale, col_scale)
    var needed = 1
    while (1 << (needed - 1)) < k:  # small-loop(log2 of the clusters): 1 + ceil(log2(k)) vectors
        needed += 1
    var v = _singular[DEVICE](kit, scaled, needed, 1, options)
    var upper = kit.ew(DK_MUL, v.left, row_scale)
    var right_columns = kit.transpose(v.right)
    var scale_column = kit.transpose(col_scale)
    var lower = kit.ew(DK_MUL, right_columns, scale_column)
    var stacked = kit.vstack([upper, lower])
    var places = kit.at(stacked)
    var labels = List[Int32]()
    _ = _cluster(route, options, places, rows + cols, v.width, k, labels)
    _split_labels(labels, rows, row_labels, col_labels)


def _split_labels(labels: List[Int32], rows: Int, mut row_labels: List[Int32], mut col_labels: List[Int32]):
    """The stacked labels cut into the rows' and the columns' (copies of the answer)."""
    row_labels.clear()
    col_labels.clear()
    row_labels.extend(Span(labels)[0:rows])
    col_labels.extend(Span(labels)[rows : len(labels)])


def _best_piecewise(mut kit: DKit, route: DeviceRoute, vectors: Int, best: Int, k: Int,
                    options: BiclusterOptions) raises -> Int:
    """scikit-learn's `_fit_best_piecewise`: the `best` rows of `vectors` that k values approximate best (the least
    sum of squared distances to their k-means centres; ties by the earlier vector), best first."""
    var width = kit.nrows(vectors)
    var length = kit.ncols(vectors)
    var address = kit.at(vectors)
    var spread = List[Float64](capacity=width)
    var labels = List[Int32]()
    for v in range(width):  # driver-loop: over the few singular vectors, one k-means fit each
        spread.append(_cluster(route, options, address + 4 * v * length, length, 1, k, labels))
    var kept = min(best, width)
    var order = kit.zeros(kept, 1)
    var chosen = kit.ptr(order)
    var taken = List[Bool](length=width, fill=False)
    for s in range(kept):  # small-loop(n_best of the few vectors)
        var least = -1
        for v in range(width):  # small-loop(the few vectors)
            if not taken[v] and (least < 0 or spread[v] < spread[least]):
                least = v
        taken[least] = True
        chosen[unsafe_offset=s] = Float32(least)
    return kit.take_rows(vectors, order)


def bicluster_fit[DEVICE: Bool](mut kit: DKit, route: DeviceRoute, x_address: Int, rows: Int, cols: Int,
                                row_clusters: Int, col_clusters: Int, method: Int, components: Int, best: Int,
                                options: BiclusterOptions, mut row_labels: List[Int32],
                                mut col_labels: List[Int32]) raises:
    """SpectralBiclustering's `_fit`: the normalised matrix's singular vectors, the ones closest to piecewise constant
    on each side, the data projected on them, and one k-means a side."""
    var x = kit.borrow(x_address, rows, cols)
    var normal: Int
    var discard = 1
    if method == BC_METHOD_LOG:
        normal = _log_interactions(kit, x)
        discard = 0
    else:
        var raised = _raised(kit, x, 0.0)
        if method == BC_METHOD_SCALE:
            var row_scale = -1
            var col_scale = -1
            normal = _scaled(kit, raised, row_scale, col_scale)
        else:
            normal = _balanced(kit, raised)
    var v = _singular[DEVICE](kit, normal, components + discard, discard, options)
    var across = kit.transpose(v.left)
    var best_left = _best_piecewise(kit, route, across, best, row_clusters, options)
    var best_right = _best_piecewise(kit, route, v.right, best, col_clusters, options)
    # the rows projected on the right vectors, the columns on the left ones: the data itself, not the normalised words
    var row_places = kit.mm(x, best_right, tb=True)
    var row_at = kit.at(row_places)
    _ = _cluster(route, options, row_at, rows, kit.ncols(row_places), row_clusters, row_labels)
    var col_places = kit.mm(x, best_left, ta=True, tb=True)
    var col_at = kit.at(col_places)
    _ = _cluster(route, options, col_at, cols, kit.ncols(col_places), col_clusters, col_labels)


def bicluster_start_refused(options: BiclusterOptions) -> String:
    """The refusal of a starting array with a NaN or an infinity, once per fit; "" when it is finite."""
    if options.init != BC_INIT_ARRAY or len(options.start) == 0:
        return String("")
    if host_all_finite_f32(host_list_ptr(options.start), len(options.start)):
        return String("")
    return String("ValueError: Input init contains NaN or infinity.")
