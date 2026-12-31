# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the spectral predict's device pass and its host column share: the
kept state, the result, the constants and the refusals
(`spectral/host/spectral_predict_host.mojo` has the rule). No host compute
and no host-module import, so a GPU binding can take these without reaching
the host column (lane cgfin-c-cluster, 2026-10-02)."""

from std.memory import bitcast

from checks.numerics import ftz
from kernel_methods.kernel_cells import (
    PK_POLYNOMIAL, PK_POLYNOMIAL_REAL, PK_RBF, PK_LAPLACIAN, PK_CHI2, PK_ADDITIVE_CHI2, PK_KIND_COUNT, PK_MAX_INT_DEGREE,
)


#: DEVIATION 2860: a used column with `|1 + theta_c|` below this is refused.
comptime SPECTRAL_PREDICT_MIN_ABS_EIGENVALUE = Float32(1e-3)

#: The weight of a query's edge to one of its k nearest training rows: the
#: fit's `0.5 * (1.0 + 0.0)` for an edge with no reverse edge.
comptime SPECTRAL_PREDICT_ONE_WAY_EDGE = Float32(0.5)

comptime SPECTRAL_AFFINITY_NEAREST_NEIGHBORS = 0
comptime SPECTRAL_AFFINITY_PRECOMPUTED = 1
#: (lane w1087) exp(-gamma ||q - x_j||^2) of the query's and the training rows; the query shape's `n_neighbors` word, which
#: this affinity does not read, carries the kernel's numbers (`spectral_kernel_numbers`)
comptime SPECTRAL_AFFINITY_RBF = 2
#: (lane w1087) the k nearest training rows by the caller's distances to them
comptime SPECTRAL_AFFINITY_PRECOMPUTED_NEIGHBORS = 3
#: (lane w1289) scikit-learn's other kernel names: this plus the kernel's code PK_* (kernel_methods/kernel_cells.mojo) in
#: the word's low byte (as core/schema/spectral.json spells them), and above it the bits of a polynomial's degree, a
#: float32 not below 0 (`spectral_kernel_affinity`). The numbers travel as those of 'rbf' do.
comptime SPECTRAL_AFFINITY_KERNEL = 4

comptime _FP = MutPointer[Float32, MutAnyOrigin]
comptime _IP = MutPointer[Int32, MutAnyOrigin]


@fieldwise_init
struct SpectralKernel(ImplicitlyCopyable, Movable):
    """The kernel an affinity of the rows is made with: `pair_kernel`'s kind and numbers, each flushed once."""

    var kind: Int
    var gamma: Float32
    var coef0: Float32
    var degree: Int
    var degree_f: Float32
    var whole: Bool
    var odd: Bool


def spectral_kernel_affinity(code: Int, degree: Float64) -> Int:
    """The affinity word of the schema's affinity code: the code, and a polynomial's degree above its low byte."""
    if code != SPECTRAL_AFFINITY_KERNEL + PK_POLYNOMIAL:
        return code
    return code | (Int(bitcast[DType.uint32](Float32(degree))) << 8)


def spectral_kernel_numbers(gamma: Float64, coef0: Float64) -> Int:
    """gamma and coef0 as the kernel's cell takes them (float32, flushed once), their bits in one integer word."""
    var low = UInt64(bitcast[DType.uint32](ftz(Float32(gamma))))
    var high = UInt64(bitcast[DType.uint32](ftz(Float32(coef0))))
    return Int(bitcast[DType.int64](low | (high << 32)))


def spectral_kernel_of(affinity: Int, numbers: Int) -> SpectralKernel:
    """The kernel of an affinity word that `spectral_is_kernel` and its numbers. Once a fit or a predict."""
    var words = bitcast[DType.uint64](Int64(numbers))
    var gamma = bitcast[DType.float32](UInt32(words & 0xFFFFFFFF))
    var coef0 = bitcast[DType.float32](UInt32(words >> 32))
    if affinity == SPECTRAL_AFFINITY_RBF:
        return SpectralKernel(PK_RBF, gamma, coef0, 0, Float32(0.0), False, False)
    var kind = (affinity & 255) - SPECTRAL_AFFINITY_KERNEL
    if kind != PK_POLYNOMIAL:
        return SpectralKernel(kind, gamma, coef0, 0, Float32(0.0), False, False)
    # a whole degree up to PK_MAX_INT_DEGREE is the repeated product, any other the power (spatial/distance_fn_entry.mojo's
    # rule of the public polynomial_kernel); a float32 at or above 2^24 is whole and even
    var degree = bitcast[DType.float32](UInt32(affinity >> 8))
    var small = degree < Float32(16777216.0)
    var whole = not small or Float32(Int(degree)) == degree
    if whole and degree <= Float32(PK_MAX_INT_DEGREE):
        return SpectralKernel(PK_POLYNOMIAL, gamma, coef0, Int(degree), degree, True, False)
    return SpectralKernel(PK_POLYNOMIAL_REAL, gamma, coef0, 0, degree, whole, whole and small and Int(degree) % 2 == 1)


@always_inline
def spectral_is_kernel(affinity: Int) -> Bool:
    """The affinity is a kernel's value of every two rows ('rbf' and scikit-learn's other kernel names)."""
    return affinity == SPECTRAL_AFFINITY_RBF or affinity >= SPECTRAL_AFFINITY_KERNEL


@always_inline
def spectral_reads_rows(affinity: Int) -> Bool:
    """The affinity is made of the rows themselves, so a query is a row of features and the state keeps the training rows;
    any other's query holds a value a training row."""
    return affinity == SPECTRAL_AFFINITY_NEAREST_NEIGHBORS or spectral_is_kernel(affinity)


def spectral_kernel_can_be_negative(kind: Int) -> Bool:
    """The kernels whose value of two rows can be below 0; an exponential of a finite number is not."""
    return kind != PK_RBF and kind != PK_LAPLACIAN and kind != PK_CHI2


def spectral_kernel_needs_counts(affinity: Int) -> Bool:
    """The chi-squared kernels, which are defined for row values that are not negative."""
    return (affinity == SPECTRAL_AFFINITY_KERNEL + PK_CHI2
            or affinity == SPECTRAL_AFFINITY_KERNEL + PK_ADDITIVE_CHI2)


def spectral_kernel_negative_rows() -> String:
    return String("ValueError: X contains negative values.")  # scikit-learn's chi2_kernel


def spectral_kernel_negative() -> String:
    """What a fit or a predict says of a kernel whose value of two rows is negative or not finite."""
    return String("the kernel of two of the rows is negative or not finite, and a negative degree has no square root; an "
        + "affinity is a similarity that is not negative, as scikit-learn's documentation asks: scale or shift the rows, "
        + "or choose a kernel that is not negative ('rbf', 'laplacian', 'chi2')")


@always_inline
def spectral_distance_slots(distances: _FP, q: Int, n_train: Int, k: Int, cols: _IP, vals: _FP) -> Int:
    """The slots of query `q` from its row of distances to the `n_train` training rows, for both columns: the k smallest,
    a tie to the lower index, as the fit takes a row's (spectral/dense_coo_host.mojo `knn_affinity_f32`: the order of the
    values' bits, -0 as 0), then in ascending index, each the one-way edge weight. Answers the first distance refused
    (`spectral_affinity_refused`: the slots are then empty), else -1. One insertion a training row."""
    var row = q * n_train
    var base = q * k
    for s in range(k):
        cols.unsafe_store(base + s, Int32(-1))
        vals.unsafe_store(base + s, Float32(0.0))
    for j in range(n_train):
        if spectral_affinity_refused(distances.unsafe_load(row + j)):
            return j
    for j in range(n_train):
        var key = bitcast[DType.uint32](distances.unsafe_load(row + j)) & UInt32(0x7FFFFFFF)
        var pos = min(j, k)
        while pos > 0 and key < (bitcast[DType.uint32](vals.unsafe_load(base + pos - 1)) & UInt32(0x7FFFFFFF)):
            if pos < k:
                cols.unsafe_store(base + pos, cols.unsafe_load(base + pos - 1))
                vals.unsafe_store(base + pos, vals.unsafe_load(base + pos - 1))
            pos -= 1
        if pos < k:
            cols.unsafe_store(base + pos, Int32(j))
            vals.unsafe_store(base + pos, distances.unsafe_load(row + j))
    for s in range(k):
        var v = cols.unsafe_load(base + s)
        var pos = s
        while pos > 0 and cols.unsafe_load(base + pos - 1) > v:
            cols.unsafe_store(base + pos, cols.unsafe_load(base + pos - 1))
            pos -= 1
        cols.unsafe_store(base + pos, v)
        vals.unsafe_store(base + s, SPECTRAL_PREDICT_ONE_WAY_EDGE)
    return -1


def spectral_negative_entry(affinity: Int) -> String:
    """What a predict says of a negative word in the matrix it was given."""
    if affinity == SPECTRAL_AFFINITY_PRECOMPUTED_NEIGHBORS:
        return String("a precomputed distance is negative or NaN")  # (the fit's words)
    return String("the affinity has a negative entry; refused by name, as the fit refuses one")


def spectral_distance_refusal(q: Int, j: Int) -> String:
    return ("spectral_predict: the distances to the training rows have a non-finite or negative value at ("
            + String(q) + ", " + String(j) + "); refused by name")


struct SpectralPredictionState(Movable):
    """What predict needs from the fit; see the module docstring."""

    var eigenvalues: List[Float32]
    var eigenvectors: List[Float32]
    var diag: List[Float32]
    var centroids: List[Float32]
    # Where a CLUSTERING FIT leaves its answers (lane w1144; set before the fit by
    # spectral/spectral_native_execution.mojo `fit_result`, read where the k-means runs).
    #: below 0: the hand-off slot (core/fold_x_word.mojo) the int32 labels, or the embedding, stay in on the device; the
    #: list of either is then empty. 0: a host list.
    var labels_there: Int
    var embedding_there: Int
    #: False: another assignment labels the rows, so the k-means runs only for the centroids a kept state needs.
    var labels_wanted: Bool
    #: the embedding's columns, set by a device fit
    var columns: Int

    def __init__(out self):
        self.eigenvalues = List[Float32]()
        self.eigenvectors = List[Float32]()
        self.diag = List[Float32]()
        self.centroids = List[Float32]()
        self.labels_there = 0
        self.embedding_there = 0
        self.labels_wanted = True
        self.columns = 0


@fieldwise_init
struct SpectralPrediction(Movable):
    var labels: List[Int32]
    var embedding: List[Float32]


def spectral_predict_validate(
    n_train: Int,
    n_queries: Int,
    n_features: Int,
    n_components: Int,
    n_clusters: Int,
    n_neighbors: Int,
    affinity: Int,
) raises:
    """The refusals both bindings raise, in one order and one wording."""
    if affinity < SPECTRAL_AFFINITY_NEAREST_NEIGHBORS or (affinity & 255) >= SPECTRAL_AFFINITY_KERNEL + PK_KIND_COUNT:
        raise Error(
            "spectral_predict: affinity must be 0 (nearest_neighbors), 1"
            " (precomputed), 2 (rbf), 3 (precomputed_nearest_neighbors) or a kernel's code from 4, got " + String(affinity)
        )
    if n_train < 2:
        raise Error("spectral_predict: the fitted model holds " + String(n_train) + " training rows")
    if n_queries < 1:
        raise Error("spectral_predict: X has no rows; refused by name")
    if n_components < 1 or n_components >= n_train:
        raise Error(
            "spectral_predict: n_components=" + String(n_components)
            + " must satisfy 1 <= n_components < n_train=" + String(n_train)
        )
    if n_clusters < 1 or n_clusters > n_train:
        raise Error("spectral_predict: n_clusters=" + String(n_clusters) + " is outside [1, n_train]")
    if spectral_reads_rows(affinity) and n_features < 1:
        raise Error("spectral_predict: X has no features; refused by name")
    if affinity == SPECTRAL_AFFINITY_NEAREST_NEIGHBORS or affinity == SPECTRAL_AFFINITY_PRECOMPUTED_NEIGHBORS:
        if n_neighbors < 1 or n_neighbors > n_train:
            raise Error(
                "spectral_predict: n_neighbors=" + String(n_neighbors)
                + " must satisfy 1 <= n_neighbors <= n_train=" + String(n_train)
            )


def spectral_predict_check_state(
    state: SpectralPredictionState, n_train: Int, n_components: Int, n_clusters: Int
) raises:
    if (
        len(state.eigenvalues) != n_components
        or len(state.eigenvectors) != n_train * n_components
        or len(state.diag) != n_train
        or len(state.centroids) != n_clusters * n_components
    ):
        raise Error(
            "spectral_predict: the prediction data does not match n_train="
            + String(n_train) + ", n_components=" + String(n_components)
            + ", n_clusters=" + String(n_clusters) + "; refused by name"
        )


def spectral_predict_mu(eigenvalues: List[Float32]) raises -> List[Float32]:
    """`mu_c = ftz(1.0 + theta_c)` per column, refused by name below the
    DEVIATION 2860 threshold (a NaN fails `>=` and is refused too)."""
    var mus = List[Float32](capacity=len(eigenvalues))
    for c in range(len(eigenvalues)):
        var mu = ftz(Float32(1.0) + eigenvalues[c])
        if not (abs(mu) >= SPECTRAL_PREDICT_MIN_ABS_EIGENVALUE):
            raise Error(
                "spectral_predict: embedding column " + String(c)
                + " has normalized affinity eigenvalue 1 + theta = " + String(mu)
                + ", |value| below the threshold "
                + String(SPECTRAL_PREDICT_MIN_ABS_EIGENVALUE)
                + "; predict cannot divide by it in the Nystrom extension"
            )
        mus.append(mu)
    return mus^


@always_inline
def spectral_affinity_refused(v: Float32) -> Bool:
    """A precomputed affinity the fit would refuse: NaN, an infinity or a
    negative value (`-0.0` is accepted), by its bits so a device's float
    compare cannot differ from the host's."""
    var u = bitcast[DType.uint32](v)
    if (u & UInt32(0x7F800000)) == UInt32(0x7F800000):
        return True
    return (u & UInt32(0x80000000)) != UInt32(0) and (u & UInt32(0x7FFFFFFF)) != UInt32(0)
