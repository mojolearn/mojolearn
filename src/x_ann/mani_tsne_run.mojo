# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TSNE door RUN: the checks on typed values and the typed fit plan.

`bindings/mani_tsne_native.mojo` is the UNPACK/PACK side: it reads the
estimator's fields, converts the scalars, admits the start array, calls
`pca_fit_owned` and `x_ann_tsne_fit` and publishes the fitted attributes. It
calls these checks at the point the public method made them, so the refusal
order and wording are unchanged. A refusal whose wording quotes the caller's
value takes that text from the door. Nothing here imports Python.
"""
from std.memory import bitcast
from checks.numerics import identical_sqrt
from core.float_text import schema_float_repr

comptime TSNE_EXPLORATION_MAX_ITER = 250
#: store_history (lane w530-t11): a fit that keeps its history forms the embedding's KL every TS_ITER_CHECK steps,
#: scikit-learn's `_N_ITER_CHECK` (sklearn/manifold/_t_sne.py: its optimizer computes the error every 50 steps), and
#: keeps the row [KL, steps run] (x_ann/tsne_device.mojo, x_ann/host/tsne_host.mojo). The optimizer's stops are tested
#: at the same steps (`TsneRules`).
comptime TS_ITER_CHECK = 50
comptime TSNE_INIT_ARRAY = 0
comptime TSNE_INIT_RANDOM = 1
comptime TSNE_INIT_PCA = 2
#: an n_iter_without_progress no caller can give (scikit-learn's least is -1): no stop is tested, a fixed step count
comptime TSNE_NO_STOPS = -2


struct TsneRules(Copyable, Movable):
    """How a fit's affinities are taken and when its optimizer stops before max_iter (lane w849; one decision for the
    host loop and the device's). scikit-learn's `_gradient_descent` (sklearn/manifold/_t_sne.py), at every 50th step
    counted from the fit's first: the step's gradient norm at most min_grad_norm, or, after the exploration phase, more
    than n_iter_without_progress steps since the least error (the KL divergence of the embedding the step started from).
    In the exploration phase the patience is the phase's own length, so its error decides nothing and is not computed;
    a stop there ends that phase and the second begins."""
    var exact: Bool          # method='exact'
    var patience: Int        # n_iter_without_progress, or TSNE_NO_STOPS
    var min_grad_norm: Float64
    var explore_end: Int     # the first step of the second phase
    var best: Float64
    var best_at: Int
    var begun: Bool          # the second phase has been entered

    def __init__(out self, exact: Bool, patience: Int, min_grad_norm: Float64):
        self.exact = exact
        self.patience = patience
        self.min_grad_norm = min_grad_norm
        self.explore_end = 0
        self.best = 0.0
        self.best_at = 0
        self.begun = False

    def tests(self, it: Int) -> Bool:
        """Step `it` is one the stops are tested at."""
        return self.patience != TSNE_NO_STOPS and (it + 1) % TS_ITER_CHECK == 0

    def stops(mut self, it: Int, error: Float32, squared_norm: Float32) -> Bool:
        """After step `it`: whether the optimizer stops. `error` is read in the second phase only."""
        # the norm is a float32, as scikit-learn's is for a float32 gradient, by the one square root of every column
        var small = Float64(identical_sqrt(squared_norm)) <= self.min_grad_norm
        if it < self.explore_end:
            if small:
                self.explore_end = it + 1
            return False
        if not self.begun:
            self.begun = True
            self.best = Float64(error)
            self.best_at = it
        elif Float64(error) < self.best:
            self.best = Float64(error)
            self.best_at = it
        elif it - self.best_at > self.patience:
            return True
        return small


def tsne_check_samples(n: Int, d: Int) raises:
    # scikit-learn's TSNE validates X with ensure_min_samples=2
    if n < 2:
        raise Error("Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", " + String(d)
                    + ")) while a minimum of 2 is required by TSNE.")


def tsne_perplexity_positive(perplexity: Float64) -> Bool:
    return perplexity > 0.0


def tsne_perplexity_refusal(perplexity_repr: String) -> Error:
    return Error("The 'perplexity' parameter of TSNE must be a float in the range (0.0, inf). Got "
                 + perplexity_repr + " instead.")


def tsne_perplexity_below_samples(perplexity: Float64, n: Int) -> Bool:
    return perplexity < Float64(n)


def tsne_perplexity_samples_refusal(perplexity_str: String, n: Int) -> Error:
    return Error("perplexity (" + perplexity_str + ") must be less than n_samples (" + String(n) + ")")


def tsne_auto_learning_rate(n: Int, exaggeration: Float64) -> Float64:
    """max(n / exag / 4.0, 50.0), Python's order (the first unless the second
    is larger)."""
    var auto_rate = Float64(n) / exaggeration / 4.0
    return Float64(50.0) if 50.0 > auto_rate else auto_rate


def tsne_post_factor_valid(factor: Float64) -> Bool:
    """`0.0 < factor < inf`: positive, and not infinite or NaN (inf - inf is NaN)."""
    return 0.0 < factor and factor - factor == 0.0


def tsne_post_factor_refusal(factor_repr: String) -> Error:
    return Error("mojolearn TSNE: post_exaggeration_learning_rate_factor must be positive and finite, got "
                 + factor_repr)


def tsne_exploration_iterations(max_iter: Int) -> Int:
    return min(TSNE_EXPLORATION_MAX_ITER, max_iter)


def tsne_init_mode(init: String) -> Int:
    """The binding-built start: 1 random from random_state, 2 the PCA
    embedding scaled; 0 for anything else."""
    if init == "random":
        return TSNE_INIT_RANDOM
    if init == "pca":
        return TSNE_INIT_PCA
    return TSNE_INIT_ARRAY


def tsne_check_pca_components(k: Int, d: Int) raises:
    """`PCA._fit`'s n_components refusal."""
    if k < 1 or k > d:
        raise Error("mojolearn n_components must be in [1, " + String(d) + "], got " + String(k))


def tsne_init_shape_matches(shape: List[Int], n: Int, k: Int) -> Bool:
    return len(shape) == 2 and shape[0] == n and shape[1] == k


def tsne_init_shape_refusal(shape_repr: String, n: Int, k: Int) -> Error:
    return Error("mojolearn TSNE: an init array must have shape (" + String(n) + ", " + String(k)
                 + "), got " + shape_repr)


#: the status word of a precomputed matrix with a distance below 0 (lane w1050)
comptime TSNE_INPUT_NEGATIVE = 2


def tsne_check_input_status(status: Int) raises:
    """X's status word from the device upload; nonzero refuses X."""
    if status == TSNE_INPUT_NEGATIVE:
        raise Error("ValueError: Negative values in data passed to TSNE.fit(). With metric='precomputed', X should "
                    + "contain positive distances.")
    if status != 0:
        raise Error("Input X contains NaN or infinity")


def tsne_fit_tests_input(mode: Int) -> Bool:
    """The PCA start already tested X on the device; every other start asks
    `x_ann_tsne_fit` for X's finite status word."""
    return mode != TSNE_INIT_PCA


#: THE SCHEMA'S WORDS OF A TSNE FIT (core/schema/tsne.json; lane fam1-e, 2026-12-06): the NEW words a caller with no
#: Python makes from named values (core/member_schema.mojo), which cannot know n_samples at construction. The
#: member (umap/tsne_member.mojo, its fit flag TSNE_FIT_RESOLVE) turns them into the words the Python door builds
#: (bindings/mani_tsne_native_unpack.mojo `_tsne_fit`) once X's shape is known, with this function:
#:   [2] max_iter as its exact int64 bits (as the door)      -> [3] the exploration iterations' bits (derived)
#:   [6] learning_rate, [10] 1.0 when it was 'auto'           -> [6] max(n / early_exaggeration / 4, 50) for 'auto'
#:   [9] random_state as its exact int64 bits                 -> [9] [10] the low and high 32 bits of seed mod 2**64
#:                                                               (0 and 0 for an init array, as the door)
#: and the door's two refusals that need the data, in its order: perplexity < n_samples, then the PCA start's
#: n_components <= n_features. Words [1], [4], [5], [7], [8] are the door's already.
comptime TSNE_WORD_AUTO_RATE = 10


def tsne_resolve_fit_words(mut words: List[Float64], n: Int, d: Int) raises:
    """Resolve the schema's TSNE words in place for a fit of n x d (see above). Once per fit: no loop over data.
    `words` must be the NEW words of umap/tsne_member.mojo's layout, of which the first eleven are read."""
    var perplexity = words[4]
    if not tsne_perplexity_below_samples(perplexity, n):
        # Python's str of the float word (afam1-e2 A1: one core float repr; the C path's perplexity is its float64
        # word, so an int 30 prints "30.0" here where the Python door prints its caller's "30": a doubt in
        # ~/mojolearn-evidence/briefs-20261205/audit-reader-RESULT.md)
        var refusal = tsne_perplexity_samples_refusal(schema_float_repr(perplexity), n)
        raise refusal^
    var max_iter = Int(bitcast[DType.int64](words[2]))
    words[3] = bitcast[DType.float64](Int64(tsne_exploration_iterations(max_iter)))
    if words[TSNE_WORD_AUTO_RATE] != 0.0:
        words[6] = tsne_auto_learning_rate(n, words[5])
    # Python's `seed & (2**64 - 1)`, then its two 32-bit halves: the int64 bits read as unsigned are that value. The
    # door computes them for the 'random' and 'pca' starts only and leaves both words 0 for a caller's start array
    # (bindings/mani_tsne_native_unpack.mojo `_tsne_fit`: `low = high = 0` outside `mode != TSNE_INIT_ARRAY`): the
    # same here (audit lane afam1-e), so the words are the door's for every init mode.
    var mode = Int(words[8])
    if mode != TSNE_INIT_ARRAY:
        var seed = bitcast[DType.uint64](words[9])
        words[9] = Float64(Int(seed & UInt64(0xFFFFFFFF)))
        words[10] = Float64(Int(seed >> UInt64(32)))
    else:
        words[9] = 0.0
        words[10] = 0.0
    if not tsne_fit_tests_input(mode):
        tsne_check_pca_components(Int(words[1]), d)


def tsne_first_components(y: List[Float32], n: Int, n_components: Int) -> List[Float32]:
    """The fitted n x 2 embedding as the caller's n x n_components: the
    whole list at 2, its first column at 1 (see x_ann/tsne_init.mojo `tsne_init_y0`). Here, where the entries of both
    columns and the member (umap/tsne_member.mojo) may import it."""
    if n_components == 2:
        return y.copy()
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(y[2 * i])
    return out^
