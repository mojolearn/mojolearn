# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632


from std.math import isfinite
from umap.curve import fit_umap_curve
from umap.disconnection import UMAP_NO_CUT, umap_metric_code, umap_metric_cut
from umap.output_metric_words import UmapOutput
from umap.pair_metrics import UM_GIVEN, um_reads_address, um_served


#: The largest n_components the layout optimizers take (one register row of
#: this many floats per vertex); above it, refused by name.
comptime UMAP_MAX_COMPONENTS = 32

#: The graph's neighbor search (UMAPParams.neighbors).
comptime UMAP_NEIGHBORS_EXACT = 0
comptime UMAP_NEIGHBORS_IVF = 1

#: The spectral start (UMAPParams.spectral_components; lane umap-optin-1,
#: 2026-11-28). UMAP_SPECTRAL_WHOLE, the default, is ONE eigen solve of the
#: whole graph: the released route, with no connected-component test.
#: UMAP_SPECTRAL_COMPONENTS (the public `init="multi_component"`) is
#: umap-learn's `spectral_layout`: the components are labelled first and a
#: graph of several is laid out component by component
#: (umap/spectral_init.mojo `spectral_initialize_device_coo_report`, host
#: column umap/host/spectral_components_host.mojo).
comptime UMAP_SPECTRAL_WHOLE = 0
comptime UMAP_SPECTRAL_COMPONENTS = 1
#: `init="tswspectral"` (lane w1289d): UMAP_SPECTRAL_WHOLE's graph and post-pass, solved by LOBPCG warmed by a truncated
#: SVD (spectral/lobpcg.mojo `LOBPCG_SVD_PASSES`).
comptime UMAP_SPECTRAL_SVD = 2


struct UMAPParams(Copyable, Movable):
    var n_neighbors: Int
    var n_components: Int
    var local_connectivity: Float32
    var set_op_mix_ratio: Float32
    var min_dist: Float32
    var spread: Float32
    var n_epochs: Int
    var random_seed: UInt64
    var learning_rate: Float32
    var repulsion_strength: Float32
    var negative_sample_rate: Int
    # lane/algos-decomp option parity (2026-09-27). Each default is the
    # behaviour before the option existed, so a default fit keeps its bits.
    #: the k-NN metric, a cuVS DistanceType (-1: euclidean, the legacy
    #: sentinel; 0 sqeuclidean, 2 cosine, 3 manhattan, 7 chebyshev, 9
    #: minkowski with `metric_arg` = p)
    var metric: Int
    var metric_arg: Float32
    #: the host address of the numbers seuclidean and mahalanobis read (umap/pair_metrics.mojo `um_values_count` float32
    #: words, the request owner's), 0 for every other metric; it comes in the word of `metric_arg` (`take_metric_word`)
    var metric_values: Int
    #: the curve's a and b given directly (both > 0), else fitted from
    #: min_dist and spread (0, 0)
    var curve_a: Float32
    var curve_b: Float32
    # lane sc-ann-1-umap (2026-11-28): the graph's neighbor search, resolved
    # once at fit. UMAP_NEIGHBORS_EXACT (the default, the exact search above)
    # or UMAP_NEIGHBORS_IVF (x_ann/cagra_fast_knn.mojo `ivf_graph_enqueue`,
    # euclidean only), with the IVF plan's words (x_ann/knn_graph_plan.mojo:
    # -1 is the plan's default / None).
    var neighbors: Int
    var ivf_lists: Int
    var ivf_probes: Int
    var ivf_seed: Int
    # lane umap-optin-1 (2026-11-28): the spectral start's form, a typed word
    # (UMAP_SPECTRAL_WHOLE, the default and the released route,
    # UMAP_SPECTRAL_COMPONENTS or UMAP_SPECTRAL_SVD). Set from the fit's option word
    # (umap/ops_entry_words.mojo `_fit_ex_params`), which admits only these
    # three values; `validate` does not test it (no check added to any fit).
    var spectral_components: Int
    #: the embedding space's metric (umap/output_metric_words.mojo; code 0, euclidean, unless the request's metric
    #: words named another: umap/ops_entry_words.mojo, which checked it)
    var output: UmapOutput
    #: a continuous target's k-NN metric and its argument, in the codes of `metric` and `metric_arg` (the graph over y
    #: that `supervise_graph` builds; `validate` tests them there, as the metric of that graph)
    var target_metric: Int
    var target_arg: Float32
    #: (lane w1144) the word of a hand-off slot of n_samples x n_components words that takes the embedding on the device, and
    #: the fit's answer is then an empty list; 0, every other fit: the embedding comes home. Set by the device entry alone
    #: (umap/ops_entry_device.mojo)
    var answer_there: Int
    #: (lane w1144) the word of the hand-off slot a supervised fit's y lies in, and the fit's list of it is then empty; 0,
    #: every other fit (umap/ops_entry_words.mojo `_fit_ex_params`)
    var target_there: Int
    #: umap-learn's disconnection_distance (umap/disconnection.mojo; infinity: no cut), out of the metric's word, and the
    #: address where a cut fit's rows without an edge are flagged (0: not asked; the entries' own list)
    var disconnection: Float32
    var isolated_at: Int
    #: `init="recursive"`'s settings (umap/recursive_cells.mojo THE SETTINGS' WORD), 0 for every other start; out of the
    #: fit's option word
    var recursive: Int

    def __init__(
        out self,
        n_neighbors: Int = 15,
        n_components: Int = 2,
        local_connectivity: Float32 = Float32(1.0),
        set_op_mix_ratio: Float32 = Float32(1.0),
        min_dist: Float32 = Float32(0.1),
        spread: Float32 = Float32(1.0),
        n_epochs: Int = 0,
        random_seed: UInt64 = UInt64(0),
        learning_rate: Float32 = Float32(1.0),
        repulsion_strength: Float32 = Float32(1.0),
        negative_sample_rate: Int = 5,
        metric: Int = -1,
        metric_arg: Float32 = Float32(2.0),
        curve_a: Float32 = Float32(0.0),
        curve_b: Float32 = Float32(0.0),
        neighbors: Int = 0,
        ivf_lists: Int = -1,
        ivf_probes: Int = -1,
        ivf_seed: Int = -1,
        spectral_components: Int = 0,
        target_metric: Int = -1,
        target_arg: Float32 = Float32(2.0),
    ):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.local_connectivity = local_connectivity
        self.set_op_mix_ratio = set_op_mix_ratio
        self.min_dist = min_dist
        self.spread = spread
        self.n_epochs = n_epochs
        self.random_seed = random_seed
        self.learning_rate = learning_rate
        self.repulsion_strength = repulsion_strength
        self.negative_sample_rate = negative_sample_rate
        self.metric = umap_metric_code(metric)
        self.disconnection = umap_metric_cut(metric)
        self.isolated_at = 0
        self.recursive = 0
        self.metric_values = 0
        self.metric_arg = metric_arg
        self.curve_a = curve_a
        self.curve_b = curve_b
        self.neighbors = neighbors
        self.ivf_lists = ivf_lists
        self.ivf_probes = ivf_probes
        self.ivf_seed = ivf_seed
        self.spectral_components = spectral_components
        self.output = UmapOutput.none()
        self.target_metric = target_metric
        self.target_arg = target_arg
        self.answer_there = 0
        self.target_there = 0

    def take_metric_word(mut self, word: Float64):
        """A request's float64 metric argument: minkowski's p, or the address of the metric's numbers (below 2^53, so exact)."""
        self.metric_arg = Float32(word)
        if um_reads_address(self.metric):
            self.metric_values = Int(word)

    def cuts(self) -> Bool:
        """The fit has a disconnection distance."""
        return self.disconnection < UMAP_NO_CUT

    def validate(self, n_samples: Int) raises:
        if n_samples < 2:
            raise Error("UMAP requires at least two samples")
        if self.n_neighbors < 2 or self.n_neighbors > n_samples:
            raise Error("UMAP n_neighbors must be in [2, n_samples]")
        if self.n_components < 1:
            raise Error("UMAP n_components must be positive")
        if not isfinite(self.local_connectivity) or self.local_connectivity < Float32(0.0):
            raise Error("UMAP local_connectivity must be finite and >= 0")
        if not isfinite(self.set_op_mix_ratio):
            raise Error("UMAP set_op_mix_ratio must be finite")
        if not isfinite(self.min_dist) or not isfinite(self.spread):
            raise Error("UMAP min_dist and spread must be finite")
        if self.set_op_mix_ratio < Float32(0.0) or (
            self.set_op_mix_ratio > Float32(1.0)
        ):
            raise Error("UMAP set_op_mix_ratio must be in [0, 1]")
        if self.min_dist < Float32(0.0) or not (
            self.spread > Float32(0.0)
        ) or self.min_dist > self.spread:
            raise Error("UMAP requires 0 <= min_dist <= spread")
        if not isfinite(self.learning_rate) or self.learning_rate <= Float32(0):
            raise Error("UMAP learning_rate must be positive and finite")
        if not isfinite(self.repulsion_strength) or self.repulsion_strength < Float32(0):
            raise Error("UMAP repulsion_strength must be nonnegative and finite")
        if self.negative_sample_rate < 0 or self.negative_sample_rate > 2147483647:
            raise Error("UMAP negative_sample_rate must fit a nonnegative Int32")
        if self.n_epochs < 0:
            raise Error("UMAP n_epochs must be non-negative")
        if not (
            self.metric == -1 or self.metric == 0 or self.metric == 1 or self.metric == 2
            or self.metric == 3 or self.metric == 7 or self.metric == 9
            # (lane w1289c) canberra, correlation, haversine and braycurtis, which the same search measures
            or self.metric == 8 or self.metric == 10 or self.metric == 13 or self.metric == 14
            or um_served(self.metric) or self.metric == UM_GIVEN  # (lane w1289d: umap/pair_metrics.mojo)
        ):
            # reached only on this refusal (lane sc-umap-graph-1): metric='precomputed' (-3) names the distances
            # of a supplied graph, which a fit from X does not have
            if self.metric == -3:
                raise Error("ValueError: UMAP metric='precomputed' takes its distances from graph=: "
                            + "fit(None, graph=D) with D the sparse k-NN distance graph")
            raise Error("UMAP metric must be euclidean, sqeuclidean, cosine, manhattan, chebyshev, minkowski, canberra, "
                        + "correlation, haversine, braycurtis, hamming, a metric of truth values, seuclidean or mahalanobis")
        if self.metric == 9 and (not isfinite(self.metric_arg) or not (self.metric_arg > Float32(0.0))):
            raise Error("UMAP minkowski p must be positive and finite")
        if not isfinite(self.curve_a) or not isfinite(self.curve_b) or (
            (self.curve_a > Float32(0.0)) != (self.curve_b > Float32(0.0))
        ) or self.curve_a < Float32(0.0) or self.curve_b < Float32(0.0):
            raise Error("UMAP a and b must both be given (positive) or both be fitted")
        if self.neighbors != UMAP_NEIGHBORS_EXACT and self.neighbors != UMAP_NEIGHBORS_IVF:
            raise Error("UMAP neighbors must be 'exact' or 'ivf'")
        if self.neighbors == UMAP_NEIGHBORS_IVF and self.metric != -1:
            raise Error("ValueError: UMAP neighbors='ivf' supports metric='euclidean' only")

    def curve(self) raises -> Tuple[Float32, Float32]:
        """(a, b): given directly, or umap-learn's find_ab_params fit from
        min_dist and spread."""
        if self.curve_a > Float32(0.0):
            return (self.curve_a, self.curve_b)
        var c = fit_umap_curve(self.min_dist, self.spread)
        return (c.a, c.b)


@fieldwise_init
struct UmapDensity(Copyable, Movable):
    """THE DENSITY SETTINGS OF ONE FIT (lane w1008; umap-learn's densmap, dens_lambda, dens_frac, dens_var_shift and
    output_dens; the method: umap/densmap_cells.mojo): whether the layout carries the density term, its weight, the
    last fraction of the epochs that carry it, the number added to the variance of the embedding's log radii, and
    where the radii go: `rad_orig` and `rad_emb`, host addresses of n float32 each (0: not asked), the log local
    radius of every row in the input space and in the embedding."""
    var densmap: Bool
    var dens_lambda: Float32
    var dens_frac: Float64  # (binary64: it decides WHICH epochs carry the term; 0.3 rounded to float32 adds one)
    var dens_var_shift: Float32
    var rad_orig: Int
    var rad_emb: Int

    def validate(self) raises:
        """umap-learn's three refusals, in its words (umap_.py `_validate_parameters`)."""
        if not isfinite(self.dens_lambda) or self.dens_lambda < Float32(0.0):
            raise Error("ValueError: dens_lambda cannot be negative")
        if not (self.dens_frac >= 0.0 and self.dens_frac <= 1.0):
            raise Error("ValueError: dens_frac must be between 0.0 and 1.0")
        if not isfinite(self.dens_var_shift) or self.dens_var_shift < Float32(0.0):
            raise Error("ValueError: dens_var_shift cannot be negative")

    def weight(self) -> Float32:
        """The term's weight as the layout takes it: dens_lambda with densmap, else 0 (umap-learn's `_densmap_kwds`:
        a fit that only reports the radii runs the plain layout)."""
        if self.densmap:
            return self.dens_lambda
        return Float32(0.0)

    def fraction(self) -> Float64:
        """The fraction of the epochs that carry the term: dens_frac with densmap, else 0."""
        if self.densmap:
            return self.dens_frac
        return 0.0

    def edge_floor(self, n_epochs: Int, n_samples: Int) -> Float32:
        """The least scaled weight (an edge's weight over the graph's greatest) of an edge the density quantities
        read: umap-learn drops every edge lighter than the greatest over the epochs from the layout's graph before it
        computes a radius (umap_.py `simplicial_set_embedding`), the epochs being the layout's when they are more
        than 10 and the default count otherwise. The layout itself never samples such an edge."""
        var count = umap_layout_epochs(n_epochs, n_samples, self.densmap)
        if count <= 10:
            count = umap_layout_epochs(0, n_samples, self.densmap)
        return Float32(1.0) / Float32(count)


def umap_layout_epochs(n_epochs: Int, n_samples: Int, densmap: Bool) -> Int:
    """THE LAYOUT'S EPOCHS of a fit over `n_samples` rows, on every column: the given count; for None (0) umap-learn's
    default, 500 for at most 10,000 rows and 200 above, and 200 more with densmap (umap_.py
    `simplicial_set_embedding`). Once per fit."""
    if n_epochs != 0:
        return n_epochs
    var count = 500 if n_samples <= 10000 else 200
    if densmap:
        count += 200
    return count


def umap_ivf_plan_seed(params: UMAPParams) -> Int:
    """The IVF k-means offset's seed: the given `ivf_seed`, else the UMAP
    random_state (-1 in `ivf_seed` means "UMAP's own seed"; the public graph
    passes None as -2, the stride sample)."""
    if params.ivf_seed == -1:
        return Int(params.random_seed)
    if params.ivf_seed < -1:
        return -1
    return params.ivf_seed
