# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The UMAP operations table's word decoding (core/neighbors_entry_table_umap.mojo),
shared by the device column (umap/ops_entry_device.mojo) and the CPU column
(umap/ops_entry_host.mojo): the refusals the Python exports
`umap_fit_transform`, `umap_fit_transform_ex` and `umap_transform` made, in
the same order and with the same texts, then `UMAPParams`. Every float word
is rounded with `Float32(Float64)`, the exports' `Float32(Float64(py=...))`.
No Python.
"""
from std.memory import bitcast
from umap.disconnection import umap_metric_code, umap_metric_cut
from umap.output_metric_words import OM_EUCLIDEAN, UmapOutput
from umap.params import UMAPParams, UmapDensity, UMAP_SPECTRAL_COMPONENTS, UMAP_SPECTRAL_SVD
from umap.neighbors_entry_table_umap import (
    UMAP_FIT_METRIC_INTS, UMAP_FIT_WORD_COMPONENTS, UMAP_FIT_WORD_IVF, UMAP_FIT_WORD_METRICS, UMAP_FIT_WORD_RECURSIVE,
    UMAP_FIT_WORD_SVD,
)
from umap.recursive_cells import REC_ASKED, REC_RATIO_SHIFT, REC_SUMS, REC_UNION, rec_ratio

comptime UmapWordPtr = MutPointer[Int, MutUntrackedOrigin]
comptime UmapFloatPtr = MutPointer[Float64, MutUntrackedOrigin]


def umap_fit_config(p: UmapWordPtr, np: Int, f: UmapFloatPtr) raises -> UMAPParams:
    """UMAP_OP_FIT: p [n, d, n_neighbors, n_components, n_epochs, seed
    (, negative_sample_rate)], f [min_dist, spread, set_op_mix_ratio,
    local_connectivity (, learning_rate, repulsion_strength)]."""
    var n = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var seed = p[unsafe_offset=5]
    if d < 1 or seed < 0:
        raise Error("UMAP requires positive features and a nonnegative seed")
    var config = UMAPParams(
        n_neighbors=p[unsafe_offset=2], n_components=p[unsafe_offset=3],
        n_epochs=p[unsafe_offset=4], min_dist=Float32(f[unsafe_offset=0]),
        spread=Float32(f[unsafe_offset=1]),
        set_op_mix_ratio=Float32(f[unsafe_offset=2]),
        local_connectivity=Float32(f[unsafe_offset=3]),
        random_seed=UInt64(seed),
    )
    if np == 7:
        config.learning_rate = Float32(f[unsafe_offset=4])
        config.repulsion_strength = Float32(f[unsafe_offset=5])
        config.negative_sample_rate = p[unsafe_offset=6]
    config.validate(n)
    if (config.n_components != 2 and config.n_components != 3) or (
        n < 2 * config.n_components + 4
    ):
        raise Error("UMAP requires 2D/3D output and enough samples for spectral init")
    return config^


def umap_fit_ex_config(a: UmapWordPtr, p: UmapWordPtr, np: Int, f: UmapFloatPtr) raises -> UMAPParams:
    """UMAP_OP_FIT_EX: a [x, embedding, initial, target], p [n, d,
    n_neighbors, n_components, n_epochs, seed, negative_sample_rate, metric,
    target_kind, target_dims, target_n_neighbors (, the fit's option word)], f [min_dist, spread,
    set_op_mix_ratio, local_connectivity, learning_rate, repulsion_strength,
    metric_arg, a, b, target_weight]."""
    return _fit_ex_params(a[unsafe_offset=2] != 0, a[unsafe_offset=3], p, np, 12, f, 10)


def umap_fit_graph_config(a: UmapWordPtr, p: UmapWordPtr, np: Int, f: UmapFloatPtr) raises -> UMAPParams:
    """UMAP_OP_FIT_GRAPH: a [x, target, indptr, indices, data], p and f
    UMAP_OP_FIT_EX's. The fit's refusals over the same words; the spectral
    sample count is the start's, not the graph's, so it is not asked."""
    return _fit_ex_params(True, a[unsafe_offset=1], p, np, 12, f, 10)


def umap_fit_supplied_config(a: UmapWordPtr, p: UmapWordPtr, np: Int, f: UmapFloatPtr) raises -> UMAPParams:
    """UMAP_OP_FIT_KNN / UMAP_OP_FIT_CONN (lane sc-umap-graph-1): a
    [embedding, initial, target, graph indptr, indices, data, out indptr,
    indices, data, ab], p UMAP_OP_FIT_EX's twelve Int words (the option word
    always sent; `d` is n, the graph's columns) and the graph's stored
    entry count, f UMAP_OP_FIT_EX's ten. The fit's decoding of the first
    twelve."""
    return _fit_ex_params(a[unsafe_offset=1] != 0, a[unsafe_offset=2], p, np, 13, f, 10)


def umap_fit_dens_config(a: UmapWordPtr, p: UmapWordPtr, np: Int, f: UmapFloatPtr) raises -> UMAPParams:
    """UMAP_OP_FIT_DENS (lane w1008): a [x, embedding, initial, target, ab, rad_orig, rad_emb, graph indptr, indices,
    data, out indptr, indices, data], p UMAP_OP_FIT_EX's twelve Int words (the option word always sent) then the graph's stored entry count and
    the densmap word, f UMAP_OP_FIT_EX's ten then the three density numbers. The fit's decoding of the first
    twelve."""
    return _fit_ex_params(a[unsafe_offset=2] != 0, a[unsafe_offset=3], p, np, 14, f, 13)


def umap_fit_dens_words(a: UmapWordPtr, p: UmapWordPtr, f: UmapFloatPtr, config: UMAPParams) raises -> UmapDensity:
    """UMAP_OP_FIT_DENS' density words (umap/params.mojo `UmapDensity`), refused in umap-learn's words when out of
    range, or with densmap under a non-euclidean output metric (`config`'s). The densmap word is 0 or 1."""
    var word = p[unsafe_offset=13]
    if word != 0 and word != 1:
        raise Error("umap ops: unknown densmap word " + String(word))
    var dens = UmapDensity(word != 0, Float32(f[unsafe_offset=10]), f[unsafe_offset=11],
                           Float32(f[unsafe_offset=12]), a[unsafe_offset=5], a[unsafe_offset=6])
    dens.validate()
    if word != 0 and config.output.code != OM_EUCLIDEAN:
        raise Error("ValueError: Non-Euclidean output metric not supported for densMAP.")
    return dens^


def _metric_words(mut config: UMAPParams, p: UmapWordPtr, np: Int, at: Int, f: UmapFloatPtr, f_at: Int) raises:
    """THE METRIC WORDS (umap/neighbors_entry_table_umap.mojo) at p[at .. np - 1] and f[f_at] into `config`, the
    output metric checked (`UmapOutput.check`) and its matrix evened (`UmapOutput.even`); the target's metric is
    tested with its graph's parameters. Once per request."""
    var values = List[Float32](capacity=np - at - UMAP_FIT_METRIC_INTS)
    for k in range(at + UMAP_FIT_METRIC_INTS, np):  # small-loop(the metric's own values, once per request)
        values.append(Float32(bitcast[DType.float64](Int64(p[unsafe_offset=k]))))
    config.output = UmapOutput(p[unsafe_offset=at], Float32(f[unsafe_offset=f_at]), values^)
    config.output.check(config.n_components)
    config.output.even(config.n_components)
    config.target_metric = p[unsafe_offset=at + 1]
    config.target_arg = Float32(f[unsafe_offset=f_at + 1])


def _fit_ex_params(init_given: Bool, target_addr: Int, p: UmapWordPtr, np: Int, own: Int,
                   f: UmapFloatPtr, own_f: Int) raises -> UMAPParams:
    """The one decoding of UMAP_OP_FIT_EX's words (the fit and `graph_`).
    `own`, `own_f`: the operation's own Int and float words in its form with
    the option word, after which THE METRIC WORDS stand when sent."""
    var n = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var seed = p[unsafe_offset=5]
    if d < 1 or seed < 0:
        raise Error("UMAP requires positive features and a nonnegative seed")
    var config = UMAPParams(
        n_neighbors=p[unsafe_offset=2], n_components=p[unsafe_offset=3],
        n_epochs=p[unsafe_offset=4], min_dist=Float32(f[unsafe_offset=0]),
        spread=Float32(f[unsafe_offset=1]),
        set_op_mix_ratio=Float32(f[unsafe_offset=2]),
        local_connectivity=Float32(f[unsafe_offset=3]),
        random_seed=UInt64(seed),
        learning_rate=Float32(f[unsafe_offset=4]),
        repulsion_strength=Float32(f[unsafe_offset=5]),
        negative_sample_rate=p[unsafe_offset=6],
        metric=p[unsafe_offset=7],
        curve_a=Float32(f[unsafe_offset=7]),
        curve_b=Float32(f[unsafe_offset=8]),
    )
    config.take_metric_word(f[unsafe_offset=6])
    if np >= 12:
        # The fit's option word (core/neighbors_entry_table_umap.mojo), read
        # only by a fit that sent it. Bit 0, lane sc-ann-1-umap: the neighbor
        # search (0 exact, 1 ivf); the IVF plan's lists and probes are its
        # defaults, its seed UMAP's own. Bit 1, lane umap-optin-1: the
        # spectral start by connected component. Any other bit is refused
        # here, so `spectral_components` is only ever one of its three values.
        var options = p[unsafe_offset=11]
        # Bit 2: THE METRIC WORDS follow the operation's own (and are refused without it). Bit 3 (lane w1289d): the
        # truncated SVD's start, not with bit 1.
        # From bit 4: the recursive start's word (umap/recursive_cells.mojo), with neither, asked and its ratio 2 to 4.
        comptime both = UMAP_FIT_WORD_COMPONENTS | UMAP_FIT_WORD_SVD
        var recursive = options // UMAP_FIT_WORD_RECURSIVE
        if options < 0 or recursive > (REC_ASKED | (2 << REC_RATIO_SHIFT) | REC_UNION | REC_SUMS) or (
                recursive != 0 and ((recursive & REC_ASKED) == 0 or rec_ratio(recursive) > 4 or (options & both) != 0)
                ) or ((options & both) == both) or (
                ((options & UMAP_FIT_WORD_METRICS) != 0) != (np >= own + UMAP_FIT_METRIC_INTS)):
            raise Error("umap ops: unknown fit option word " + String(options))
        if (options & UMAP_FIT_WORD_METRICS) != 0:
            _metric_words(config, p, np, own, f, own_f)
        config.neighbors = options & UMAP_FIT_WORD_IVF
        if (options & UMAP_FIT_WORD_COMPONENTS) != 0:
            config.spectral_components = UMAP_SPECTRAL_COMPONENTS
        elif (options & UMAP_FIT_WORD_SVD) != 0:
            config.spectral_components = UMAP_SPECTRAL_SVD
        config.recursive = recursive
    config.validate(n)
    var tkind = p[unsafe_offset=8]
    var tdims = p[unsafe_offset=9]
    var tk = p[unsafe_offset=10]
    var tw = Float32(f[unsafe_offset=9])
    if config.n_components < 1 or config.n_components > 32:
        raise Error("UMAP supports 1 to 32 output dimensions")
    if not init_given and n < 2 * config.n_components + 4:
        raise Error("UMAP has too few samples for spectral init")
    if tkind < 0 or tkind > 2 or (tkind != 0 and (target_addr == 0 or tdims < 1)):
        raise Error("UMAP supervised target is malformed")
    if tk < 0 or tk > n or not (tw >= Float32(0.0) and tw <= Float32(1.0)):
        raise Error("UMAP target_n_neighbors or target_weight is out of range")
    config.target_there = min(target_addr, 0)  # (lane w1144: a hand-off slot's word)
    return config^


def umap_transform_config(p: UmapWordPtr, np: Int, f: UmapFloatPtr) raises -> UMAPParams:
    """UMAP_OP_TRANSFORM: p [n_train, n_queries, n_features, n_neighbors,
    n_components, n_epochs, seed (, negative_sample_rate (, metric))],
    f [min_dist, spread, set_op_mix_ratio, local_connectivity
    (, learning_rate, repulsion_strength (, metric_arg, a, b))]."""
    var n = p[unsafe_offset=0]
    var rows = p[unsafe_offset=1]
    var d = p[unsafe_offset=2]
    var seed = p[unsafe_offset=6]
    if n < 2 or rows < 1 or d < 1 or seed < 0:
        raise Error("UMAP transform requires positive dimensions and a nonnegative seed")
    var config = UMAPParams(
        n_neighbors=p[unsafe_offset=3], n_components=p[unsafe_offset=4],
        n_epochs=p[unsafe_offset=5], min_dist=Float32(f[unsafe_offset=0]),
        spread=Float32(f[unsafe_offset=1]),
        set_op_mix_ratio=Float32(f[unsafe_offset=2]),
        local_connectivity=Float32(f[unsafe_offset=3]), random_seed=UInt64(seed),
    )
    if np >= 8:
        config.learning_rate = Float32(f[unsafe_offset=4])
        config.repulsion_strength = Float32(f[unsafe_offset=5])
        config.negative_sample_rate = p[unsafe_offset=7]
    if np >= 9:
        # lane/algos-decomp option parity: metric, metric_arg, a, b; and THE METRIC WORDS after them when sent
        config.metric = umap_metric_code(p[unsafe_offset=8])
        config.disconnection = umap_metric_cut(p[unsafe_offset=8])
        config.take_metric_word(f[unsafe_offset=6])
        config.curve_a = Float32(f[unsafe_offset=7])
        config.curve_b = Float32(f[unsafe_offset=8])
        if np >= 9 + UMAP_FIT_METRIC_INTS:
            _metric_words(config, p, np, 9, f, 9)
    config.validate(n)
    if config.n_components < 1 or config.n_components > 32:
        raise Error("UMAP transform supports 1 to 32 output dimensions")
    return config^


def umap_graph_config(p: UmapWordPtr, f: UmapFloatPtr) raises -> UMAPParams:
    """UMAP_OP_GRAPH: p [n, d, n_neighbors, method, n_lists, n_probes,
    random_state], f [set_op_mix_ratio, local_connectivity]. The euclidean
    graph of `UMAPParams` (the fit's other words at their defaults: they do
    not reach the graph); random_state -1 (None) is the IVF stride sample."""
    var n = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    if d < 1:
        raise Error("ValueError: mojolearn neighbors_graph: X needs at least 1 feature")
    var config = UMAPParams(
        n_neighbors=p[unsafe_offset=2], n_components=2,
        set_op_mix_ratio=Float32(f[unsafe_offset=0]), local_connectivity=Float32(f[unsafe_offset=1]),
        neighbors=p[unsafe_offset=3], ivf_lists=p[unsafe_offset=4], ivf_probes=p[unsafe_offset=5],
        ivf_seed=p[unsafe_offset=6] if p[unsafe_offset=6] >= 0 else -2,
    )
    config.validate(n)
    return config^
