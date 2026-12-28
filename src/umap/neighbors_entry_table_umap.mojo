# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The UMAP operations table (lane calltable-cn-umap, 2026-11-11): the UMAP
entries of the metrics binding `_mojolearn_metrics` (device,
umap/ops_entry_device.mojo) and of its CPU column `_mojolearn_metrics_host`
(umap/ops_entry_host.mojo) as one `NativeDescriptorCall` per image,
dispatching on its operation id. UMAP's owner
(bindings/mani_umap_native.mojo) calls it with plain values instead of the
bindings' Python `umap_fit_transform` / `umap_fit_transform_ex` /
`umap_transform` exports, and compares the key's mode with the requested
mode instead of calling `umap_numeric_mode`.

Modeled on core/neighbors_entry_table.mojo: the same core/entry_table.mojo
publication and lookup, separate slot names per tier and vendor, and its
key struct and vendor words (0 cpu, 1 metal, 2 cuda, 3 hip). An image
records its key as module attribute `umap_native_key = (mode, vendor)` when
it publishes; the owner reads that attribute at UNPACK. Publication and
lookup are metadata operations with no independent numerical work to split.

Request layouts (a: addresses, p: Int words, f: Float64 words). Every float
word is rounded to Float32 by the entry, the same `Float32(Float64(py=...))`
rounding the Python exports apply, so the bits are unchanged.
  UMAP_OP_FIT        a [x, embedding]
                     p [n, d, n_neighbors, n_components, n_epochs, seed (, negative_sample_rate)]
                     f [min_dist, spread, set_op_mix_ratio, local_connectivity (, learning_rate,
                        repulsion_strength)]                                   -> n_components
                     (the export's 10 / 13 words: 6 + 4 or 7 + 6)
  UMAP_OP_FIT_EX     a [x, embedding, initial (0: spectral), target (0: none)]
                     p [n, d, n_neighbors, n_components, n_epochs, seed, negative_sample_rate, metric,
                        target_kind, target_dims, target_n_neighbors]
                     f [min_dist, spread, set_op_mix_ratio, local_connectivity, learning_rate,
                        repulsion_strength, metric_arg, a, b, target_weight]  -> n_components
  UMAP_OP_TRANSFORM  a [training, fitted embedding, queries, output]
                     p [n_train, n_queries, n_features, n_neighbors, n_components, n_epochs, seed
                        (, negative_sample_rate (, metric))]
                     f [min_dist, spread, set_op_mix_ratio, local_connectivity (, learning_rate,
                        repulsion_strength (, metric_arg, a, b))]            -> n_components
                     (the export's 11 / 14 / 18 words: 7 + 4, 8 + 6 or 9 + 9)
  UMAP_OP_ROWS_READ  a [slot word, host dst]  p [count]  f []             -> count
  UMAP_OP_GRAPH      a [x, dist_indptr, dist_indices, dist_data, conn_indptr, conn_indices, conn_data]
                     p [n, d, n_neighbors, method (0 exact, 1 ivf), n_lists, n_probes, random_state]
                     f [set_op_mix_ratio, local_connectivity]           -> the connectivities' edge count
                     (`mojolearn.neighbors_graph`; -1 is None for n_lists, n_probes and random_state)
  UMAP_OP_FIT_GRAPH  a [x, target (0: none), indptr, indices, data (, knn indices, knn distances, sigmas, rhos)]
                     p and f: UMAP_OP_FIT_EX's 11 / 12 Int words and 10 float words
                                                                        -> the fitted graph's edge count
                     (`UMAP.graph_`, read after the fit: the same graph body and supervised intersection as the
                     fit, published into the caller's `umap_graph_capacity` arrays, no layout; lane w530-t16: the
                     nine-address form also publishes the graph's self-first k-NN, n x k int32 and float32, and its
                     sigmas and rhos, n float32 each: umap-learn's `_knn_indices`, `_knn_dists`, `_sigmas`, `_rhos`,
                     umap/graph_out.mojo `UmapKnnOut`)
  UMAP_OP_FIT_KNN    a [embedding, initial (0: spectral), target (0: none), graph indptr, graph indices,
                        graph data, out indptr, out indices, out data, ab]
  UMAP_OP_FIT_CONN   p UMAP_OP_FIT_EX's 12 Int words (the option word always sent; d = n) + [graph nnz]
                     f UMAP_OP_FIT_EX's 10 float words                  -> n_components
                     (lane sc-umap-graph-1: the graph is an n x n CSR of n + 1 int64, nnz int32 and nnz float32
                     words; FIT_KNN's holds the neighbours' distances and enters at the fuzzy set, FIT_CONN's
                     is the fuzzy graph and enters at the layout. The fitted graph is published into `out`
                     when its indptr is not 0, as the fits publish it.)

  UMAP_OP_FIT_DENS   a [x (0: the fit reads the graph below), embedding, initial (0: spectral), target (0: none),
                        ab (0: not asked), rad_orig (0: not asked), rad_emb (0: not asked), graph indptr (0: the fit
                        reads x), graph indices, graph data, out indptr (0: not asked), out indices, out data]
                     p UMAP_OP_FIT_EX's 12 Int words (the option word always sent) + [graph nnz, densmap (0 / 1)]
                     f UMAP_OP_FIT_EX's 10 float words + [dens_lambda, dens_frac, dens_var_shift]
                                                                        -> n_components
                     (lane w1008: the fit of UMAP(densmap=True) and of UMAP(output_dens=True). `rad_orig` and
                     `rad_emb` are n float32 each, the log local radius of every row in the input space and in the
                     embedding (umap-learn's rad_orig_ / rad_emb_; NaN for a row without a neighbour). The graph,
                     when given, is UMAP_OP_FIT_KNN's: the k-NN distance CSR of metric='precomputed', n + 1 int64, nnz
                     int32 and nnz float32 words, and then d = n and x = 0. `ab` as the fits' (four 4-byte words with
                     the option word's components bit); `out` the fitted graph's CSR, as the supplied-graph fits
                     publish it. On the device column x may be a slot word.)

THE METRIC WORDS (an output metric other than euclidean, or a continuous target under another metric than euclidean):
UMAP_FIT_METRIC_INTS Int words after the operation's own and then the output metric's values, and
UMAP_FIT_METRIC_FLOATS float words after its own, sent by UMAP_OP_FIT_EX, UMAP_OP_FIT_GRAPH, UMAP_OP_FIT_KNN,
UMAP_OP_FIT_CONN, UMAP_OP_FIT_DENS and UMAP_OP_TRANSFORM:
  p [output metric code (umap/output_metric_words.mojo), the target's k-NN metric code (UMAP's `metric` codes; -1
     euclidean), rescale (1: the start is laid into [0, 10] first; 0: used as given), the output metric's values: none
     to UMAP_FIT_METRIC_VALUES of them, each a float64's exact bits, rounded to Float32 by the entry]
  f [the output metric's argument, the target metric's argument]
The values stand in the Int words so that the request's own word count says how many there are.
A fit sends them with bit 2 of its option word (`UMAP_FIT_WORD_METRICS`), whose word is then always sent; a request with
one and not the other is refused. The transform sends them after its longest form. Every request without them is what
it was, and no reader tests for them past the counts it already compared.

THE FITTED OUTPUTS (lane sc-ann-1-umap, 2026-11-28): UMAP_OP_FIT and UMAP_OP_FIT_EX take four more addresses
after their own (6 and 8 in all): the fitted graph's CSR `indptr` (n + 1 int64), `indices` (int32) and `data`
(float32), each `umap_graph_capacity` words (umap/graph_out.mojo), and `ab` (2 float32, the curve's a and b
the optimizer used). UMAP_OP_FIT_EX takes a twelfth Int word, THE FIT'S OPTION WORD (0 .. 3): bit 0
(`UMAP_FIT_WORD_IVF`) the neighbor search (0 exact, 1 ivf), bit 1 (`UMAP_FIT_WORD_COMPONENTS`, lane umap-optin-1,
2026-11-28) the spectral start laid out by connected component (`init="multi_component"`; 0: the released
whole-graph start). 11 words are the exact search and the whole-graph start: every released fit sends that form
and reads no option word. A fit with bit 1 sends the fitted outputs' addresses with an `ab` of FOUR 4-byte words:
the curve's two float32, then two Int32 it always writes (the components that kept their uniform draw, 0 for
none, and the graph's component count; umap/graph_out.mojo `umap_publish_init_notice`).
A caller that sends the shorter forms gets neither and the same bits. An `indptr` of 0
with a nonzero `ab` asks for the curve only: the public fit sends that form (lane sc-leftovers-1, 2026-11-28),
so a fit makes no graph arrays and copies no edges; `UMAP.graph_` is UMAP_OP_FIT_GRAPH, run when it is read.

THE SLOT FORM (lane vdf-scope-cluster7, 2026-11-24): on the device column a NEGATIVE row address word (`x` of the
fits; `training` and / or `queries` of the transform) names a slot of the metrics image's resident store
(core/fold_x_word.mojo numbering; core/metrics_store.mojo): a model-selection fold taken on the device, or a
fold-fitted state's training rows. The entry reads the slot in place (the same bodies as the host words after
their upload: umap/sparse_estimator.mojo `sparse_fit_transform_device`, umap/transform.mojo `transform_device`), so
the bits are the host form's. A slot-form transform also makes the same-input reuse test (`x.tobytes() ==
training.tobytes()`) on the device and answers the fitted embedding when it holds. The CPU column refuses a slot
word in words.
"""
from std.memory import bitcast
from core.entry_table import entry_table_publish, entry_table_read
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from neighbors.neighbors_entry_table import NeighborsEntryKey

comptime UMAP_OPS_ABI = "mojolearn.umap.ops.v1"
comptime UMAP_OP_FIT = 0
comptime UMAP_OP_FIT_EX = 1
comptime UMAP_OP_TRANSFORM = 2
#: The device column's read of a metrics-store row slot into host words (lane vdf-scope-cluster7: the first export
#: of a fold-fitted state's training rows); the CPU column refuses it (it has no store).
comptime UMAP_OP_ROWS_READ = 3
#: `mojolearn.neighbors_graph` (lane sc-ann-1-umap): UMAP's own k-NN and fuzzy simplicial set of the rows.
comptime UMAP_OP_GRAPH = 4
#: `UMAP.graph_` (lane sc-leftovers-1): the fit's graph rebuilt when the attribute is read, not on every fit.
comptime UMAP_OP_FIT_GRAPH = 5
#: UMAP from a supplied graph (lane sc-umap-graph-1, umap/supplied_graph_cells.mojo): a precomputed k-NN distance
#: CSR entering at the fuzzy-set stage (`metric="precomputed"`), a connectivities CSR entering at the layout
#: (`fit(X, graph=...)`).
comptime UMAP_OP_FIT_KNN = 6
comptime UMAP_OP_FIT_CONN = 7
#: UMAP(densmap=True) and UMAP(output_dens=True) (lane w1008; umap/densmap_cells.mojo): the fit with the
#: density-augmented layout and / or the local radii of the two spaces. Only a fit that asks for either sends it.
comptime UMAP_OP_FIT_DENS = 8
comptime UMAP_OPERATION_COUNT = 9
#: The door's metric code of `metric="precomputed"` (bindings/umap_parameters_native_door.mojo). Never sent to a
#: kernel: the supplied-graph operations send the euclidean word (-1), as they search nothing.
comptime UMAP_METRIC_PRECOMPUTED = -3

#: The transform's optional tails: the eight legacy words only, plus
#: learning_rate / repulsion_strength / negative_sample_rate, plus the
#: metric, metric_arg, a and b.
comptime UMAP_TAIL_LEGACY = 0
comptime UMAP_TAIL_RATES = 1
comptime UMAP_TAIL_EXTRAS = 2

#: The bits of UMAP_OP_FIT_EX's twelfth Int word, the fit's option word (module docstring). The word is sent only
#: when it is not 0.
comptime UMAP_FIT_WORD_IVF = 1
comptime UMAP_FIT_WORD_COMPONENTS = 2
comptime UMAP_FIT_WORD_METRICS = 4
#: THE METRIC WORDS' counts (module docstring)
comptime UMAP_FIT_METRIC_INTS = 3
comptime UMAP_FIT_METRIC_FLOATS = 2
#: the most values an output metric holds: the 32 x 32 matrix of mahalanobis over the widest embedding
comptime UMAP_FIT_METRIC_VALUES = 1024


@always_inline
def _metric_form(np: Int, nf: Int, own: Int, own_f: Int) -> Bool:
    """Whether the counts are an operation's own (`own`, `own_f`) with THE METRIC WORDS after them."""
    var values = np - own - UMAP_FIT_METRIC_INTS
    return values >= 0 and values <= UMAP_FIT_METRIC_VALUES and nf == own_f + UMAP_FIT_METRIC_FLOATS


def umap_ops_check_layout(operation: Int, na: Int, np: Int, nf: Int) raises:
    """Refuse a request whose word counts do not match the operation's
    layout before any word is read."""
    if operation == UMAP_OP_FIT:
        if (na == 2 or na == 6) and ((np == 6 and nf == 4) or (np == 7 and nf == 6)):
            return
    elif operation == UMAP_OP_FIT_EX:
        if (na == 4 or na == 8) and (np == 11 or np == 12) and nf == 10:
            return
        if (na == 4 or na == 8) and _metric_form(np, nf, 12, 10):
            return
    elif operation == UMAP_OP_TRANSFORM:
        if na == 4 and ((np == 7 and nf == 4) or (np == 8 and nf == 6) or (np == 9 and nf == 9)):
            return
        if na == 4 and _metric_form(np, nf, 9, 9):
            return
    elif operation == UMAP_OP_ROWS_READ:
        if na == 2 and np == 1 and nf == 0:
            return
    # the two new operations after every released one (lane zero-cost-existing-1): a released operation's test
    # is the release's, in its order
    elif operation == UMAP_OP_GRAPH:
        if na == 7 and np == 7 and nf == 2:
            return
    elif operation == UMAP_OP_FIT_GRAPH:
        # lane w530-t16: 9 addresses when the caller also asks the graph's k-NN, sigmas and rhos
        if (na == 5 or na == 9) and (np == 11 or np == 12) and nf == 10:
            return
        if (na == 5 or na == 9) and _metric_form(np, nf, 12, 10):
            return
    # the supplied-graph fits after every earlier operation (lane sc-umap-graph-1): the others' tests are unchanged
    elif operation == UMAP_OP_FIT_KNN or operation == UMAP_OP_FIT_CONN:
        if na == 10 and np == 13 and nf == 10:
            return
        if na == 10 and _metric_form(np, nf, 13, 10):
            return
    # the density fit after every earlier operation (lane w1008): the others' tests are unchanged
    elif operation == UMAP_OP_FIT_DENS:
        if na == 13 and np == 14 and nf == 13:
            return
        if na == 13 and _metric_form(np, nf, 14, 13):
            return
    else:
        raise Error("umap ops: unknown operation " + String(operation))
    raise Error("umap ops: request spans differ from operation " + String(operation))


def umap_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                         ff: Int, nf: Int, result: Int) raises:
    if not result:
        raise Error("umap ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff) or na < 0 or np < 0 or nf < 0:
        raise Error("umap ops: null or invalid request span")
    umap_ops_check_layout(operation, na, np, nf)


def umap_ops_publish(key: NeighborsEntryKey, publisher: Int, entry: NativeDescriptorCall) raises:
    var schemas: List[String] = [String(UMAP_OPS_ABI)]
    var operations: List[Int] = [UMAP_OPERATION_COUNT]
    var entries: List[NativeDescriptorCall] = [entry]
    if key.mode == 1 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesUmapOpsIdenticalCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesUmapOpsFastCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesUmapOpsIdenticalMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesUmapOpsFastMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesUmapOpsIdenticalCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesUmapOpsFastCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesUmapOpsIdenticalHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesUmapOpsFastHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    else:
        raise Error("native umap ops: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def umap_ops_entry(key: NeighborsEntryKey) raises -> NativeDescriptorCall:
    var schema = String(UMAP_OPS_ABI)
    if key.mode == 1 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesUmapOpsIdenticalCPUV1"](key.mode, key.vendor, 0, schema, UMAP_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesUmapOpsFastCPUV1"](key.mode, key.vendor, 0, schema, UMAP_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesUmapOpsIdenticalMetalV1"](key.mode, key.vendor, 0, schema, UMAP_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesUmapOpsFastMetalV1"](key.mode, key.vendor, 0, schema, UMAP_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesUmapOpsIdenticalCUDAV1"](key.mode, key.vendor, 0, schema, UMAP_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesUmapOpsFastCUDAV1"](key.mode, key.vendor, 0, schema, UMAP_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesUmapOpsIdenticalHIPV1"](key.mode, key.vendor, 0, schema, UMAP_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesUmapOpsFastHIPV1"](key.mode, key.vendor, 0, schema, UMAP_OPERATION_COUNT)
    raise Error("native umap ops: unsupported execution key")


# ---------------------------------------------------------------- typed calls


struct UmapConfigWords(Copyable, Movable):
    """UMAP's validated configuration as plain words: the owner's `config`
    (11 values) and `extras` (4 values) of
    bindings/umap_parameters_native.mojo `umap_parameters_fields`, read once
    at UNPACK; then THE METRIC WORDS (module docstring), at their euclidean
    values unless the owner sets them."""
    var n_neighbors: Int
    var n_components: Int
    var n_epochs: Int
    var min_dist: Float64
    var spread: Float64
    var set_op_mix_ratio: Float64
    var local_connectivity: Float64
    var seed: Int
    var learning_rate: Float64
    var repulsion_strength: Float64
    var negative_sample_rate: Int
    var metric: Int
    var metric_arg: Float64
    var curve_a: Float64
    var curve_b: Float64
    var output_metric: Int
    var output_arg: Float64
    var output_values: List[Float64]
    var output_rescale: Bool
    var target_metric: Int
    var target_arg: Float64

    def __init__(out self, n_neighbors: Int, n_components: Int, n_epochs: Int, min_dist: Float64, spread: Float64,
                 set_op_mix_ratio: Float64, local_connectivity: Float64, seed: Int, learning_rate: Float64,
                 repulsion_strength: Float64, negative_sample_rate: Int, metric: Int, metric_arg: Float64,
                 curve_a: Float64, curve_b: Float64):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.n_epochs = n_epochs
        self.min_dist = min_dist
        self.spread = spread
        self.set_op_mix_ratio = set_op_mix_ratio
        self.local_connectivity = local_connectivity
        self.seed = seed
        self.learning_rate = learning_rate
        self.repulsion_strength = repulsion_strength
        self.negative_sample_rate = negative_sample_rate
        self.metric = metric
        self.metric_arg = metric_arg
        self.curve_a = curve_a
        self.curve_b = curve_b
        self.output_metric = 0
        self.output_arg = 0.0
        self.output_values = List[Float64]()
        self.output_rescale = False
        self.target_metric = -1
        self.target_arg = 2.0

    def metrics_given(self) -> Bool:
        """Whether a request carries THE METRIC WORDS."""
        return self.output_metric != 0 or self.target_metric != -1

    def put_metrics(self, mut ints: List[Int], mut floats: List[Float64]):
        """THE METRIC WORDS after the operation's own."""
        ints.append(self.output_metric)
        ints.append(self.target_metric)
        ints.append(1 if self.output_rescale else 0)
        for k in range(len(self.output_values)):  # small-loop(the metric's own values, once per request)
            ints.append(Int(bitcast[DType.int64](self.output_values[k])))
        floats.append(self.output_arg)
        floats.append(self.target_arg)

    def legacy_rates(self) -> Bool:
        """`config[8:] == [1.0, 1.0, 5]`: the rates the legacy layout
        leaves out."""
        return self.learning_rate == 1.0 and self.repulsion_strength == 1.0 and self.negative_sample_rate == 5

    def default_extras(self) -> Bool:
        """`extras == (-1, 2.0, 0.0, 0.0)`, and no metric words."""
        return (self.metric == -1 and self.metric_arg == 2.0 and self.curve_a == 0.0 and self.curve_b == 0.0
                and not self.metrics_given())


@fieldwise_init
struct UmapTargetWords(Copyable, Movable):
    """The supervised target (`kind` 0: none; its address 0)."""
    var kind: Int
    var dims: Int
    var n_neighbors: Int
    var weight: Float64
    var address: Int

    @staticmethod
    def none() -> UmapTargetWords:
        return UmapTargetWords(0, 1, 0, 0.5, 0)


def _base_words(mut ints: List[Int], mut floats: List[Float64], cfg: UmapConfigWords):
    ints.append(cfg.n_neighbors)
    ints.append(cfg.n_components)
    ints.append(cfg.n_epochs)
    ints.append(cfg.seed)
    floats.append(cfg.min_dist)
    floats.append(cfg.spread)
    floats.append(cfg.set_op_mix_ratio)
    floats.append(cfg.local_connectivity)


def _out_words(mut addresses: List[Int], out_indptr: Int, out_indices: Int, out_data: Int, out_ab: Int):
    """The fitted outputs' four addresses (module docstring), when asked:
    the graph's three and the curve's, or the curve's alone (indptr 0)."""
    if out_indptr != 0 or out_ab != 0:
        addresses.append(out_indptr)
        addresses.append(out_indices)
        addresses.append(out_data)
        addresses.append(out_ab)


def umap_fit_call(entry: NativeDescriptorCall, x: Int, embedding: Int, n: Int, d: Int, cfg: UmapConfigWords,
                  rates: Bool, out_indptr: Int = 0, out_indices: Int = 0, out_data: Int = 0,
                  out_ab: Int = 0) raises -> Int:
    """The legacy fit (`umap_fit_transform`): `rates` False sends the eight
    legacy words only (the export's 10-word form). `out_*`: the fitted
    graph's CSR and the curve's (a, b) (0: not asked)."""
    var addresses: List[Int] = [x, embedding]
    _out_words(addresses, out_indptr, out_indices, out_data, out_ab)
    var ints: List[Int] = [n, d]
    var floats = List[Float64]()
    _base_words(ints, floats, cfg)
    if rates:
        ints.append(cfg.negative_sample_rate)
        floats.append(cfg.learning_rate)
        floats.append(cfg.repulsion_strength)
    return native_descriptor_call(entry, UMAP_OP_FIT, addresses, ints, floats)


def umap_fit_ex_call(entry: NativeDescriptorCall, x: Int, embedding: Int, initial: Int, n: Int, d: Int,
                     cfg: UmapConfigWords, target: UmapTargetWords, options: Int = 0, out_indptr: Int = 0,
                     out_indices: Int = 0, out_data: Int = 0, out_ab: Int = 0) raises -> Int:
    """`options`: the fit's option word (`UMAP_FIT_WORD_IVF` |
    `UMAP_FIT_WORD_COMPONENTS`). 0 (the exact search, the whole-graph
    spectral start) sends the 11-word form; any other value adds the twelfth
    word. `out_*` as `umap_fit_call`; with `UMAP_FIT_WORD_COMPONENTS`,
    `out_ab` names four 4-byte words (module docstring)."""
    var addresses: List[Int] = [x, embedding, initial, target.address]
    _out_words(addresses, out_indptr, out_indices, out_data, out_ab)
    var ints: List[Int] = [n, d]
    var floats = List[Float64]()
    _fit_ex_words(ints, floats, cfg, target, options)
    return native_descriptor_call(entry, UMAP_OP_FIT_EX, addresses, ints, floats)


def umap_fit_graph_call(entry: NativeDescriptorCall, x: Int, n: Int, d: Int, cfg: UmapConfigWords,
                        target: UmapTargetWords, neighbors: Int, out_indptr: Int, out_indices: Int,
                        out_data: Int, knn_indices: Int, knn_dists: Int, sigmas: Int, rhos: Int) raises -> Int:
    """UMAP_OP_FIT_GRAPH (`UMAP.graph_`): the fit's graph from the fit's
    own words (`umap_fit_ex_call`'s, whichever form the fit sent: the graph
    reads only its k-NN, metric, mix, connectivity, seed and target words)
    into the caller's arrays; returns the edge count. `knn_indices` 0: the
    five-address form (the graph alone); else (lane w530-t16) the nine-address
    form, the graph's k-NN, sigmas and rhos into the caller's four arrays."""
    var addresses: List[Int] = [x, target.address, out_indptr, out_indices, out_data]
    if knn_indices != 0:
        addresses.append(knn_indices)
        addresses.append(knn_dists)
        addresses.append(sigmas)
        addresses.append(rhos)
    var ints: List[Int] = [n, d]
    var floats = List[Float64]()
    _fit_ex_words(ints, floats, cfg, target, neighbors)
    return native_descriptor_call(entry, UMAP_OP_FIT_GRAPH, addresses, ints, floats)


def umap_fit_supplied_call(entry: NativeDescriptorCall, operation: Int, embedding: Int, initial: Int, n: Int,
                           cfg: UmapConfigWords, target: UmapTargetWords, options: Int, graph_indptr: Int,
                           graph_indices: Int, graph_data: Int, nnz: Int, out_indptr: Int, out_indices: Int,
                           out_data: Int, out_ab: Int) raises -> Int:
    """UMAP_OP_FIT_KNN or UMAP_OP_FIT_CONN (`operation`, module
    docstring): the fit from a supplied n x n CSR graph. `cfg` as the fit
    sends it (its metric word is the euclidean -1: nothing is searched);
    `options` the fit's option word, sent always. Returns n_components."""
    var addresses: List[Int] = [embedding, initial, target.address, graph_indptr, graph_indices, graph_data,
                                out_indptr, out_indices, out_data, out_ab]
    var ints: List[Int] = [n, n]
    var floats = List[Float64]()
    _base_words(ints, floats, cfg)
    ints.append(cfg.negative_sample_rate)
    ints.append(cfg.metric)
    ints.append(target.kind)
    ints.append(target.dims)
    ints.append(target.n_neighbors)
    ints.append(options | (UMAP_FIT_WORD_METRICS if cfg.metrics_given() else 0))
    ints.append(nnz)
    floats.append(cfg.learning_rate)
    floats.append(cfg.repulsion_strength)
    floats.append(cfg.metric_arg)
    floats.append(cfg.curve_a)
    floats.append(cfg.curve_b)
    floats.append(target.weight)
    if cfg.metrics_given():
        cfg.put_metrics(ints, floats)
    return native_descriptor_call(entry, operation, addresses, ints, floats)


@fieldwise_init
struct UmapDensityWords(Copyable, Movable):
    """The density words of one fit (lane w1008; umap/params.mojo `UmapDensity`): densmap, its three numbers, and the
    two radii destinations (host addresses of n float32 each, 0: not asked)."""
    var densmap: Bool
    var dens_lambda: Float64
    var dens_frac: Float64
    var dens_var_shift: Float64
    var rad_orig: Int
    var rad_emb: Int


def umap_fit_dens_call(entry: NativeDescriptorCall, x: Int, embedding: Int, initial: Int, n: Int, d: Int,
                       cfg: UmapConfigWords, target: UmapTargetWords, options: Int, out_ab: Int,
                       dens: UmapDensityWords, graph_indptr: Int, graph_indices: Int, graph_data: Int,
                       nnz: Int, out_indptr: Int, out_indices: Int, out_data: Int) raises -> Int:
    """UMAP_OP_FIT_DENS (module docstring): the fit with densmap or output_dens, from X (`graph_indptr` 0) or from a
    supplied k-NN distance CSR (`x` 0, `d` = n, `cfg`'s metric word the euclidean -1 as the supplied-graph fits send
    it; `out_*` the fitted graph's three stores, 0: not asked). Returns n_components."""
    var addresses: List[Int] = [x, embedding, initial, target.address, out_ab, dens.rad_orig, dens.rad_emb,
                                graph_indptr, graph_indices, graph_data, out_indptr, out_indices, out_data]
    var ints: List[Int] = [n, d]
    var floats = List[Float64]()
    _base_words(ints, floats, cfg)
    ints.append(cfg.negative_sample_rate)
    ints.append(cfg.metric)
    ints.append(target.kind)
    ints.append(target.dims)
    ints.append(target.n_neighbors)
    ints.append(options | (UMAP_FIT_WORD_METRICS if cfg.metrics_given() else 0))
    ints.append(nnz)
    ints.append(1 if dens.densmap else 0)
    floats.append(cfg.learning_rate)
    floats.append(cfg.repulsion_strength)
    floats.append(cfg.metric_arg)
    floats.append(cfg.curve_a)
    floats.append(cfg.curve_b)
    floats.append(target.weight)
    floats.append(dens.dens_lambda)
    floats.append(dens.dens_frac)
    floats.append(dens.dens_var_shift)
    if cfg.metrics_given():
        cfg.put_metrics(ints, floats)
    return native_descriptor_call(entry, UMAP_OP_FIT_DENS, addresses, ints, floats)


def _fit_ex_words(mut ints: List[Int], mut floats: List[Float64], cfg: UmapConfigWords, target: UmapTargetWords,
                  options: Int):
    """UMAP_OP_FIT_EX's words after [n, d] (module docstring), the one
    builder of the fit and of `UMAP.graph_`. `options`: the fit's option
    word, appended only when it is not 0 (the one test the neighbor word
    already had)."""
    _base_words(ints, floats, cfg)
    ints.append(cfg.negative_sample_rate)
    ints.append(cfg.metric)
    ints.append(target.kind)
    ints.append(target.dims)
    ints.append(target.n_neighbors)
    var metrics = cfg.metrics_given()
    if options != 0 or metrics:
        ints.append(options | (UMAP_FIT_WORD_METRICS if metrics else 0))
    floats.append(cfg.learning_rate)
    floats.append(cfg.repulsion_strength)
    floats.append(cfg.metric_arg)
    floats.append(cfg.curve_a)
    floats.append(cfg.curve_b)
    floats.append(target.weight)
    if metrics:
        cfg.put_metrics(ints, floats)


def umap_transform_call(entry: NativeDescriptorCall, training: Int, fitted: Int, queries: Int, dst: Int,
                        n_train: Int, n_queries: Int, d: Int, cfg: UmapConfigWords, tail: Int) raises -> Int:
    """`tail`: UMAP_TAIL_LEGACY, UMAP_TAIL_RATES or UMAP_TAIL_EXTRAS (the
    export's 11, 14 or 18 words)."""
    var addresses: List[Int] = [training, fitted, queries, dst]
    var ints: List[Int] = [n_train, n_queries, d]
    var floats = List[Float64]()
    _base_words(ints, floats, cfg)
    if tail >= UMAP_TAIL_RATES:
        ints.append(cfg.negative_sample_rate)
        floats.append(cfg.learning_rate)
        floats.append(cfg.repulsion_strength)
    if tail >= UMAP_TAIL_EXTRAS:
        ints.append(cfg.metric)
        floats.append(cfg.metric_arg)
        floats.append(cfg.curve_a)
        floats.append(cfg.curve_b)
        if cfg.metrics_given():  # (then `default_extras` is False, so the owner's tail is this one)
            cfg.put_metrics(ints, floats)
    return native_descriptor_call(entry, UMAP_OP_TRANSFORM, addresses, ints, floats)


def umap_rows_read_call(entry: NativeDescriptorCall, slot_word: Int, dst: Int, count: Int) raises -> Int:
    """`count` float32 words of the metrics-store row slot `slot_word` (negative) into the host words at `dst`
    (device column only)."""
    var addresses: List[Int] = [slot_word, dst]
    var ints: List[Int] = [count]
    var floats = List[Float64]()
    return native_descriptor_call(entry, UMAP_OP_ROWS_READ, addresses, ints, floats)


def umap_neighbors_graph_call(entry: NativeDescriptorCall, x: Int, dist_indptr: Int, dist_indices: Int,
                              dist_data: Int, conn_indptr: Int, conn_indices: Int, conn_data: Int, n: Int,
                              d: Int, n_neighbors: Int, method: Int, n_lists: Int, n_probes: Int,
                              random_state: Int, set_op_mix_ratio: Float64,
                              local_connectivity: Float64) raises -> Int:
    """UMAP_OP_GRAPH (`mojolearn.neighbors_graph`); returns the
    connectivities' edge count."""
    var addresses: List[Int] = [x, dist_indptr, dist_indices, dist_data, conn_indptr, conn_indices, conn_data]
    var ints: List[Int] = [n, d, n_neighbors, method, n_lists, n_probes, random_state]
    var floats: List[Float64] = [set_op_mix_ratio, local_connectivity]
    return native_descriptor_call(entry, UMAP_OP_GRAPH, addresses, ints, floats)
