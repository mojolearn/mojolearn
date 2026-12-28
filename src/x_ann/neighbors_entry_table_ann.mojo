# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The ANN operations table (lane calltable-cn-ann, 2026-11-11): the x_ann
entries of the GPU binding `_mojolearn_x_ann` (x_ann/ops_entry_device.mojo)
and of its CPU column `_mojolearn_x_ann_host` (x_ann/ops_entry_host.mojo) as
one `NativeDescriptorCall` per image, dispatching on its operation id. The
ANN search owner (bindings/neighbors_ann_query_native.mojo) and the TSNE
owner (bindings/mani_tsne_native.mojo) call it with plain values instead of
the bindings' Python `x_ann_*` exports.

Modeled on core/neighbors_entry_table.mojo: the same core/entry_table.mojo
publication and lookup, separate slot names per tier and vendor, and the same
key: the `(mode, vendor)` an image records as its module attribute
`x_ann_native_key` when it publishes (vendor words 0 cpu, 1 metal, 2 cuda,
3 hip, `neighbors_vendor_word`). The owners read that attribute at UNPACK.
Publication and lookup are metadata operations with no independent numerical
work to split.

Request layouts (a: addresses, p: Int words, f: Float64 words). Each layout
is the Python export's `(addrs, params)` list, word for word, with the same
optional trailing words (the export's `len(params) > i` tests become
`np > i`); the docstrings in bindings/_mojolearn_x_ann.mojo name the words.
  ANN_OP_INDEX_PREPARE        a [the kind's fitted arrays (2..6)]  p [kind, the kind's prepare words] -> handle
  ANN_OP_INDEX_SEARCH         a [queries, out_d, out_i[, out_n[, filter]]]  p [handle, search words]   -> m
  ANN_OP_INDEX_RELEASE        a []  p [handle]                                                       -> 0
  ANN_OP_INDEX_EXPORT_CODES   a [codes]  p [handle, count]                                           -> 0
  ANN_OP_IVF_PQ_SEARCH        a 10  p n, dim, n_lists, pq_dim, pq_bits, m, k, n_probes[, status]     -> m
  ANN_OP_IVF_SQ_SEARCH        a 11  p n, dim, n_lists, m, k, n_probes[, status]                      -> m
  ANN_OP_IVF_RABITQ_SEARCH    a 11  p n, dim, n_lists, seed, m, k, n_probes[, status]                -> m
  ANN_OP_CAGRA_SEARCH         a 5   p n, d, graph_degree, m, k, itopk, width, max_iter, n_seeds[, rs[, status]] -> m
  ANN_OP_FILTER_TOPK          a 5   p m, n, L, k                                                     -> m
  ANN_OP_TSNE_FIT             a [x, y0, y_out, kl_out[, loop ns out (int64; 0: none)[, FitHistory (0: none)[, steps run out (int64; 0: none)]]]]
                              p n, d, max_iter, exploration[, init mode[, seed low, seed high[, n_components[, finite
                              flag[, exact[, n_iter_without_progress]]]]]]
                              f perplexity, early_exaggeration, learning_rate, post factor, min_grad_norm
                              -> X's finite status word (0 when the flag is absent or X is finite)
  ANN_OP_IVF_PQ_BUILD         a 6 [x, centers, offsets, list_indices, codebooks, codes]
                              p n, dim, n_lists, kmeans_n_iters, seed, pq_dim, pq_bits, pq_kmeans_n_iters   -> n
  ANN_OP_IVF_PQ_BUILD_RESIDENT a 5 [x, centers, offsets, list_indices, codebooks]  p the same 8 words
                              -> a ticket (> 0) for the built index left on the device, or 0 when the
                              image keeps no resident fit (nothing was built: take ANN_OP_IVF_PQ_BUILD)
  ANN_OP_IVF_PQ_REGISTER_BUILT a []  p [ticket]                                                      -> handle
  ANN_OP_IVF_SQ_BUILD         a 7 [x, centers, offsets, list_indices, vmin, delta, codes]
                              p n, dim, n_lists, kmeans_n_iters, seed[, train_rows_per_list]        -> n
  ANN_OP_IVF_RABITQ_BUILD     a 7 [x, centers, offsets, list_indices, codes, norms, ips]
                              p n, dim, n_lists, kmeans_n_iters, seed                               -> n
  ANN_OP_CAGRA_BUILD          a 2 [x, graph_out]  p n, d, intermediate_graph_degree, graph_degree   -> n
  ANN_OP_REFINE               a 5 [dataset, queries, candidates (int32 m x k0, < 0 padding), out_d, out_i]
                              p n, d, m, k0, k[, root[, status[, scope block]]] (root 2: by inner product) -> m
  ANN_OP_KNN_GRAPH            a 3 [x, out_d, out_i]  p n, d, k, method, n_lists, n_probes, random_state, root
                              -> the method run
The t-SNE float words are rounded to Float32 by the body, the same
`Float32(Float64(py=...))` rounding the Python export applies, so the bits
are unchanged. The resident operations exist on the device column only (the
host binding never had them); the CPU column refuses them.

The resident registry (x_ann/resident.mojo) has its own lock
(core/registry_lock.mojo, one dictionary step; lane lock-device, 2026-12-09:
before, the GIL, then the core's process lock): ANN_OP_INDEX_* may be called
from several threads at once on different handles.

The fit operations (lane dw-neighbors, 2026-11-21: operations 10 to 15,
appended; the bodies of the `x_ann_*_build` exports). The five builds are
called with the GIL RELEASED. The resident IVF-PQ fit is TWO operations
because its export had two phases: ANN_OP_IVF_PQ_BUILD_RESIDENT builds with
the GIL released and parks the built index in the image's pending slot
(x_ann/pending_pq.mojo, its own lock word; never the resident registry);
ANN_OP_IVF_PQ_REGISTER_BUILT, called with the GIL HELD, takes the ticket and
registers the index in the resident registry: its handle. So no registry
access happens without the GIL and no build holds it. The CPU column keeps
no resident index and refuses both.

The two public functions (lane typed-core-L8 wave 5: operations 16 and 17,
appended; the bodies of the `x_ann_refine` / `x_ann_knn_graph` exports, which
now call the same `*_run` bodies): `refine` and `knn_graph`
(bindings/neighbors_ann_native_door.mojo), called with the GIL released. Refine's status word: the dataset's and queries' finite
status (the device column tests them behind their uploads, the CPU column
with one parallel scan before the cells); its scope block: the door's
`resident()` block (bindings/function_scope_door.mojo `ScopeBlock`), read by
the device column only, as the exports read it.
"""
from core.entry_table import entry_table_publish, entry_table_read
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from x_ann.mani_tsne_run import TSNE_NO_STOPS  # lane w849: a t-SNE fit of a fixed step count
from core.pairwise_ask import PAIRWISE_ASK_HEAD
from neighbors.neighbors_entry_table import NeighborsEntryKey

comptime ANN_OPS_ABI = "mojolearn.neighbors.ann.v1"
comptime ANN_OP_INDEX_PREPARE = 0
comptime ANN_OP_INDEX_SEARCH = 1
comptime ANN_OP_INDEX_RELEASE = 2
comptime ANN_OP_INDEX_EXPORT_CODES = 3
comptime ANN_OP_IVF_PQ_SEARCH = 4
comptime ANN_OP_IVF_SQ_SEARCH = 5
comptime ANN_OP_IVF_RABITQ_SEARCH = 6
comptime ANN_OP_CAGRA_SEARCH = 7
comptime ANN_OP_FILTER_TOPK = 8
comptime ANN_OP_TSNE_FIT = 9
comptime ANN_OP_IVF_PQ_BUILD = 10
comptime ANN_OP_IVF_PQ_BUILD_RESIDENT = 11
comptime ANN_OP_IVF_PQ_REGISTER_BUILT = 12
comptime ANN_OP_IVF_SQ_BUILD = 13
comptime ANN_OP_IVF_RABITQ_BUILD = 14
comptime ANN_OP_CAGRA_BUILD = 15
comptime ANN_OP_REFINE = 16
comptime ANN_OP_KNN_GRAPH = 17
comptime ANN_OPERATION_COUNT = 18

# ANN_OP_TSNE_FIT's request words: THE one definition of the operation's counts, read by the admission
# (ann_ops_check_spans), the typed call (ann_tsne_fit_call) and both columns' bodies (ops_entry_host.mojo,
# ops_entry_device.mojo). Lane w611 (2026-12-22): lane w530-t11 appended the sixth address (store_history's
# FitHistory) to the typed call and the bodies while the admission still allowed five, so every t-SNE fit was
# refused with "request spans differ from operation 9"; the counts were hand-numbered in two places.
comptime ANN_TSNE_A_X = 0
comptime ANN_TSNE_A_Y0 = 1
comptime ANN_TSNE_A_Y_OUT = 2
comptime ANN_TSNE_A_KL_OUT = 3
#: optional: one int64 that receives the gradient loop's nanoseconds (`fit_loop_`; 0: none)
comptime ANN_TSNE_A_LOOP_NS = 4
#: optional: the member state's core FitHistory (store_history; 0: none)
comptime ANN_TSNE_A_HISTORY = 5
#: optional (lane w849): one int64 that receives the steps the optimizer ran (n_iter_; 0: none)
comptime ANN_TSNE_A_RAN = 6
comptime ANN_TSNE_ADDRESSES_REQUIRED = ANN_TSNE_A_LOOP_NS
comptime ANN_TSNE_ADDRESSES = ANN_TSNE_A_RAN + 1
#: n, d, max_iter, exploration (required); init mode, seed low, seed high, n_components, finite flag, and (lane w849)
#: method='exact', n_iter_without_progress (or TSNE_NO_STOPS) (optional)
comptime ANN_TSNE_INTS_REQUIRED = 4
comptime ANN_TSNE_P_EXACT = 9
comptime ANN_TSNE_P_PATIENCE = 10
comptime ANN_TSNE_INTS = ANN_TSNE_P_PATIENCE + 1
#: (lane w1050) after them, for a metric other than the euclidean distance, the metric's words to the end of the request
#: (core/pairwise_ask.mojo THE INTS, at least PAIRWISE_ASK_HEAD of them)
#: perplexity, early_exaggeration, learning_rate, post factor, min_grad_norm (lane w849)
comptime ANN_TSNE_F_MIN_GRAD_NORM = 4
comptime ANN_TSNE_FLOATS = ANN_TSNE_F_MIN_GRAD_NORM + 1


def ann_tsne_ran(addresses: List[Int], steps: Int):
    """The steps a t-SNE fit ran, to the caller's word when it gave one. Once per fit."""
    if len(addresses) > ANN_TSNE_A_RAN and addresses[ANN_TSNE_A_RAN] != 0:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=addresses[ANN_TSNE_A_RAN])[] = steps


def ann_tsne_asked(ints: List[Int]) -> List[Int]:
    """The words of a t-SNE request's metric; none for the euclidean distance. Once per fit."""
    var asked = List[Int]()
    for k in range(ANN_TSNE_INTS, len(ints)):  # small-loop(the metric's own values)
        asked.append(ints[k])
    return asked^


def ann_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                        ff: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read."""
    if not result:
        raise Error("ann ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff) or na < 0 or np < 0 or nf < 0:
        raise Error("ann ops: null or invalid request span")
    var a_lo: Int
    var a_hi: Int
    var p_lo: Int
    var p_hi: Int
    var want_f = 0
    if operation == ANN_OP_INDEX_PREPARE:
        a_lo = 2
        a_hi = 6
        p_lo = 4
        p_hi = 6
    elif operation == ANN_OP_INDEX_SEARCH:
        a_lo = 3
        a_hi = 5
        p_lo = 4
        p_hi = 9
    elif operation == ANN_OP_INDEX_RELEASE:
        a_lo = 0
        a_hi = 0
        p_lo = 1
        p_hi = 1
    elif operation == ANN_OP_INDEX_EXPORT_CODES:
        a_lo = 1
        a_hi = 1
        p_lo = 2
        p_hi = 2
    elif operation == ANN_OP_IVF_PQ_SEARCH:
        a_lo = 10
        a_hi = 10
        p_lo = 8
        p_hi = 9
    elif operation == ANN_OP_IVF_SQ_SEARCH:
        a_lo = 11
        a_hi = 11
        p_lo = 6
        p_hi = 7
    elif operation == ANN_OP_IVF_RABITQ_SEARCH:
        a_lo = 11
        a_hi = 11
        p_lo = 7
        p_hi = 8
    elif operation == ANN_OP_CAGRA_SEARCH:
        a_lo = 5
        a_hi = 5
        p_lo = 9
        p_hi = 11
    elif operation == ANN_OP_FILTER_TOPK:
        a_lo = 5
        a_hi = 5
        p_lo = 4
        p_hi = 4
    elif operation == ANN_OP_TSNE_FIT:
        a_lo = ANN_TSNE_ADDRESSES_REQUIRED
        a_hi = ANN_TSNE_ADDRESSES
        p_lo = ANN_TSNE_INTS_REQUIRED
        p_hi = np if np >= ANN_TSNE_INTS + PAIRWISE_ASK_HEAD else ANN_TSNE_INTS
        want_f = ANN_TSNE_FLOATS
    elif operation == ANN_OP_IVF_PQ_BUILD:
        a_lo = 6
        a_hi = 6
        p_lo = 8
        p_hi = 8
    elif operation == ANN_OP_IVF_PQ_BUILD_RESIDENT:
        a_lo = 5
        a_hi = 5
        p_lo = 8
        p_hi = 8
    elif operation == ANN_OP_IVF_PQ_REGISTER_BUILT:
        a_lo = 0
        a_hi = 0
        p_lo = 1
        p_hi = 1
    elif operation == ANN_OP_IVF_SQ_BUILD:
        a_lo = 7
        a_hi = 7
        p_lo = 5
        p_hi = 6
    elif operation == ANN_OP_IVF_RABITQ_BUILD:
        a_lo = 7
        a_hi = 7
        p_lo = 5
        p_hi = 5
    elif operation == ANN_OP_CAGRA_BUILD:
        a_lo = 2
        a_hi = 2
        p_lo = 4
        p_hi = 4
    elif operation == ANN_OP_REFINE:
        a_lo = 5
        a_hi = 5
        p_lo = 5
        p_hi = 8
    elif operation == ANN_OP_KNN_GRAPH:
        a_lo = 3
        a_hi = 3
        p_lo = 8
        p_hi = 8
    else:
        raise Error("ann ops: unknown operation " + String(operation))
    if na < a_lo or na > a_hi or np < p_lo or np > p_hi or nf != want_f:
        raise Error("ann ops: request spans differ from operation " + String(operation))


def ann_span_list(p: MutPointer[Int, MutUntrackedOrigin], first: Int, count: Int) -> List[Int]:
    """`count` words at p[first:] as a list (the export's address or
    parameter list)."""
    var words = List[Int](capacity=max(count, 0))
    for i in range(count):  # small-loop(no: the address or parameter words of one call): metadata, not data
        words.append(p[unsafe_offset=first + i])
    return words^


def ann_ops_publish(key: NeighborsEntryKey, publisher: Int, entry: NativeDescriptorCall) raises:
    var schemas: List[String] = [String(ANN_OPS_ABI)]
    var operations: List[Int] = [ANN_OPERATION_COUNT]
    var entries: List[NativeDescriptorCall] = [entry]
    if key.mode == 1 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesNeighborsAnnIdenticalCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesNeighborsAnnFastCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesNeighborsAnnIdenticalMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesNeighborsAnnFastMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesNeighborsAnnIdenticalCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesNeighborsAnnFastCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesNeighborsAnnIdenticalHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesNeighborsAnnFastHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    else:
        raise Error("native ann ops: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def ann_ops_entry(key: NeighborsEntryKey) raises -> NativeDescriptorCall:
    var schema = String(ANN_OPS_ABI)
    if key.mode == 1 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesNeighborsAnnIdenticalCPUV1"](key.mode, key.vendor, 0, schema, ANN_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesNeighborsAnnFastCPUV1"](key.mode, key.vendor, 0, schema, ANN_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesNeighborsAnnIdenticalMetalV1"](key.mode, key.vendor, 0, schema, ANN_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesNeighborsAnnFastMetalV1"](key.mode, key.vendor, 0, schema, ANN_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesNeighborsAnnIdenticalCUDAV1"](key.mode, key.vendor, 0, schema, ANN_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesNeighborsAnnFastCUDAV1"](key.mode, key.vendor, 0, schema, ANN_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesNeighborsAnnIdenticalHIPV1"](key.mode, key.vendor, 0, schema, ANN_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesNeighborsAnnFastHIPV1"](key.mode, key.vendor, 0, schema, ANN_OPERATION_COUNT)
    raise Error("native ann ops: unsupported execution key")


# ---------------------------------------------------------------- typed calls
# Each call is synchronous; the caller keeps every addressed buffer alive
# until it returns. The ann_index_* calls run with the GIL held (see the
# module note); the others with the GIL released by the caller.


def ann_index_prepare_call(entry: NativeDescriptorCall, kind: Int, addresses: List[Int],
                           words: List[Int]) raises -> Int:
    var ints: List[Int] = [kind]
    for i in range(len(words)):  # small-loop(no: one call's prepare words): metadata, not data
        ints.append(words[i])
    var floats = List[Float64]()
    return native_descriptor_call(entry, ANN_OP_INDEX_PREPARE, addresses, ints, floats)


def ann_index_search_call(entry: NativeDescriptorCall, handle: Int, addresses: List[Int],
                          words: List[Int]) raises -> Int:
    var ints: List[Int] = [handle]
    for i in range(len(words)):  # small-loop(no: one call's search words): metadata, not data
        ints.append(words[i])
    var floats = List[Float64]()
    return native_descriptor_call(entry, ANN_OP_INDEX_SEARCH, addresses, ints, floats)


def ann_index_release_call(entry: NativeDescriptorCall, handle: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [handle]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, ANN_OP_INDEX_RELEASE, addresses, ints, floats)


def ann_index_export_codes_call(entry: NativeDescriptorCall, handle: Int, address: Int, count: Int) raises:
    var addresses: List[Int] = [address]
    var ints: List[Int] = [handle, count]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, ANN_OP_INDEX_EXPORT_CODES, addresses, ints, floats)


def ann_search_call(entry: NativeDescriptorCall, operation: Int, addresses: List[Int],
                    words: List[Int]) raises -> Int:
    """One of the per-call searches (ANN_OP_IVF_PQ_SEARCH,
    ANN_OP_IVF_SQ_SEARCH, ANN_OP_IVF_RABITQ_SEARCH, ANN_OP_CAGRA_SEARCH) or
    ANN_OP_FILTER_TOPK, with the export's address and parameter lists."""
    if (operation != ANN_OP_IVF_PQ_SEARCH and operation != ANN_OP_IVF_SQ_SEARCH
            and operation != ANN_OP_IVF_RABITQ_SEARCH and operation != ANN_OP_CAGRA_SEARCH
            and operation != ANN_OP_FILTER_TOPK):
        raise Error("ann ops: " + String(operation) + " is not a per-call search")
    var floats = List[Float64]()
    return native_descriptor_call(entry, operation, addresses, words, floats)


def ann_tsne_fit_call(entry: NativeDescriptorCall, x: Int, y0: Int, y_out: Int, kl_out: Int, n: Int, d: Int,
                      max_iter: Int, exploration: Int, perplexity: Float64, early_exaggeration: Float64,
                      learning_rate: Float64, post_factor: Float64, mode: Int, seed_low: Int, seed_high: Int,
                      n_components: Int, finite_flag: Int, loop_out: Int, history: Int = 0, exact: Bool = False,
                      patience: Int = TSNE_NO_STOPS, min_grad_norm: Float64 = 0.0, ran_out: Int = 0,
                      asked: List[Int] = List[Int]()) raises -> Int:
    """The full t-SNE request (every optional word present); returns X's
    finite status word (0 unless the flag is set and X is not finite).
    `loop_out`: 0, or one int64 that receives the gradient loop's
    nanoseconds (`fit_loop_`). `history` (lane w530-t11, store_history): 0,
    or the member state's core FitHistory (address 5: the KL every
    TS_ITER_CHECK steps). `exact`, `patience`, `min_grad_norm` (lane w849):
    scikit-learn's method='exact', n_iter_without_progress and min_grad_norm
    (x_ann/mani_tsne_run.mojo TsneRules); `ran_out`: 0, or one int64 that
    receives the steps run. The lists' lengths and slots are the ANN_TSNE_*
    counts the admission reads (lane w611)."""
    var addresses = List[Int](length=ANN_TSNE_ADDRESSES, fill=0)
    addresses[ANN_TSNE_A_X] = x
    addresses[ANN_TSNE_A_Y0] = y0
    addresses[ANN_TSNE_A_Y_OUT] = y_out
    addresses[ANN_TSNE_A_KL_OUT] = kl_out
    addresses[ANN_TSNE_A_LOOP_NS] = loop_out
    addresses[ANN_TSNE_A_HISTORY] = history
    addresses[ANN_TSNE_A_RAN] = ran_out
    var ints: List[Int] = [n, d, max_iter, exploration, mode, seed_low, seed_high, n_components, finite_flag,
                           Int(exact), patience]
    for k in range(len(asked)):  # small-loop(another metric's words: lane w1050)
        ints.append(asked[k])
    var floats: List[Float64] = [perplexity, early_exaggeration, learning_rate, post_factor, min_grad_norm]
    return native_descriptor_call(entry, ANN_OP_TSNE_FIT, addresses, ints, floats)


def ann_build_call(entry: NativeDescriptorCall, operation: Int, addresses: List[Int],
                   words: List[Int]) raises -> Int:
    """One of the fit operations that take the export's address and
    parameter lists (ANN_OP_IVF_PQ_BUILD, ANN_OP_IVF_PQ_BUILD_RESIDENT,
    ANN_OP_IVF_SQ_BUILD, ANN_OP_IVF_RABITQ_BUILD, ANN_OP_CAGRA_BUILD), called
    with the GIL released. Returns n; ANN_OP_IVF_PQ_BUILD_RESIDENT returns
    its ticket (0: the image keeps no resident fit and built nothing)."""
    if (operation != ANN_OP_IVF_PQ_BUILD and operation != ANN_OP_IVF_PQ_BUILD_RESIDENT
            and operation != ANN_OP_IVF_SQ_BUILD and operation != ANN_OP_IVF_RABITQ_BUILD
            and operation != ANN_OP_CAGRA_BUILD):
        raise Error("ann ops: " + String(operation) + " is not a build")
    var floats = List[Float64]()
    return native_descriptor_call(entry, operation, addresses, words, floats)


def ann_pq_register_built_call(entry: NativeDescriptorCall, ticket: Int) raises -> Int:
    """The resident handle of the IVF-PQ index parked under `ticket` by
    ANN_OP_IVF_PQ_BUILD_RESIDENT. GIL held (the resident registry)."""
    var addresses = List[Int]()
    var ints: List[Int] = [ticket]
    var floats = List[Float64]()
    return native_descriptor_call(entry, ANN_OP_IVF_PQ_REGISTER_BUILT, addresses, ints, floats)


def ann_function_call(entry: NativeDescriptorCall, operation: Int, addresses: List[Int],
                      words: List[Int]) raises -> Int:
    """One of the public functions' operations (ANN_OP_REFINE, ANN_OP_KNN_GRAPH) with the export's address and
    parameter lists, called with the GIL released by the caller (lane typed-core-L8 wave 5). Returns what the
    export returned: m (refine) or the method run (knn_graph)."""
    if operation != ANN_OP_REFINE and operation != ANN_OP_KNN_GRAPH:
        raise Error("ann ops: " + String(operation) + " is not a public function operation")
    var floats = List[Float64]()
    return native_descriptor_call(entry, operation, addresses, words, floats)
