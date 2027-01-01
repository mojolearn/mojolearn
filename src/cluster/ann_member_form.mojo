# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER FORM OF THE INDEX KINDS (lane M-NBR, pass 3; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.1 "IVFIndex", 5.1
"NEIGHBORS (11) new kinds"): the fitted state, fit, search, extend and fitted-array exports of `IVFIndex` and of the
four ANN indexes (`IVFPQIndex`, `IVFSQIndex`, `IVFRaBitQIndex`, `CagraIndex`) as kinds of the neighbors member
(core/neighbors_member.mojo, kinds 6 to 10), for a state made through the C library (the member form: the state OWNS
every fitted array; the Python doors keep theirs in the estimator and are not changed).

ONE BODY: every numerical step is the SAME table call the Python door makes, through the entry the state's route
holds (`route.third`: the IVF-Flat operations table, core/ivf_entry_table.mojo, or the ANN operations table,
core/neighbors_entry_table_ann.mojo; filled by core/member_route_rows_p3nbr.mojo), with the door's words in the
door's order: the builds of cluster/neighbors_ann_fit_run.mojo (bindings/neighbors_ann_native_door.mojo `_pq_fit`,
`_sq_fit`, `_rabitq_fit`, `_cagra_fit`, `_ivf_fit`), the search plan of cluster/neighbors_ann_query_run.mojo
(bindings/neighbors_ann_query_native_door.mojo `neighbors_ann_search`: the resident index on a device column, minted
at the first search; the per-call search with an all-ones filter on the CPU column), the IVF search, export and
extend of core/ivf_entry_table.mojo (bindings/neighbor_query_native_door.mojo `_ivf_search`, `_ivf_extend`). The
refusals are the door's typed checks (x_ann/neighbors_ann_run.mojo, cluster/neighbors_ann_query_run.mojo) in the
door's order. No kernel, word or order changes: the bits are the door's on the same column.

A search `filter` of the four ANN kinds (parity-main G05) is the search method's array block (core/schema/ann.json,
C54), admitted by core/neighbors_member.mojo `_ann_search_flags` and read by `ann_member_search` as the door's mask
(IVFIndex's: `_ivf_search_flags` and `ivf_member_search`, parity-main G07).

THREADS: one state one thread (the C library's THREADS paragraph); the device entries hold the core's device-work
lock around their bodies, which serializes the resident registries the Python doors serialize with the GIL.
Serial by nature here: one table call per operation (each a parallel or device kernel inside); the all-ones filter of
a CPU search is one pass over the indexed rows (the door's `_mask`), made once per fitted index and kept (`AnnFitted.ones`;
lane AUDIT-P3-M-NBR: was per search).
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.seed_u64 import seed_of_word
from ivf.ivf_entry_table import (
    IvfIndexSpans, IvfIndexWords, ivf_build_call, ivf_build_resident_call, ivf_index_prepare_call,
    ivf_index_search_call, ivf_index_release_call, ivf_index_export_call, ivf_extend_call,
)
from x_ann.neighbors_entry_table_ann import (
    ANN_OP_IVF_PQ_SEARCH, ANN_OP_IVF_SQ_SEARCH, ANN_OP_IVF_RABITQ_SEARCH, ANN_OP_CAGRA_SEARCH, ANN_OP_FILTER_TOPK,
    ann_index_prepare_call, ann_index_search_call, ann_index_release_call, ann_index_export_codes_call,
    ann_search_call,
)
from cluster.neighbors_ann_fit_run import (
    AnnPqFitRequest, AnnSqFitRequest, AnnRabitqFitRequest, AnnCagraFitRequest, ANN_NO_TICKET, ann_pq_fit_run,
    ann_pq_fit_resident_run, ann_pq_register_run, ann_sq_fit_run, ann_rabitq_fit_run, ann_cagra_fit_run,
)
from cluster.neighbors_ann_query_run import (
    ANN_SEARCH_PQ, ANN_SEARCH_SQ, ANN_SEARCH_RABITQ, ANN_SEARCH_CAGRA, AnnSearchRequest, ann_search_plan,
    ann_handle_addresses, ann_full_addresses, ann_search_operation, ann_check_search_dims,
    ann_check_query_features, cagra_check_search, ivf_check_search, pq_check_search, ann_mask_fill_ones,
    ann_mask_from_bytes, ann_filter_params,
    ann_search_owner, ann_check_stored_lists,
)
from core.checked_indices import checked_indices
from core.checked_size import checked_mul
from x_ann.neighbors_ann_run import (
    pq_fit_plan, ann_check_n_lists, sq_check_train_per_list, rabitq_code_words, cagra_degrees, cagra_copy_dataset,
    ivf_check_n_lists, ivf_fit_plan,
)

#: The kind of an `AnnFitted`: the ANN search kinds (ANN_SEARCH_PQ .. ANN_SEARCH_CAGRA, 0 .. 3) and the IVF-Flat
#: index; -1 not fitted.
comptime ANN_FITTED_NONE = -1
comptime ANN_FITTED_IVF = 4
#: The exports of a fitted index, as offsets from MEMBER_BLOCK_FAMILY (the schemas' "FAMILY+k"); MEMBER_BLOCK_SCALARS
#: holds the fitted words (ANN_SCALAR_*).
comptime ANN_BLOCK_CENTERS = 0
comptime ANN_BLOCK_OFFSETS = 1
comptime ANN_BLOCK_INDICES = 2
comptime ANN_BLOCK_CODEBOOKS = 3
comptime ANN_BLOCK_CODES = 4
comptime ANN_BLOCK_CANDIDATES = 5
comptime ANN_BLOCK_VMIN = 6
comptime ANN_BLOCK_DELTA = 7
comptime ANN_BLOCK_NORMS = 8
comptime ANN_BLOCK_IPS = 9
comptime ANN_BLOCK_DATASET = 10
comptime ANN_BLOCK_GRAPH = 11
comptime ANN_BLOCK_LIST_DATA = 13
comptime ANN_BLOCK_LABELS = 14
#: IVFIndex: one int64 word, the handle of the index that lies on the device (0: none; the five arrays are the index
#: then). No fitted array and no block of the SAVE walk: the search over several devices reads it, to cut the index where
#: it lies (parallel/parallel_devices_kept.mojo THE IVF PARTS)
comptime ANN_BLOCK_RESIDENT = 15
#: IVFRaBitQIndex: its codes a byte at a time (`_code_bytes`), the same words seen as (n, 4 words) uint8: a whole number of a
#: byte is one that float32 holds, which the derivative rule of a distance reads (x_ann/rules_indexes.mojo). No block of the SAVE walk
comptime ANN_BLOCK_CODE_BYTES = 16
#: SCALARS words (float64): n_rows_, n_lists_, pq_dim_, pq_bits_, pq_len_, seed_, graph_degree_, metric_code_.
comptime ANN_SCALAR_COUNT = 8


struct AnnFitted(Copyable, Movable, Defaultable):
    """The fitted state of one index kind, owned (the member form copies nothing the caller keeps): its dimensions,
    its arrays in the layouts of the door's fitted attributes, the last search's candidate counts and the last
    extend's labels, and the SCALARS words its attributes read."""
    var kind: Int
    var n: Int
    var dim: Int
    var n_lists: Int
    var metric: Int
    var pq_dim: Int
    var pq_bits: Int
    var pq_len: Int
    var seed: Int
    var graph_degree: Int
    # IVF-PQ's resident fit: the codes live in the resident handle only (exported on demand, as `codes_` is)
    var device_codes: Bool
    # IVF-Flat's resident build: the list vectors live in the resident handle only (exported on demand)
    var data_on_device: Bool
    var centers: List[Float32]
    var norms: List[Float32]       # IVF-Flat: the centres' squared norms; RaBitQ: the rows' norms
    var offsets: List[Int32]
    var indices: List[Int32]
    var codebooks: List[Float32]
    var codes: List[Int32]
    var vmin: List[Float32]
    var delta: List[Float32]
    var ips: List[Float32]
    var dataset: List[Float32]     # CagraIndex: the indexed rows; IVF-Flat: the list vectors
    var graph: List[Int32]
    var candidates: List[Int32]
    var candidates_rows: Int       # -1: no search since the fit
    var labels: List[Int32]
    var labels_rows: Int           # -1: no extend since the fit
    var scalars: List[Float64]
    var resident: List[Int64]      # ANN_BLOCK_RESIDENT's one word, written when it is read
    # the CPU column's all-ones search filter of the IVF kinds, n words, made at the first search of this fit
    var ones: List[Int32]

    def __init__(out self):
        self.kind = ANN_FITTED_NONE
        self.n = 0
        self.dim = 0
        self.n_lists = 0
        self.metric = 0
        self.pq_dim = 0
        self.pq_bits = 0
        self.pq_len = 0
        self.seed = 0
        self.graph_degree = 0
        self.device_codes = False
        self.data_on_device = False
        self.centers = List[Float32]()
        self.norms = List[Float32]()
        self.offsets = List[Int32]()
        self.indices = List[Int32]()
        self.codebooks = List[Float32]()
        self.codes = List[Int32]()
        self.vmin = List[Float32]()
        self.delta = List[Float32]()
        self.ips = List[Float32]()
        self.dataset = List[Float32]()
        self.graph = List[Int32]()
        self.candidates = List[Int32]()
        self.candidates_rows = -1
        self.labels = List[Int32]()
        self.labels_rows = -1
        self.scalars = List[Float64](length=ANN_SCALAR_COUNT, fill=0.0)
        self.resident = List[Int64](length=1, fill=Int64(0))
        self.ones = List[Int32]()


@always_inline
def _f32(count: Int) -> List[Float32]:
    return List[Float32](length=max(count, 1), fill=Float32(0.0))


@always_inline
def _i32(count: Int) -> List[Int32]:
    return List[Int32](length=max(count, 1), fill=Int32(0))


def ann_member_owner(kind: Int) -> String:
    """The public class name of a fitted kind (the refusals' owner)."""
    if kind == ANN_FITTED_IVF:
        return String("IVFIndex")
    try:
        return ann_search_owner(kind)
    except:
        return String("an ANN index")


def _scalars(mut f: AnnFitted):
    """The SCALARS words of the fitted attributes (n_rows_, n_lists_, pq_dim_, pq_bits_, pq_len_, seed_,
    graph_degree_, metric_code_), after every fit and extend."""
    f.scalars[0] = Float64(f.n)
    f.scalars[1] = Float64(f.n_lists)
    f.scalars[2] = Float64(f.pq_dim)
    f.scalars[3] = Float64(f.pq_bits)
    f.scalars[4] = Float64(f.pq_len)
    f.scalars[5] = Float64(f.seed)
    f.scalars[6] = Float64(f.graph_degree)
    f.scalars[7] = Float64(f.metric)


# ---------------------------------------------------------------- the four ANN indexes


def ann_member_fit(mut f: AnnFitted, entry: NativeDescriptorCall, on_device: Bool, kind: Int,
                   words: List[Float64], x: Int, n: Int, dim: Int) raises -> Int:
    """`fit(X)` of ANN kind `kind` (ANN_SEARCH_*) over the admitted float32 rows at `x` (n x dim), with the state's
    NEW words (`words`, core/schema/ann.json's layout: [1] n_lists (CAGRA graph_degree), [2] n_probes (CAGRA
    intermediate_graph_degree), [3] n_neighbors, then per kind: IVF-PQ [4] pq_dim, [5] pq_bits, [6] kmeans_n_iters,
    [7] pq_kmeans_n_iters, [8] random_state; IVF-SQ [4] kmeans_n_iters, [5] random_state, [6]
    max_train_points_per_cluster (-1 None); IVF-RaBitQ [4] kmeans_n_iters, [5] random_state; CAGRA [4] itopk_size,
    [5] search_width, [6] max_iterations, [7] n_seeds, [8] random_state, [9] 1 when random_state is given), through
    the ANN table `entry`: the door's fit, its
    checks in its order, the build's arrays into `f` (replaced whole). IVF-PQ on a device column takes the resident
    fit (the codes stay in its handle) when the image keeps one, as the door does. Returns that resident handle, else
    0 (the other kinds' resident index is prepared at the first search)."""
    var owner = ann_member_owner(kind)
    var fitted = AnnFitted()
    fitted.kind = kind
    fitted.n = n
    fitted.dim = dim
    var handle = 0
    if kind == ANN_SEARCH_PQ:
        # [1] n_lists, [4] pq_dim, [5] pq_bits, [6] kmeans_n_iters, [7] pq_kmeans_n_iters, [8] random_state
        var n_lists = Int(words[1])
        var pq_dim = Int(words[4])
        var pq_bits = Int(words[5])
        var plan = pq_fit_plan(n, dim, n_lists, pq_dim, pq_bits)  # pq_dim, pq_bits, n_lists: the door's order
        fitted.centers = _f32(plan.centers)
        fitted.offsets = _i32(plan.offsets)
        fitted.indices = _i32(plan.indices)
        fitted.codebooks = _f32(plan.codebooks)
        var request = AnnPqFitRequest(x, Int(fitted.centers.unsafe_ptr()), Int(fitted.offsets.unsafe_ptr()),
            Int(fitted.indices.unsafe_ptr()), Int(fitted.codebooks.unsafe_ptr()), 0, n, dim, n_lists,
            Int(words[6]), seed_of_word(words[8]), pq_dim, pq_bits, Int(words[7]))
        if on_device:
            var ticket = ann_pq_fit_resident_run(entry, request)
            if ticket != ANN_NO_TICKET:
                handle = ann_pq_register_run(entry, ticket)
                fitted.device_codes = True
        if not fitted.device_codes:
            fitted.codes = _i32(plan.codes)
            request.codes = Int(fitted.codes.unsafe_ptr())
            ann_pq_fit_run(entry, request)
        fitted.n_lists = n_lists
        fitted.pq_dim = pq_dim
        fitted.pq_bits = pq_bits
        fitted.pq_len = plan.pq_len
    elif kind == ANN_SEARCH_SQ:
        # [1] n_lists, [4] kmeans_n_iters, [5] random_state, [6] max_train_points_per_cluster (-1: None)
        var n_lists = Int(words[1])
        ann_check_n_lists(owner, n, n_lists)
        var train = 0  # the image's default training rows
        if words[6] >= 0.0:
            train = Int(words[6])
            sq_check_train_per_list(train)
        fitted.centers = _f32(n_lists * dim)
        fitted.offsets = _i32(n_lists + 1)
        fitted.indices = _i32(n)
        fitted.vmin = _f32(dim)
        fitted.delta = _f32(dim)
        fitted.codes = _i32(n * dim)
        ann_sq_fit_run(entry, AnnSqFitRequest(x, Int(fitted.centers.unsafe_ptr()), Int(fitted.offsets.unsafe_ptr()),
            Int(fitted.indices.unsafe_ptr()), Int(fitted.vmin.unsafe_ptr()), Int(fitted.delta.unsafe_ptr()),
            Int(fitted.codes.unsafe_ptr()), n, dim, n_lists, Int(words[4]), seed_of_word(words[5]), train))
        fitted.n_lists = n_lists
    elif kind == ANN_SEARCH_RABITQ:
        # [1] n_lists, [4] kmeans_n_iters, [5] random_state
        var n_lists = Int(words[1])
        ann_check_n_lists(owner, n, n_lists)
        var code_words = rabitq_code_words(dim)
        fitted.centers = _f32(n_lists * dim)
        fitted.offsets = _i32(n_lists + 1)
        fitted.indices = _i32(n)
        fitted.codes = _i32(n * code_words)
        fitted.norms = _f32(n)
        fitted.ips = _f32(n)
        ann_rabitq_fit_run(entry, AnnRabitqFitRequest(x, Int(fitted.centers.unsafe_ptr()),
            Int(fitted.offsets.unsafe_ptr()), Int(fitted.indices.unsafe_ptr()), Int(fitted.codes.unsafe_ptr()),
            Int(fitted.norms.unsafe_ptr()), Int(fitted.ips.unsafe_ptr()), n, dim, n_lists, Int(words[4]),
            seed_of_word(words[5])))
        fitted.n_lists = n_lists
        fitted.seed = seed_of_word(words[5])
    elif kind == ANN_SEARCH_CAGRA:
        # [1] graph_degree, [2] intermediate_graph_degree
        var degrees = cagra_degrees(n, Int(words[2]), Int(words[1]))
        var kdeg = degrees[0]
        var deg = degrees[1]
        fitted.graph = _i32(n * deg)
        ann_cagra_fit_run(entry, AnnCagraFitRequest(x, Int(fitted.graph.unsafe_ptr()), n, dim, kdeg, deg))
        _cagra_graph_check(fitted)  # (w463a) once per build, as each search did before
        # the index keeps X: an owned snapshot, never the caller's buffer (the door's rule)
        fitted.dataset = _f32(n * dim)
        cagra_copy_dataset(Int(fitted.dataset.unsafe_ptr()), x, n * dim)
        fitted.graph_degree = deg
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown ANN index kind " + String(kind))
    _scalars(fitted)
    f = fitted^
    return handle


def _stored(f: AnnFitted) -> List[Int]:
    """The fitted arrays' addresses in the search plan's schema order (cluster/neighbors_ann_query_run.mojo
    `ann_search_plan`): CAGRA dataset, graph; the IVF kinds centers, offsets, indices, then IVF-PQ's codebooks and
    (host codes only) codes, IVF-SQ's vmin, delta, codes, IVF-RaBitQ's codes, norms, ip factors."""
    var stored = List[Int](capacity=6)
    if f.kind == ANN_SEARCH_CAGRA:
        stored.append(Int(f.dataset.unsafe_ptr()))
        stored.append(Int(f.graph.unsafe_ptr()))
        return stored^
    stored.append(Int(f.centers.unsafe_ptr()))
    stored.append(Int(f.offsets.unsafe_ptr()))
    stored.append(Int(f.indices.unsafe_ptr()))
    if f.kind == ANN_SEARCH_PQ:
        stored.append(Int(f.codebooks.unsafe_ptr()))
        if not f.device_codes:
            stored.append(Int(f.codes.unsafe_ptr()))
    elif f.kind == ANN_SEARCH_SQ:
        stored.append(Int(f.vmin.unsafe_ptr()))
        stored.append(Int(f.delta.unsafe_ptr()))
        stored.append(Int(f.codes.unsafe_ptr()))
    else:
        stored.append(Int(f.codes.unsafe_ptr()))
        stored.append(Int(f.norms.unsafe_ptr()))
        stored.append(Int(f.ips.unsafe_ptr()))
    return stored^


def ann_cagra_seed(value: Float64, given: Bool) raises -> Int:
    """CagraIndex's search seed word (bindings/neighbors_ann_query_native_door.mojo `_cagra_seed` with
    cluster/neighbors_ann_query_run.mojo `cagra_seed_word`): 0 for None; a negative random_state refused in its words;
    else r mod (2^31 - 2) + 1 (the same int31 fold of the exact integer, for an int the float64 word holds exactly)."""
    if not given:
        return 0
    var r = seed_of_word(value)  # the seed's int64 bits (ann.json pack word_bits; parity-wiring, seeds W9)
    if r < 0:
        raise Error("ValueError: mojolearn CagraIndex: random_state must be None or >= 0")
    return r % 2147483646 + 1


def ann_member_search(mut f: AnnFitted, entry: NativeDescriptorCall, on_device: Bool, mut handle: Int,
                      words: List[Float64], queries: Int, m: Int, query_features: Int, distances: Int,
                      ids: Int, flags: Int) raises:
    """`search(queries, filter=None)` of a fitted ANN kind: the door's checks in its order (the dimensions and
    n_neighbors, the queries' width, then CAGRA's search words or the IVF kinds' n_lists / n_probes and IVF-PQ's
    fitted words), the door's search plan, then ONE table call: on a device column the state's resident index
    (`handle`, prepared from the fitted arrays at the first search; IVF-PQ's resident fit made it already), else the
    per-call search with the all-ones filter. `distances` float32 and `ids` int32, m x n_neighbors each; the IVF
    kinds' candidate counts are kept for `n_candidates_`. The queries were admitted finite by the caller (no status
    word). `flags`, the search's `filter` (parity-main G05; origin/main bindings/neighbors_ann_query_native_door.mojo `_mask` and
    `neighbors_ann_search` :423-498): 0 for none, else the address of the caller's n_rows_ one-byte flags, admitted
    by the caller (rank 1, n_rows_ long, bool); the door's int32 mask is made once per filtered search; the IVF kinds
    scan it inside the search, CAGRA searches itopk candidates and keeps the first n_neighbors allowed ones
    (ANN_OP_FILTER_TOPK), as the door did. A search without a filter does exactly what it did before."""
    var owner = ann_member_owner(f.kind)
    if f.kind == ANN_FITTED_NONE:
        raise Error("ValueError: mojolearn " + owner + ": call fit before search")
    var cagra = f.kind == ANN_SEARCH_CAGRA
    var k = Int(words[3])  # n_neighbors: word [3] of every ANN kind
    ann_check_search_dims(f.n, f.dim, k)
    ann_check_query_features(owner, query_features, f.dim)
    var given = flags != 0
    var request = AnnSearchRequest(f.kind, f.n, f.dim, k, m, 0, cagra and given, f.device_codes, 0, 0, 0, 0, 0, 0,
                                   0, 0, 0, 0, 0)
    if cagra:
        # [4] itopk_size, [5] search_width, [6] max_iterations, [7] n_seeds, [8] random_state, [9] it is given
        request.graph_degree = f.graph_degree
        request.itopk = Int(words[4])
        request.width = Int(words[5])
        request.iterations = Int(words[6])
        request.seeds = Int(words[7])
        cagra_check_search(request.graph_degree, request.itopk, request.width, request.iterations, request.seeds)
        request.seed = ann_cagra_seed(words[8], words[9] != 0.0)
    else:
        request.n_lists = f.n_lists
        request.probes = Int(words[2])  # n_probes: word [2] of every IVF kind
        ivf_check_search(f.n, request.n_lists, request.probes)
        if f.kind == ANN_SEARCH_PQ:
            request.pq_dim = f.pq_dim
            request.pq_bits = f.pq_bits
            request.pq_len = f.pq_len
            pq_check_search(f.dim, request.pq_dim, request.pq_bits, request.pq_len)
        elif f.kind == ANN_SEARCH_RABITQ:
            request.seed = f.seed
    var plan = ann_search_plan(request)
    var candidates = _i32(m)
    var stored = _stored(f)
    # the caller's filter as the door's int32 mask (one pass over the indexed rows, once per filtered search; an
    # unfiltered search makes nothing here)
    var mask = List[Int32]()
    if given:
        mask = _i32(f.n)
        ann_mask_from_bytes(Int(mask.unsafe_ptr()), flags, f.n, 1)
    # CAGRA with a filter searches plan.selected (itopk) candidates into its own buffers, then keeps the first
    # n_neighbors allowed ones in the caller's outputs (the door's filtered_distances / filtered_indices)
    var found_d = distances
    var found_i = ids
    var wide_d = List[Float32]()
    var wide_i = List[Int32]()
    if request.filtered:
        wide_d = _f32(m * plan.selected)
        wide_i = _i32(m * plan.selected)
        found_d = Int(wide_d.unsafe_ptr())
        found_i = Int(wide_i.unsafe_ptr())
    if on_device:
        if handle == 0:
            if f.device_codes:
                raise Error("RuntimeError: mojolearn IVFPQIndex: the resident index was released before its codes "
                    + "were read")
            handle = ann_index_prepare_call(entry, f.kind, stored, plan.prepare_params)
        var addresses = ann_handle_addresses(f.kind, queries, found_d, found_i, Int(candidates.unsafe_ptr()),
                                             Int(mask.unsafe_ptr()) if given else 0, given)
        _ = ann_index_search_call(entry, handle, addresses, plan.search_params)
    elif given and not cagra:
        # the IVF kinds' per-call search reads the caller's mask in place of the all-ones one
        var addresses = ann_full_addresses(f.kind, stored, Int(mask.unsafe_ptr()), queries, found_d, found_i,
                                           Int(candidates.unsafe_ptr()))
        var operation = ann_search_operation(f.kind, ANN_OP_IVF_PQ_SEARCH, ANN_OP_IVF_SQ_SEARCH,
                                             ANN_OP_IVF_RABITQ_SEARCH, ANN_OP_CAGRA_SEARCH)
        _ = ann_search_call(entry, operation, addresses, plan.full_params)
    else:
        var mask_address = 0
        if not cagra:
            # the all-ones filter, made ONCE per fitted index (lane AUDIT-P3-M-NBR: was a fresh n-word list filled
            # per search; the fitted rows do not change between searches, a refit replaces `f` whole)
            if len(f.ones) != max(f.n, 1):
                f.ones = _i32(f.n)
                ann_mask_fill_ones(Int(f.ones.unsafe_ptr()), f.n)
            mask_address = Int(f.ones.unsafe_ptr())
        var addresses = ann_full_addresses(f.kind, stored, mask_address, queries, found_d, found_i,
                                           Int(candidates.unsafe_ptr()))
        var operation = ann_search_operation(f.kind, ANN_OP_IVF_PQ_SEARCH, ANN_OP_IVF_SQ_SEARCH,
                                             ANN_OP_IVF_RABITQ_SEARCH, ANN_OP_CAGRA_SEARCH)
        _ = ann_search_call(entry, operation, addresses, plan.full_params)
        _ = len(f.ones)  # read by the search through its address
    if request.filtered:
        # the door's ANN_OP_FILTER_TOPK: [candidate distances, candidate ids, mask, distances out, ids out]
        var filter_addresses: List[Int] = [found_d, found_i, Int(mask.unsafe_ptr()), distances, ids]
        _ = ann_search_call(entry, ANN_OP_FILTER_TOPK, filter_addresses, ann_filter_params(m, f.n, plan.selected, k))
    _ = len(mask)  # read by the searches through its address
    _ = len(wide_d)
    _ = len(wide_i)
    _ = len(stored)
    if not cagra:
        f.candidates = candidates^
        f.candidates_rows = m


def ann_member_codes(mut f: AnnFitted, entry: NativeDescriptorCall, handle: Int) raises:
    """IVF-PQ's `codes_` of a resident fit, exported from the handle once (bindings/neighbors_ann_query_native_door.mojo
    `_export_codes`): the state keeps them and its handle (every later search uses the handle)."""
    if not f.device_codes:
        return
    if handle == 0:
        raise Error("RuntimeError: mojolearn IVFPQIndex: the resident index was released before its codes were read")
    var codes = _i32(f.n * f.pq_dim)
    ann_index_export_codes_call(entry, handle, Int(codes.unsafe_ptr()), f.n * f.pq_dim)
    f.codes = codes^
    f.device_codes = False


# ---------------------------------------------------------------- IVFIndex (IVF-Flat)


def ivf_member_fit(mut f: AnnFitted, entry: NativeDescriptorCall, on_device: Bool, words: List[Float64], x: Int,
                   n: Int, dim: Int) raises -> Int:
    """`IVFIndex.fit(X)` (bindings/neighbors_ann_native_door.mojo `_ivf_fit`): fit option words [2] n_lists, [3] the
    metric code, [4] kmeans_n_iters, [5] random_state; `ivf_check_n_lists`; then the image's build: on a device column
    the resident build (the list vectors stay in its handle, returned), else the build that writes all five arrays
    (0)."""
    var n_lists = Int(words[2])
    ivf_check_n_lists(n_lists)
    var plan = ivf_fit_plan(n, dim, n_lists)
    var fitted = AnnFitted()
    fitted.kind = ANN_FITTED_IVF
    fitted.n = n
    fitted.dim = dim
    fitted.n_lists = n_lists
    fitted.metric = Int(words[3])
    fitted.centers = _f32(plan.centers)
    fitted.norms = _f32(plan.norms)
    fitted.offsets = _i32(plan.offsets)
    fitted.indices = _i32(plan.indices)
    var handle = 0
    if on_device:
        handle = ivf_build_resident_call(entry, x, IvfIndexSpans(Int(fitted.centers.unsafe_ptr()),
            Int(fitted.norms.unsafe_ptr()), Int(fitted.offsets.unsafe_ptr()), Int(fitted.indices.unsafe_ptr()), 0),
            n, dim, n_lists, Int(words[4]), fitted.metric, Int(words[5]))
        fitted.data_on_device = True
    else:
        fitted.dataset = _f32(plan.data)
        ivf_build_call(entry, x, _ivf_spans(fitted), n, dim, n_lists, Int(words[4]), fitted.metric, Int(words[5]))
    _scalars(fitted)
    f = fitted^
    return handle


@always_inline
def _ivf_spans(f: AnnFitted) -> IvfIndexSpans:
    return IvfIndexSpans(Int(f.centers.unsafe_ptr()), Int(f.norms.unsafe_ptr()), Int(f.offsets.unsafe_ptr()),
                         Int(f.indices.unsafe_ptr()), Int(f.dataset.unsafe_ptr()))


def ivf_member_search(mut f: AnnFitted, entry: NativeDescriptorCall, mut handle: Int, k: Int, n_probes: Int,
                      queries: Int, m: Int, query_features: Int, distances: Int, ids: Int, flags: Int) raises:
    """`IVFIndex.search(queries, filter)` (bindings/neighbor_query_native_door.mojo `_ivf_search`): fitted, the
    queries' width in the door's words, n_neighbors positive, then the state's resident index (prepared from the five
    arrays at the first search after a host build or an extend; the resident build made it already) and its search:
    `distances` float32, `ids` int32 (m x k), the candidate counts kept for `n_candidates_`. `flags` (parity-main
    G07): 0 for no filter, else the caller's n one-byte flags (admitted by core/neighbors_member.mojo
    `_ivf_search_flags`), widened once per filtered search into the door's int32 keep mask (`_ivf_filter`'s
    `_i32_vector`), which the search reads as its sample filter."""
    if f.kind != ANN_FITTED_IVF:
        raise Error("ValueError: call fit or load before search")
    if query_features != f.dim:
        raise Error("ValueError: mojolearn IVFIndex: queries have " + String(query_features)
            + " features, the index has " + String(f.dim))
    if k < 1:
        raise Error("ValueError: n_neighbors must be positive")
    var index = IvfIndexWords(f.n, f.dim, f.n_lists, f.metric)
    if handle == 0:
        handle = ivf_index_prepare_call(entry, _ivf_spans(f), index)
    var candidates = _i32(m)
    var keep = List[Int32]()
    var keep_address = 0
    if flags != 0:
        keep = _i32(f.n)
        ann_mask_from_bytes(Int(keep.unsafe_ptr()), flags, f.n, 1)
        keep_address = Int(keep.unsafe_ptr())
    ivf_index_search_call(entry, handle, queries, distances, ids, Int(candidates.unsafe_ptr()), keep_address, index,
                          m, k, n_probes)
    _ = len(keep)  # read through keep_address above: named again past the search
    f.candidates = candidates^
    f.candidates_rows = m


def ivf_member_list_data(mut f: AnnFitted, entry: NativeDescriptorCall, handle: Int) raises:
    """`list_data_` of a resident build, exported from the handle once (the door's `ivf_held_materialize`); the
    state keeps them and its handle."""
    if not f.data_on_device:
        return
    if handle == 0:
        raise Error("RuntimeError: resident IVF index was released before its list data was read")
    var data = _f32(f.n * f.dim)
    ivf_index_export_call(entry, handle, Int(data.unsafe_ptr()), f.n * f.dim)
    f.dataset = data^
    f.data_on_device = False


def ivf_member_extend(mut f: AnnFitted, entry: NativeDescriptorCall, mut handle: Int, x: Int, m: Int,
                      x_features: Int) raises:
    """`IVFIndex.extend(X)` (bindings/neighbor_query_native_door.mojo `_ivf_extend`): fitted, X's width, the list
    vectors on the host (exported once from a resident build), the image's extend (each new row joins its nearest
    list; the centres do not move), then the extended arrays replace the state's and its resident index is released
    (the next search prepares the extended arrays once, as the door's). `extend_labels_` keeps each new row's list."""
    if f.kind != ANN_FITTED_IVF:
        raise Error("ValueError: mojolearn IVFIndex: call fit (or load) before extend")
    if x_features != f.dim:
        raise Error("ValueError: mojolearn IVFIndex: X has " + String(x_features) + " features, the index has "
            + String(f.dim))
    ivf_member_list_data(f, entry, handle)
    var total = f.n + m
    var offsets = _i32(f.n_lists + 1)
    var indices = _i32(total)
    var data = _f32(total * f.dim)
    var labels = _i32(m)
    ivf_extend_call(entry, _ivf_spans(f), x, Int(offsets.unsafe_ptr()), Int(indices.unsafe_ptr()),
                    Int(data.unsafe_ptr()), Int(labels.unsafe_ptr()), IvfIndexWords(f.n, f.dim, f.n_lists, f.metric),
                    m)
    if handle != 0:
        var old = handle
        handle = 0
        try:
            ivf_index_release_call(entry, old)
        except:
            pass  # quiet, as the door's release of a handle the image already dropped
    f.offsets = offsets^
    f.indices = indices^
    f.dataset = data^
    f.labels = labels^
    f.labels_rows = m
    f.n = total
    f.candidates = List[Int32]()
    f.candidates_rows = -1
    _scalars(f)


# ---------------------------------------------------------------- exports


def ann_member_export(mut f: AnnFitted, entry: NativeDescriptorCall, handle: Int, offset: Int) raises -> MemberMatrix:
    """A view of fitted block MEMBER_BLOCK_FAMILY + `offset` (ANN_BLOCK_*), or of SCALARS (`offset` -1), owned by the
    state until its next fit, extend or free. The device-only arrays (IVF-PQ's codes, IVF-Flat's list vectors) are
    exported from the handle once, on first read, as the doors make them. A block the kind does not hold, or one
    read before its operation ran, is refused in words."""
    var owner = ann_member_owner(f.kind)
    if f.kind == ANN_FITTED_NONE:
        raise Error("NotFittedError: mojolearn " + owner + ": call fit before reading its fitted arrays")
    if offset < 0:
        return MemberMatrix(Int(f.scalars.unsafe_ptr()), 1, ANN_SCALAR_COUNT, MEMBER_F64)
    var ivf = f.kind == ANN_FITTED_IVF
    var cagra = f.kind == ANN_SEARCH_CAGRA
    if offset == ANN_BLOCK_CANDIDATES and not cagra:
        if f.candidates_rows < 0:
            raise Error("AttributeError: '" + owner + "' object has no attribute 'n_candidates_'")
        return MemberMatrix(Int(f.candidates.unsafe_ptr()), 1, f.candidates_rows, MEMBER_I32)
    if offset == ANN_BLOCK_LABELS and ivf:
        if f.labels_rows < 0:
            raise Error("AttributeError: 'IVFIndex' object has no attribute 'extend_labels_'")
        return MemberMatrix(Int(f.labels.unsafe_ptr()), 1, f.labels_rows, MEMBER_I32)
    if not cagra:
        if offset == ANN_BLOCK_CENTERS:
            return MemberMatrix(Int(f.centers.unsafe_ptr()), f.n_lists, f.dim)
        if offset == ANN_BLOCK_OFFSETS:
            return MemberMatrix(Int(f.offsets.unsafe_ptr()), 1, f.n_lists + 1, MEMBER_I32)
        if offset == ANN_BLOCK_INDICES:
            return MemberMatrix(Int(f.indices.unsafe_ptr()), 1, f.n, MEMBER_I32)
    if ivf:
        if offset == ANN_BLOCK_NORMS:
            return MemberMatrix(Int(f.norms.unsafe_ptr()), 1, f.n_lists)
        if offset == ANN_BLOCK_LIST_DATA:
            ivf_member_list_data(f, entry, handle)
            return MemberMatrix(Int(f.dataset.unsafe_ptr()), f.n, f.dim)
        if offset == ANN_BLOCK_RESIDENT:
            f.resident[0] = Int64(handle)
            return MemberMatrix(Int(f.resident.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif f.kind == ANN_SEARCH_PQ:
        if offset == ANN_BLOCK_CODEBOOKS:
            # (pq_dim, 2^pq_bits, pq_len) row-major, read as its first two axes by its last
            return MemberMatrix(Int(f.codebooks.unsafe_ptr()), f.pq_dim * (1 << f.pq_bits), f.pq_len)
        if offset == ANN_BLOCK_CODES:
            ann_member_codes(f, entry, handle)
            return MemberMatrix(Int(f.codes.unsafe_ptr()), f.n, f.pq_dim, MEMBER_I32)
    elif f.kind == ANN_SEARCH_SQ:
        if offset == ANN_BLOCK_VMIN:
            return MemberMatrix(Int(f.vmin.unsafe_ptr()), 1, f.dim)
        if offset == ANN_BLOCK_DELTA:
            return MemberMatrix(Int(f.delta.unsafe_ptr()), 1, f.dim)
        if offset == ANN_BLOCK_CODES:
            return MemberMatrix(Int(f.codes.unsafe_ptr()), f.n, f.dim, MEMBER_I32)
    elif f.kind == ANN_SEARCH_RABITQ:
        if offset == ANN_BLOCK_CODES:
            return MemberMatrix(Int(f.codes.unsafe_ptr()), f.n, rabitq_code_words(f.dim), MEMBER_I32)
        if offset == ANN_BLOCK_CODE_BYTES:
            return MemberMatrix(Int(f.codes.unsafe_ptr()), f.n, 4 * rabitq_code_words(f.dim), MEMBER_U8)
        if offset == ANN_BLOCK_NORMS:
            return MemberMatrix(Int(f.norms.unsafe_ptr()), 1, f.n)
        if offset == ANN_BLOCK_IPS:
            return MemberMatrix(Int(f.ips.unsafe_ptr()), 1, f.n)
    else:
        if offset == ANN_BLOCK_DATASET:
            return MemberMatrix(Int(f.dataset.unsafe_ptr()), f.n, f.dim)
        if offset == ANN_BLOCK_GRAPH:
            return MemberMatrix(Int(f.graph.unsafe_ptr()), f.n, f.graph_degree, MEMBER_I32)
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + owner + " holds no block FAMILY+" + String(offset))


# ---------------------------------------------------------------- the SAVE walk and its RESTORE (lane SFIX-RESTORE)
#
# The Python package pickles and saves every index (bindings/mojolearn/_ann_ivf_pq.py `__getstate__`, the shared
# native save of _AnnSaved; IVFIndex likewise): its fitted arrays. The member form answered them by name only, so the
# C library's SAVE walk (mojolearn_member_export by index) was refused ("has no fitted block 0") and no adapter could
# save, pickle or clone a fitted index. The walk is the kind's fitted arrays in the order below, SCALARS first; the
# RESTORE takes them in any order and completes at MEMBER_IMPORT_DONE (the device-only arrays, IVF-PQ's codes and
# IVF-Flat's list vectors, are exported from the handle on first read, so the walk always carries host words; the
# restored state prepares its resident index at its first search, as after a host build).


def ann_member_walk(kind: Int) -> List[Int]:
    """The SAVE walk of a fitted `kind` (ANN_SEARCH_* or ANN_FITTED_IVF): its block offsets from MEMBER_BLOCK_FAMILY
    (ANN_BLOCK_*), -1 for SCALARS (index 0). Once per export."""
    var walk: List[Int] = [-1]
    if kind == ANN_SEARCH_CAGRA:
        walk.append(ANN_BLOCK_DATASET)
        walk.append(ANN_BLOCK_GRAPH)
        return walk^
    walk.append(ANN_BLOCK_CENTERS)
    walk.append(ANN_BLOCK_OFFSETS)
    walk.append(ANN_BLOCK_INDICES)
    if kind == ANN_FITTED_IVF:
        walk.append(ANN_BLOCK_NORMS)
        walk.append(ANN_BLOCK_LIST_DATA)
    elif kind == ANN_SEARCH_PQ:
        walk.append(ANN_BLOCK_CODEBOOKS)
        walk.append(ANN_BLOCK_CODES)
    elif kind == ANN_SEARCH_SQ:
        walk.append(ANN_BLOCK_VMIN)
        walk.append(ANN_BLOCK_DELTA)
        walk.append(ANN_BLOCK_CODES)
    else:
        walk.append(ANN_BLOCK_CODES)
        walk.append(ANN_BLOCK_NORMS)
        walk.append(ANN_BLOCK_IPS)
    return walk^


def _take_words_f32(x: MemberMatrix, owner: String, offset: Int) raises -> List[Float32]:
    var count = x.rows * x.cols
    if count > 0 and not x.dense_host(MEMBER_F32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + owner + " block FAMILY+" + String(offset) + " is dense host float32 words")
    var words = List[Float32](length=count, fill=Float32(0.0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x.data),
                      count=count)
    return words^


def _take_words_i32(x: MemberMatrix, owner: String, offset: Int) raises -> List[Int32]:
    var count = x.rows * x.cols
    if count > 0 and not x.dense_host(MEMBER_I32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + owner + " block FAMILY+" + String(offset) + " is dense host int32 words")
    var words = List[Int32](length=count, fill=Int32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=x.data),
                      count=count)
    return words^


def _cagra_graph_check(f: AnnFitted) raises:
    """SAFE INPUT (w463a, rule 4): every CAGRA search (host walk, device kernel, resident index) reads dataset rows at
    the graph's ids with no bound. The ids are proven in [0, n) ONCE, where a graph enters a state: after its build
    and at the completing import, in parallel over the host's cores (core/checked_indices.mojo). The
    per-search proofs this replaces (a serial host walk over n x graph_degree ids on every host search, a device
    pass on every device search and at every resident prepare) are gone."""
    checked_indices[DType.int32](MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(f.graph.unsafe_ptr())),
                                 len(f.graph), 0, f.n, "a CAGRA index's graph")
    _ = len(f.graph)  # read through its address above


def ann_member_set_candidates(mut f: AnnFitted, x: MemberMatrix) raises:
    """`n_candidates_` of a search the index's own call did not run (audit w540-p4a): IVFIndex(devices=)'s search over
    the index's parts on the devices (parallel/parallel_devices_kept.mojo `devices_ivf_search`) merges every part's
    candidate counts per query and hands them here, so `n_candidates_` is the last search's, as after a search on one
    device (the lane left the previous one-device search's counts, or none, in place). The fit is not touched. Once
    per search with devices."""
    if f.kind != ANN_FITTED_IVF:
        raise Error("mojolearn: internal error (please report it): only a fitted IVFIndex takes the candidate counts of a search over devices")
    f.candidates = _take_words_i32(x, String("IVFIndex"), ANN_BLOCK_CANDIDATES)
    f.candidates_rows = x.rows * x.cols


def ann_member_import(mut f: AnnFitted, kind: Int, offset: Int, x: MemberMatrix, done: Bool) raises -> Bool:
    """One block of the SAVE walk of a `kind` index into `f` (`offset` as `ann_member_walk`; -1 SCALARS; -2 a bare
    completion, block 0 with MEMBER_IMPORT_DONE), any order; with `done` the state is checked whole and becomes fitted
    (True). A fitted `f` is replaced at its first block, and stays unfitted until the completion. Refused in words: a
    block the kind does not hold, a wrong dtype, and at completion any array whose size disagrees with the scalars.
    Once per RESTORE block."""
    var owner = ann_member_owner(kind)
    if f.kind != ANN_FITTED_NONE:
        f = AnnFitted()
    var walk = ann_member_walk(kind)
    var known = offset == -2 and done
    for i in range(len(walk)):  # small-loop(the kind's few fitted blocks)
        known = known or walk[i] == offset
    if not known:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + owner + " member imports no fitted block FAMILY+" + String(offset))
    if offset == -1:
        if not x.dense_host(MEMBER_F64) or x.rows * x.cols != ANN_SCALAR_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + owner + " scalars block is " + String(ANN_SCALAR_COUNT)
                + " host float64 words")
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=x.data)
        f.n = Int(s[unsafe_offset=0])
        f.n_lists = Int(s[unsafe_offset=1])
        f.pq_dim = Int(s[unsafe_offset=2])
        f.pq_bits = Int(s[unsafe_offset=3])
        f.pq_len = Int(s[unsafe_offset=4])
        f.seed = Int(s[unsafe_offset=5])
        f.graph_degree = Int(s[unsafe_offset=6])
        f.metric = Int(s[unsafe_offset=7])
    elif offset == ANN_BLOCK_CENTERS:
        f.centers = _take_words_f32(x, owner, offset)
        f.dim = x.cols
    elif offset == ANN_BLOCK_OFFSETS:
        f.offsets = _take_words_i32(x, owner, offset)
    elif offset == ANN_BLOCK_INDICES:
        f.indices = _take_words_i32(x, owner, offset)
    elif offset == ANN_BLOCK_NORMS:
        f.norms = _take_words_f32(x, owner, offset)
    elif offset == ANN_BLOCK_LIST_DATA or offset == ANN_BLOCK_DATASET:
        f.dataset = _take_words_f32(x, owner, offset)
        if offset == ANN_BLOCK_DATASET:
            f.dim = x.cols
    elif offset == ANN_BLOCK_CODEBOOKS:
        f.codebooks = _take_words_f32(x, owner, offset)
    elif offset == ANN_BLOCK_CODES:
        f.codes = _take_words_i32(x, owner, offset)
    elif offset == ANN_BLOCK_VMIN:
        f.vmin = _take_words_f32(x, owner, offset)
    elif offset == ANN_BLOCK_DELTA:
        f.delta = _take_words_f32(x, owner, offset)
    elif offset == ANN_BLOCK_IPS:
        f.ips = _take_words_f32(x, owner, offset)
    elif offset == ANN_BLOCK_GRAPH:
        f.graph = _take_words_i32(x, owner, offset)
    if not done:
        return False
    var n = f.n
    var d = f.dim
    var whole = n >= 1 and d >= 1
    # SAFE INPUT (w463): the scalars are the file's words; every product of them is formed with the shared no-wrap
    # helper (a wrapped product could equal a real block length and let n, d or the list count address past it).
    # Once per import; the blocks are real lists, so any refused product is also a size mismatch.
    var what: StaticString = "ANN fitted sizes"
    if whole and kind == ANN_SEARCH_CAGRA:
        whole = (f.graph_degree >= 1 and len(f.dataset) == checked_mul(n, d, what)
                 and len(f.graph) == checked_mul(n, f.graph_degree, what))
    elif whole:
        whole = (f.n_lists >= 1 and len(f.centers) == checked_mul(f.n_lists, d, what)
                 and len(f.offsets) == f.n_lists + 1 and len(f.indices) == n)
        if kind == ANN_FITTED_IVF:
            whole = whole and len(f.norms) == f.n_lists and len(f.dataset) == checked_mul(n, d, what)
        elif kind == ANN_SEARCH_PQ:
            whole = (whole and f.pq_dim >= 1 and f.pq_bits >= 1 and f.pq_bits < 31 and f.pq_len >= 1
                     and len(f.codebooks) == checked_mul(checked_mul(f.pq_dim, 1 << f.pq_bits, what), f.pq_len, what)
                     and len(f.codes) == checked_mul(n, f.pq_dim, what))
        elif kind == ANN_SEARCH_SQ:
            whole = whole and len(f.vmin) == d and len(f.delta) == d and len(f.codes) == checked_mul(n, d, what)
        else:
            whole = (whole and len(f.codes) == checked_mul(n, rabitq_code_words(d), what) and len(f.norms) == n
                     and len(f.ips) == n)
    if not whole:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + owner + " state needs every fitted block of its SAVE walk, of the "
            + "sizes its scalars give")
    if kind == ANN_SEARCH_CAGRA:
        _cagra_graph_check(f)  # (w463a) the graph's row ids, once per import (no search checks them)
    else:
        # SAFE INPUT (w463, rule 4): the IVF kinds' searches walk list_offsets_[l] .. [l + 1], read a row id at each
        # slot (the keep mask and the extend labels are indexed by it) and, for IVF-PQ, a codebook entry by each
        # code word, with no bound. The stored values are proven once here, the ids and codes in parallel
        # (`ann_check_stored_lists`, whose door caller was gone: it had no live caller).
        var pq = kind == ANN_SEARCH_PQ
        ann_check_stored_lists(Int(f.offsets.unsafe_ptr()), f.n_lists, Int(f.indices.unsafe_ptr()), n,
                               Int(f.codes.unsafe_ptr()) if pq else 0, len(f.codes) if pq else 0,
                               (1 << f.pq_bits) if pq else 0)
        _ = len(f.offsets)  # read through their addresses above
        _ = len(f.indices)
        _ = len(f.codes)
    f.kind = kind
    f.device_codes = False
    f.data_on_device = False
    f.candidates = List[Int32]()
    f.candidates_rows = -1
    f.labels = List[Int32]()
    f.labels_rows = -1
    f.ones = List[Int32]()
    _scalars(f)
    return True


def ann_member_release(mut handle: Int, entry: NativeDescriptorCall, ivf: Bool):
    """Release the state's resident index through the entry that minted it (its route's table): quiet, as the
    doors' releases of a handle the image already dropped."""
    if handle == 0:
        return
    var old = handle
    handle = 0
    try:
        if ivf:
            ivf_index_release_call(entry, old)
        else:
            ann_index_release_call(entry, old)
    except:
        pass
