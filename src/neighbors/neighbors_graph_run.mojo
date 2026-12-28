# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PageRank, Louvain, connected_components and SVGP door RUN: typed checks,
the x_neighbors operation requests and the decoding of their info words.

`bindings/neighbors_graph_native_door.mojo` is the UNPACK/PACK side: it reads the
estimator's fields and the inputs, allocates the public arrays, calls these
checks at the point the public method made them (so the refusal order and
wording are unchanged) and hands each request to the bound x_neighbors
binary. A request is the operation name and its address, integer and float
words in the order `_XNeighbors._op` passed them; the float32 rounding of
each float word is decided here. Nothing here imports Python.
"""
from std.memory import bitcast, unsafe_memcpy
from core.sparse_coo_csr_impl import sparse_coo_to_csr_summed, sparse_dense_row_counts, sparse_dense_fill
from neighbors.neighbors_graph_impl import xn_graph_even_rows

#: `_expansion_neighbors._KERNELS["rbf"]` and `_U_IDENTITY`.
comptime XN_KERNEL_RBF = 2
comptime XN_U_IDENTITY = 6
comptime _XN_I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _XN_F32P = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct XnOpRequest(Copyable, Movable):
    """One x_neighbors operation: `xn_<name>(a, p, f)`."""
    var name: String
    var a: List[Int]
    var p: List[Int]
    var f: List[Float64]


def xn_f32_word(value: Float64) -> Float64:
    """`_expansion_neighbors._f32_scalar`: a double rounded once to float32
    (overflow to infinity, as the `array('f')` store rounds)."""
    return Float64(Float32(value))


def xn_i32_word(address: Int, index: Int) -> Int:
    """One int32 word of a C-order int32 buffer."""
    return Int(_XN_I32P(unsafe_from_address=address)[unsafe_offset=index])


def xn_f32_value(address: Int, index: Int) -> Float64:
    """One float32 word of a C-order float32 buffer as a double."""
    return Float64(_XN_F32P(unsafe_from_address=address)[unsafe_offset=index])


def xn_double_words(value: Float64) -> Tuple[Int, Int]:
    """A double's IEEE bits as (high 32-bit word, low 32-bit word), the
    `struct.unpack("<Q", struct.pack("<d", value))[0]` split."""
    var bits = bitcast[DType.uint64](value)
    return (Int(bits >> 32), Int(bits & 0xFFFFFFFF))


def xn_rows_match_check(count: Int, n: Int) raises:
    if count != n:
        raise Error("X and y have different numbers of rows")


# ---------------------------------------------------------------- shared ops


def xn_relabel_request(lab: Int, dst: Int, info: Int, n: Int) -> XnOpRequest:
    return XnOpRequest("p2m_relabel", [lab, dst, info], [n], List[Float64]())


def xn_relabel_decode(info: Int) -> Tuple[Int, Bool]:
    """(count, every label inside [0, n))."""
    return (xn_i32_word(info, 0), xn_i32_word(info, 1) == 0)


def xn_fill_request(u: Int, n: Int) -> XnOpRequest:
    """PageRank.fit's `uniform()`: 1/n in IEEE double (`xn_p2m_fill` rounds
    it once to float32)."""
    return XnOpRequest("p2m_fill", [u], [n], [1.0 / Float64(n)])


def xn_iota_request(lab: Int, n: Int) -> XnOpRequest:
    return XnOpRequest("p2m_iota", [lab], [n], List[Float64]())


# ---------------------------------------------------------------- CSR graph input


def xn_graph_square_check(rows: Int, cols: Int) raises:
    if rows != cols:
        raise Error("the adjacency matrix must be square")


def xn_graph_triples_check(rows: Int, cols: Int) raises:
    if cols != rows:
        raise Error("the sparse adjacency's row and col differ in length")


def xn_graph_weights_check(count: Int, nnz: Int) raises:
    if count != nnz:
        raise Error("the CSR adjacency's data must hold one weight per entry")


struct XnMergedCsr(Movable):
    """`tocsr()`'s merged entries in native scratch sized for the stored
    count; `count` of them remain."""
    var indices: List[Int32]
    var vals: List[Float32]
    var count: Int

    def __init__(out self, nnz: Int, graph: Bool):
        self.indices = List[Int32](length=nnz, fill=0)
        self.vals = List[Float32](length=nnz if graph else 0, fill=0)
        self.count = 0


def xn_graph_merge_triples(n: Int, nnz: Int, rows: Int, cols: Int, vals: Int, indptr: Int,
                           graph: Bool) raises -> XnMergedCsr:
    """The square `n` x `n` matrix's stored triples grouped by row in
    ascending column, repeated (row, col) entries merged with their weights
    summed in stored order (`sparse_coo_to_csr_summed`, parallel); `indptr`
    receives the n + 1 offsets."""
    var merged = XnMergedCsr(nnz, graph)
    var indices_address = Int(merged.indices.unsafe_ptr())
    var vals_address = Int(merged.vals.unsafe_ptr()) if graph else 0
    var m = sparse_coo_to_csr_summed(n, n, nnz, rows, cols, vals if graph else 0, indptr,
                                     indices_address, vals_address)
    merged.count = m
    if m < 0:
        raise Error("the sparse adjacency has an entry outside its shape")
    return merged^


def xn_graph_merged_copy(merged: XnMergedCsr, indices: Int, vals: Int):
    """The remaining entries into their exact-size arrays (`vals` 0: no
    weights)."""
    var m = merged.count
    if m > 0:
        unsafe_memcpy(dest=_XN_I32P(unsafe_from_address=indices),
                      src=_XN_I32P(unsafe_from_address=Int(merged.indices.unsafe_ptr())), count=m)
        if vals != 0:
            unsafe_memcpy(dest=_XN_F32P(unsafe_from_address=vals),
                          src=_XN_F32P(unsafe_from_address=Int(merged.vals.unsafe_ptr())), count=m)


def xn_graph_dense_counts(n: Int, dense: Int, indptr: Int) -> Int:
    """The nonzero count of a square float32 adjacency, `indptr` filled."""
    return sparse_dense_row_counts(n, n, dense, indptr)


def xn_graph_dense_fill(n: Int, dense: Int, indptr: Int, indices: Int, vals: Int, count: Int):
    """The nonzeros row by row in ascending column (`vals` 0: no weights)."""
    if count > 0:
        sparse_dense_fill(n, n, dense, indptr, indices, vals)


def xn_graph_csr_check(indptr_count: Int, n: Int, graph: Bool, indptr: Int, nnz: Int, vals_count: Int) raises:
    """The CSR lists' lengths; `vals_count` -1 when there are no weights."""
    if indptr_count != n + 1:
        if graph:
            raise Error("the CSR adjacency's indptr must hold n + 1 entries")
        raise Error("connected_components: indptr must hold n + 1 entries")
    if graph:
        if xn_i32_word(indptr, n) != nnz:  # argument check: one scalar, the entry count
            raise Error("the CSR adjacency's indices must hold indptr[n] entries")
        if vals_count >= 0 and vals_count != nnz:
            raise Error("the CSR adjacency's data must hold one weight per entry")


# ---------------------------------------------------------------- PageRank


def xn_unit_length_check(count: Int, n: Int, what: String) raises:
    if count != n:
        raise Error(what + " must be n non-negative values, not all zero")


def xn_unit_request(v: Int, dst: Int, info: Int, n: Int) -> XnOpRequest:
    return XnOpRequest("unit_ff", [v, dst, info], [n], List[Float64]())


def xn_unit_check(info: Int, what: String) raises:
    if xn_i32_word(info, 0) != 0 or xn_i32_word(info, 1) != 0:
        raise Error(what + " must be n non-negative values, not all zero")


def xn_unit_missing(what: String) raises:
    raise Error("NotImplementedError: mojolearn PageRank " + what + ": this binary lacks x_neighbors_unit_ff "
                + "(rebuild without -D MOJOLEARN_IDN_XN_UNIT_DEV_OFF)")


def xn_pagerank_threshold(n: Int, tol: Float64) -> Tuple[Int, Int]:
    """`n * float(tol)` as its IEEE double words."""
    return xn_double_words(Float64(n) * tol)


def xn_history_word(var ints: List[Int], history: Int) -> List[Int]:
    """store_history (lane w530-t11b): the FitHistory address as the operation's optional last int when a fit asked
    (x_neighbors/descriptor_words.mojo `xn_min_ints`); 0 sends the old word count. Once per fit."""
    if history != 0:
        ints.append(history)
    return ints^


def xn_pagerank_csr_request(indptr: Int, indices: Int, vals: Int, x: Int, p: Int, dw: Int, info: Int,
                            n: Int, nnz: Int, has_vals: Bool, max_iter: Int, tol: Float64, binary: Bool,
                            x_uniform: Bool, p_uniform: Bool, dw_uniform: Bool,
                            alpha: Float64, history: Int = 0) -> XnOpRequest:
    var thr = xn_pagerank_threshold(n, tol)
    var ints: List[Int] = [n, nnz, 1 if has_vals else 0, max_iter, thr[0], thr[1], 1 if binary else 0,
                           1 if x_uniform else 0, 1 if p_uniform else 0, 1 if dw_uniform else 0]
    return XnOpRequest("pr_csr", [indptr, indices, vals, x, p, dw, info], xn_history_word(ints^, history),
        [xn_f32_word(alpha)])


def xn_pagerank_dense_request(a: Int, x: Int, p: Int, dw: Int, info: Int, n: Int, max_iter: Int,
                              tol: Float64, binary: Bool, alpha: Float64, history: Int = 0) -> XnOpRequest:
    var thr = xn_pagerank_threshold(n, tol)
    var ints: List[Int] = [n, max_iter, thr[0], thr[1], 1 if binary else 0]
    return XnOpRequest("pr_iterate_sparse", [a, x, p, dw, info], xn_history_word(ints^, history),
        [xn_f32_word(alpha)])


def xn_pagerank_decode(info: Int) -> Tuple[Int, Bool]:
    """(iterations, converged)."""
    return (xn_i32_word(info, 0), xn_i32_word(info, 1) != 0)


def xn_pagerank_converged_check(converged: Bool, max_iter_text: String) raises:
    if not converged:
        raise Error("RuntimeError: PageRank: power iteration failed to converge within "
                    + max_iter_text + " iterations")


# ---------------------------------------------------------------- connected components


def xn_cc_csr_request(indptr: Int, indices: Int, lab: Int, info: Int, n: Int, nnz: Int) -> XnOpRequest:
    return XnOpRequest("cc_iterate_csr", [indptr, indices, lab, info], [n, nnz], List[Float64]())


def xn_cc_dense_request(a: Int, lab: Int, info: Int, n: Int) -> XnOpRequest:
    return XnOpRequest("cc_iterate", [a, lab, info], [n], List[Float64]())


def xn_cc_dense_request(a: Int, lab: Int, info: Int, n: Int, scope_block: Int) -> XnOpRequest:
    """With the door's `resident()` scope block (lane gd-resident-2,
    core/scope_store_slot.mojo): the optional last int; 0 outside a scope."""
    if scope_block == 0:
        return xn_cc_dense_request(a, lab, info, n)
    return XnOpRequest("cc_iterate", [a, lab, info], [n, scope_block], List[Float64]())


def xn_cc_csr_components(info: Int) -> Int:
    """The component count the CSR iteration already knows, or -1 when the
    labels still need the relabel pass."""
    var k1 = xn_i32_word(info, 1)
    return k1 - 1 if k1 > 0 else -1


def xn_cc_relabel_check(in_range: Bool) raises:
    if not in_range:
        raise Error("RuntimeError: connected_components: a component label fell outside [0, n)")


# ---------------------------------------------------------------- Louvain


#: The word the community operations take for an ASYMMETRIC adjacency (x_neighbors/graph_par.mojo LD_ASYM_*): refused
#: (no word sent: the operations' word count of before); served with the directed null model (Leiden; Leicht and
#: Newman 2008); served on the symmetrised weights A_ij + A_ji with the undirected null model.
comptime XN_ASYM_REFUSE = 0
comptime XN_ASYM_DIRECTED = 1
comptime XN_ASYM_SYMMETRISED = 2


def xn_asym_word(var ints: List[Int], history: Int, asym: Int) -> List[Int]:
    """The asymmetric-adjacency word as the operation's optional int after store_history's (which then rides even
    when it is 0: no history); XN_ASYM_REFUSE sends what `xn_history_word` sent before. Once per fit."""
    if asym == XN_ASYM_REFUSE:
        return xn_history_word(ints^, history)
    ints.append(history)
    ints.append(asym)
    return ints^


def xn_louvain_csr_request(indptr: Int, indices: Int, vals: Int, labels: Int, info: Int, n: Int, nnz: Int,
                           has_vals: Bool, max_level: Int, resolution: Float64,
                           threshold: Float64, history: Int = 0, asym: Int = XN_ASYM_REFUSE) -> XnOpRequest:
    var ints: List[Int] = [n, nnz, 1 if has_vals else 0, max_level]
    return XnOpRequest("louvain_csr", [indptr, indices, vals, labels, info], xn_asym_word(ints^, history, asym),
        [xn_f32_word(resolution), xn_f32_word(threshold)])


def xn_louvain_request(a: Int, labels: Int, info: Int, n: Int, max_level: Int, resolution: Float64,
                       threshold: Float64, history: Int = 0) -> XnOpRequest:
    var ints: List[Int] = [n, max_level]
    return XnOpRequest("louvain", [a, labels, info], xn_history_word(ints^, history),
        [xn_f32_word(resolution), xn_f32_word(threshold)])


def xn_graph_symmetry_request(a: Int, flags: Int, n: Int) -> XnOpRequest:
    return XnOpRequest("graph_symmetry", [a, flags], [n], List[Float64]())


def xn_louvain_symmetry_check(flags: Int) raises:
    if xn_i32_word(flags, 0) != 0:
        raise Error("Louvain: the adjacency matrix must be symmetric (an undirected graph)")
    if xn_i32_word(flags, 1) == 0:
        raise Error("Louvain: the graph has no edges")


def xn_louvain_device_message(message: String) -> String:
    """`except Exception as e`: a device check's message as a ValueError
    from "Louvain:" on; empty when the message is not one."""
    var at = message.find("Louvain:")
    if at < 0:
        return String("")
    return "ValueError: " + String(message[byte=at:message.byte_length()])


def xn_louvain_relabel_check(in_range: Bool) raises:
    if not in_range:
        raise Error("RuntimeError: Louvain: a community label fell outside [0, n)")


def xn_louvain_decode(info: Int) -> Tuple[Float64, Float64]:
    """(modularity, levels as the float32 word holds them)."""
    return (xn_f32_value(info, 0), xn_f32_value(info, 1))


# ---------------------------------------------------------------- Leiden

#: The quality words of the `leiden` operations (x_neighbors/graph_par.mojo
#: LD_MOD / LD_CPM).
comptime XN_LEIDEN_MODULARITY = 0
comptime XN_LEIDEN_CPM = 1
#: leidenalg's RBERVertexPartition (lane ref-gaps-1; x_neighbors/graph_par.mojo LD_RBER: CPM with the resolution
#: times the graph's density)
comptime XN_LEIDEN_RBER = 2
#: leidenalg's SignificanceVertexPartition and SurpriseVertexPartition (lane ref-gaps-3; x_neighbors/graph_par.mojo
#: LD_SIG / LD_SUR: the binary Kullback-Leibler qualities, no resolution, Significance unweighted)
comptime XN_LEIDEN_SIGNIFICANCE = 3
comptime XN_LEIDEN_SURPRISE = 4


def xn_leiden_quality(name: String) raises -> Int:
    """`objective_function`: "modularity" or "CPM" (any case), or the name of the leidenalg partition type Scanpy's
    `tl.leiden(partition_type=...)` passes (lane sc-cyto-1): "RBConfigurationVertexPartition" (Scanpy's default:
    modularity with a resolution) and "ModularityVertexPartition" (modularity; resolution 1 is leidenalg's),
    "CPMVertexPartition" (CPM), with or without the "VertexPartition" suffix, any case. The names are tested after
    the two older words, so a caller of those does the same compares as before. "RBER" / "RBERVertexPartition"
    (lane ref-gaps-1), "Significance" / "SignificanceVertexPartition" and "Surprise" / "SurpriseVertexPartition"
    (lane ref-gaps-3) come after all of them."""
    var low = name.lower()
    if low == "modularity":
        return XN_LEIDEN_MODULARITY
    if low == "cpm":
        return XN_LEIDEN_CPM
    # lane sc-cyto-1: the leidenalg partition-type names, after the older words
    if low == "rbconfigurationvertexpartition" or low == "rbconfiguration" or low == "modularityvertexpartition":
        return XN_LEIDEN_MODULARITY
    if low == "cpmvertexpartition":
        return XN_LEIDEN_CPM
    # lane ref-gaps-1: RBERVertexPartition (the Erdos-Renyi null model), after every older name
    if low == "rbervertexpartition" or low == "rber":
        return XN_LEIDEN_RBER
    # lane ref-gaps-3: Significance and Surprise, after every older name
    if low == "significancevertexpartition" or low == "significance":
        return XN_LEIDEN_SIGNIFICANCE
    if low == "surprisevertexpartition" or low == "surprise":
        return XN_LEIDEN_SURPRISE
    raise Error("ValueError: objective_function must be 'modularity', 'CPM', 'RBER', 'Significance' or 'Surprise' "
                "(or a leidenalg partition-type name), got '" + name + "'")


#: lane w749b (AGENTS.md part 2 "A name runs what it names"): the schema's code of the NAME
#: "ModularityVertexPartition" (core/schema/graph.json, Leiden's objective_function and PhenoGraph's partition_type).
#: leidenalg's ModularityVertexPartition is modularity with NO resolution_parameter (VertexPartition.py: its
#: constructor takes none), where "RBConfigurationVertexPartition" and this library's 'modularity' are modularity
#: with one. The two names packed one code, so a resolution given under the first ran the second's quality.
#: `xn_leiden_named_quality` gives the quality that runs (XN_LEIDEN_MODULARITY) after refusing a resolution other
#: than 1 under this name; no body ever sees this code.
comptime XN_LEIDEN_MODULARITY_FIXED = 5


def xn_leiden_named_quality(code: Int, resolution_given: Bool, resolution: Float64, resolution_name: String,
                            who: String) raises -> Int:
    """The quality a fit runs for the schema's code of the name (lane w749b; once per fit, one compare for every
    other name): "ModularityVertexPartition" is modularity at resolution 1 and takes no other resolution."""
    if code != XN_LEIDEN_MODULARITY_FIXED:
        return code
    if resolution_given and resolution != 1.0:
        raise Error("ValueError: " + who + ": ModularityVertexPartition has no resolution (leidenalg's takes no "
                    + "resolution_parameter); " + resolution_name + " must be None (or 1), got " + String(resolution)
                    + ". For modularity with a resolution pass 'RBConfigurationVertexPartition' (or 'modularity')")
    return XN_LEIDEN_MODULARITY


def xn_leiden_kl_check(quality: Int, resolution_given: Bool, resolution: Float64, weighted: Bool,
                       resolution_name: String, who: String) raises:
    """Lane ref-gaps-3, once per fit: Significance and Surprise take no resolution (leidenalg's
    SignificanceVertexPartition and SurpriseVertexPartition have no `resolution_parameter`, VertexPartition.py:502
    and :587), so `resolution_name` must be None or 1 (the neutral value, the estimator's default);
    Significance takes no weights (VertexPartition.py:554 "not suitable for weighted graphs";
    python_partition_interface.cpp:211-238 builds its graph without them), so a weighted graph is refused. Every
    other quality returns after two compares."""
    if quality != XN_LEIDEN_SIGNIFICANCE and quality != XN_LEIDEN_SURPRISE:
        return
    var name = String("Significance") if quality == XN_LEIDEN_SIGNIFICANCE else String("Surprise")
    if resolution_given and resolution != 1.0:
        raise Error("ValueError: " + who + ": the " + name + " quality has no resolution; " + resolution_name
                    + " must be None (or 1), got " + String(resolution))
    if quality == XN_LEIDEN_SIGNIFICANCE and weighted:
        raise Error("ValueError: " + who + ": the Significance quality is defined for unweighted graphs "
                    "(leidenalg's SignificanceVertexPartition takes no weights); pass use_weights=False, or an "
                    "(indptr, indices, n) CSR tuple, to cluster every edge at weight 1")


def xn_leiden_iterations_check(n_iterations: Int) raises -> Int:
    """`n_iterations`: a positive count, or negative for "until stable"
    (returned as -1). Zero is refused."""
    if n_iterations == 0:
        raise Error("ValueError: n_iterations must be a positive integer, or negative to run until stable")
    return -1 if n_iterations < 0 else n_iterations


def xn_leiden_csr_request(indptr: Int, indices: Int, vals: Int, labels: Int, info: Int, n: Int, nnz: Int,
                          has_vals: Bool, n_iterations: Int, quality: Int, seed: Int,
                          resolution: Float64, history: Int = 0, asym: Int = XN_ASYM_REFUSE) -> XnOpRequest:
    """The `leiden_csr` operation: n_iterations rides shifted by one (the
    descriptor's words are non-negative), the seed as its low 32 bits.
    `asym`: how an asymmetric adjacency is served (XN_ASYM_*)."""
    var ints: List[Int] = [n, nnz, 1 if has_vals else 0, n_iterations + 1, quality, seed & 0xFFFFFFFF]
    return XnOpRequest("leiden_csr", [indptr, indices, vals, labels, info], xn_asym_word(ints^, history, asym),
        [xn_f32_word(resolution)])


def xn_leiden_request(a: Int, labels: Int, info: Int, n: Int, n_iterations: Int, quality: Int, seed: Int,
                      resolution: Float64, history: Int = 0, asym: Int = XN_ASYM_REFUSE) -> XnOpRequest:
    """`asym` other than XN_ASYM_REFUSE: the caller found the dense adjacency asymmetric (`graph_symmetry`) and
    the operation loads it as a directed graph."""
    var ints: List[Int] = [n, n_iterations + 1, quality, seed & 0xFFFFFFFF]
    return XnOpRequest("leiden", [a, labels, info], xn_asym_word(ints^, history, asym), [xn_f32_word(resolution)])


def xn_leiden_symmetry_check(flags: Int, asym: Int = XN_ASYM_REFUSE) raises -> Bool:
    """The dense adjacency's flags (`graph_symmetry`): no edges is refused; an asymmetric matrix is refused unless
    `asym` serves it. Returns whether the matrix is asymmetric (the word the operation then takes)."""
    var asymmetric = xn_i32_word(flags, 0) != 0
    if asymmetric and asym == XN_ASYM_REFUSE:
        raise Error("Leiden: the adjacency matrix must be symmetric (an undirected graph)")
    if xn_i32_word(flags, 1) == 0:
        raise Error("Leiden: the graph has no edges")
    return asymmetric


def xn_leiden_device_message(message: String) -> String:
    """A device check's message as a ValueError from "Leiden:" on; empty
    when the message is not one."""
    var at = message.find("Leiden:")
    if at < 0:
        return String("")
    return "ValueError: " + String(message[byte=at:message.byte_length()])


def xn_leiden_relabel_check(in_range: Bool) raises:
    if not in_range:
        raise Error("RuntimeError: Leiden: a community label fell outside [0, n)")


# ---------------------------------------------------------------- shared-nearest-neighbor graph


def xn_snn_prune_check(prune: Float64) raises:
    """`prune_snn`: a Jaccard index in [0, 1] (Seurat's `prune.SNN`)."""
    if not (prune >= 0.0 and prune <= 1.0):
        raise Error("ValueError: prune_snn must be between 0 and 1, got " + String(prune))


def xn_snn_shape_check(n: Int, k: Int) raises:
    """An (n, k) neighbor-index array: at least one node and one neighbor."""
    if n < 1 or k < 1:
        raise Error("ValueError: shared_neighbors_graph: the neighbor-index array must be (n, k) with n >= 1 and"
                    " k >= 1, got (" + String(n) + ", " + String(k) + ")")


def xn_snn_request(indptr: Int, indices: Int, out_indptr: Int, out_indices: Int, out_data: Int, info: Int,
                   n: Int, nnz: Int, k_uniform: Int, cap: Int, prune: Float64) -> XnOpRequest:
    """The `snn` operation (graph_par.sn_drive): indptr is a length-1 dummy
    when k_uniform > 0 (the (n, k) array's offsets are made on the image)."""
    return XnOpRequest("snn", [indptr, indices, out_indptr, out_indices, out_data, info],
        [n, nnz, k_uniform, cap], [xn_f32_word(prune)])


def xn_snn_room(n: Int, nnz: Int) -> Int:
    """The first output room of the shared-nearest-neighbor graph: four
    entries per input entry. A row keeps the nodes whose Jaccard index with
    it reaches the prune value; with the self entry and a kNN graph's
    neighbors of neighbors that is a few times the row's own list, so the
    second run (with the exact room the first one counted) is the
    exception. A rule from the entry count, not a dataset size."""
    return max(4 * nnz, n)


def xn_graph_device_message(message: String, who: String) -> String:
    """A device check's message as a ValueError from `who` on; empty when
    the message is not one."""
    var at = message.find(who)
    if at < 0:
        return String("")
    return "ValueError: " + String(message[byte=at:message.byte_length()])


def xn_label_order(name: String) raises -> Bool:
    """`label_order`: "first" (communities numbered by their first node) or
    "size" (largest first, Scanpy's order); True for "size"."""
    if name == "first":
        return False
    if name == "size":
        return True
    raise Error("ValueError: label_order must be 'first' or 'size', got '" + name + "'")


def xn_size_relabel_request(labels: Int, n: Int, c: Int) -> XnOpRequest:
    """The `size_relabel` operation (graph_par.sr_drive) on the published labels, in place."""
    return XnOpRequest("size_relabel", [labels], [n, c], List[Float64]())


# ---------------------------------------------------------------- PAGA


def xn_paga_size_check(n: Int, labels: Int) raises:
    """Two nodes at least (the null model divides by n - 1) and one label
    per node."""
    if n < 2:
        raise Error("ValueError: PAGA needs a graph of at least 2 nodes, got " + String(n))
    if labels != n:
        raise Error("ValueError: PAGA: labels has " + String(labels) + " entries for a graph of " + String(n)
                    + " nodes")


def xn_paga_request(a: Int, labels: Int, conn: Int, tree: Int, sizes: Int, info: Int, n: Int,
                    cap: Int) -> XnOpRequest:
    return XnOpRequest("paga", [a, labels, conn, tree, sizes, info], [n, cap], List[Float64]())


def xn_paga_csr_request(indptr: Int, indices: Int, labels: Int, conn: Int, tree: Int, sizes: Int, info: Int,
                        n: Int, nnz: Int, cap: Int) -> XnOpRequest:
    return XnOpRequest("paga_csr", [indptr, indices, labels, conn, tree, sizes, info], [n, nnz, cap],
        List[Float64]())


# ---------------------------------------------------------------- SVGP


def xn_svgp_zero_denominator(lengthscale: Float64) -> Bool:
    """Whether `xn_svgp_gamma` refuses (its denominator is zero): only then
    does the boundary read the interpreter's minor version for the wording."""
    return 2.0 * (lengthscale * lengthscale) == 0.0


def xn_svgp_gamma(lengthscale: Float64, python_minor: Int) raises -> Float64:
    """`SVGP._gamma_value()`: 1 / (2 * ls * ls) in IEEE double, ls ** 2 as
    one product. A zero denominator raises the interpreter's own wording
    for a float division by zero (CPython 3.14 "division by zero", earlier
    versions "float division by zero")."""
    var den = 2.0 * (lengthscale * lengthscale)
    if den == 0.0:
        if python_minor >= 14:
            raise Error("ZeroDivisionError: division by zero")
        raise Error("ZeroDivisionError: float division by zero")
    return 1.0 / den


def xn_svgp_even_rows(rows: Int, n: Int, m: Int):
    """The evenly spaced inducing rows `[i * n // m for i in range(m)]`."""
    xn_graph_even_rows(_XN_I32P(unsafe_from_address=rows), n, m)


def xn_take_rows_request(x: Int, rows: Int, z: Int, m: Int, d: Int, n: Int) -> XnOpRequest:
    return XnOpRequest("take_rows", [x, rows, z], [m, d, n], List[Float64]())


def xn_svgp_fit_request(x: Int, z: Int, y: Int, alpha: Int, c: Int, qmu: Int, qsqrt: Int, info: Int,
                        n: Int, m: Int, d: Int, gamma: Float64, kernel_variance: Float64,
                        noise_variance: Float64, jitter: Float64) -> XnOpRequest:
    return XnOpRequest("svgp_fit_ff", [x, z, y, alpha, c, qmu, qsqrt, info], [n, m, d],
        [xn_f32_word(gamma), xn_f32_word(kernel_variance), xn_f32_word(noise_variance), xn_f32_word(jitter),
         xn_f32_word(kernel_variance)])


def xn_svgp_fit_decode(info: Int) -> Tuple[Float64, Bool]:
    """(elbo, the inducing system was positive definite)."""
    return (xn_f32_value(info, 0), xn_f32_value(info, 1) != 0.0)


def xn_svgp_definite_check(definite: Bool) raises:
    if not definite:
        raise Error("SVGP: the inducing system is not positive definite; raise jitter or noise_variance")


def xn_svgp_predict_request(q: Int, z: Int, alpha: Int, c: Int, mean: Int, var_: Int, nq: Int, m: Int, d: Int,
                            gamma: Float64, kernel_variance: Float64) -> XnOpRequest:
    """The fused chain: Ksu, the mean and the variance per row tile."""
    return XnOpRequest("svgp_predict", [q, z, alpha, c, mean, var_], [nq, m, d],
        [xn_f32_word(gamma), xn_f32_word(kernel_variance), xn_f32_word(kernel_variance)])


def xn_kernel_rbf_request(q: Int, z: Int, k: Int, nq: Int, m: Int, d: Int, gamma: Float64) -> XnOpRequest:
    """`_k(Q, Z_)`'s rbf kernel (coef0 0, degree 0)."""
    return XnOpRequest("kernel", [q, z, k], [nq, m, d, XN_KERNEL_RBF, 0], [xn_f32_word(gamma), xn_f32_word(0.0)])


def xn_unary_scale_request(src: Int, dst: Int, size: Int, scale: Float64) -> XnOpRequest:
    """`_unary(src, _U_IDENTITY, f32(scale), 0.0)`."""
    return XnOpRequest("unary", [src, dst], [size, XN_U_IDENTITY], [xn_f32_word(scale), 0.0])


def xn_unary_shift_request(src: Int, dst: Int, size: Int, shift: Float64) -> XnOpRequest:
    """`_unary(src, _U_IDENTITY, 1.0, f32(shift))`."""
    return XnOpRequest("unary", [src, dst], [size, XN_U_IDENTITY], [1.0, xn_f32_word(shift)])


def xn_matmul_request(a: Int, b: Int, dst: Int, n: Int, k: Int, m: Int) -> XnOpRequest:
    return XnOpRequest("matmul", [a, b, dst], [n, k, m], List[Float64]())


def xn_svgp_var_request(ksu: Int, c: Int, var_: Int, nq: Int, m: Int, kernel_variance: Float64) -> XnOpRequest:
    return XnOpRequest("svgp_var", [ksu, c, var_], [nq, m], [xn_f32_word(kernel_variance)])


# ---------------------------------------------------------------- PhenoGraph
# (lane sc-cyto-2, 2026-11-29; Levine et al. 2015, the `phenograph` package's
# `cluster`). Own operations (phenograph_graph, size_relabel_cut) after every
# older one; the kNN is the existing fused `knn_sq_tiled` with its query
# excluded, Louvain and Leiden the existing CSR operations.

#: `clustering_algo` words.
comptime XN_PH_LOUVAIN = 0
comptime XN_PH_LEIDEN = 1


def xn_ph_algo(name: String) raises -> Int:
    """`clustering_algo`: 'louvain' (phenograph's default) or 'leiden'."""
    if name == "louvain":
        return XN_PH_LOUVAIN
    if name == "leiden":
        return XN_PH_LEIDEN
    raise Error("ValueError: PhenoGraph: clustering_algo must be 'louvain' or 'leiden', got '" + name + "'")


def xn_ph_metric_check(name: String) raises:
    """`primary_metric`: the kNN is the exact euclidean search. phenograph's
    other metrics are refused with the precomputed-graph route."""
    if name == "euclidean":
        return
    if name == "manhattan" or name == "cosine" or name == "correlation" or name == "minkowski":
        raise Error("ValueError: PhenoGraph: primary_metric '" + name + "' is not supported for a data matrix; "
                    "compute the neighbors with NearestNeighbors(metric='" + name + "') and pass the sparse kNN "
                    "graph (or its (indptr, indices, n) tuple) to fit")
    raise Error("ValueError: PhenoGraph: primary_metric must be 'euclidean', got '" + name + "'")


def xn_ph_nn_method_check(name: String) raises:
    """`nn_method`: phenograph's 'kdtree' and 'brute' are both exact searches,
    so both name the one exact search here."""
    if name != "kdtree" and name != "brute":
        raise Error("ValueError: PhenoGraph: nn_method must be 'kdtree' or 'brute', got '" + name + "'")


def xn_ph_k_check(k: Int, n: Int) raises:
    """`k` neighbors of a data matrix: 1 <= k < n (the query is left out)."""
    if k < 1:
        raise Error("ValueError: PhenoGraph: k must be a positive integer, got " + String(k))
    if k >= n:
        raise Error("ValueError: PhenoGraph: k must be smaller than the number of samples (" + String(n)
                    + "), got " + String(k))


def xn_ph_min_size_check(min_size: Int) raises:
    if min_size < 0:
        raise Error("ValueError: PhenoGraph: min_cluster_size must be a non-negative integer, got "
                    + String(min_size))


def xn_ph_knn_request(x: Int, dist: Int, idx: Int, status: Int, n: Int, d: Int, k: Int) -> XnOpRequest:
    """The fused exact kNN of the rows against themselves (`knn_sq_tiled`),
    each row's own index excluded (phenograph's `find_neighbors` drops the
    first neighbor, the query); `status` X's finite word."""
    return XnOpRequest("knn_sq_tiled", [x, x, dist, idx], [n, n, d, k, 1, status], List[Float64]())


def xn_ph_graph_request(indptr: Int, indices: Int, out_indptr: Int, out_indices: Int, out_data: Int, info: Int,
                        n: Int, nnz: Int, k_uniform: Int, prune: Bool, directed: Bool = False,
                        distances: Int = 0, squared: Bool = False) -> XnOpRequest:
    """The `phenograph_graph` operation (graph_par.ph_drive): indptr is a
    length-1 dummy when k_uniform > 0; out_indices / out_data hold 2 * nnz.
    The form word: 0 the mean with the transpose, 1 the product (`prune`), 2 the
    rows as they are (`directed`, which phenograph drops under prune: the
    caller passes it False then). `distances` (an address, nnz float32, one
    per entry; 0: the Jaccard weights, the word count of before): the
    Gaussian kernel graph of jaccard=False, `squared` when the values are
    squared distances (the exact kNN's own output)."""
    var ints: List[Int] = [n, nnz, k_uniform, 2 if directed else (1 if prune else 0)]
    if distances != 0:
        ints.append(distances)
        ints.append(1 if squared else 0)
    return XnOpRequest("phenograph_graph", [indptr, indices, out_indptr, out_indices, out_data, info],
        ints^, List[Float64]())


def xn_ph_cut_request(labels: Int, info: Int, n: Int, c: Int, min_size: Int) -> XnOpRequest:
    """The `size_relabel_cut` operation (graph_par.sr_cut_drive) on the published labels, in place."""
    return XnOpRequest("size_relabel_cut", [labels, info], [n, c, min_size], List[Float64]())


def xn_ph_edges_check(nnz: Int, gaussian: Bool = False) raises:
    if nnz == 0:
        if gaussian:
            raise Error("ValueError: PhenoGraph: the Gaussian kernel graph has no edges (every kernel weight "
                        "exp(-d^2 / 2) / sqrt(2 pi) is zero at these distances)")
        raise Error("ValueError: PhenoGraph: the Jaccard graph has no edges (no two neighbor lists overlap)")


def xn_ph_distances_check(distances: Int) raises:
    """jaccard=False on a precomputed kNN graph: phenograph reads the stored values as the distances
    (cluster.py: `d = np.vstack(lilmatrix.data)`), so a graph given without values cannot be weighted."""
    if distances == 0:
        raise Error("ValueError: PhenoGraph: jaccard=False weighs each edge by the Gaussian kernel of its distance, "
                    "and this neighbor graph stores no values; pass a sparse kNN graph whose values are the "
                    "distances, or the data matrix")
