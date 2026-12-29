# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IMPORTED HDBSCAN STATE'S INDEX WORDS, PROVEN ONCE (safe input, lane w463, 2026-12-17).

An HDBSCAN state imported from its model file (hdbscan/hdbscan_member.mojo `_import`, dbscan/archive_member_density.mojo
`archive_load_hdbscan`) holds words its queries use as addresses with no bound: approximate_predict's
`cluster_probability_row` (hdbscan/impl/detail/predict.mojo) reads selected_clusters[labels_[nn]],
index_into_children[selected] and deaths[selected - n]; membership_vector's ancestor climb
(hdbscan/impl/detail/soft_clustering.mojo) follows parents[index_into_children[c]] until two clusters meet, and its
exemplar walk reads exemplar_label_offsets and the training rows at exemplar_idx. `hdbscan_owned_indices_check` proves
them ONCE, at the completing import, never per query:

  labels_ in [-1, sel) (they index selected_clusters); exemplar_idx in [0, n) (training rows); selected_clusters in
  [n, n + n_cond) (index_into_children and deaths - n); exemplar_label_offsets nondecreasing in [0, n_exemplars];
  every node a query reaches (each point and each cluster other than the root, ids below n + n_cond <= n_edges + 1)
  has its index_into_children word in [0, n_edges) and its parent in [n, n + n_cond), a cluster's parent below its
  own id, so every climb toward the root ends (the fit numbers clusters away from the root).

A fit's own arrays satisfy all of it (hdbscan/impl/prediction_data.mojo builds them so). The large arrays are proven
in parallel over the host's cores (core/checked_indices.mojo, and one task a chunk of nodes for the
edges); the offsets are one word per selected cluster. A leaf module: it holds no state and imports no member, so a
native check calls it on hand-made words.
"""
from core.checked_indices import checked_indices
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime _I32Ptr = MutPointer[Int32, MutUntrackedOrigin]

comptime HDB_TREE_REFUSAL = ("ValueError: mojolearn: the model bytes hold an HDBSCAN condensed tree whose parents, "
    + "index_into_children or selected clusters name a node outside the tree or climb away from its root; the file "
    + "is damaged")


def hdbscan_owned_indices_check(labels: Int, n: Int, exemplar_idx: Int, exemplars: Int, selected: Int, sel: Int,
                                offsets: Int, index_into: Int, parents: Int, n_edges: Int, n_cond: Int) raises:
    """The module note's proof over the imported words at the addresses given (int32 each): `labels` n words,
    `exemplar_idx` `exemplars` words, `selected` `sel` words, `offsets` sel + 1 words, `index_into` n_edges + 1
    words, `parents` n_edges words (their lengths were checked against the scalars first). Raises the module's
    refusal, or checked_indices' words, on the first violation found."""
    if n < 2 or sel < 0 or exemplars < 0 or n_cond < 1 or n_edges < 1 or n_cond > n_edges + 1 - n:
        raise Error(HDB_TREE_REFUSAL)
    checked_indices[DType.int32](_I32Ptr(unsafe_from_address=labels), n, -1, sel, "HDBSCAN labels_")
    if exemplars > 0:
        checked_indices[DType.int32](_I32Ptr(unsafe_from_address=exemplar_idx), exemplars, 0, n,
                                     "HDBSCAN exemplar_idx")
    if sel > 0:
        checked_indices[DType.int32](_I32Ptr(unsafe_from_address=selected), sel, n, n + n_cond,
                                     "HDBSCAN selected_clusters")
    var off = _I32Ptr(unsafe_from_address=offsets)
    var last = 0
    for c in range(sel + 1):  # driver-loop: over the selected clusters' offsets (one word each, once per import)
        var at = Int(off[unsafe_offset=c])
        if at < last or at > exemplars:
            raise Error("ValueError: mojolearn: the model bytes hold HDBSCAN exemplar_label_offsets outside "
                + "[0, n_exemplars] or out of order; the file is damaged")
        last = at
    # the reachable nodes' edge and parent: points [0, n) and the clusters (n, n + n_cond), one task a chunk
    var reach = n + n_cond
    var into = _I32Ptr(unsafe_from_address=index_into)
    var up = _I32Ptr(unsafe_from_address=parents)
    var tasks = max(host_predict_task_count_work(reach, reach), 1)
    var chunk = host_predict_chunk(reach, tasks)
    var bad = List[UInt8](length=tasks, fill=UInt8(0))
    var bad_ptr = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def _scan(t: Int) {imm into, imm up, imm bad_ptr, imm chunk, imm reach, imm n, imm n_edges}:
        var lo = t * chunk
        var hi = min(lo + chunk, reach)
        for node in range(lo, hi):  # admission: this task's nodes (once per import)
            if node == n:
                continue  # the root: never a child, its slot never read
            var e = Int(into.unsafe_load(node))
            if e < 0 or e >= n_edges:
                bad_ptr.unsafe_store(t, UInt8(1))
                return
            var p = Int(up.unsafe_load(e))
            if p < n or p >= reach or (node > n and p >= node):
                bad_ptr.unsafe_store(t, UInt8(1))
                return

    if tasks <= 1:
        _scan(0)
    else:
        host_parallelize(_scan, tasks)
    for t in range(tasks):  # driver-loop: over the tasks' flags (one word per core)
        if bad[t] != 0:
            raise Error(HDB_TREE_REFUSAL)
    _ = len(bad)  # written through `bad_ptr` above
