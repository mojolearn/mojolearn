# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of `Scrublet.fit` (lane sc-scrublet-1, 2026-11-28; the device form lane sc-scrublet-2): typed values only,
no Python object, made by the caller with the GIL released, no CPython between the calls. Moved here from
bindings/prep_scrublet_run.mojo unchanged (lane M-PREP, C_LIBRARY_PASS3_SPEC.md Q11): the Python door
(bindings/prep_scprep_native_door.mojo, its one import line) and the Prep member's Scrublet kind (x_prep/prep_member.mojo
PREP_KIND_SCRUBLET, the C library's) run this ONE body.

A DEVICE KEY: one call of the Scrublet table's DB_OP_FIT (x_prep/scrublet_device.mojo): the whole fit on the
device, the PCA and the k-NN through their tables' device-view ops over that call's device buffers; the only
host-device transfers are the input upload, the result download and the PCA body's own eigen step (that file's
docstring lists them).

THE CPU COLUMN: five native table calls on the host column in one mode (one key):
  1. the Scrublet table's DB_OP_EMBED (x_prep/scrublet_table.mojo): totals, doublets, normalisation, the selected
     genes and the observed cells' z-score of every cell (N x g);
  2. the PCA owned-fit table (core/decomp_entry_table_pca.mojo, the project's PCA: the covariance arm, no
     whitening, `n_prin_comps` components) on the observed cells' rows of that block;
  3. DB_OP_PROJECT: every cell projected with the fitted mean and components (N x c);
  4. the neighbors table's exact search (core/neighbors_entry_table.mojo NB_OP_SEARCH, squared euclidean, the
     table's default query tile) of all N cells against all N, k_adj + 1 neighbours;
  5. DB_OP_SCORE: the scores, their errors, the threshold and the counts above it.
On the CPU column every word is a host word; the buffers between the calls are Mojo lists owned here. The k-NN
table must be published by the image that owns
it (the base binding or its CPU column) and the PCA table by the decomposition binding: the class's import
connects both (python/mojolearn/_prep_scrublet.py)."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from neighbors.neighbors_entry_table import NeighborsEntryKey, nb_search_call
from x_decomp.decomp_entry_table_pca import pca_fit_owned_call
from x_prep.scrublet_table import (
    db_ops_entry, db_embed_call, db_project_call, db_score_call, db_fit_call, db_pca_entry, db_knn_entry,
)

#: The neighbors table's squared euclidean metric word (cuVS `DistanceType.L2Expanded`,
#: neighbors/knn_metric_codes.mojo `KNN_DIST_L2_EXPANDED`): the same ranks as euclidean, no root.
comptime _DB_KNN_SQEUCLIDEAN = 0


def scrublet_mask_genes(mask: Int, genes_all: Int, dst: Int) -> Int:
    """UNPACK of the boolean gene mask (G bytes, nonzero = selected) into the ascending int32 indices of the
    selected genes at `dst` (room for G words); returns their count. One pass split across the host cores: each
    task counts its range, the task offsets are a prefix over the tasks, each task writes its range's indices
    (the same words as a serial walk)."""
    var mp = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=mask)
    var dp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=dst)
    # a gene and pass: its byte tested, a count or an index kept (the lesser of the two splits: the counts are integers)
    var tasks = host_predict_task_count_work(genes_all, 2 * genes_all)
    var chunk = host_predict_chunk(genes_all, tasks)
    var counts = List[Int](length=tasks + 1, fill=0)
    var cp = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))

    def count(t: Int) {imm mp, imm cp, imm chunk, imm genes_all}:
        var lo = t * chunk
        var hi = min(lo + chunk, genes_all)
        var c = 0
        for j in range(lo, hi):
            if mp[unsafe_offset=j] != UInt8(0):
                c += 1
        cp[unsafe_offset=t + 1] = c

    host_parallelize(count, tasks)
    for t in range(tasks):  # driver-loop: over host tasks (the prefix of their counts)
        cp[unsafe_offset=t + 1] = cp[unsafe_offset=t + 1] + cp[unsafe_offset=t]

    def write(t: Int) {imm mp, imm dp, imm cp, imm chunk, imm genes_all}:
        var lo = t * chunk
        var hi = min(lo + chunk, genes_all)
        var at = cp[unsafe_offset=t]
        for j in range(lo, hi):
            if mp[unsafe_offset=j] != UInt8(0):
                dp[unsafe_offset=at] = Int32(j)
                at += 1

    host_parallelize(write, tasks)
    var total = cp[unsafe_offset=tasks]
    _ = counts^
    return total


def scrublet_every_gene(dst: Int, genes_all: Int):
    """`gene_mask=None`: the indices 0 .. G - 1 at `dst`, split across the host cores."""
    var dp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=dst)
    var tasks = host_predict_task_count_work(genes_all, genes_all)  # a gene: its own index stored
    var chunk = host_predict_chunk(genes_all, tasks)

    def fill(t: Int) {imm dp, imm chunk, imm genes_all}:
        var lo = t * chunk
        var hi = min(lo + chunk, genes_all)
        for j in range(lo, hi):
            dp[unsafe_offset=j] = Int32(j)

    host_parallelize(fill, tasks)


@fieldwise_init
struct ScrubletRequest(Copyable, Movable):
    """The admitted input and settings of one fit (addresses are the caller's live buffers)."""
    var x: Int
    var indptr: Int
    var indices: Int
    var genes: Int
    var n: Int
    var genes_all: Int
    var nnz: Int
    var csr: Bool
    var g: Int
    var m: Int
    var seed: Int
    var log_transform: Bool
    var components: Int
    var k: Int
    var k_adj: Int
    var rho: Float64
    var se_rho: Float64
    var automatic: Bool


@fieldwise_init
struct ScrubletOutputs(Copyable, Movable):
    """The caller's output buffers: scores and errors (N float32, observed cells first), z (n float32), pairs
    (2m int32), threshold (1 float32; the given value on entry when not automatic), above (2 int32), predicted
    (n uint8)."""
    var scores: Int
    var errors: Int
    var z: Int
    var pairs: Int
    var threshold: Int
    var above: Int
    var predicted: Int


def scrublet_run(key: NeighborsEntryKey, r: ScrubletRequest, o: ScrubletOutputs) raises -> Int:
    """The fit; returns the threshold's outcome word (x_prep/scrublet.mojo DB_THRESHOLD_*). A device key (vendor
    word above 0): ONE call of DB_OP_FIT, the whole fit on the device. The CPU column: the five host-word calls."""
    var scrublet = db_ops_entry(key)
    if key.vendor != 0:
        return db_fit_call(scrublet, key, r.x, r.indptr, r.indices, r.genes, o.pairs, o.scores, o.errors, o.z,
                           o.threshold, o.above, o.predicted, r.n, r.genes_all, r.nnz, r.csr, r.g, r.m, r.seed,
                           r.log_transform, r.components, r.k_adj, r.k_adj + 1, r.automatic, r.rho, r.se_rho)
    return _scrublet_run_host(scrublet, key, r, o)


def _scrublet_run_host(scrublet: NativeDescriptorCall, key: NeighborsEntryKey, r: ScrubletRequest,
                       o: ScrubletOutputs) raises -> Int:
    """The CPU column's five calls over host words (the Mojo lists below hold the stages' words)."""
    var pca = db_pca_entry(key)
    var knn = db_knn_entry(key)
    var cells = r.n + r.m
    var g = r.g
    var c = r.components
    var kq = r.k_adj + 1
    var z = List[Float32](length=cells * g, fill=Float32(0))
    var z_at = Int(z.unsafe_ptr())
    db_embed_call(scrublet, r.x, r.indptr, r.indices, r.genes, z_at, o.pairs, r.n, r.genes_all, r.nnz, r.csr, g,
                  r.m, r.seed, r.log_transform)
    # PCA on the observed cells: the first n rows of the block (keep mode 0: every asked component is kept)
    var comp = List[Float32](length=c * g, fill=Float32(0))
    var mean = List[Float32](length=g, fill=Float32(0))
    var variance = List[Float32](length=c, fill=Float32(0))
    var ratio = List[Float32](length=c, fill=Float32(0))
    var singular = List[Float32](length=c, fill=Float32(0))
    var noise = List[Float64](length=1, fill=Float64(0.0))
    _ = pca_fit_owned_call(pca, z_at, Int(comp.unsafe_ptr()), Int(mean.unsafe_ptr()), Int(variance.unsafe_ptr()),
                           Int(ratio.unsafe_ptr()), Int(singular.unsafe_ptr()), 0, Int(noise.unsafe_ptr()), 0, r.n,
                           g, c, False, 0, False, Float64(0.0))
    var y = List[Float32](length=cells * c, fill=Float32(0))
    var y_at = Int(y.unsafe_ptr())
    db_project_call(scrublet, z_at, Int(mean.unsafe_ptr()), Int(comp.unsafe_ptr()), y_at, cells, g, c)
    _ = z^  # read by the PCA and the projection above
    _ = comp^
    _ = mean^
    _ = variance^
    _ = ratio^
    _ = singular^
    _ = noise^
    var dist = List[Float32](length=cells * kq, fill=Float32(0))
    var ids = List[UInt32](length=cells * kq, fill=UInt32(0))
    _ = nb_search_call(knn, y_at, y_at, Int(dist.unsafe_ptr()), Int(ids.unsafe_ptr()), cells, cells, c, kq, False,
                       0, _DB_KNN_SQEUCLIDEAN, Float64(2.0))
    _ = y^  # read by the search above
    _ = dist^
    var status = db_score_call(scrublet, Int(ids.unsafe_ptr()), o.scores, o.errors, o.z, o.threshold, o.above,
                               o.predicted, r.n, r.m, r.k_adj, kq, r.automatic, r.rho, r.se_rho)
    _ = ids^
    return status
