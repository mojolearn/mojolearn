# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fitted outputs of a UMAP fit besides the embedding (lane sc-ann-1-umap,
2026-11-28): the fuzzy simplicial set as CSR (`UMAP.graph_`, umap-learn's
`graph_`) and the curve's (a, b) the optimizer used (`a_`, `b_`).

The graph build holds the finished CSR on the host (it reads it back once
into `SparseFuzzySimplicialGraph`, umap/sparse_graph.mojo; the CPU column
builds it on the host): publishing it is one memcpy per array into the
caller's arrays, no device read and no pass over the edges. The public fit
does not ask for it (lane sc-leftovers-1, 2026-11-28): `UMAP.graph_` is
UMAP_OP_FIT_GRAPH, the same graph body run when the attribute is read. The caller sizes
the arrays by `umap_graph_capacity` (the stored-edge bound below) before the
fit, since the edge count is known only after it; the door trims them to the
count `indptr[n]` names. A leaf with no device and no Python imports, so the
device and the CPU columns and the door read the same bound.

THE BOUND. The directed graph keeps at most k - 1 edges per row (self is
never stored); the fuzzy union of it and its transpose holds at most twice
that, 2 n (k - 1). A categorical target rescales those edges and the reset of
the local connectivity unions a symmetric pattern with its transpose (itself):
no new edge. A continuous target intersects with its own graph of
`target_k` neighbors, whose union pattern adds at most 2 n (target_k - 1).
"""
from std.memory import unsafe_memcpy
from checks.numerics import identical_sqrt
from umap.sparse_graph_cells import SparseFuzzySimplicialGraph

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def umap_graph_capacity(n: Int, k: Int, target_kind: Int, target_k: Int) -> Int:
    """The most edges the fitted graph can store (module docstring)."""
    var cap = 2 * n * (k - 1)
    if target_kind == 2:
        var tk = target_k if target_k > 0 else k
        cap += 2 * n * (tk - 1)
    return cap if cap > 1 else 1


@fieldwise_init
struct UmapFitOut(Copyable, Movable):
    """The caller's output addresses (0: not asked): `indptr` n + 1 int64,
    `indices` capacity int32, `data` capacity float32, `ab` the curve's two
    float32; a fit with the opt-in spectral start (UMAP_SPECTRAL_COMPONENTS)
    is handed 4 words of 4 bytes there, the curve's two and two Int32 it
    always writes (`umap_publish_init_notice`)."""
    var indptr: Int
    var indices: Int
    var data: Int
    var ab: Int

    @staticmethod
    def none() -> UmapFitOut:
        return UmapFitOut(0, 0, 0, 0)

    @staticmethod
    def of(a: MutPointer[Int, MutUntrackedOrigin], na: Int, first: Int) -> UmapFitOut:
        """The fitted outputs' four addresses after the operation's own `first`
        (core/neighbors_entry_table_umap.mojo), or none."""
        if na < first + 4:
            return UmapFitOut.none()
        return UmapFitOut(a[unsafe_offset=first], a[unsafe_offset=first + 1], a[unsafe_offset=first + 2], a[unsafe_offset=first + 3])



def umap_publish_graph(graph: SparseFuzzySimplicialGraph, cap: Int, dst: UmapFitOut) raises:
    """The fitted CSR into the caller's arrays: three memcpys (the offsets
    are 64-bit Int words, the columns 32-bit words below 2^31)."""
    if dst.indptr == 0:
        return
    var n = graph.n_samples
    var nnz = len(graph.indices)
    if len(graph.offsets) != n + 1 or len(graph.values) != nnz:
        raise Error("RuntimeError: UMAP fitted graph is malformed")
    if nnz > cap:
        raise Error("RuntimeError: UMAP fitted graph exceeds its output capacity")
    unsafe_memcpy(dest=_I64P(unsafe_from_address=dst.indptr),
                  src=_I64P(unsafe_from_address=Int(graph.offsets.unsafe_ptr())), count=n + 1)
    if nnz > 0:
        unsafe_memcpy(dest=_U32P(unsafe_from_address=dst.indices),
                      src=_U32P(unsafe_from_address=Int(graph.indices.unsafe_ptr())), count=nnz)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst.data),
                      src=_F32P(unsafe_from_address=Int(graph.values.unsafe_ptr())), count=nnz)
    _ = len(graph.offsets)  # the graph's lists outlive the copies above


@fieldwise_init
struct UmapKnnOut(Copyable, Movable):
    """(lane w530-t16) The caller's addresses for the graph's own intermediates (0: not asked; the four are asked
    together): `indices` n x k int32 and `distances` n x k float32, the self-first k-NN the fuzzy set was built from
    (umap-learn's `_knn_indices` / `_knn_dists`), `sigmas` and `rhos` n float32 each, the smooth k-NN's bandwidths
    and local connectivity distances of the data's graph (umap-learn's `_sigmas` / `_rhos`), before any supervised
    intersection. UMAP_OP_FIT_GRAPH's addresses 5 .. 8 (umap/neighbors_entry_table_umap.mojo)."""
    var indices: Int
    var distances: Int
    var sigmas: Int
    var rhos: Int

    @staticmethod
    def none() -> UmapKnnOut:
        return UmapKnnOut(0, 0, 0, 0)

    def asked(self) -> Bool:
        return self.indices != 0

    def check_whole(self) raises:
        """A request that asks (`indices` nonzero) names all four destinations: `umap_publish_knn` writes each, so a
        0 among the other three would be a write through a null address (lane w611a: the entries took the nine
        addresses unread). Once per call."""
        if self.asked() and (self.distances == 0 or self.sigmas == 0 or self.rhos == 0):
            raise Error("umap ops: the nine-address graph request names a null k-NN, sigma or rho destination")


def umap_publish_knn(knn_i: Int, knn_d: Int, graph: SparseFuzzySimplicialGraph, dst: UmapKnnOut) raises:
    """(lane w530-t16) The k-NN the graph was built from (host words at `knn_i`, uint32 below 2^31, the int32 words'
    bits, and `knn_d`, float32; n x k each) and the graph's own rhos and sigmas into the caller's arrays: four memcpys,
    no pass over the values. The ONE publisher of the CPU column and the device column (whose k-NN came back into
    host words first)."""
    if not dst.asked():
        return
    var n = graph.n_samples
    var nk = n * graph.n_neighbors
    if len(graph.rhos) != n or len(graph.sigmas) != n:
        raise Error("RuntimeError: UMAP fitted graph is malformed")
    if nk > 0:
        unsafe_memcpy(dest=_U32P(unsafe_from_address=dst.indices), src=_U32P(unsafe_from_address=knn_i), count=nk)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst.distances), src=_F32P(unsafe_from_address=knn_d), count=nk)
    if n > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst.sigmas),
                      src=_F32P(unsafe_from_address=Int(graph.sigmas.unsafe_ptr())), count=n)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst.rhos),
                      src=_F32P(unsafe_from_address=Int(graph.rhos.unsafe_ptr())), count=n)
    _ = len(graph.rhos)  # the graph's lists outlive the copies above


def umap_publish_curve(a: Float32, b: Float32, dst: UmapFitOut):
    """The optimizer's (a, b) into the caller's two float32 words."""
    if dst.ab == 0:
        return
    var p = _F32P(unsafe_from_address=dst.ab)
    p[unsafe_offset=0] = a
    p[unsafe_offset=1] = b


def umap_publish_init_notice(n_fallback: Int, n_graph_components: Int, dst: UmapFitOut):
    """The OPT-IN spectral start's stated fallback (umap/spectral_init.mojo:
    a component whose bounded solve was not accepted keeps its uniform draw)
    into the two Int32 words after the curve's (`ab` words 2 and 3: the
    count of such components, 0 for none, and the graph's component count),
    for the caller to raise as a UserWarning.

    CALLED ONLY BY A FIT WITH UMAP_SPECTRAL_COMPONENTS (lane umap-optin-1,
    2026-11-28), and such a fit ALWAYS writes both words, so its caller
    reads them without zeroing them first. A default fit never reaches this
    function: its caller hands over the curve's two words alone (or none)
    and reads no notice."""
    if dst.ab == 0:
        return
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst.ab + 8)
    p[unsafe_offset=0] = Int32(n_fallback)
    p[unsafe_offset=1] = Int32(n_graph_components)


@always_inline
def umap_self_first_row(src_d: MutPointer[Float32, MutAnyOrigin], src_i: MutPointer[Int32, MutAnyOrigin],
                        dst_d: MutPointer[Float32, MutAnyOrigin], dst_i: MutPointer[UInt32, MutAnyOrigin], r: Int,
                        kk: Int):
    """Row r of the n x (kk + 1) self-first graph: self at slot 0 (distance 0), then the kk IVF neighbors' indices
    and the roots of their squared distances, in their (distance, index) order. The one body of the device's
    `umap/ivf_neighbors.mojo` kernel thread and the host column's row task."""
    var k = kk + 1
    dst_i.unsafe_store(r * k, UInt32(r))
    dst_d.unsafe_store(r * k, Float32(0.0))
    for j in range(kk):  # one row's kk slots
        dst_i.unsafe_store(r * k + 1 + j, UInt32(src_i.unsafe_load(r * kk + j)))
        dst_d.unsafe_store(r * k + 1 + j, identical_sqrt(src_d.unsafe_load(r * kk + j)))


@always_inline
def umap_strip_row(knn_d: MutPointer[Float32, MutAnyOrigin], knn_i: MutPointer[UInt32, MutAnyOrigin],
                   indptr: MutPointer[Int64, MutAnyOrigin], dst_i: MutPointer[Int32, MutAnyOrigin],
                   dst_d: MutPointer[Float32, MutAnyOrigin], r: Int, n: Int, k: Int):
    """`mojolearn.neighbors_graph`'s distances CSR, row `r` of the self-first
    n x k graph (lane sc-leftovers-1: the one body of the device's
    `umap_knn_strip_kernel` thread and the host's strip task): indptr[r] =
    r (k - 1) for r <= n, and row r < n keeps slots 1..k-1 (self, slot 0,
    is dropped: Scanpy's `distances` holds no self edge) in their order."""
    var kk = k - 1
    if r <= n:
        indptr.unsafe_store(r, Int64(r * kk))
    if r < n:
        for j in range(kk):  # one row's k - 1 kept slots
            dst_i.unsafe_store(r * kk + j, Int32(knn_i.unsafe_load(r * k + 1 + j)))
            dst_d.unsafe_store(r * kk + j, knn_d.unsafe_load(r * k + 1 + j))
