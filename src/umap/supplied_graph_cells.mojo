# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP from a SUPPLIED neighbour graph (lane sc-umap-graph-1, 2026-11-28):
the CPU-safe half, shared by the device column (umap/supplied_graph.mojo)
and the CPU column (umap/host/supplied_graph_host.mojo). No device and no
Python imports.

Two entries start after the stage the caller supplies:

- A precomputed k-NN DISTANCE graph (`UMAP(metric="precomputed").fit(D)`,
  scikit-learn's sparse precomputed form: an n x n CSR whose row i stores
  the distances from row i to its neighbours; Scanpy's
  `obsp['distances']`). `umap_knn_csr_row` turns row i into the self-first
  k-NN row the fuzzy-set builder takes: slot 0 is i itself at distance 0
  (a stored diagonal entry is skipped), slots 1 .. k-1 the k - 1 stored
  entries with the smallest (distance, column), in that order. The fuzzy
  simplicial set is then built exactly as for a fit from X.
- A precomputed CONNECTIVITIES graph (`UMAP().fit(X, graph=C)`, the
  symmetric fuzzy graph Scanpy stores in `obsp['connectivities']`, or a
  fitted model's `graph_`): `umap_supplied_graph_lists` holds it in the CSR
  struct the start and the optimizer take, and the layout runs on it. The
  layout's own refusals (offsets, unique ascending off-diagonal columns,
  finite nonnegative weights, symmetry) are made first, per row, by
  `umap_conn_csr_row` before the spectral start (audit-8), and the layout
  keeps its own, unchanged.

THE SAME WORDS ON EVERY COLUMN. The row body is one `@always_inline`
function: the device kernel runs it per thread, the CPU column per row in
its tasks. Its only arithmetic is IEEE compares of the flushed distances
(`ftz`, the builder's denormal policy), so every column picks the same
neighbours in the same order. A row's refusal is one key, row * 4 + kind,
folded by an integer minimum (the first row in row order, as a serial walk
would report it).
"""
from std.memory import bitcast, unsafe_memcpy

from checks.numerics import ftz
from umap.params import UMAPParams, UMAP_MAX_COMPONENTS
from umap.sparse_graph_cells import SparseFuzzySimplicialGraph

comptime SG_I64P = MutPointer[Int64, MutAnyOrigin]
comptime SG_I32P = MutPointer[Int32, MutAnyOrigin]
comptime SG_U32P = MutPointer[UInt32, MutAnyOrigin]
comptime SG_F32P = MutPointer[Float32, MutAnyOrigin]

#: The row body's answers: 0 a good row, else the refusal's kind + 1.
comptime SG_ROW_OK = 0
comptime SG_ROW_OFFSETS = 1
comptime SG_ROW_COLUMNS = 2
comptime SG_ROW_DISTANCE = 3
comptime SG_ROW_TOO_FEW = 4
#: The connectivities row body's fourth kind (`umap_conn_csr_row`; the distance rows' SG_ROW_TOO_FEW slot, which
#: a connectivities graph has no use for): a kept edge whose transposed weight differs.
comptime SG_ROW_ASYMMETRIC = 4
#: No refusal (the Int32 maximum, the start of the minimum fold).
comptime SG_NO_KEY = Int32(0x7FFFFFFF)


@always_inline
def _sg_finite(w: Float32) -> Bool:
    return (bitcast[DType.uint32](w) & UInt32(0x7F800000)) != UInt32(0x7F800000)


@always_inline
def umap_knn_csr_row(indptr: SG_I64P, cols: SG_I32P, vals: SG_F32P, knn_i: SG_U32P, knn_d: SG_F32P,
                     row: Int, n: Int, k: Int, nnz: Int) -> Int:
    """Row `row` of the supplied distance CSR into slots row * k .. row * k
    + k - 1 of the self-first k-NN (module docstring). Returns SG_ROW_OK or
    the refusal: SG_ROW_OFFSETS (the row's offsets out of order or past
    nnz), SG_ROW_COLUMNS (a column out of [0, n) or stored twice in the
    row; any order is taken), SG_ROW_DISTANCE (an off-diagonal distance that
    is not finite or is negative), SG_ROW_TOO_FEW (fewer than k - 1
    off-diagonal entries). Nothing is written for a refused row."""
    var begin = Int(indptr.unsafe_load(row))
    var end = Int(indptr.unsafe_load(row + 1))
    if begin < 0 or end < begin or end > nnz:
        return SG_ROW_OFFSETS
    var count = 0
    for e in range(begin, end):  # the row's stored entries: the checks
        var col = Int(cols.unsafe_load(e))
        if col < 0 or col >= n:
            return SG_ROW_COLUMNS
        # a column stored twice in the row (the entries need not be in column order: a k-NN graph is often
        # stored in distance order, as `neighbors_graph` and Scanpy store theirs)
        for f in range(begin, e):  # the row's earlier entries
            if Int(cols.unsafe_load(f)) == col:
                return SG_ROW_COLUMNS
        if col != row:
            var w = ftz(vals.unsafe_load(e))
            if not _sg_finite(w) or w < Float32(0.0):
                return SG_ROW_DISTANCE
            count += 1
    if count < k - 1:
        return SG_ROW_TOO_FEW
    var base = row * k
    knn_i.unsafe_store(base, UInt32(row))
    knn_d.unsafe_store(base, Float32(0.0))
    # Slot j takes the smallest (distance, column) above slot j - 1's: k - 1
    # passes over the row, no scratch. Columns are unique (checked above), so
    # every pass finds one entry and the order is total.
    var last_d = Float32(0.0)
    var last_c = -1
    for j in range(1, k):  # the row's k - 1 kept slots
        var best_d = Float32(0.0)
        var best_c = -1
        for e in range(begin, end):  # the row's stored entries
            var col = Int(cols.unsafe_load(e))
            if col == row:
                continue
            var w = ftz(vals.unsafe_load(e))
            if last_c >= 0 and (w < last_d or (w == last_d and col <= last_c)):
                continue
            if best_c < 0 or w < best_d or (w == best_d and col < best_c):
                best_d = w
                best_c = col
        knn_i.unsafe_store(base + j, UInt32(best_c))
        knn_d.unsafe_store(base + j, best_d)
        last_d = best_d
        last_c = best_c
    return SG_ROW_OK


def umap_supplied_fit_checks(n: Int, params: UMAPParams, initial_count: Int) raises:
    """The fit's refusals before its graph (`sparse_fit_transform` and
    `host_umap_fit_transform`, in their order), for both entries on both
    columns: the parameters, the output dimension, the given start's size,
    the spectral start's sample count."""
    params.validate(n)
    if params.n_components < 1 or params.n_components > UMAP_MAX_COMPONENTS:
        raise Error("UMAP fit_transform supports 1 to 32 output dimensions")
    var given = initial_count > 0
    if given and initial_count != n * params.n_components:
        raise Error("UMAP initial embedding does not match n_samples x n_components")
    if not given and n < 2 * params.n_components + 4:
        raise Error("UMAP fit_transform has too few samples for spectral init")


@always_inline
def umap_knn_csr_key(row: Int, code: Int) -> Int32:
    """A refused row's fold key (module docstring)."""
    return Int32(row * 4 + code - 1)


def umap_knn_csr_shape_check(n: Int, k: Int, nnz: Int) raises:
    """The distance graph's sizes, before any row is read: the Int32 fold
    keys, the kernel's Int32 entry count, and at least k - 1 entries per
    row in all (each row is checked by the row body)."""
    if 4 * n + 4 >= Int(SG_NO_KEY) or nnz > 2147483647:
        raise Error("ValueError: UMAP precomputed distance graph exceeds the kernel Int32 range")
    if nnz < n * (k - 1):
        raise Error("ValueError: UMAP metric='precomputed' needs at least n_neighbors - 1 = " + String(k - 1)
                    + " stored neighbours in every row of the distance graph")


def umap_knn_csr_refusal(key: Int32, k: Int) raises:
    """Raise the refusal a fold key names (SG_NO_KEY: none)."""
    if key == SG_NO_KEY:
        return
    var row = Int(key) // 4
    var kind = Int(key) % 4 + 1
    if kind == SG_ROW_OFFSETS:
        raise Error("ValueError: UMAP precomputed distance graph: the offsets of row " + String(row)
                    + " are out of order or out of range")
    if kind == SG_ROW_COLUMNS:
        raise Error("ValueError: UMAP precomputed distance graph: row " + String(row)
                    + " needs unique columns in [0, n_samples)")
    if kind == SG_ROW_DISTANCE:
        raise Error("ValueError: UMAP precomputed distance graph: row " + String(row)
                    + " holds a distance that is negative or not finite")
    raise Error("ValueError: UMAP metric='precomputed' needs at least n_neighbors - 1 = " + String(k - 1)
                + " stored neighbours in every row of the distance graph; row " + String(row) + " has fewer")


@always_inline
def umap_conn_csr_row(indptr: SG_I64P, cols: SG_I32P, vals: SG_F32P, row: Int, n: Int, nnz: Int) -> Int:
    """Row `row` of a supplied CONNECTIVITIES CSR, checked at admission
    (audit-8, 2026-11-28: the layout's symmetry refusal ran only after the
    spectral start had run on the graph). The layout's own conditions in its
    order (`validate_sparse_weights`, then the optimizer's kept-edge
    symmetry): SG_ROW_OFFSETS, SG_ROW_COLUMNS (columns unique, ascending, off
    the diagonal, in [0, n)), SG_ROW_DISTANCE (a weight that is negative or
    not finite), SG_ROW_ASYMMETRIC (a positive weight whose transposed entry,
    found by binary search in row `col`, differs; an absent one reads 0).
    Weights are compared flushed (`ftz`, as the distance rows), so every
    column decides the same; the layout keeps its own checks, unchanged.
    Writes nothing."""
    var begin = Int(indptr.unsafe_load(row))
    var end = Int(indptr.unsafe_load(row + 1))
    if begin < 0 or end < begin or end > nnz:
        return SG_ROW_OFFSETS
    var previous = -1
    for e in range(begin, end):  # the row's stored entries
        var col = Int(cols.unsafe_load(e))
        if col <= previous or col >= n or col == row:
            return SG_ROW_COLUMNS
        previous = col
        var w = ftz(vals.unsafe_load(e))
        if not _sg_finite(w) or w < Float32(0.0):
            return SG_ROW_DISTANCE
        if w > Float32(0.0):
            var lo = Int(indptr.unsafe_load(col))
            var hi = Int(indptr.unsafe_load(col + 1))
            if lo < 0 or hi < lo or hi > nnz:
                return SG_ROW_ASYMMETRIC  # row `col`'s own offsets are refused by its own thread too
            while lo < hi:  # binary search of column `row` in row `col`
                var mid = lo + (hi - lo) // 2
                if Int(cols.unsafe_load(mid)) < row:
                    lo = mid + 1
                else:
                    hi = mid
            var mate = Float32(0.0)
            if lo < Int(indptr.unsafe_load(col + 1)) and Int(cols.unsafe_load(lo)) == row:
                mate = ftz(vals.unsafe_load(lo))
            if mate != w:
                return SG_ROW_ASYMMETRIC
    return SG_ROW_OK


def umap_conn_csr_shape_check(n: Int, nnz: Int) raises:
    """The connectivities graph's sizes for the Int32 fold keys and the
    kernel's Int32 entry count."""
    if 4 * n + 4 >= Int(SG_NO_KEY) or nnz < 0 or nnz > 2147483647:
        raise Error("ValueError: UMAP graph exceeds the kernel Int32 range")


def umap_conn_csr_refusal(key: Int32) raises:
    """Raise the connectivities refusal a fold key names (SG_NO_KEY: none)."""
    if key == SG_NO_KEY:
        return
    var row = Int(key) // 4
    var kind = Int(key) % 4 + 1
    if kind == SG_ROW_OFFSETS:
        raise Error("ValueError: UMAP graph: the offsets of row " + String(row) + " are out of order or out of range")
    if kind == SG_ROW_COLUMNS:
        raise Error("ValueError: UMAP graph: row " + String(row)
                    + " needs unique ascending columns in [0, n_samples) off the diagonal")
    if kind == SG_ROW_DISTANCE:
        raise Error("ValueError: UMAP graph: row " + String(row) + " holds a weight that is negative or not finite")
    raise Error("ValueError: UMAP graph must be symmetric (a connectivities graph): row " + String(row)
                + " holds a weight its transposed entry does not")


def umap_supplied_graph_lists(n: Int, k: Int, indptr: Int, indices: Int, data: Int,
                              nnz: Int) raises -> SparseFuzzySimplicialGraph:
    """The supplied connectivities CSR (n + 1 int64 offsets, nnz int32
    columns, nnz float32 weights at the caller's addresses) as the CSR
    struct the start and the optimizer take: three memcpys, the columns'
    int32 words kept as they are (a negative one reads as a column past n
    and is refused by the layout's validation). `k` is the estimator's
    n_neighbors (the spectral solver's parameter word). The directed graph
    and the per-row rho / sigma are not known for a supplied graph and stay
    empty: no stage after the fuzzy set reads them."""
    if nnz < 0 or nnz > 2147483647:
        raise Error("ValueError: UMAP graph exceeds the kernel Int32 range")
    var offsets = List[Int](unsafe_uninit_length=n + 1)
    var columns = List[UInt32](unsafe_uninit_length=nnz)
    var values = List[Float32](unsafe_uninit_length=nnz)
    unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(offsets.unsafe_ptr())),
                  src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=indptr), count=n + 1)
    if nnz > 0:
        unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(columns.unsafe_ptr())),
                      src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=indices), count=nnz)
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=data), count=nnz)
    return SparseFuzzySimplicialGraph(
        n, k, List[Float32](), List[Float32](), List[Int](), List[UInt32](), List[Float32](),
        offsets^, columns^, values^,
    )
