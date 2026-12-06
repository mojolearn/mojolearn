# SPDX-License-Identifier: Apache-2.0
"""THE MANIFOLD FUNCTIONS' TYPED ENTRY (lane P3-F7 FN-GRAPH, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN
the door sequences" and row F7 of 7.1: "new spectral/fn_entry.mojo"): `manifold.spectral_embedding` and
`manifold.diffusion_pseudotime` through the generic C function call (core/function_call.mojo), routed by
core/function_rows_f7.mojo. Python-free.

  op 0 spectral_embedding    bindings/member_spectral_boundary_door.mojo `se_public_function`: the SpectralEmbedding
                             MEMBER (family SPECTRAL 30, kind 1: spectral/spectral_member.mojo) made on this column
                             (core/member_route_resolve.mojo `member_route`, its route words), its fifteen NEW words
                             as the door's `_se_words` builds them for the function form (gamma None, eigen_solver
                             None, eigen_tol None: 1e-5 as float32; the two switches the class fixes given by the
                             caller) plus the door's two trailing words (no metrics-store slot: -1; _SE_NO_AFFINITY),
                             ONE fit with fit_output TRANSFORM writing the embedding into the caller's dst, the state
                             freed. The input per affinity as the door's `_se_input` admits it (below). ONE BODY: the
                             member's fit is the class's and the Python function's.
  op 1 diffusion_pseudotime  bindings/cfb_spectral_door.mojo `cfb_dpt_operation`: the fitted DiffusionMap named by its
                             C STATE HANDLE (core/member_state_table.mojo `member_state_find`), its `embedding_` and
                             `eigenvalues_` read through the schema's attribute reader (core/member_schema_run.mojo
                             `schema_attribute_read`: the state's own words, no copy unless they are not float32 rows),
                             the door's refusals in its order, ONE embed of route SPECTRAL_DPT on this column's spectral
                             entry (the route row's companion), the door's refusal of a map with no finite distance.

THE REQUEST (MANIFOLD_FN_ADDRESSES 4, MANIFOLD_FN_INTS 16, MANIFOLD_FN_FLOATS 1; all words borrowed until return):
  addresses 0 A (float32 / float64 rows, or a mojolearn_sparse descriptor: its dtype word carries
            MEMBER_LAYOUT_SPARSE), 1 THE RESULT SINK (core/function_call.mojo FUNCTION_OUTPUT_ENTRY), 2 this column's
            spectral native entry (a `NativeDescriptorCall`, the route row's companion), 3 the embedding (F32 [n,c]:
            the caller's dst or a core buffer)
  ints      0 A's dtype word, 1 n, 2 A's columns, 3 n_components, 4 affinity (0 nearest_neighbors, 1 precomputed, 2
            rbf, 3 precomputed_nearest_neighbors), 5 random_state (None: 0), 6 n_neighbors (None: 0), 7
            norm_laplacian, 8 drop_first, 9 the embedding's capacity; 10 the map's state handle, 11 root, 12 n_dcs
            (MANIFOLD_FN_NONE: None), 13 n_branchings
  floats    0 reserved

CARE: once per call: a member route (the class's construction work: one route row and one capability read, as the
Python door's per-call route), one NEW, ONE fit, one free (the door's sequence); a sparse affinity becomes the member's
COO words in one parallel pass over the rows (the door reads a SciPy container's stored triples instead); the DPT op
reads the state's words in place. No loop over rows or elements runs serially here. State: none (nothing is kept
between calls; the member state of op 0 lives for the call only).
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberMatrix, MemberPlan, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_X_COO, member_new, member_call, member_free,
)
from core.member_convert import member_convert
from core.member_families import MEMBER_FAMILY_SPECTRAL
from core.member_route_rule import MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_route_resolve import member_route, member_route_words
from core.member_csr_input import MemberCsr, member_csr_admit, member_csr_offsets_check, MEMBER_LAYOUT_SPARSE
from core.member_state_table import member_state_find, MEMBER_STATE_LIBRARY
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_read
from core.result_store import ResultArray
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.spectral_native_api import (
    SpectralDriver, SpectralInput, SpectralEmbeddingRequest, SpectralEmbeddingOptions, SPECTRAL_DPT,
)

comptime MANIFOLD_FN_ABI = "mojolearn.manifold.functions.v1"
comptime MANIFOLD_FN_SPECTRAL_EMBEDDING = 0
comptime MANIFOLD_FN_DIFFUSION_PSEUDOTIME = 1
comptime MANIFOLD_FN_OPERATION_COUNT = 2
comptime MANIFOLD_FN_ADDRESSES = 4
comptime MANIFOLD_FN_INTS = 16
comptime MANIFOLD_FN_FLOATS = 1
comptime MANIFOLD_FN_OPERATIONS = "0 spectral_embedding -;1 diffusion_pseudotime -"
#: An int param's None where 0 and -1 are values a caller may give (n_dcs).
comptime MANIFOLD_FN_NONE = -9223372036854775808

#: spectral/spectral_member.mojo's kind and words (the door's `_se_words`, bindings/member_spectral_boundary_door.mojo
#: :290-299 and :1511-1514; the member reads them at :385-405)
comptime _KIND_EMBEDDING = 1
comptime _AFF_NN = 0
comptime _AFF_PRECOMPUTED = 1
comptime _AFF_RBF = 2
comptime _AFF_PNN = 3
comptime _SE_NO_AFFINITY = 2

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _SinkPtr = MutPointer[List[ResultArray], MutUntrackedOrigin]
comptime _CallPtr = MutPointer[NativeDescriptorCall, MutUntrackedOrigin]
comptime _DTYPE_MASK = 255


# ---- op 0: spectral_embedding


def _coo_of_csr(address: Int, dtype: Int, rows: Int, cols: Int, mut row_words: List[Int32],
                mut csr: MemberCsr) raises -> List[Int]:
    """A CSR affinity (the one CSR admission, core/member_csr_input.mojo) as the member's COO words [rows, columns,
    values, count] (spectral/spectral_member.mojo `_given_coo`: int32 rows, int32 columns, float32 values): the row
    of each stored entry written by its row's task (one parallel pass), the columns and values the admitted ones
    (`csr` holds them: the caller names it past the fit), in stored order (the door's `_coo_triples` reads a SciPy
    container's stored triples in the same order)."""
    csr = member_csr_admit(MemberMatrix(address, rows, cols, dtype), "spectral_embedding", False)
    member_csr_offsets_check(csr, "spectral_embedding")
    var nnz = csr.nnz
    row_words = List[Int32](unsafe_uninit_length=max(nnz, 1))
    var dst = Int(row_words.unsafe_ptr())
    var offsets = csr.words[0]
    var tasks = host_predict_task_count_work(rows, max(nnz, rows))
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(t: Int) {imm dst, imm offsets, imm rows, imm chunk}:
        var d = _I32P(unsafe_from_address=dst)
        var o = _I64P(unsafe_from_address=offsets)
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # native input marshaling: this task's rows
            for e in range(Int(o[r]), Int(o[r + 1])):  # native input marshaling: the row's stored entries
                d[e] = Int32(r)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    var words: List[Int] = [dst, csr.words[1], csr.words[2], nnz]
    _ = len(row_words)  # written through `dst` above
    return words^


def _square_text(rows: Int, cols: Int) -> String:
    return ("mojolearn SpectralEmbedding: with affinity='precomputed', X must be a square affinity matrix or a SciPy "
        + "sparse matrix, got shape (" + String(rows) + ", " + String(cols) + ")")


def _spectral_embedding(a: _IP, q: _IP) raises:
    var n = q[1]
    var cols = q[2]
    var k = q[3]
    var affinity = q[4]
    if a[3] == 0 or q[9] < n * k:
        raise Error("RuntimeError: manifold function entry: the embedding buffer is shorter than n x n_components")
    # the member and its route on this column (the door's `_se_route` for the function form), its NEW words (the
    # door's `_se_words` with gamma None: 1.0 and the automatic-gamma bit; eigen_tol None: float32 1e-5)
    var plan = member_route(MEMBER_FAMILY_SPECTRAL, _KIND_EMBEDDING, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE,
                            MEMBER_ROUTE_VENDOR)
    var automatic = (1 if q[6] == 0 else 0) + 2
    var words: List[Float64] = [Float64(_KIND_EMBEDDING), 0.0, Float64(k), 0.0, Float64(q[6]),
        Float64(Float32(1e-5)), bitcast[DType.float64](Int64(q[5])), -1.0, Float64(affinity), 0.0, 1.0, 0.0,
        1.0 if q[8] != 0 else 0.0, 1.0 if q[7] != 0 else 0.0, Float64(automatic), -1.0, Float64(_SE_NO_AFFINITY)]
    # [11] the fit entry serves a dense affinity: the route's capability word (core/member_route_rows_fam2d.mojo
    # `fam2d_route_words`, the door's `_se_route` answer)
    member_route_words(MEMBER_FAMILY_SPECTRAL, _KIND_EMBEDDING, plan, words)
    var fit_dense = words[11] != 0.0
    plan.params = words^
    # X per affinity (the door's `_se_input`, bindings/member_spectral_boundary_door.mojo:1283-1357)
    var base = q[0] & _DTYPE_MASK
    var sparse = (q[0] & MEMBER_LAYOUT_SPARSE) != 0
    var x = MemberMatrix(a[0], n, cols, MEMBER_F32)
    var flags = 0
    var f32 = List[Float32]()
    var f64 = List[Float64]()
    var coo_rows = List[Int32]()
    var coo = List[Int]()
    var csr = MemberCsr()
    if sparse:
        if affinity != _AFF_PRECOMPUTED and affinity != _AFF_PNN:
            raise Error("TypeError: mojolearn spectral_embedding: a sparse A is read for affinity 'precomputed' and "
                + "'precomputed_nearest_neighbors'; give a dense A for this affinity")
        if n != cols:
            raise Error(_square_text(n, cols))
        coo = _coo_of_csr(a[0], q[0], n, cols, coo_rows, csr)
        x = MemberMatrix(Int(coo.unsafe_ptr()), n, cols, MEMBER_F32)
        flags = MEMBER_X_COO
    elif affinity == _AFF_PRECOMPUTED and not fit_dense:
        # a dense 'precomputed' affinity on a fit entry without the dense capability: its float64 words (the door's
        # `_coo_triples` count and fill read the matrix widened to float64)
        if n != cols:
            raise Error(_square_text(n, cols))
        if base == MEMBER_F64:
            x = MemberMatrix(a[0], n, cols, MEMBER_F64)
        else:
            f64 = List[Float64](unsafe_uninit_length=max(n * cols, 1))
            member_convert(a[0], base, cols, Int(f64.unsafe_ptr()), MEMBER_F64, n, cols, False)
            x = MemberMatrix(Int(f64.unsafe_ptr()), n, cols, MEMBER_F64)
    else:
        if affinity == _AFF_PRECOMPUTED and n != cols:
            raise Error(_square_text(n, cols))
        if base != MEMBER_F32:
            f32 = List[Float32](unsafe_uninit_length=max(n * cols, 1))
            member_convert(a[0], base, cols, Int(f32.unsafe_ptr()), MEMBER_F32, n, cols, False)
            x = MemberMatrix(Int(f32.unsafe_ptr()), n, cols, MEMBER_F32)
    var call = member_new(plan)
    try:
        call.x = x
        call.flags = flags
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(a[3], n, k)
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    finally:
        member_free(plan, call)
    # every buffer the member read through `call.x` above, named past the fit
    _ = len(f32)
    _ = len(f64)
    _ = len(coo_rows)
    _ = len(coo)
    _ = csr^


# ---- op 1: diffusion_pseudotime


def _pseudotime(a: _IP, q: _IP) raises:
    comptime who = "diffusion_pseudotime"
    # n_branchings first: branch detection (Scanpy's n_branchings > 0) is another algorithm (the door's order)
    var n_branchings = q[13]
    if n_branchings < 0:
        raise Error("ValueError: " + who + ": n_branchings must be 0, got " + String(n_branchings))
    if n_branchings > 0:
        raise Error("NotImplementedError: " + who + ": n_branchings=" + String(n_branchings)
                    + " (branch detection, Scanpy's tl.dpt n_branchings > 0) is not implemented; pass 0")
    var entry = member_state_find(q[10])
    ref record = entry[].record
    if record.name != "DiffusionMap":
        raise Error("TypeError: " + who + ": the map must be a mojolearn.manifold.DiffusionMap, got <class '"
                    + record.name + "'>")
    if entry[].library != MEMBER_STATE_LIBRARY:
        raise Error("ValueError: " + who + ": the map was made by another Mojolearn library in this process (another"
                    + " column or mode); a query of a fitted map runs where the map lives: call it through that library")
    if len(record.fitted_shape) == 0:
        raise Error("NotFittedError: This DiffusionMap instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using pseudotime.")
    ref e = schema_estimator_ref(record.index)[]  # read in place (core/member_schema_cache.mojo)
    var vectors_at = -1
    var values_at = -1
    for i in range(len(e.attributes)):  # small-loop(the estimator's attributes, once per call)
        if e.attributes[i].name == "embedding_":
            vectors_at = i
        elif e.attributes[i].name == "eigenvalues_":
            values_at = i
    if vectors_at < 0 or values_at < 0:
        raise Error("RuntimeError: mojolearn core: the DiffusionMap schema publishes no embedding_ / eigenvalues_ "
                    + "attribute (core/schema of DiffusionMap)")
    var vectors = schema_attribute_read(entry[].plan, record, entry[].state, e, vectors_at)
    var values = schema_attribute_read(entry[].plan, record, entry[].state, e, values_at)
    var n = vectors.rows
    var stride = vectors.cols
    var vector_words = vectors.data
    var value_words = values.data
    # float32 rows as the door admits them (`admit_typed(..., "<f4", ...)`): the state's own words when they already
    # are, else one conversion
    var own_vectors = List[Float32]()
    var own_values = List[Float32]()
    if (vectors.dtype & _DTYPE_MASK) != MEMBER_F32 or vectors.stride != stride:
        own_vectors = List[Float32](unsafe_uninit_length=max(n * stride, 1))
        member_convert(vectors.data, vectors.dtype & _DTYPE_MASK, vectors.stride, Int(own_vectors.unsafe_ptr()),
                       MEMBER_F32, n, stride, False)
        vector_words = Int(own_vectors.unsafe_ptr())
    var value_count = values.rows * values.cols
    if (values.dtype & _DTYPE_MASK) != MEMBER_F32:
        own_values = List[Float32](unsafe_uninit_length=max(value_count, 1))
        member_convert(values.data, values.dtype & _DTYPE_MASK, value_count, Int(own_values.unsafe_ptr()),
                       MEMBER_F32, 1, value_count, False)
        value_words = Int(own_values.unsafe_ptr())
    if value_count != stride:
        raise Error("ValueError: " + who + ": the map holds " + String(value_count) + " eigenvalues for "
                    + String(stride) + " components")
    var root = q[11]
    if root < 0 or root >= n:
        raise Error("ValueError: " + who + ": root=" + String(root) + " is not a cell of the map (it has "
                    + String(n) + ")")
    var used = stride
    if q[12] != MANIFOLD_FN_NONE:
        used = q[12]
        if used < 1 or used > stride:
            raise Error("ValueError: " + who + ": n_dcs=" + String(used) + " must be in [1, " + String(stride)
                        + "], the map's components; compute the map with more components first")
    if a[2] == 0:
        raise Error("RuntimeError: manifold function entry: the request names no spectral entry")
    var driver = SpectralDriver(_CallPtr(unsafe_from_address=a[2])[0])
    var pseudotime = List[UInt8](unsafe_uninit_length=max(n * 4, 8))
    var scale = List[Float32](length=1, fill=Float32(0))
    var request = SpectralEmbeddingRequest(
        SpectralInput(value_words, 0, 0, vector_words, SPECTRAL_DPT, n, used, 0, 0, Int(scale.unsafe_ptr())),
        Int(pseudotime.unsafe_ptr()), SpectralEmbeddingOptions(stride, 1, root, False, False, 0, 0.0))
    var n_out = driver.embed(request)
    _ = vectors^  # the state's words (or their conversion), read by the kernel above
    _ = values^
    _ = len(own_vectors)
    _ = len(own_values)
    if n_out != 1:
        raise Error("RuntimeError: mojolearn diffusion_pseudotime: the kernel returned " + String(n_out)
                    + " columns where 1 was expected")
    if not (scale[0] >= Float32(0)):
        raise Error("ValueError: " + who + ": no cell has a finite distance to the root")
    if a[1] == 0:
        raise Error("RuntimeError: manifold function entry: the request names no result sink")
    _SinkPtr(unsafe_from_address=a[1])[].append(ResultArray(String("pseudotime"), MEMBER_F32, 1, n, 0,
                                                            pseudotime^))


# ---- THE ENTRY


def manifold_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != MANIFOLD_FN_ADDRESSES or np != MANIFOLD_FN_INTS or nf != MANIFOLD_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: manifold function entry: the request layout differs")
        var a = _IP(unsafe_from_address=aa)
        var q = _IP(unsafe_from_address=pp)
        if operation == MANIFOLD_FN_SPECTRAL_EMBEDDING:
            _spectral_embedding(a, q)
        elif operation == MANIFOLD_FN_DIFFUSION_PSEUDOTIME:
            _pseudotime(a, q)
        else:
            raise Error("RuntimeError: unknown manifold function " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
