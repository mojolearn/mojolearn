# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
                             C STATE HANDLE (core/member_state_table.mojo `member_state_find`); n_branchings, the class
                             and the library checked here (the function form's checks before the map is read); then
                             ONE BODY (audit-p3-f7): the map's own pseudotime QUERY (lane N-SIGSPEC,
                             spectral/diffmap_member.mojo `diffmap_pseudotime`: the door's refusals in its order and
                             its one SPECTRAL_DPT embed on the map's route), the pseudotimes into a RESULT this entry
                             mints (field "pseudotime", float32, one per node; with n_branchings the int32 fields
                             "groups", "order" and "order_indices" after it, spectral/dpt_branch_words.mojo).

THE REQUEST (MANIFOLD_FN_ADDRESSES 4, MANIFOLD_FN_INTS 16, MANIFOLD_FN_FLOATS 1; all words borrowed until return):
  addresses 0 A (float32 / float64 rows, or a mojolearn_sparse descriptor: its dtype word carries
            MEMBER_LAYOUT_SPARSE), 1 and 2 reserved (0: audit-p3-f7 removed the lane's result sink and the spectral
            companion entry the one-body query made unnecessary), 3 the embedding (F32 [n,c]: the caller's dst or a
            core buffer)
  result    op 1: the RESULT handle this entry minted (core/result_store.mojo `result_mint`), 0 when it keeps none (the
            "entry_result" form of lanes F2a S10 / F3b SN2: ONE mechanism for every output sized after the call); op 0:
            the notice bits of its row's hidden result word (1: A is not symmetric; audit w1025a)
  ints      0 A's dtype word (its device bit: float32 rows lent where they lie), 1 n, 2 A's columns, 3 n_components, 4 affinity (0 nearest_neighbors, 1 precomputed, 2
            rbf, 3 precomputed_nearest_neighbors), 5 random_state (None: 0), 6 n_neighbors (None: 0), 7
            norm_laplacian, 8 drop_first, 9 the embedding's capacity; 10 the map's state handle, 11 root, 12 n_dcs
            (MANIFOLD_FN_NONE: None), 13 n_branchings, 14 allow_kendall_tau_shift
  floats    0 min_group_size (op 1)

CARE: once per call: a member route (the class's construction work: one route row and one capability read, as the
Python door's per-call route), one NEW, ONE fit, one free (the door's sequence); a sparse affinity becomes the member's
COO words in one parallel pass over the rows (the door reads a SciPy container's stored triples instead); the DPT op
reads the state's words in place. No loop over rows or elements runs serially here. State: the embedding's route, resolved once per library (`_se_route`); nothing else is kept
between calls (the member state of op 0 lives for the call only).
"""
from std.memory.alloc import unsafe_alloc
from std.memory import bitcast, unsafe_memcpy
from std.atomic import Atomic, Ordering
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock, shared_slot_wait_lock
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberMatrix, MemberPlan, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_PREDICT, MEMBER_X_COO, MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_FAMILY, member_new,
    member_call, member_call_of, member_free,
)
# lane w925a: A lent on the device
from core.member_abi import MEMBER_HOME_HANDOFF, MEMBER_X_UNTESTED, member_kind_capabilities
from core.member_device_io import member_device_x
from core.member_notices import member_notices_take
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.device_lent import LentSlots, lent_home
from core.device_write import on_device
from core.lent_sparse import HomeSparse
from core.session_context import sequence_ctx
from core.host_finite_scan import host_all_finite_f32
from core.member_convert import member_convert
from core.member_families import MEMBER_FAMILY_SPECTRAL
from core.member_route_rule import MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_route_resolve import member_route, member_route_words
from core.member_csr_input import (
    MemberCsr, member_csr_admit, member_csr_offsets_check, MEMBER_LAYOUT_SPARSE,
)
from core.member_state_entry import member_state_find, MEMBER_STATE_LIBRARY
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_read
from core.result_store import ResultArray, result_mint
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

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
#: The DiffusionMap pseudotime QUERY's block (call.block of MEMBER_OP_PREDICT with MEMBER_FAMILY_QUERY): lane
#: N-SIGSPEC's spectral/diffmap_member.mojo DIFFMAP_PSEUDOTIME (= MEMBER_BLOCK_FAMILY + 16; core/schema/spectral.json
#: DiffusionMap "pseudotime" query 80). MERGE NOTE (audit-p3-f7-RESULT.md): once N-SIGSPEC is merged, import
#: DIFFMAP_PSEUDOTIME from spectral.diffmap_member in place of this line (the same number).
comptime _DIFFMAP_PSEUDOTIME = MEMBER_BLOCK_FAMILY + 16
#: Python's refusals of a SciPy A that the function's admission walk does not take (module note of op 0)
comptime _SEQUENTIAL_TEXT = ("TypeError: Sequential requires native input types; Python-defined protocols and subclasses "
    + "are not supported")

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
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
            for e in range(Int(o[unsafe_offset=r]), Int(o[unsafe_offset=r + 1])):  # native input marshaling: the row's stored entries
                d[unsafe_offset=e] = Int32(r)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    var words: List[Int] = [dst, csr.words[1], csr.words[2], nnz]
    _ = len(row_words)  # written through `dst` above
    return words^


def _square_text(rows: Int, cols: Int) -> String:
    # lane AUDIT-W2-CORE: the refusal carries Python's exception class word (ValueError)
    return ("ValueError: mojolearn SpectralEmbedding: with affinity='precomputed', X must be a square affinity matrix or a SciPy "
        + "sparse matrix, got shape (" + String(rows) + ", " + String(cols) + ")")


# ---- THE EMBEDDING'S ROUTE, resolved once per library (lane care-spine; care-classical's note): `member_route` walks
# the family rows and resolves the entry and the device-work address, and `member_route_words` reads the route's
# capability word; both answer the same for every call of one library (the route depends on the column only). Kept
# in one process-wide slot, one section per library column (core/function_route.mojo's form), written once under its
# lock and read with an acquire load: a call pays one load and a copy of the plan.

comptime _SE_SECTIONS = 16
comptime _SE_SECTION = (MEMBER_ROUTE_DEVICE * 4 + MEMBER_ROUTE_VENDOR) * 2 + MEMBER_ROUTE_MODE


struct _SeRoute(Movable):
    var plan: MemberPlan
    var dense: Bool  # the route's word [11]: the fit entry serves a dense affinity

    def __init__(out self, var plan: MemberPlan, dense: Bool):
        self.plan = plan^
        self.dense = dense


struct _SeRoutes(Defaultable, Movable):
    var lock: List[Int64]
    var routes: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.routes = List[Int64](length=_SE_SECTIONS, fill=Int64(0))


comptime _SE_ROUTES = SharedSlot[_SeRoutes, "MojolearnSpectralFnRouteV1", 1]
comptime _SeRoutePtr = MutPointer[_SeRoute, MutUntrackedOrigin]


def _se_route() raises -> _SeRoutePtr:
    """The embedding's route on this library's column, built at its first use (a refusal builds and keeps nothing)."""
    var table = _SE_ROUTES.get_or_create_ptr()
    var word = rebind[_I64P](table[].routes.unsafe_ptr()).unsafe_offset(_SE_SECTION)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if address != 0:
        return _SeRoutePtr(unsafe_from_address=address)
    var lock = rebind[_I64P](table[].lock.unsafe_ptr())
    shared_slot_wait_lock(lock)  # lane concurrency: held across the route's resolution (first use), so a waiter yields
    try:
        address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
        if address == 0:
            var plan = member_route(MEMBER_FAMILY_SPECTRAL, _KIND_EMBEDDING, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE,
                                    MEMBER_ROUTE_VENDOR)
            var probe = List[Float64](length=17, fill=0.0)
            member_route_words(MEMBER_FAMILY_SPECTRAL, _KIND_EMBEDDING, plan, probe)
            var kept = unsafe_alloc[_SeRoute](1)
            kept.unsafe_write(_SeRoute(plan^, probe[11] != 0.0))
            address = Int(kept)
            Atomic.store[ordering=Ordering.RELEASE](word, Int64(address))
    finally:
        shared_slot_unlock(lock)
    return _SeRoutePtr(unsafe_from_address=address)


def _spectral_embedding(a: _IP, q: _IP) raises -> Int:
    """The embedding into the caller's buffer. Returns the notice bits of the row's hidden result word: 1 when A is a
    precomputed affinity that is not symmetric (the member's one notice, MEMBER_NOTICE_NOT_SYMMETRIC)."""
    var n = q[unsafe_offset=1]
    var cols = q[unsafe_offset=2]
    var k = q[unsafe_offset=3]
    var affinity = q[unsafe_offset=4]
    if a[unsafe_offset=3] == 0 or q[unsafe_offset=9] < n * k:
        raise Error("RuntimeError: manifold function entry: the embedding buffer is shorter than n x n_components")
    # the member and its route on this column (the door's `_se_route` for the function form), its NEW words (the
    # door's `_se_words` with gamma None: 1.0 and the automatic-gamma bit; eigen_tol None: float32 1e-5)
    # (lane care-spine: resolved once per library, `_se_route`; was `member_route` + `member_route_words` per call)
    ref route = _se_route()[]
    var plan = route.plan.copy()
    var automatic = (1 if q[unsafe_offset=6] == 0 else 0) + 2
    var words: List[Float64] = [Float64(_KIND_EMBEDDING), 0.0, Float64(k), 0.0, Float64(q[unsafe_offset=6]),
        Float64(Float32(1e-5)), bitcast[DType.float64](Int64(q[unsafe_offset=5])), -1.0, Float64(affinity), 0.0, 1.0, 0.0,
        1.0 if q[unsafe_offset=8] != 0 else 0.0, 1.0 if q[unsafe_offset=7] != 0 else 0.0, Float64(automatic), -1.0, Float64(_SE_NO_AFFINITY)]
    # [11] the fit entry serves a dense affinity: the route's capability word (core/member_route_rows_fam2d.mojo
    # `fam2d_route_words`, the door's `_se_route` answer)
    var fit_dense = route.dense
    words[11] = 1.0 if fit_dense else 0.0
    plan.params = words^
    # X per affinity (the door's `_se_input`, bindings/member_spectral_boundary_door.mojo:1283-1357)
    var base = q[unsafe_offset=0] & _DTYPE_MASK
    var sparse = (q[unsafe_offset=0] & MEMBER_LAYOUT_SPARSE) != 0
    var x = MemberMatrix(a[unsafe_offset=0], n, cols, MEMBER_F32)
    var flags = 0
    var f32 = List[Float32]()
    var narrow = List[Float32]()
    var f64 = List[Float64]()
    var coo_rows = List[Int32]()
    var coo = List[Int]()
    var csr = MemberCsr()
    var home = HomeSparse()  # a sparse A with parts lent on the device, brought home: read until the fit has returned
    var slots = LentSlots()
    var at = a[unsafe_offset=0]
    var handed = False
    if not sparse and on_device(q[unsafe_offset=0]):
        # (lane w925a) rows lent on the device: the fit's hand-off X where the affinity's fit reads one, tested there by
        # the member in the words below; an n x n matrix ('precomputed', 'precomputed_nearest_neighbors') too (lane
        # w1025), tested by the affinity's own refusals. On every GPU (audit w1025a: Metal's came to the host, though the
        # member copies the slot into a buffer of its own context, which a Metal queue may do;
        # core/device_store.mojo `store_from`)
        if affinity == _AFF_PRECOMPUTED and n != cols:
            raise Error(_square_text(n, cols))
        handed = n * cols > 0 and member_device_x(member_kind_capabilities(plan), MEMBER_OP_FIT)
        if handed:
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                sequence_ctx().synchronize()  # the member copies the words on its own queue
            x.data = slots.slot(a[unsafe_offset=0], n * cols)
            x.home = MEMBER_HOME_HANDOFF
            flags = MEMBER_X_UNTESTED
        else:
            f32 = lent_home(a[unsafe_offset=0], n * cols)
            at = Int(f32.unsafe_ptr())
            x.data = at
    if handed:
        pass
    elif sparse:
        if affinity != _AFF_PRECOMPUTED and affinity != _AFF_PNN:
            # audit-p3-f7: Python's words. The Python function admits A through `classical_admit_value`
            # (bindings/member_spectral_boundary_door.mojo:1496) before `_se_input`; a SciPy container is no native
            # value type (bindings/classical_pandas_door.mojo:197-211 -> bindings/sequential_admission_door.mojo:265),
            # so a sparse A is refused there for 'nearest_neighbors' and for 'rbf' (the class's `_x_decomp_input`
            # densifies, but the function never reaches it). The C form serves the CSR A of the two precomputed
            # affinities, which `_se_input` reads as triples (Python's function refuses those too: ANDREW'S CALL).
            raise Error(_SEQUENTIAL_TEXT)
        if n != cols:
            raise Error(_square_text(n, cols))
        coo = _coo_of_csr(home.address_of(a[unsafe_offset=0]), q[unsafe_offset=0], n, cols, coo_rows, csr)
        x = MemberMatrix(Int(coo.unsafe_ptr()), n, cols, MEMBER_F32)
        flags = MEMBER_X_COO
    elif affinity == _AFF_PRECOMPUTED and not fit_dense:
        # a dense 'precomputed' affinity on a fit entry without the dense capability: its float64 words (the door's
        # `_coo_triples` count and fill read the matrix widened to float64)
        if n != cols:
            raise Error(_square_text(n, cols))
        if base == MEMBER_F64:
            x = MemberMatrix(at, n, cols, MEMBER_F64)
        else:
            f64 = List[Float64](unsafe_uninit_length=max(n * cols, 1))
            member_convert(at, base, cols, Int(f64.unsafe_ptr()), MEMBER_F64, n, cols, False)
            x = MemberMatrix(Int(f64.unsafe_ptr()), n, cols, MEMBER_F64)
    else:
        if affinity == _AFF_PRECOMPUTED and n != cols:
            raise Error(_square_text(n, cols))
        if base != MEMBER_F32:
            # (its own list: `f32` may hold a lent array's words brought home above, which `at` names)
            narrow = List[Float32](unsafe_uninit_length=max(n * cols, 1))
            member_convert(at, base, cols, Int(narrow.unsafe_ptr()), MEMBER_F32, n, cols, False)
            x = MemberMatrix(Int(narrow.unsafe_ptr()), n, cols, MEMBER_F32)
        # audit-p3-f7: the admissions' finite refusals, in their words (the member does not scan X: "X is admitted
        # finite by the caller", spectral/spectral_member.mojo:1502): 'rbf' bindings/cfb_spectral_admit_unpack.mojo:
        # 221-222 (`_x_decomp_input`), 'nearest_neighbors' bindings/member_spectral_boundary_door.mojo:1348-1349; the
        # precomputed affinities are refused by the member's own non-finite tests. One parallel scan per call.
        if (affinity == _AFF_RBF or affinity == _AFF_NN) and n * cols > 0:
            if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x.data), n * cols):
                # lane AUDIT-W2-CORE: the refusals carry Python's exception class word (ValueError)
                if affinity == _AFF_RBF:
                    raise Error("ValueError: X: input must be finite; NaN/inf are unsupported")
                raise Error("ValueError: mojolearn SpectralEmbedding: X contains NaN or infinity")
    var noted = List[Float64]()
    var call = member_new(plan)
    try:
        call.x = x
        call.flags = flags
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(a[unsafe_offset=3], n, k)
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
        member_notices_take(plan, call.state, noted)
    finally:
        member_free(plan, call)
    # every buffer the member read through `call.x` above, named past the fit
    slots.keep()
    _ = home^
    _ = len(f32)
    _ = len(narrow)
    _ = len(f64)
    _ = len(coo_rows)
    _ = len(coo)
    _ = csr^
    return 1 if len(noted) > 0 else 0


# ---- op 1: diffusion_pseudotime


def _pseudotime(q: _IP, f: _F64P, mut fields: List[ResultArray]) raises:
    comptime who = "diffusion_pseudotime"
    # the door's order (bindings/cfb_spectral_door.mojo:629-644): the map's class, where it lives, then n_branchings
    var entry = member_state_find(q[unsafe_offset=10])
    ref record = entry[].record
    if record.name != "DiffusionMap":
        raise Error("TypeError: " + who + ": the map must be a mojolearn.manifold.DiffusionMap, got <class '"
                    + record.name + "'>")
    if entry[].library != MEMBER_STATE_LIBRARY:
        raise Error("ValueError: " + who + ": the map was made by another Mojolearn library in this process (another"
                    + " column or mode); a query of a fitted map runs where the map lives: call it through that library")
    var n_branchings = q[unsafe_offset=13]
    if n_branchings < 0:
        raise Error("ValueError: " + who + ": n_branchings must be at least 0, got " + String(n_branchings))
    # ONE BODY (audit-p3-f7): the map's own pseudotime QUERY (lane N-SIGSPEC: spectral/diffmap_member.mojo
    # `diffmap_pseudotime`, reached as MEMBER_OP_PREDICT with MEMBER_FAMILY_QUERY on block DIFFMAP_PSEUDOTIME and the
    # option words [root, n_dcs, n_dcs given, n_branchings, min_group_size, allow_kendall_tau_shift]): its refusals (not
    # fitted, eigenvalue count, root, n_dcs, no finite distance) in the door's words and order, its one SPECTRAL_DPT
    # embed on the map's own route (the library that made it); this entry adds only what the function form checks before
    # it (n_branchings, the class, the library).
    # n: the map's node count, the fit's n_features_in_ (an imported map keeps no fitted shape: its embedding_'s rows)
    var n = -1
    if len(record.fitted_shape) > 0:
        n = record.fitted_shape[0]
    else:
        ref e = schema_estimator_ref(record.index)[]  # read in place (core/member_schema_cache.mojo)
        for i in range(len(e.attributes)):  # small-loop(the estimator's attributes, once per call)
            if e.attributes[i].name == "embedding_":
                try:
                    n = schema_attribute_read(entry[].plan, record, entry[].state, e, i).rows
                except:
                    n = -1
    if n < 0:
        raise Error("NotFittedError: This DiffusionMap instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using pseudotime.")
    var options: List[Float64] = [Float64(q[unsafe_offset=11]), 0.0 if q[unsafe_offset=12] == MANIFOLD_FN_NONE else Float64(q[unsafe_offset=12]),
                                  0.0 if q[unsafe_offset=12] == MANIFOLD_FN_NONE else 1.0,
                                  Float64(n_branchings), f[unsafe_offset=0], Float64(q[unsafe_offset=14])]
    var pseudotime = List[UInt8](unsafe_uninit_length=max(n * 4, 8))
    var call = member_call_of(entry[].plan, entry[].state)
    call.params = Int(options.unsafe_ptr())
    call.param_count = len(options)
    call.flags = MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY
    call.block = _DIFFMAP_PSEUDOTIME
    call.dst = MemberMatrix(Int(pseudotime.unsafe_ptr()), n, 1, MEMBER_F32)
    var words = List[Int32]()  # with branchings the query's int32 3 x n answer, one row a field
    if n_branchings > 0:
        words = List[Int32](unsafe_uninit_length=3 * n)
        call.y = MemberMatrix(Int(words.unsafe_ptr()), 3, n, MEMBER_I32)
    _ = member_call(entry[].plan.member, MEMBER_OP_PREDICT, call)
    _ = len(options)  # read through call.params above
    fields.append(ResultArray(String("pseudotime"), MEMBER_F32, 1, n, 0, pseudotime^))
    if n_branchings > 0:
        for k in range(3):  # small-loop(the three fields)
            var name = String("groups") if k == 0 else (String("order") if k == 1 else String("order_indices"))
            var row = List[UInt8](unsafe_uninit_length=4 * n)
            unsafe_memcpy(dest=row.unsafe_ptr(), src=words.unsafe_ptr().unsafe_offset(k * n).unsafe_bitcast[UInt8](),
                          count=4 * n)
            fields.append(ResultArray(name^, MEMBER_I32, 1, n, 0, row^))


# ---- THE ENTRY


def manifold_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != MANIFOLD_FN_ADDRESSES or np != MANIFOLD_FN_INTS or nf != MANIFOLD_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: manifold function entry: the request layout differs")
        var a = _IP(unsafe_from_address=aa)
        var q = _IP(unsafe_from_address=pp)
        # the fields of a RESULT this entry mints (the one mechanism of lanes F2a S10 / F3b SN2 "entry_result": the
        # entry's result word is a RESULT handle, 0 when nothing is kept); spectral_embedding writes the caller's dst
        var fields = List[ResultArray]()
        var handle = 0
        if operation == MANIFOLD_FN_SPECTRAL_EMBEDDING:
            handle = _spectral_embedding(a, q)  # (no RESULT: the notice bits)
        elif operation == MANIFOLD_FN_DIFFUSION_PSEUDOTIME:
            _pseudotime(q, _F64P(unsafe_from_address=ff), fields)
        else:
            raise Error("RuntimeError: unknown manifold function " + String(operation))
        if len(fields) > 0:
            handle = result_mint(-1, fields^)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
