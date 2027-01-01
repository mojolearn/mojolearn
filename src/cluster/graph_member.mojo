# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRAPH FAMILY AS A MEMBER (lane N-GRAPH, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1 and 7.1 row
N-GRAPH): PageRank, Louvain, Leiden, PAGA and PhenoGraph made BY NAME through the C library (member family GRAPH 59,
core/schema/graph.json), with no Python and no table a Python image publishes.

ONE BODY. Each estimator's public fit is today an adapter over an XNEIGHBORS member kind (core/xneighbors_member.mojo
kinds 11 .. 15: `_pr_fit`, `_lv_fit` (Louvain and Leiden), `_pa_fit`, `_ph_fit`; lane typed-core-L4 wave 5b), whose
NEW words carry the admitted graph's ADDRESSES (the Python door, bindings/xneighbors_public_door.mojo `_pagerank_public_fit`
.. `_phenograph_public_fit`, makes a NEW state per fit with them). This member is the C path's adapter over THE SAME
member entry (`xneighbors_member_v2`, called through the member ABI, never a copy of its bodies): its own state keeps
the schema's constructor words (the NEW words below); its FIT admits the call's graph in the Python door's order and
words, packs the XNEIGHBORS kind's NEW words exactly as the door packs them, and makes, fits and keeps ONE inner
XNEIGHBORS state per fit (the door's `member_new` + FIT), freeing the previous one when the new fit succeeded; its
EXPORT / IMPORT are the inner state's (the same blocks the door's PACK reads). So a C fit and a Python fit of the same
estimator on the same column run the same kernels with the same words: the same bits.

THE ROUTE: the XNEIGHBORS row's own entry (core/member_route_rows_graph.mojo: `xn_native_v1` of the host or the device
x_neighbors file, word XN_OPERATION_COUNT); the inner member reads `call.route.entry` as under the Python door, which
runs the same graph operations on the same image. The device-work lock is the outer call's (`member_call` of this
member's ref holds it; the inner ref carries none, so nothing is taken twice).

KINDS (NEW word 0) and NEW words (Float64, packed by the schema; core/schema/graph.json gives each word's parameter):
  0 PageRank (11 words, then tails): [1] alpha, [2] max_iter as given (the member takes Python's int() of it where the
    door does, after the vectors, and names it as given when the run does not converge), [3] tol, [4] the edge weights are used
    (`weight`: 0 for None or False, Python's `weight is None or weight is False`; 1 otherwise), [5] personalization's
    element count, [6] personalization given (0: None), [7] dangling's count, [8] dangling given, [9] nstart's count,
    [10] nstart given; then the given vectors' elements (float64 words, the schema's count_tail), end to end in that
    order (personalization, dangling, nstart). Each is rounded to float32 at FIT (the door's `admit_family` cast,
    core/admitted_input.mojo `admitted_cast_f32`) after the image's unit_ff capability and its length are checked,
    in the door's order (`_pr_unit_admit`).
  1 Louvain (5 words): [1] resolution, [2] threshold, [3] max_level (0: None), [4] labels numbered by size.
  2 Leiden (9 words): [1] n_iterations, [2] the quality code (neighbors/neighbors_graph_run.mojo XN_LEIDEN_*), [3]
    random_state's int64 bits (None: 0), [4] resolution (None: 1.0), [5] resolution given (0: None), [6] labels by
    size, [7] use_weights, [8] directed (None 2, True 1, False 0): 2 the directed form of the quality for an ASYMMETRIC
    adjacency only, 1 for every adjacency, 0 the undirected form (an asymmetric one on its symmetrised weights).
  3 PAGA (2 words): [1] model ('v1.2': 0).
  4 PhenoGraph (15 words): [1] clustering_algo (0 louvain, 1 leiden), [2] k, [3] prune, [4] min_cluster_size,
    [5] q_tol, [6] resolution_parameter (None: 1), [7] resolution_parameter given, [8] n_iterations, [9] the
    partition type's quality code, [10] seed's int64 bits (None: 0), [11] use_weights, [12] directed, [13] jaccard
    (0: the Gaussian kernel weights), [14] primary_metric (NearestNeighbors' metric code). The Leiden words [6] .. [11] hold their defaults under
    clustering_algo='louvain' (the schema's read_when), as the door's Louvain branch uses.

FIT (`call.x`): the graph as a dense float32 n x n adjacency (PhenoGraph: the data, n x d float32 rows), or a sparse X
(`call.x.dtype` carries MEMBER_LAYOUT_SPARSE: one borrowed mojolearn_sparse descriptor, docs/plans/
C_LIBRARY_SPARSE_INPUT.md 2.1, the ONE C form of core/member_csr_input.mojo, admitted by `member_csr_admit`: CSR,
zero- or one-based, int32 or int64 indices; `_graph`). PageRank, Louvain and Leiden read its values as the weights; a
NULL data array is Python's (indptr, indices, n) tuple, every edge weight 1. PAGA never reads the values; PhenoGraph
reads them only under jaccard=False, as the distances its Gaussian kernel weighs (a graph without values is refused
then). The offsets reach the kernels as int32 (the caller's zero-based int32 ones borrowed). PAGA reads `call.y`: the
group of each node as given (int32 borrowed; int64 / float32 / float64 by the door's `admit_typed(<i4)` rule, core/
admitted_convert.mojo). `fit_output` MEMBER_OP_PREDICT (Louvain, Leiden, PhenoGraph: fit_predict) writes labels_
(int32, n) into `dst` from the new state's block. A y given to the other four is ignored, as Python's fit(A, y=None)
ignores it. No weights, no row / column index, no device view.

BLOCKS: the inner kind's, by name or index, unchanged (core/xneighbors_member.mojo): PageRank 64 pagerank_ (float32
1 x n), 65 [n_iter_] (float64); Louvain / Leiden 64 labels_ (int32 1 x max(n, 1)), 65 [n_communities_, modularity_ or
quality_, n_levels_ or n_iterations_] (float64); PAGA 64 .. 66 connectivities_ (indptr, indices int32, data float32),
67 .. 69 connectivities_tree_, 70 group_sizes_ (int32 1 x n_groups); PhenoGraph 64 labels_, 65 .. 67 graph_ (indptr,
indices int32, data float32), 68 [n_communities_, Q_, n_iterations_] (float64). A view is valid until this state's next
fit, import or free. IMPORT: every kind, into its inner state (the inner PAGA and PhenoGraph kinds import since lane
META-SAVE, e0e3871ac5, core/xneighbors_member.mojo `_pa_import` / `_ph_import`; lane sfix-geo: this member still
refused them, so the C restore walk of PAGA and PhenoGraph failed).

LIFETIME: a fit reads the caller's graph, y and the NEW words only during the call (the inner kinds keep no fit buffer:
no MEMBER_BORROWS_FIT); the inner state owns every fitted word.

THE STORE: a process-wide store of fixed chunks (the core/split_member.mojo / core/xneighbors_member.mojo form): a slot
never moves once minted; the store's lock covers only mint, free and the handle lookup.

Cost (AGENTS.md "Care"): per fit, what the Python door does per fit: one graph admission (a CSR X's conversions and the
offsets' narrowing split over the host's cores; a dense X read in place), the vectors' float32 rounding (n words each,
split over the host's cores by the cast), one inner NEW, FIT and (for the previous fit) FREE, and for fit_predict one
copy of the n labels into the caller's dst. Nothing per row in a serial loop; nothing here runs inside a kernel loop.
Serial by nature: one member operation per call.
"""
from core.abi.abi_reads import MEMBER_READS_FIT_LABELS
from std.memory import unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberRef, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_EXPORT_OWN, member_call, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_core import MEMBER_GIL_FREE
# lane w1144: the graph, PAGA's groups and the labels in slots
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT
from core.io.io_enter import MemberHanded
from core.io.io_core import MemberHandoff, member_handoff_home, member_handoff_route, member_word_view, member_x_word
from core.io.io_words import member_handoff_label_codes, member_handoff_recoded
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft, member_call_at
from core.fold_x_word import fold_x_slot, fold_x_word
from core.prep_entry_table import xp_transport_call
from core.store_entry_table import xp_store_ref
from core.xp_dev_sparse import CSR_JOIN_DENSE, XP_DEV_CSR_JOIN
from std.memory import bitcast
from core.abi.abi_core import MEMBER_FIT_OPTIONS, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_HISTORY
from core.fit_history import FitHistory
from core.member_history import history_asked, history_export, history_import, history_walk_count
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from std.math import isinf
from core.admitted_convert import admitted_convert_vector
from core.admitted_input import admitted_cast_f32
from core.admitted_refusals import admitted_finite_wording
from core.cast_in import CAST_KIND_FLOAT
from core.tensor_view import shape_text
# THE ONE CSR FORM (lane M-MANI, core/member_csr_input.mojo, on the design's descriptor after its audit): called by name
from core.member_csr_input import MemberCsr, member_csr_admit, member_csr_given, MEMBER_SPARSE_ONE_BASED
from neighbors.neighbors_native_driver import XnDriver
from cluster.xneighbors_member import (
    xneighbors_member_v2, XNEIGHBORS_KIND_PAGERANK, XNEIGHBORS_KIND_LOUVAIN, XNEIGHBORS_KIND_LEIDEN,
    XNEIGHBORS_KIND_PAGA, XNEIGHBORS_KIND_PHENOGRAPH, LV_BLOCK_LABELS, PH_BLOCK_LABELS,
)
from neighbors.graph_fit_run import XN_CAPABILITY_UNIT, xn_capabilities_run
from neighbors.neighbors_graph_run import (
    xn_graph_square_check, xn_graph_csr_check, xn_unit_length_check, xn_unit_missing, xn_pagerank_converged_check,
    xn_leiden_kl_check, xn_leiden_iterations_check, xn_paga_size_check, xn_ph_k_check, xn_leiden_named_quality,
    xn_graph_dense_counts, xn_graph_dense_fill, XN_PH_LOUVAIN, xn_ph_distances_check, XN_ASYM_DIRECTED,
    XN_ASYM_SYMMETRISED, XN_ASYM_DIGRAPH,
)
from neighbors.neighbors_knn_run import KNN_DIST_L2_SQRT_EXPANDED

# ---- the kinds (core/schema/graph.json "kind", NEW word 0), their names, the lifecycle's refusal words and the X-shape
# admission: moved unchanged to the leaf cluster/graph_admit.mojo (sub-lane split-stack-nbr, 2026-12-08), so the
# host door reaches them without this member
from cluster.graph_admit import (
    GRAPH_KIND_PAGERANK, GRAPH_KIND_LOUVAIN, GRAPH_KIND_LEIDEN, GRAPH_KIND_PAGA, GRAPH_KIND_PHENOGRAPH,
    GRAPH_KIND_COUNT, graph_kind_name, _lifecycle_refusal, graph_member_admit_shape, _graph_empty_check,
)

# ---- the NEW word counts (before PageRank's tails) and PageRank's words (module note)
comptime GRAPH_PR_WORDS = 11
comptime GRAPH_LV_WORDS = 5
comptime GRAPH_LD_WORDS = 9
comptime GRAPH_PA_WORDS = 2
comptime GRAPH_PH_WORDS = 15
comptime GRAPH_PR_ALPHA = 1
comptime GRAPH_PR_MAX_ITER = 2
comptime GRAPH_PR_TOL = 3
comptime GRAPH_PR_WEIGHTED = 4
comptime GRAPH_PR_P_COUNT = 5
comptime GRAPH_PR_P_GIVEN = 6
comptime GRAPH_PR_D_COUNT = 7
comptime GRAPH_PR_D_GIVEN = 8
comptime GRAPH_PR_S_COUNT = 9
comptime GRAPH_PR_S_GIVEN = 10

# the inner XNEIGHBORS kinds' NEW word counts (core/xneighbors_member.mojo _PR_WORDS, _LV_WORDS, _LD_WORDS): an
# import into a state that was never fitted mints its inner state from that many words (the kind, then zeros)
comptime _XN_PR_WORDS = 14
comptime _XN_LV_WORDS = 11
comptime _XN_LD_WORDS = 12
comptime _XN_PA_WORDS = 7
comptime _XN_PH_WORDS = 16

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def graph_kind_labels(kind: Int) -> Bool:
    """The kinds with fit_predict (labels_ as the fit's output)."""
    return kind == GRAPH_KIND_LOUVAIN or kind == GRAPH_KIND_LEIDEN or kind == GRAPH_KIND_PHENOGRAPH


def _xn_kind(kind: Int) -> Int:
    """The XNEIGHBORS member kind a GRAPH kind runs on (core/xneighbors_member.mojo)."""
    if kind == GRAPH_KIND_PAGERANK:
        return XNEIGHBORS_KIND_PAGERANK
    if kind == GRAPH_KIND_LOUVAIN:
        return XNEIGHBORS_KIND_LOUVAIN
    if kind == GRAPH_KIND_LEIDEN:
        return XNEIGHBORS_KIND_LEIDEN
    if kind == GRAPH_KIND_PAGA:
        return XNEIGHBORS_KIND_PAGA
    return XNEIGHBORS_KIND_PHENOGRAPH


def _base_words(kind: Int) -> Int:
    if kind == GRAPH_KIND_PAGERANK:
        return GRAPH_PR_WORDS
    if kind == GRAPH_KIND_LOUVAIN:
        return GRAPH_LV_WORDS
    if kind == GRAPH_KIND_LEIDEN:
        return GRAPH_LD_WORDS
    if kind == GRAPH_KIND_PAGA:
        return GRAPH_PA_WORDS
    return GRAPH_PH_WORDS


@always_inline
def _inner_ref() -> MemberRef:
    """The XNEIGHBORS member entry (the one the Python door's plans name), with no device-work address: the outer
    call of this member holds the lock (module note)."""
    return MemberRef(EntryRef(xneighbors_member_v2, 0), 0)


# ---------------------------------------------------------------- the state store


struct GraphMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    # the NEW words as the schema packed them (module note), kept for every fit of this state
    var words: List[Float64]
    # the inner XNEIGHBORS state of the last successful fit or import (0: none)
    var inner: Int
    # the fitted graph's node count (fit_predict's label count)
    var n: Int
    # THE FIT HISTORY (lane w530-t11b, store_history: PageRank, Louvain, Leiden; core/member_history.mojo): this
    # state's rows, filled by the inner fit through the address `_inner_fit` hands it; MEMBER_BLOCK_HISTORY, the save
    # walk's FIRST block when kept (the inner state's walk follows, its indexes shifted by one)
    var history: FitHistory

    def __init__(out self):
        self.kind = 0
        self.words = List[Float64]()
        self.inner = 0
        self.n = 0
        self.history = FitHistory()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# GraphMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's emptied state is freed after the unlock). V3: the store became MemberStoreTable[GraphMemberSlot] (generation /
# live moved from the slot to the store's cell); name and version moved together.
# V4 (lane w530-t11b): the slot gained `history` (store_history).
comptime _STORE = MemberStore[GraphMemberSlot, "MojolearnGraphMemberStoreV4", 4, "GRAPH", _CHUNK, _INDEX_SPAN]
# store_history (lane w530-t11b): the FIT option word 0 of PageRank, Louvain and Leiden (core/schema/graph.json
# "fit_option": 0), read once per fit
comptime _FIT_OPTION_HISTORY = 0
comptime _SlotPtr = MutPointer[GraphMemberSlot, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock)."""
    var state = GraphMemberSlot()
    state.kind = Int(words[0])
    state.words = words^
    return _STORE.mint(state^)


# ---------------------------------------------------------------- the inner state


def _free_inner(route: DeviceRoute, state: Int):
    """Release an inner XNEIGHBORS state (0: nothing). Never raises: it runs on refusal paths too."""
    if state == 0:
        return
    var call = MemberCall(route, state)
    try:
        _ = member_call(_inner_ref(), MEMBER_OP_FREE, call)
    except:
        pass  # best effort: the refusal being raised is the caller's


def _inner_fit(call: _CallPtr, words: List[Float64], x: MemberMatrix, history: Int = 0, labels: Int = -1) raises -> MemberCall:
    """A NEW inner XNEIGHBORS state from `words` (the door's `member_new(plan)` with the same words), FIT over `x`
    (rows 0: the graph is a CSR in the words); the call holds the new state and the fit's `value`. The new state is
    freed on any refusal. `words` is read by NEW and FIT; the caller keeps it alive past this call. `history`
    (store_history, lane w530-t11b): this state's FitHistory address, handed to the inner FIT as its one option word
    (cluster/xneighbors_member.mojo `_graph_history`); 0 hands none (the FIT's old call). `labels` (lane w1144): the
    nodes of a kind with labels, whose fit writes a fit_predict's into the slot this call was given (`_labels_open` there),
    if it was given one; -1: another kind."""
    var inner = MemberCall(call[].route)
    inner.params = Int(words.unsafe_ptr())
    inner.param_count = len(words)
    _ = member_call(_inner_ref(), MEMBER_OP_NEW, inner)
    inner.x = x
    if labels >= 0 and call[].fit_output == MEMBER_OP_PREDICT and call[].dst.data < 0:
        if call[].dst.rows != labels or call[].dst.cols != 1:
            _free_inner(call[].route, inner.state)
            raise Error("ValueError: the output buffer holds one label per node, " + String(labels) + " of them")
        inner.dst = call[].dst  # (a slot's word)
    var option = List[Float64]()  # empty (no allocation) unless a fit asked
    if history != 0:
        option.append(Float64(history))
        inner.flags |= MEMBER_FIT_OPTIONS
        inner.params = Int(option.unsafe_ptr())
        inner.param_count = 1
    try:
        _ = member_call(_inner_ref(), MEMBER_OP_FIT, inner)
    except error:
        _free_inner(call[].route, inner.state)
        raise error^
    _ = len(words)  # read through the address above: named again past the fit
    _ = len(option)
    return inner^


def _write_labels(call: _CallPtr, fitted: MemberCall, n: Int, block: Int) raises:
    """fit_predict's output: the new state's labels_ (int32, n) into the caller's dst (one copy)."""
    var ex = MemberCall(call[].route, fitted.state)
    ex.block = block
    _ = member_call(_inner_ref(), MEMBER_OP_EXPORT, ex)
    ref dst = call[].dst
    if not dst.dense_host(MEMBER_I32) or dst.rows * dst.cols != n:
        raise Error("ValueError: the output buffer holds one label per node, " + String(n) + " of them")
    if n > 0:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=dst.data), src=_I32P(unsafe_from_address=ex.dst.data), count=n)


def _adopt(slot: _SlotPtr, call: _CallPtr, fitted: MemberCall, n: Int, labels_block: Int) raises:
    """The new inner state becomes the state's (fit_predict's labels written first); the previous one is freed. On a
    refusal the new state is freed and the previous fit stays (as the Python door leaves the model's fields)."""
    if call[].fit_output == MEMBER_OP_PREDICT and call[].dst.data >= 0:  # (a slot's were written by the inner fit)
        try:
            _write_labels(call, fitted, n, labels_block)
        except error:
            _free_inner(call[].route, fitted.state)
            raise error^
    var old = slot[].inner
    slot[].inner = fitted.state
    slot[].n = n
    _free_inner(call[].route, old)


# ---------------------------------------------------------------- the graph input


struct _Graph(Movable):
    """The admitted graph of one fit: a CSR (int32 offsets and columns, float32 values: the kernels' types) or a dense
    float32 matrix read in place. Held through the inner fit (AGENTS.md part 6: named again after it)."""
    var csr: Bool
    var n: Int
    var cols: Int
    var nnz: Int
    var indptr: Int
    var indices: Int
    var vals: Int
    var dense: Int
    var held: MemberCsr
    var offsets: List[Int32]
    var columns: List[Int32]
    # lane w1144: the slots a CSR made on the device lies in (`_slot_unweighted_csr`), freed when this value ends
    var slots: List[MemberLeft]

    def __init__(out self):
        self.csr = False
        self.n = 0
        self.cols = 0
        self.nnz = 0
        self.indptr = 0
        self.indices = 0
        self.vals = 0
        self.dense = 0
        self.held = MemberCsr()
        self.offsets = List[Int32]()
        self.columns = List[Int32]()
        self.slots = List[MemberLeft]()

    def view(self) -> MemberMatrix:
        """The inner fit's `x`: the dense matrix (a slot's word for one on the device), or nothing (a CSR rides in the NEW
        words)."""
        if self.csr:
            return MemberMatrix()
        return MemberMatrix(self.dense, self.n, self.cols)


def _graph(call: _CallPtr, est: String, square: Bool, weighted: Bool) raises -> _Graph:
    """The call's graph in the Python door's admission (bindings/neighbors_graph_native_door.mojo `_csr_lists`,
    `_adjacency`; `admit_family` of PhenoGraph's X). A sparse X (MOJOLEARN_LAYOUT_SPARSE, the design's descriptor:
    zero- or one-based, int32 or int64 indices) must be square (a SciPy CSR's stored shape, the door's words, before
    anything else is read), is admitted by the ONE C form (`member_csr_admit`; `weighted`: the door's `_csr_graph_of`,
    PageRank / Louvain / Leiden, whose NULL-data pattern form is Python's (indptr, indices, n) tuple, unweighted;
    else `_csr_of`, PAGA / PhenoGraph, whose values are never read), its offsets as the kernels' int32 (the caller's
    zero-based int32 offsets borrowed; any other narrowed once by the door's `_as_i32` = `admit_typed(<i4)` rule and
    words, core/admitted_convert.mojo), then the door's CSR check of indptr[n] against the stored entry count
    (`xn_graph_csr_check`, graph form: the door runs it for `_csr_graph_of`; for `_csr_of` a SciPy CSR always passes
    it and a C caller's malformed one would read past its indices, so it is refused in the same words). A dense X
    (already float32 from the host door's cast) is refused empty in `admit_family`'s words under the name "X" (the
    lifecycle's dense admission of PageRank / Louvain / Leiden / PAGA, bindings/family_public_lifecycle_pyapi_door.mojo
    :163, runs before the door's "adjacency" one; PhenoGraph's door admits "X"), then square for an adjacency
    (`square`), as `_adjacency` refuses it. Once per fit."""
    var g = _Graph()
    var x = call[].x
    if member_csr_given(x):
        xn_graph_square_check(x.rows, x.cols)
        g.held = member_csr_admit(x, est, pattern=weighted, read_values=weighted)
        g.csr = True
        g.n = g.held.rows
        g.cols = g.held.cols
        g.nnz = g.held.nnz
        var descriptor = _I64P(unsafe_from_address=x.data)
        if (Int(descriptor[unsafe_offset=9]) & 255) == MEMBER_I32 and (Int(descriptor[unsafe_offset=10]) & MEMBER_SPARSE_ONE_BASED) == 0:
            g.indptr = Int(descriptor[unsafe_offset=8])  # the caller's own zero-based int32 offsets, borrowed (no copy)
        else:
            g.offsets = List[Int32](unsafe_uninit_length=g.n + 1)
            _ = admitted_convert_vector(g.held.words[0], "<i8", Int(g.offsets.unsafe_ptr()), "<i4", g.n + 1)
            g.indptr = Int(g.offsets.unsafe_ptr())
        xn_graph_csr_check(g.n + 1, g.n, True, g.indptr, g.nnz, -1)
        g.indices = g.held.words[1]
        g.vals = g.held.words[2]
        return g^
    _graph_empty_check(x)  # (`_fit` made it already, outside the lifecycle wrapper: one compare)
    if not x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + est + " member reads X as a dense host float32 matrix or a sparse X "
            + "(MOJOLEARN_LAYOUT_SPARSE: a CSR mojolearn_sparse descriptor)")
    if square:
        xn_graph_square_check(x.rows, x.cols)
    g.n = x.rows
    g.cols = x.cols
    g.dense = x.data
    return g^


def _dense_unweighted_csr(mut g: _Graph):
    """A dense adjacency's nonzeros as CSR lists with no weights (the door's `_csr_of_dense(a, n, False)`, Leiden with
    use_weights=False): the counts, then the columns row by row (core/sparse_coo_csr_impl.mojo, parallel)."""
    var n = g.n
    g.offsets = List[Int32](length=n + 1, fill=Int32(0))
    var m = xn_graph_dense_counts(n, g.dense, Int(g.offsets.unsafe_ptr()))
    g.columns = List[Int32](length=max(m, 1), fill=Int32(0))
    xn_graph_dense_fill(n, g.dense, Int(g.offsets.unsafe_ptr()), Int(g.columns.unsafe_ptr()), 0, m)
    g.csr = True
    g.nnz = m
    g.indptr = Int(g.offsets.unsafe_ptr())
    g.indices = Int(g.columns.unsafe_ptr())
    g.vals = 0


def _slot_unweighted_csr(call: _CallPtr, mut g: _Graph) raises:
    """`_dense_unweighted_csr` of an adjacency in a slot (lane w1144): the same lists, found on the device in three slots
    `g` owns (XP_DEV_CSR_JOIN of one dense part: the words that are not zero, row by row, columns ascending), which the
    CSR operation reads there. Only their count comes home. Once per such fit."""
    var made = List[Int64](length=3, fill=Int64(-1))
    var one = Int(bitcast[DType.uint32](Float32(1.0)))
    var part: List[Int] = [g.n, 1, CSR_JOIN_DENSE, fold_x_slot(g.dense), 0, 0, g.n, 0, one]
    var at: List[Int] = [Int(made.unsafe_ptr())]
    var store = xp_store_ref(call[].route.mode, call[].route.vendor)
    var stored = xp_transport_call(store, XP_DEV_CSR_JOIN, at, part)
    for k in range(3):  # small-loop(the three lists)
        var h = MemberHandoff()
        h.store = store
        h.slot = Int(made[k])  # (written through its address above)
        h.rows = g.n + 1 if k == 0 else max(stored, 1)
        h.cols = 1
        g.slots.append(MemberLeft(h^))
    g.csr = True
    g.nnz = stored
    g.indptr = fold_x_word(Int(made[0]))
    g.indices = fold_x_word(Int(made[1]))
    g.vals = 0


# ---------------------------------------------------------------- PageRank


def _python_int(value: Float64) raises -> Int:
    """Python's `int()` of a number (truncation toward zero), its refusals in CPython's words: NaN, infinity, and a
    value the door's `Int(py=...)` cannot hold (a C long)."""
    if value != value:
        raise Error("ValueError: cannot convert float NaN to integer")
    if isinf(value):
        raise Error("OverflowError: cannot convert float infinity to integer")
    if value >= 9223372036854775808.0 or value < -9223372036854775808.0:
        raise Error("OverflowError: Python int too large to convert to C long")
    return Int(value)


def _python_str(value: Float64) -> String:
    """Python's `str()` of the given number as the refusal names it: a whole value as an int ("100"), else the float
    ("100.5"). A C value carries no int / float kind, so a whole float (Python "100.0") reads as the int."""
    if value == value and not isinf(value) and value < 9223372036854775808.0 and value >= -9223372036854775808.0:
        var whole = Int(value)
        if Float64(whole) == value:
            return String(whole)
    return String(value)


def _pr_vector(driver: XnDriver, words: List[Float64], count_word: Int, given_word: Int, mut at: Int, n: Int,
               what: String, mut caps: Int, mut dst: List[Float32]) raises -> Int:
    """One of PageRank's personalization / dangling / nstart vectors (the door's `_pr_unit_admit`): None is 0; a given
    one needs the image's unit_ff capability (read once per fit, `caps` -1 until then), is refused empty or of
    another length than n in the door's words, and is rounded to float32 once (split over the host's cores by the
    cast). Its address, or 0. `at` advances past its tail words either way."""
    var count = Int(words[count_word])
    var start = at
    at += count
    if words[given_word] == 0.0:
        return 0
    if caps < 0:
        caps = xn_capabilities_run(driver)
    if (caps & XN_CAPABILITY_UNIT) == 0:
        xn_unit_missing(what)
    if count == 0:
        # the door's admit_family of an empty vector (bindings/admitted_family_door.mojo `admit_family_refuse_empty`)
        raise Error("mojolearn: " + what + " is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) while "
            + "a minimum of 1 is required.")
    xn_unit_length_check(count, n, what)
    dst = List[Float32](unsafe_uninit_length=count)
    _ = admitted_cast_f32(Int(words.unsafe_ptr()) + start * 8, 8, 8, count, 1, 8, CAST_KIND_FLOAT,
                          _F32P(unsafe_from_address=Int(dst.unsafe_ptr())))
    return Int(dst.unsafe_ptr())


def _pr_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`PageRank.fit(A)`: the door's `_pagerank_public_fit` reads after its fit-stage parameters (the schema's): the
    graph, then the three vectors in its order, the inner fit, and the refusal of a run that did not converge with
    max_iter's text."""
    ref w = slot[].words
    var g = _graph(call, "PageRank", True, True)
    var n = g.n
    var driver = XnDriver(call[].route.entry.call)
    var caps = -1
    var at = GRAPH_PR_WORDS
    var p = List[Float32]()
    var d = List[Float32]()
    var s = List[Float32]()
    var p_at = _pr_vector(driver, w, GRAPH_PR_P_COUNT, GRAPH_PR_P_GIVEN, at, n, "personalization", caps, p)
    var d_at = _pr_vector(driver, w, GRAPH_PR_D_COUNT, GRAPH_PR_D_GIVEN, at, n, "dangling", caps, d)
    var s_at = _pr_vector(driver, w, GRAPH_PR_S_COUNT, GRAPH_PR_S_GIVEN, at, n, "nstart", caps, s)
    # the door's `int(max_iter)` here, after the vectors (bindings/xneighbors_public_door.mojo:2618; the schema packs
    # the value as given, no truncation): Python's int() and its refusals; the refusal of a run that does not converge
    # names max_iter as Python's str() of the given value (:2656 `family_str`)
    var max_iter = _python_int(w[GRAPH_PR_MAX_ITER])
    var binary = w[GRAPH_PR_WEIGHTED] == 0.0
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_PAGERANK), Float64(max_iter), w[GRAPH_PR_TOL],
        1.0 if binary else 0.0, w[GRAPH_PR_ALPHA], 1.0 if g.csr else 0.0, Float64(g.indptr), Float64(g.indices),
        Float64(g.vals), Float64(g.nnz), Float64(n), Float64(p_at), Float64(d_at), Float64(s_at)]
    var fitted = _inner_fit(call, words, g.view(), _history_address(slot))
    _ = len(words)
    _ = len(p)  # the vectors, the graph and the words are read by the fit through their addresses: named again past it
    _ = len(d)
    _ = len(s)
    _ = g^
    if fitted.value == 0.0:
        # not converged: the door freed its state, published nothing and refused with max_iter's text
        _free_inner(call[].route, fitted.state)
        xn_pagerank_converged_check(False, _python_str(w[GRAPH_PR_MAX_ITER]))
    _adopt(slot, call, fitted, n, 0)


# ---------------------------------------------------------------- Louvain / Leiden


def _lv_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`Louvain.fit(A)` / `fit_predict(A)`: the door's `_louvain_public_fit` reads after its fit-stage parameters: the
    graph, the inner fit (labels by size when label_order='size')."""
    ref w = slot[].words
    var g = _graph(call, "Louvain", True, True)
    var n = g.n
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_LOUVAIN), w[3], w[1], w[2], w[4], 1.0 if g.csr else 0.0,
        Float64(g.indptr), Float64(g.indices), Float64(g.vals), Float64(g.nnz), Float64(n)]
    var fitted = _inner_fit(call, words, g.view(), _history_address(slot), n)
    _ = len(words)
    _ = g^
    _adopt(slot, call, fitted, n, LV_BLOCK_LABELS)


def _ld_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`Leiden.fit(A)` / `fit_predict(A)`: the door's `_leiden_public_fit` reads after its fit-stage parameters:
    n_iterations as the door passes it (negative: -1), the graph, the Significance / Surprise check of the resolution
    and the weights, an unweighted dense graph's CSR lists (use_weights=False), the inner fit."""
    ref w = slot[].words
    var n_iterations = xn_leiden_iterations_check(Int(w[1]))
    # lane w749b: the name "ModularityVertexPartition" (its own code) takes no resolution but 1; one compare otherwise
    var quality = xn_leiden_named_quality(Int(w[2]), w[5] != 0.0, w[4], "resolution", "Leiden")
    var g = _graph(call, "Leiden", True, True)
    var n = g.n
    var use_weights = w[7] != 0.0
    # the door's "weighted" (:2847-2848): use_weights, and a CSR with its values (a NULL-data pattern CSR is Python's
    # (indptr, indices, n) tuple: unweighted)
    xn_leiden_kl_check(quality, w[5] != 0.0, w[4], use_weights and (not g.csr or g.vals != 0), "resolution",
                       "Leiden")
    if not use_weights and not g.csr:
        if g.dense < 0:
            _slot_unweighted_csr(call, g)
        else:
            _dense_unweighted_csr(g)
    var has_vals = g.csr and g.vals != 0 and use_weights
    # directed (word [8]: None 2, True 1, False 0). None: an ASYMMETRIC adjacency is a directed graph (Scanpy's default
    # there, an igraph digraph) and a symmetric one the undirected graph of before. True: a directed graph, symmetric or
    # not. False: an undirected graph, an asymmetric adjacency on its symmetrised weights (an igraph undirected graph of
    # the same edge list).
    var asym = XN_ASYM_DIRECTED
    if w[8] == 0.0:
        asym = XN_ASYM_SYMMETRISED
    elif w[8] == 1.0:
        asym = XN_ASYM_DIGRAPH
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_LEIDEN), Float64(n_iterations), Float64(quality), w[3], w[4],
        w[6], 1.0 if g.csr else 0.0, Float64(g.indptr), Float64(g.indices), Float64(g.vals) if has_vals else 0.0,
        Float64(g.nnz), Float64(n), Float64(asym)]
    var fitted = _inner_fit(call, words, g.view(), _history_address(slot), n)
    _ = len(words)
    _ = g^
    _adopt(slot, call, fitted, n, LV_BLOCK_LABELS)


# ---------------------------------------------------------------- PAGA


def _slot_groups(call: _CallPtr, mut held: List[MemberLeft]) raises -> Bool:
    """The groups of a float32 y in a slot (lane w1144) as int32 words in a slot `held` owns: the library's one encoder on the
    device finds its distinct whole numbers, which come home, and writes each row's place among them, and a launch over the
    table of the numbers writes the numbers. False, and nothing held, where a number is not whole or no int32."""
    var y = call[].y
    var values = List[UInt64]()
    var codes = MemberLeft(member_handoff_label_codes(call[].route, member_word_view(y.data, y.rows, 1), values))
    if not codes.slot.given():
        return False
    var table = List[Int32](capacity=len(values))
    for c in range(len(values)):  # small-loop(the distinct groups)
        var value = bitcast[DType.float64](values[c])
        if not (value >= -2147483648.0 and value <= 2147483647.0):
            return False
        table.append(Int32(Int(value)))
    member_handoff_recoded(codes.slot, table)
    held.append(codes^)
    return True


def _pa_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`PAGA.fit(A, y)`: the door's `_paga_public_fit` reads after model (the schema's): y required, the graph, the
    group labels as int32 (a vector), their count against the node count, the inner fit."""
    ref y = call[].y
    if not y.given():
        raise Error("TypeError: PAGA.fit() missing 1 required positional argument: 'y'")
    var g = _graph(call, "PAGA", True, False)
    var n = g.n
    # the door's `admit_typed(labels, "<i4", 1, "labels")` (:2971; bindings/admitted_input_unpack.mojo:1203-1238): the
    # rank and emptiness refusals in its words, then int32 as given (borrowed), any other numeric dtype by Array.astype's
    # rules (core/admitted_convert.mojo: a float truncated toward zero, NaN / infinity / a value outside int32 refused
    # in its words; split over the host's cores). The host door hands a float64 y on as float32 (its one cast).
    if y.cols != 1:
        var dims: List[Int] = [y.rows, y.cols]
        raise Error("mojolearn: labels must be 1-D, got 2-D shape " + shape_text(dims))
    var count = y.rows
    if count <= 0:
        raise Error("mojolearn: labels is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) while a "
            + "minimum of 1 is required.")
    var narrowed = List[Int32]()
    var labels = 0
    # (lane w1144) y in a slot: its whole numbers as int32 words in one of this fit's own, made on the device; a y that holds
    # another number comes home, once, counted, for the host's conversion and its refusals. (lane w1149) int32 groups are read
    # in the slot they came in, as they are: float32 has no word for each of them past 2^24
    var there = List[MemberLeft]()
    var home = List[Float32]()
    if y.data < 0 and not y.dense_host(MEMBER_I32):
        if not _slot_groups(call, there):
            home = member_handoff_home(call[].route, member_word_view(y.data, count, 1))
    if len(there) > 0:
        labels = member_x_word(there[0].slot.view())
    elif y.dense_host(MEMBER_I32):
        labels = y.data
    else:
        var source = Int(home.unsafe_ptr()) if y.data < 0 else y.data
        var typestr = String("")
        if y.dense_host(MEMBER_I64):
            typestr = "<i8"
        elif y.dense_host(MEMBER_F32):
            typestr = "<f4"
        elif y.dense_host(MEMBER_F64):
            typestr = "<f8"
        else:
            raise Error("TypeError: PAGA: y holds the group of each node as numbers (a dense host int32, int64, "
                + "float32 or float64 vector)")
        narrowed = List[Int32](unsafe_uninit_length=count)
        _ = admitted_convert_vector(source, typestr, Int(narrowed.unsafe_ptr()), "<i4", count)
        _ = len(home)  # read through `source` above
        labels = Int(narrowed.unsafe_ptr())
    xn_paga_size_check(n, count)
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_PAGA), 1.0 if g.csr else 0.0, Float64(g.indptr),
        Float64(g.indices), Float64(g.nnz), Float64(n), Float64(labels)]
    var fitted = _inner_fit(call, words, g.view())
    _ = len(words)
    _ = len(narrowed)
    _ = len(there)
    _ = g^
    _adopt(slot, call, fitted, n, 0)


# ---------------------------------------------------------------- PhenoGraph


def _ph_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`PhenoGraph.fit(X)` / `fit_predict(X)`: the door's `_phenograph_public_fit` reads after its fit-stage
    parameters (the schema's): Leiden's Significance / Surprise check (before X, as the door makes it), n_iterations
    as the door passes it, the data or the kNN graph and k against the sample count, the inner fit, X's finite
    status refused in the class's words."""
    ref w = slot[].words
    var algo = Int(w[1])
    var leiden = algo != XN_PH_LOUVAIN
    var n_iterations = -1
    var quality = 0
    if leiden:
        # lane w749b: "ModularityVertexPartition" by name takes no resolution but 1 (`xn_leiden_named_quality`)
        quality = xn_leiden_named_quality(Int(w[9]), w[7] != 0.0, w[6], "resolution_parameter", "PhenoGraph")
        xn_leiden_kl_check(quality, w[7] != 0.0, w[6], w[11] != 0.0, "resolution_parameter", "PhenoGraph")
        n_iterations = xn_leiden_iterations_check(Int(w[8]))
    # jaccard=False (word [13] 0): the Gaussian kernel weighs each edge's distance, so a kNN graph's values are read
    # (and required: `xn_ph_distances_check`); under the Jaccard weights they are never read, as before
    var gaussian = w[13] == 0.0
    var directed = w[12] != 0.0
    var g = _graph(call, "PhenoGraph", False, gaussian)
    var n = g.n
    var k = 0
    if not g.csr:
        k = Int(w[2])
        xn_ph_k_check(k, n)
    elif gaussian:
        xn_ph_distances_check(g.vals)
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_PHENOGRAPH), Float64(k), 1.0 if g.csr else 0.0,
        Float64(g.indptr), Float64(g.indices), Float64(g.nnz), Float64(n), w[3], Float64(algo),
        w[11] if leiden else 1.0, w[6] if leiden else 1.0, w[5], Float64(n_iterations), Float64(quality),
        w[10] if leiden else 0.0, w[4]]
    # primary_metric (word [14]) names the search of a data matrix; a neighbor graph was searched by its maker
    var metric = Float64(KNN_DIST_L2_SQRT_EXPANDED) if g.csr else w[14]
    if directed or gaussian or metric != Float64(KNN_DIST_L2_SQRT_EXPANDED):
        # the inner kind's four further words, sent only by a fit that asks for them (the default fit sends the
        # sixteen words of before)
        words.append(1.0 if directed else 0.0)
        words.append(1.0 if gaussian else 0.0)
        words.append(Float64(g.vals) if g.csr else 0.0)
        words.append(metric)
    var fitted = _inner_fit(call, words, g.view(), 0, n)
    _ = len(words)
    _ = g^
    var status = Int(fitted.value)
    if status != 0:
        # the door's PACK refusal of a non-finite X, in the class's words; nothing is kept
        _free_inner(call[].route, fitted.state)
        # with Python's class (scikit-learn's ValueError), as the C path's words carry it (core/member_admit_words.mojo
        # `member_value_error_finite`); it answered the bare text
        raise Error("ValueError: " + admitted_finite_wording("PhenoGraph"))
    _adopt(slot, call, fitted, n, PH_BLOCK_LABELS)


# ---------------------------------------------------------------- the operations


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    var kind = slot[].kind
    var name = graph_kind_name(kind)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + name + " member reads whole host views (no row or column index)")
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + name + " member fits no sample_weight")
    if call[].fit_output != 0 and (call[].fit_output != MEMBER_OP_PREDICT or not graph_kind_labels(kind)):
        member_unsupported(name, call[].fit_output)
    if kind == GRAPH_KIND_PHENOGRAPH:
        _ph_fit(slot, call)  # no lifecycle wrapper on the Python side (bindings/xneighbors_public_door.mojo:3196-3198)
        return
    if not member_csr_given(call[].x):
        _graph_empty_check(call[].x)  # the lifecycle's begin step: outside its refusal wrapper
    # store_history (lane w530-t11b): the FIT option word 0, read once per fit; PageRank one column a power iteration
    # [the sum |x' - x| the stop compares with n * tol], Louvain [modularity, level] a level, Leiden [quality,
    # iteration] an iteration; the inner fit adds the rows through the address `_inner_fit` hands it
    slot[].history.clear()
    if kind != GRAPH_KIND_PAGA and history_asked(call, _FIT_OPTION_HISTORY):
        # room once: PageRank's rows are at most its max_iter; Louvain's levels and Leiden's iterations have no cap
        # word (Leiden's n_iterations may be -1), so 64 rows are reserved and a longer fit grows the table
        if kind == GRAPH_KIND_PAGERANK:
            slot[].history.begin(1, Int(slot[].words[GRAPH_PR_MAX_ITER]))
        else:
            slot[].history.begin(2, 64)
    try:
        if kind == GRAPH_KIND_PAGERANK:
            _pr_fit(slot, call)
        elif kind == GRAPH_KIND_LOUVAIN:
            _lv_fit(slot, call)
        elif kind == GRAPH_KIND_LEIDEN:
            _ld_fit(slot, call)
        else:
            _pa_fit(slot, call)
    except error:
        slot[].history.clear()  # a refused fit keeps no rows
        raise _lifecycle_refusal(error, name, call[].x.rows, call[].x.cols)


def _history_address(slot: _SlotPtr) -> Int:
    """The FitHistory address a fit hands its inner FIT: 0 unless `_fit` began one (lane w530-t11b)."""
    return slot[].history.address() if slot[].history.columns > 0 else 0


# `_lifecycle_refusal`, `graph_member_admit_shape` and `_graph_empty_check`: moved unchanged to
# cluster/graph_admit.mojo (imported above).


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """The inner state's block (by name or index), as its view: valid until this state's next fit, import or free.
    MEMBER_EXPORT_OWN copies nothing: the inner kinds borrow no fit buffer."""
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        return
    if slot[].inner == 0:
        raise Error("NotFittedError: This " + graph_kind_name(slot[].kind) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    # lane w530-t11b: store_history's rows, by name (history_, rows 0: None) or as the walk's FIRST index when kept
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    var kept = history_walk_count(slot[].history)
    if not by_index and call[].block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)
        call[].out_cols = 0
        return
    var inner = MemberCall(call[].route, slot[].inner)
    inner.block = (call[].block - kept) if (by_index and call[].block > 0) else call[].block
    inner.flags = call[].flags
    _ = member_call(_inner_ref(), MEMBER_OP_EXPORT, inner)
    if by_index and kept == 1 and call[].block == 0:
        # the inner walk's first block was read only for its count (a view: no copy); the history is index 0
        history_export(slot[].history, call)
        call[].out_cols = inner.out_cols + 1
        return
    call[].dst = inner.dst
    call[].block = inner.block
    call[].out_cols = inner.out_cols + (kept if by_index else 0)


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """A block copied into the inner state (every inner kind imports: PageRank, Louvain, Leiden, and PAGA / PhenoGraph
    since lane META-SAVE); a state never fitted gets its inner state first (NEW from the kind and zero words: an
    import replaces every fitted word). Once per block."""
    var kind = slot[].kind
    if call[].block == MEMBER_BLOCK_HISTORY:
        # lane w530-t11b: a saved history, the walk's first block (this state's own; the inner state never sees it)
        history_import(slot[].history, call)
        return
    if slot[].inner == 0:
        var count = _XN_PR_WORDS if kind == GRAPH_KIND_PAGERANK else (
            _XN_LV_WORDS if kind == GRAPH_KIND_LOUVAIN else (
            _XN_LD_WORDS if kind == GRAPH_KIND_LEIDEN else (
            _XN_PA_WORDS if kind == GRAPH_KIND_PAGA else _XN_PH_WORDS)))
        var words = List[Float64](length=count, fill=0.0)
        words[0] = Float64(_xn_kind(kind))
        var made = MemberCall(call[].route)
        made.params = Int(words.unsafe_ptr())
        made.param_count = count
        _ = member_call(_inner_ref(), MEMBER_OP_NEW, made)
        _ = len(words)  # read by NEW through the address above
        slot[].inner = made.state
    var inner = MemberCall(call[].route, slot[].inner)
    inner.block = call[].block
    inner.flags = call[].flags
    inner.x = call[].x
    inner.classes = call[].classes
    _ = member_call(_inner_ref(), MEMBER_OP_IMPORT, inner)


def _capabilities(kind: Int, call: _CallPtr) -> Int:
    """The inner kind's mask (core/xneighbors_member.mojo `_capabilities`: every graph kind imports). THE DEVICE HAND-OFF
    (lane w1144) on a GPU route with the hand-off store: a dense adjacency, or PhenoGraph's rows, read in a slot
    (x_neighbors/graph_dev.mojo `GraphDev`; every stage of a fit runs on the device), PAGA's groups too, and a
    fit_predict's labels left in one."""
    var bits = MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    if not member_handoff_route(call[].route):
        return bits
    bits |= MEMBER_DEVICE_X_FIT
    if graph_kind_labels(kind):
        bits |= MEMBER_DEVICE_DST_CODES
    if kind == GRAPH_KIND_PAGA:
        bits |= MEMBER_DEVICE_Y_FIT
    return bits


def _outputs(kind: Int, call: _CallPtr) raises:
    """fit_predict's output (Louvain, Leiden, PhenoGraph): one int32 label per node. Every other result of the
    family is a fitted attribute."""
    call[].classes = 0
    if graph_kind_labels(kind) and (call[].flags == MEMBER_OP_PREDICT or call[].flags == MEMBER_OP_FIT):
        call[].out_cols = 1
        call[].out_dtype = MEMBER_I32
        return
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + graph_kind_name(kind) + " member writes no output for operation "
        + String(call[].flags) + "; its results are fitted attributes")


def _new(call: _CallPtr) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GRAPH member takes its kind as the first parameter")
    var given = _F64P(unsafe_from_address=call[].params)
    var kind = Int(given[unsafe_offset=0])
    if Float64(kind) != given[unsafe_offset=0] or kind < 0 or kind >= GRAPH_KIND_COUNT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown GRAPH member kind")
    var base = _base_words(kind)
    var need = base
    if kind == GRAPH_KIND_PAGERANK and call[].param_count >= base:
        # the three vectors' tails (module note)
        var count_words: List[Int] = [GRAPH_PR_P_COUNT, GRAPH_PR_D_COUNT, GRAPH_PR_S_COUNT]
        for i in range(len(count_words)):  # small-loop(the three vectors)
            var word = count_words[i]
            var count = Int(given[unsafe_offset=word])
            if count < 0 or Float64(count) != given[unsafe_offset=word]:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PageRank member's vector counts are whole and non-negative")
            need += count
    if call[].param_count != need:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + graph_kind_name(kind) + " member takes " + String(need) + " parameters, got "
            + String(call[].param_count))
    var words = List[Float64](length=need, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=given, count=need)
    call[].state = _mint(words^)


def _graph_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_FIT_LABELS
        if call[].state == 0:
            return MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        return _capabilities(_SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].kind, call)
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        var inner = held[].inner
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        _free_inner(call[].route, inner)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        # no state (member_outputs): the kind from the NEW words, as a state made from them would answer
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GRAPH member takes its kind as the first parameter")
        _outputs(Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0]), call)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(slot[].kind, call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(graph_kind_name(slot[].kind), operation)
    return 0


def graph_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the GRAPH family (schema `MEMBER_ABI`)."""
    try:
        var call = member_call_at(member_call_from_spans(operation, aa, na, np, nf))
        # (lane w1144) a fit's X and y in slots, and its labels into one: a compare or two for host views. No finite test: the
        # host form makes none of an adjacency, and PhenoGraph's search tests the rows it uploads
        var handed = MemberHanded(call, operation, "Graph", True, True)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            if left.predicts and not left.open_codes(call):
                left.refuse("graph", True)
            word = _graph_member(operation, Int(call))
        finally:
            left.close(call)
            handed.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # (lock word) and the x_neighbors image the graphs run on (cluster/xneighbors_member.mojo's: its store
            # x_neighbors/xn_store.mojo is a core DeviceStore, the kfeat stage its lock word, API tables published
            # once, contexts under the device-work lock). So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
