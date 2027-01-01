# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SPARSE X AT THE HOST DOOR (lane sparse, 2026-12-07; docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.2 step 3 and 2.4, the
plan's lane SP2): the method's C60 rule (core/member_schema_types.mojo SchemaMethod.sparse_*, written by the generator
from the schema's "sparse" key) applied ONCE per public call, before the door's cast and admission
(core/member_host_door.mojo `_fit_steps`, `_apply`, `_score_composed`). Python-free; nothing here runs inside a member
loop.

  rule        what the member gets in `call.x`
  UNSET       the descriptor, untouched (a table written before C60: the member admits it or refuses it itself); the member
              block of KERNEL BLOCK for a state whose mask has MEMBER_CAN_X_CSR (a Pipeline or a search, by what it holds)
  REFUSE      nothing: scikit-learn's refusal with the estimator's name (2.5)
  (lane core-admission, row 34) a descriptor carrying MOJOLEARN_SPARSE_DENSIFY on UNSET, REFUSE or a refusing
              KERNEL_OR_REFUSE: the dense float32 copy (DENSIFY's), refused above the descriptor's limit word (0: 5e7
              elements, R's `mojolearn.densify_limit`) in `member_densify_limit_text`'s words
  DENSIFY     the exact dense float32 X (core/sparse_admit.mojo `sparse_densify`), then the dense path; an XDECOMP
              member is told so (MEMBER_X_FROM_SPARSE: the random projections take their door's sparse route), and a
              clusterer that may read X as distances (metric='precomputed': a pair that is not stored has none)
  KERNEL      by the method's form: DESCRIPTOR the descriptor itself (the member's `member_csr_admit` reads every
              layout); BLOCK the member block under MEMBER_X_CSR (`sparse_admit_csr32`; `sorted` and a row that is not
              strictly ascending: DENSIFY, the Python doors' rule); NB naive Bayes' record under NB_X_CSR
  KERNEL_OR_  the hook decides KERNEL or DENSIFY from the state's NEW words, the shape and the column (PCA's and
  DENSIFY     TruncatedSVD's door rules, naive Bayes' route)

A BLOCK or NB view keeps the sparse layout bit in its dtype word, so the door's dense-only steps (the float32 cast,
the finite scans, `dense_host` tests) pass it by as they pass the descriptor today; the member reads the block. An
output of the form SAME (a transform whose result has X's structure) is opened and closed here around the member call
(`member_host_sparse_dst_open` / `_close`).

COST: a dense call pays one bit test of X's dtype word at each site (`sparse_given`). A sparse call pays one scan of
the estimator's methods (its method's C60 words) and the admission of core/sparse_admit.mojo."""
from core.abi.abi_core import MemberCall, MemberMatrix, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.abi.abi_sparse import MEMBER_X_CSR, MEMBER_X_FROM_SPARSE, MEMBER_X_COO
from core.abi.abi_sparse import MEMBER_CAN_X_CSR
from core.member_csr_x import SummedRows, member_csr_mark, member_csr_view, member_documents_given
from core.member_families import (
    MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_XDECOMP,
)
from core.member_result import member_result_sparse_same_owned  # lane core-labels-out (NOT_IN_CORE row 25)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import (
    SchemaEstimator, SCHEMA_SPARSE_UNSET, SCHEMA_SPARSE_REFUSE, SCHEMA_SPARSE_KERNEL, SCHEMA_SPARSE_KERNEL_OR_DENSIFY,
    SCHEMA_SPARSE_KERNEL_OR_REFUSE, SCHEMA_SPARSE_DENSIFY, SCHEMA_SPARSE_FORM_DESCRIPTOR, SCHEMA_SPARSE_FORM_BLOCK,
    SCHEMA_SPARSE_FORM_NB, SCHEMA_SPARSE_FORM_COO, SCHEMA_SPARSE_HOOK_DECOMP_FIT, SCHEMA_SPARSE_HOOK_DECOMP_QUERY,
    SCHEMA_SPARSE_HOOK_NB, SCHEMA_SPARSE_HOOK_SPECTRAL, SCHEMA_SPARSE_OUTPUT_SAME, SCHEMA_SPARSE_OUTPUT_CSR,
)
from core.sparse_admit import (
    SparseDesc, SparseCsr32, SparseCoo32, sparse_given, sparse_desc_read, sparse_admit_csr32, sparse_coo_triples,
    sparse_densify, sparse_densify_distances, sparse_rows_canonical, sparse_refuse_text, sparse_same_open, sparse_same_close, SPARSE_LAYOUT_BIT,
    SPARSE_COO, SPARSE_CSC, SPARSE_DENSIFY, SPARSE_CANONICAL_YES, sparse_csr_desc,
)
# lane split-seams-b: the decomposition and naive Bayes words this door reads, from their light module (neither member
# is compiled into the shared door)
from core.sparse_member_words import (
    pca_csr_plan, sparse_reads_distances, DECOMP_KIND_PCA, DECOMP_SOLVER_ARPACK, NB_X_CSR, NB_ROUTE_CSR, NB_CSR_DENSIFY,
)

#: `MemberSparseHeld.form`: what the door handed the member.
comptime SPARSE_HELD_NONE = 0        # X was dense (or the rule UNSET / KERNEL DESCRIPTOR: the descriptor untouched)
comptime SPARSE_HELD_BLOCK = 1
comptime SPARSE_HELD_NB = 2
comptime SPARSE_HELD_DENSE = 3
comptime SPARSE_HELD_COO = 4


struct MemberSparseHeld(Movable):
    """What the door holds for one call with a sparse X, named again after the member call (AGENTS.md part 6: a
    local is freed at its last named use): the descriptor read, the admitted CSR, the dense copy, NB's record, and a
    SAME output's caller descriptor and member buffer."""

    var form: Int
    var desc: SparseDesc
    var csr: SparseCsr32
    var summed: SummedRows  # (the block of a MEMBER_CAN_X_CSR state, where `csr`'s rows do not ascend)
    var coo: SparseCoo32
    var dense: List[Float32]
    var record: List[Int64]
    var same: Bool
    var csr_result: Bool  # lane sparse2: an "output": "csr" method (a new structure answered as a RESULT)
    var dst_address: Int
    var dst_buffer: List[Float32]
    var dst_view: MemberMatrix
    var est: String
    # lane core-labels-out (NOT_IN_CORE row 25): a SAME output asked as a RESULT (no dst, the call's result list at
    # this address): the member writes `result_bytes`, the close moves them and X's structure into RESULT fields
    var result_sink: Int
    var result_bytes: List[UInt8]  # lane audit-move-a: the member's values, moved whole into the RESULT's "data"

    def __init__(out self):
        self.result_sink = 0
        self.result_bytes = List[UInt8]()
        self.form = SPARSE_HELD_NONE
        self.desc = SparseDesc()
        self.csr = SparseCsr32()
        self.summed = SummedRows()
        self.coo = SparseCoo32()
        self.dense = List[Float32]()
        self.record = List[Int64]()
        self.same = False
        self.csr_result = False
        self.dst_address = 0
        self.dst_buffer = List[Float32]()
        self.dst_view = MemberMatrix()
        self.est = String("")

    def kernel(self) -> Bool:
        """The member reads the core's sparse form (BLOCK / NB / COO): the door's dense X steps do not apply."""
        return self.form == SPARSE_HELD_BLOCK or self.form == SPARSE_HELD_NB or self.form == SPARSE_HELD_COO


def member_sparse_method(e: SchemaEstimator, operation: Int, query: Int, fit_output: Int) -> Int:
    """The index of the method this call runs (a FIT by its fit_output: fit, fit_transform, fit_predict; any other
    operation by its op and query), -1 none. One scan of the estimator's methods, only for a call given a sparse X."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per call given a sparse X)
        ref m = e.methods[i]
        if operation == MEMBER_OP_FIT:
            if m.op == MEMBER_OP_FIT and m.fit_output == fit_output:
                return i
        elif m.op == operation and m.query == query:
            return i
    return -1


def _hook_kernel(hook: Int, words: List[Float64], rows: Int, cols: Int, route_flags: Int, operation: Int,
                 weights: Bool) raises -> Bool:
    """A KERNEL_OR_DENSIFY rule's answer before the CSR is read (True: KERNEL), from the state's NEW words (the
    member's own words: PCA / TruncatedSVD word 1 n_components (-1 None), 2 its mode (0 an int or None), 4 the
    solver / algorithm code, 5 whiten) and the route. The rules are the Python doors': bindings/pca_csr_fit_door.mojo
    `pca_csr_eligible` then core/decomposition_member.mojo `pca_csr_plan` (its refusals in the CSR door's words and
    order); x_decomp/tsvd_run.mojo `tsvd_csr_fit_route` (algorithm='randomized'); a PCA transform of a model fitted
    without whitening; TruncatedSVD's transform; naive Bayes' route (bindings/prep_classify_native_door.mojo
    `_csr_route_ready`: the image exports the CSR entries, which a host column never does)."""
    if hook == SCHEMA_SPARSE_HOOK_DECOMP_FIT or hook == SCHEMA_SPARSE_HOOK_DECOMP_QUERY:
        if len(words) < 6:
            return False
        var pca = Int(words[0]) == DECOMP_KIND_PCA  # word 0 is the kind (decomposition.json "fixed")
        if hook == SCHEMA_SPARSE_HOOK_DECOMP_QUERY:
            return words[5] == 0.0 if pca else True
        if pca:
            return pca_csr_plan(Int(words[4]), words[5] != 0.0, Int(words[2]), Int(words[1]), rows, cols) > 0
        return Int(words[4]) == 2 or Int(words[4]) == DECOMP_SOLVER_ARPACK
    if hook == SCHEMA_SPARSE_HOOK_NB:
        # the CSR entries take FIT without sample weights and the scoring operations (core/naive_bayes_member.mojo
        # NB_X_CSR); a weighted fit and a partial_fit read the dense X, as the door densifies them
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return False
        else:
            return (route_flags & NB_ROUTE_CSR) != 0 and not weights and operation != MEMBER_OP_PARTIAL_FIT
    if hook == SCHEMA_SPARSE_HOOK_SPECTRAL:
        # SpectralClustering (bindings/cfb_spectral_door.mojo `_coo_triples`): a sparse X is read only as a
        # precomputed affinity (word 8: 1 'precomputed', 3 'precomputed_nearest_neighbors')
        return len(words) > 8 and (Int(words[8]) == 1 or Int(words[8]) == 3)
    return False


def _densify(mut call: MemberCall, mut held: MemberSparseHeld, family: Int, distances: Bool = False) raises:
    """`distances`: X is a matrix of distances (core/sparse_admit.mojo A SPARSE MATRIX OF DISTANCES)."""
    if distances:
        call.x = sparse_densify_distances(held.desc, held.est, held.dense)
    else:
        call.x = sparse_densify(held.desc, held.est, held.dense)
    held.form = SPARSE_HELD_DENSE
    if (family == MEMBER_FAMILY_XDECOMP or family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_HDBSCAN
            or family == MEMBER_FAMILY_XCLUSTER):
        # the random projections' sparse route (bindings/member_xdecomp_boundary_door.mojo:2549), and the clusterers that
        # may read X as distances (core/sparse_admit.mojo `sparse_distances_from`)
        call.flags |= MEMBER_X_FROM_SPARSE


def member_sparse_copy_text(held: MemberSparseHeld) -> String:
    """THE WARNING of a fit whose sparse X was made dense (lane w1092c), with the copy's shape and bytes: the core never
    makes one unsaid. "" where the caller asked for the copy (MOJOLEARN_SPARSE_DENSIFY). Once per such fit."""
    if (held.desc.flags & SPARSE_DENSIFY) != 0:
        return String("")
    return (held.est + ": X is sparse and this fit reads dense rows, so a dense float32 copy of it was made: "
            + String(held.desc.rows) + " x " + String(held.desc.cols) + ", " + String(4 * held.desc.rows * held.desc.cols)
            + " bytes.")


def _densify_asked(address: Int) -> Bool:
    """The descriptor at `address` carries MOJOLEARN_SPARSE_DENSIFY (one load; only on a refusing rule's path)."""
    if address == 0:
        return False
    return (Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=10]) & SPARSE_DENSIFY) != 0


def member_densify_limit_text(est: String, rows: Int, cols: Int, limit: Int) -> String:
    """The refusal of a dense copy above the caller's limit (lane core-admission, row 34; R's
    `.sce_cells_by_genes` words, its own function and assay names left to R's context): the elements, the memory the
    float32 copy needs, the limit and the ways out."""
    var n = rows * cols
    var tenths = (4 * n + 50000000) // 100000000  # GB to one decimal: 4 bytes per float32 element
    return ("ValueError: " + est + ": a sparse X of " + String(rows) + " x " + String(cols) + " (" + String(n)
            + " values) is made dense for this method, which takes dense X only, and a dense copy would need about "
            + String(tenths // 10) + "." + String(tenths % 10) + " GB, above the limit of " + String(limit)
            + " values. Subset the features first, or make X dense yourself, or raise the limit (R: "
            + "options(mojolearn.densify_limit = " + String(n) + "))")


def _densify_asked_copy(mut call: MemberCall, mut held: MemberSparseHeld, family: Int) raises:
    """MOJOLEARN_SPARSE_DENSIFY on a method that takes dense X only: the dense float32 copy, refused above the
    descriptor's limit (r/mojolearn/R/single_cell.R `.sce_densify_limit`, 5e7 elements by default). Once per call."""
    if held.desc.rows * held.desc.cols > held.desc.densify_limit:
        raise Error(member_densify_limit_text(held.est, held.desc.rows, held.desc.cols, held.desc.densify_limit))
    _densify(call, held, family)


def _block_view(mut call: MemberCall, mut held: MemberSparseHeld):
    """`held.csr` as the member block (MEMBER_X_CSR): call.x.data the block's address, the shape the matrix's; the layout
    bit stays in the dtype word so the door's dense-only steps pass the view by."""
    call.x = member_csr_view(Int(held.csr.block.unsafe_ptr()), call.x.rows, call.x.cols)
    member_csr_mark(call)
    held.form = SPARSE_HELD_BLOCK


def _summed_view(mut call: MemberCall, mut held: MemberSparseHeld) raises:
    """`_block_view` for a state that reads the block as MEMBER_CAN_X_CSR says it (each row's columns ascending, no place
    twice): one pass over the columns, and a summed copy only of a matrix that is stored otherwise. Once a public call,
    whatever folds, candidates and steps read it after."""
    _block_view(call, held)
    if held.csr.canonical != SPARSE_CANONICAL_YES:
        call.x.data = held.summed.of(call.x.data, call.x.rows, call.x.cols)


def member_host_sparse_x(e: SchemaEstimator, family: Int, words: List[Float64], operation: Int, query: Int,
                         mut call: MemberCall, mut held: MemberSparseHeld, mask: Int = 0) raises:
    """THE RULE (module docstring) for `call`'s sparse X, once per public call, before the door's cast. `e` the
    state's schema estimator, `words` its NEW words, `operation` / `query` the call's, `mask` the state's kind-exact
    mask. A call whose X is dense never comes here (the caller tests `sparse_given`); a list of documents, which its
    admission made for a state that reads one (core/admission_table.mojo `table_call_in`), goes on as it is."""
    if member_documents_given(call.x):
        return
    var at = member_sparse_method(e, operation, query, call.fit_output if operation == MEMBER_OP_FIT else 0)
    if (mask & MEMBER_CAN_X_CSR) != 0 and (at < 0 or e.methods[at].sparse_rule == SCHEMA_SPARSE_UNSET):
        # (lane w1095) a Pipeline or a search whose estimators read a CSR: which ones it holds says so, not its schema
        held.est = e.name.copy()
        held.desc = sparse_desc_read(call.x.data, call.x.rows, call.x.cols, e.name)
        held.csr = sparse_admit_csr32(held.desc, e.name, True, False, False)
        _summed_view(call, held)
        return
    if at < 0:
        return  # a method the schema does not describe: the member takes or refuses the descriptor, as before
    ref m = e.methods[at]
    var rule = m.sparse_rule
    if rule == SCHEMA_SPARSE_UNSET:
        if _densify_asked(call.x.data):
            # lane core-admission (row 34): no sparse rule written, and the caller asked a dense copy for a dense
            # method: the copy, as REFUSE below (the member never sees a descriptor it did not declare)
            held.est = e.name.copy()
            held.desc = sparse_desc_read(call.x.data, call.x.rows, call.x.cols, e.name)
            _densify_asked_copy(call, held, family)
        return
    held.est = e.name.copy()
    if rule == SCHEMA_SPARSE_REFUSE:
        if not _densify_asked(call.x.data):
            raise Error(sparse_refuse_text(e.name))
        # lane core-admission (row 34): the caller asked a dense copy for a dense-only method (R's single-cell
        # functions): made here, under the limit, where R made it with as.matrix()
        held.desc = sparse_desc_read(call.x.data, call.x.rows, call.x.cols, e.name)
        _densify_asked_copy(call, held, family)
        return
    held.desc = sparse_desc_read(call.x.data, call.x.rows, call.x.cols, e.name)
    if rule == SCHEMA_SPARSE_DENSIFY:
        _densify(call, held, family, sparse_reads_distances(family, e.kind, words))
        if m.sparse_output == SCHEMA_SPARSE_OUTPUT_CSR and (operation != MEMBER_OP_FIT or call.fit_output != 0):
            # lane parity-large-c (G15): a densified X whose answer is still a NEW CSR (AdditiveChi2Sampler.transform
            # of a sparse X: origin/main bindings/neighbors_semi_native_door.mojo:311-333 densified X, mapped it and
            # answered the map's nonzeros as a csr_matrix): the member maps the dense copy and appends the RESULT's
            # four fields (core/sparse_result.mojo); MEMBER_X_FROM_SPARSE tells it the X it reads came from a sparse
            # one. One compare for every other densified call
            call.flags |= MEMBER_X_FROM_SPARSE
            held.csr_result = True
        return
    if rule == SCHEMA_SPARSE_KERNEL_OR_DENSIFY and not _hook_kernel(m.sparse_hook, words, call.x.rows, call.x.cols,
                                                                      call.route.flags, operation, call.weights.given()):
        _densify(call, held, family)
        return
    if rule == SCHEMA_SPARSE_KERNEL_OR_REFUSE and not _hook_kernel(m.sparse_hook, words, call.x.rows, call.x.cols,
                                                                     call.route.flags, operation, call.weights.given()):
        if (held.desc.flags & SPARSE_DENSIFY) == 0:
            raise Error(sparse_refuse_text(e.name))
        _densify_asked_copy(call, held, family)  # lane core-admission (row 34)
        return
    if m.sparse_form == SCHEMA_SPARSE_FORM_DESCRIPTOR:
        return  # the member admits the descriptor itself (`member_csr_admit`: every layout)
    if m.sparse_form == SCHEMA_SPARSE_FORM_COO:
        # MEMBER_X_COO (core/member_abi.mojo): call.x.data the four words [rows, columns, values, count], the shape the
        # matrix's; the layout bit kept in the dtype word so the door's dense-only steps pass the view by
        held.coo = sparse_coo_triples(held.desc, e.name)
        call.x = MemberMatrix(Int(held.coo.block.unsafe_ptr()), call.x.rows, call.x.cols, SPARSE_LAYOUT_BIT | MEMBER_F32)
        call.flags |= MEMBER_X_COO
        held.form = SPARSE_HELD_COO
        return
    # a SAME output exists only where the method writes one (a plain fit writes none)
    var same = m.sparse_output == SCHEMA_SPARSE_OUTPUT_SAME and (operation != MEMBER_OP_FIT or call.fit_output != 0)
    held.csr = sparse_admit_csr32(held.desc, e.name, True, same and held.desc.layout == SPARSE_CSC, False)
    if same and held.desc.layout == SPARSE_COO:
        # the member's values are the admitted CSR's, whose rows ascend and whose repeated entries are summed: the answer
        # is that CSR (the COO's own places named other entries than the values were written for)
        held.desc = sparse_csr_desc(held.csr)
    if m.sparse_sorted and not sparse_rows_canonical(held.csr):
        # a row storing a column twice or out of order: the dense route, as the Python doors densify it (audit-9,
        # bindings/pca_csr_fit_door.mojo:28-29); the admitted CSR is dropped
        held.csr = SparseCsr32()
        _densify(call, held, family)
        return
    var rows = call.x.rows
    var cols = call.x.cols
    if m.sparse_form == SCHEMA_SPARSE_FORM_NB:
        # naive Bayes' record (core/naive_bayes_member.mojo NB_X_CSR): [indptr, indices, data, n, d, nnz], dense host
        # int64 6 x 1 in call.column_index; call.x is not read by the member
        held.record = List[Int64](length=6, fill=0)
        held.record[0] = Int64(held.csr.block[0])
        held.record[1] = Int64(held.csr.block[1])
        held.record[2] = Int64(held.csr.block[2])
        held.record[3] = Int64(rows)
        held.record[4] = Int64(cols)
        held.record[5] = Int64(held.csr.block[3])
        call.column_index = MemberMatrix(Int(held.record.unsafe_ptr()), 6, 1, MEMBER_I64)
        call.flags |= NB_X_CSR
        call.value = 0.0  # NB_CSR_DENSIFY is the member's answer, read after the call
        call.x = MemberMatrix(Int(held.csr.block.unsafe_ptr()), rows, cols, SPARSE_LAYOUT_BIT | MEMBER_F32)
        held.form = SPARSE_HELD_NB
    elif (mask & MEMBER_CAN_X_CSR) != 0:
        _summed_view(call, held)
    else:
        _block_view(call, held)
    held.same = same
    # lane sparse2 (WIRE_WAVE1_CONTRACT.md A3.6): a NEW structure (HighlyVariableGenes.transform keeps some columns)
    # is answered by the member as the RESULT fields data / indices / indptr / shape (core/sparse_result.mojo) into
    # `call.result_sink`, which the door sets for a sparse X (`member_host_call`, `member_host_fit_sparse_result`)
    held.csr_result = m.sparse_output == SCHEMA_SPARSE_OUTPUT_CSR and (operation != MEMBER_OP_FIT
                                                                       or call.fit_output != 0)


def _csr_result_check(call: MemberCall, held: MemberSparseHeld) raises:
    """An "output": "csr" call: the result is the RESULT's four fields, so the caller passes a result and no dst."""
    if call.result_sink == 0 or call.dst.given():
        raise Error("TypeError: mojolearn core C API: " + held.est + " of a sparse X returns a sparse matrix with "
            + "its own structure: pass no dst and a result (its fields data, indices, indptr and shape)")


def member_host_sparse_dst_open(mut call: MemberCall, mut held: MemberSparseHeld) raises:
    """A SAME output (module docstring): the caller's dst descriptor replaced by the member's 1 x nnz float32 view
    for the call; a CSR output (lane sparse2): the caller's result checked (the member writes it). Nothing for any
    other call (two Bools)."""
    if not held.same:
        if held.csr_result:
            _csr_result_check(call, held)
        return
    if not call.dst.given() and call.result_sink != 0:
        # lane core-labels-out (NOT_IN_CORE row 25): no dst and a result: the values into a held buffer (the admitted
        # CSR's order), written by the close as RESULT fields with X's own structure, so no adapter reads X's indices
        # or guesses its class. One compare for a call given a dst
        # lane audit-move-a: the member writes straight into the bytes the RESULT's "data" field then OWNS (swapped in
        # by the close, `member_result_sparse_same_owned`): the old body wrote a float32 buffer and copied it again
        held.result_sink = call.result_sink
        held.result_bytes = List[UInt8](unsafe_uninit_length=max(held.desc.nnz, 1) * 4)  # the member writes nnz values
        held.dst_view = MemberMatrix(Int(held.result_bytes.unsafe_ptr()), 1, held.desc.nnz, MEMBER_F32)
        call.dst = held.dst_view
        return
    held.dst_address = call.dst.data if sparse_given(call.dst) else 0
    held.dst_view = sparse_same_open(held.desc, held.csr, held.dst_address, held.est, held.dst_buffer)
    call.dst = held.dst_view


def member_host_sparse_dst_close(mut held: MemberSparseHeld) raises:
    """After the member's call: a SAME output's values and structure into the caller's dst (or, asked as a RESULT,
    the member's bytes moved into the RESULT: no copy unless X was a CSC). Nothing for any other call (one Bool)."""
    if not held.same:
        return
    if held.result_sink != 0:
        member_result_sparse_same_owned(held.desc, held.csr, held.result_bytes, held.result_sink)
        return
    sparse_same_close(held.desc, held.csr, held.dst_address, held.dst_view, held.est)


def member_host_sparse_carry(call: MemberCall, mut predict: MemberCall, held: MemberSparseHeld):
    """A composed SCORE's PREDICT call (core/member_host_door.mojo `_score_composed`) takes the sparse form the door
    gave `call`: its flags (MEMBER_X_CSR / NB_X_CSR / MEMBER_X_FROM_SPARSE) and NB's record. One compare for a dense
    X."""
    if held.form == SPARSE_HELD_NONE:
        return
    predict.flags |= call.flags & (MEMBER_X_CSR | NB_X_CSR | MEMBER_X_FROM_SPARSE | MEMBER_X_COO)
    if held.form == SPARSE_HELD_NB:
        predict.column_index = call.column_index


def member_host_sparse_retry(mut call: MemberCall, mut held: MemberSparseHeld, family: Int) raises -> Bool:
    """Naive Bayes' answer NB_CSR_DENSIFY (an identical route that refuses the rows and builds no dense block on the
    device writes nothing): the dense X for a second call, as the Python door's `X.toarray()`. True: the caller
    calls the member again. One compare for every other call."""
    if held.form != SPARSE_HELD_NB or call.value != NB_CSR_DENSIFY:
        return False
    call.flags &= ~NB_X_CSR
    call.column_index = MemberMatrix()
    call.value = 0.0
    _densify(call, held, family)
    return True
