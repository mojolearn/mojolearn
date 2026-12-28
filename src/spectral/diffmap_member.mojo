# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DiffusionMap as kind 2 of the SPECTRAL member (family 30; lane N-SIGSPEC, pass 3, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1 row SPECTRAL and 7.1 row N-SIGSPEC). The kind's bodies, apart from the other
kinds (spectral/spectral_member.mojo dispatches kind 2 here and keeps the state in its own slot's fields: `components`
n_comps, `seed`, `rows`, `features`, `embedding`, `eigenvalues`, `fitted`; no field was added, so the store's layout
and its slot name MojolearnSpectralMemberStoreV3 are unchanged).

THE TWO FORMS OF FIT, ONE EMBED BODY (`_diffmap_embed`: the fit entry's EMBED on route SPECTRAL_DIFFMAP, Scanpy's
`tl.diffmap`, then the kernel's column-count check in the door's words):
  the Python door's form (bindings/cfb_spectral_door.mojo `cfb_diffmap_operation`, unchanged): MEMBER_X_COO, the
      door's admitted and checked COO triples; the embedding into the caller's `call.dst` (n x n_comps float32) and
      the eigenvalues into `call.y` (1 x n_comps): OUTPUTS of the call; the state keeps nothing (the door frees it at
      once). `diffmap_fit_door`, the body lane L4d moved out of the door (was spectral_member.mojo `_fit_dm`).
  the C form (mojolearn_member_fit on a state made by name, core/schema/spectral.json "DiffusionMap"): X the dense
      host float32 n x n connectivities; the state's own embedding (n x n_comps) and eigenvalues (n_comps), served as
      `embedding_` / `eigenvalues_` (EXPORT blocks MEMBER_BLOCK_FAMILY + 1 / + 2, the ids SpectralClustering uses for
      the same arrays) and read by `pseudotime`. The connectivities become COO triples on the route's preparation
      entry (`route.fourth`: its float32 nonzero count and fill; exact zeros dropped, as the door's float64 scan drops
      them: a float32 X widened to float64 has the same zeros), then the door's refusals in its words and order
      (`_diffmap_refuse`: no nonzero entry, a non-finite entry, a negative entry, n_comps not below the node count).
      fit_transform (fit_output MEMBER_OP_TRANSFORM) copies the embedding into the caller's dst once.
  THE PYTHON PASS: the door's own copies of the dense-to-COO step and of the four refusals (cfb_spectral_door.mojo
  :533-545) switch to `diffmap_fit` (a dense or COO X) when the generated Python adapter serves the class; until then
  they are the door's (bindings/ is not edited before the Python pass).

pseudotime (Scanpy `tl.dpt`, Haghverdi et al. 2016): a QUERY of MEMBER_OP_PREDICT, call.block DIFFMAP_PSEUDOTIME,
without X, asked in either of two forms: the method's finals (MEMBER_VALUES_GIVEN, core/schema/spectral.json
"pseudotime" params in their order: root, n_dcs, n_branchings, min_group_size, allow_kendall_tau_shift), or the function
form's option words (MEMBER_FIT_OPTIONS, spectral/fn_entry.mojo): [0] root, [1] n_dcs, [2] 1 when n_dcs was given (None:
every component), [3] n_branchings, [4] min_group_size, [5] allow_kendall_tau_shift. The fit entry's EMBED on route
SPECTRAL_DPT over the state's eigenvalues and embedding (the door's request, bindings/cfb_spectral_door.mojo
`cfb_dpt_operation`:671-674) writes the pseudotimes into the bytes of the RESULT field "pseudotime" (n float32), which
`call.result_sink` takes without a copy; with branchings (spectral/dpt_branch_words.mojo) the int32 fields "groups",
"order" and "order_indices" follow, cut from the one answer of 3 x n. The state is only read, so calls of one map may
run at once. The refusals are the door's in its words: a negative n_branchings, NotFittedError, root out of range, n_dcs
out of range, no finite distance.

EXPORT / IMPORT: blocks FAMILY + 1 (embedding, n x n_comps float32) and FAMILY + 2 (eigenvalues, 1 x n_comps); by
index 0 and 1; an import needs both (MEMBER_IMPORT_DONE), n_comps columns as the state's NEW word 2 says.

Cost (AGENTS.md "Care"): the C fit pays what the door pays (one nonzero count, one fill, the finite and sign scans,
one EMBED call) plus the state's own two arrays (allocated once per fit; the kernel writes every word) and, for
fit_transform only, one n x n_comps copy. The Python door's fit is unchanged (`diffmap_fit_door`: the same request on
the same words as before). pseudotime: one EMBED call into the RESULT's own bytes, no copy; a call with branchings one
copy of its three rows of integers. Nothing per row in a serial loop. Serial by nature: the request building (one per
call).
"""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_I32, MEMBER_HOME_DEVICE, MEMBER_X_COO, MEMBER_OP_TRANSFORM, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_EXPORT_OWN, MEMBER_FIT_OPTIONS, MEMBER_VALUES_GIVEN,
)
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE
from core.result_store import ResultArray
from spectral.spectral_native_api import (
    SpectralDriver, SpectralInput, SpectralEmbeddingRequest, SpectralEmbeddingOptions, SPECTRAL_DIFFMAP, SPECTRAL_DPT,
)
from spectral.spectral_preparation_api import (
    SpectralPreparationDriver, SpectralCOOCountRequest, SpectralCOOFillRequest, SpectralCOOStorage,
)
from core.family_cast_impl import family_min_f32
from core.host_finite_scan import host_all_finite_f32

comptime DIFFMAP_EST = "DiffusionMap"
#: The NEW words of kind 2 (the door's twelve: kind 0's layout, [0] 2, [2] n_comps, [6] the seed's int64 bits).
comptime DIFFMAP_WORDS = 12
#: EXPORT blocks of a C-fitted map (the ids SpectralClustering gives its embedding and eigenvalues).
comptime DIFFMAP_BLOCK_EMBEDDING = MEMBER_BLOCK_FAMILY + 1
comptime DIFFMAP_BLOCK_EIGENVALUES = MEMBER_BLOCK_FAMILY + 2
comptime DIFFMAP_BLOCKS = 2
#: The pseudotime QUERY (call.block of MEMBER_OP_PREDICT with MEMBER_FAMILY_QUERY; core/schema/spectral.json
#: "query": 80). Outside the export block ids of every spectral kind (FAMILY + 0 .. 8).
comptime DIFFMAP_PSEUDOTIME = MEMBER_BLOCK_FAMILY + 16
#: pseudotime's option words (the function form's) and finals (the method's).
comptime _OPT_ROOT = 0
comptime _OPT_N_DCS = 1
comptime _OPT_N_DCS_GIVEN = 2
comptime _OPT_BRANCHINGS = 3
comptime _OPT_LEAST = 4
comptime _OPT_SHIFT = 5
comptime _OPTIONS = 6
comptime _FINALS = 5

comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _Finals = MutPointer[SchemaValue, MutUntrackedOrigin]
comptime _Results = MutPointer[List[ResultArray], MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]



def _diffmap_embed(call: _Call, rows: Int, columns: Int, values: Int, nnz: Int, n: Int, k: Int, seed: Int,
                   embedding: Int, eigenvalues: Int) raises:
    """THE ONE EMBED of both forms (lane L4d's request, moved unchanged from spectral_member.mojo `_fit_dm`): the
    fit entry's EMBED on route SPECTRAL_DIFFMAP over the COO triples (host int32 rows / columns, float32 values,
    `nnz` of them) of the n x n connectivities, into `embedding` (n x k float32) and `eigenvalues` (k float32), the
    door's options; then the door's check of the kernel's column count, in its words."""
    var request = SpectralEmbeddingRequest(
        SpectralInput(eigenvalues, rows, columns, values, SPECTRAL_DIFFMAP, n, 0, nnz),
        embedding, SpectralEmbeddingOptions(k, k, 0, True, False, seed, 1e-5))
    var n_out = SpectralDriver(call[].route.entry.call).embed(request)
    if n_out != k:
        raise Error("RuntimeError: mojolearn DiffusionMap: the kernel returned " + String(n_out)
                    + " components where " + String(k) + " were expected")


def diffmap_fit_door(call: _Call, k: Int, seed: Int) raises:
    """Kind 2, the Python door's form (MEMBER_X_COO: bindings/cfb_spectral_door.mojo `cfb_diffmap_operation`): the
    caller's admitted and checked COO triples, the embedding into `call.dst` (float32 n x n_comps) and the eigenvalues
    into `call.y` (float32 1 x n_comps: an OUTPUT for this kind). Nothing is kept: the state is unfitted after."""
    if (call[].flags & MEMBER_X_COO) == 0 or call[].x.data == 0 or call[].x.rows != call[].x.cols:
        raise Error("TypeError: a DiffusionMap member reads the connectivities as COO triples of a square matrix"
            + " (MEMBER_X_COO)")
    var n = call[].x.rows
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != n or call[].dst.cols != k:
        raise Error("TypeError: a DiffusionMap member writes the embedding into a dense host float32 n x n_comps view")
    if not call[].y.dense_host(MEMBER_F32) or call[].y.rows * call[].y.cols != k:
        raise Error("TypeError: a DiffusionMap member writes the eigenvalues into a dense host float32 1 x n_comps"
            + " view")
    var triples = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
    _diffmap_embed(call, triples[unsafe_offset=0], triples[unsafe_offset=1], triples[unsafe_offset=2], triples[unsafe_offset=3], n, k, seed, call[].dst.data, call[].y.data)


def _diffmap_refuse(values: Int, nnz: Int, n: Int, k: Int) raises:
    """The door's refusals of the connectivities, in its order and words (bindings/cfb_spectral_door.mojo:537-545):
    no nonzero entry, a non-finite entry, a negative entry, then n_comps against the node count."""
    if nnz == 0:
        raise Error("ValueError: mojolearn DiffusionMap: the connectivity matrix has no nonzero entries")
    if not host_all_finite_f32(_F32P(unsafe_from_address=values), nnz):
        raise Error("ValueError: mojolearn DiffusionMap: the connectivity matrix has a non-finite entry")
    if family_min_f32(_F32P(unsafe_from_address=values), nnz) < 0:
        raise Error("ValueError: mojolearn DiffusionMap: the connectivity matrix has a negative entry")
    if k >= n:
        raise Error("ValueError: mojolearn DiffusionMap: n_comps=" + String(k) + " must be below the number "
                    + "of nodes (" + String(n) + ")")


def diffmap_fit(call: _Call, k: Int, seed: Int, mut embedding: List[Float32],
                mut eigenvalues: List[Float32]) raises -> Int:
    """Kind 2, the C form (module note): X the dense host float32 n x n connectivities; the state's own embedding
    and eigenvalues (written into `embedding` / `eigenvalues`, the slot's fields); the fit output (fit_transform)
    copied into the caller's dst. Returns n (the node count, the state's rows and n_features_in_). The caller marks
    the state unfitted before and fitted after (a refusal here leaves it unfitted)."""
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a DiffusionMap member reads X whole: no row or column index")
    if (call[].flags & MEMBER_X_COO) != 0:
        return _diffmap_fit_triples(call, k, seed, embedding, eigenvalues)
    if call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a DiffusionMap member reads X as a dense host float32 n x n view (or the Python door's"
            + " COO triples, MEMBER_X_COO)")
    var n = call[].x.rows
    if call[].x.cols != n:
        # the door's `_coo_triples(source, "DiffusionMap", ...)` square refusal (bindings/cfb_spectral_door.mojo:157-160:
        # its words, which say affinity='precomputed' for every caller of that helper), the shape as Python's tuple
        raise Error("mojolearn DiffusionMap: with affinity='precomputed', X must be a square affinity matrix or a SciPy"
                    + " sparse matrix, got shape (" + String(n) + ", " + String(call[].x.cols) + ")")
    if not call[].route.has_fourth:
        raise Error("mojolearn: internal error (please report it): a DiffusionMap member's route holds no preparation entry")
    var preparation = SpectralPreparationDriver(call[].route.fourth.call)
    # the nonzero count and fill of the dense float32 X (the door scans its float64 widen: the same zeros and values)
    var nnz = preparation.count(SpectralCOOCountRequest(call[].x.data, n * n, False)) if n > 0 else 0
    var room = SpectralCOOStorage(nnz)
    if nnz > 0:
        var wrote = preparation.fill(SpectralCOOFillRequest(call[].x.data, Int(room.rows.unsafe_ptr()),
            Int(room.columns.unsafe_ptr()), Int(room.values.unsafe_ptr()), n, n, nnz, False))
        if wrote != nnz:
            raise Error("RuntimeError: mojolearn DiffusionMap: nonzero_f32_fill wrote " + String(wrote) + " of "
                        + String(nnz) + " entries")
    _diffmap_refuse(Int(room.values.unsafe_ptr()), nnz, n, k)
    var fit_output = call[].fit_output == MEMBER_OP_TRANSFORM
    if fit_output and (not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != n or call[].dst.cols != k):
        raise Error("TypeError: DiffusionMap.fit_transform writes a dense host float32 " + String(n) + " x "
            + String(k) + " embedding")
    # the state's own arrays: every word is written by the kernel (no fill pass)
    embedding = List[Float32](unsafe_uninit_length=n * k)
    eigenvalues = List[Float32](unsafe_uninit_length=k)
    _diffmap_embed(call, Int(room.rows.unsafe_ptr()), Int(room.columns.unsafe_ptr()), Int(room.values.unsafe_ptr()),
                   nnz, n, k, seed, Int(embedding.unsafe_ptr()), Int(eigenvalues.unsafe_ptr()))
    _ = len(room.values)  # the triples are read by the EMBED above: keep them alive past it
    if fit_output and n * k > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=embedding.unsafe_ptr(), count=n * k)
    return n


#: The C library's sparse layout bit (core/sparse_admit.mojo SPARSE_LAYOUT_BIT), kept in X's dtype word by the host door
#: with MEMBER_X_COO: the C form of FIT over the caller's stored triples (`_diffmap_fit_triples`), not the Python
#: door's nothing-kept form.
comptime DIFFMAP_SPARSE_LAYOUT_BIT = 1024


def _diffmap_fit_triples(call: _Call, k: Int, seed: Int, mut embedding: List[Float32],
                         mut eigenvalues: List[Float32]) raises -> Int:
    """`diffmap_fit` of a SPARSE connectivity matrix (lane sparse): the C library's descriptor as the stored COO
    triples (MEMBER_X_COO's four words, in the caller's stored order, as the Python door's `_coo_triples` reads an
    exact SciPy container; core/member_host_sparse.mojo), so no n x n matrix is made. The square refusal, the door's
    value refusals (`_diffmap_refuse`) and the same EMBED as the dense form; the state keeps the embedding and the
    eigenvalues. Once per fit."""
    var n = call[].x.rows
    if call[].x.cols != n:
        raise Error("mojolearn DiffusionMap: with affinity='precomputed', X must be a square affinity matrix or a SciPy"
                    + " sparse matrix, got shape (" + String(n) + ", " + String(call[].x.cols) + ")")
    var triples = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
    var nnz = triples[unsafe_offset=3]
    _diffmap_refuse(triples[unsafe_offset=2], nnz, n, k)
    var fit_output = call[].fit_output == MEMBER_OP_TRANSFORM
    if fit_output and (not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != n or call[].dst.cols != k):
        raise Error("TypeError: DiffusionMap.fit_transform writes a dense host float32 " + String(n) + " x "
            + String(k) + " embedding")
    embedding = List[Float32](unsafe_uninit_length=n * k)
    eigenvalues = List[Float32](unsafe_uninit_length=k)
    _diffmap_embed(call, triples[unsafe_offset=0], triples[unsafe_offset=1], triples[unsafe_offset=2], nnz, n, k, seed, Int(embedding.unsafe_ptr()),
                   Int(eigenvalues.unsafe_ptr()))
    if fit_output and n * k > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=embedding.unsafe_ptr(), count=n * k)
    return n


struct _PseudotimeAsk(Copyable, Movable):
    """One pseudotime call's settings, from either form of the call (module note)."""
    var root: Int
    var given: Bool  # n_dcs was given (None: every component)
    var n_dcs: Int
    var branchings: Int
    var least: Float64  # min_group_size
    var shift: Bool

    def __init__(out self, call: _Call) raises:
        if (call[].flags & MEMBER_VALUES_GIVEN) != 0 and call[].values != 0 and call[].value_count >= _FINALS:
            var finals = _Finals(unsafe_from_address=call[].values)
            self.root = Int(finals[unsafe_offset=0].integer)
            self.given = finals[unsafe_offset=1].kind != SCHEMA_VALUE_NONE
            self.n_dcs = Int(finals[unsafe_offset=1].integer)
            self.branchings = Int(finals[unsafe_offset=2].integer)
            self.least = finals[unsafe_offset=3].number
            self.shift = finals[unsafe_offset=4].number != 0.0
            return
        if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count < _OPTIONS:
            raise Error("TypeError: DiffusionMap.pseudotime() missing 1 required positional argument: 'root'")
        var words = _Words(unsafe_from_address=call[].params)
        self.root = Int(words[unsafe_offset=_OPT_ROOT])
        self.given = words[unsafe_offset=_OPT_N_DCS_GIVEN] != 0.0
        self.n_dcs = Int(words[unsafe_offset=_OPT_N_DCS])
        self.branchings = Int(words[unsafe_offset=_OPT_BRANCHINGS])
        self.least = words[unsafe_offset=_OPT_LEAST]
        self.shift = words[unsafe_offset=_OPT_SHIFT] != 0.0


def diffmap_pseudotime(call: _Call, embedding: List[Float32], eigenvalues: List[Float32], n: Int, fitted: Bool) raises:
    """`DiffusionMap.pseudotime(root, *, n_dcs=None, n_branchings=0, min_group_size=0.01,
    allow_kendall_tau_shift=True)` on the C path (module note): the door's request over the state's arrays, its
    refusals in its words and order after the keywords' own checks, the answer appended to the call's result list."""
    var ask = _PseudotimeAsk(call)
    if ask.branchings < 0:
        raise Error("ValueError: diffusion_pseudotime: n_branchings must be at least 0, got " + String(ask.branchings))
    if call[].result_sink == 0 or call[].dst.given():
        raise Error("ValueError: mojolearn core C API: DiffusionMap.pseudotime answers a RESULT (its fields are"
            + " pseudotime, and with n_branchings groups, order and order_indices): pass result and no dst")
    if not fitted:
        # the door's not-fitted words (bindings/cfb_spectral_door.mojo:648-649)
        raise Error("NotFittedError: This DiffusionMap instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using pseudotime.")
    var stride = len(eigenvalues)
    if stride <= 0 or len(embedding) != n * stride:
        raise Error("ValueError: diffusion_pseudotime: the map holds " + String(stride) + " eigenvalues for "
                    + String(len(embedding) // n if n > 0 else 0) + " components")
    var root = ask.root
    if root < 0 or root >= n:
        raise Error("ValueError: diffusion_pseudotime: root=" + String(root) + " is not a cell of the map (it has "
                    + String(n) + ")")
    var used = stride
    if ask.given:
        used = ask.n_dcs
        if used < 1 or used > stride:
            raise Error("ValueError: diffusion_pseudotime: n_dcs=" + String(used) + " must be in [1, "
                        + String(stride) + "], the map's components; compute the map with more components first")
    var min_cells = 0
    var pseudotime = List[UInt8](unsafe_uninit_length=max(4 * n, 8))
    var words = List[Int32]()  # with branchings: the groups, the order and its cells, a row each
    if ask.branchings > 0:
        # Scanpy's min_group_size: a count from 1 on, below 1 a share of the cells
        var least = ask.least
        if not (least >= 0.0):
            raise Error("ValueError: diffusion_pseudotime: min_group_size must be at least 0, got " + String(least))
        min_cells = n if least >= Float64(n) else (Int(least) if least >= 1.0 else Int(least * Float64(n)))
        words = List[Int32](unsafe_uninit_length=3 * n)
    # zero-filled, as the door's `family_array(..., "<f4")` (bindings/cfb_spectral_door.mojo:668): a kernel that leaves it
    # unwritten answers the door's result, never a refusal the door does not make (was -1)
    var scale = List[Float32](length=1, fill=Float32(0))
    var request = SpectralEmbeddingRequest(
        SpectralInput(Int(eigenvalues.unsafe_ptr()), Int(words.unsafe_ptr()) if ask.branchings > 0 else 0, 0,
                      Int(embedding.unsafe_ptr()), SPECTRAL_DPT, n, used, ask.branchings, 0, Int(scale.unsafe_ptr())),
        Int(pseudotime.unsafe_ptr()), SpectralEmbeddingOptions(stride, 1, root, False, ask.shift, min_cells, 0.0))
    var n_out = SpectralDriver(call[].route.entry.call).embed(request)
    if n_out != 1:
        raise Error("RuntimeError: mojolearn diffusion_pseudotime: the kernel returned " + String(n_out)
                    + " columns where 1 was expected")
    var m = scale[0]
    if not (m >= Float32(0)):
        raise Error("ValueError: diffusion_pseudotime: no cell has a finite distance to the root")
    var result = _Results(unsafe_from_address=call[].result_sink)
    result[].append(ResultArray(String("pseudotime"), MEMBER_F32, 1, n, 0, pseudotime^))
    if ask.branchings > 0:
        for k in range(3):  # small-loop(the three integer fields)
            var name = String("groups") if k == 0 else (String("order") if k == 1 else String("order_indices"))
            var row = List[UInt8](unsafe_uninit_length=4 * n)
            unsafe_memcpy(dest=row.unsafe_ptr(), src=words.unsafe_ptr().unsafe_offset(k * n).unsafe_bitcast[UInt8](),
                          count=4 * n)
            result[].append(ResultArray(name^, MEMBER_I32, 1, n, 0, row^))
    _ = len(words)


def _view(values: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    return MemberMatrix(Int(values.unsafe_ptr()), rows, cols, MEMBER_F32)


def diffmap_export(call: _Call, embedding: List[Float32], eigenvalues: List[Float32], n: Int, fitted: Bool) raises:
    """A view of `embedding_` (FAMILY + 1) or `eigenvalues_` (FAMILY + 2), by name or by index (0, 1). An unfitted
    map is refused as not fitted (Python's attribute read raises AttributeError there; NotFittedError is the C
    path's word for every unfitted state, and it keeps the core's digest of an unfitted map refused, as
    core/member_digest.mojo requires: an AttributeError would read as "the attribute does not exist for this fit").
    The slot owns the words until its next fit, import or free."""
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        return  # nothing borrowed: the state owns every array
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= DIFFMAP_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DiffusionMap member has two fitted blocks")
        block = DIFFMAP_BLOCK_EMBEDDING + block
    if not fitted and (block == DIFFMAP_BLOCK_EMBEDDING or block == DIFFMAP_BLOCK_EIGENVALUES):
        raise Error("NotFittedError: This DiffusionMap instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var k = len(eigenvalues)
    if block == DIFFMAP_BLOCK_EMBEDDING:
        call[].dst = _view(embedding, n, k)
    elif block == DIFFMAP_BLOCK_EIGENVALUES:
        call[].dst = _view(eigenvalues, 1, k)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DiffusionMap member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = DIFFMAP_BLOCKS


def _take(call: _Call, what: String) raises -> List[Float32]:
    var count = call[].x.rows * call[].x.cols
    if count > 0 and not call[].x.dense_host(MEMBER_F32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the DiffusionMap " + what + " block is dense host float32")
    var values = List[Float32](unsafe_uninit_length=count)
    if count > 0:
        unsafe_memcpy(dest=values.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    return values^


def diffmap_import(call: _Call, k: Int, mut embedding: List[Float32], mut eigenvalues: List[Float32],
                   mut rows: Int) raises -> Bool:
    """Copy one block in (FAMILY + 1 the embedding, which sets the node count; FAMILY + 2 the eigenvalues);
    MEMBER_IMPORT_DONE checks the pair (`k` the state's n_comps) and returns True: the state is then fitted. Returns
    False for a block that is not the last (the state stays unfitted until then)."""
    var block = call[].block
    if block == DIFFMAP_BLOCK_EMBEDDING:
        embedding = _take(call, "embedding")
        rows = call[].x.rows
    elif block == DIFFMAP_BLOCK_EIGENVALUES:
        eigenvalues = _take(call, "eigenvalues")
    elif (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a DiffusionMap member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return False
    if rows <= 0 or len(eigenvalues) != k or len(embedding) != rows * k:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted DiffusionMap state needs its embedding (n x " + String(k)
            + ") and eigenvalues (1 x " + String(k) + ") blocks")
    return True
