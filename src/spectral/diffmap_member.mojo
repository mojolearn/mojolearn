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
without X; option words (core/schema/spectral.json "pseudotime" params, MEMBER_FIT_OPTIONS on the call): [0] root, [1]
n_dcs, [2] 1 when n_dcs was given (None: every component), [3] n_branchings, [4] min_group_size, [5]
allow_kendall_tau_shift. The fit entry's EMBED on route SPECTRAL_DPT over the state's eigenvalues and embedding (the
door's request, bindings/cfb_spectral_door.mojo `cfb_dpt_operation`:671-674), the pseudotimes into `call.dst` (n
float32) and with branchings (spectral/dpt_branch_words.mojo) the groups, the order and its cells into `call.y` (3 x n
int32), each into the state's own list when the call lends none (the method: its outputs are blocks FAMILY + 17 .. 20,
`diffmap_answer_export`; the lists are the slot's `eigenvectors` and `labels`, which no other operation of a
DiffusionMap uses); then the door's refusals in its words: NotFittedError, root out of range, n_dcs out of range, no
finite distance. n_branchings' sign is the schema's (refused before the call, as the door refuses it first).

EXPORT / IMPORT: blocks FAMILY + 1 (embedding, n x n_comps float32) and FAMILY + 2 (eigenvalues, 1 x n_comps); by
index 0 and 1; an import needs both (MEMBER_IMPORT_DONE), n_comps columns as the state's NEW word 2 says.

Cost (AGENTS.md "Care"): the C fit pays what the door pays (one nonzero count, one fill, the finite and sign scans,
one EMBED call) plus the state's own two arrays (allocated once per fit; the kernel writes every word) and, for
fit_transform only, one n x n_comps copy. The Python door's fit is unchanged (`diffmap_fit_door`: the same request on
the same words as before). pseudotime: one EMBED call, no copy (the method's answer is copied once, into its RESULT).
Nothing per row in a serial loop. Serial by nature: the request building (one per call).
"""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_I32, MEMBER_HOME_DEVICE, MEMBER_X_COO, MEMBER_OP_TRANSFORM, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_EXPORT_OWN, MEMBER_FIT_OPTIONS,
)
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
#: pseudotime's option words.
comptime _OPT_ROOT = 0
comptime _OPT_N_DCS = 1
comptime _OPT_N_DCS_GIVEN = 2
comptime _OPTIONS = 3
#: [3] n_branchings, [4] min_group_size, [5] allow_kendall_tau_shift (read when the call gives them)
comptime _OPT_BRANCHINGS = 3
#: EXPORT blocks of the last pseudotime answer, by name only (the archive walks the two fitted ones by index): the
#: pseudotimes, and of a call with branchings the groups, the order and the order's cells
comptime DIFFMAP_BLOCK_PSEUDOTIME = MEMBER_BLOCK_FAMILY + 17
comptime DIFFMAP_BLOCK_GROUPS = MEMBER_BLOCK_FAMILY + 18
comptime DIFFMAP_BLOCK_ORDER_INDICES = MEMBER_BLOCK_FAMILY + 20

comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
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


def diffmap_pseudotime(call: _Call, embedding: List[Float32], eigenvalues: List[Float32], n: Int, fitted: Bool,
                       mut pseudotime: List[Float32], mut groups: List[Int32]) raises:
    """`DiffusionMap.pseudotime(root, *, n_dcs=None, n_branchings=0, min_group_size=0.01,
    allow_kendall_tau_shift=True)` on the C path (module note): the door's request over the state's arrays, its
    refusals in its words and order after the keywords' own checks. `pseudotime` / `groups`: the state's lists that
    hold an answer whose caller lent no buffer."""
    if not fitted:
        # the door's not-fitted words (bindings/cfb_spectral_door.mojo:648-649)
        raise Error("NotFittedError: This DiffusionMap instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using pseudotime.")
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count < _OPTIONS:
        # a call with no keywords (mojolearn_member_call): Python's own binding refusal of the missing root
        raise Error("TypeError: DiffusionMap.pseudotime() missing 1 required positional argument: 'root'")
    var stride = len(eigenvalues)
    if stride <= 0 or len(embedding) != n * stride:
        raise Error("ValueError: diffusion_pseudotime: the map holds " + String(stride) + " eigenvalues for "
                    + String(len(embedding) // n if n > 0 else 0) + " components")
    var words = _Words(unsafe_from_address=call[].params)
    var root = Int(words[unsafe_offset=_OPT_ROOT])
    if root < 0 or root >= n:
        raise Error("ValueError: diffusion_pseudotime: root=" + String(root) + " is not a cell of the map (it has "
                    + String(n) + ")")
    var used = stride
    if words[unsafe_offset=_OPT_N_DCS_GIVEN] != 0.0:
        used = Int(words[unsafe_offset=_OPT_N_DCS])
        if used < 1 or used > stride:
            raise Error("ValueError: diffusion_pseudotime: n_dcs=" + String(used) + " must be in [1, "
                        + String(stride) + "], the map's components; compute the map with more components first")
    var branchings = 0
    var min_cells = 0
    var shift = True
    if call[].param_count > _OPT_BRANCHINGS and words[unsafe_offset=_OPT_BRANCHINGS] > 0.0:
        branchings = Int(words[unsafe_offset=_OPT_BRANCHINGS])
        # Scanpy's min_group_size: a count from 1 on, below 1 a share of the cells
        var least = words[unsafe_offset=_OPT_BRANCHINGS + 1]
        if not (least >= 0.0):
            raise Error("ValueError: diffusion_pseudotime: min_group_size must be at least 0, got " + String(least))
        min_cells = n if least >= Float64(n) else (Int(least) if least >= 1.0 else Int(least * Float64(n)))
        shift = words[unsafe_offset=_OPT_BRANCHINGS + 2] != 0.0
    # the caller's own buffers (the function form's), else the state's, which the method's outputs are exported from
    pseudotime = List[Float32]()
    groups = List[Int32]()
    if not call[].dst.given():
        pseudotime = List[Float32](unsafe_uninit_length=n)
        call[].dst = MemberMatrix(Int(pseudotime.unsafe_ptr()), n, 1, MEMBER_F32)
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows * call[].dst.cols != n:
        raise Error("TypeError: DiffusionMap.pseudotime writes a dense host float32 vector of " + String(n)
            + " pseudotimes")
    if branchings > 0:
        if not call[].y.given():
            groups = List[Int32](unsafe_uninit_length=3 * n)
            call[].y = MemberMatrix(Int(groups.unsafe_ptr()), 3, n, MEMBER_I32)
        if not call[].y.dense_host(MEMBER_I32) or call[].y.rows * call[].y.cols != 3 * n:
            raise Error("TypeError: DiffusionMap.pseudotime writes its groups and order into a dense host int32 3 x "
                + String(n) + " matrix")
    # zero-filled, as the door's `family_array(..., "<f4")` (bindings/cfb_spectral_door.mojo:668; lane F7's function
    # form, spectral/fn_entry.mojo, fills 0 too): a kernel that leaves it unwritten answers the door's result, never a
    # refusal the door does not make (was -1)
    var scale = List[Float32](length=1, fill=Float32(0))
    var request = SpectralEmbeddingRequest(
        SpectralInput(Int(eigenvalues.unsafe_ptr()), call[].y.data if branchings > 0 else 0, 0,
                      Int(embedding.unsafe_ptr()), SPECTRAL_DPT, n, used, branchings, 0, Int(scale.unsafe_ptr())),
        call[].dst.data, SpectralEmbeddingOptions(stride, 1, root, False, shift, min_cells, 0.0))
    var n_out = SpectralDriver(call[].route.entry.call).embed(request)
    if n_out != 1:
        raise Error("RuntimeError: mojolearn diffusion_pseudotime: the kernel returned " + String(n_out)
                    + " columns where 1 was expected")
    var m = scale[0]
    if not (m >= Float32(0)):
        raise Error("ValueError: diffusion_pseudotime: no cell has a finite distance to the root")


def _view(values: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    return MemberMatrix(Int(values.unsafe_ptr()), rows, cols, MEMBER_F32)


def diffmap_answer_export(call: _Call, pseudotime: List[Float32], groups: List[Int32], n: Int) -> Bool:
    """A view of the last pseudotime answer's array the call names, block -1 when the answer went to the caller's own
    buffer or had no branchings; False for any other block."""
    var block = call[].block
    if (block < DIFFMAP_BLOCK_PSEUDOTIME or block > DIFFMAP_BLOCK_ORDER_INDICES
            or (call[].flags & (MEMBER_EXPORT_OWN | MEMBER_BLOCK_BY_INDEX)) != 0):
        return False
    if block == DIFFMAP_BLOCK_PSEUDOTIME and len(pseudotime) == n:
        call[].dst = _view(pseudotime, n, 1)
    elif block != DIFFMAP_BLOCK_PSEUDOTIME and len(groups) == 3 * n:
        call[].dst = MemberMatrix(Int(groups.unsafe_ptr()) + 4 * n * (block - DIFFMAP_BLOCK_GROUPS), n, 1, MEMBER_I32)
    else:
        call[].block = -1
    return True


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
