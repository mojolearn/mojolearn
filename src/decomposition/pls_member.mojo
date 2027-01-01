# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PLSRegression, PLSCanonical, CCA and PLSSVD (kind 3: `PLS_KIND_SVD`'s note)
as MEMBERS (core/member_abi.mojo).

One entry, `pls_member_v2`, named by the family's route rows
(decomposition/member_route_rows_fam2e.mojo). It runs the family's
existing typed RUN (bindings/pls_run.mojo over the typed kit,
bindings/decomp_kit_run.mojo: the centering and scaling, the one
XD_PLS_FIT component loop, the rotations, the coefficients, the
projections) through the route's entry, the x_decomp dispatch of the
estimator's own device route. No kernel is touched.

ROUTE SLOTS (filled by providers/python/member_pls_boundary_door.mojo):
`entry` the x_decomp dispatch of the route's image; `flags` = bit 0 the image
published its table (keyed), bit 1 it is resident (a GPU image), bits 2.. the
kit's `DK_HAS_*` optional-entry mask. A kit is built per member call from
these words, as the estimator's own door builds one per call.

MEMBER_OP_NEW parameters (Float64 words, 8): [0] kind (0 PLSRegression,
1 PLSCanonical, 2 CCA); [1] n_components; [2] max_iter; [3] mode B (0 / 1:
CCA); [4] canonical deflation (0 / 1); [5] svd algorithm (0 nipals, 1 svd);
[6] scale (0 / 1); [7] tol.

VIEWS: X dense row-major host float32; y host float32 rows x targets
(MEMBER_CAN_MULTI_OUTPUT). predict -> dst rows x targets; transform -> dst
rows x components (X only); inverse_transform: x = rows x components ->
dst rows x features. No sample weights; no score (the R^2 runs on the
score binding, `_mojolearn_score`, whose r2 entries are Python-callable
bindings with no native table a member can call: the caller predicts and
runs that metric). A device-home view and a column index are refused in
words.

THE PUBLIC DOOR'S FORMS (lane typed-core-L2, wave 4d; default off), moved in
from bindings/pls_native_door.mojo with the same kit operations in the same
order: `MEMBER_X_UNTESTED` (FIT / PREDICT / TRANSFORM / INVERSE_TRANSFORM):
the host X is uploaded by the kit's tested upload (`DKit.borrow_tested`, the
door's `decomp_door_tested`), refused where the image has none in the door's
words; `fit_output = MEMBER_OP_TRANSFORM` with `MEMBER_PAIRED` (FIT): the
fit's own projections of the X and y it holds (`pls_fit_run` transform:
fit_transform's (x, y) scores) to `dst` and `weights`; `MEMBER_PAIRED`
(TRANSFORM: y = Y, rows x targets; INVERSE_TRANSFORM: y = the Y scores, rows x
components): the second result to `weights`, with the y mean, y std and the
y rotations / y loadings, as the door's second operand.

THE RESIDENT ROUTE (lane vdf-scope-pls, as core/xdecomp_member.mojo's): a GPU
image exports its device pool as a scope transport (x_decomp/member_store.mojo
`x_decomp_store_v1`); the member's UNPACK puts it in `route.fifth` with
SEQ_ROUTE_STORE (providers/python/member_pls_boundary_door.mojo). On such a
route the member answers MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE and reads X
through core/seq_member_rows.mojo `member_rows_open` (prefix "x_decomp"): with
a scope and a pin the whole X is put ONCE in the scope's cache and each
fold's rows are taken ON THE DEVICE into a fresh pool id, which the kit reads
in place (`DKit.borrow_device`); without a pin the fold is gathered on the
host cores. y (fit only) is the fold's rows taken on the host in the same row
tasks. Every PLS kit operation that reads X runs on the device on a GPU
image (the centring, the scaling, the XD_PLS_FIT component loop through the
centred X's pool id, the projections and the products), so X never comes
down. Same words in the same order either way: the bits of the host-input
route and of the CPU column (whose image exports no store, so it answers no
row index).

FITTED-STATE BLOCKS, in index order: 0 `MEMBER_BLOCK_SCALARS` float64
[components fitted, features, targets, training rows]; 1 `MEMBER_BLOCK_COEF`
float32 targets x features; 2 `MEMBER_BLOCK_INTERCEPT` float32 1 x targets
(the target mean); then float32 family blocks `MEMBER_BLOCK_FAMILY + j`:
j 0 x mean (1 x p), 1 x std (1 x p), 2 y std (1 x q), 3 x_weights (p x c),
4 y_weights (q x c), 5 x_loadings (p x c), 6 y_loadings (q x c),
7 x_rotations (p x c), 8 y_rotations (q x c), 9 x scores (n x c), 10 y scores
(n x c), 11 the per-component iteration counts (1 x c'). An import needs
blocks 0, 1, 2 and j 0, 1; an operation whose block was not imported
refuses in words. FIT NOTICES (`MEMBER_BLOCK_NOTICES` by name): the door's
"y residual is constant" UserWarning (core/member_notices.mojo).

The fitted state is OWNED here, in a process-wide store of fixed chunks
(lock only for mint, free and lookup). RESIDENT OPERANDS (lane fx-audit 8): on
a GPU image a query operand's device copy (x mean, x std, y mean, coef,
x rotations, x loadings) is uploaded at the first query that reads it and kept
in the slot, as the old door's resident record kept it (`_fitted_matrix`,
deleted in wave 4e when the public door moved onto this member), and freed at the next
fit, import or free; it is added to each query's kit as the door adds it
(`add_resident`: same routes, same words). After the first query: one
acquire load per operand. SERIAL BY NATURE: the store's
bookkeeping and the per-block driver loops; the numerical work is the
image's own kernels.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS, MEMBER_READS_INVERSE, MEMBER_READS_PAIR
from std.memory import unsafe_memcpy
from std.atomic import Atomic, Ordering
from x_decomp.decomp_kit_run import DKit
from core.entry_table import EntryRef, entry_ref_call, entry_ref_unresolved
from x_decomp.descriptor_schema import XD_DEV_FREE
from x_decomp.pls_run import (
    PlsFit, PlsFitWords, pls_fit_run, pls_project, pls_rebuild, pls_predict_run, pls_svd_fit_run,
)
from core.device_route import DeviceRoute
from core.abi.abi_core import (
    MEMBER_GIL_FREE, MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_COEF, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_NOTICES,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_NOTICES, MEMBER_IMPORT_DONE, MEMBER_X_UNTESTED,
    member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_calls import MEMBER_PAIRED
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_PREDICT
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT  # lane w1090d
from core.abi.abi_residency import MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM
from core.member_admit_words import member_value_error_finite
from core.member_handed_dst import MemberHandedDst, member_second_there
from core.member_predict_dst import member_call_at
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_finite, member_handoff_route, member_handoff_write_view, member_word_view
from core.seq_member_rows import SeqRows, member_rows_open, seq_rows_close, seq_rows_route, SEQ_ROUTE_STORE
from core.member_notices import member_notice_add, MEMBER_NOTICE_PLS_RESIDUAL, MEMBER_NOTICE_WORDS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _BLOCKS = 15          # index 0 is the float64 scalars; 1 .. 14 float32
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
# Index of each block in `PlsMemberSlot.blocks` (and in the by-index walk).
comptime _I_COEF = 1
comptime _I_YMEAN = 2
comptime _I_XMEAN = 3
comptime _I_XSTD = 4
comptime _I_YSTD = 5
comptime _I_XWEIGHT = 6
comptime _I_YWEIGHT = 7
comptime _I_XLOAD = 8
comptime _I_XROT = 10
#: MEMBER_OP_IMPORT, family-local `call.flags` bit read with MEMBER_IMPORT_DONE (wave 6 lane ANC; set only by the
#: public queries' hold miss, bindings/member_pls_boundary_door.mojo `pls_query_state`): A QUERY STATE.
#: Only the X mean (every query reads it) must be held; coef_, the target mean and the X / target std may be
#: absent (a block no query of that call reads, absent or not admissible), each of its fitted size when present.
#: An absent block exports empty (rows 0); the adapter's hold never serves a query that reads it from this state,
#: and `_block` refuses it should any caller try. Off (fit, every META import): coef_, the target mean, the X mean
#: and std must be whole, as before.
comptime PLS_IMPORT_QUERY = 1125899906842624


struct PlsMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var kind: Int
    var words: List[Float64]
    var scalars: List[Float64]
    var blocks: List[List[Float32]]
    var rows: List[Int]
    var cols: List[Int]
    # FIT NOTICES (core/member_notices.mojo): "y residual is constant", set by
    # the fit, cleared with the blocks.
    var notices: List[Float64]
    # RESIDENT OPERANDS (module note): per block its device copy (-1: none),
    # the bit mask of blocks whose copy is published (acquire / release), the
    # lock word of a first upload and the x_decomp entry that frees them.
    var dev: List[Int]
    var dev_ready: Int64
    var dev_lock: Int64
    var dev_entry: EntryRef

    def __init__(out self):
        self.fitted = False
        self.kind = 0
        self.words = List[Float64]()
        self.scalars = List[Float64]()
        self.blocks = List[List[Float32]]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.notices = List[Float64]()
        self.dev = List[Int]()
        self.dev_ready = 0
        self.dev_lock = 0
        self.dev_entry = entry_ref_unresolved()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as PlsMemberStore
# / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state
# comes back from `release` and its resident copies are freed after the unlock, `_release_slot`). V3: the store
# became MemberStoreTable[PlsMemberSlot] (generation / live moved from the slot to the store's cell); name and version
# moved together.
comptime _STORE = MemberStore[PlsMemberSlot, "MojolearnPlsMemberStoreV3", 3, "PLS", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[PlsMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _empty_blocks(mut slot: PlsMemberSlot):
    slot.blocks = List[List[Float32]](length=_BLOCKS, fill=List[Float32]())
    slot.rows = List[Int](length=_BLOCKS, fill=0)
    slot.cols = List[Int](length=_BLOCKS, fill=0)
    slot.scalars = List[Float64]()
    slot.notices = List[Float64]()


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the NEW words, empty blocks and no resident copy (built here, outside the store's lock)."""
    var state = PlsMemberSlot()
    state.kind = Int(words[0])
    state.words = words^
    _empty_blocks(state)
    state.dev = List[Int](length=_BLOCKS, fill=-1)
    return _STORE.mint(state^)


def _release_slot(handle: Int) raises:
    """FREE: the state comes back from the store (`release`) and its resident copies are freed after the store's
    unlock (as the old `_lookup(handle, True)` freed them after its unlock), with its blocks. Once per free."""
    var gone = _STORE.release(handle)
    _free_device(gone.dev, gone.dev_entry)


def _free_device(handles: List[Int], entry: EntryRef):
    """Return resident operand copies to the x_decomp pool (best effort: a
    failing free leaks one small buffer, never a refusal of the operation)."""
    for i in range(len(handles)):  # driver-loop: over the fitted blocks (fifteen)
        if handles[i] >= 0:
            try:
                _ = entry_ref_call(entry, XD_DEV_FREE, List[Int](), [handles[i]], List[Float64]())
            except:
                pass


def _drop_device(slot: _SlotP):
    """Free this state's resident operand copies before its blocks change (a
    fit, an import). The state is owned by its caller there: no query runs."""
    if Atomic.load[ordering=Ordering.ACQUIRE](
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_ready)))) == 0:
        return
    var handles = slot[].dev.copy()
    var entry = slot[].dev_entry
    slot[].dev = List[Int](length=_BLOCKS, fill=-1)
    slot[].dev_ready = 0
    slot[].dev_entry = entry_ref_unresolved()
    _free_device(handles, entry)


#: PLSSVD (lane w736): one singular value decomposition of the cross-covariance (x_decomp/pls_run.mojo
#: `pls_svd_fit_run`). Its NEW words read are [1] n_components and [6] scale; its fitted blocks the scalars, the two
#: means, the two stds and the weights (the other blocks export empty); its operations fit and transform (each in its
#: paired form too): the weights project, there is no coef, loading or rotation.
comptime PLS_KIND_SVD = 3
#: `route.flags` bit of a PLSSVD route (decomposition/member_route_rows_fam2e.mojo `pls_route_row`, once per
#: construction): what a capability question of a state reads its kind from. Not a kit word.
comptime PLS_ROUTE_SVD = 2097152


def _name(kind: Int) -> String:
    if kind == PLS_KIND_SVD:
        return String("PLSSVD")
    return String("PLSRegression") if kind == 0 else (String("PLSCanonical") if kind == 1 else String("CCA"))


def _x_basis(kind: Int) -> Int:
    """The block that projects X: the rotations, PLSSVD's weights."""
    return _I_XWEIGHT if kind == PLS_KIND_SVD else _I_XROT


def _y_basis(kind: Int) -> Int:
    """The block that projects y."""
    return _I_YWEIGHT if kind == PLS_KIND_SVD else 11


from core.member_refusals import member_dense_f32 as _dense, member_not_fitted as _not_fitted, member_whole_views as _whole


def _kit(route: DeviceRoute) -> DKit:
    """The typed kit of the route's x_decomp image, as the door's
    `decomp_kit_unpack` builds it (one per operation). The store bit
    (SEQ_ROUTE_STORE) and PLS_ROUTE_SVD are not kit words."""
    return DKit(route.entry, (route.flags & 1) != 0, (route.flags & 2) != 0,
                (route.flags & ~(SEQ_ROUTE_STORE | PLS_ROUTE_SVD)) >> 2)


comptime PLS_STORE_PREFIX = "x_decomp"


def _rows(call: _CallP, y_cols: Int, estimator: String) raises -> SeqRows:
    """The call's X (module note, THE RESIDENT ROUTE): `rows.x` a host
    address, or `-(id + 1)` of a pool id this call reads in place; `rows.n`
    the rows it covers; `rows.y` y's host address (the fold's words under a
    row index) when `y_cols` > 0. Close with `seq_rows_close`."""
    if not seq_rows_route(call[].route):
        _whole(call, estimator)
        return SeqRows(call[].x.rows, call[].x.cols, call[].x.data, call[].y.data if y_cols > 0 else 0)
    return member_rows_open(call, y_cols, estimator, String(PLS_STORE_PREFIX))


def _kit_x(mut kit: DKit, rows: SeqRows, call: _CallP, estimator: String) raises -> Int:
    """The call's X in the kit: the borrowed host words, or the pool id read
    in place (`borrow_device`: a host matrix by route, so every route is the
    borrowed X's; every PLS operation reads it on the device). A host X the
    caller did not test (MEMBER_X_UNTESTED) is borrowed through the kit's
    tested upload, as the public door's `decomp_door_tested`."""
    if rows.x >= 0:
        if (call[].flags & MEMBER_X_UNTESTED) != 0:
            if not kit.defers_finite():
                raise Error("RuntimeError: mojolearn " + estimator
                    + ": X was admitted untested but this binding has no tested upload")
            return kit.borrow_tested(rows.x, rows.n, rows.d, estimator)
        return kit.borrow(rows.x, rows.n, rows.d)
    return kit.borrow_device(-(rows.x + 1), rows.n, rows.d)


def _take(mut kit: DKit, a: Int, dst: Int, count: Int) raises:
    """Kit matrix `a`'s `count` words into `dst`, once: a device-only matrix
    comes down straight into them (the door's `decomp_kit_out_shape`, lane
    fb2-neighbors: no kit store and no second pass), else one copy of its
    host words. A read only: the matrix keeps its device / host state."""
    if count == 0:
        return
    if kit.matrices[a].device >= 0 and not kit._has_host(a):
        kit.dev_download(kit.matrices[a].device, dst, count)
        return
    kit.host(a)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=kit.ptr(a), count=count)


def _keep(mut kit: DKit, slot: _SlotP, index: Int, a: Int) raises:
    """Copy kit matrix `a` into the slot's block `index` (host words; a
    device-only result comes down into them directly, `_take`)."""
    var count = kit.size(a)
    var words = List[Float32](unsafe_uninit_length=count)
    _take(kit, a, Int(words.unsafe_ptr()), count)
    slot[].blocks[index] = words^
    slot[].rows[index] = kit.nrows(a)
    slot[].cols[index] = kit.ncols(a)


def _block(mut kit: DKit, slot: _SlotP, index: Int, estimator: String) raises -> Int:
    """A fitted query operand. On a GPU image its device copy is the slot's
    (uploaded at the first query that reads it: module note), added as the
    door adds its resident record's (`add_resident`: host words first, so no
    route or bit changes); elsewhere the host words borrowed in place."""
    if len(slot[].blocks[index]) == 0:
        raise Error("NotFittedError: this " + estimator + " member state lacks the fitted block this operation reads")
    var address = Int(slot[].blocks[index].unsafe_ptr())
    var rows = slot[].rows[index]
    var cols = slot[].cols[index]
    var n = rows * cols
    if not kit.resident or not kit.keyed or n < 1:
        return kit.borrow(address, rows, cols)
    var bit = Int64(1) << Int64(index)
    var ready = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_ready)))
    if (Atomic.load[ordering=Ordering.ACQUIRE](ready) & bit) == 0:
        var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_lock)))
        shared_slot_lock(lock)
        try:
            var mask = Atomic.load[ordering=Ordering.ACQUIRE](ready)
            if (mask & bit) == 0:
                var handle = kit.dev_alloc(n)
                try:
                    kit.dev_upload(handle, address, n)
                except error:
                    kit.dev_free(handle)
                    raise error^
                slot[].dev[index] = handle
                slot[].dev_entry = kit.entry
                Atomic.store[ordering=Ordering.RELEASE](ready, mask | bit)
        finally:
            shared_slot_unlock(lock)
    return kit.add_resident(address, slot[].dev[index], rows, cols)


def _write(mut kit: DKit, a: Int, call: _CallP, dst: MemberMatrix, estimator: String) raises:
    _dense(dst, "the output buffer", estimator)
    if dst.rows != kit.nrows(a) or dst.cols != kit.ncols(a):
        raise Error("ValueError: the output buffer of a " + estimator + " member holds " + String(kit.nrows(a))
            + " x " + String(kit.ncols(a)) + " values")
    if dst.data < 0 and kit.size(a) > 0 and kit.matrices[a].device >= 0:
        # a hand-off slot (lane w1041, `pls_member_v2`): the kit's one download writes it device to device
        # (x_decomp/resident.mojo `dev_download_run`), whether or not the matrix has host words too
        kit.dev_download(kit.matrices[a].device, dst.data, kit.size(a))
        return
    if dst.data < 0 and kit.size(a) > 0:
        # a hand-off slot, and an answer the kit made in host words (a step with no device form): uploaded once,
        # counted (lane w1041; moved here from `_query` by lane w1132c, for a fit's scores too)
        kit.host(a)
        member_handoff_write_view(call[].route, member_word_view(dst.data, kit.nrows(a), kit.ncols(a)), kit.at(a))
        call[].crossed += 1
        return
    _take(kit, a, dst.data, kit.size(a))


def _fit(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot[].kind)
    if not seq_rows_route(call[].route):
        _whole(call, estimator)
    var paired = (call[].flags & MEMBER_PAIRED) != 0
    if call[].fit_output != 0 and (call[].fit_output != MEMBER_OP_TRANSFORM or not paired):
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0 and not paired:
        raise Error("TypeError: a " + estimator + " member fits without sample weights")
    _dense(call[].x, "X", estimator)
    _dense(call[].y, "y", estimator)
    var p = call[].x.cols
    var q = call[].y.cols
    if call[].y.rows != call[].x.rows:
        raise Error("Found input variables with inconsistent numbers of samples: [" + String(call[].x.rows) + ", "
            + String(call[].y.rows) + "]")
    var n = call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows
    if n < 2:
        raise Error("Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", " + String(p)
            + ")) while a minimum of 2 is required.")
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var nc = Int(w[unsafe_offset=1])
    var canonical = w[unsafe_offset=4] != 0.0
    var svd = slot[].kind == PLS_KIND_SVD
    var bound = min(n, min(p, q)) if (canonical or svd) else p
    if svd and nc > bound:
        # scikit-learn's words for PLSSVD
        raise Error("ValueError: `n_components` upper bound is " + String(bound) + ". Got " + String(nc)
            + " instead. Reduce `n_components`.")
    if not (1 <= nc and nc <= bound):
        raise Error("n_components == " + String(nc) + ", while 1 <= n_components <= " + String(bound) + " is required")
    var words = PlsFitWords(nc, Int(w[unsafe_offset=2]), w[unsafe_offset=3] != 0.0, canonical, w[unsafe_offset=5] != 0.0, w[unsafe_offset=6] != 0.0, w[unsafe_offset=7])
    slot[].fitted = False
    _drop_device(slot)
    _empty_blocks(slot[])
    var held = _rows(call, q, estimator)
    var kit = _kit(call[].route)
    try:
        var x = _kit_x(kit, held, call, estimator)
        var ym: Int
        if held.y < 0:
            # taken device to device into this image's pool beside X (`member_rows_open`), and read there in place
            ym = kit.borrow_device(held.y_taken, n, q)
        else:
            ym = kit.borrow(held.y, n, q)
        var transform = call[].fit_output == MEMBER_OP_TRANSFORM
        var fit: PlsFit
        if svd:
            fit = pls_svd_fit_run(kit, x, ym, nc, words.scale, transform)
        else:
            fit = pls_fit_run(kit, x, ym, words, transform)
        if transform:
            # fit_transform (the door's `pls_fit_pack`): the projections of
            # the X and y this fit holds, written before the blocks are kept.
            _write(kit, fit.tx, call, call[].dst, estimator)
            _write(kit, fit.ty, call, call[].weights, estimator)
        if not svd:
            _keep(kit, slot, _I_COEF, fit.coef)
        _keep(kit, slot, _I_YMEAN, fit.y_mean)
        _keep(kit, slot, _I_XMEAN, fit.x_mean)
        _keep(kit, slot, _I_XSTD, fit.x_std)
        _keep(kit, slot, _I_YSTD, fit.y_std)
        # x_weights, y_weights, then (not PLSSVD's) x_scores, y_scores, x_loadings, y_loadings
        var order: List[Int] = [_I_XWEIGHT, _I_YWEIGHT, 12, 13, 8, 9]
        for k in range(len(fit.outs)):  # driver-loop: over the fitted blocks (six, PLSSVD's two)
            _keep(kit, slot, order[k], fit.outs[k])
        if not svd:
            _keep(kit, slot, _I_XROT, fit.x_rotations)
            _keep(kit, slot, 11, fit.y_rotations)
        var counts = List[Float32](length=len(fit.iterations), fill=0.0)
        for k in range(len(fit.iterations)):  # driver-loop: over the fitted components
            counts[k] = Float32(Int(fit.iterations[k]))
        slot[].rows[14] = 1
        slot[].cols[14] = len(counts)
        slot[].blocks[14] = counts^
        slot[].scalars = List[Float64](length=4, fill=0.0)
        slot[].scalars[0] = Float64(fit.done)
        slot[].scalars[1] = Float64(p)
        slot[].scalars[2] = Float64(q)
        slot[].scalars[3] = Float64(n)
        # The door's "y residual is constant at iteration k" (`pls_fit_pack`).
        if fit.done < nc:
            member_notice_add(slot[].notices, MEMBER_NOTICE_PLS_RESIDUAL, Float64(fit.done))
    finally:
        kit.close()
        seq_rows_close(call, held)
    slot[].fitted = True


def _second_in(mut kit: DKit, held: SeqRows, call: _CallP) raises -> Int:
    """A paired call's second operand in the kit: the borrowed host words, or the pool id its slot was taken into."""
    if held.y_taken >= 0:
        return kit.borrow_device(held.y_taken, call[].y.rows, call[].y.cols)
    return kit.borrow(call[].y.data, call[].y.rows, call[].y.cols)


def _query(slot: _SlotP, call: _CallP, operation: Int) raises:
    var estimator = _name(slot[].kind)
    if slot[].kind == PLS_KIND_SVD and operation != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, operation)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].x, "X", estimator)
    var p = Int(slot[].scalars[1])
    var paired = (call[].flags & MEMBER_PAIRED) != 0 and operation != MEMBER_OP_PREDICT
    if paired:
        _dense(call[].y, "the second operand", estimator)
        if call[].y.data < 0 and not member_handoff_finite(
                call[].route, member_word_view(call[].y.data, call[].y.rows, call[].y.cols)):
            raise Error(member_value_error_finite(estimator, "y"))  # (a slot's words, which no host scan reads)
    # (the second operand in a slot beside X's is taken device to device with it, `_second_in`)
    var held = _rows(call, call[].y.cols if paired and call[].y.data < 0 else 0, estimator)
    var kit = _kit(call[].route)
    try:
        var result: Int
        var second = -1
        if operation == MEMBER_OP_INVERSE_TRANSFORM:
            if call[].x.cols != slot[].cols[_I_XLOAD]:
                raise Error("ValueError: X has " + String(call[].x.cols) + " components, the model has "
                    + String(slot[].cols[_I_XLOAD]))
            # The door's order: the scores, the x loadings, std, mean; then
            # the Y scores with the y loadings, std, mean.
            var z = _kit_x(kit, held, call, estimator)
            var basis = _block(kit, slot, _I_XLOAD, estimator)
            var scale = _block(kit, slot, _I_XSTD, estimator)
            var mean = _block(kit, slot, _I_XMEAN, estimator)
            var b = -1
            var b_basis = -1
            var b_scale = -1
            var b_mean = -1
            if paired:
                b = _second_in(kit, held, call)
                b_basis = _block(kit, slot, 9, estimator)
                b_scale = _block(kit, slot, _I_YSTD, estimator)
                b_mean = _block(kit, slot, _I_YMEAN, estimator)
            result = pls_rebuild(kit, z, basis, scale, mean)
            if paired:
                second = pls_rebuild(kit, b, b_basis, b_scale, b_mean)
        else:
            if call[].x.cols != p:
                raise Error("X has " + String(call[].x.cols) + " features, but " + estimator + " is expecting "
                    + String(p) + " features as input.")
            var x = _kit_x(kit, held, call, estimator)
            if operation == MEMBER_OP_PREDICT:
                result = pls_predict_run(kit, x, _block(kit, slot, _I_XMEAN, estimator),
                    _block(kit, slot, _I_COEF, estimator), _block(kit, slot, _I_YMEAN, estimator))
            else:
                # The door's order: X, Y, then the x mean, std, rotations and
                # the y mean, std, rotations.
                var b = -1
                if paired:
                    b = _second_in(kit, held, call)
                var mean = _block(kit, slot, _I_XMEAN, estimator)
                var scale = _block(kit, slot, _I_XSTD, estimator)
                var basis = _block(kit, slot, _x_basis(slot[].kind), estimator)
                var b_mean = -1
                var b_scale = -1
                var b_basis = -1
                if paired:
                    b_mean = _block(kit, slot, _I_YMEAN, estimator)
                    b_scale = _block(kit, slot, _I_YSTD, estimator)
                    b_basis = _block(kit, slot, _y_basis(slot[].kind), estimator)
                result = pls_project(kit, x, mean, scale, basis)
                if paired:
                    second = pls_project(kit, b, b_mean, b_scale, b_basis)
        _write(kit, result, call, call[].dst, estimator)
        if second >= 0:
            _write(kit, second, call, call[].weights, estimator)
    finally:
        kit.close()
        seq_rows_close(call, held)


def _index_of(name: Int) -> Int:
    if name == MEMBER_BLOCK_SCALARS:
        return 0
    if name == MEMBER_BLOCK_COEF:
        return 1
    if name == MEMBER_BLOCK_INTERCEPT:
        return 2
    if name >= MEMBER_BLOCK_FAMILY and name < MEMBER_BLOCK_FAMILY + _BLOCKS - 3:
        return 3 + name - MEMBER_BLOCK_FAMILY
    return -1


def _name_of(index: Int) -> Int:
    if index == 0:
        return MEMBER_BLOCK_SCALARS
    if index == 1:
        return MEMBER_BLOCK_COEF
    if index == 2:
        return MEMBER_BLOCK_INTERCEPT
    return MEMBER_BLOCK_FAMILY + index - 3


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block (the slot owns the words until the state's
    next fit, import or free)."""
    if not slot[].fitted:
        _not_fitted(_name(slot[].kind))
    var index: Int
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        index = call[].block
    else:
        index = _index_of(call[].block)
    if index < 0 or index >= _BLOCKS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PLS member has no fitted block " + String(call[].block))
    if index == 0:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    else:
        call[].dst = MemberMatrix(Int(slot[].blocks[index].unsafe_ptr()), slot[].rows[index], slot[].cols[index])
    call[].block = _name_of(index)
    call[].out_cols = _BLOCKS


def _import(slot: _SlotP, call: _CallP) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot[].kind)
    var index = _index_of(call[].block)
    _drop_device(slot)
    if index == 0:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the PLS scalars block is four host float64 words")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=4, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=4)
    elif index > 0:
        var count = call[].x.rows * call[].x.cols
        # a block the state does not hold (a query state's absent blocks, PLS_IMPORT_QUERY) exports empty: its SAVE
        # walk carries it so (lane SFIX-RESTORE: refused before); the completion checks what the state needs
        if count > 0:
            _dense(call[].x, "a fitted block", estimator)
        var words = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        slot[].blocks[index] = words^
        slot[].rows[index] = call[].x.rows
        slot[].cols[index] = call[].x.cols
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PLS member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted PLS state needs its scalars block")
    var p = Int(slot[].scalars[1])
    var q = Int(slot[].scalars[2])
    if (call[].flags & PLS_IMPORT_QUERY) != 0:
        # A QUERY STATE: the X mean whole; every other checked block absent or of its fitted size.
        var coef_held = len(slot[].blocks[_I_COEF]) > 0
        if (p < 1 or len(slot[].blocks[_I_XMEAN]) != p
                or (coef_held and (slot[].rows[_I_COEF] != q or slot[].cols[_I_COEF] != p))
                or (len(slot[].blocks[_I_YMEAN]) > 0 and len(slot[].blocks[_I_YMEAN]) != q)
                or (len(slot[].blocks[_I_XSTD]) > 0 and len(slot[].blocks[_I_XSTD]) != p)
                or (len(slot[].blocks[_I_YSTD]) > 0 and len(slot[].blocks[_I_YSTD]) != q)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted PLS state needs coef (targets x features), the target mean and the X "
                + "mean and std")
        slot[].fitted = True
        return
    if slot[].kind == PLS_KIND_SVD:
        var c = Int(slot[].scalars[0])
        if (c < 1 or len(slot[].blocks[_I_YMEAN]) != q or len(slot[].blocks[_I_XMEAN]) != p
                or len(slot[].blocks[_I_XSTD]) != p or len(slot[].blocks[_I_YSTD]) != q
                or slot[].rows[_I_XWEIGHT] != p or slot[].cols[_I_XWEIGHT] != c
                or slot[].rows[_I_YWEIGHT] != q or slot[].cols[_I_YWEIGHT] != c):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted PLSSVD state needs the X and target means and stds and both weights")
        slot[].fitted = True
        return
    if (slot[].rows[_I_COEF] != q or slot[].cols[_I_COEF] != p or len(slot[].blocks[_I_YMEAN]) != q
            or len(slot[].blocks[_I_XMEAN]) != p or len(slot[].blocks[_I_XSTD]) != p):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted PLS state needs coef (targets x features), the target mean and the X "
            + "mean and std")
    slot[].fitted = True


def _outputs(call: _CallP) raises:
    """OUTPUTS with or without a state (item 10), float32 for every
    operation: predict = targets, transform = components, inverse_transform
    = features. A fitted state answers its own; otherwise the NEW words'
    n_components and the caller's shape words (`y.cols`, `x.cols`) do.
    Another operation is refused, never sized."""
    var asked = call[].flags
    var targets = max(1, call[].y.cols)
    var features = call[].x.cols
    var components = 0
    if call[].state != 0:
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        components = Int(slot[].words[1])
        if slot[].fitted:
            targets = Int(slot[].scalars[2])
            features = Int(slot[].scalars[1])
            components = slot[].cols[_x_basis(slot[].kind)]
    elif call[].param_count == 8 and call[].params:
        components = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=1])
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PLS member's OUTPUTS without a state needs its NEW words")
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    if asked == MEMBER_OP_PREDICT:
        call[].out_cols = targets
    elif asked == MEMBER_OP_TRANSFORM:
        call[].out_cols = components
    elif asked == MEMBER_OP_INVERSE_TRANSFORM:
        call[].out_cols = features
        call[].dst.cols = targets  # (the second answer's width, y_reconstructed's)
    else:
        member_unsupported("a PLS member", asked)
    if asked != MEMBER_OP_PREDICT and call[].state != 0 and _rows_bits(call) & MEMBER_DEVICE_DST_TRANSFORM != 0:
        member_second_there(call)  # (given y in a slot, both answers are left in slots: `_write`)


def _new(call: _CallP) raises:
    if call[].param_count != 8 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PLS member takes eight parameters")
    var w = _F64P(unsafe_from_address=call[].params)
    if w[unsafe_offset=0] != 0.0 and w[unsafe_offset=0] != 1.0 and w[unsafe_offset=0] != 2.0 and w[unsafe_offset=0] != Float64(PLS_KIND_SVD):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown PLS member kind")
    var words = List[Float64](length=8, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=w, count=8)
    call[].state = _mint(words^)


def _rows_bits(call: _CallP) -> Int:
    """MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE on the store route only (THE
    RESIDENT ROUTE): every kind and every operation of this member reads X
    through `_rows`. The host image exports no store, so it answers none."""
    if not seq_rows_route(call[].route):
        return 0
    # a hand-off X too (lane w833): `member_rows_open` takes the slot into a pool id, `MemberHanded` in the ABI entry
    # and a hand-off dst (lane w1041, `_write`)
    # and a fit's X and y (lane w1090d, `_fit`; a fitted state holds host blocks alone)
    return MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | (
        MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT
        | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM  # (lane w1132c: the X scores, by the same `_query`)
        if member_handoff_route(call[].route) else 0)


def _pls_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_INVERSE | MEMBER_READS_PAIR
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device,
        # 2026-12-09; was MEMBER_GIL_DOOR, fx-gil round 4): the RUN functions
        # (`pls_fit_run`, `pls_project`, `pls_rebuild`, `pls_predict_run`) are
        # the ones the old door ran with the GIL released (two threads at
        # once); the helpers around them read the call's own words; the store
        # has its own lock; the image's contexts are used only under the
        # device-work lock (`member_call`). No process-wide state is left for
        # the process lock to guard, so its C calls take none.
        if call[].state != 0 and (call[].route.flags & PLS_ROUTE_SVD) != 0:
            # kind-exact: PLSSVD only projects. Its route says so (one bit test; no store lookup for any kind)
            return (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
                | MEMBER_CAN_MULTI_OUTPUT | MEMBER_GIL_FREE | _rows_bits(call))
        return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM
            | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_COEF | MEMBER_CAN_MULTI_OUTPUT | MEMBER_CAN_NOTICES
            | MEMBER_GIL_FREE | _rows_bits(call))
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _release_slot(call[].state)  # the resident copies and the state's blocks are freed after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_INVERSE_TRANSFORM:
        _query(slot, call, operation)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot[].kind), operation)
    return 0


def pls_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of PLSRegression, PLSCanonical and CCA (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        # (an inverse_transform reads its scores as a transform its X; a paired call's second operand and second output lie
        # in slots beside X's: core/member_device_io.mojo `member_handoff_enter` puts their words in the call too)
        var handed = MemberHanded(call, MEMBER_OP_TRANSFORM if operation == MEMBER_OP_INVERSE_TRANSFORM else operation,
                                  "PLS", False, True, True)
        var left = MemberHandedDst(call, operation, "PLS", True)  # (a transform's too: lane w1132c)
        var word = 0
        try:
            left.open_slot(call)
            word = _pls_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
