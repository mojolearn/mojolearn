# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PCA and TruncatedSVD as MEMBERS (core/member_abi.mojo).

One entry, `decomposition_member_v2`, published by each estimators image
(`decomposition_member_publish`, beside the linear member). It runs the
family's existing typed RUN, the PCA and TruncatedSVD native drivers
(core/pca_native_api.mojo `PCANativeDriver`, core/tsvd_native_api.mojo
`TSVDNativeDriver`), over the entries of the `DeviceRoute` it is handed, the
same entries the estimators' own doors call (bindings/pca_fit_native_door.mojo,
bindings/tsvd_native_door.mojo). No kernel is touched.

Route slots read: PCA: `entry` the PCA native entry of the estimator's image
(`flags` its PCA_CAP_* word). TruncatedSVD: `entry` the estimators image's
TruncatedSVD entry, `second` the x_decomp image's (randomized and TSQR arms;
`has_second` False when that image did not connect); `flags` bits
DECOMP_ROUTE_FUSED (entry has the fused fit), DECOMP_ROUTE_TSQR (the x_decomp
image takes the TSQR fit: its qfix bit and TSVD_CAP_TSQR), DECOMP_ROUTE_TSQR_MISSING
(qfix asks for the TSQR fit and the image does not export it: refused as the
door refuses), DECOMP_ROUTE_RANDOMIZED (the x_decomp image has the randomized
fit), DECOMP_ROUTE_RESIDENT (the entry keeps components resident: the state
opens one lease at its first transform and every transform / inverse reads
that device copy, as the door's lease does; closed at refit, import, free). PCA answers score and score_samples (and get_covariance, get_precision as TRANSFORM queries 1 and 2: `_pca_factor`, lane w520-s3a); TruncatedSVD has no score.

MEMBER_OP_NEW parameters (Float64 words, 11, or the first 10):
  [0] kind: 0 PCA, 1 TruncatedSVD
  [1] n_components: -1 None (min(n_samples, n_features)), else the count
  [2] keep mode (PCA): 0 the count in [1], 1 a fraction in (0, 1) ([3]), 2 'mle'
  [3] the fraction (keep mode 1); TruncatedSVD: 1 = [7] is n_iter as given (a negative count passed to the
      driver as given, never 'auto'; lane typed-core-L5, wave 4g), 0 = [7] < 0 is 'auto' (every existing caller)
  [4] solver: 0 covariance ('auto', 'covariance_eigh', 'jacobi'), 1 'full', 2 'randomized', 3 'auto' named
      (lane typed-core-L5, wave 4d: a dense X fits it as 0; a CSR X takes the sparse rule's 'auto',
      `pca_csr_plan`); the Python door's CSR fit and, since lane sparse2, the C library (core/schema/decomposition.json
      spells 'auto' 3) send 3 for 'auto'; a dense fit reads 3 as 0. 4 'arpack' (both kinds): the randomized drivers with
      the Lanczos bidiagonalization's basis in the sketch's place (x_decomp/pca_randomized.mojo `lanczos_range_body`)
  [5] whiten (PCA): 0 / 1
  [6] n_oversamples (randomized)
  [7] power iterations (randomized; PCA iterated_power, TruncatedSVD n_iter): -1 'auto'
  [8] seed (randomized): random_state & 0xFFFFFFFF, 0 for None
  [9] power_iteration_normalizer (randomized): x_decomp/descriptor_schema.mojo RSVD_NORMALIZER_*
  [10] tol ('arpack')

Views: X dense row-major host float32; no y (ignored), no sample weights (a
given weight is refused: no MEMBER_CAN_SAMPLE_WEIGHT), no row or column
index, no device-home view (the caller hands over gathered host words). The
transform of an unwhitened PCA and of TruncatedSVD tests X's finite words in
the kernel, over its own upload, as the doors do; the caller's UNPACK admits
an inverse_transform's input (and a whitened PCA transform's) finite, as the
doors' admission does. `call.fit_output = MEMBER_OP_TRANSFORM` writes the
training rows' projection to `dst` (rows x n_components) in the fit call;
for a fraction or 'mle' n_components PCA takes `dst` rows x min(n_samples,
n_features) and the fit writes the rows x n_components_ projection packed at
its start (the solver's packed prefix; the caller crops it, as the public
door did; lane typed-core-L5 wave 4e). MEMBER_X_FINITE on a PCA fit: the
caller's admission found X finite, so the request does not test it again
(the public door's `not x.finite` test word).

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
  0 `MEMBER_BLOCK_SCALARS` float64: PCA [noise_variance_, n_components_,
    n_features_in_, n_samples_]; TruncatedSVD [n_components_, n_features_in_]
  1 `DECOMP_BLOCK_COMPONENTS` (MEMBER_BLOCK_FAMILY) float32 n_components_ x n_features_in_
  then PCA only: `DECOMP_BLOCK_MEAN` float32 1 x n_features_in_
  then `DECOMP_BLOCK_VARIANCE`, `DECOMP_BLOCK_RATIO`, `DECOMP_BLOCK_SINGULAR`
    float32 1 x n_components_ (explained_variance_, explained_variance_ratio_,
    singular_values_).
PCA has 6 blocks, TruncatedSVD 5; an import needs every block of its kind.

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's store, core/linear_member.mojo): a slot never moves once
minted, the lock covers only mint, free and the handle lookup. Members are
independent: a caller runs folds and candidates on its own workers, one
handle each. Serial by nature here: the store's bookkeeping.
"""
from std.memory import bitcast, unsafe_memcpy
from x_decomp.descriptor_schema import RSVD_LANCZOS  # svd_solver / algorithm 'arpack' in the randomized drivers' words
from core.admitted_refusals import admitted_finite_refuse, admitted_finite_wording
from core.host_finite_scan import host_all_finite_f32  # lane w925a: a score's host rows
from x_decomp.pca_native_api import (
    PCAFitRequest, PCAFitResult, PCAQueryRequest, PCAQueryResult, PCAFoldStore, PCANativeDriver, PCA_CAP_WHITEN,
)
from x_decomp.tsvd_native_api import (
    TSVDFitRequest, TSVDQueryRequest, TSVDNativeDriver, TSVD_GRAM, TSVD_FUSED, TSVD_EXPLAINED,
    TSVD_RANDOMIZED, TSVD_TSQR,
)
# lane w520-s3a: PCA's get_covariance, get_precision, score_samples and score, FactorAnalysis's query body on the
# decomposition provider the PCA route already carries in `second` (x_decomp/tsvd_native_api.mojo TSVD_PCA_FACTOR)
from x_decomp.tsvd_native_api import TSVD_PCA_FACTOR
from core.member_abi import (
    MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_CAN_SCORE, MEMBER_CAN_SCORE_SAMPLES, MEMBER_FAMILY_QUERY,
    MEMBER_DERIVED, MEMBER_FIT_OPTIONS,
)
from core.pca_exact_run import pca_refusal, pca_too_small
from x_decomp.tsvd_run import _too_small as tsvd_too_small
from x_decomp.tsvd_run import (
    tsvd_component_count, tsvd_randomized_refuse, tsvd_tsqr_route, tsvd_tsqr_refuse, tsvd_exact_route,
    tsvd_check_features,
)
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_OUTPUTS,
    MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_abi import MEMBER_IMPORT_SET  # lane w14-core item 2: an assigned components_
from core.member_abi import MEMBER_IGNORES_Y  # lane w60-compose: PCA / TruncatedSVD fit reads no y
from core.member_abi import MEMBER_DEVICE_X_PREDICT
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_X_UNTESTED  # lane w925
from core.member_abi import MEMBER_DEVICE_DST_TRANSFORM  # lane w1042
from core.member_handed_dst import MemberHandedDst
from core.member_device_io import (
    MemberHandoff, MemberHandoffSaved, member_handoff_enter, member_handoff_finite, member_handoff_read,
    member_handoff_route, member_is_handoff,
)
from core.fold_x_word import fold_x_slot, fold_x_word
from core.prep_entry_table import xp_transport_call
from core.store_entry_table import xp_store_ref
from core.transport_abi import XP_DEV_ADOPT
from core.member_families import MEMBER_FAMILY_DECOMPOSITION
from core.native_descriptor_abi import NativeDescriptorError
from core.entry_table import EntryRef, entry_ref_unresolved
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore
from core.admitted_refusals import door_rows_refuse
from core.seq_member_rows import SEQ_ROUTE_STORE, seq_rows_route, seq_rows_target
from core.member_abi import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_I32, MEMBER_I64, MEMBER_HOME_DEVICE
from core.member_abi import MEMBER_GIL_FREE
from core.member_abi import MEMBER_FIT_OUTPUT_HELD  # lane fix-round2b: PCA's fit_transform holds its fit's projection
from core.sparse_result import dense_f32_result_take
from core.host_parallel import host_widen_index_i64
from x_decomp.tsvd_native_api import TSVD_FOLD
from core.tsvd_csr_api import (
    TSVD_CSR_FIT, TSVD_CSR_PROJECT, TSVD_CSR_COV, TSVD_CSR_CENTER, TSVD_CSR_MEAN, TSVD_CSR_PROJECTION, TSVD_CSR_NOISE,
)
from core.member_abi import MEMBER_X_CSR, MEMBER_STATE_UNTESTED, MEMBER_X_FINITE, MEMBER_NO_RESIDENT
from x_decomp.pca_exact_impl import pca_check_state
from core.arena_cache_run import (
    arena_scope_store_put, arena_scope_store_hold, arena_cache_unhold, arena_cache_put, arena_cache_free,
    arena_store_take_rows, arena_scope_floor,
)

# lane split-seams-b: PCA's kind and solver words, the CSR bound and the CSR rule (`pca_csr_exact`, `pca_csr_plan`)
# live in core/sparse_member_words.mojo (moved unchanged: the shared sparse door reads them), imported back
from core.sparse_member_words import (
    DECOMP_KIND_PCA, PCA_CSR_COV_AUTO_WORDS, DECOMP_SOLVER_ARPACK, DECOMP_SOLVER_AUTO, pca_arpack_refuse, pca_csr_exact,
    pca_csr_plan,
)
comptime DECOMP_KIND_TSVD = 1
comptime DECOMP_PARAM_COUNT = 11
#: a caller that names no tolerance passes the ten words before it (0: what float32's rounding leaves)
comptime DECOMP_PARAM_LEAST = 10

comptime DECOMP_BLOCK_COMPONENTS = MEMBER_BLOCK_FAMILY
comptime DECOMP_BLOCK_MEAN = MEMBER_BLOCK_FAMILY + 1
comptime DECOMP_BLOCK_VARIANCE = MEMBER_BLOCK_FAMILY + 2
comptime DECOMP_BLOCK_RATIO = MEMBER_BLOCK_FAMILY + 3
comptime DECOMP_BLOCK_SINGULAR = MEMBER_BLOCK_FAMILY + 4

comptime DECOMP_ROUTE_FUSED = 1
comptime DECOMP_ROUTE_TSQR = 2
comptime DECOMP_ROUTE_TSQR_MISSING = 4
comptime DECOMP_ROUTE_RANDOMIZED = 8
#: The TruncatedSVD entry keeps components resident under a lease
#: (TSVD_CAP_RESIDENT): the member's transforms read the lease's device copy,
#: as the door's (bindings/tsvd_native_door.mojo `_resident_lease`).
comptime DECOMP_ROUTE_RESIDENT = 16
#: Lane vdf-scope-neural2 (THE RESIDENT ROUTE): `route.fourth` is the
#: identical GPU base image's resident-fold entry of the kind and
#: `route.fifth` the model-selection fold store's transport entry
#: (core/msel_fold_transport.mojo); the bit core/seq_member_rows.mojo reads.
comptime DECOMP_ROUTE_FOLD = SEQ_ROUTE_STORE
#: The scope cache's family prefix of the fold store.
comptime DECOMP_STORE_PREFIX = "msel_fold"
#: Lane vdf-scope-neural5: `route.third` is the GPU x_decomp image's device
#: pool as a scope transport (x_decomp/member_store.mojo `x_decomp_store_v1`):
#: a randomized TruncatedSVD fit takes its fold's rows there and hands the
#: randomized driver the pool id (`source` = `-(id + 1)`); lane
#: vdf-scope-neural6: a randomized PCA fit the same way (PCA's route has no
#: `third` of its own).
#: Lane vdf-scope-neural6: 2^21, above SEQ_ROUTE_STORE (2^20), since a PCA
#: route's flags are its PCA_CAP_* word and PCA_CAP_HOST is 32.
comptime DECOMP_ROUTE_XD_STORE = 2097152
#: Lane w925: the kind's estimators entry (`route.entry`) reads THE FOLD X WORD (core/fold_x_device.mojo) where it uploads
#: X or the scores, so a fit, a transform and an inverse_transform read a hand-off X where it lies; the capability
#: answer names them only on a route with this bit.
comptime DECOMP_ROUTE_SLOT_X = 4194304
#: The scope cache's family prefix of that store (the XDecomp members' prefix:
#: one cached X per scope serves both).
comptime DECOMP_XD_STORE_PREFIX = "x_decomp"


# PCA_CSR_COV_AUTO_WORDS, DECOMP_SOLVER_AUTO: core/sparse_member_words.mojo (imported above)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct DecompositionMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var keep: Int
    var features: Int
    var fit_rows: Int
    var noise: Float64
    var components: List[Float32]
    var mean: List[Float32]
    var variance: List[Float32]
    var ratio: List[Float32]
    var singular: List[Float32]
    var scalars: List[Float64]
    # TruncatedSVD: the resident lease of this state's components (0 none)
    # and the entry that opened it (the one that closes it).
    var lease: Int
    var lease_entry: EntryRef
    # TruncatedSVD on the fold route (lane vdf-scope-neural5): the lease of
    # the fold entry's resident copy of the components (route.fourth's store,
    # another context than the estimators image's), 0 none.
    var fold_lease: Int
    var fold_lease_entry: EntryRef

    def __init__(out self):
        self.lease = 0
        self.lease_entry = entry_ref_unresolved()
        self.fold_lease = 0
        self.fold_lease_entry = entry_ref_unresolved()
        self.words = List[Float64]()
        self.fitted = False
        self.keep = 0
        self.features = 0
        self.fit_rows = 0
        self.noise = 0.0
        self.components = List[Float32]()
        self.mean = List[Float32]()
        self.variance = List[Float32]()
        self.ratio = List[Float32]()
        self.singular = List[Float32]()
        self.scalars = List[Float64]()

    def kind(self) -> Int:
        return Int(self.words[0])

    def clear(mut self):
        self.fitted = False
        self.keep = 0
        self.features = 0
        self.fit_rows = 0
        self.noise = 0.0
        self.components = List[Float32]()
        self.mean = List[Float32]()
        self.variance = List[Float32]()
        self.ratio = List[Float32]()
        self.singular = List[Float32]()
        self.scalars = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# DecompositionMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state comes back from `release` and its two leases are closed after the unlock, `_release_slot`;
# THE FIRST QUERY's lease race takes the same word through `lock_word()`). V3: the store became
# MemberStoreTable[DecompositionMemberSlot] (generation / live moved from the slot to the store's cell); name and
# version moved together.
comptime _STORE = MemberStore[DecompositionMemberSlot, "MojolearnDecompositionMemberStoreV3", 3, "decomposition", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[DecompositionMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is clear, with
    no lease)."""
    var state = DecompositionMemberSlot()
    state.words = words^
    return _STORE.mint(state^)


def _release_slot(handle: Int) raises:
    """FREE: the state comes back from the store (`release`) and its leases are closed after the store's unlock (the
    close is the kernel store's, never under this store's lock), with its lists. Once per free."""
    var gone = _STORE.release(handle)
    if gone.lease != 0:
        TSVDNativeDriver(gone.lease_entry.call).close(gone.lease)
    if gone.fold_lease != 0:
        TSVDNativeDriver(gone.fold_lease_entry.call).close(gone.fold_lease)


def _drop_lease(slot: _Slot) raises:
    """Close this state's resident lease before its components change (a
    refit, an import): the resident copy is keyed by the components' address
    and size, which a new list may reuse. The fold entry's lease too."""
    if slot[].fold_lease != 0:
        var fold_lease = slot[].fold_lease
        slot[].fold_lease = 0
        var fold_entry = slot[].fold_lease_entry
        slot[].fold_lease_entry = entry_ref_unresolved()
        TSVDNativeDriver(fold_entry.call).close(fold_lease)
    if slot[].lease == 0:
        return
    var lease = slot[].lease
    slot[].lease = 0
    var entry = slot[].lease_entry
    slot[].lease_entry = entry_ref_unresolved()
    TSVDNativeDriver(entry.call).close(lease)


def _lease(slot: _Slot, call: _Call) raises -> Int:
    """The resident lease of this state's components (opened at its first
    transform, as the door opens its lease at the first transform of a fitted
    model), 0 when the entry keeps no resident copy (the per-call route).
    MEMBER_NO_RESIDENT (audit lane AMISC, wave 6): the caller could not freeze
    components_ (not an owning mojolearn Array): 0, the per-call upload, as
    the old door's `tsvd_owner_lease` answered for such storage."""
    if (call[].flags & MEMBER_NO_RESIDENT) != 0:
        return 0
    if slot[].lease != 0 or (call[].route.flags & DECOMP_ROUTE_RESIDENT) == 0:
        return slot[].lease
    var entry = call[].route.entry
    var lease = TSVDNativeDriver(entry.call).open()
    if lease > 0 and not _publish_lease(slot, lease, entry, False):
        # two first transforms of one state (the GIL released): the other's lease is kept, ours closes unread
        TSVDNativeDriver(entry.call).close(lease)
    return slot[].lease


def _publish_lease(slot: _Slot, lease: Int, entry: EntryRef, fold: Bool) raises -> Bool:
    """Keep a lease a query just opened, under the store's lock (audit round 1): the old door opened its lease
    with the GIL held, so two transforms never opened one each; True when this one is kept (none was)."""
    var lock = _STORE.lock_word()  # the store's lock word, as before (core/member_store.mojo)
    var kept = False
    shared_slot_lock(lock)
    try:
        if fold and slot[].fold_lease == 0:
            slot[].fold_lease = lease
            slot[].fold_lease_entry = entry
            kept = True
        elif not fold and slot[].lease == 0:
            slot[].lease = lease
            slot[].lease_entry = entry
            kept = True
    finally:
        shared_slot_unlock(lock)
    return kept


def _fold_lease(slot: _Slot, call: _Call) raises -> Int:
    """The fold entry's resident lease of this state's components (lane vdf-scope-neural5; opened at the first
    fold transform of the fitted state on `route.fourth`, the fold provider, core/tsvd_native_fold.mojo): every
    later fold transform reads the device copy, never an upload per call. A state the member saw on another
    fold entry (a different route) keeps its first lease's entry for the close."""
    if slot[].fold_lease != 0:
        return slot[].fold_lease
    var entry = call[].route.fourth
    var lease = TSVDNativeDriver(entry.call).open()
    if lease > 0 and not _publish_lease(slot, lease, entry, True):
        TSVDNativeDriver(entry.call).close(lease)
    return slot[].fold_lease


def _name(slot: _Slot) -> String:
    return String("PCA") if slot[].kind() == DECOMP_KIND_PCA else String("TruncatedSVD")


from core.member_refusals import member_dense_f32 as _dense


def _whole(call: _Call, estimator: String) raises:
    if call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads every column of X (no column index)")


struct _Rows(Movable):
    """One operation's rows (lane vdf-scope-neural2, THE RESIDENT ROUTE):
    `n` rows; `x` their host address (X itself, or the fold gathered in
    `gathered`) or 0 when `fold` names them in the fold store (`base` the
    whole X's id, `index` the fold's int64 index id this operation frees)."""
    var n: Int
    var x: Int
    var base: Int
    var base_rows: Int
    var index: Int
    var gathered: List[Int32]
    # Lane vdf-scope-neural5: the fold's rows taken in the x_decomp store
    # (`route.third`), freed by `_rows_close`; -1 none.
    var xd_taken: Int
    # Lane typed-core-L5 (wave 4d): the fold is the CALLER's resident fold (a device-home X and row index, a
    # DeviceRows fold the public door admitted): `base` / `index` are its store ids, never freed here.
    var borrowed: Bool

    def __init__(out self, n: Int, x: Int):
        self.n = n
        self.x = x
        self.base = -1
        self.base_rows = 0
        self.index = -1
        self.gathered = List[Int32]()
        self.xd_taken = -1
        self.borrowed = False

    def fold(self) -> PCAFoldStore:
        return PCAFoldStore(self.base, self.base_rows, self.index) if self.index >= 0 else PCAFoldStore()


def _rows_open(call: _Call, device: Bool) raises -> _Rows:
    """The rows of one operation. No row index: X as given. A row index
    (a dense host int32 / int64 vector of rows of the WHOLE X): with
    `device` (the caller's operation has a fold entry form), a fold route,
    the caller's scope and pin, the whole X is found or put ONCE in the
    scope's fold-store cache and the fold's int64 index words are put
    beside it (the fold entry gathers on the device); otherwise the fold's
    rows are gathered on the host in row tasks (`seq_rows_target`), the same
    words in the same order. Call `_rows_close` after the run."""
    var index = call[].row_index
    if call[].x.home == MEMBER_HOME_DEVICE:
        return _rows_device(call)
    if index.rows == 0:
        return _Rows(call[].x.rows, call[].x.data)
    if not ((index.dtype == MEMBER_I32 or index.dtype == MEMBER_I64) and index.cols == 1
            and index.dense_host(index.dtype)):
        raise Error("TypeError: a decomposition member reads its row index as one host int32 or int64 column")
    var n = index.rows
    var rows = _Rows(n, 0)
    var route = call[].route
    if device and seq_rows_route(route) and route.has_fourth and call[].scope >= 0 and call[].pin != 0:
        var base_rows = call[].x.rows
        var put = arena_scope_store_put(call[].scope, route.fifth, String(DECOMP_STORE_PREFIX), call[].x.data,
                                        base_rows * call[].x.cols, call[].pin)
        if put.pinned:
            call[].pin_kept = 1
        var idx = index.data
        var wide = List[Int64]()
        if index.dtype == MEMBER_I32:
            wide = List[Int64](unsafe_uninit_length=n)
            host_widen_index_i64(index.data, Int(wide.unsafe_ptr()), n)
            idx = Int(wide.unsafe_ptr())
        rows.base = put.store_id
        rows.base_rows = base_rows
        rows.index = arena_cache_put(route.fifth, idx, 2 * n)
        _ = len(wide)  # the widened words live past the put
        return rows^
    rows.gathered = seq_rows_target(call, call[].x, call[].x.cols)
    rows.x = Int(rows.gathered.unsafe_ptr())
    return rows^


def _rows_device(call: _Call) raises -> _Rows:
    """Lane typed-core-L5 (wave 4d): the PCA door's DeviceRows fold fit moved here
    (bindings/pca_fit_native_door.mojo, `fold_connection` / `PCAFoldStore(x.store.base_id, x.store.base_rows,
    x.store.index_id)`). `call.x` device-home (`data` the whole X's store id, `rows` its rows, `cols`) and
    `call.row_index` device-home (`data` the fold's int64 index store id, `rows` the fold's rows), both already
    resident in the store the fold entry (`route.fourth`) reads: no put, no gather, no upload; nothing is freed
    at `_rows_close` (the caller's fold owns both ids)."""
    var index = call[].row_index
    var route = call[].route
    if (index.home != MEMBER_HOME_DEVICE or index.rows <= 0 or index.dtype != MEMBER_I64 or call[].x.offset != 0
            or not (seq_rows_route(route) and route.has_fourth)):
        raise Error("TypeError: a decomposition member reads a device-home X only as a resident fold: a "
                    + "device-home int64 row index on a route with the fold entry")
    var rows = _Rows(index.rows, 0)
    rows.base = call[].x.data
    rows.base_rows = call[].x.rows
    rows.index = index.data
    rows.borrowed = True
    return rows^


def _rows_open_xd(call: _Call) raises -> _Rows:
    """The rows of a randomized TruncatedSVD fit (lane vdf-scope-neural5) or randomized PCA fit (lane
    vdf-scope-neural6, the same store and word; core/pca_native_device.mojo): on a route holding the x_decomp store
    (`route.third`, DECOMP_ROUTE_XD_STORE) with the caller's scope and pin, the whole X is found or put ONCE in
    the scope's x_decomp cache (prefix "x_decomp", the XDecomp members' cache of the same X) and a row index's
    rows are taken there on the device (one gather); `x` is then `-(id + 1)` of that pool id, read in place by
    the randomized driver. Otherwise `_rows_open(call, False)` (X itself, or the fold gathered on the host)."""
    var route = call[].route
    if call[].x.data < 0:
        # a hand-off X (lane w925): its words into a pool id the randomized driver reads in place, freed by `_rows_close`
        var handed = _Rows(call[].x.rows, 0)
        handed.xd_taken = xp_transport_call(route.third, XP_DEV_ADOPT, List[Int](),
                                            [fold_x_slot(call[].x.data), call[].x.rows * call[].x.cols])
        handed.x = fold_x_word(handed.xd_taken)
        return handed^
    if (route.flags & DECOMP_ROUTE_XD_STORE) == 0 or not route.has_third or call[].scope < 0 or call[].pin == 0:
        return _rows_open(call, False)
    var index = call[].row_index
    var base_rows = call[].x.rows
    var d = call[].x.cols
    if index.rows == 0:
        var plain = _Rows(base_rows, call[].x.data)
        if base_rows * d < arena_scope_floor(call[].scope):
            return plain^
        var whole = arena_scope_store_put(call[].scope, route.third, String(DECOMP_XD_STORE_PREFIX),
                                          call[].x.data, base_rows * d, call[].pin)
        if whole.pinned:
            call[].pin_kept = 1
        plain.x = -(whole.store_id + 1)
        return plain^
    if not ((index.dtype == MEMBER_I32 or index.dtype == MEMBER_I64) and index.cols == 1
            and index.dense_host(index.dtype)):
        raise Error("TypeError: a decomposition member reads its row index as one host int32 or int64 column")
    var n = index.rows
    var rows = _Rows(n, 0)
    # HELD (lane gd-device-store): the cached whole X is not freed under the gather.
    var held = arena_scope_store_hold(call[].scope, route.third, String(DECOMP_XD_STORE_PREFIX), call[].x.data,
                                      base_rows * d, call[].pin)
    if held.pinned:
        call[].pin_kept = 1
    var idx = index.data
    var wide = List[Int64]()
    if index.dtype == MEMBER_I32:
        wide = List[Int64](unsafe_uninit_length=n)
        host_widen_index_i64(index.data, Int(wide.unsafe_ptr()), n)
        idx = Int(wide.unsafe_ptr())
    var failure = String("")
    var taken = -1
    try:
        taken = arena_store_take_rows(route.third, held.store_id, d, idx, n)
    except error:
        failure = String(error)
    _ = len(wide)  # the widened words live past the take
    try:
        arena_cache_unhold(held)
    except unhold_error:
        if failure.byte_length() == 0:
            failure = String(unhold_error)
    if failure.byte_length() > 0:
        if taken >= 0:
            arena_cache_free(route.third, taken)
        raise Error(failure)
    rows.xd_taken = taken
    rows.x = -(rows.xd_taken + 1)
    return rows^


def _rows_close(call: _Call, mut rows: _Rows) raises:
    """Free the fold's index slot an operation put (its run is done), and the rows it took in the x_decomp
    store."""
    if rows.xd_taken >= 0:
        var xd = rows.xd_taken
        rows.xd_taken = -1
        arena_cache_free(call[].route.third, xd)
    if rows.index >= 0 and not rows.borrowed:
        var taken = rows.index
        rows.index = -1
        arena_cache_free(call[].route.fifth, taken)


def _rows_host(call: _Call, mut rows: _Rows) raises -> Int:
    """The host address of the rows (a fold put in the store is gathered
    on the host instead: the operation has no fold entry form)."""
    if rows.x != 0 or rows.n == 0:
        return rows.x
    rows.gathered = seq_rows_target(call, call[].x, call[].x.cols)
    rows.x = Int(rows.gathered.unsafe_ptr())
    return rows.x


def _fit_checks(call: _Call, estimator: String) raises:
    _whole(call, estimator)
    if call[].x.home != MEMBER_HOME_DEVICE:  # a device-home X is a resident fold (`_rows_device`)
        _dense(call[].x, "X", estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)


# `pca_csr_exact`, `pca_csr_plan`: core/sparse_member_words.mojo (lane split-seams-b, moved unchanged), imported back


def _csr_block(call: _Call, center: Bool, mean: Int, projection: Int, noise: Int) -> Int:
    """The caller's CSR request block (MEMBER_X_CSR) with the route's words set, as `DecompCsr.request_block`."""
    var block = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
    block[unsafe_offset=TSVD_CSR_CENTER] = 1 if center else 0
    block[unsafe_offset=TSVD_CSR_MEAN] = mean
    block[unsafe_offset=TSVD_CSR_PROJECTION] = projection
    block[unsafe_offset=TSVD_CSR_NOISE] = noise
    return call[].x.data


def _csr_route(call: _Call, estimator: String) raises:
    if not call[].route.has_second:
        raise Error("TypeError: a " + estimator + " member reads a CSR X only on a route with the CSR entry")
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads a CSR X whole (no row or column index)")


def _fit_pca_csr(slot: _Slot, call: _Call) raises:
    """THE CSR FIT (bindings/pca_csr_fit_door.mojo `pca_csr_fit` / `_pca_csr_publish` and
    bindings/decomp_csr_door.mojo `decomp_csr_fit`, moved here by lane typed-core-L5 wave 4d): the CSR never
    densified, on the decomposition image's TruncatedSVD CSR entry (`route.second`); the same request, words
    and order."""
    var estimator = String("PCA")
    _csr_route(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var rows = call[].x.rows
    var cols = call[].x.cols
    var solver = Int(slot[].words[4])
    var count = pca_csr_plan(solver, slot[].words[5] != 0.0, Int(slot[].words[2]), Int(slot[].words[1]), rows, cols)
    if count == 0:
        raise Error("TypeError: this PCA fit takes a dense X (pca_csr_plan answered 0: the caller densifies)")
    var exact = pca_csr_exact(solver, cols)
    var projection = 0
    # MEMBER_FIT_OUTPUT_HELD (lane fix-round2b): fit_transform asked with no dst writes the projection into words this
    # fit owns and hands them to the caller's result list (`_held_projection`), as with a dst: one fit, no transform
    var hold = _holds_fit_output(call)
    var held_words = List[UInt8]()
    if hold:
        held_words = List[UInt8](unsafe_uninit_length=rows * count * 4)  # every word written by the fit's projection
        projection = Int(held_words.unsafe_ptr())
    elif call[].fit_output == MEMBER_OP_TRANSFORM:
        _dense(call[].dst, "the projection buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != count:
            raise Error("ValueError: the projection buffer holds n_components values per row of X")
        projection = call[].dst.data
    slot[].clear()
    slot[].components = List[Float32](length=count * cols, fill=0.0)
    slot[].mean = List[Float32](length=cols, fill=0.0)
    slot[].variance = List[Float32](length=count, fill=0.0)
    slot[].ratio = List[Float32](length=count, fill=0.0)
    slot[].singular = List[Float32](length=count, fill=0.0)
    var noise = List[Float64](length=1, fill=0.0)
    var sketch = _Sketch(slot)
    var block = _csr_block(call, True, Int(slot[].mean.unsafe_ptr()), projection, Int(noise.unsafe_ptr()))
    var request = TSVDFitRequest(block, Int(slot[].components.unsafe_ptr()), Int(slot[].singular.unsafe_ptr()),
        Int(slot[].variance.unsafe_ptr()), Int(slot[].ratio.unsafe_ptr()), rows, cols, count,
        0 if exact else sketch.oversamples, 0 if exact else sketch.iterations, False if exact else sketch.auto,
        0 if exact else Int(slot[].words[8]), True, TSVD_CSR_COV if exact else TSVD_CSR_FIT, PCAFoldStore(),
        sketch.normalizer)
    var result = TSVDNativeDriver(call[].route.second.call).fit(request)
    # audit-9: the densified fit this route replaces refused a non-finite sparse X in admit_x's plain words
    if result.finite != 0:
        raise Error("Input X contains NaN or infinity")
    slot[].keep = count
    slot[].features = cols
    slot[].fit_rows = rows
    slot[].noise = noise[0]
    slot[].scalars = [noise[0], Float64(count), Float64(cols), Float64(rows)]
    slot[].fitted = True
    if hold:
        _held_projection(call, held_words^, rows, count, count)


struct _Sketch(Copyable, Movable):
    """A fit request's words of the randomized solver, or of 'arpack' in their places (x_decomp/descriptor_schema.mojo
    RSVD_LANCZOS: no oversamples, the tolerance's float32 bits for the iterations)."""
    var oversamples: Int
    var iterations: Int
    var auto: Bool
    var normalizer: Int

    def __init__(out self, slot: _Slot, literal: Bool = False):
        """`literal`: a negative iteration count is the count, not 'auto'."""
        if Int(slot[].words[4]) == DECOMP_SOLVER_ARPACK:
            self.oversamples = 0
            self.iterations = Int(bitcast[DType.uint32](Float32(slot[].words[10])))
            self.auto = False
            self.normalizer = RSVD_LANCZOS
            return
        var given = Int(slot[].words[7])
        self.oversamples = Int(slot[].words[6])
        self.iterations = given if literal else max(given, 0)
        self.auto = not literal and given < 0
        self.normalizer = Int(slot[].words[9])


def _f32p(words: List[Float32]) -> MutPointer[Float32, MutUntrackedOrigin]:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))


def _query_pca_csr(slot: _Slot, call: _Call) raises:
    """THE CSR TRANSFORM of an unwhitened PCA (bindings/pca_query_native_unpack.mojo `_pca_csr_query` and
    bindings/decomp_csr_door.mojo `decomp_csr_project`, moved here): X W^T - 1 (mean W^T), never densified."""
    var estimator = String("PCA")
    _csr_route(call, estimator)
    if slot[].words[5] != 0.0:
        raise Error("TypeError: a whitened PCA member transforms a dense X (the caller densifies)")
    _dense(call[].dst, "the output buffer", estimator)
    var rows = call[].x.rows
    if call[].x.cols != slot[].features:
        raise Error("X has " + String(call[].x.cols) + " features, but " + estimator + " is expecting "
                    + String(slot[].features) + " features as input.")
    if call[].dst.rows != rows or call[].dst.cols != slot[].keep:
        raise Error("ValueError: the output buffer holds " + String(slot[].keep) + " values per row of X")
    var block = _csr_block(call, False, Int(slot[].mean.unsafe_ptr()), call[].dst.data, 0)
    var request = TSVDFitRequest(block, Int(slot[].components.unsafe_ptr()), 0, 0, 0, rows, call[].x.cols,
        slot[].keep, 0, 0, False, 0, True, TSVD_CSR_PROJECT, PCAFoldStore())
    var result = TSVDNativeDriver(call[].route.second.call).fit(request)
    if result.finite != 0:
        raise Error("Input X contains NaN or infinity")


def _fit_pca(slot: _Slot, call: _Call) raises:
    var estimator = String("PCA")
    if (call[].flags & MEMBER_X_CSR) != 0:
        _fit_pca_csr(slot, call)
        return
    _fit_checks(call, estimator)
    var route = call[].route
    var rows = call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows
    var cols = call[].x.cols
    var keep_mode = Int(slot[].words[2])
    var solver = Int(slot[].words[4])
    var arpack = solver == DECOMP_SOLVER_ARPACK
    var randomized = solver == 2 or arpack  # (one driver, two bases: `_Sketch`)
    var dense = solver == 1 and cols >= 2
    if rows < 2 or (randomized and cols < 2):
        raise Error(pca_too_small(rows, cols))
    if randomized and call[].x.home == MEMBER_HOME_DEVICE:
        # the door connects the DeviceRows fold for an exact fit only (its `solver != "randomized"`)
        raise Error("TypeError: a PCA member fits a resident fold with an exact solver only")
    if dense and rows < cols and route.mode != 1:
        raise Error("NotImplementedError: mojolearn PCA: svd_solver='full' needs at least as many samples as "
                    + "features and got " + String(rows) + " x " + String(cols) + ". The dense route is an R-SVD, "
                    + "which needs a tall matrix; pass svd_solver='covariance_eigh', which handles this shape")
    var count = min(rows, cols)
    var fraction = Float64(0)
    if arpack:
        # n_components None is one less than the smaller side, as in scikit-learn
        count = Int(slot[].words[1]) if keep_mode == 0 and slot[].words[1] >= 0.0 else count - 1
        pca_arpack_refuse(keep_mode, slot[].words[3], count, rows, cols)
    elif keep_mode == 2:
        if rows < cols:
            raise Error("n_components='mle' is only supported if n_samples >= n_features")
    elif keep_mode == 1:
        fraction = slot[].words[3]
    else:
        if slot[].words[1] >= 0.0:
            count = Int(slot[].words[1])
        if count < 1 or count > cols:
            raise Error("mojolearn n_components must be in [1, " + String(cols) + "], got " + String(count))
    if dense and count > min(rows, cols):
        raise Error("full SVD n_components cannot exceed min(n_samples, n_features)")
    if randomized and count >= min(rows, cols):
        raise Error("svd_solver='randomized' needs n_components < min(n_samples, n_features)")
    var projection = 0
    # MEMBER_FIT_OUTPUT_HELD (lane fix-round2b; was: the C root fitted with no output, then ran a transform of the
    # training rows, a second upload and product scikit-learn does not make): fit_transform asked with no dst (its
    # width is the fit's: n_components None, a fraction, 'mle') projects into words this fit owns, rows x `count`
    # (min(rows, cols) for a fraction or 'mle'), and hands the packed rows x n_components_ prefix to the caller's
    # result list after the fit (`_held_projection`), exactly as a dst of that size would be written
    var hold = _holds_fit_output(call)
    var held_words = List[UInt8]()
    if hold:
        held_words = List[UInt8](unsafe_uninit_length=rows * count * 4)  # the fit writes the rows x keep prefix
        projection = Int(held_words.unsafe_ptr())
    elif call[].fit_output == MEMBER_OP_TRANSFORM:
        # A fraction or 'mle': `count` is min(rows, cols) here and the solver packs the kept columns at the
        # buffer's start (the public door's packed-prefix crop reads them).
        _dense(call[].dst, "the projection buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != count:
            raise Error("ValueError: the projection buffer holds n_components values per row of X")
        projection = call[].dst.data
    slot[].clear()
    slot[].components = List[Float32](length=count * cols, fill=0.0)
    slot[].mean = List[Float32](length=cols, fill=0.0)
    slot[].variance = List[Float32](length=count, fill=0.0)
    slot[].ratio = List[Float32](length=count, fill=0.0)
    slot[].singular = List[Float32](length=count, fill=0.0)
    var sketch = _Sketch(slot)
    # THE RESIDENT ROUTE: an exact fit reads a fold of the scope's resident X
    # through the fold entry (the door's DeviceRows fold route,
    # bindings/pca_fit_native_door.mojo), with fit_transform's projection
    # (unwhitened or whitened) over the same gathered rows (lane
    # vdf-scope-neural4); a randomized fit takes the fold's rows in the GPU
    # x_decomp store and the driver reads that pool id in place, projecting
    # it once on the PCA context (lane vdf-scope-neural6, `_rows_open_xd`;
    # host rows without that store, scope or pin).
    var held = _rows_open_xd(call) if randomized else _rows_open(call, True)
    # MEMBER_X_FINITE: the caller's admission found X finite (the public door's `not x.finite` word).
    var test_finite = (call[].flags & MEMBER_X_FINITE) == 0
    var fitted: PCAFitResult
    try:
        var request = PCAFitRequest(held.x, Int(slot[].components.unsafe_ptr()), Int(slot[].mean.unsafe_ptr()),
            Int(slot[].variance.unsafe_ptr()), Int(slot[].ratio.unsafe_ptr()), Int(slot[].singular.unsafe_ptr()),
            projection, rows, cols, count, dense, keep_mode, slot[].words[5] != 0.0, randomized,
            sketch.oversamples, sketch.iterations, sketch.auto, Int(slot[].words[8]), test_finite, fraction,
            held.fold(), sketch.normalizer)
        if held.index >= 0:
            fitted = PCANativeDriver(route.fourth.call).fit(request)
            door_rows_refuse(fitted.finite, fitted.in_range, estimator, held.base_rows)
        else:
            fitted = _pca_fit(PCANativeDriver(route.entry.call), request, randomized)
            if test_finite:
                admitted_finite_refuse(fitted.finite, estimator)
    finally:
        _rows_close(call, held)
    _ = held^  # the gathered words live past the fit
    var keep = fitted.keep
    if keep != count:
        # A fraction or 'mle' kept the first `keep` of `count` components: the blocks are cut IN PLACE (same
        # buffers, no allocation, no copy). The former `slot[].components = _prefix(slot[].components, n)` passed
        # the field it assigned as the copy's `mut` source through this untracked slot pointer; the built image's
        # kept blocks held the fit's words except their first 8 bytes, an allocator free-list link (components_
        # [0, 0..1], AUDIT-T2OWNERS finding PCA): the copy read the old buffer after its free (lane TFIX3-B).
        slot[].components.shrink(keep * cols)
        slot[].variance.shrink(keep)
        slot[].ratio.shrink(keep)
        slot[].singular.shrink(keep)
    slot[].keep = keep
    slot[].features = cols
    slot[].fit_rows = rows
    slot[].noise = fitted.noise
    slot[].scalars = [fitted.noise, Float64(keep), Float64(cols), Float64(rows)]
    slot[].fitted = True
    if hold:
        _held_projection(call, held_words^, rows, count, keep)


def _holds_fit_output(call: _Call) -> Bool:
    """A PCA fit_transform asked with no dst and a result list (MEMBER_FIT_OUTPUT_HELD, the C root's
    `_fit_output_after_fit`): the fit holds its own projection. Once per fit."""
    return call[].fit_output == MEMBER_OP_TRANSFORM and not call[].dst.given() and call[].result_sink != 0


def _held_projection(call: _Call, var words: List[UInt8], rows: Int, count: Int, keep: Int) raises:
    """Hand the projection a held fit wrote (rows x `keep` float32, packed at the start of its rows x `count` words)
    to the caller's result list as the one fit-output field: the bytes are moved, never copied (the tail a fraction
    or 'mle' dropped is cut in place). Once per such fit."""
    if keep != count:
        words.shrink(rows * keep * 4)
    dense_f32_result_take(call[].result_sink, rows, keep, words^)


def _pca_fit(driver: PCANativeDriver, request: PCAFitRequest, randomized: Bool) raises -> PCAFitResult:
    # The randomized arm's refusals take the PCA prefix, as the door's do.
    if not randomized:
        return driver.fit(request)
    try:
        return driver.fit(request)
    except error:
        var failure = pca_refusal(error^)
        raise failure^


def _sketched(slot: _Slot) -> Bool:
    """TruncatedSVD's algorithm is one of the randomized drivers' two: 'randomized' or 'arpack' (`_Sketch`)."""
    var solver = Int(slot[].words[4])
    return solver == 2 or solver == DECOMP_SOLVER_ARPACK


def _tsvd_arpack_refuse(slot: _Slot, count: Int, rows: Int, cols: Int) raises:
    """scipy's svds, which scikit-learn's algorithm='arpack' calls, finds fewer triplets than the smaller side has."""
    if Int(slot[].words[4]) == DECOMP_SOLVER_ARPACK and count >= min(rows, cols):
        raise Error("ValueError: `k` must be an integer satisfying `0 < k < min(A.shape)`.")


def _fit_tsvd_csr(slot: _Slot, call: _Call) raises:
    """THE CSR FIT of TruncatedSVD (bindings/tsvd_native_door.mojo `_csr_fit` and bindings/decomp_csr_door.mojo
    `decomp_csr_fit`, moved here by lane typed-core-L5 wave 4f): algorithm='randomized' on the caller's CSR,
    never densified, the uncentred randomized solver of the decomposition image's TSVD entry (`route.second`,
    the door's `route.extra` connection); the same request, words and order. The caller keeps the door's
    decisions: the route (`tsvd_csr_fit_route` and `decomp_csr_capable`) and the rows-ascending test (a row
    storing a column twice or out of order is densified by the caller, never sent here). With fit_output
    TRANSFORM the solver writes the projection X components_^T into `dst` itself (no second pass)."""
    var estimator = String("TruncatedSVD")
    _csr_route(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    if not _sketched(slot):
        raise Error("TypeError: a TruncatedSVD member fits a CSR X with algorithm='randomized' or 'arpack' only "
                    + "(the caller densifies)")
    var rows = call[].x.rows
    var cols = call[].x.cols
    if rows < 2 or cols < 2:
        raise Error(tsvd_too_small(rows, cols))
    var given = not (slot[].words[1] < 0.0)
    var nc = tsvd_component_count(given, Int(slot[].words[1]) if given else 0, rows, cols)  # RUN, as the door
    _tsvd_arpack_refuse(slot, nc, rows, cols)
    var projection = 0
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _dense(call[].dst, "the projection buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != nc:
            raise Error("ValueError: the projection buffer holds n_components values per row of X")
        projection = call[].dst.data
    _drop_lease(slot)
    slot[].clear()
    slot[].components = List[Float32](length=nc * cols, fill=0.0)
    slot[].variance = List[Float32](length=nc, fill=0.0)
    slot[].ratio = List[Float32](length=nc, fill=0.0)
    slot[].singular = List[Float32](length=nc, fill=0.0)
    var noise = List[Float64](length=1, fill=0.0)
    # word [3] = 1: n_iter as given (the public door's count, a negative one included); 0: < 0 is 'auto'
    var sketch = _Sketch(slot, slot[].words[3] != 0.0)
    # the door's request_block(center=False, mean=0, projection, noise)
    var block = _csr_block(call, False, 0, projection, Int(noise.unsafe_ptr()))
    var request = TSVDFitRequest(block, Int(slot[].components.unsafe_ptr()), Int(slot[].singular.unsafe_ptr()),
        Int(slot[].variance.unsafe_ptr()), Int(slot[].ratio.unsafe_ptr()), rows, cols, nc,
        sketch.oversamples, sketch.iterations, sketch.auto,
        Int(slot[].words[8]), True, TSVD_CSR_FIT, PCAFoldStore(), sketch.normalizer)
    var result = TSVDNativeDriver(call[].route.second.call).fit(request)
    # audit-9: the densified fit this route replaces refused a non-finite sparse X in admit_x's plain words
    if result.finite != 0:
        raise Error("Input X contains NaN or infinity")
    _ = noise^  # the solver wrote the noise word through the block
    slot[].keep = nc
    slot[].features = cols
    slot[].fit_rows = rows
    slot[].scalars = [Float64(nc), Float64(cols)]
    slot[].fitted = True


def _query_tsvd_csr(slot: _Slot, call: _Call) raises:
    """THE CSR TRANSFORM of TruncatedSVD (bindings/tsvd_native_door.mojo `_csr_transform` and
    bindings/decomp_csr_door.mojo `decomp_csr_project`, moved here): X components_^T on `route.second`, never
    densified; the door's feature-count words."""
    var estimator = String("TruncatedSVD")
    _csr_route(call, estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var rows = call[].x.rows
    tsvd_check_features(slot[].features, call[].x.cols)  # RUN, the door's words
    if call[].dst.rows != rows or call[].dst.cols != slot[].keep:
        raise Error("ValueError: the output buffer holds " + String(slot[].keep) + " values per row of X")
    var block = _csr_block(call, False, 0, call[].dst.data, 0)
    var request = TSVDFitRequest(block, Int(slot[].components.unsafe_ptr()), 0, 0, 0, rows, call[].x.cols,
        slot[].keep, 0, 0, False, 0, True, TSVD_CSR_PROJECT, PCAFoldStore())
    var result = TSVDNativeDriver(call[].route.second.call).fit(request)
    if result.finite != 0:
        raise Error("Input X contains NaN or infinity")


def _fit_tsvd(slot: _Slot, call: _Call) raises:
    var estimator = String("TruncatedSVD")
    if (call[].flags & MEMBER_X_CSR) != 0:
        _fit_tsvd_csr(slot, call)
        return
    _fit_checks(call, estimator)
    var route = call[].route
    var rows = call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows
    var cols = call[].x.cols
    if rows < 2 or cols < 2:
        raise Error(tsvd_too_small(rows, cols))
    var given = not (slot[].words[1] < 0.0)
    var nc = tsvd_component_count(given, Int(slot[].words[1]) if given else 0, rows, cols)  # RUN, as the door
    _tsvd_arpack_refuse(slot, nc, rows, cols)
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _dense(call[].dst, "the projection buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != nc:
            raise Error("ValueError: the projection buffer holds n_components values per row of X")
    _drop_lease(slot)
    slot[].clear()
    slot[].components = List[Float32](length=nc * cols, fill=0.0)
    slot[].variance = List[Float32](length=nc, fill=0.0)
    slot[].ratio = List[Float32](length=nc, fill=0.0)
    slot[].singular = List[Float32](length=nc, fill=0.0)
    # THE RESIDENT ROUTE: a non-randomized fit reads a fold of the scope's
    # resident X through the fold entry (the door's DeviceRows fold route,
    # bindings/tsvd_native_door.mojo TSVD_FOLD); every other fit host rows.
    var randomized = _sketched(slot)
    # THE TSQR FIT HAS NO FOLD FORM (audit lane w76a-route-sweep, 2026-12-14): the fold entry fits the Gram
    # (decomposition/pca_fold.mojo `tsvd_fit_fold`), so an exact fit that host rows would send to the TSQR route
    # (a `fast` build's TSVD_QFIX quality fix, x_decomp/qfix.mojo; `tsvd_tsqr_route`, `_fit_tsvd_rows`) keeps its
    # host rows and the TSQR fit, as on the host column: a scope must not trade the quality fix away. An identical
    # build never asks for TSQR (TSVD_QFIX is `fast` only), so every identical fold still gathers on the device.
    # OWED: a TSQR fold form (the fold's rows into the TSQR's own upload). One compare per fit.
    var tsqr = tsvd_tsqr_route(route.has_second and (route.flags & (DECOMP_ROUTE_TSQR | DECOMP_ROUTE_TSQR_MISSING)) != 0,
        rows, cols, nc)
    var held = _rows_open_xd(call) if randomized else _rows_open(call, not tsqr)
    try:
        _fit_tsvd_rows(slot, call, held, rows, cols, nc)
    finally:
        _rows_close(call, held)
    _ = held^  # the gathered words live past the fit
    slot[].keep = nc
    slot[].features = cols
    slot[].fit_rows = rows
    slot[].scalars = [Float64(nc), Float64(cols)]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        # the fit's projection of the X it just tested (or the caller found finite): not tested again, as the
        # door's `_project(..., test=False)` (wave 4f; values unchanged, one redundant test fewer)
        call[].flags |= MEMBER_X_FINITE
        _query(slot, call, False)


def _fit_tsvd_rows(slot: _Slot, call: _Call, mut held: _Rows, rows: Int, cols: Int, nc: Int) raises:
    var estimator = String("TruncatedSVD")
    var route = call[].route
    # MEMBER_X_FINITE (lane typed-core-L5 wave 4f): the caller's admission found X finite, so the entries do not
    # test it again (the public door's `test = not admitted.finite` word); 0: tested, as before.
    var test = (call[].flags & MEMBER_X_FINITE) == 0
    var request = TSVDFitRequest(held.x, Int(slot[].components.unsafe_ptr()),
        Int(slot[].singular.unsafe_ptr()), Int(slot[].variance.unsafe_ptr()), Int(slot[].ratio.unsafe_ptr()),
        rows, cols, nc, 0, 0, False, 0, test, TSVD_GRAM, held.fold())
    if held.index >= 0:
        request.route = TSVD_FOLD
        var words = TSVDNativeDriver(route.fourth.call).fit(request)
        door_rows_refuse(words.finite, words.in_range, estimator, held.base_rows)
        return
    var flags = route.flags
    if _sketched(slot):
        tsvd_randomized_refuse(route.has_second and (flags & DECOMP_ROUTE_RANDOMIZED) != 0)  # RUN, as the door
        # word [3] = 1: n_iter as given (the public door's count, a negative one included); 0: < 0 is 'auto'
        var sketch = _Sketch(slot, slot[].words[3] != 0.0)
        request.oversamples = sketch.oversamples
        request.iterations = sketch.iterations
        request.auto_iterations = sketch.auto
        request.seed = Int(slot[].words[8])
        request.normalizer = sketch.normalizer
        request.route = TSVD_RANDOMIZED
        var result = TSVDNativeDriver(route.second.call).fit(request)
        if test:
            admitted_finite_refuse(result.finite, estimator)
    else:
        # RUN, as the door's `_tsqr_connection` (cols >= 2 and nc >= 1 hold here: refused above)
        var tsqr = tsvd_tsqr_route(route.has_second and (flags & (DECOMP_ROUTE_TSQR | DECOMP_ROUTE_TSQR_MISSING)) != 0,
            rows, cols, nc)
        var driver = TSVDNativeDriver(route.entry.call)
        var explained = True
        if tsqr:
            tsvd_tsqr_refuse((flags & DECOMP_ROUTE_TSQR) != 0)  # RUN
            request.route = TSVD_TSQR
            if held.x < 0:
                # a hand-off X (lane w925): the TSQR provider reads host words only (`fast` builds only: an identical build
                # never takes this route), so the words come home once for the fit's two entries
                held.gathered = List[Int32](unsafe_uninit_length=rows * cols)
                var home = MemberHandoff()
                home.store = xp_store_ref(route.mode, route.vendor)
                home.slot = fold_x_slot(held.x)
                home.rows = rows
                home.cols = cols
                request.source = Int(held.gathered.unsafe_ptr())
                member_handoff_read(home, request.source)
            var result = TSVDNativeDriver(route.second.call).fit(request)
            if test:
                admitted_finite_refuse(result.finite, estimator)
        else:
            request.route = tsvd_exact_route((flags & DECOMP_ROUTE_FUSED) != 0)  # RUN
            var fused = request.route == TSVD_FUSED
            var result = driver.fit(request)
            if test:
                admitted_finite_refuse(result.finite, estimator)
            explained = not fused
        if explained:
            request.route = TSVD_EXPLAINED
            request.test_finite = False
            _ = driver.fit(request)


def _query(slot: _Slot, call: _Call, inverse: Bool) raises:
    """transform (X -> rows x n_components_) or inverse_transform (rows x
    n_components_ -> rows x n_features_in_) through the route's entry."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_X_CSR) != 0:
        if inverse:
            raise Error("TypeError: a " + estimator + " member reads a CSR X in a transform only")
        if slot[].kind() == DECOMP_KIND_PCA:
            _query_pca_csr(slot, call)
        else:
            _query_tsvd_csr(slot, call)
        return
    _whole(call, estimator)
    if call[].x.home != MEMBER_HOME_DEVICE:  # a device-home X is a resident fold (`_rows_device`)
        _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var rows = call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows
    var width_in = slot[].keep if inverse else slot[].features
    var width_out = slot[].features if inverse else slot[].keep
    if call[].x.cols != width_in:
        if inverse:
            raise Error("mojolearn " + estimator + " component count differs from fit")
        raise Error("X has " + String(call[].x.cols) + " features, but " + estimator + " is expecting "
                    + String(slot[].features) + " features as input.")
    if call[].dst.rows != rows or call[].dst.cols != width_out:
        raise Error("ValueError: the output buffer holds " + String(width_out) + " values per row of X")
    # THE RESIDENT ROUTE: a transform (PCA unwhitened or whitened, TruncatedSVD;
    # lane vdf-scope-neural4 added the last two) and an inverse_transform (PCA
    # unwhitened, TruncatedSVD; lane vdf-scope-neural5: the fold's rows are
    # scores) read a fold of the scope's resident rows through the fold entry;
    # lane vdf-scope-neural6: the whitened PCA inverse as well
    # (decomposition/pca_fold.mojo `pca_whiten_inverse_transform_fold`).
    var held = _rows_open(call, True)
    try:
        _query_rows(slot, call, held, inverse, rows)
    finally:
        _rows_close(call, held)
    _ = held^  # the gathered words live past the query


def _query_rows(slot: _Slot, call: _Call, mut held: _Rows, inverse: Bool, rows: Int) raises:
    var estimator = _name(slot)
    if held.index >= 0:
        if slot[].kind() != DECOMP_KIND_PCA:
            # TruncatedSVD.transform on the fold (core/tsvd_native_fold.mojo): the finite word, 2 for a row
            # index out of range.
            var fold_lease = _fold_lease(slot, call)
            var tsvd_request = TSVDQueryRequest(0, Int(slot[].components.unsafe_ptr()), call[].dst.data,
                rows, slot[].features, slot[].keep, inverse, not inverse, fold_lease > 0, fold_lease)
            tsvd_request.fold = held.fold()
            var status = TSVDNativeDriver(call[].route.fourth.call).query(tsvd_request)
            door_rows_refuse(0 if status == 2 else status, 1 if status == 2 else 0, estimator, held.base_rows)
            return
        var fold_whiten = slot[].words[5] != 0.0
        var fold_request = PCAQueryRequest(0, Int(slot[].mean.unsafe_ptr()), Int(slot[].components.unsafe_ptr()), 0,
            call[].dst.data, rows, slot[].features, slot[].keep, slot[].fit_rows, inverse, fold_whiten, held.fold())
        if fold_whiten:
            fold_request.singular = Int(slot[].singular.unsafe_ptr())
        var words = _pca_fold_query(PCANativeDriver(call[].route.fourth.call), fold_request, fold_whiten)
        door_rows_refuse(words.finite, words.in_range, estimator, held.base_rows)
        return
    var x_at = _rows_host(call, held)
    if slot[].kind() == DECOMP_KIND_PCA:
        var whiten = slot[].words[5] != 0.0
        var request = PCAQueryRequest(x_at, Int(slot[].mean.unsafe_ptr()),
            Int(slot[].components.unsafe_ptr()), 0, call[].dst.data, rows, slot[].features, slot[].keep,
            slot[].fit_rows, inverse, whiten, PCAFoldStore())
        var driver = PCANativeDriver(call[].route.entry.call)
        var retest = whiten and (call[].flags & MEMBER_STATE_UNTESTED) != 0
        if retest:
            # The public door's per-call scan (providers/python/pca_input_pyapi_unpack.mojo pca_state_snapshot):
            # the state's blocks are the public arrays (views), so a value written in place is still refused.
            pca_check_state(_f32p(slot[].components), len(slot[].components), "components_", True, False)
            pca_check_state(_f32p(slot[].mean), len(slot[].mean), "mean_", True, False)
            # The public door's whiten capability refusal, in its old place (after the components_ / mean_ scans,
            # before the fit-rows refusal; the deleted x_decomp/pca_descriptor_boundary_run.mojo (at 7389456f98^)
            # pca_whiten_capability, same
            # words): route.flags is the connection's PCA_CAP_* word, one word test, no table read.
            if (call[].route.flags & PCA_CAP_WHITEN) == 0:
                raise Error("NotImplementedError: PCA whiten=True requires the compiled whitened transform pair")
        if whiten:
            if slot[].fit_rows < 2:
                raise Error("PCA whitening requires fit rows >=2")
            if retest:
                pca_check_state(_f32p(slot[].singular), len(slot[].singular), "singular_values_", True, True)
                pca_check_state(_f32p(slot[].variance), len(slot[].variance), "explained_variance_", True, True)
            request.singular = Int(slot[].singular.unsafe_ptr())
            try:
                _ = driver.query(request)
            except error:
                var failure = pca_refusal(error^)
                raise failure^
        elif inverse:
            _ = driver.query(request)
        else:
            var status = driver.query(request)
            admitted_finite_refuse(status.finite, estimator)
    else:
        # The door's resident route: components_ read from the lease's device
        # copy (uploaded once per fitted state), never uploaded per call.
        # MEMBER_X_FINITE: the caller found X finite (the door's `not admitted.finite`), no second test.
        var test = not inverse and (call[].flags & MEMBER_X_FINITE) == 0
        var lease = _lease(slot, call)
        var request = TSVDQueryRequest(x_at, Int(slot[].components.unsafe_ptr()), call[].dst.data,
            rows, slot[].features, slot[].keep, inverse, test, lease > 0, lease)
        var status = TSVDNativeDriver(call[].route.entry.call).query(request)
        if test:
            admitted_finite_refuse(status, estimator)


def _pca_fold_query(driver: PCANativeDriver, request: PCAQueryRequest, whiten: Bool) raises -> PCAQueryResult:
    # The whitened transform's refusals take the PCA prefix, as the door's do; an unwhitened fold's refusal is
    # the entry's own words, as the public door's fold transform raised it (lane typed-core-L5 wave 4e).
    if not whiten:
        return driver.query(request)
    try:
        return driver.query(request)
    except error:
        var failure = pca_refusal(error^)
        raise failure^


def _block_name(kind: Int, index: Int) raises -> Int:
    if index == 0:
        return MEMBER_BLOCK_SCALARS
    if index == 1:
        return DECOMP_BLOCK_COMPONENTS
    if kind == DECOMP_KIND_PCA:
        if index >= 2 and index <= 5:
            return DECOMP_BLOCK_COMPONENTS + index - 1
    elif index >= 2 and index <= 4:
        return DECOMP_BLOCK_COMPONENTS + index
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a decomposition member has no fitted block index " + String(index))


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var pca = slot[].kind() == DECOMP_KIND_PCA
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _block_name(slot[].kind(), block)
    var keep = slot[].keep
    var cols = slot[].features
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == DECOMP_BLOCK_COMPONENTS:
        call[].dst = MemberMatrix(Int(slot[].components.unsafe_ptr()), keep, cols)
    elif block == DECOMP_BLOCK_MEAN and pca:
        call[].dst = MemberMatrix(Int(slot[].mean.unsafe_ptr()), 1, cols)
    elif block == DECOMP_BLOCK_VARIANCE:
        call[].dst = MemberMatrix(Int(slot[].variance.unsafe_ptr()), 1, keep)
    elif block == DECOMP_BLOCK_RATIO:
        call[].dst = MemberMatrix(Int(slot[].ratio.unsafe_ptr()), 1, keep)
    elif block == DECOMP_BLOCK_SINGULAR:
        call[].dst = MemberMatrix(Int(slot[].singular.unsafe_ptr()), 1, keep)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 6 if pca else 5


def _words(view: MemberMatrix, estimator: String) raises -> List[Float32]:
    var count = view.rows * view.cols
    # a state keeping no component (keep 0, which the completion admits) exports its blocks empty: its SAVE walk
    # carries them so (lane SFIX-RESTORE: refused before as not dense)
    if count == 0:
        return List[Float32]()
    _dense(view, "a fitted block", estimator)
    var words = List[Float32](length=count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(),
        src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data), count=count)
    return words^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var pca = slot[].kind() == DECOMP_KIND_PCA
    var block = call[].block
    _drop_lease(slot)
    if (call[].flags & MEMBER_IMPORT_SET) != 0 and slot[].fitted and block == DECOMP_BLOCK_COMPONENTS:
        # lane w14-core item 2: components_ ASSIGNED (core/member_schema_run.mojo `schema_attribute_assign`,
        # MEMBER_IMPORT_SET; scikit-learn's `svd.components_ = a`): replaced at its fitted size, the state kept fitted
        # (an import cleared the fitted word, so the next transform was "not fitted"). Once per assignment
        var size = call[].x.rows * call[].x.cols
        if size != len(slot[].components) or size == 0:
            raise Error("ValueError: " + estimator + ": the assigned block has " + String(size) + " values, the fitted "
                + "one " + String(len(slot[].components)))
        slot[].components = _words(call[].x, estimator)
        return
    if block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        slot[].fitted = False
    if block == MEMBER_BLOCK_SCALARS:
        var size = 4 if pca else 2
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != size:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is " + String(size) + " host float64 words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=size, fill=0.0)
        for index in range(size):  # driver-loop: two or four fitted scalars
            slot[].scalars[index] = source[unsafe_offset=index]
    elif block == DECOMP_BLOCK_COMPONENTS:
        slot[].components = _words(call[].x, estimator)
    elif block == DECOMP_BLOCK_MEAN and pca:
        slot[].mean = _words(call[].x, estimator)
    elif block == DECOMP_BLOCK_VARIANCE:
        slot[].variance = _words(call[].x, estimator)
    elif block == DECOMP_BLOCK_RATIO:
        slot[].ratio = _words(call[].x, estimator)
    elif block == DECOMP_BLOCK_SINGULAR:
        slot[].singular = _words(call[].x, estimator)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != (4 if pca else 2):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var keep = Int(slot[].scalars[1] if pca else slot[].scalars[0])
    var cols = Int(slot[].scalars[2] if pca else slot[].scalars[1])
    if (keep < 0 or cols < 1 or len(slot[].components) != keep * cols or len(slot[].components) // cols != keep
            or len(slot[].variance) != keep
            or len(slot[].ratio) != keep or len(slot[].singular) != keep or (pca and len(slot[].mean) != cols)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs every fitted block, of the fitted sizes")
    slot[].keep = keep
    slot[].features = cols
    slot[].noise = slot[].scalars[0] if pca else 0.0
    slot[].fit_rows = Int(slot[].scalars[3]) if pca else 0
    slot[].fitted = True


#: PCA's factor-model queries (lane w520-s3a), FactorAnalysis's codes (x_decomp/fa_owner.mojo FA_*): the schema's
#: TRANSFORM queries 1 get_covariance and 2 get_precision, SCORE_SAMPLES and SCORE
comptime _PCA_COVARIANCE = 1
comptime _PCA_PRECISION = 2
comptime _PCA_SCORE_SAMPLES = 3
comptime _PCA_SCORE = 4


def _pca_factor(slot: _Slot, call: _Call, op: Int) raises:
    """PCA's get_covariance / get_precision (d x d into `dst`, no X), score_samples (one value per row of X into
    `dst`) and score (the mean log-likelihood in `call.value`): scikit-learn's _BasePCA.get_covariance noise model
    run by FactorAnalysis's query body (x_decomp/fa_owner.mojo `pca_factor_query_run`) on the decomposition provider
    the PCA route carries in `second` (route code TSVD_PCA_FACTOR). Once per call: one request, one provider call;
    a row index is gathered on the host first (`_rows_open` without a fold form), as an inverse_transform's is."""
    var estimator = String("PCA")
    if not slot[].fitted:
        raise Error("NotFittedError: This PCA instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if not call[].route.has_second:
        raise Error("TypeError: a PCA member answers its covariance and scores only on a route with the "
            + "decomposition provider")
    var d = slot[].features
    var nc = slot[].keep
    var scalars: List[Float64] = [slot[].noise, slot[].words[5], 0.0]
    if op == _PCA_COVARIANCE or op == _PCA_PRECISION:
        _dense(call[].dst, "the output buffer", estimator)
        if call[].dst.rows != d or call[].dst.cols != d:
            raise Error("ValueError: the output buffer holds n_features_in_ values per row")
        var request = TSVDFitRequest(0, Int(slot[].components.unsafe_ptr()), Int(slot[].variance.unsafe_ptr()),
            Int(slot[].mean.unsafe_ptr()), call[].dst.data, 0, d, nc, op, 0, False, Int(scalars.unsafe_ptr()), False,
            TSVD_PCA_FACTOR, PCAFoldStore())
        _ = TSVDNativeDriver(call[].route.second.call).fit(request)
        _ = len(scalars)  # the scalar words live past the call
        return
    if (call[].flags & MEMBER_X_CSR) != 0:
        raise Error("TypeError: a PCA member scores a dense X (the caller densifies)")
    if call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a PCA member scores host rows of X")
    # (lane w876: a y is not read, as scikit-learn's score(X, y=None): a scorer hands every estimator one)
    if op == _PCA_SCORE and call[].weights.rows > 0:
        raise Error("TypeError: PCA.score takes no sample_weight")
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    if call[].x.cols != d:
        raise Error("X has " + String(call[].x.cols) + " features, but " + estimator + " is expecting "
                    + String(d) + " features as input.")
    var held = _rows_open(call, False)
    try:
        var n = held.n
        if call[].x.data < 0:
            # a hand-off slot (lane w833): its words into a pool id the provider reads in place, freed by `_rows_close`
            held.xd_taken = xp_transport_call(call[].route.third, XP_DEV_ADOPT, List[Int](),
                                              [fold_x_slot(call[].x.data), n * d])
            held.x = fold_x_word(held.xd_taken)
        var x = _rows_host(call, held)
        if x > 0 and (call[].flags & MEMBER_X_FINITE) == 0 and not host_all_finite_f32(
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x), n * d):
            # (lane w925a) a NaN scored as NaN without a word where scikit-learn refuses: no caller tests a score's host
            # rows and the provider does not; a hand-off X was tested where it lies (`_handed_enter`)
            raise Error(admitted_finite_wording(estimator, "X"))
        var dst = 0
        if op == _PCA_SCORE_SAMPLES:
            _dense(call[].dst, "the output buffer", estimator)
            if call[].dst.rows != n or call[].dst.cols != 1:
                raise Error("ValueError: the output buffer holds 1 value per row of X")
            dst = call[].dst.data
        var request = TSVDFitRequest(x, Int(slot[].components.unsafe_ptr()), Int(slot[].variance.unsafe_ptr()),
            Int(slot[].mean.unsafe_ptr()), dst, n, d, nc, op, 0, False, Int(scalars.unsafe_ptr()), False,
            TSVD_PCA_FACTOR, PCAFoldStore())
        _ = TSVDNativeDriver(call[].route.second.call).fit(request)
        if op == _PCA_SCORE:
            call[].value = scalars[2]
    finally:
        _rows_close(call, held)
    _ = held^  # the gathered rows live past the call
    _ = len(scalars)


def _outputs(call: _Call) raises:
    """`call.out_cols` of transform / inverse_transform. Before a fit the
    transform width is known only for an integer n_components."""
    call[].classes = 0
    # Every transform / inverse_transform of the family writes float32.
    call[].out_dtype = MEMBER_F32
    if call[].state == 0:
        # Asked before any state (`member_outputs`): from the parameter words and
        # `x.cols` (the features it will be fitted on), as a state made from
        # them would answer after such a fit.
        if (call[].param_count < DECOMP_PARAM_LEAST or call[].param_count > DECOMP_PARAM_COUNT or not call[].params):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a decomposition member's output width needs its parameter words")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        var named = String("PCA") if Int(words[unsafe_offset=0]) == DECOMP_KIND_PCA else String("TruncatedSVD")
        var wanted = call[].flags
        if wanted == MEMBER_OP_INVERSE_TRANSFORM:
            call[].out_cols = call[].x.cols
            return
        if wanted != MEMBER_OP_TRANSFORM:
            member_unsupported(named, wanted)
        if Int(words[unsafe_offset=2]) == 0 and words[unsafe_offset=1] >= 0.0:
            call[].out_cols = Int(words[unsafe_offset=1])
            return
        # None (min(n_samples, n_features)), a fraction or 'mle': chosen by the fit.
        raise Error("NotFittedError: This " + named + " instance is not fitted yet (its output width is known after its fit)")
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        # lane w520-s3a: PCA's get_covariance / get_precision (the schema's TRANSFORM queries 1 / 2) asked AS
        # THEMSELVES by the core's sizing: n_features_in_ x n_features_in_, float32. One bit test for every other ask
        var query_op = call[].flags & ~(MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS)
        if (slot[].kind() != DECOMP_KIND_PCA or query_op != MEMBER_OP_TRANSFORM
                or (call[].block != _PCA_COVARIANCE and call[].block != _PCA_PRECISION)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a decomposition member sizes no query " + String(call[].block) + " of operation "
                + String(query_op))
        if not slot[].fitted:
            raise Error("NotFittedError: This PCA instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
        call[].dst.rows = slot[].features
        call[].out_cols = slot[].features
        return
    var asked = call[].flags
    if asked == MEMBER_OP_SCORE_SAMPLES and slot[].kind() == DECOMP_KIND_PCA:
        call[].out_cols = 1  # lane w520-s3a: PCA.score_samples, one value per row
        return
    if asked != MEMBER_OP_TRANSFORM and asked != MEMBER_OP_INVERSE_TRANSFORM:
        member_unsupported(_name(slot), asked)
    if slot[].fitted:
        call[].out_cols = slot[].keep if asked == MEMBER_OP_TRANSFORM else slot[].features
        return
    if asked == MEMBER_OP_TRANSFORM and Int(slot[].words[2]) == 0 and slot[].words[1] >= 0.0:
        call[].out_cols = Int(slot[].words[1])
        return
    raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet (its output width is known after its fit)")


def _handed_enter(call: _Call, operation: Int) raises:
    """A HAND-OFF X of any operation (lane w925): its finite test on the device (one status word) before the state
    changes, in the words the entries' own test raises, then the slot's address word. The caller's host admission makes no
    test of a hand-off X and the family's flags word names none (core/member_host_surface.mojo
    `member_host_handed_flags`), so it is made here unless MEMBER_X_FINITE says it was; the flag then keeps a fit's
    entry from testing the same words again. A transform whose entry tests the words it uploads (every one but a whitened
    PCA's: `_query_rows`) changes no state and is left to that test, as a host X's is: one test a call, not two."""
    if (call[].flags & MEMBER_X_FINITE) == 0 and call[].state != 0:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if operation != MEMBER_OP_TRANSFORM or (slot[].kind() == DECOMP_KIND_PCA and slot[].words[5] != 0.0):
            if not member_handoff_finite(call[].route, call[].x):
                raise Error(admitted_finite_wording(_name(slot), "X"))
            call[].flags = (call[].flags | MEMBER_X_FINITE) & ~MEMBER_X_UNTESTED
    _ = member_handoff_enter(call, String("DECOMPOSITION"), True)


def _decomposition_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # Kind-exact (`member_kind_capabilities`): PCA and TruncatedSVD honor the
        # same operations on every route (both doors publish inverse_transform),
        # so a live state's kind answers the same mask as the family.
        # THE RESIDENT ROUTE (lane vdf-scope-neural2): an identical GPU route
        # holding the base image's fold entry and fold store reads a fold's
        # rows of the whole X.
        var rows_bits = (MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE) if (
            seq_rows_route(call[].route) and call[].route.has_fourth) else 0
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
        # (lock word), the TSVD resident fits (decomposition/tsvd_resident_state.mojo, decomposition/tsvd_native_fold.mojo:
        # core FittedResidentStore, lock word + leases), the x_decomp pool, stages and store words
        # (x_decomp/pool_slot.mojo, device.mojo X_DECOMP_STAGE, resident.mojo GRP_STAGE, member_store.mojo: each its
        # lock word), the kept TSQR factorization (a heap owner per call since lane linalg-owner: the round-4
        # blocker is gone), the arena cache and fold stores (locked), the API tables and contexts (published once;
        # used under the device-work lock). So its C calls take no process lock.
        # MEMBER_IGNORES_Y (lane w60-compose; box job cpc1-0003, w28_compose case 4): PCA.fit(X, y=None) and
        # TruncatedSVD.fit(X, y=None) ignore y in scikit-learn and this member's fit reads no y. Without the bit a
        # Pipeline / FeatureUnion holding PCA counted it as a step that reads y (ensemble/meta_pipeline_run.mojo
        # `pipe_fit_check`) and refused fit(X) with "estimator requires y to be passed". The xdecomp kinds already say it.
        var mask = (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_CAN_EXPORT
                    | MEMBER_CAN_IMPORT | rows_bits | MEMBER_GIL_FREE | MEMBER_IGNORES_Y)
        # MEMBER_FIT_OUTPUT_HELD on the PCA kind (lane fix-round2b): its fit_transform of a width the fit decides is
        # the fit's own projection, held by that one fit (`_holds_fit_output`). TruncatedSVD's fit_transform is its
        # fit then its transform inside the member (`_fit_tsvd`), so it keeps the C root's general route.
        # MEMBER_CAN_SCORE / MEMBER_CAN_SCORE_SAMPLES on the PCA kind (lane w520-s3a): scikit-learn's PCA.score and
        # score_samples (`_pca_factor`); TruncatedSVD has neither
        if call[].state != 0 and _Slot(unsafe_from_address=_STORE.lookup(call[].state))[].kind() == DECOMP_KIND_PCA:
            mask |= MEMBER_FIT_OUTPUT_HELD | MEMBER_CAN_SCORE | MEMBER_CAN_SCORE_SAMPLES
            if (call[].route.flags & DECOMP_ROUTE_XD_STORE) != 0 and call[].route.has_third and (
                    member_handoff_route(call[].route)):
                mask |= MEMBER_DEVICE_X_PREDICT  # score and score_samples (lane w833: `_pca_factor`)
        if ((call[].route.flags & DECOMP_ROUTE_SLOT_X) != 0 and call[].route.has_third
                and member_handoff_route(call[].route)):
            # lane w925: both kinds; no fit keeps the caller's X (no MEMBER_BORROWS_FIT)
            # lane w1042: and the entry that reads a slot leaves the scores in one, where it downloaded them (estimator.mojo
            # `fold_x_emit`: every transform, a whitened one, and the projection of a PCA fit)
            mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
        return mask
    if operation == MEMBER_OP_NEW:
        var given = call[].param_count
        if given < DECOMP_PARAM_LEAST or given > DECOMP_PARAM_COUNT or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a decomposition member takes eleven parameters, or the first ten")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if source[unsafe_offset=0] != 0.0 and source[unsafe_offset=0] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown decomposition member kind")
        var words = List[Float64](length=DECOMP_PARAM_COUNT, fill=0.0)
        for index in range(given):  # driver-loop: the parameter words
            words[index] = source[unsafe_offset=index]
        call[].state = _mint(words^)
        return 0
    if operation == MEMBER_OP_FREE:
        _release_slot(call[].state)  # the leases and the state's lists are freed after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        if slot[].kind() == DECOMP_KIND_PCA:
            _fit_pca(slot, call)
        else:
            _fit_tsvd(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and (call[].flags & (MEMBER_DERIVED | MEMBER_FAMILY_QUERY)) != 0:
        # lane w520-s3a: PCA's get_covariance / get_precision, the schema's TRANSFORM queries 1 / 2 (no X)
        if slot[].kind() != DECOMP_KIND_PCA or (call[].block != _PCA_COVARIANCE and call[].block != _PCA_PRECISION):
            member_unsupported(_name(slot), operation)
        _pca_factor(slot, call, call[].block)
    elif operation == MEMBER_OP_TRANSFORM:
        _query(slot, call, False)
    elif operation == MEMBER_OP_SCORE_SAMPLES and slot[].kind() == DECOMP_KIND_PCA:
        _pca_factor(slot, call, _PCA_SCORE_SAMPLES)
    elif operation == MEMBER_OP_SCORE and slot[].kind() == DECOMP_KIND_PCA:
        _pca_factor(slot, call, _PCA_SCORE)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM:
        _query(slot, call, True)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def decomposition_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of PCA and TruncatedSVD (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        var handed = member_is_handoff(call[].x)  # (lane w925: every operation; one compare for a host X)
        var saved = MemberHandoffSaved(call[].x, call[].flags)
        var dst = MemberHandedDst(call, operation, "DECOMPOSITION")  # (lane w1042; one compare for a host dst)
        var word = 0
        try:
            if handed:
                _handed_enter(call, operation)
            word = _decomposition_member(operation, address)
        finally:
            if handed:
                saved.restore(call)
            dst.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def decomposition_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's decomposition member entry. One line in the
    image's module initialization, after its kernel tables are published."""
    member_publish[MEMBER_FAMILY_DECOMPOSITION](mode, vendor, publisher, decomposition_member_v2)
