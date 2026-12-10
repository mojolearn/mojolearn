# SPDX-License-Identifier: Apache-2.0
"""The Covariance family as MEMBERS (core/member_abi.mojo; lane new-finance, 2026-12-06): scikit-learn's covariance
estimators EmpiricalCovariance (kind 0), ShrunkCovariance (1), LedoitWolf (2) and OAS (3)
(`sklearn.covariance`; covariance/words.mojo COV_KIND_*).

One entry, `covariance_member_v2`, routed by the C library (core/member_route_rows_new_finance.mojo) on the x_prep
transport of its column, as the Discriminant members are (core/member_route_rows_fam2b.mojo:174-176, :194-196):
every operation is one x_prep program of covariance/run.mojo run by `cls_borrowed_run` over the transport the
`DeviceRoute` names. No Python, no kernel of its own.

MEMBER_OP_NEW parameters (Float64 words, COV_PARAM_WORDS):
  [0] kind (COV_KIND_*)
  [1] store_precision 0 / 1
  [2] assume_centered 0 / 1
  [3] shrinkage (ShrunkCovariance; in [0, 1]: the schema's range; not read by the other kinds)
  [4] block_size (LedoitWolf; an int >= 1, the schema's range; accepted for scikit-learn's signature and not read:
      covariance/run.mojo module note)

Views: X dense row-major host float32 (finite: the caller's admission tests it, as the Discriminant members'); y
not read (scikit-learn's `fit(X, y=None)`); no sample weights. `call.row_index`, `call.scope` / `call.pin`: as the
Discriminant members (THE PIN RULE: the run writes `call.pin_kept`).

The operations:
  FIT              the estimator's fit: location_, covariance_, shrinkage_, and the precision (`pinvh`, always kept:
                   mahalanobis, score and get_precision read it; exported as precision_ only with store_precision)
  SCORE            score(X_test): the Gaussian log-likelihood of the test rows (scikit-learn `EmpiricalCovariance.score`)
                   into `call.value`;
                   with MEMBER_FAMILY_QUERY and call.block COV_QUERY_ERROR_NORM: error_norm(comp_cov, norm, scaling,
                   squared), X the d x d comp_cov, the options in `call.params` under MEMBER_FIT_OPTIONS (option 0
                   norm: 0 'frobenius', 1 'spectral'; 1 scaling 0 / 1; 2 squared 0 / 1; without the flag the
                   defaults 'frobenius', True, True)
  SCORE_SAMPLES    mahalanobis(X): the rows' squared Mahalanobis distances, n x 1 float32
  PREDICT          with MEMBER_FAMILY_QUERY and call.block COV_QUERY_PRECISION: get_precision(), no X, d x d float32
  OUTPUTS, EXPORT, IMPORT, CAPABILITIES, FREE

Fitted-state blocks (EXPORT / IMPORT), by index:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, shrinkage_]
  1 `COV_BLOCK_LOCATION`    float32 1 x d        location_
  2 `COV_BLOCK_COVARIANCE`  float32 d x d        covariance_
  3 `COV_BLOCK_PRECISION`   float32 d x d        precision_ (an empty view when store_precision is False: None)
  4 `COV_BLOCK_EIGENVALUES` float32 1 x d        the covariance's eigenvalues (the score's log-determinant)
  5 `COV_BLOCK_PINV`        float32 d x d        the precision the queries read (always; the words of block 3)

The fitted state is OWNED here, in a process-wide store of fixed chunks (the Discriminant member's store). Serial by
nature here: the store's bookkeeping; the programs are the family's and run on the route's device.
"""
from std.sys.info import size_of
from std.memory import unsafe_memcpy
from naive_bayes.nb_route_rows import (  # lane untangle3: the kernel leaf (O7), not the NaiveBayes member
    NB_ROUTE_RANGES, NB_ROUTE_DEV_STORE, _Rows, _rows, _x_source, _copy_out, _run_plan, _route_gathers, nb_wide_index,
)
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_SCORE,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_SCORE, MEMBER_CAN_SCORE_SAMPLES, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_GIL_FREE, MEMBER_FAMILY_QUERY,
    MEMBER_FIT_OPTIONS, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_call_from_spans, member_unsupported,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from covariance.words import (
    COV_KIND_EMPIRICAL, COV_KIND_SHRUNK, COV_KIND_LEDOIT_WOLF, COV_KIND_OAS, COV_KINDS, COV_NORM_FROBENIUS,
    COV_NORM_SPECTRAL, cov_kind_name,
)
from covariance.run import cov_fit_run, cov_mahalanobis_run, cov_score_run, cov_error_norm_run

comptime COV_PARAM_WORDS = 5
comptime COV_SCALARS = 2

comptime COV_BLOCK_LOCATION = MEMBER_BLOCK_FAMILY
comptime COV_BLOCK_COVARIANCE = MEMBER_BLOCK_FAMILY + 1
comptime COV_BLOCK_PRECISION = MEMBER_BLOCK_FAMILY + 2
comptime COV_BLOCK_EIGENVALUES = MEMBER_BLOCK_FAMILY + 3
comptime COV_BLOCK_PINV = MEMBER_BLOCK_FAMILY + 4
#: The family blocks (the scalars block is index 0 before them).
comptime COV_BLOCKS = 5

#: Family queries (call.block with MEMBER_FAMILY_QUERY): SCORE's error_norm, PREDICT's get_precision.
comptime COV_QUERY_ERROR_NORM = 1
comptime COV_QUERY_PRECISION = 2

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct CovarianceMemberSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var words: List[Float64]
    var fitted: Bool
    var features: Int
    var shrinkage: Float64
    #: MEMBER_BLOCK_SCALARS: [n_features_in_, shrinkage_] (set with the fit or the import)
    var scalars: List[Float64]
    var location: List[Float32]
    var covariance: List[Float32]
    var precision: List[Float32]
    var eigenvalues: List[Float32]

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.words = List[Float64]()
        self.fitted = False
        self.features = 0
        self.shrinkage = 0.0
        self.scalars = List[Float64](length=COV_SCALARS, fill=0.0)
        self.location = List[Float32]()
        self.covariance = List[Float32]()
        self.precision = List[Float32]()
        self.eigenvalues = List[Float32]()

    def kind(self) -> Int:
        return Int(self.words[0])

    def store_precision(self) -> Bool:
        return self.words[1] != 0.0

    def assume_centered(self) -> Bool:
        return self.words[2] != 0.0

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.shrinkage = 0.0
        self.location = List[Float32]()
        self.covariance = List[Float32]()
        self.precision = List[Float32]()
        self.eigenvalues = List[Float32]()


struct CovarianceMemberStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[CovarianceMemberSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[CovarianceMemberSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[CovarianceMemberStore, "MojolearnCovarianceMemberStoreV2", 2]  # name V2 with version 2 (lane concurrency, THE RULE)
comptime _Slot = MutPointer[CovarianceMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock. A chunk's buffer is allocated once and never grows, so the address stays valid after
    # the lock is released.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[CovarianceMemberSlot]()


def _mint(var words: List[Float64]) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live Covariance member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[CovarianceMemberSlot](length=_CHUNK, fill=CovarianceMemberSlot()))
            index = store[].count
            store[].count += 1
        var slot = _Slot(unsafe_from_address=_slot_address(index))
        slot[].generation += 1
        slot[].live = True
        slot[].words = words^
        slot[].clear()
        return slot[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle. A released handle, a handle of another store or a made-up integer is
    refused: never a stale read."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _Slot(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            slot[].live = False
            slot[].clear()
            slot[].words = List[Float64]()
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


def covariance_kind_published(kind: Int) -> Bool:
    """The kinds this entry serves."""
    return kind >= COV_KIND_EMPIRICAL and kind < COV_KINDS


def _family_capabilities(flags: Int) -> Int:
    # No MEMBER_CAN_TEST_ROWS: the programs do not refuse a non-finite word of X; the caller's admission tests it.
    # No sample weights. MEMBER_GIL_FREE: the Discriminant members' rule (core/discriminant_member.mojo
    # `_family_capabilities`; lane lock-device, 2026-12-09: was the DOOR bit, the x_prep transports "not traced";
    # now read: tables published once, core DeviceStores, the arena cache's lock, the context under the device-work
    # lock).
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_SCORE | MEMBER_CAN_SCORE_SAMPLES | MEMBER_CAN_PREDICT
                | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE)
    if (flags & NB_ROUTE_DEV_STORE) != 0 and (flags & NB_ROUTE_RANGES) != 0:
        mask |= MEMBER_CAN_SCOPE
    if _route_gathers(flags):
        mask |= MEMBER_CAN_ROW_INDEX
    return mask


def _not_fitted(estimator: String) raises:
    raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
                + "arguments before using this estimator.")


def _fit(slot: _Slot, call: _Call) raises:
    """The estimator's fit over the caller's views: one program (covariance/run.mojo `cov_fit_run`), its results
    copied into the slot."""
    var kind = slot[].kind()
    var estimator = cov_kind_name(kind)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: " + estimator + ".fit() got an unexpected keyword argument 'sample_weight'")
    var rows = _rows(call, estimator)
    if rows.n < 1:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(rows.d) + ")) while a minimum "
                    + "of 1 is required by " + estimator + ".")
    if rows.d < 1:
        raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(rows.n) + ", 0)) while a minimum "
                    + "of 1 is required by " + estimator + ".")
    var p = slot[].words.unsafe_ptr()
    # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`): the run writes `call.pin_kept`.
    var fitted = cov_fit_run(_run_plan(call), _x_source(call, rows), rows.n, rows.d, kind, slot[].assume_centered(),
                             p[3], True, call[].scope, call[].pin_kept)
    slot[].clear()
    swap(slot[].location, fitted.location)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].covariance, fitted.covariance)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].precision, fitted.precision)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].eigenvalues, fitted.eigenvalues)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    slot[].shrinkage = fitted.shrinkage
    slot[].features = rows.d
    slot[].scalars[0] = Float64(rows.d)
    slot[].scalars[1] = fitted.shrinkage
    slot[].fitted = True


def _fitted_rows(slot: _Slot, call: _Call, estimator: String) raises -> _Rows:
    if not slot[].fitted:
        _not_fitted(estimator)
    var rows = _rows(call, estimator)
    if rows.d != slot[].features:
        raise Error("ValueError: X has " + String(rows.d) + " features, but " + estimator + " is expecting "
                    + String(slot[].features) + " features as input.")
    if rows.n < 1:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(rows.d) + ")) while a minimum "
                    + "of 1 is required by " + estimator + ".")
    return rows


def _option(call: _Call, k: Int, default: Float64) -> Float64:
    """Option word k of this call (MEMBER_FIT_OPTIONS on a non-fit call: the method's keyword options, spec C22),
    else the method's default."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count <= k or not call[].params:
        return default
    return _F64P(unsafe_from_address=call[].params)[k]


def _score(slot: _Slot, call: _Call) raises:
    var estimator = cov_kind_name(slot[].kind())
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else 0
    if query == COV_QUERY_ERROR_NORM:
        if not slot[].fitted:
            _not_fitted(estimator)
        var d = slot[].features
        if (not call[].x.dense_host(MEMBER_F32) or call[].x.rows != d or call[].x.cols != d
                or call[].row_index.rows > 0):
            raise Error("ValueError: operands could not be broadcast together with shapes (" + String(call[].x.rows)
                        + "," + String(call[].x.cols) + ") (" + String(d) + "," + String(d) + ")")
        var norm = Int(_option(call, 0, Float64(COV_NORM_FROBENIUS)))
        if norm != COV_NORM_FROBENIUS and norm != COV_NORM_SPECTRAL:
            raise Error("NotImplementedError: Only spectral and frobenius norms are implemented")
        call[].value = cov_error_norm_run(_run_plan(call), call[].x.data, Int(slot[].covariance.unsafe_ptr()), d, norm,
                                          _option(call, 1, 1.0) != 0.0, _option(call, 2, 1.0) != 0.0)
        return
    if query != 0:
        raise Error("ValueError: a " + estimator + " member has no score query " + String(query))
    var rows = _fitted_rows(slot, call, estimator)
    call[].value = cov_score_run(_run_plan(call), _x_source(call, rows), rows.n, rows.d,
                                 Int(slot[].location.unsafe_ptr()), Int(slot[].precision.unsafe_ptr()),
                                 Int(slot[].eigenvalues.unsafe_ptr()), call[].scope, call[].pin_kept)


def _dense_dst(call: _Call, rows: Int, cols: Int, what: String) raises:
    if (not call[].dst.given() or call[].dst.home != 0 or call[].dst.stride != call[].dst.cols
            or call[].dst.offset != 0 or call[].dst.rows != rows or call[].dst.cols != cols
            or call[].dst.dtype != MEMBER_F32):
        raise Error("ValueError: the " + what + " buffer is a dense host float32 view of " + String(rows) + " x "
                    + String(cols))


def _mahalanobis(slot: _Slot, call: _Call) raises:
    var estimator = cov_kind_name(slot[].kind())
    var rows = _fitted_rows(slot, call, estimator)
    _dense_dst(call, rows.n, 1, "mahalanobis")
    cov_mahalanobis_run(_run_plan(call), _x_source(call, rows), rows.n, rows.d, Int(slot[].location.unsafe_ptr()),
                        Int(slot[].precision.unsafe_ptr()), call[].dst.data, call[].scope, call[].pin_kept)


def _get_precision(slot: _Slot, call: _Call) raises:
    """get_precision(): scikit-learn returns precision_ when stored, else pinvh(covariance_); the state keeps the
    pinvh in both cases (the same words)."""
    var estimator = cov_kind_name(slot[].kind())
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else 0
    if query != COV_QUERY_PRECISION:
        member_unsupported(estimator, MEMBER_OP_PREDICT)
    if not slot[].fitted:
        _not_fitted(estimator)
    var d = slot[].features
    _dense_dst(call, d, d, "precision")
    unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=slot[].precision.unsafe_ptr(), count=d * d)


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block (empty when the state has none). The slot owns the words; they stay valid until
    this state's next fit, import or free."""
    var estimator = cov_kind_name(slot[].kind())
    if not slot[].fitted:
        raise Error("NotFittedError: this " + estimator + " member is not fitted yet")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > COV_BLOCKS:
            raise Error("member ABI: a " + estimator + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    var d = slot[].features
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, COV_SCALARS, MEMBER_F64)
    elif block == COV_BLOCK_LOCATION:
        call[].dst = MemberMatrix(Int(slot[].location.unsafe_ptr()), 1, d)
    elif block == COV_BLOCK_COVARIANCE:
        call[].dst = MemberMatrix(Int(slot[].covariance.unsafe_ptr()), d, d)
    elif block == COV_BLOCK_PRECISION:
        if slot[].store_precision():
            call[].dst = MemberMatrix(Int(slot[].precision.unsafe_ptr()), d, d)
        else:
            call[].dst = MemberMatrix(0, 0, 0)
    elif block == COV_BLOCK_EIGENVALUES:
        call[].dst = MemberMatrix(Int(slot[].eigenvalues.unsafe_ptr()), 1, d)
    elif block == COV_BLOCK_PINV:
        call[].dst = MemberMatrix(Int(slot[].precision.unsafe_ptr()), d, d)
    else:
        raise Error("member ABI: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = COV_BLOCKS + 1


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = cov_kind_name(slot[].kind())
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    var size = call[].x.rows * call[].x.cols
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or size != COV_SCALARS:
            raise Error("member ABI: the " + estimator + " scalars block is two host float64 words "
                        + "(n_features_in_, shrinkage_)")
        var given = _F64P(unsafe_from_address=call[].x.data)
        slot[].features = Int(given[0])
        slot[].shrinkage = given[1]
        slot[].scalars[0] = given[0]
        slot[].scalars[1] = given[1]
    elif block >= COV_BLOCK_LOCATION and block <= COV_BLOCK_PINV:
        if size < 1 or not call[].x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        var words = _copy_out(_F32P(unsafe_from_address=call[].x.data), size)
        if block == COV_BLOCK_LOCATION:
            slot[].location = words^
        elif block == COV_BLOCK_COVARIANCE:
            slot[].covariance = words^
        elif block == COV_BLOCK_EIGENVALUES:
            slot[].eigenvalues = words^
        else:
            slot[].precision = words^  # COV_BLOCK_PRECISION and COV_BLOCK_PINV are the same words
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("member ABI: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var d = slot[].features
    if (d < 1 or len(slot[].location) != d or len(slot[].covariance) != d * d or len(slot[].precision) != d * d
            or len(slot[].eigenvalues) != d):
        raise Error("member ABI: a fitted " + estimator + " state needs its scalars, location, covariance, "
                    + "eigenvalue and precision blocks, of the fitted sizes")
    slot[].fitted = True


def _outputs(call: _Call) raises:
    """`call.out_cols` and `call.out_dtype` of mahalanobis (SCORE_SAMPLES: one float32 per row) and get_precision
    (PREDICT: d float32 per row, d rows), with a state or without one (the features in `call.x.cols`)."""
    var asked = call[].flags
    var kind = COV_KIND_EMPIRICAL
    var d = call[].x.cols
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_lookup(call[].state, False))
        kind = slot[].kind()
        if slot[].fitted:
            d = slot[].features
    elif call[].param_count >= 1 and call[].params:
        kind = Int(_F64P(unsafe_from_address=call[].params)[0])
    if asked == MEMBER_OP_SCORE_SAMPLES:
        call[].out_cols = 1
    elif asked == MEMBER_OP_PREDICT:
        if d < 1:
            raise Error("member ABI: the width of get_precision is the fitted feature count")
        call[].out_cols = d
    else:
        member_unsupported(cov_kind_name(kind), asked)
    call[].out_dtype = MEMBER_F32


def _new(call: _Call) raises:
    """MEMBER_OP_NEW: the parameter words checked (kind, flags) and kept in a new state."""
    if call[].param_count != COV_PARAM_WORDS or not call[].params:
        raise Error("member ABI: a Covariance member takes " + String(COV_PARAM_WORDS) + " parameter words")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[0])
    if Float64(kind) != source[0] or not covariance_kind_published(kind):
        raise Error("member ABI: Covariance member kind " + String(source[0]) + " is not published")
    var estimator = cov_kind_name(kind)
    if kind == COV_KIND_SHRUNK and not (source[3] >= 0.0 and source[3] <= 1.0):
        raise Error("ValueError: The 'shrinkage' parameter of ShrunkCovariance must be a float in the range [0.0, "
                    + "1.0]. Got " + String(source[3]) + " instead.")
    if kind == COV_KIND_LEDOIT_WOLF and not (source[4] >= 1.0):
        raise Error("ValueError: The 'block_size' parameter of LedoitWolf must be an int in the range [1, inf). Got "
                    + String(source[4]) + " instead.")
    _ = estimator
    var words = List[Float64](length=COV_PARAM_WORDS, fill=0.0)
    for index in range(COV_PARAM_WORDS):  # small-loop(the five parameter words)
        words[index] = source[index]
    call[].state = _mint(words^)


def _covariance_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _family_capabilities(call[].route.flags)
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_lookup(call[].state, False))
    # A host int32 row index: widened once (core/naive_bayes_member.mojo `nb_wide_index`), the caller's view
    # restored after.
    var given = call[].row_index
    var wide = List[Int64]()
    var widened = nb_wide_index(call, wide)
    try:
        if operation == MEMBER_OP_FIT:
            _fit(slot, call)
        elif operation == MEMBER_OP_SCORE:
            _score(slot, call)
        elif operation == MEMBER_OP_SCORE_SAMPLES:
            _mahalanobis(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _get_precision(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _import(slot, call)
        else:
            member_unsupported(cov_kind_name(slot[].kind()), operation)
    finally:
        if widened:
            call[].row_index = given
    _ = wide^
    return 0


def covariance_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Covariance family (schema `MEMBER_ABI`)."""
    try:
        var word = _covariance_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
