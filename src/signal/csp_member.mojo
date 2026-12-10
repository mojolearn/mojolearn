# SPDX-License-Identifier: Apache-2.0
"""The SIGNAL_SPATIAL family as MEMBERS (core/member_abi.mojo; lane new-csp, 2026-12-06): mne.decoding.CSP (kind 0)
and mne.decoding.SPoC (kind 1), signal/csp.mojo's fit and transform on the column the route names.

One entry, `csp_member_v1[DEVICE]`, routed by the C library (core/member_route_rows_new_csp.mojo): DEVICE False runs
the host column (signal/host/csp_host.mojo), True the device column (signal/device/csp_device.mojo) on the signal
family's process context. No Python.

MEMBER_OP_NEW parameters (Float64 words, signal/csp.mojo CSP_PARAM_WORDS): [0] kind, [1] n_components, [2] reg code
(CSP_REG_*), [3] reg value, [4] log (-1 None, 0 False, 1 True), [5] cov_est (0 'concat', 1 'epoch'), [6]
transform_into (0 'average_power', 1 'csp_space'), [7] norm_trace, [8] rank (-1 None, -2 'full' / 'info', or the
rank), [9] component_order (0 'mutual_info', 1 'alternate'). SPoC ignores [5], [7], [9] (MNE removes them).

Views: X dense row-major host float32, n epochs x (C channels x T times) with `x.steps` = C (MEMBER_CAN_STEPS: X
of rank 3); y the class codes (CSP: int32 0 .. K-1, `call.classes` = K, encoded by the core from the labels) or the
target (SPoC: float32). No sample weights, no row index (the caller gathers).

The operations:
  FIT                 the fit; `fit_output` MEMBER_OP_TRANSFORM also writes transform(X) (fit_transform)
  TRANSFORM           'average_power': n x k (log, or standardized); 'csp_space': n x (k T)
  INVERSE_TRANSFORM   n x k features -> n x (C k) (MNE's n x C x k, row-major)
  OUTPUTS, EXPORT, IMPORT, CAPABILITIES, FREE

Fitted-state blocks (EXPORT / IMPORT), by index:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_channels, rank, n_classes, k]   (k = min(n_components, rank))
  1 `CSP_BLOCK_FILTERS`     float32 r x C   filters_
  2 `CSP_BLOCK_PATTERNS`    float32 r x C   patterns_
  3 `CSP_BLOCK_MEAN`        float32 1 x k   mean_
  4 `CSP_BLOCK_STD`         float32 1 x k   std_
  5 `CSP_BLOCK_EIGENVALUES` float32 1 x r   the ordered eigenvalues (two classes, SPoC; empty for more classes)
  6 `CSP_BLOCK_EVOKEDS`     float32 k x T   Xdawn's evokeds_ (empty for CSP / SPoC; audit-new-csp)
Xdawn (kind 2, pyriemann.spatialfilters.Xdawn; audit-new-csp): filters_ / patterns_ are K nfilter x C (every class's
filters in class order), k = K nfilter, transform is the projection (transform word fixed 'csp_space').

The fitted state is OWNED here, in a process-wide store of fixed chunks (the Covariance member's store). Serial by
nature here: the store's bookkeeping; the fit and transform are the family's and run on the route's column.
"""
from std.sys.info import size_of
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_STEPS, MEMBER_GIL_FREE, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from signal.csp import (
    CspRequest, CspFitted, CspTransform, csp_estimator_name, csp_inverse_host,
    CSP_PARAM_WORDS, CSP_KIND_CSP, CSP_KIND_SPOC, CSP_KIND_XDAWN, CSP_KINDS, CSP_W_KIND, CSP_W_NCOMP, CSP_W_REG, CSP_W_REG_VALUE,
    CSP_W_LOG, CSP_W_COV_EST, CSP_W_TRANSFORM, CSP_W_NORM_TRACE, CSP_W_RANK, CSP_W_ORDER, CSP_REGS, CSP_REG_FIXED,
    CSP_INTO_POWER, CSP_INTO_SPACE, CSP_LOG_NONE, CSP_RANK_FULL, CSP_SCALARS,
)
from signal.host.csp_host import csp_fit_host, csp_transform_host
from signal.device.csp_device import csp_fit_device, csp_transform_device

comptime CSP_BLOCK_FILTERS = MEMBER_BLOCK_FAMILY
comptime CSP_BLOCK_PATTERNS = MEMBER_BLOCK_FAMILY + 1
comptime CSP_BLOCK_MEAN = MEMBER_BLOCK_FAMILY + 2
comptime CSP_BLOCK_STD = MEMBER_BLOCK_FAMILY + 3
comptime CSP_BLOCK_EIGENVALUES = MEMBER_BLOCK_FAMILY + 4
comptime CSP_BLOCK_EVOKEDS = MEMBER_BLOCK_FAMILY + 5
#: the family blocks (the scalars block is index 0 before them)
comptime CSP_BLOCKS = 6

#: the signal family's process context (signal/device/sig_device.mojo `_SIG_DEVCTX_SLOT`, the same name): one context
#: for every signal entry of a process
comptime _CSP_DEVCTX_SLOT = (
    "MojolearnXSignalContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSignalContextFastV1"
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct CspMemberSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var words: List[Float64]
    var fitted: Bool
    #: MEMBER_BLOCK_SCALARS: [n_channels, rank, n_classes, k]
    var scalars: List[Float64]
    var filters: List[Float32]
    var patterns: List[Float32]
    var mean: List[Float32]
    var std: List[Float32]
    var eigenvalues: List[Float32]
    var evokeds: List[Float32]

    def __init__(out self):
        self.evokeds = List[Float32]()
        self.generation = 0
        self.live = False
        self.words = List[Float64]()
        self.fitted = False
        self.scalars = List[Float64](length=CSP_SCALARS, fill=0.0)
        self.filters = List[Float32]()
        self.patterns = List[Float32]()
        self.mean = List[Float32]()
        self.std = List[Float32]()
        self.eigenvalues = List[Float32]()

    def kind(self) -> Int:
        return Int(self.words[CSP_W_KIND])

    def channels(self) -> Int:
        return Int(self.scalars[0])

    def rank(self) -> Int:
        return Int(self.scalars[1])

    def k(self) -> Int:
        return Int(self.scalars[3])

    def into(self) -> Int:
        return Int(self.words[CSP_W_TRANSFORM])

    def clear(mut self):
        self.fitted = False
        self.scalars = List[Float64](length=CSP_SCALARS, fill=0.0)
        self.filters = List[Float32]()
        self.patterns = List[Float32]()
        self.mean = List[Float32]()
        self.std = List[Float32]()
        self.eigenvalues = List[Float32]()
        self.evokeds = List[Float32]()


struct CspMemberStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[CspMemberSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[CspMemberSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[CspMemberStore, "MojolearnCspMemberStoreV2", 2]  # name V2 with version 2 (lane concurrency, THE RULE)
comptime _Slot = MutPointer[CspMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock. A chunk's buffer is allocated once and never grows.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[CspMemberSlot]()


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
                raise Error("RuntimeError: mojolearn: too many live CSP member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[CspMemberSlot](length=_CHUNK, fill=CspMemberSlot()))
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
    """The slot address of a live handle; a released, foreign or made-up handle is refused (never a stale read)."""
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


def csp_kind_published(kind: Int) -> Bool:
    """The kinds this entry serves."""
    return kind >= CSP_KIND_CSP and kind < CSP_KINDS


def _capabilities() -> Int:
    # MEMBER_CAN_STEPS: X is epochs x channels x times. No MEMBER_CAN_TEST_ROWS (the caller's admission tests X
    # finite), no sample weights, no row index (the caller gathers). MEMBER_GIL_FREE (lane lock-device, 2026-12-09;
    # was the DOOR bit; the signal entries are API tables published once, the store has its lock, no other state is
    # reached): no member operation touches
    # CPython; the runs are the family's own (read for parallel callers: they reach only per-call words).
    return (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_CAN_EXPORT
            | MEMBER_CAN_IMPORT | MEMBER_CAN_STEPS | MEMBER_GIL_FREE)


def _not_fitted(estimator: String) raises:
    raise Error("AttributeError: '" + estimator + "' object has no attribute 'filters_'")


def _epochs(call: _Call, estimator: String) raises -> Tuple[Int, Int, Int]:
    """X's (epochs, channels, times) from a dense host float32 view of rank 3 (x.steps = the channels)."""
    var x = call[].x
    if not x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member reads X as a dense host float32 view")
    if x.steps < 1 or x.cols % x.steps != 0:
        raise Error("ValueError: X must have at least 3 dimensions.")
    return (x.rows, x.steps, x.cols // x.steps)


def _check_transform(slot: _Slot, n: Int, c: Int, t: Int, dst: MemberMatrix) raises:
    """MNE's refusal of X's channels (numpy's np.dot words) and the dst's shape: n x k ('average_power') or
    n x (k T) ('csp_space')."""
    var estimator = csp_estimator_name(slot[].kind())
    if c != slot[].channels():
        raise Error("ValueError: shapes (" + String(slot[].k()) + "," + String(slot[].channels()) + ") and ("
                    + String(c) + "," + String(t) + ") not aligned: " + String(slot[].channels()) + " (dim 1) != "
                    + String(c) + " (dim 0)")
    var width = slot[].k() if slot[].into() == CSP_INTO_POWER else slot[].k() * t
    if (not dst.given() or dst.home != 0 or dst.stride != dst.cols or dst.offset != 0 or dst.rows != n
            or dst.cols != width or dst.dtype != MEMBER_F32):
        raise Error("ValueError: the " + estimator + " transform buffer is a dense host float32 view of " + String(n)
                    + " x " + String(width))


def _run_transform[DEVICE: Bool](slot: _Slot, call: _Call, n: Int, c: Int, t: Int, dst: MemberMatrix) raises:
    """transform(X) of a fitted state into `dst` (signal/csp.mojo `csp_transform_on` on the route's column); log
    None and True take the log (MNE: log = True if self.log is None else self.log)."""
    _check_transform(slot, n, c, t, dst)
    var req = CspTransform()
    req.n = n
    req.c = c
    req.t = t
    req.k = slot[].k()
    req.into = slot[].into()
    req.log = Int(slot[].words[CSP_W_LOG]) != 0
    req.dst = dst.data
    comptime if DEVICE:
        csp_transform_device(process_ctx[_CSP_DEVCTX_SLOT](), req, call[].x.data, slot[].filters, slot[].mean,
                             slot[].std)
    else:
        csp_transform_host(req, call[].x.data, slot[].filters, slot[].mean, slot[].std)


def _fit[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = csp_estimator_name(kind)
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: " + estimator + ".fit() got an unexpected keyword argument 'sample_weight'")
    var shape = _epochs(call, estimator)
    var n = shape[0]
    var c = shape[1]
    var t = shape[2]
    var y = call[].y
    if not y.given() or y.rows != n:
        raise Error("ValueError: X and y must have the same length.")
    var w = slot[].words.unsafe_ptr()
    var req = CspRequest()
    req.kind = kind
    req.n_components = Int(w[CSP_W_NCOMP])
    req.reg = Int(w[CSP_W_REG])
    req.reg_value = w[CSP_W_REG_VALUE]
    req.log = Int(w[CSP_W_LOG])
    req.cov_est = Int(w[CSP_W_COV_EST])
    req.transform_into = Int(w[CSP_W_TRANSFORM])
    req.norm_trace = w[CSP_W_NORM_TRACE] != 0.0
    req.rank = Int(w[CSP_W_RANK])
    req.order = Int(w[CSP_W_ORDER])
    req.n = n
    req.c = c
    req.t = t
    req.x = call[].x.data
    if kind == CSP_KIND_SPOC:
        if not y.dense_host(MEMBER_F32):
            raise Error("TypeError: a SPoC member reads y as a dense host float32 view")
        req.y = y.data
    else:
        if not y.dense_host(MEMBER_I32):
            raise Error("TypeError: a CSP member reads y as the core's int32 class codes")
        req.codes = y.data
        req.classes = call[].classes
    var fitted: CspFitted
    comptime if DEVICE:
        fitted = csp_fit_device(process_ctx[_CSP_DEVCTX_SLOT](), req)
    else:
        fitted = csp_fit_host(req)
    slot[].clear()
    slot[].scalars[0] = Float64(fitted.channels)
    slot[].scalars[1] = Float64(fitted.rank)
    slot[].scalars[2] = Float64(fitted.classes)
    slot[].scalars[3] = Float64(fitted.k)
    swap(slot[].filters, fitted.filters)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].patterns, fitted.patterns)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].mean, fitted.mean)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].std, fitted.std)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].eigenvalues, fitted.eigenvalues)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    swap(slot[].evokeds, fitted.evokeds)  # the cleared state takes the fit (no copy); `fitted` stays destructible
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _run_transform[DEVICE](slot, call, n, c, t, call[].dst)


def _transform[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var estimator = csp_estimator_name(slot[].kind())
    if not slot[].fitted:
        _not_fitted(estimator)
    var shape = _epochs(call, estimator)
    _run_transform[DEVICE](slot, call, shape[0], shape[1], shape[2], call[].dst)


def _inverse(slot: _Slot, call: _Call) raises:
    """MNE CSP.inverse_transform: X (n x n_components) times patterns_[:n_components]' -> n x C x n_components
    (the dst's n x (C k), row-major)."""
    var estimator = csp_estimator_name(slot[].kind())
    if slot[].kind() == CSP_KIND_XDAWN:
        # pyriemann's Xdawn has no inverse_transform (Python's AttributeError words)
        raise Error("AttributeError: 'Xdawn' object has no attribute 'inverse_transform'")
    if not slot[].fitted:
        _not_fitted(estimator)
    if slot[].into() != CSP_INTO_POWER:
        raise Error("NotImplementedError: Can only inverse transform CSP features when transform_into is "
                    + "'average_power'.")
    var x = call[].x
    var ncomp = Int(slot[].words[CSP_W_NCOMP])
    if not x.dense_host(MEMBER_F32) or x.cols != ncomp or x.steps > 1:
        raise Error("ValueError: X must be 2D with X[1]=" + String(ncomp) + ", got X.shape=(" + String(x.rows) + ", "
                    + String(x.cols) + ")")
    var k = slot[].k()
    if k != ncomp:
        # MNE: X[:, np.newaxis, :] * patterns_[:n_components].T, shapes (n, 1, n_components) and (C, k) with k < n_components
        # rows kept: numpy's words print the operands' own shapes, a trailing space after the last (AUDIT FIX,
        # audit-new-csp: printed (1, C, k), a shape no operand has). Unverified until the oracle generator captures it.
        raise Error("ValueError: operands could not be broadcast together with shapes (" + String(x.rows) + ",1,"
                    + String(ncomp) + ") (" + String(slot[].channels()) + "," + String(k) + ") ")
    var c = slot[].channels()
    var dst = call[].dst
    if (not dst.given() or dst.home != 0 or dst.stride != dst.cols or dst.offset != 0 or dst.rows != x.rows
            or dst.cols != c * k or dst.dtype != MEMBER_F32):
        raise Error("ValueError: the " + estimator + " inverse_transform buffer is a dense host float32 view of "
                    + String(x.rows) + " x " + String(c * k))
    csp_inverse_host(x.data, x.rows, k, c, slot[].patterns, dst.data)


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block (empty when the state has none). Valid until this state's next fit, import or
    free."""
    var estimator = csp_estimator_name(slot[].kind())
    if not slot[].fitted:
        raise Error("NotFittedError: this " + estimator + " member is not fitted yet")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > CSP_BLOCKS:
            raise Error("member ABI: a " + estimator + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    var c = slot[].channels()
    var r = slot[].rank()
    var k = slot[].k()
    # Xdawn (kind 2): filters_ / patterns_ are its K nfilter = k rows (rank holds nfilter), and it has no mean_ / std_
    # (both empty: answered as empty blocks, as `_import`'s DONE check expects). Was r x C for every kind and 1 x k for
    # mean / std: an Xdawn export answered nfilter of its k filter rows (smoke_new_csp.h:85 "filters_ shape 1 x 2, want
    # 2 x 2") and 1 x k words of an empty list's null address, which the C side copied: signal 11 (Xdawn part)
    var xdawn = slot[].kind() == CSP_KIND_XDAWN
    var rows = k if xdawn else r
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, CSP_SCALARS, MEMBER_F64)
    elif block == CSP_BLOCK_FILTERS:
        call[].dst = MemberMatrix(Int(slot[].filters.unsafe_ptr()), rows, c)
    elif block == CSP_BLOCK_PATTERNS:
        call[].dst = MemberMatrix(Int(slot[].patterns.unsafe_ptr()), rows, c)
    elif block == CSP_BLOCK_MEAN:
        if len(slot[].mean) > 0:
            call[].dst = MemberMatrix(Int(slot[].mean.unsafe_ptr()), 1, len(slot[].mean))
        else:
            call[].dst = MemberMatrix(0, 0, 0)
    elif block == CSP_BLOCK_STD:
        if len(slot[].std) > 0:
            call[].dst = MemberMatrix(Int(slot[].std.unsafe_ptr()), 1, len(slot[].std))
        else:
            call[].dst = MemberMatrix(0, 0, 0)
    elif block == CSP_BLOCK_EIGENVALUES:
        if len(slot[].eigenvalues) > 0:
            call[].dst = MemberMatrix(Int(slot[].eigenvalues.unsafe_ptr()), 1, len(slot[].eigenvalues))
        else:
            call[].dst = MemberMatrix(0, 0, 0)
    elif block == CSP_BLOCK_EVOKEDS:
        if len(slot[].evokeds) > 0 and k > 0:
            call[].dst = MemberMatrix(Int(slot[].evokeds.unsafe_ptr()), k, len(slot[].evokeds) // k)
        else:
            call[].dst = MemberMatrix(0, 0, 0)
    else:
        raise Error("member ABI: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = CSP_BLOCKS + 1


def _copy_words(addr: Int, count: Int) -> List[Float32]:
    var words = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=addr), count=count)
    return words^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = csp_estimator_name(slot[].kind())
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    var size = call[].x.rows * call[].x.cols
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or size != CSP_SCALARS:
            raise Error("member ABI: the " + estimator + " scalars block is four host float64 words (n_channels, "
                        + "rank, n_classes, k)")
        var given = _F64P(unsafe_from_address=call[].x.data)
        for i in range(CSP_SCALARS):  # small-loop(the four scalars)
            slot[].scalars[i] = given[i]
    elif block >= CSP_BLOCK_FILTERS and block <= CSP_BLOCK_EVOKEDS:
        if size > 0 and not call[].x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        var words = _copy_words(call[].x.data, size)
        if block == CSP_BLOCK_FILTERS:
            slot[].filters = words^
        elif block == CSP_BLOCK_PATTERNS:
            slot[].patterns = words^
        elif block == CSP_BLOCK_MEAN:
            slot[].mean = words^
        elif block == CSP_BLOCK_STD:
            slot[].std = words^
        elif block == CSP_BLOCK_EIGENVALUES:
            slot[].eigenvalues = words^
        else:
            slot[].evokeds = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("member ABI: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var c = slot[].channels()
    var r = slot[].rank()
    var k = slot[].k()
    # Xdawn (audit-new-csp): k = K nfilter filter rows, no mean_ / std_
    var xdawn = slot[].kind() == CSP_KIND_XDAWN
    var rows = k if xdawn else r
    var stats = 0 if xdawn else k
    if (c < 1 or r < 1 or k < 1 or len(slot[].filters) != rows * c or len(slot[].patterns) != rows * c
            or len(slot[].mean) != stats or len(slot[].std) != stats):
        raise Error("member ABI: a fitted " + estimator + " state needs its scalars, filters, patterns, mean and std "
                    + "blocks, of the fitted sizes")
    slot[].fitted = True


def _outputs(call: _Call) raises:
    """`call.out_cols` of transform ('average_power': k; 'csp_space': k T with T = x.cols / x.steps) and of
    inverse_transform (C k), with a fitted state (k from the fit) or without (k = n_components, C = x.steps: the
    fit to come; a rank the fit estimates can make k smaller, which the state answers after the fit)."""
    var asked = call[].flags
    var kind = CSP_KIND_CSP
    var ncomp = 4
    var into = CSP_INTO_POWER
    var k = -1
    var c = call[].x.steps
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_lookup(call[].state, False))
        kind = slot[].kind()
        ncomp = Int(slot[].words[CSP_W_NCOMP])
        into = slot[].into()
        if slot[].fitted:
            k = slot[].k()
            c = slot[].channels()
    elif call[].param_count >= CSP_PARAM_WORDS and call[].params:
        var p = _F64P(unsafe_from_address=call[].params)
        kind = Int(p[CSP_W_KIND])
        ncomp = Int(p[CSP_W_NCOMP])
        into = Int(p[CSP_W_TRANSFORM])
    if k < 0 and kind == CSP_KIND_XDAWN:
        raise Error("member ABI: an Xdawn transform has classes x nfilter rows, known after the fit: ask a fitted state")
    if k < 0:
        k = min(ncomp, c) if c > 0 else ncomp
    if asked == MEMBER_OP_TRANSFORM:
        if into == CSP_INTO_POWER:
            call[].out_cols = k
        else:
            var steps = call[].x.steps
            if steps < 1 or call[].x.cols % steps != 0:
                raise Error("member ABI: the width of transform_into='csp_space' is n_components x the times of X")
            call[].out_cols = k * (call[].x.cols // steps)
    elif asked == MEMBER_OP_INVERSE_TRANSFORM:
        if c < 1:
            raise Error("member ABI: the width of inverse_transform is the fitted channels x n_components")
        call[].out_cols = c * k
    else:
        member_unsupported(csp_estimator_name(kind), asked)
    call[].out_dtype = MEMBER_F32


def _new(call: _Call) raises:
    """MEMBER_OP_NEW: the parameter words checked and kept in a new state."""
    if call[].param_count != CSP_PARAM_WORDS or not call[].params:
        raise Error("member ABI: a CSP member takes " + String(CSP_PARAM_WORDS) + " parameter words")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[CSP_W_KIND])
    if Float64(kind) != source[CSP_W_KIND] or not csp_kind_published(kind):
        raise Error("member ABI: CSP member kind " + String(source[CSP_W_KIND]) + " is not published")
    var reg = Int(source[CSP_W_REG])
    if reg < 0 or reg >= CSP_REGS:
        raise Error("member ABI: CSP reg code " + String(reg) + " is not published")
    if reg == CSP_REG_FIXED and not (source[CSP_W_REG_VALUE] >= 0.0 and source[CSP_W_REG_VALUE] <= 1.0):
        raise Error("ValueError: 0 <= shrinkage <= 1 for covariance regularization.")
    if source[CSP_W_NCOMP] < 1.0:
        raise Error("ValueError: n_components must be a positive integer, got " + String(Int(source[CSP_W_NCOMP])))
    if Int(source[CSP_W_TRANSFORM]) == CSP_INTO_SPACE and Int(source[CSP_W_LOG]) != CSP_LOG_NONE:
        # MNE 1.13.2's words (checks/oracle_fixtures/signal_csp_refusal_texts.json log_with_csp_space; csp.json's
        # refuse_when carries the same text): was MNE 1.8's, left here when csp.json moved (1d28be5271)
        raise Error("TypeError: log must be an instance of None when transform_into is 'csp_space', got <class 'bool'>"
                    + " instead.")
    var rank = Int(source[CSP_W_RANK])
    if rank == 0 or rank < CSP_RANK_FULL:
        raise Error("ValueError: rank must be None, 'full', 'info' or a positive int, got " + String(rank))
    var words = List[Float64](length=CSP_PARAM_WORDS, fill=0.0)
    for index in range(CSP_PARAM_WORDS):  # small-loop(the ten parameter words)
        words[index] = source[index]
    call[].state = _mint(words^)


def _csp_member[DEVICE: Bool](operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _capabilities()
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
    if call[].row_index.rows > 0:
        raise Error("member ABI: a CSP member takes no row index (the caller gathers the epochs)")
    if operation == MEMBER_OP_FIT:
        _fit[DEVICE](slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        _transform[DEVICE](slot, call)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM:
        _inverse(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(csp_estimator_name(slot[].kind()), operation)
    return 0


def csp_member_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the SIGNAL_SPATIAL family (schema `MEMBER_ABI`) on the column DEVICE names."""
    try:
        var word = _csp_member[DEVICE](operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
