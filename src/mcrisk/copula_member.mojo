# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COPULA FAMILY (52) AS A MEMBER (lane N-RAND, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.1
row N-RAND): the five copulas of bindings/mojolearn/mcrisk.py (`GaussianCopula`, `StudentTCopula`, `ClaytonCopula`,
`GumbelCopula`, `FrankCopula`, after statsmodels.distributions.copula) as states of the C library made by name
(core/schema/copula.json), with no Python object and no table a Python image publishes.

ONE BODY. Every method is ONE request MC_COPULA of the family's table (mcrisk/api.mojo `McDriver.copula`), run by
the entry the Python door reaches on the same column: `mcrisk_host_v1` (mcrisk/host.mojo) in the CPU column's
library, `mcrisk_device_v1` (mcrisk/device.mojo, which takes the device-work lock) in a GPU column's. The door's
decisions before the request are mcrisk/copula_admit.mojo and mcrisk/mcrisk_run.mojo (the same checks and words), in
the door's order (bindings/mcrisk_native_door.mojo `_mc_copula` :595-708): the family and task's name, k_dim, the
`args` override, the raw parameter words (corr / df / theta), the observations or nobs, random_state, the request,
the positive-definite status. A copula has no fit and counts as fitted from construction (as in Python): its
parameters are checked at each call, as the door checks them, never at construction.

KINDS (NEW word 0 = the door's family code, mcrisk/copula.mojo COP_*): 0 Gaussian, 1 Student t, 2 Clayton, 3 Gumbel,
4 Frank. NEW WORDS (core/schema/copula.json): [1] k_dim, [2] corr's form (copula_admit COP_CORR_*), [3] a scalar
corr, [4] theta given, [5] theta, [6] df given, [7] df, [8] a corr array given, [9] its rows, [10] its cols, then its
float32 elements two per word (matrix_words). The state keeps them as given (copula_admit `CopulaGiven`).

METHODS (the door's tasks):
  rvs(nobs=1, args=(), random_state=None)  op TRANSFORM, X-less; option words [0] nobs, [1] [2] random_state
                                           (split32), [3] the args' count then the args (count_tail). RESULT
                                           `samples` (FAMILY, nobs x k_dim float32)
  logpdf(u, args=())                       op SCORE_SAMPLES; X = u (n x k_dim); dst float32 [n]
  pdf(u, args=())                          op PREDICT; the same
  cdf(u, args=())                          op DECISION (the Archimedean copulas only: Python's elliptical copulas
                                           have no cdf); the same
  fit_corr_param(data)                     op TRANSFORM query 0; X = data (n x k_dim); RESULT `param` (FAMILY+1,
                                           float64): 1 x 1 (theta, or a bivariate elliptical copula's one
                                           correlation: Python's float) or k_dim x k_dim (the correlation matrix)
`args` (option words: count, then the numbers) is statsmodels' override, FLAT on the C path (copula_admit
`copula_apply_override`). Python returns a float for one (k_dim,) point: a C X has rows, so one point is a 1-row X and
the answer one element.

SECOND BINARY: compiled into the C library only (it imports the library's column constant and names both column
entries); its state store is a process slot by name, `MojolearnCopulaMemberStoreV4` (core/member_store.mojo): a second C library has its own
store (a handle of the other library is refused by the generation check). The mcrisk entries it calls keep no state
but their device context slots (one per binding name, resolved by each library under its own name rule).

Cost (AGENTS.md "Care"): per call one store lookup under the store's lock, the parameter words (d x d, as the door
builds them), one output buffer for a RESULT method (the door allocates the returned Array once too) and one
request; the kernels are the family's (every host core, or the device). Nothing per observation here.
"""
from core.abi.abi_reads import MEMBER_READS_UNFITTED, MEMBER_READS_RESULT_THERE
from std.memory import ArcPointer
from core.abi.abi_core import MEMBER_GIL_FREE, MEMBER_HOME_HANDOFF
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_PREDICT, MEMBER_OP_DECISION, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_PREDICT, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE_SAMPLES,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_HOME_HOST, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_residency import (
    MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_X_QUERY, MEMBER_DEVICE_DST_PREDICT,
)
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_new, member_handoff_read, member_handoff_route, member_x_word
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.cluster_member_words import member_words_take_f32
from mcrisk.api import McDriver
from mcrisk.host import mcrisk_host_v1
from mcrisk.device import mcrisk_device_v1
from mcrisk.copula import COP_RVS, COP_LOGPDF, COP_PDF, COP_CDF, COP_FIT
from mcrisk.mcrisk_run import (
    mcrisk_copula_name, mcrisk_copula_elliptical, mcrisk_copula_where, mcrisk_copula_check_dims,
    mcrisk_copula_check_nobs, mcrisk_copula_rows, mcrisk_copula_out, mcrisk_check_positive_definite,
)
from mcrisk.copula_admit import (
    CopulaGiven, copula_apply_override, copula_raw_words, copula_empty_text, copula_fit_shape, COP_CORR_MATRIX,
)

# ---- NEW words
comptime COPULA_W_KIND = 0
comptime COPULA_W_K_DIM = 1
comptime COPULA_W_CORR_FORM = 2
comptime COPULA_W_CORR = 3
comptime COPULA_W_THETA_GIVEN = 4
comptime COPULA_W_THETA = 5
comptime COPULA_W_DF_GIVEN = 6
comptime COPULA_W_DF = 7
comptime COPULA_W_MATRIX = 8   # [8] given, [9] rows, [10] cols, then the float32 elements two per word
comptime COPULA_WORDS = 11

# ---- option words
comptime COPULA_O_NOBS = 0
comptime COPULA_O_SEED = 1      # rvs: [1] [2] random_state (split32)
comptime COPULA_O_RVS_ARGS = 3  # rvs: [3] the args' count, then the args
comptime COPULA_O_ARGS = 0      # logpdf / pdf / cdf: [0] the args' count, then the args

# ---- queries and blocks
comptime COPULA_Q_FIT = 0                              # fit_corr_param: TRANSFORM query 0
comptime COPULA_BLOCK_SAMPLES = MEMBER_BLOCK_FAMILY      # rvs: nobs x k_dim float32
comptime COPULA_BLOCK_PARAM = MEMBER_BLOCK_FAMILY + 1    # fit_corr_param: float64, 1 x 1 or k_dim x k_dim
comptime COPULA_BLOCK_COUNT = 2

# No finite scan of the observations anywhere: Python passes them as given (a point outside the open unit cube, NaN
# included, has density NaN). The C host surface makes no scan for this family (core/member_host_surface.mojo
# `member_host_admit` has no COPULA row: NaN is data, as the SCALER row says), so no flag is needed to skip one.
# MEMBER_CAN_TEST_ROWS is NOT set: it states that the entry refuses non-finite rows itself, which a copula does not
# (lane AUDIT-P3-N-RAND: the lane set it "to stop callers scanning", a false statement of the entry).
comptime _CAP_ELLIPTICAL = (MEMBER_CAN_TRANSFORM | MEMBER_CAN_PREDICT | MEMBER_CAN_SCORE_SAMPLES | MEMBER_CAN_EXPORT)
comptime _CAP_ARCHIMEDEAN = _CAP_ELLIPTICAL | MEMBER_CAN_DECISION
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


# ---------------------------------------------------------------- the state store


struct CopulaSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var d: Int
    var given: CopulaGiven
    var samples: List[Float32]
    var samples_rows: Int
    #: the last rvs' points of a GPU library, in a slot in `samples`' place, freed with the last copy of this list, or when they
    #: are brought home (`_export`)
    var left: List[ArcPointer[MemberLeft]]
    var param: List[Float64]
    var param_rows: Int
    var param_cols: Int

    def __init__(out self):
        self.kind = 0
        self.d = 0
        self.given = CopulaGiven()
        self.samples = List[Float32]()
        self.samples_rows = 0
        self.left = List[ArcPointer[MemberLeft]]()
        self.param = List[Float64]()
        self.param_rows = 0
        self.param_cols = 0


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as CopulaStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state is
# freed after the unlock). V3: the store became MemberStoreTable[CopulaSlot] (generation / live moved from the slot to
# the store's cell); name and version moved together. V4 (lane w1332): the slot holds draws left on the device (`left`).
comptime _STORE = MemberStore[CopulaSlot, "MojolearnCopulaMemberStoreV4", 4, "COPULA", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[CopulaSlot, MutUntrackedOrigin]


def _mint(var slot_in: CopulaSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_in^)


# ---------------------------------------------------------------- words


def _word(address: Int, count: Int, k: Int, default: Float64) -> Float64:
    if address == 0 or k < 0 or k >= count:
        return default
    return _F64P(unsafe_from_address=address)[unsafe_offset=k]


from core.member_call_words import member_option_span as _options


def _args(address: Int, count: Int, at: Int) raises -> List[Float64]:
    """`args` (count_tail at word `at`): its numbers, in order; () when not given."""
    var n = Int(_word(address, count, at, 0.0))
    var args = List[Float64](capacity=max(n, 0))
    if n <= 0:
        return args^
    if at + n >= count:
        raise Error("mojolearn: internal error (please report it): a COPULA call's args words are short")
    for k in range(n):  # small-loop(the override's numbers: 1 to k_dim * k_dim + 1, once per call)
        args.append(_F64P(unsafe_from_address=address)[unsafe_offset=at + 1 + k])
    return args^


def _driver() -> McDriver:
    """This library's column's mcrisk table (the Python door's binding of the same column)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return McDriver(mcrisk_host_v1)
    else:
        return McDriver(mcrisk_device_v1)


# ---------------------------------------------------------------- one task


def _task(slot: _SlotPtr, call: _CallPtr, task: Int) raises:
    """One copula task in the door's order (module note). rvs and the fit write the slot's blocks (read as the
    call's RESULT); the densities and cdf write the caller's dst (n float32)."""
    var family = slot[].kind
    var where = mcrisk_copula_where(family, task)
    var elliptical = mcrisk_copula_elliptical(family)
    var d = slot[].d
    var o = _options(call)
    mcrisk_copula_check_dims(family, task, d, where)
    var g = slot[].given.copy()
    var args = _args(o[0], o[1], COPULA_O_RVS_ARGS if task == COP_RVS else COPULA_O_ARGS)
    copula_apply_override(family, d, args, g, where)
    var raw = copula_raw_words(family, task, d, g, where)
    var n = 0
    var data = 0
    if task == COP_RVS:
        n = Int(_word(o[0], o[1], COPULA_O_NOBS, 1.0))
        mcrisk_copula_check_nobs(n, where)
    else:
        var x = call[].x
        var name = String("data") if task == COP_FIT else String("u")
        var rows = x.rows if x.rows > 0 else 0
        var cols = x.cols if x.cols > 0 else 0
        if rows == 0 or cols == 0 or x.data == 0:
            raise Error(copula_empty_text(name, rows, cols))
        if x.home != MEMBER_HOME_HOST or x.dtype != MEMBER_F32 or x.stride != x.cols or x.offset != 0:
            raise Error("TypeError: a COPULA member reads " + name + " as a dense float32 host view")
        var shape: List[Int] = [rows, cols]
        n = mcrisk_copula_rows(shape, d, task, where).n
        data = x.data
    var seed = UInt64(0)
    if task == COP_RVS:
        var lo = UInt64(Int(_word(o[0], o[1], COPULA_O_SEED, 0.0))) & UInt64(0xFFFFFFFF)
        var hi = UInt64(Int(_word(o[0], o[1], COPULA_O_SEED + 1, 0.0))) & UInt64(0xFFFFFFFF)
        seed = (hi << 32) | lo
    var out = mcrisk_copula_out(task, elliptical, n, d)
    var dst = 0
    if task == COP_RVS:
        # (a GPU library draws into a slot: `_export` answers it to a caller that keeps answers there, and brings it home, the
        # one download there always was, for any other)
        var stays = n * d > 0 and member_handoff_route(call[].route)
        slot[].left = List[ArcPointer[MemberLeft]]()
        slot[].samples = List[Float32](length=0 if stays else n * d, fill=Float32(0))  # zeros, as the door's admitted_zeros
        slot[].samples_rows = n
        if stays:
            slot[].left.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, d))))
            dst = member_x_word(slot[].left[0][].slot.view())
        else:
            dst = Int(slot[].samples.unsafe_ptr())
    elif task == COP_FIT:
        slot[].param = List[Float64](length=out.rows * (out.cols if out.cols > 0 else 1), fill=0.0)
        dst = Int(slot[].param.unsafe_ptr())
    else:
        var view = call[].dst
        if view.rows != n or view.home != MEMBER_HOME_HOST or view.dtype != MEMBER_F32 or (view.rows > 0 and (
                view.stride != view.cols or view.offset != 0)):
            raise Error("ValueError: " + where + ": the output is a dense float32 host vector of " + String(n)
                        + " rows (one per observation)")
        dst = view.data
    var status = List[Int32](length=1, fill=Int32(0))
    var a: Array[Int, 4] = [Int(raw.unsafe_ptr()), data, dst, Int(status.unsafe_ptr())]
    var p: Array[Int, 7] = [family, task, n, d, Int(seed & UInt64(0xFFFFFFFF)), Int(seed >> 32), len(raw)]
    var failed = _driver().copula(a, p)
    _ = len(raw)  # read by the request through its address: named past the call
    _ = len(status)
    mcrisk_check_positive_definite(failed, "corr", where)
    if task == COP_FIT:
        # the door's PACK (:690-703): theta, a bivariate elliptical fit's one correlation, or the matrix
        var shape = copula_fit_shape(family, d)
        if shape.first >= 0:
            var word = slot[].param[shape.first]
            slot[].param = List[Float64](length=1, fill=word)
        slot[].param_rows = shape.rows
        slot[].param_cols = shape.cols


# ---------------------------------------------------------------- the entry


def _new(call: _CallPtr) raises:
    """NEW from the schema's words (module note): the parameters as given, checked at each call (the door's
    stage)."""
    if call[].param_count < COPULA_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a COPULA member takes " + String(COPULA_WORDS) + " words")
    var at = call[].params
    var count = call[].param_count
    var kind = Int(_word(at, count, COPULA_W_KIND, -1.0))
    if kind < 0 or kind > 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown COPULA member kind " + String(kind))
    var slot = CopulaSlot()
    slot.kind = kind
    slot.d = Int(_word(at, count, COPULA_W_K_DIM, 2.0))
    slot.given.corr_form = Int(_word(at, count, COPULA_W_CORR_FORM, 0.0))
    slot.given.corr_scalar = _word(at, count, COPULA_W_CORR, 0.0)
    slot.given.theta_given = _word(at, count, COPULA_W_THETA_GIVEN, 0.0) != 0.0
    slot.given.theta = _word(at, count, COPULA_W_THETA, 0.0)
    slot.given.df_given = _word(at, count, COPULA_W_DF_GIVEN, 0.0) != 0.0
    slot.given.df = _word(at, count, COPULA_W_DF, 0.0)
    if slot.given.corr_form == COP_CORR_MATRIX and _word(at, count, COPULA_W_MATRIX, 0.0) != 0.0:
        var rows = Int(_word(at, count, COPULA_W_MATRIX + 1, 0.0))
        var cols = Int(_word(at, count, COPULA_W_MATRIX + 2, 0.0))
        if rows < 0 or cols < 0 or COPULA_WORDS + (rows * cols + 1) // 2 > count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a COPULA member's corr words are short")
        slot.given.corr = member_words_take_f32(at, COPULA_WORDS, rows * cols)
        slot.given.corr_rows = rows
        slot.given.corr_cols = cols
    call[].state = _mint(slot^)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block (module note); the slot owns the words until this state's next call or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= COPULA_BLOCK_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a COPULA member has " + String(COPULA_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_FAMILY + block
    if block == COPULA_BLOCK_SAMPLES and len(slot[].left) > 0 and call[].dst.home == MEMBER_HOME_HANDOFF:
        call[].dst = slot[].left[0][].slot.view()
    elif block == COPULA_BLOCK_SAMPLES:
        if len(slot[].left) > 0:  # (brought home once, counted)
            slot[].samples = List[Float32](length=slot[].samples_rows * slot[].d, fill=Float32(0))
            member_handoff_read(slot[].left[0][].slot, Int(slot[].samples.unsafe_ptr()))
            slot[].left = List[ArcPointer[MemberLeft]]()
        call[].dst = MemberMatrix(Int(slot[].samples.unsafe_ptr()), slot[].samples_rows, slot[].d, MEMBER_F32)
    elif block == COPULA_BLOCK_PARAM:
        call[].dst = MemberMatrix(Int(slot[].param.unsafe_ptr()), slot[].param_rows, slot[].param_cols, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a COPULA member has no block " + String(block))
    call[].block = block
    call[].out_cols = COPULA_BLOCK_COUNT


def _capabilities(kind: Int) -> Int:
    return _CAP_ELLIPTICAL if mcrisk_copula_elliptical(kind) else _CAP_ARCHIMEDEAN


def _copula_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_UNFITTED | MEMBER_READS_RESULT_THERE
        if call[].state == 0:
            return _CAP_ARCHIMEDEAN  # the family's union
        # (the observations are read in a hand-off slot by every method that takes them, fit_corr_param's query among them,
        # and the densities and the distribution function left in one: mcrisk/device_run.mojo `mcrisk_copula_device`)
        return _capabilities(_SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].kind) | (
            MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_X_QUERY | MEMBER_DEVICE_DST_PREDICT
            if member_handoff_route(call[].route) else 0)
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        var asked = call[].flags
        if asked == MEMBER_OP_SCORE_SAMPLES or asked == MEMBER_OP_PREDICT or asked == MEMBER_OP_DECISION:
            call[].out_cols = 1  # one density / distribution value per observation, float32
            call[].out_dtype = MEMBER_F32
            return 0
        raise Error("NotImplementedError: mojolearn core: a COPULA member's rvs and fit_corr_param outputs are "
                    + "data-sized: call the method with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and query == -1:
        _task(slot, call, COP_RVS)
    elif operation == MEMBER_OP_TRANSFORM and query == COPULA_Q_FIT:
        _task(slot, call, COP_FIT)
    elif operation == MEMBER_OP_SCORE_SAMPLES and query == -1:
        _task(slot, call, COP_LOGPDF)
    elif operation == MEMBER_OP_PREDICT and query == -1:
        _task(slot, call, COP_PDF)
    elif operation == MEMBER_OP_DECISION and query == -1 and not mcrisk_copula_elliptical(kind):
        _task(slot, call, COP_CDF)
    else:
        member_unsupported(mcrisk_copula_name(kind), operation)
    return 0


def copula_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the COPULA family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _CallPtr(unsafe_from_address=address)
        # (no test of an X in a slot: a point outside the open unit cube, a NaN among them, has density NaN)
        var handed = MemberHanded(call, operation, "COPULA", True, False, True)
        var word = 0
        try:
            var left = MemberHandedDst(call, operation)
            try:
                left.open_slot(call)
                word = _copula_member(operation, address)
            finally:
                left.close(call)
        finally:
            handed.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock, the mcrisk entries are API tables published once, the context (mcrisk/device_run.mojo
            # `mcrisk_ctx`, the session's queue) is published once and used under the device-work lock. No other state is
            # reached. So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
