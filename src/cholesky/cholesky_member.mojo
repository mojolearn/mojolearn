# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Cholesky as a MEMBER of family 38 Cholesky (core/member_abi.mojo; lane typed-core-L5, wave 5).

One entry, `cholesky_member_v2`, named by the member route rows of both columns: a GPU route's `entry` is the GP
operations entry (it links every cholesky kernel), the CPU route's the linalg entry. FIT and PREDICT are the
old door's `_chol_fit` / `_chol_solve` RUN, moved unchanged: on the GP route one `GPDriver.chol_factor` /
`chol_solve` through `route.entry` (the GP operations entry), on the CPU route one call of
LIN_OP_CHOL_FACTOR / LIN_OP_CHOL_SOLVE through the linalg table's connected record (`neural_descriptor_record_call`,
under the record's workspace lease, as `neural_descriptor_execute` makes it). The same entries on the same words:
the bits are the door's.

Kinds: 0 Cholesky (the only one).

MEMBER_OP_NEW parameters (4 Float64 words), each resolved by the caller's UNPACK as the old door did:
  [0] kind (0)  [1] the image: 1 the GP table (`route.entry`), 0 the linalg CPU table
  [2] the linalg table's record id (`neural_descriptor_provider_id` of the connected provider, an address the
      caller's plan pins; 0 on the GP route)
  [3] jitter: the parameter as a float, or the profile's ridge for `jitter=None` (read from the same table)

The caller makes every refusal in the class's words before the call (square A; B's rank, rows and columns; the
fitted words). The linalg record's operation admission (`neural_descriptor_record_admit`, which counts the call) is
made by the caller under the GIL, as `neural_descriptor_execute` made it, before the member call.

FIT: x = A, n x n float32 dense host. PREDICT (`Cholesky.solve`): x = B, n x nrhs float32 (a 1-D B is n x 1), dst
the caller's n x nrhs float32 output. Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
`MEMBER_BLOCK_SCALARS` float64 1 x 5 [n, info_, nb_, logdet, jitter_]; `MEMBER_BLOCK_FAMILY` (64) float32 n x n,
L_. A failed factor (info != 0) is a fitted state: its solve refuses in the entry's words, as before.

LIFETIME: the state owns L (the entry writes it there); nothing points into a fit buffer after FIT. THE GIL:
MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was MEMBER_GIL_DOOR: the door released the GIL around the same calls):
the store has its own lock; the providers' calls go through `neural_descriptor_record_call` (an exclusive workspace
lease, no counter, the device-work lock); the pinned download stage (cholesky/estimator.mojo CHOL_STAGE) has its lock
word; the GP_CHOL_LOAD copies are heap owners of this call. So its C calls take no process lock. The fitted state is
OWNED here, in a process-wide store of fixed chunks (the core/manifold_member.mojo form). Both images compile this
file; the store is one process slot by name, so the copies share it. SERIAL BY NATURE here: the store's bookkeeping
and the block copies of an import; the factor and the solve are the entries' own parallel work.
"""
from std.memory import ArcPointer, unsafe_memcpy, bitcast
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_GIL_FREE, MEMBER_IGNORES_Y, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT  # lane w1132b
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_new, member_handoff_read, member_handoff_route, member_x_word
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft, member_call_at
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from gaussian_process.gp_native_api import GPDriver, GPCholFactorRequest, GPCholSolveRequest
from core.neural_descriptor_run import neural_descriptor_record_call
from x_decomp.linalg_ops_lowbit_run import LIN_OP_CHOL_FACTOR, LIN_OP_CHOL_SOLVE, LIN_OP_ON_LOADED, LIN_OP_CHOL_JITTER

comptime CHOLESKY_KIND = 0
comptime CHOLESKY_PARAM_COUNT = 4
comptime CHOLESKY_IMAGE_WORD = 1
comptime CHOLESKY_RECORD_WORD = 2
comptime CHOLESKY_JITTER_WORD = 3
comptime CHOLESKY_SCALAR_COUNT = 5
comptime CHOLESKY_BLOCK_FACTOR = MEMBER_BLOCK_FAMILY
# lane XG-A, wave 7b (the GIL-window decision, option (a)): family-local `call.flags` bit (2^47; read by this
# member only). FIT / PREDICT with it set: `call.block` is a two-phase handle the caller's load answered on this
# state's table, with the GIL held (GP_CHOL_LOAD: A for the factor, L and B for the solve; or the linalg CPU table's
# LIN_OP_LOAD: L and B for the solve), and the member runs the table's loaded form on it (GP_CHOL_FACTOR_LOADED,
# GP_CHOL_SOLVE_LOADED, LIN_OP_ON_LOADED). The caller frees the handle (GP_CHOL_FREE / LIN_OP_FREE) after the call
# and on every refusal. Not set: the one-call entries, unchanged.
comptime CHOLESKY_X_LOADED = 140737488355328
#: profile_jitter() (lane lack-a; bindings/mojolearn/_cholesky_impl.py:165 `family_chol_profile_jitter`): PREDICT with
#: MEMBER_FAMILY_QUERY and this `call.block`, no X, fitted or not: the profile's fixed ridge (the value jitter=None
#: uses) read from the state's own table into `call.value`, as the door's `_chol_jitter`
#: (bindings/linalg_native_door.mojo:323): GP_CHOL_JITTER of the GP table, LIN_OP_CHOL_JITTER of the linalg record.
comptime CHOLESKY_QUERY_PROFILE_JITTER = MEMBER_BLOCK_FAMILY + 1

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    | MEMBER_GIL_FREE | MEMBER_IGNORES_Y)
comptime _EST = "Cholesky"


struct CholeskyMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var params: List[Float64]
    var scalars: List[Float64]      # CHOLESKY_SCALAR_COUNT words once fitted (or imported)
    var factor: List[Float32]       # n x n
    var factor_rows: Int            # rows of an imported factor block (checked at DONE)
    # (lane w1144) the factor of a fit given A in a hand-off slot, in a slot of the state's own, which every solve over slots
    # reads; none for every other fit. `factor` is then empty until a host reader asks (`_factor_host`)
    var there: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.there = List[ArcPointer[MemberLeft]]()
        self.fitted = False
        self.params = List[Float64]()
        self.scalars = List[Float64]()
        self.factor = List[Float32]()
        self.factor_rows = 0


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# CholeskyMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists are freed after the unlock). V3: the store became
# MemberStoreTable[CholeskyMemberSlot] (generation / live moved from the slot to the store's cell); name and version
# moved together. V4 (lane w1144): the slot gained `there` (a factor kept on the device).
comptime _STORE = MemberStore[CholeskyMemberSlot, "MojolearnCholeskyMemberStoreV4", 4, "Cholesky", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[CholeskyMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(words: _F64P, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock)."""
    var state = CholeskyMemberSlot()
    var params = List[Float64](length=count, fill=0.0)
    for i in range(count):  # small-loop(params: the four NEW words)
        params[i] = words[unsafe_offset=i]
    state.params = params^
    return _STORE.mint(state^)


def _dense(view: MemberMatrix, what: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a Cholesky member reads " + what + " as a dense host float32 view")


def _whole(call: _CallPtr) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a Cholesky member reads whole host views (no row or column index)")


def _f64_bits(value: Float64) -> Int:
    """A binary64 value as its bit pattern in the linalg table's integer span (exact; the door's `_f64_bits`)."""
    return Int(bitcast[DType.int64](value))


def _gp(slot: _SlotPtr) -> Bool:
    return slot[].params[CHOLESKY_IMAGE_WORD] != 0.0


def _record(slot: _SlotPtr) -> Int:
    return Int(slot[].params[CHOLESKY_RECORD_WORD])


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    """The old `_chol_fit`'s RUN: factor A + jitter * I into the state's L (zero-filled, as the door's
    `family_array`) and the four scalar words (info, nb, logdet, jitter) the entry writes."""
    _whole(call)
    if call[].weights.rows > 0:
        raise Error("TypeError: a Cholesky member takes no sample_weight")
    if call[].fit_output != 0:
        member_unsupported(_EST, call[].fit_output)
    _dense(call[].x, "A")
    var n = call[].x.rows
    if call[].x.cols != n:
        # (2026-12-16: a caller's non-square A is the user's error, in the user's words; it said "member ABI")
        raise Error("ValueError: mojolearn Cholesky: A must be square, got " + String(n) + " rows and "
                    + String(call[].x.cols) + " columns")
    var jitter = slot[].params[CHOLESKY_JITTER_WORD]
    slot[].fitted = False
    var loaded = (call[].flags & CHOLESKY_X_LOADED) != 0
    # (lane w1144) A in a hand-off slot: its factor stays on the device too
    var there = List[ArcPointer[MemberLeft]]()
    var factor = List[Float32]()
    var l_addr = 0
    if call[].x.data < 0 and _gp(slot) and not loaded:
        there.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, n))))
        l_addr = member_x_word(there[0][].slot.view())
    else:
        factor = List[Float32](length=max(n * n, 1), fill=Float32(0.0))
        l_addr = Int(factor.unsafe_ptr())
    # info, nb, logdet, jitter -- in that order.
    var words = List[Float64](length=4, fill=0.0)
    var a_addr = call[].x.data
    var s_addr = Int(words.unsafe_ptr())
    var info = 0
    if loaded and _gp(slot):
        # lane XG-A, wave 7b: A was copied by the caller's GP_CHOL_LOAD with the GIL held
        info = GPDriver(call[].route.entry.call).chol_factor_loaded(
            call[].block, GPCholFactorRequest(a_addr, l_addr, s_addr, n, jitter))
    elif loaded:
        raise Error("mojolearn: internal error (please report it): the Cholesky factor on the linalg CPU table takes no loaded handle")
    elif _gp(slot):
        info = GPDriver(call[].route.entry.call).chol_factor(GPCholFactorRequest(a_addr, l_addr, s_addr, n, jitter))
    else:
        info = neural_descriptor_record_call(_record(slot), LIN_OP_CHOL_FACTOR, [a_addr, l_addr, s_addr],
                                             [n, _f64_bits(jitter)], List[Float64]())
    var scalars = List[Float64](length=CHOLESKY_SCALAR_COUNT, fill=0.0)
    scalars[0] = Float64(n)
    scalars[1] = Float64(info)
    scalars[2] = Float64(Int(words[1]))
    scalars[3] = words[2]
    scalars[4] = words[3]
    _ = words^  # written through its address above
    slot[].scalars = scalars^
    slot[].factor = factor^
    slot[].there = there^
    slot[].factor_rows = n
    slot[].fitted = True


def _factor_host(slot: _SlotPtr) raises -> Int:
    """The factor's host words, for a reader on the host (L_, a saved model, a solve over host words): those of a slot
    brought home at the first such read, once a fit, counted; the solves over slots go on reading the slot. One compare
    for a state whose fit left them on the host."""
    if len(slot[].there) > 0 and len(slot[].factor) == 0:
        var home = List[Float32](length=slot[].factor_rows * slot[].factor_rows, fill=Float32(0.0))
        member_handoff_read(slot[].there[0][].slot, Int(home.unsafe_ptr()))
        slot[].factor = home^
    return Int(slot[].factor.unsafe_ptr())


def _solve_b_shape(n: Int, rows: Int, nrhs: Int) raises:
    """B's shape against the factor's `n`, in the deleted door's order and words: its rows (old
    bindings/linalg_native_door.mojo:548-550; audit deleted-doors-audit), then at least one column (:551-552). ONE body
    for the solve and the RESULT path's sizing of an n x 0 B (owed-core audit: the sizing refused the column before
    the rows). Two compares per solve, as before."""
    if rows != n:
        raise Error("ValueError: mojolearn Cholesky: B has " + String(rows) + " rows, the factor is "
                    + String(n) + " x " + String(n))
    if nrhs < 1:
        raise Error("ValueError: mojolearn Cholesky: B must have at least one column")


def _solve(slot: _SlotPtr, call: _CallPtr) raises:
    """The old `_chol_solve`'s RUN: A X = B from the state's factor and its fitted words (info passed through, so
    the entry refuses a failed factor by name, as before), into the caller's dst."""
    if not slot[].fitted:
        # scikit-learn's NotFittedError, as every other estimator's method before fit (it was a ValueError)
        raise Error("NotFittedError: This Cholesky instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using solve.")
    _whole(call)
    _dense(call[].x, "B")
    _dense(call[].dst, "the output buffer")
    var n = Int(slot[].scalars[0])
    var nrhs = call[].x.cols
    _solve_b_shape(n, call[].x.rows, nrhs)
    if call[].dst.rows != n or call[].dst.cols != nrhs:
        raise Error("ValueError: the output buffer has B's shape, (" + String(n) + ", " + String(nrhs) + "); got ("
            + String(call[].dst.rows) + ", " + String(call[].dst.cols) + ")")
    var info = Int(slot[].scalars[1])
    var nb = Int(slot[].scalars[2])
    var logdet = slot[].scalars[3]
    var jitter = slot[].scalars[4]
    # (lane w1144) the state's own slot for a solve that reads B or leaves X in one (cholesky/estimator.mojo
    # `cholesky_solve_given`); the host words otherwise
    var l_addr = 0
    if len(slot[].there) > 0 and (call[].x.data < 0 or call[].dst.data < 0):
        l_addr = member_x_word(slot[].there[0][].slot.view())
    else:
        l_addr = _factor_host(slot)
    if (call[].flags & CHOLESKY_X_LOADED) != 0:
        # lane XG-A, wave 7b: L and B were copied by the caller's load with the GIL held; the solve runs on them
        if _gp(slot):
            _ = GPDriver(call[].route.entry.call).chol_solve_loaded(
                call[].block, GPCholSolveRequest(l_addr, call[].x.data, call[].dst.data, n, nrhs, info, nb, logdet,
                                                 jitter))
        else:
            _ = neural_descriptor_record_call(_record(slot), LIN_OP_ON_LOADED,
                                              [call[].block, l_addr, call[].x.data, call[].dst.data],
                                              [LIN_OP_CHOL_SOLVE, n, nrhs, info, nb, _f64_bits(logdet),
                                               _f64_bits(jitter)], List[Float64]())
    elif _gp(slot):
        _ = GPDriver(call[].route.entry.call).chol_solve(GPCholSolveRequest(l_addr, call[].x.data, call[].dst.data,
                                                                            n, nrhs, info, nb, logdet, jitter))
    else:
        _ = neural_descriptor_record_call(_record(slot), LIN_OP_CHOL_SOLVE, [l_addr, call[].x.data, call[].dst.data],
                                          [n, nrhs, info, nb, _f64_bits(logdet), _f64_bits(jitter)], List[Float64]())


def _profile_jitter(slot: _SlotPtr, call: _CallPtr) raises:
    """CHOLESKY_QUERY_PROFILE_JITTER: the profile's fixed ridge of the state's table into `call.value` (one table call,
    once per ask; no fit needed, as the Python method)."""
    if call[].x.rows > 0:
        raise Error("TypeError: Cholesky.profile_jitter() takes no X")
    if _gp(slot):
        call[].value = GPDriver(call[].route.entry.call).chol_jitter()
        return
    var word = List[Float64](length=1, fill=0.0)
    _ = neural_descriptor_record_call(_record(slot), LIN_OP_CHOL_JITTER, [Int(word.unsafe_ptr())], List[Int](),
                                      List[Float64]())
    call[].value = word[0]
    _ = word^  # written through its address above


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This Cholesky instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Cholesky member has two fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else CHOLESKY_BLOCK_FACTOR
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, CHOLESKY_SCALAR_COUNT, MEMBER_F64)
    elif block == CHOLESKY_BLOCK_FACTOR:
        call[].dst = MemberMatrix(_factor_host(slot), slot[].factor_rows, slot[].factor_rows)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Cholesky member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 2


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    if call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != CHOLESKY_SCALAR_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Cholesky scalars block is " + String(CHOLESKY_SCALAR_COUNT)
                + " host float64 words")
        var source = _F64P(unsafe_from_address=call[].x.data)
        var scalars = List[Float64](length=CHOLESKY_SCALAR_COUNT, fill=0.0)
        for i in range(CHOLESKY_SCALAR_COUNT):  # small-loop(the five fitted scalars)
            scalars[i] = source[unsafe_offset=i]
        slot[].fitted = False
        slot[].scalars = scalars^
    elif call[].block == CHOLESKY_BLOCK_FACTOR:
        _dense(call[].x, "a fitted block")
        if call[].x.rows != call[].x.cols:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Cholesky factor block is n x n")
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        slot[].factor = words^
        slot[].there = List[ArcPointer[MemberLeft]]()
        slot[].factor_rows = call[].x.rows
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Cholesky member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != CHOLESKY_SCALAR_COUNT or slot[].factor_rows != Int(slot[].scalars[0]):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Cholesky state needs its scalars and its n x n factor")
    slot[].fitted = True


def _cholesky_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # (lane w1132b) A, the right-hand sides and the solution in hand-off slots: the GP table's two entries copy the
        # words into buffers of their own and test them there; the state keeps the factor, never A
        return _CAPABILITIES | ((MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT)
                                if member_handoff_route(call[].route) else 0)
    if operation == MEMBER_OP_NEW:
        if call[].param_count != CHOLESKY_PARAM_COUNT or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Cholesky member takes four parameters (kind, the image, the linalg "
                + "record, jitter)")
        var words = _F64P(unsafe_from_address=call[].params)
        if words[unsafe_offset=0] != Float64(CHOLESKY_KIND):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown Cholesky member kind")
        if words[unsafe_offset=CHOLESKY_IMAGE_WORD] == 0.0 and words[unsafe_offset=CHOLESKY_RECORD_WORD] == 0.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Cholesky member on the linalg CPU table needs its record")
        call[].state = _mint(words, CHOLESKY_PARAM_COUNT)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # solve's dst: one float32 column per right-hand side, which only the caller's B knows. lane fix-conv-ab (C
        # smoke round 1, fam2e_cholesky_solve_residual: "a Cholesky member has no operation 8"): the sizing caller
        # (core/member_host_door.mojo `member_host_call_result`, a solve asked with its outputs in a RESULT) hands B's
        # extents in call.x, so a plain solve asked WITH B is sized n x nrhs (rows: B's, the core's default); without
        # B, or for a query, it stays unsized. Once per call, no state read
        if call[].flags == MEMBER_OP_PREDICT and call[].x.cols >= 1:
            call[].out_cols = call[].x.cols
            call[].out_dtype = MEMBER_F32
            call[].classes = 0
            return 0
        if call[].flags == MEMBER_OP_PREDICT and call[].x.rows >= 1:
            # lane owed-core (fix-conv-ab-AUDIT doubt 1): a B of rows and NO column (n x 0) is refused in `_solve`'s
            # words (the door's :551-552), which the solve would give; it answered "a Cholesky member has no
            # operation 8" because the sizing ran first. One compare more for a refused sizing only. Owed-core audit:
            # in `_solve`'s ORDER (not fitted, then B's rows, then its columns: `_solve_b_shape`); it refused the column
            # first, so a 5 x 0 B on a 3 x 3 factor, or an unfitted state, got the wrong words
            var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            if not held[].fitted:
                raise Error("NotFittedError: This Cholesky instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using solve.")
            _solve_b_shape(Int(held[].scalars[0]), call[].x.rows, call[].x.cols)
            raise Error("ValueError: mojolearn Cholesky: B must have at least one column")  # (unreached: cols is 0)
        member_unsupported(_EST, operation)
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        if call[].block != CHOLESKY_QUERY_PROFILE_JITTER:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Cholesky member has no query " + String(call[].block))
        _profile_jitter(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _solve(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_EST, operation)
    return 0


def cholesky_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of Cholesky (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, _EST, True, True)  # (one compare for a host matrix)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            left.refuse(_EST, False, (call[].flags & MEMBER_FAMILY_QUERY) != 0)
            left.open_slot(call)
            word = _cholesky_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
