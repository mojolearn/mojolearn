# SPDX-License-Identifier: Apache-2.0
"""Cholesky as a MEMBER of family 38 Cholesky (core/member_abi.mojo; lane typed-core-L5, wave 5).

One entry, `cholesky_member_v2`, published by the two images an estimator's binding route names (the old door,
bindings/linalg_native_door.mojo `_chol_image`): the GP device image `_mojolearn_gp` for its GPU vendor (its GP table
links every cholesky kernel) and the linalg CPU image `_mojolearn_linalg_host`, vendor 0. FIT and PREDICT are the
old door's `_chol_fit` / `_chol_solve` RUN, moved unchanged: on the GP route one `GPDriver.chol_factor` /
`chol_solve` through `route.entry` (the image's published GP table, `gp_table_resolve`), on the CPU route one call of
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
from std.sys.info import size_of
from std.memory import unsafe_memcpy, bitcast
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_GIL_FREE, MEMBER_IGNORES_Y,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_families import MEMBER_FAMILY_CHOLESKY
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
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
    var generation: Int
    var live: Bool
    var fitted: Bool
    var params: List[Float64]
    var scalars: List[Float64]      # CHOLESKY_SCALAR_COUNT words once fitted (or imported)
    var factor: List[Float32]       # n x n
    var factor_rows: Int            # rows of an imported factor block (checked at DONE)

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.fitted = False
        self.params = List[Float64]()
        self.scalars = List[Float64]()
        self.factor = List[Float32]()
        self.factor_rows = 0


struct CholeskyMemberStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[CholeskyMemberSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[CholeskyMemberSlot]]()
        self.free = List[Int]()
        self.count = 0


# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime _STORE = SharedSlot[CholeskyMemberStore, "MojolearnCholeskyMemberStoreV2", 2]
comptime _SlotPtr = MutPointer[CholeskyMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock; a chunk's buffer never grows.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[CholeskyMemberSlot]()


def _mint(words: _F64P, count: Int) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live Cholesky member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[CholeskyMemberSlot](length=_CHUNK, fill=CholeskyMemberSlot()))
            index = store[].count
            store[].count += 1
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        slot[].generation += 1
        slot[].live = True
        slot[].fitted = False
        var params = List[Float64](length=count, fill=0.0)
        for i in range(count):  # small-loop(params: the four NEW words)
            params[i] = words[i]
        slot[].params = params^
        slot[].scalars = List[Float64]()
        slot[].factor = List[Float32]()
        slot[].factor_rows = 0
        return slot[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle; a released, foreign or made-up
    handle is refused (never a stale read)."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _SlotPtr(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            slot[].live = False
            slot[].fitted = False
            slot[].scalars = List[Float64]()
            slot[].factor = List[Float32]()
            slot[].params = List[Float64]()
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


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
        raise Error("member ABI: a Cholesky member factors a square A")
    var jitter = slot[].params[CHOLESKY_JITTER_WORD]
    slot[].fitted = False
    var factor = List[Float32](length=max(n * n, 1), fill=Float32(0.0))
    # info, nb, logdet, jitter -- in that order.
    var words = List[Float64](length=4, fill=0.0)
    var a_addr = call[].x.data
    var l_addr = Int(factor.unsafe_ptr())
    var s_addr = Int(words.unsafe_ptr())
    var info = 0
    var loaded = (call[].flags & CHOLESKY_X_LOADED) != 0
    if loaded and _gp(slot):
        # lane XG-A, wave 7b: A was copied by the caller's GP_CHOL_LOAD with the GIL held
        info = GPDriver(call[].route.entry.call).chol_factor_loaded(
            call[].block, GPCholFactorRequest(a_addr, l_addr, s_addr, n, jitter))
    elif loaded:
        raise Error("member ABI: the Cholesky factor on the linalg CPU table takes no loaded handle")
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
    slot[].factor_rows = n
    slot[].fitted = True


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
        raise Error("ValueError: mojolearn Cholesky: call fit before solve")
    _whole(call)
    _dense(call[].x, "B")
    _dense(call[].dst, "the output buffer")
    var n = Int(slot[].scalars[0])
    var nrhs = call[].x.cols
    _solve_b_shape(n, call[].x.rows, nrhs)
    if call[].dst.rows != n or call[].dst.cols != nrhs:
        raise Error("member ABI: a Cholesky solve reads B and writes dst as n x nrhs")
    var info = Int(slot[].scalars[1])
    var nb = Int(slot[].scalars[2])
    var logdet = slot[].scalars[3]
    var jitter = slot[].scalars[4]
    var l_addr = Int(slot[].factor.unsafe_ptr())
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
        raise Error("NotFittedError: this Cholesky member is not fitted yet")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 1:
            raise Error("member ABI: a Cholesky member has two fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else CHOLESKY_BLOCK_FACTOR
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, CHOLESKY_SCALAR_COUNT, MEMBER_F64)
    elif block == CHOLESKY_BLOCK_FACTOR:
        call[].dst = MemberMatrix(Int(slot[].factor.unsafe_ptr()), slot[].factor_rows, slot[].factor_rows)
    else:
        raise Error("member ABI: a Cholesky member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 2


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    if call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != CHOLESKY_SCALAR_COUNT:
            raise Error("member ABI: the Cholesky scalars block is " + String(CHOLESKY_SCALAR_COUNT)
                + " host float64 words")
        var source = _F64P(unsafe_from_address=call[].x.data)
        var scalars = List[Float64](length=CHOLESKY_SCALAR_COUNT, fill=0.0)
        for i in range(CHOLESKY_SCALAR_COUNT):  # small-loop(the five fitted scalars)
            scalars[i] = source[i]
        slot[].fitted = False
        slot[].scalars = scalars^
    elif call[].block == CHOLESKY_BLOCK_FACTOR:
        _dense(call[].x, "a fitted block")
        if call[].x.rows != call[].x.cols:
            raise Error("member ABI: the Cholesky factor block is n x n")
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        slot[].factor = words^
        slot[].factor_rows = call[].x.rows
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("member ABI: a Cholesky member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != CHOLESKY_SCALAR_COUNT or slot[].factor_rows != Int(slot[].scalars[0]):
        raise Error("member ABI: a fitted Cholesky state needs its scalars and its n x n factor")
    slot[].fitted = True


def _cholesky_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        if call[].param_count != CHOLESKY_PARAM_COUNT or not call[].params:
            raise Error("member ABI: a Cholesky member takes four parameters (kind, the image, the linalg "
                + "record, jitter)")
        var words = _F64P(unsafe_from_address=call[].params)
        if words[0] != Float64(CHOLESKY_KIND):
            raise Error("member ABI: unknown Cholesky member kind")
        if words[CHOLESKY_IMAGE_WORD] == 0.0 and words[CHOLESKY_RECORD_WORD] == 0.0:
            raise Error("member ABI: a Cholesky member on the linalg CPU table needs its record")
        call[].state = _mint(words, CHOLESKY_PARAM_COUNT)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _lookup(call[].state, True)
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
            call[].classes = 0
            return 0
        if call[].flags == MEMBER_OP_PREDICT and call[].x.rows >= 1:
            # lane owed-core (fix-conv-ab-AUDIT doubt 1): a B of rows and NO column (n x 0) is refused in `_solve`'s
            # words (the door's :551-552), which the solve would give; it answered "a Cholesky member has no
            # operation 8" because the sizing ran first. One compare more for a refused sizing only. Owed-core audit:
            # in `_solve`'s ORDER (not fitted, then B's rows, then its columns: `_solve_b_shape`); it refused the column
            # first, so a 5 x 0 B on a 3 x 3 factor, or an unfitted state, got the wrong words
            var held = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
            if not held[].fitted:
                raise Error("ValueError: mojolearn Cholesky: call fit before solve")
            _solve_b_shape(Int(held[].scalars[0]), call[].x.rows, call[].x.cols)
            raise Error("ValueError: mojolearn Cholesky: B must have at least one column")  # (unreached: cols is 0)
        member_unsupported(_EST, operation)
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        if call[].block != CHOLESKY_QUERY_PROFILE_JITTER:
            raise Error("member ABI: a Cholesky member has no query " + String(call[].block))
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
        var word = _cholesky_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def cholesky_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's Cholesky member entry: one line in the GP device image's and the linalg CPU image's
    module initialization, after their tables."""
    if vendor < 0:
        return
    member_publish[MEMBER_FAMILY_CHOLESKY](mode, vendor, publisher, cholesky_member_v2)
