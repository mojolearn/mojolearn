# SPDX-License-Identifier: Apache-2.0
"""THE FFT FAMILY (61) AS A MEMBER: the four spherical harmonic transform plans (lane N-SIGSPEC, pass 3, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1 row "SIGNAL (new), FFT (new)": "plans kept per state"; 7.1 row N-SIGSPEC):
`fft.RealSHT`, `fft.InverseRealSHT`, `fft.RealVectorSHT`, `fft.InverseRealVectorSHT` (bindings/mojolearn/fft.py:412,
:470, :509, :570) as states of the C library made by name (core/schema/fft.json), with no Python object and no table a
Python image publishes. The construction and the call are the door's (bindings/x_fft_door.mojo `_sht_init`,
`_sht_apply`) over the core's own functions (x_fft/fft_door_plan.mojo `fft_sht_extent_admit`, `fft_sht_sizes`,
`fft_sht_table_admit`, `fft_sht_op`, `fft_sht_scale`; x_fft/sht_plan.mojo `sht_table`, `vsht_table`), run by the
route's entry (`route.entry`: the host image's `fft_host_native_v1` on the CPU column, the device image's
`fft_native_v1` on a GPU column; core/member_route_rows_sigspec.mojo), the same program words on the same table: a C
call and a Python call on the same column agree bit for bit.

KINDS (NEW word 0): 0 RealSHT, 1 InverseRealSHT, 2 RealVectorSHT, 3 InverseRealVectorSHT. NEW words (8): [0] kind,
[1] nlat, [2] nlon, [3] lmax (0: None, torch-harmonics' default; `fft_sht_sizes` reads 0 as `or` does), [4] mmax
(0: None), [5] grid (SHT_GRID_*), [6] norm (SHT_NORM_*), [7] csphase (0 / 1).
  NEW        THE PLAN, ONCE PER STATE (the door makes it once per object): the extent, the sizes (defaults and range
             refusals in the door's words), the table's admission, then the Legendre table (scalar: mmax x lmax x
             nlat float32; vector: 2 planes); on a GPU column a LEASE of the image's resident table store
             (x_fft/native_abi.mojo FFT_OP_SHT_LEASE_OPEN, the lease the GPU binding takes per Python object), so the
             table goes up once, at the first call, and stays on the device for the state's life (the host answers 0)
  TRANSFORM  `__call__(x, *, pairs=False)`: X is one field per ROW (the row-major words of Python's trailing axes):
               RealSHT              nlat * nlon real words           -> lmax * mmax complex = 2 lmax mmax words
               InverseRealSHT       lmax * mmax complex (2 per value) -> nlat * nlon real words
               RealVectorSHT        2 * nlat * nlon (theta, phi)      -> 2 * lmax * mmax complex (spheroidal, toroidal)
               InverseRealVectorSHT 2 * lmax * mmax complex           -> 2 * nlat * nlon (theta, phi)
             the rows are Python's batch (its leading axes, flattened); a complex value is its float32 (re, im)
             pair: the C library has no complex dtype, so a complex64 array's own bytes ARE this X / dst, and `pairs`
             (accepted, a bool as Python checks it) changes nothing in the words (Python: the complex64 result's view
             or the float32 pairs of the same bytes). One program, one entry call; dst is rows x the output words.
  OUTPUTS    TRANSFORM: the output words per row (from the state, or from the NEW words: the same sizes)
  EXPORT     SCALARS [nlat, nlon, lmax, mmax, csphase] (lmax / mmax RESOLVED: Python sets the object's lmax / mmax
             attributes to them), FAMILY [grid code], FAMILY + 1 [norm code] (the attributes grid / norm, as text)
  FREE       the lease released (FFT_OP_SHT_LEASE_CLOSE); the table goes with the slot

ONE STORE, its own process slot `MojolearnFftMemberStoreV1` (fixed chunks; a slot never moves once minted, so a
transform runs on its slot without the store's lock). SECOND BINARY: compiled into the C library only; a lease is an
entry of the image's resident store, which the GPU binding's objects lease too (one store per image and tier: leases
of two owners never collide, core/fitted_resident_store.mojo).

Cost (AGENTS.md "Care"): the table is made once per state (Python: once per object); a call builds 11 words and makes
one entry call, as the door; the table's upload is the lease's (once per state on a GPU column). Nothing per element
on the host. Serial by nature: the words.
"""
from std.sys.info import size_of
from std.memory import bitcast
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_HOME_DEVICE,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_IGNORES_Y, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_BY_INDEX, MEMBER_EXPORT_OWN, member_call_from_spans, member_unsupported,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from x_fft.native_abi import FFT_OP_RUN_WORDS, FFT_OP_SHT_LEASE_OPEN, FFT_OP_SHT_LEASE_CLOSE
from x_fft.fft_door_plan import (
    fft_sht_extent_admit, fft_sht_sizes, fft_sht_table_admit, fft_sht_name, fft_sht_op, fft_sht_scale,
)
from x_fft.sht_plan import sht_table, vsht_table

comptime SHT_KIND_REAL = 0
comptime SHT_KIND_INVERSE_REAL = 1
comptime SHT_KIND_REAL_VECTOR = 2
comptime SHT_KIND_INVERSE_REAL_VECTOR = 3
comptime _WORDS = 8
#: EXPORT blocks (module note)
comptime SHT_BLOCK_GRID = MEMBER_BLOCK_FAMILY
comptime SHT_BLOCK_NORM = MEMBER_BLOCK_FAMILY + 1
comptime _SCALARS = 5

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


@always_inline
def _inverse(kind: Int) -> Bool:
    return kind == SHT_KIND_INVERSE_REAL or kind == SHT_KIND_INVERSE_REAL_VECTOR


@always_inline
def _vector(kind: Int) -> Bool:
    return kind == SHT_KIND_REAL_VECTOR or kind == SHT_KIND_INVERSE_REAL_VECTOR


struct ShtMemberSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var kind: Int
    var nlat: Int
    var nlon: Int
    var lmax: Int
    var mmax: Int
    var grid: Int
    var norm: Int
    var csphase: Bool
    #: the plan's Legendre table (x_fft/sht_plan.mojo), made once at NEW
    var table: List[Float32]
    #: the lease of the GPU image's resident table store (0: none, the host column)
    var lease: Int
    var scalars: List[Float64]
    var grid_code: List[Float64]
    var norm_code: List[Float64]

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.kind = SHT_KIND_REAL
        self.nlat = 0
        self.nlon = 0
        self.lmax = 0
        self.mmax = 0
        self.grid = 0
        self.norm = 0
        self.csphase = True
        self.table = List[Float32]()
        self.lease = 0
        self.scalars = List[Float64]()
        self.grid_code = List[Float64]()
        self.norm_code = List[Float64]()

    def clear(mut self):
        self.table = List[Float32]()
        self.lease = 0
        self.scalars = List[Float64]()
        self.grid_code = List[Float64]()
        self.norm_code = List[Float64]()

    def words_in(self) -> Int:
        """X's words per row (module note)."""
        var planes = 2 if _vector(self.kind) else 1
        if _inverse(self.kind):
            return planes * self.lmax * self.mmax * 2
        return planes * self.nlat * self.nlon

    def words_out(self) -> Int:
        """dst's words per row (module note)."""
        var planes = 2 if _vector(self.kind) else 1
        if _inverse(self.kind):
            return planes * self.nlat * self.nlon
        return planes * self.lmax * self.mmax * 2


struct ShtMemberStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[ShtMemberSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[ShtMemberSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[ShtMemberStore, "MojolearnFftMemberStoreV1", 1]
comptime _Slot = MutPointer[ShtMemberSlot, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock; a chunk never grows, so the address stays valid after the lock is released.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[ShtMemberSlot]()


def _lease(call: _Call, operation: Int, lease: Int) raises -> Int:
    """The route entry's lease operation (x_fft/native_abi.mojo): open (answers the lease, 0 on the host column) or
    close `lease`."""
    var a: Array[Int, 0] = []
    var f: Array[Float64, 0] = []
    if operation == FFT_OP_SHT_LEASE_OPEN:
        var p: Array[Int, 0] = []
        return native_descriptor_call_fixed(call[].route.entry.call, operation, a, p, f)
    var p: Array[Int, 1] = [lease]
    return native_descriptor_call_fixed(call[].route.entry.call, operation, a, p, f)


@fieldwise_init
struct _Plan(Movable):
    var kind: Int
    var nlat: Int
    var nlon: Int
    var lmax: Int
    var mmax: Int
    var grid: Int
    var norm: Int
    var csphase: Bool


def _plan_of(words: _Words, count: Int) raises -> _Plan:
    """NEW's words read and checked in the door's order (bindings/x_fft_door.mojo `_sht_init`: the extent, the sizes,
    the table's admission; the names and csphase are the schema's checks), the sizes resolved. No table yet."""
    if count != _WORDS:
        raise Error("member ABI: a spherical transform member takes eight parameter words (kind, nlat, nlon, lmax,"
            + " mmax, grid code, norm code, csphase)")
    var kind = Int(words[0])
    if kind < SHT_KIND_REAL or kind > SHT_KIND_INVERSE_REAL_VECTOR:
        raise Error("member ABI: fft member kind " + String(kind) + " is not published (0 RealSHT, 1 InverseRealSHT,"
            + " 2 RealVectorSHT, 3 InverseRealVectorSHT)")
    var nlat = Int(words[1])
    var nlon = Int(words[2])
    fft_sht_extent_admit(nlat, nlon)
    var grid = Int(words[5])
    var sizes = fft_sht_sizes(nlat, nlon, Int(words[3]), Int(words[4]), grid)
    fft_sht_table_admit(grid, nlat, _vector(kind), sizes.lmax, sizes.mmax)
    return _Plan(kind, nlat, nlon, sizes.lmax, sizes.mmax, grid, Int(words[6]), words[7] != 0.0)


def _mint(call: _Call, words: _Words, count: Int) raises -> Int:
    var plan = _plan_of(words, count)
    # THE PLAN, ONCE PER STATE: the table (outside the store's lock), then the lease
    var inverse = _inverse(plan.kind)
    var table: List[Float32]
    if _vector(plan.kind):
        table = vsht_table(plan.nlat, plan.lmax, plan.mmax, plan.grid, plan.norm, plan.csphase, inverse)
    else:
        table = sht_table(plan.nlat, plan.lmax, plan.mmax, plan.grid, plan.norm, plan.csphase, inverse)
    var lease = _lease(call, FFT_OP_SHT_LEASE_OPEN, 0)
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live spherical transform member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[ShtMemberSlot](length=_CHUNK, fill=ShtMemberSlot()))
            index = store[].count
            store[].count += 1
        var slot = _Slot(unsafe_from_address=_slot_address(index))
        slot[].generation += 1
        slot[].live = True
        slot[].kind = plan.kind
        slot[].nlat = plan.nlat
        slot[].nlon = plan.nlon
        slot[].lmax = plan.lmax
        slot[].mmax = plan.mmax
        slot[].grid = plan.grid
        slot[].norm = plan.norm
        slot[].csphase = plan.csphase
        slot[].table = table^
        slot[].lease = lease
        var scalars: List[Float64] = [Float64(plan.nlat), Float64(plan.nlon), Float64(plan.lmax), Float64(plan.mmax),
                                      1.0 if plan.csphase else 0.0]
        slot[].scalars = scalars^
        var grid_code: List[Float64] = [Float64(plan.grid)]
        slot[].grid_code = grid_code^
        var norm_code: List[Float64] = [Float64(plan.norm)]
        slot[].norm_code = norm_code^
        return slot[].generation * _INDEX_SPAN + index + 1
    except error:
        if lease != 0:
            _ = _lease(call, FFT_OP_SHT_LEASE_CLOSE, lease)
        raise error^
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle; a released, foreign or made-up handle is refused (never a stale read).
    `release`: the slot is freed (its lease is the caller's to close first)."""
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
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


def _transform(slot: _Slot, call: _Call) raises:
    """`__call__(x)` (bindings/x_fft_door.mojo `_sht_apply`'s words: op, input, output, table, batch, nlat, nlon, lmax,
    mmax, scale bits, lease): one field per row of X (module note), one program, one entry call."""
    var name = fft_sht_name(_inverse(slot[].kind), _vector(slot[].kind))
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + name + " member reads X whole: no row or column index")
    if call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads X as a dense host float32 view, one field per row")
    var words_in = slot[].words_in()
    var words_out = slot[].words_out()
    if call[].x.cols != words_in:
        var tail = ("(" + String(slot[].lmax) + ", " + String(slot[].mmax) + ") complex values") if _inverse(
            slot[].kind) else ("(" + String(slot[].nlat) + ", " + String(slot[].nlon) + ")")
        if _vector(slot[].kind):
            tail = "2 x " + tail
        raise Error("ValueError: mojolearn.fft." + name + ": each row of X is one field of " + tail + ": "
                    + String(words_in) + " float32 words, got " + String(call[].x.cols))
    var batch = call[].x.rows
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != batch or call[].dst.cols != words_out:
        raise Error("TypeError: a " + name + " member writes a dense host float32 " + String(batch) + " x "
                    + String(words_out) + " output")
    var scale = fft_sht_scale(_inverse(slot[].kind), slot[].nlon)
    var words: List[Int64] = [
        Int64(fft_sht_op(_inverse(slot[].kind), _vector(slot[].kind))), Int64(call[].x.data), Int64(call[].dst.data),
        Int64(Int(slot[].table.unsafe_ptr())), Int64(batch), Int64(slot[].nlat), Int64(slot[].nlon),
        Int64(slot[].lmax), Int64(slot[].mmax), Int64(Int(bitcast[DType.uint32](scale))), Int64(slot[].lease),
    ]  # FFT_SHT_WORDS of them (x_fft/fft_plan.mojo: `fft_program_read` refuses another count)
    var a: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var p: Array[Int, 1] = [len(words)]
    var f: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(call[].route.entry.call, FFT_OP_RUN_WORDS, a, p, f)
    _ = len(words)  # read by the entry through its address above


def _export(slot: _Slot, call: _Call) raises:
    """A view of SCALARS (nlat, nlon, lmax, mmax, csphase), FAMILY (the grid code) or FAMILY + 1 (the norm code); by
    index 0, 1, 2 in that order. The slot owns the words until its free."""
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        return  # nothing borrowed
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 2:
            raise Error("member ABI: a spherical transform member has three blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else (SHT_BLOCK_GRID if block == 1 else SHT_BLOCK_NORM)
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == SHT_BLOCK_GRID:
        call[].dst = MemberMatrix(Int(slot[].grid_code.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == SHT_BLOCK_NORM:
        call[].dst = MemberMatrix(Int(slot[].norm_code.unsafe_ptr()), 1, 1, MEMBER_F64)
    else:
        raise Error("member ABI: a spherical transform member has no block " + String(block))
    call[].block = block
    call[].out_cols = 3


def _sht_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # the plan is made at NEW: a state transforms from its construction (no fit)
        return MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_IGNORES_Y
    if operation == MEMBER_OP_NEW:
        if call[].params == 0:
            raise Error("member ABI: a spherical transform member takes eight parameter words")
        call[].state = _mint(call, _Words(unsafe_from_address=call[].params), call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_lookup(call[].state, False))
        var lease = held[].lease
        held[].lease = 0
        try:
            if lease != 0:
                _ = _lease(call, FFT_OP_SHT_LEASE_CLOSE, lease)
        finally:
            _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # TRANSFORM: the output words per row, float32, from the state or the NEW words (the same sizes)
        call[].out_cols = 1
        call[].classes = 0
        if call[].flags == MEMBER_OP_TRANSFORM:
            if call[].state != 0:
                call[].out_cols = _Slot(unsafe_from_address=_lookup(call[].state, False))[].words_out()
            elif call[].params != 0:
                var plan = _plan_of(_Words(unsafe_from_address=call[].params), call[].param_count)
                var sized = ShtMemberSlot()
                sized.kind = plan.kind
                sized.nlat = plan.nlat
                sized.nlon = plan.nlon
                sized.lmax = plan.lmax
                sized.mmax = plan.mmax
                call[].out_cols = sized.words_out()
            call[].out_dtype = MEMBER_F32
        return 0
    var slot = _Slot(unsafe_from_address=_lookup(call[].state, False))
    if operation == MEMBER_OP_TRANSFORM:
        _transform(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    else:
        member_unsupported(fft_sht_name(_inverse(slot[].kind), _vector(slot[].kind)), operation)
    return 0


def sht_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Fft family (schema `MEMBER_ABI`): the spherical transform plans."""
    try:
        var word = _sht_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
