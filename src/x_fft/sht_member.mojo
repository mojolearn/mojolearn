# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
             the rows are Python's batch (its leading axes, flattened). COMPLEX VALUES in Python's forms (audit
             N-SIGSPEC, the C interface's complex dtypes MOJOLEARN_DTYPE_C64 / _C128 of audit-p3-f3b SN4): a
             forward transform writes complex64 (a C64 dst, lmax * mmax values a row per plane) or, with
             pairs=True, float32 (re, im) pairs (an F32 dst of twice the columns); an inverse transform reads C64
             (C128 narrowed once), or with pairs=True float32 pairs, and refuses a real X without pairs and a
             forward one a complex X in the door's words (`_transform`). The words are the same interleaved
             float32 pairs in every form. One program, one entry call.
  OUTPUTS    TRANSFORM: Python's default form per row (from the state, or from the NEW words: the same sizes): a
             forward transform C64 and its complex count, an inverse one F32 and its real words
  EXPORT     SCALARS [nlat, nlon, lmax, mmax, csphase] (lmax / mmax RESOLVED: Python sets the object's lmax / mmax
             attributes to them), FAMILY [grid code], FAMILY + 1 [norm code] (the attributes grid / norm, as text);
             FAMILY + 2 (by name only) one field's answer extents, int64 (the schema's "field_block": the core lays a
             RESULT answer out in Python's trailing axes, core/member_result.mojo `member_result_field_rows`)
  FIELDS     (lane fix-convc-audit) X's rows are its fields; a matrix whose rows hold ONE field together (Python's
             (lmax, mmax) X, a vector field (2, nlat, nlon) given as 2 x the rest) is that one field (`batch_of`);
             OUTPUTS answers the rows written and reads the call's option words (pairs=True: float32 pairs)
  FREE       the lease released (FFT_OP_SHT_LEASE_CLOSE); the table goes with the slot

ONE STORE, its own process slot `MojolearnFftMemberStoreV2` (fixed chunks; a slot never moves once minted, so a
transform runs on its slot without the store's lock). SECOND BINARY: compiled into the C library only; a lease is an
entry of the image's resident store, which the GPU binding's objects lease too (one store per image and tier: leases
of two owners never collide, core/fitted_resident_store.mojo).

Cost (AGENTS.md "Care"): the table is made once per state (Python: once per object); a call builds 11 words and makes
one entry call, as the door; the table's upload is the lease's (once per state on a GPU column). Nothing per element
on the host. Serial by nature: the words.
"""
from core.abi.abi_reads import MEMBER_READS_UNFITTED
from std.memory import bitcast
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_DEVICE, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE,
    MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_IGNORES_Y,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_EXPORT_OWN, MEMBER_FIT_OPTIONS,
    member_call_from_spans, member_unsupported, MEMBER_HOME_HANDOFF,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_C64, MEMBER_C128
from core.abi.abi_residency import MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM
from core.io.io_core import member_handoff_route, member_x_word
from core.member_convert import member_convert
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.member_store import MemberStore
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
#: lane fix-convc-audit: one field's answer extents (int64), the schema's "field_block" of `__call__` (named only: the
#: three blocks by index are unchanged)
comptime SHT_BLOCK_FIELD = MEMBER_BLOCK_FAMILY + 2
comptime _SCALARS = 5
#: THE COMPLEX DTYPES of the C interface (the orchestrator's decision, audit-p3-f3b SHARED NEED SN4:
#: capi MOJOLEARN_DTYPE_C64 9 / _C128 10, core/member_abi.mojo MEMBER_C64 / MEMBER_C128; interleaved (re, im) pairs,
#: a view's cols counting COMPLEX values). The wiring lane imports MEMBER_C64 / MEMBER_C128 in these constants' place
#: (one line); x_fft/fn_entry.mojo FFT_FN_DTYPE_C64 is the same word.
#: lane AUDIT-W2-CORE: the ONE dtype table's codes (MEMBER_C64 11 / MEMBER_C128 12; 9 / 10 are U32 / I8)
comptime _C64 = MEMBER_C64
comptime _C128 = MEMBER_C128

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
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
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
    #: SHT_BLOCK_FIELD (lane fix-convc-audit): one field's answer extents, Python's trailing axes of the output
    #: ((lmax, mmax), (2, lmax, mmax), (nlat, nlon) or (2, nlat, nlon)); made once at NEW
    var field_out: List[Int64]

    def __init__(out self):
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
        self.field_out = List[Int64]()

    # `clear` (lane store-rollout, 2026-12-10): deleted; its one caller was the store's release, which now swaps the
    # whole state out (core/member_store.mojo).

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

    def batch_of(self, rows: Int, row_words: Int) -> Int:
        """THE FIELDS OF X (lane fix-convc-audit; Python's field is X's trailing axes, its leading axes the batch): X's
        rows are the fields when a row holds one field's words (`words_in`, the C form and a strided X laid out by its
        trailing axes, capi `_x_form_rows`); a matrix whose rows TOGETHER hold exactly one field (Python's (lmax, mmax)
        complex X, its (lmax, mmax, 2) pairs, a vector transform's (2, nlat, nlon) given as rows x the rest) is ONE
        field. Anything else stays `rows` (the transform refuses its size in the door's words). Two compares a call."""
        var field = self.words_in()
        if row_words == field or rows * row_words != field:
            return rows
        return 1


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as ShtMemberStore
# / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE closes the
# lease first, then the state's lists are freed after the unlock). V3: the store became MemberStoreTable[ShtMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
comptime _STORE = MemberStore[ShtMemberSlot, "MojolearnFftMemberStoreV3", 3, "spherical transform", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[ShtMemberSlot, MutUntrackedOrigin]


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
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a spherical transform member takes eight parameter words (kind, nlat, nlon, lmax,"
            + " mmax, grid code, norm code, csphase)")
    var kind = Int(words[unsafe_offset=0])
    if kind < SHT_KIND_REAL or kind > SHT_KIND_INVERSE_REAL_VECTOR:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: fft member kind " + String(kind) + " is not published (0 RealSHT, 1 InverseRealSHT,"
            + " 2 RealVectorSHT, 3 InverseRealVectorSHT)")
    var nlat = Int(words[unsafe_offset=1])
    var nlon = Int(words[unsafe_offset=2])
    fft_sht_extent_admit(nlat, nlon)
    var grid = Int(words[unsafe_offset=5])
    var sizes = fft_sht_sizes(nlat, nlon, Int(words[unsafe_offset=3]), Int(words[unsafe_offset=4]), grid)
    fft_sht_table_admit(grid, nlat, _vector(kind), sizes.lmax, sizes.mmax)
    return _Plan(kind, nlat, nlon, sizes.lmax, sizes.mmax, grid, Int(words[unsafe_offset=6]), words[unsafe_offset=7] != 0.0)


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
    # the state is built here, outside the store's lock, then minted (core/member_store.mojo); a refused mint closes
    # the lease, as before
    var state = ShtMemberSlot()
    state.kind = plan.kind
    state.nlat = plan.nlat
    state.nlon = plan.nlon
    state.lmax = plan.lmax
    state.mmax = plan.mmax
    state.grid = plan.grid
    state.norm = plan.norm
    state.csphase = plan.csphase
    state.table = table^
    state.lease = lease
    var scalars: List[Float64] = [Float64(plan.nlat), Float64(plan.nlon), Float64(plan.lmax), Float64(plan.mmax),
                                  1.0 if plan.csphase else 0.0]
    state.scalars = scalars^
    var grid_code: List[Float64] = [Float64(plan.grid)]
    state.grid_code = grid_code^
    var norm_code: List[Float64] = [Float64(plan.norm)]
    state.norm_code = norm_code^
    var field_out = List[Int64]()  # SHT_BLOCK_FIELD: one field's answer extents (module note EXPORT)
    if _vector(plan.kind):
        field_out.append(2)
    if inverse:
        field_out.append(Int64(plan.nlat))
        field_out.append(Int64(plan.nlon))
    else:
        field_out.append(Int64(plan.lmax))
        field_out.append(Int64(plan.mmax))
    state.field_out = field_out^
    try:
        return _STORE.mint(state^)
    except error:
        if lease != 0:
            _ = _lease(call, FFT_OP_SHT_LEASE_CLOSE, lease)
        raise error^


@always_inline
def _dense(view: MemberMatrix, dtype: Int) -> Bool:
    """A dense row-major host view of `dtype` (MemberMatrix.dense_host, for the complex dtypes too)."""
    return view.dense_host(dtype)


def _transform(slot: _Slot, call: _Call) raises:
    """`__call__(x, *, pairs=False)` (bindings/x_fft_door.mojo `_sht_apply`'s words: op, input, output, table, batch,
    nlat, nlon, lmax, mmax, scale bits, lease): one field per row of X (module note), one program, one entry call.
    COMPLEX VALUES as Python takes and returns them (the door's `_admit_input` / `_output`; audit N-SIGSPEC, on the
    complex dtypes of audit-p3-f3b SN4): a forward transform takes real X (float32 after the core's cast; a complex X
    refused in the door's words) and writes complex64 coefficients (a MEMBER_C64 dst, rows x the complex count), or
    with pairs=True their float32 (re, im) pairs (an F32 dst, twice the columns); an inverse transform takes complex64
    coefficients (C64 X as given, C128 X narrowed once to complex64 as the door converts it), or with pairs=True
    float32 pairs (a real X without pairs refused in the door's words), and writes real float32 fields. The kernel
    reads and writes the same interleaved words in every form."""
    var inverse = _inverse(slot[].kind)
    var vector = _vector(slot[].kind)
    var name = fft_sht_name(inverse, vector)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + name + " member reads X whole: no row or column index")
    if call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a " + name + " member reads X as a dense host view, one field per row")
    var pairs = False
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count >= 1:
        pairs = _Words(unsafe_from_address=call[].params)[unsafe_offset=0] != 0.0  # option word [0]: pairs (core/schema/fft.json)
    var words_in = slot[].words_in()    # float32 words a row (a complex value: 2)
    var words_out = slot[].words_out()
    var x_dtype = call[].x.dtype
    var x_complex = x_dtype == _C64 or x_dtype == _C128
    var x_words = call[].x.cols * 2 if x_complex else call[].x.cols
    var narrowed = List[Float32]()  # a complex128 X narrowed once to complex64 (inverse only)
    var x_data = call[].x.data
    if not inverse:
        if x_complex:
            # the door's `_admit_input` with _WANT_REAL (bindings/x_fft_door.mojo:207-209)
            var shown = String("'<c8'") if x_dtype == _C64 else String("'<c16'")
            raise Error("TypeError: mojolearn.fft." + name + ": a is complex (" + shown
                        + "); this transform takes real input (numpy refuses it too); pass the real part")
        if not _dense(call[].x, MEMBER_F32):
            raise Error("TypeError: a " + name + " member reads X as a dense host float32 view, one field per row")
    elif x_complex:
        if not _dense(call[].x, x_dtype):
            raise Error("TypeError: a " + name + " member reads complex X as a dense row-major host view")
        if x_dtype == _C128 and call[].x.rows * call[].x.cols > 0:
            # complex128 -> complex64 pairs, once, over row tasks (the door's `admitted_typed_c(pv, "<f4")`)
            narrowed = List[Float32](unsafe_uninit_length=call[].x.rows * x_words)
            member_convert(x_data, MEMBER_F64, x_words, Int(narrowed.unsafe_ptr()), MEMBER_F32, call[].x.rows,
                           x_words, False)
            x_data = Int(narrowed.unsafe_ptr())
    else:
        if not _dense(call[].x, MEMBER_F32):
            raise Error("TypeError: a " + name + " member reads X as a dense host float32 view, one field per row")
        if not pairs:
            # the door's `_admit_input` with _WANT_COMPLEX_ONLY and pairs False (bindings/x_fft_door.mojo:227-230)
            raise Error("TypeError: mojolearn.fft." + name + ": a is real ('<f4'); this transform takes complex "
                        + "coefficients (complex64), or float32 (re, im) pairs with pairs=True")
    # THE FIELDS OF X (`batch_of`): its rows, or ONE field its rows hold together (dense row-major, checked above)
    var batch = slot[].batch_of(call[].x.rows, x_words)
    if batch != call[].x.rows:
        x_words = words_in
    if x_words != words_in:
        var tail = ("(" + String(slot[].lmax) + ", " + String(slot[].mmax) + ") complex values") if inverse else (
            "(" + String(slot[].nlat) + ", " + String(slot[].nlon) + ")")
        if vector:
            tail = "2 x " + tail
        var wanted = String(words_in) + " float32 words"
        if x_complex:
            wanted = String(words_in // 2) + " complex64 values"
        raise Error("ValueError: mojolearn.fft." + name + ": each row of X is one field of " + tail + ": " + wanted
                    + ", got " + String(call[].x.cols))
    if inverse or pairs:
        if not _dense(call[].dst, MEMBER_F32) or call[].dst.rows != batch or call[].dst.cols != words_out:
            var form = String(" output")
            if not inverse:
                form = String(" output (the (re, im) pairs of pairs=True)")
            raise Error("TypeError: a " + name + " member writes a dense host float32 " + String(batch) + " x "
                        + String(words_out) + form)
    elif not _dense(call[].dst, _C64) or call[].dst.rows != batch or call[].dst.cols != words_out // 2:
        # Python returns complex64 coefficients without pairs (the door's `_output`: '<c8')
        raise Error("TypeError: mojolearn.fft." + name + ": the coefficients are complex64: dst is a dense host "
                    + "complex64 (MOJOLEARN_DTYPE_C64) " + String(batch) + " x " + String(words_out // 2)
                    + " view, or with pairs=True float32 (re, im) pairs, " + String(batch) + " x " + String(words_out)
                    # lane w22-core (JM5 of wave23-core-causes-w23-jm, not settled by reading: a two-plane strided dst
                    # is refused by capi `_dst_described` before this member, so the dst MATLAB gives is named here)
                    + " (given: dtype word " + String(call[].dst.dtype) + ", " + String(call[].dst.rows) + " x "
                    + String(call[].dst.cols) + ")")
    var scale = fft_sht_scale(inverse, slot[].nlon)
    var words: List[Int64] = [
        Int64(fft_sht_op(inverse, vector)), Int64(x_data), Int64(call[].dst.data),
        Int64(Int(slot[].table.unsafe_ptr())), Int64(batch), Int64(slot[].nlat), Int64(slot[].nlon),
        Int64(slot[].lmax), Int64(slot[].mmax), Int64(Int(bitcast[DType.uint32](scale))), Int64(slot[].lease),
    ]  # FFT_SHT_WORDS of them (x_fft/fft_plan.mojo: `fft_program_read` refuses another count)
    var a: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var p: Array[Int, 1] = [len(words)]
    var f: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(call[].route.entry.call, FFT_OP_RUN_WORDS, a, p, f)
    _ = len(words)  # read by the entry through its address above
    _ = len(narrowed)  # read through x_data by the entry above


def _export(slot: _Slot, call: _Call) raises:
    """A view of SCALARS (nlat, nlon, lmax, mmax, csphase), FAMILY (the grid code) or FAMILY + 1 (the norm code); by
    index 0, 1, 2 in that order. The slot owns the words until its free."""
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        return  # nothing borrowed
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a spherical transform member has three blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else (SHT_BLOCK_GRID if block == 1 else SHT_BLOCK_NORM)
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == SHT_BLOCK_GRID:
        call[].dst = MemberMatrix(Int(slot[].grid_code.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == SHT_BLOCK_NORM:
        call[].dst = MemberMatrix(Int(slot[].norm_code.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == SHT_BLOCK_FIELD:
        call[].dst = MemberMatrix(Int(slot[].field_out.unsafe_ptr()), 1, len(slot[].field_out), MEMBER_I64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a spherical transform member has no block " + String(block))
    call[].block = block
    call[].out_cols = 3


def _sht_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_UNFITTED
        # the plan is made at NEW: a state transforms from its construction (no fit)
        # (its fields are read in a hand-off slot, real or complex, and its answer left in one:
        # x_fft/device/fft_device.mojo `sht_run_device`)
        return MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_IGNORES_Y | (
            MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM if member_handoff_route(call[].route) else 0)
    if operation == MEMBER_OP_NEW:
        if call[].params == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a spherical transform member takes eight parameter words")
        call[].state = _mint(call, _Words(unsafe_from_address=call[].params), call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        var lease = held[].lease
        held[].lease = 0
        try:
            if lease != 0:
                _ = _lease(call, FFT_OP_SHT_LEASE_CLOSE, lease)
        finally:
            _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # TRANSFORM: the output words per row, float32, from the state or the NEW words (the same sizes)
        call[].out_cols = 1
        call[].classes = 0
        # lane fix-convc-audit: the call's option words (MEMBER_FIT_OPTIONS, core/member_host_door.mojo
        # `member_host_call_result`'s keyworded ask) are read here too: pairs=True sizes the float32 pairs
        var options = (call[].flags & MEMBER_FIT_OPTIONS) != 0
        if (call[].flags & ~MEMBER_FIT_OPTIONS) == MEMBER_OP_TRANSFORM:
            # Python's default form (pairs=False): a forward transform's complex64 coefficients (C64, the complex
            # count a row), an inverse transform's float32 fields; pairs=True's float32 pairs are twice the C64 count
            var pairs = False
            if options and call[].params != 0 and call[].param_count >= 1:
                pairs = _Words(unsafe_from_address=call[].params)[unsafe_offset=0] != 0.0  # option word [0]: pairs
            var kind = -1
            var sized = ShtMemberSlot()
            if call[].state != 0:
                var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
                sized.kind = held[].kind
                sized.nlat = held[].nlat
                sized.nlon = held[].nlon
                sized.lmax = held[].lmax
                sized.mmax = held[].mmax
                kind = held[].kind
            elif call[].params != 0 and not options:
                var plan = _plan_of(_Words(unsafe_from_address=call[].params), call[].param_count)
                sized.kind = plan.kind
                sized.nlat = plan.nlat
                sized.nlon = plan.nlon
                sized.lmax = plan.lmax
                sized.mmax = plan.mmax
                kind = plan.kind
            if kind >= 0:
                call[].out_cols = sized.words_out()
            call[].out_dtype = MEMBER_F32
            if kind >= 0 and not _inverse(kind) and not pairs:
                call[].out_cols = call[].out_cols // 2
                call[].out_dtype = _C64
            if kind >= 0 and call[].x.rows > 0:
                # THE FIELDS OF X (`batch_of`): the rows this call writes, X's words a row as the transform reads them
                # (an inverse transform's complex X, its default form, two words a value; pairs: one)
                var row_words = call[].x.cols * 2 if (_inverse(kind) and not pairs) else call[].x.cols
                call[].dst.rows = sized.batch_of(call[].x.rows, row_words)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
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
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        # THE DEVICE HAND-OFF, X and dst each by its slot's word and in its own dtype (complex64 pairs too, which the family
        # doors of float32 rows do not take: core/member_device_io.mojo `MemberHanded`). Two compares for host arrays
        var x = call[].x
        var dst = call[].dst
        if x.home == MEMBER_HOME_HANDOFF:
            call[].x = MemberMatrix(member_x_word(x), x.rows, x.cols, x.dtype)
        if dst.home == MEMBER_HOME_HANDOFF:
            call[].dst = MemberMatrix(member_x_word(dst), dst.rows, dst.cols, dst.dtype)
        var word = 0
        try:
            word = _sht_member(operation, address)
        finally:
            if x.home == MEMBER_HOME_HANDOFF:
                call[].x = x
            if dst.home == MEMBER_HOME_HANDOFF:
                call[].dst = dst
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock; the resident fits (x_fft/device/fft_device.mojo `_SHT_STORE`: core FittedResidentStore) and
            # the twiddle tables (`_DEVICE_TABLES`, x_fft/host/fft_host.mojo `_HOST_TABLES`: lock word, a lookup hands
            # out a buffer copy) theirs; the contexts are used under the device-work lock. No other state is reached.
            # So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
