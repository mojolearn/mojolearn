# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INPUT CAST AND THE PUBLISHING PASS OF A MEMBER CALL, WITHOUT THE DOOR (audit w1185a, 2026-12-30): a caller's view
as the members take it (dense row-major float32, or its own dtype with the layout resolved), the layout words an
adapter writes into a dtype word, and the one NaN word of an output a member wrote itself. They were part of
core/member_host_door.mojo, so a library that only casts an array (a multi-device driver's shards, a keyword array's
block, a conformal class's column-major answer) compiled the whole door. They read the cast kernels
(core/admitted_input.mojo, core/member_convert.mojo, core/nan_canon.mojo) and nothing of the door."""
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_BOOL, CAST_KIND_FLOAT, CAST_KIND_SIGNED
from core.member_dtypes import (
    MEMBER_BOOL, MEMBER_BOOL32, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U16, MEMBER_U8,
    member_dtype_bytes,
)
from core.abi.abi_core import MEMBER_HOME_HOST, MemberCall, MemberMatrix
from core.abi.abi_given import MEMBER_X_AS_GIVEN
from core.member_convert import member_convert, member_reorder_words
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.member_labels import MEMBER_LABELS_TEXT
from core.nan_canon import NAN_CANON_ON, nan_canon_dtype, nan_canon_rows, nan_canon_words


#: Or-ed into a view's dtype word by an adapter (the C API's MOJOLEARN_LAYOUT_COLUMN_MAJOR mirrors it;
#: tools/ops/check_capi_header.py): element (i, j) at i + j * rows. An input view is cast to row-major by
#: `member_host_cast`; an output view is written column-major by `_out_close`.
comptime MEMBER_LAYOUT_COLUMN_MAJOR = 256
#: lane forms-c (ABI 15, same bump; capi MOJOLEARN_LAYOUT_DEVICE): or-ed into an array block entry's dtype word, the
#: pointer is a `mojolearn_device_array` descriptor of a device array the CALLER owns (core/device_route.mojo
#: DEVICE_ARRAY_WORDS words). Taken only by a Program's run (autograd/session_op_admit.mojo `SessionArrays.device_input`;
#: capi `_array_check` refuses it for every other method); never cast by this door.
comptime MEMBER_LAYOUT_DEVICE = 16384
#: core/admission_array.mojo ADMIT_LAYOUT_STRIDED (restated: the cast's guard only; interface version 14)
comptime _LAYOUT_STRIDED = 2048


def member_host_cast(view: MemberMatrix, ints: Bool, mut held: List[Float32],
                     targets: Bool = False) raises -> MemberMatrix:
    """A caller's view as the members take it (dense row-major float32). A float32 row-major view (and a
    column-major one of one row or one column: the same layout) is returned as it is: no copy, as before. A float64
    view (and, with `ints`, an int32 / int64 one), or a column-major one, is cast ONCE into `held` (sized here,
    uninitialised: the cast writes every element, so no second pass) by `admitted_cast_f32` (the Python door's
    classical float32 words and its float64 overflow refusal; row tasks across the host's cores). Without `ints`
    an int32 view is kept as it is (a classifier's class codes). A view of another dtype passes through for the
    member to take or refuse in its own words; a column-major one of several columns is refused here. The caller
    names `held` again after the member call that reads the returned view. Once per public call. A SPARSE view (its
    dtype word carries MEMBER_LAYOUT_SPARSE: the address of one `mojolearn_sparse` descriptor, docs/plans/
    C_LIBRARY_SPARSE_INPUT.md 2.1) passes through untouched to the member's admission (core/member_csr_input.mojo;
    decision (g), audit-p3-m-mani SN2: without it 1024 & 255 = 0 = MEMBER_F32 read the descriptor as dense rows)."""
    if (view.dtype & MEMBER_LAYOUT_SPARSE) != 0:
        # the method's sparse rule ran first (core/member_host_sparse.mojo, lane sparse): what still carries the bit is
        # the descriptor a member admits itself or the core's CSR block, both read by the member, never cast here
        return view
    if (view.dtype & _LAYOUT_STRIDED) != 0:
        # interface version 14 (lane core-admission W-ADM2): a `mojolearn_strided` descriptor is admitted where the C
        # call is decoded (capi `_strided_in`, core/admission_array.mojo); one reaching the cast was not, and is never
        # read as rows. One bit test per cast
        raise Error("ValueError: mojolearn core: a strided array descriptor reached the input cast unadmitted (pass it "
            + "through mojolearn_member_fit / _call / _call_named)")
    var dtype = view.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (view.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and view.rows > 1 and view.cols > 1
    var item = 0
    var kind = CAST_KIND_FLOAT
    if dtype == MEMBER_F32:
        item = 4
    elif dtype == MEMBER_F64:
        item = 8
    elif ints and dtype == MEMBER_I32:
        item = 4
        kind = CAST_KIND_SIGNED
    elif ints and dtype == MEMBER_I64:
        item = 8
        kind = CAST_KIND_SIGNED
    elif ints and targets and dtype == MEMBER_BOOL:
        # lane thin4-core (thin4-g2 check 1: MATLAB sends a logical y as MOJOLEARN_DTYPE_BOOL to every estimator): a
        # regressor's BOOL targets cast once to float32 0.0 / 1.0, as MATLAB's double y was (a classifier's BOOL labels
        # are widened by the label encoder before, `_widen_labels`). One compare more, only for a dtype passed through.
        # lane thin5-core (D2 g): TARGETS only (`targets`, the fit's y cast): a BOOL X still passes through as given,
        # as before thin4-core (k-NN / GP Tanimoto and Jaccard read boolean fingerprint rows as their bytes,
        # cluster/neighbors_member.mojo `_fp_word_bytes`, gaussian_process/gp_member.mojo `_fp_word_item`)
        item = 1
        kind = CAST_KIND_BOOL
    elif ints and targets and dtype == MEMBER_BOOL32:
        # lane thin4-core (D2): R's 4-byte logical targets (0 / 1 int32 words) cast to float32 as int32 is
        item = 4
        kind = CAST_KIND_SIGNED
    var same = view  # every other field (stride, offset, home, steps) kept
    if item == 0:
        if column_major and view.given():
            # lane w5-jrm (2026-12-12; julia.log py110 / py111 Tanimoto fingerprints, fn42 complex pairs: "a
            # column-major matrix of dtype 4 / 16 / 11 is not cast"): a column-major matrix of a dtype passed through
            # (uint8 / bool fingerprint bytes, complex64 pairs, ...) is reordered ONCE into row-major in its own dtype,
            # its words copied as an unsigned integer of the same width (core/member_convert.mojo, row tasks; a
            # same-width copy changes no bit), then passed through as before. Only a call that was refused pays it
            # (w7-audit: the one reorder body `_reorder_once`, shared with `member_host_as_given`)
            held = List[Float32](unsafe_uninit_length=(view.rows * view.cols * _reorder_bytes(dtype) + 3) // 4)
            return _reorder_once(view, dtype, Int(held.unsafe_ptr()))
        same.dtype = dtype  # passed through: the member takes it or refuses it in its own words
        return same
    if (dtype == MEMBER_F32 and not column_major) or not view.given() or view.cols <= 0:
        # read as it is (no copy), or nothing to read: a view not given, or of no columns, whose refusal is the
        # admission's in the float32 words the Python door's cast would give it
        same.dtype = MEMBER_F32
        return same
    var rows = view.rows
    var cols = view.cols
    held = List[Float32](unsafe_uninit_length=rows * cols)
    var first = view.data + view.offset * view.stride * item
    var s0 = item if column_major else view.stride * item
    var s1 = rows * item if column_major else item
    _ = admitted_cast_f32(first, s0, s1, rows, cols, item, kind,
                          MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr())))
    var cast = MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F32)
    cast.steps = view.steps  # a rank-3 X keeps its T (lane PASS2-WIRE: the cast dropped it)
    return cast


def member_host_as_given(view: MemberMatrix, mut held: List[UInt8]) raises -> MemberMatrix:
    """X / y AS GIVEN (MEMBER_X_AS_GIVEN / MEMBER_Y_AS_GIVEN, audit-p3-n-prophet X1; lane AUDIT-W2-CORE): the caller's
    view in ITS OWN dtype, with the layout bit resolved as `member_host_cast` resolves it for every other member, so an
    opted-in member never sees MEMBER_LAYOUT_COLUMN_MAJOR: one row or one column is the same layout (the bit dropped);
    a column-major matrix of several columns is reordered ONCE into `held` in its own dtype (core/member_convert.mojo,
    row tasks; a dtype the converter does not write is refused in words, as `member_host_cast` refuses it). A sparse view
    passes through. The member then takes or refuses the dtype in its own words (split / TargetEncoder y, Pelt's signal,
    ProphetForecaster's t, the survival kinds). A column-major matrix of TEXTS keeps its bit: its values have no one
    width to reorder by, and the reader of several text columns (a splitter's y) reads them by the layout. Once per call
    of an opted-in state; nothing for any other state."""
    if (view.dtype & MEMBER_LAYOUT_SPARSE) != 0 or (view.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) == 0:
        return view
    var dtype = view.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var same = view
    same.dtype = dtype
    if not view.given() or view.rows <= 1 or view.cols <= 1:
        return same
    if dtype == MEMBER_LABELS_TEXT:
        return view
    held = List[UInt8](unsafe_uninit_length=view.rows * view.cols * _reorder_bytes(dtype))
    return _reorder_once(view, dtype, Int(held.unsafe_ptr()))


def member_host_x_admit(mut call: MemberCall, mask: Int, mut x_held: List[Float32], mut xg_held: List[UInt8]) raises:
    """THE CALL'S X as the member reads it (lane w27-core: ONE BODY of the fit's, the method's and the predict's
    `member_host_cast` / `member_host_as_given` choice, which were three): cast or reordered once into `x_held` /
    `xg_held` (the caller keeps them alive past the member call), or the caller's view as it is. A copy marks
    `call.x_copied` (THE LIFETIME RULE: it dies with the call, so a member that reads X after the call owns a copy).
    One compare more per call."""
    var before = call.x.data
    if (mask & MEMBER_X_AS_GIVEN) == 0:
        call.x = member_host_cast(call.x, True, x_held)
    else:
        call.x = member_host_as_given(call.x, xg_held)
    if call.x.data != before:
        call.x_copied = True


def _reorder_bytes(dtype: Int) raises -> Int:
    """The element width of a column-major matrix `_reorder_once` reorders: 1, 2, 4, 8 or 16 bytes (complex128); any
    other is refused in words. Once per reordered input."""
    var bytes = member_dtype_bytes(dtype)
    if bytes != 1 and bytes != 2 and bytes != 4 and bytes != 8 and bytes != 16:
        raise Error("ValueError: mojolearn core: a column-major matrix of dtype " + String(dtype)
            + " is not reordered by the core (elements of 1, 2, 4, 8 or 16 bytes are)")
    return bytes


def _reorder_once(view: MemberMatrix, dtype: Int, dst: Int) raises -> MemberMatrix:
    """THE ONE REORDER of a column-major matrix into row-major in its own dtype (w7-audit: the body of
    `member_host_cast`'s passed-through dtypes and `member_host_as_given`, which were two): its words copied as the
    unsigned or integer word of the same width (core/member_convert.mojo, row tasks; a same-width copy changes no bit)
    into the caller's `dst` (rows x cols x `_reorder_bytes(dtype)` bytes). A column-major rows x cols block is a
    row-major cols x rows one (row stride `rows`): written column-major, that is the caller's matrix row-major. One
    copy per reordered input."""
    var bytes = _reorder_bytes(dtype)
    var first = view.data + view.offset * view.stride * bytes
    if bytes == 16:
        # complex128 (w7-audit): two uint64 words an element, the same rule word by word (core/member_convert.mojo
        # `member_reorder_words`; no scalar dtype is 16 bytes wide)
        member_reorder_words(first, view.rows, dst, view.cols, view.rows, 2)
    else:
        var word = MEMBER_U8 if bytes == 1 else MEMBER_U16 if bytes == 2 else MEMBER_I32 if bytes == 4 else MEMBER_I64
        member_convert(first, word, view.rows, dst, word, view.cols, view.rows, True)
    var dense = MemberMatrix(dst, view.rows, view.cols, dtype)
    dense.steps = view.steps
    return dense


def member_publish_view(view: MemberMatrix):
    """THE PUBLISHING PASS (core/nan_canon.mojo) over an output view a member wrote ITSELF into the caller's host
    memory (no conversion copy to fold it into): every NaN word of a float view becomes its format's one word, so a
    NaN a host kernel computed (x86-64 0xFFC00000, arm64 0x7FC00000), one the GPU wrote (NVIDIA 0x7FFFFFFF, AMD the
    operand's word) and a caller's NaN carried through arithmetic leave as the same bits on every column. An integer,
    bool or label view pays one dtype compare; a device-resident hand-off view (a carrier's step between two device
    steps, never the caller's memory) is not read; `fast` compiles nothing. Cost: one read of the view's words over
    the host's cores right after the member wrote them, a store only where a NaN is."""
    comptime if NAN_CANON_ON:
        if view.given() and view.home == MEMBER_HOME_HOST and nan_canon_dtype(view.dtype):
            _ = nan_canon_rows(view.data + view.offset * view.stride * view.element_bytes(), view.dtype, view.rows,
                               view.cols, view.stride)


def member_publish_dst_block(call: MemberCall):
    """THE PUBLISHING PASS (core/nan_canon.mojo) over the caller's DST BLOCK (`call.dsts` / `dst_ranks` / `dst_shapes`
    / `dst_dtypes`, mojolearn_member_call_named's n_dst buffers as the C caller gave them) after an ADMIT method wrote
    them itself: a session's tensor reads, a Program's outputs, an optimizer's or a stream's arrays, a decode state's
    words (lane w451a-audit: `member_publish_view` covers `call.dst` and the second output only, so these left with
    the vendor's NaN word). Each dense host float dst (dtype word: its dtype, row- or column-major) passed once over
    the host's cores; a NULL dst (an output not written), a descriptor (MEMBER_LAYOUT_DEVICE: a caller's device array,
    published by its writer, autograd/program_device_execution.mojo; strided or sparse) and every non-float dst pay one
    compare and are never read. `fast` compiles nothing. Cost: one read of each float output, the words just written."""
    comptime if NAN_CANON_ON:
        if call.dsts == 0 or call.dst_count <= 0 or call.dst_dtypes == 0 or call.dst_ranks == 0:
            return
        var ptrs = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.dsts)
        var dtypes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst_dtypes)
        var ranks = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst_ranks)
        for k in range(call.dst_count):  # small-loop(the call's dsts: a handful)
            var word = Int(dtypes[unsafe_offset=k])
            var at = ptrs[unsafe_offset=k]
            if at == 0 or (word & ~(255 | MEMBER_LAYOUT_COLUMN_MAJOR)) != 0 or not nan_canon_dtype(word):
                continue
            var rank = Int(ranks[unsafe_offset=k])
            var count = 1
            if rank > 0:
                if call.dst_shapes == 0:
                    continue
                var shape_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.dst_shapes)[unsafe_offset=k]
                if shape_at == 0:
                    continue
                var extents = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)
                for a in range(min(rank, 8)):  # small-loop(the dst's extents: at most 8)
                    count *= max(Int(extents[unsafe_offset=a]), 0)
            _ = nan_canon_words(at, word, count)
