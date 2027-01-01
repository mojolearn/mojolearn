# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE IMAGE_FEATURES FAMILY AS MEMBERS (core/member_abi.mojo; lane w742, 2026-12-23): scikit-learn 1.9.1's
PatchExtractor (kind 0), on the column the route names (image/member_route_rows_patches.mojo). The extraction is
image/patches_body.mojo's, `extract_patches_2d`'s own (image/patches_entry.mojo): a batch is one launch, never a call an
image, and image m draws its patches from the counters (k, m), so the first image's are the function's.

MEMBER_OP_NEW words (PM_WORDS): 0 the kind, 1 2 patch_size (-1: None, a tenth of the image each way), 3 max_patches'
form (MAX_PATCHES_*), 4 its value, 5 random_state, 6 random_state's given flag.

METHODS (admit methods: `call.arrays` the array block, `call.block` the query; core/schema/feature_extraction_image.json):
  q1 fit(X, y)            the parameters' checks only, as scikit-learn's (X is not read)
  q2 transform(X)         RESULT `patches`
  q3 fit_transform(X, y)  both
The estimator is stateless: its state is its words, so a saved one is its settings.

COST per call: one store lookup, X in place when it is float32 in C order (else cast once over the host's cores), one
finite check, one operation, one allocation (the answer's). State: the store."""
from core.fn_entry_kit import FnArray, FnF32, FnF32Ptr, fn_shape_text, fn_strided_f32
from core.host_finite_scan import host_all_finite_f32
from core.abi.abi_core import (
    MemberCall, MEMBER_CAN_TRANSFORM, MEMBER_FAMILY_QUERY, MEMBER_GIL_FREE, MEMBER_OP_CAPABILITIES, MEMBER_OP_FREE,
    MEMBER_OP_NEW, MEMBER_OP_TRANSFORM, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32
from core.member_admit_words import member_value_error_finite
from core.member_dtypes import MEMBER_DTYPE_MASK
from core.member_store import MemberStore
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray, result_shaped
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from image.host.patches_host import patches_extract_host
from image.patches_admit import MAX_PATCHES_NONE, PATCHES_MAX_ELEMENTS, max_patches_check, patch_plan, patches_shape
from image.patches_device import patches_extract_device

comptime PM_KIND_PATCH_EXTRACTOR = 0
comptime PM_WORDS = 7
comptime PM_Q_FIT = 1
comptime PM_Q_TRANSFORM = 2
comptime PM_Q_FIT_TRANSFORM = 3

comptime _NAME = "PatchExtractor"
comptime _MAX_PATCHES_TEXT = "ValueError: The 'max_patches' parameter of PatchExtractor must be None, a float in the range (0.0, 1.0) or an int in the range [1, inf)."
#: capi MOJOLEARN_LAYOUT_COLUMN_MAJOR, an array dtype word's layout bit (a member imports no door)
comptime _COLUMN_MAJOR = 256

comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _ResultsP = MutPointer[List[ResultArray], MutUntrackedOrigin]


struct PatchesState(Copyable, Movable, Defaultable):
    """A PatchExtractor: its words (module note)."""
    var words: List[Float64]

    def __init__(out self):
        self.words = List[Float64]()


comptime _STORE = MemberStore[PatchesState, "MojolearnImageFeaturesMemberStoreV1", 1, "IMAGE_FEATURES"]
comptime _Slot = MutPointer[PatchesState, MutUntrackedOrigin]


struct _Images(Movable):
    """The batch given as X: its extents and its C-order float32 words."""
    var x: FnF32
    var dims: List[Int]

    def __init__(out self, var x: FnF32, var dims: List[Int]):
        self.x = x^
        self.dims = dims^


def _images(call: _CallPtr) raises -> _Images:
    """Array 0 of the call as C-order float32 words, refused when a value is not finite."""
    if call[].array_count < 1 or call[].arrays == 0 or _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=0] == 0:
        raise Error("TypeError: PatchExtractor.transform() missing 1 required positional argument: 'X'")
    if call[].array_ranks == 0 or call[].array_shapes == 0 or call[].array_dtypes == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PatchExtractor reads X with its rank, extents and dtype")
    var address = _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=0]
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=0])
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=0])
    var extents = _I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=0])
    var dims = List[Int]()
    var n = 1
    for k in range(rank):  # small-loop(X's axes: three to five)
        dims.append(Int(extents[unsafe_offset=k]))
        n *= dims[k]
    if rank < 3:
        raise Error("ValueError: X must have shape (n_samples, image_height, image_width) or (n_samples, "
                    + "image_height, image_width, n_channels), got " + fn_shape_text(dims))
    if n < 1:
        raise Error("ValueError: Found array with 0 element(s) (shape=" + fn_shape_text(dims)
                    + ") while a minimum of 1 is required by PatchExtractor.")
    if n > PATCHES_MAX_ELEMENTS:
        raise Error("ValueError: X has " + String(n) + " elements; at most " + String(PATCHES_MAX_ELEMENTS)
                    + " are supported")
    var dtype = word & MEMBER_DTYPE_MASK
    var column_major = (word & _COLUMN_MAJOR) != 0
    if dtype == MEMBER_F32 and not column_major:
        if not host_all_finite_f32(FnF32Ptr(unsafe_from_address=address), n):
            raise Error(member_value_error_finite(_NAME, "X"))
        return _Images(FnF32(address, List[Float32]()), dims^)
    var steps = List[Int](length=rank, fill=1)
    if column_major:
        for k in range(1, rank):  # small-loop(X's axes)
            steps[k] = steps[k - 1] * dims[k - 1]
    else:
        for back in range(1, rank):  # small-loop(X's axes, the last first)
            var k = rank - 1 - back
            steps[k] = steps[k + 1] * dims[k + 1]
    var cast = fn_strided_f32(FnArray(address, dtype, dims.copy()), dims, steps)
    if not cast.finite:
        raise Error(member_value_error_finite(_NAME, "X"))
    return _Images(cast^, dims^)


def _transform[DEVICE: Bool](slot: _Slot, call: _CallPtr) raises:
    var x = _images(call)
    var c = 1
    for k in range(3, len(x.dims)):  # small-loop(the axes past the third are one channel axis, as scikit-learn's)
        c *= x.dims[k]
    var h = x.dims[1]
    var w = x.dims[2]
    ref words = slot[].words
    var automatic = words[1] < 0.0
    var form = Int(words[3])
    var seed = UInt64(Int(words[5]))
    if form != MAX_PATCHES_NONE and words[6] == 0.0:
        seed = seed_of_none(SEED_NONE_SAMPLER, _NAME)
    var plan = patch_plan(x.dims[0], h, w, c, h // 10 if automatic else Int(words[1]),
                          w // 10 if automatic else Int(words[2]), form, Int(words[4]), words[4], seed)
    if call[].result_sink == 0:
        raise Error("RuntimeError: mojolearn core: PatchExtractor.transform was called without its RESULT list")
    var bytes = List[UInt8](unsafe_uninit_length=max(plan.patches() * plan.patch_words() * 4, 8))
    var dst = Int(bytes.unsafe_ptr())
    comptime if DEVICE:
        patches_extract_device(x.x.address, plan, dst)
    else:
        patches_extract_host(x.x.address, plan, dst)
    _ = len(x.x.held)  # read through its address above
    var shape = patches_shape(plan)
    _ResultsP(unsafe_from_address=call[].result_sink)[].append(
        result_shaped(String("patches"), MEMBER_F32, shape, bytes^))


def _new(call: _CallPtr) raises:
    if call[].param_count < PM_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ImageFeatures member takes " + String(PM_WORDS) + " parameter words")
    var given = _F64P(unsafe_from_address=call[].params)
    if given[unsafe_offset=0] != Float64(PM_KIND_PATCH_EXTRACTOR):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: ImageFeatures member kind " + String(given[unsafe_offset=0]) + " is not published")
    var state = PatchesState()
    for k in range(PM_WORDS):  # small-loop(the parameter words)
        state.words.append(given[unsafe_offset=k])
    call[].state = _STORE.mint(state^)


def _patches_member[DEVICE: Bool](operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # MEMBER_GIL_FREE: no operation touches CPython; the store has its lock, a call reads only its state's words
        return MEMBER_CAN_TRANSFORM | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)
        call[].state = 0
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(String(_NAME), operation)
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var query = call[].block
    if query < PM_Q_FIT or query > PM_Q_FIT_TRANSFORM:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PatchExtractor member has no query " + String(query))
    max_patches_check(Int(slot[].words[3]), Int(slot[].words[4]), slot[].words[4], _MAX_PATCHES_TEXT)
    if query != PM_Q_FIT:
        _transform[DEVICE](slot, call)
    return 0


def patches_member_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the IMAGE_FEATURES family (schema `MEMBER_ABI`) on the column DEVICE names."""
    try:
        var word = _patches_member[DEVICE](operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
