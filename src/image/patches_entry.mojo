# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTION ENTRY OF feature_extraction.image (lane w742, 2026-12-23): scikit-learn 1.9.1's `extract_patches_2d`,
`reconstruct_from_patches_2d`, `img_to_graph` and `grid_to_graph` (core/schema/functions/feature_extraction_image.json),
routed by image/function_rows_image.mojo to the instance of the library's column: `patches_fn_entry_v1[False]` the host's
(image/host/patches_host.mojo), `[True]` a GPU's (image/patches_device.mojo). Both columns run image/patches_body.mojo.

THE REQUEST (descriptor; every word borrowed until return):
  addresses (PATCHES_FN_ADDRESSES): 0 the image or the patches (float32, C order: the call's one cast), 1 the mask
    (float32; 0: none), 2 patch_size or image_size (float64 words, their count in int 18)
  ints (PATCHES_FN_INTS): 0 the first array's rank, 1..8 its extents, 9 the mask's rank, 10..17 its extents, 18 the
    list's count, 19 max_patches' form (MAX_PATCHES_*), 20 its int, 21 random_state, 22 random_state's given flag,
    23 return_as (0 csr, 1 dense), 24 dtype (float32), 25 n_x, 26 n_y, 27 n_z,
    28 the first array's and 29 the mask's dtype word (core/device_write.mojo `on_device`: lent on the device, where it is
    then read and the answer's arrays stay)
  floats (PATCHES_FN_FLOATS): 0 max_patches' float
THE RESULT WORD: the RESULT the entry mints: `patches`, `image` or `graph` (dense), or the four fields of a sparse
`graph` (image/patches_result.mojo).

random_state None is core/seed_none.mojo's SAMPLER group: a fixed seed. Cost: one pass over the image for scikit-learn's
finite check, one operation, one allocation a field. State: none."""
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_marks
from core.device_write import on_device
from core.session_context import sequence_ctx
from core.fn_entry_kit import (
    FnArray, FnF32Ptr, FnF64Ptr, FnIntPtr, FnResult, FN_F32, fn_array, fn_numbers, fn_shape_text,
)
from core.fn_words import fn_given, fn_word_int
from core.host_finite_scan import host_all_finite_f32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from image.host.patches_host import grid_graph_host, patches_extract_host, patches_reconstruct_host
from image.patches_admit import (
    MAX_PATCHES_NONE, PATCHES_MAX_ELEMENTS, max_patches_check, patch_plan, patches_shape,
)
from image.patches_device import grid_graph_device, patches_extract_device, patches_reconstruct_device
from image.patches_result import GridPlan, graph_result

comptime PATCHES_FN_ABI = "mojolearn.feature_extraction.image.functions.v1"
comptime PATCHES_FN_EXTRACT = 0
comptime PATCHES_FN_RECONSTRUCT = 1
comptime PATCHES_FN_IMG_TO_GRAPH = 2
comptime PATCHES_FN_GRID_TO_GRAPH = 3
comptime PATCHES_FN_OPERATION_COUNT = 4
comptime PATCHES_FN_OPERATIONS = "0 extract_patches_2d -;1 reconstruct_from_patches_2d -;2 img_to_graph -;3 grid_to_graph -"
comptime PATCHES_FN_ADDRESSES = 3
comptime PATCHES_FN_INTS = 30
comptime PATCHES_FN_FLOATS = 1

comptime _A_X = 0
comptime _A_MASK = 1
comptime _A_LIST = 2
comptime _Q_X = 0
comptime _Q_MASK = 9
comptime _Q_COUNT = 18
comptime _Q_MAX_FORM = 19
comptime _Q_MAX_INT = 20
comptime _Q_SEED = 21
comptime _Q_SEED_GIVEN = 22
comptime _Q_DENSE = 23
comptime _Q_NX = 25
comptime _Q_X_DTYPE = 28
comptime _Q_MASK_DTYPE = 29
comptime _Q_GRID_KEEP = 0  # of grid_to_graph, which has no first array (the schema's "device_answers")
comptime _F_MAX = 0

comptime _MAX_PATCHES_TEXT = "ValueError: The 'max_patches' parameter of extract_patches_2d must be a float in the range (0.0, 1.0), an int in the range [1, inf) or None."


def _one_field(var name: String) -> FnResult:
    var names: List[String] = [name^]
    var dtypes: List[Int] = [FN_F32]
    return FnResult(names^, dtypes^)


def _elements(x: FnArray, what: String) raises -> Int:
    var n = x.count()
    if n > PATCHES_MAX_ELEMENTS:
        raise Error("ValueError: " + what + " has " + String(n) + " elements; at most " + String(PATCHES_MAX_ELEMENTS)
                    + " are supported")
    return n


def _extract[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> Int:
    var form = fn_word_int(q, _Q_MAX_FORM)
    var asked = fn_word_int(q, _Q_MAX_INT)
    max_patches_check(form, asked, f[unsafe_offset=_F_MAX], _MAX_PATCHES_TEXT)
    var x = fn_array(a, q, _A_X, _Q_X, -1)
    if x.rank() < 2:
        raise Error("ValueError: image must have shape (image_height, image_width) or (image_height, image_width, "
                    + "n_channels), got " + fn_shape_text(x.dims))
    var size = fn_numbers(a[unsafe_offset=_A_LIST], q[unsafe_offset=_Q_COUNT])
    if len(size) != 2:
        raise Error("ValueError: patch_size must hold two integers (patch_height, patch_width), got "
                    + String(len(size)))
    var n = _elements(x, "image")
    var c = 1
    for k in range(2, x.rank()):  # small-loop(the axes past the second are one channel axis, as scikit-learn's reshape)
        c *= x.dims[k]
    if n == 0:
        raise Error("ValueError: Found array with 0 element(s) (shape=" + fn_shape_text(x.dims)
                    + ") while a minimum of 1 is required.")
    var seed = UInt64(q[unsafe_offset=_Q_SEED])
    if form != MAX_PATCHES_NONE and not fn_given(q, _Q_SEED_GIVEN):
        seed = seed_of_none(SEED_NONE_SAMPLER, "extract_patches_2d")
    var plan = patch_plan(1, x.dims[0], x.dims[1], c, Int(size[0]), Int(size[1]), form, asked, f[unsafe_offset=_F_MAX], seed)
    var there = on_device(q[unsafe_offset=_Q_X_DTYPE])
    var finite = True
    if there:  # lent on the device: one launch over it
        comptime if DEVICE:
            finite = (lent_marks(sequence_ctx(), x.address, n) & (LENT_NAN | LENT_INFINITE)) == 0
    else:
        finite = host_all_finite_f32(FnF32Ptr(unsafe_from_address=x.address), n)
    if not finite:
        raise Error("ValueError: Input contains NaN or infinity.")
    var result = _one_field("patches")
    var answers = LentAnswers(there)
    var dst = answers.alloc(result, 0, patches_shape(plan))
    comptime if DEVICE:
        patches_extract_device(x.address, plan, dst, there)
        answers.give(result)
    else:
        patches_extract_host(x.address, plan, dst)
    return result.mint()


def _reconstruct[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var x = fn_array(a, q, _A_X, _Q_X, -1)
    var rank = x.rank()
    if rank != 3 and rank != 4:
        raise Error("ValueError: patches must have shape (n_patches, patch_height, patch_width) or (n_patches, "
                    + "patch_height, patch_width, n_channels), got " + fn_shape_text(x.dims))
    if x.count() == 0:
        raise Error("ValueError: patches is empty, shape " + fn_shape_text(x.dims))
    var size = fn_numbers(a[unsafe_offset=_A_LIST], q[unsafe_offset=_Q_COUNT])
    if len(size) != 2 and len(size) != 3:
        raise Error("ValueError: image_size must hold two or three integers (image_height, image_width[, n_channels]),"
                    + " got " + String(len(size)))
    var shape = List[Int]()
    for k in range(len(size)):  # small-loop(two or three lengths)
        shape.append(Int(size[k]))
        if shape[k] < 1:
            raise Error("ValueError: image_size must hold positive integers, got " + fn_shape_text(shape))
    var c = x.dims[3] if rank == 4 else 1
    if len(shape) != rank - 1 or (rank == 4 and shape[2] != c):
        raise Error("ValueError: image_size " + fn_shape_text(shape) + " does not match patches of shape "
                    + fn_shape_text(x.dims) + ": both have the same channels, or neither has a channel axis")
    var ph = x.dims[1]
    var pw = x.dims[2]
    if ph > shape[0] or pw > shape[1]:
        raise Error("ValueError: patches of " + String(ph) + " x " + String(pw) + " do not fit an image of "
                    + String(shape[0]) + " x " + String(shape[1]))
    _ = _elements(x, "patches")
    if shape[0] > PATCHES_MAX_ELEMENTS // (shape[1] * c):
        raise Error("ValueError: an image of shape " + fn_shape_text(shape) + " has more than "
                    + String(PATCHES_MAX_ELEMENTS) + " elements")
    var result = _one_field("image")
    var there = on_device(q[unsafe_offset=_Q_X_DTYPE])
    var answers = LentAnswers(there)
    var dst = answers.alloc(result, 0, shape)
    comptime if DEVICE:
        patches_reconstruct_device(x.address, x.dims[0], shape[0], shape[1], c, ph, pw, dst, there)
        answers.give(result)
    else:
        patches_reconstruct_host(x.address, x.dims[0], shape[0], shape[1], c, ph, pw, dst)
    return result.mint()


def _without_ones(dims: List[Int]) -> List[Int]:
    """NumPy's squeeze of a shape."""
    var found = List[Int]()
    for k in range(len(dims)):  # small-loop(an array's axes)
        if dims[k] != 1:
            found.append(dims[k])
    return found^


def _graph[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, of_image: Bool) raises -> Int:
    var mask = fn_array(a, q, _A_MASK, _Q_MASK, -1)
    var plan = GridPlan(0, 0, 0, 0, mask.address, q[unsafe_offset=_Q_DENSE] != 0)
    if of_image:
        var x = fn_array(a, q, _A_X, _Q_X, -1)
        if x.rank() < 1 or x.rank() > 3 or x.count() == 0:
            raise Error("ValueError: img must have shape (height, width) or (height, width, channel), got "
                        + fn_shape_text(x.dims))
        # NumPy's atleast_3d: a vector is 1 x n x 1
        var vector = x.rank() == 1
        plan.nx = 1 if vector else x.dims[0]
        plan.ny = x.dims[0] if vector else x.dims[1]
        plan.nz = x.dims[2] if x.rank() == 3 else 1
        plan.image = x.address
        if mask.given() and _without_ones(mask.dims) != _without_ones(x.dims):
            raise Error("ValueError: mask of shape " + fn_shape_text(mask.dims) + " does not match img of shape "
                        + fn_shape_text(x.dims))
    else:
        plan.nx = q[unsafe_offset=_Q_NX]
        plan.ny = q[unsafe_offset=_Q_NX + 1]
        plan.nz = q[unsafe_offset=_Q_NX + 2]
    # a voxel has at most seven entries, counted in 32-bit words
    var most = PATCHES_MAX_ELEMENTS // 7
    if plan.ny > most // plan.nz or plan.nx > most // (plan.ny * plan.nz):
        raise Error("ValueError: a grid of " + String(plan.nx) + " x " + String(plan.ny) + " x " + String(plan.nz)
                    + " has more than " + String(most) + " pixels")
    if mask.given() and mask.count() != plan.voxels():
        raise Error("ValueError: mask of shape " + fn_shape_text(mask.dims) + " does not have one value for each of the "
                    + String(plan.nx) + " x " + String(plan.ny) + " x " + String(plan.nz) + " pixels")
    var result = graph_result(plan.dense)
    comptime if DEVICE:
        # an image or a mask lent on the device: read there, and the graph's arrays stay there
        var image_there = of_image and on_device(q[unsafe_offset=_Q_X_DTYPE])
        var mask_there = mask.given() and on_device(q[unsafe_offset=_Q_MASK_DTYPE])
        # (a grid's graph takes no array but the mask: a session on a device says that it keeps the answer)
        var keeps = not of_image and q[unsafe_offset=_Q_GRID_KEEP] != 0
        var answers = LentAnswers(image_there or mask_there or keeps)
        grid_graph_device(plan, result, image_there, mask_there, answers)
    else:
        grid_graph_host(plan, result)
    return result.mint()


def patches_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry (module note): one call per public call; the result word is the RESULT it mints."""
    try:
        if (na != PATCHES_FN_ADDRESSES or np != PATCHES_FN_INTS or nf != PATCHES_FN_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: image feature function entry: the request layout differs")
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var minted: Int
        if operation == PATCHES_FN_EXTRACT:
            minted = _extract[DEVICE](a, q, FnF64Ptr(unsafe_from_address=ff))
        elif operation == PATCHES_FN_RECONSTRUCT:
            minted = _reconstruct[DEVICE](a, q)
        elif operation == PATCHES_FN_IMG_TO_GRAPH or operation == PATCHES_FN_GRID_TO_GRAPH:
            minted = _graph[DEVICE](a, q, operation == PATCHES_FN_IMG_TO_GRAPH)
        else:
            raise Error("RuntimeError: unknown image feature function " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
