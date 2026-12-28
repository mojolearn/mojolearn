# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE REQUEST OF scipy.ndimage's FUNCTIONS, READ ONCE PER CALL (lane w753, 2026-12-23): the words every entry of the
table "mojolearn.ndimage.functions.v1" takes (image/ndi_entry.mojo THE REQUEST) as axes, per-axis values, boundary modes
and footprints, with SciPy 1.18.1's refusals (ndimage/_ni_support.py, _filters.py). No GPU import, no state; nothing here
is reached from a loop over the array's elements."""
from core.fn_entry_kit import (
    FN_F32, FnArray, FnF32Ptr, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_as_f32, fn_shape_text, fn_text,
)
from core.fn_words import fn_word_int
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from image.image_plan import img_scipy_mode_word
from image.ndi_body import NDI_MAX_RANK
from image.ndi_program import NdiWindow
from image.resample_body import (
    IMG_FMODE_CONSTANT, IMG_FMODE_WRAP, IMG_MODE_GRID_CONSTANT, IMG_MODE_GRID_WRAP,
)

# ---- the request's words (image/ndi_entry.mojo THE REQUEST)
comptime NDI_A_X = 0  # four arrays: 0 .. 3
comptime NDI_A_LIST = 4  # five lists: 4 .. 8
comptime NDI_A_MODE = 9
comptime NDI_A_OUTPUT = 10  # the caller's output (a distance transform's distances); its indices are the next
comptime NDI_Q_ARRAY = 10  # an array's words: rank, 8 lengths, dtype
comptime NDI_Q_COUNT = 40  # the lists' counts: 40 .. 44
comptime NDI_Q_FORM = 45  # the lists' forms: 45 .. 49
comptime NDI_Q_SCALAR = 50  # the lists' int scalars: 50 .. 54
comptime NDI_Q_MODE_LENGTH = 55
comptime NDI_Q_AXIS = 56
comptime NDI_Q_OPTION = 57  # the function's own ints: 57 .. 63
comptime NDI_F_CVAL = 0
comptime NDI_F_SCALAR = 1  # list 0's scalar where it is a real number
comptime NDI_F_OPTION = 2  # the function's own floats: 2, 3

# ---- a list value's form words
comptime NDI_FORM_NONE = 0
comptime NDI_FORM_NUMBER = 1
comptime NDI_FORM_SEQUENCE = 2

# ---- the lists
comptime NDI_LIST_FIRST = 0  # sigma, size, zoom, shift ...
comptime NDI_LIST_ORIGIN = 1
comptime NDI_LIST_AXES = 2
comptime NDI_LIST_ORDER = 3
comptime NDI_LIST_RADIUS = 4

#: The kernels index with 32-bit words.
comptime NDI_MAX_ELEMENTS = 2147483647
#: The most elements one footprint may keep (its offsets are formed once per call on the host).
comptime NDI_MAX_WINDOW = 16777216
#: scipy's warning
comptime NDI_SIZE_IGNORED = "ignoring size because footprint is set"


struct NdiRequest(Copyable, Movable):
    """The call's words by role."""
    var a: FnIntPtr
    var q: FnIntPtr
    var f: FnF64Ptr

    def __init__(out self, aa: Int, pp: Int, ff: Int):
        self.a = FnIntPtr(unsafe_from_address=aa)
        self.q = FnIntPtr(unsafe_from_address=pp)
        self.f = FnF64Ptr(unsafe_from_address=ff)

    def array(self, slot: Int) raises -> FnArray:
        var at = NDI_Q_ARRAY * slot
        return fn_array(self.a, self.q, slot, at, at + 9)

    def option(self, k: Int) -> Int:
        return self.q[unsafe_offset=NDI_Q_OPTION + k]

    def form(self, which: Int) -> Int:
        return fn_word_int(self.q, NDI_Q_FORM + which)

    def cval(self) -> Float64:
        return self.f[unsafe_offset=NDI_F_CVAL]

    def mode_text(self) raises -> String:
        return fn_text(self.a[unsafe_offset=NDI_A_MODE], self.q[unsafe_offset=NDI_Q_MODE_LENGTH])

    def items(self, which: Int) -> List[Float64]:
        """The values of a list given as a sequence."""
        var found = List[Float64]()
        var src = FnF64Ptr(unsafe_from_address=self.a[unsafe_offset=NDI_A_LIST + which])
        for k in range(self.q[unsafe_offset=NDI_Q_COUNT + which]):  # small-loop(one list value's elements: a per-axis parameter)
            found.append(src[unsafe_offset=k])
        return found^

    def ints(self, which: Int, n: Int) raises -> List[Int]:
        """An int for each of `n` axes: a number for all, or a sequence of `n`."""
        if self.form(which) != NDI_FORM_SEQUENCE:
            return List[Int](length=n, fill=fn_word_int(self.q, NDI_Q_SCALAR + which))
        var given = self.items(which)
        _whole_length(len(given), n)
        var found = List[Int]()
        for k in range(n):  # small-loop(the axes)
            if Float64(Int(given[k])) != given[k]:
                raise Error("TypeError: 'float' object cannot be interpreted as an integer")
            found.append(Int(given[k]))
        return found^

    def reals(self, which: Int, scalar: Float64, n: Int) raises -> List[Float64]:
        """A number for each of `n` axes."""
        if self.form(which) != NDI_FORM_SEQUENCE:
            return List[Float64](length=n, fill=scalar)
        var given = self.items(which)
        _whole_length(len(given), n)
        return given^

    def axes(self, rank: Int, which: Int = NDI_LIST_AXES) raises -> List[Int]:
        """scipy `_check_axes`: None is every axis; an int or a sequence, each counted from the end when negative."""
        var found = List[Int]()
        if self.form(which) == NDI_FORM_NONE:
            for k in range(rank):  # small-loop(the array's axes)
                found.append(k)
            return found^
        var count = 1 if self.form(which) == NDI_FORM_NUMBER else self.q[unsafe_offset=NDI_Q_COUNT + which]
        return ndi_axes(self.ints(which, count), rank)

    def axis(self, rank: Int, where: String) raises -> Int:
        """`axis` of a one-axis filter."""
        var axis = self.q[unsafe_offset=NDI_Q_AXIS]
        if axis < -rank or axis >= rank:
            raise Error("ValueError: " + where + ": axis " + String(axis) + " is out of bounds for array of dimension "
                        + String(rank))
        return axis + rank if axis < 0 else axis


def ndi_axes(given: List[Int], rank: Int) raises -> List[Int]:
    """The axes given, each counted from the end when negative and named once."""
    var found = List[Int]()
    for k in range(len(given)):  # small-loop(the axes given)
        if given[k] < -rank or given[k] >= rank:
            raise Error("ValueError: specified axis: " + String(given[k]) + " is out of range")
        var axis = given[k] + rank if given[k] < 0 else given[k]
        for j in range(k):  # small-loop(the axes given)
            if found[j] == axis:
                raise Error("ValueError: axes must be unique")
        found.append(axis)
    return found^


def _whole_length(count: Int, n: Int) raises:
    if count != n:
        raise Error("RuntimeError: sequence argument must have length equal to input rank")


def ndi_input(r: NdiRequest, where: String) raises -> FnArray:
    """The array filtered: rank 1 .. NDI_MAX_RANK, at most 2^31 - 1 elements. It may be empty."""
    var x = r.array(NDI_A_X)
    if x.rank() < 1 or x.rank() > NDI_MAX_RANK:
        raise Error("RuntimeError: " + where + ": input must have 1 to " + String(NDI_MAX_RANK) + " dimensions, got "
                    + String(x.rank()))
    if x.count() > NDI_MAX_ELEMENTS:
        raise Error("ValueError: " + where + ": input has " + String(x.count()) + " elements; at most "
                    + String(NDI_MAX_ELEMENTS) + " are supported")
    return x^


def ndi_fmode(name: String) raises -> Int:
    """scipy `_extend_mode_to_code(mode, is_filter=True)`: a filter's 'grid-wrap' is 'wrap', its 'grid-constant'
    'constant'."""
    var word = img_scipy_mode_word(name)
    if word < 0:
        raise Error("RuntimeError: boundary mode not supported")
    if word == IMG_MODE_GRID_WRAP:
        return IMG_FMODE_WRAP
    if word == IMG_MODE_GRID_CONSTANT:
        return IMG_FMODE_CONSTANT
    return word


def ndi_fmodes(text: String, n: Int) raises -> List[Int]:
    """A boundary mode for each of `n` axes: one name for all, or a sequence of `n` (joined by the unit separator, the
    one form of a list of texts)."""
    var parts = text.split("\x1f")
    if len(parts) == 1:
        return List[Int](length=n, fill=ndi_fmode(text))
    _whole_length(len(parts), n)
    var found = List[Int]()
    for k in range(n):  # small-loop(the axes)
        found.append(ndi_fmode(String(parts[k])))
    return found^


def ndi_one_fmode(text: String, refusal: String) raises -> Int:
    """The one boundary mode of a filter over a footprint; a sequence of them is refused in `refusal`'s words."""
    if len(text.split("\x1f")) != 1:
        raise Error("RuntimeError: " + refusal)
    return ndi_fmode(text)


def ndi_mirrored_origins(lengths: List[Int], origins: List[Int]) -> List[Int]:
    """The origins of a footprint read back to front (scipy's convolve and dilations)."""
    var found = List[Int]()
    for k in range(len(lengths)):  # small-loop(the axes)
        found.append(-origins[k] - (1 if lengths[k] % 2 == 0 else 0))
    return found^


def ndi_check_origins(lengths: List[Int], origins: List[Int], text: String) raises:
    for k in range(len(lengths)):  # small-loop(the axes)
        var at = lengths[k] // 2 + origins[k]
        if at < 0 or at >= lengths[k]:
            raise Error("ValueError: " + text)


def ndi_spread(values: List[Int], axes: List[Int], rank: Int, rest: Int) -> List[Int]:
    """One value for each of the array's axes: values[k] on axes[k], `rest` on the others."""
    var found = List[Int](length=rank, fill=rest)
    for k in range(len(axes)):  # small-loop(the axes)
        found[axes[k]] = values[k]
    return found^


def ndi_all_kept(lengths: List[Int]) raises -> List[Bool]:
    """Every element of a footprint of `lengths`."""
    var n = 1
    for k in range(len(lengths)):  # small-loop(the axes)
        if lengths[k] < 1:
            raise Error("RuntimeError: incorrect filter size")
        if n > NDI_MAX_WINDOW // lengths[k]:
            raise Error("ValueError: a window of shape " + fn_shape_text(lengths) + " has more than "
                        + String(NDI_MAX_WINDOW) + " elements")
        n *= lengths[k]
    return List[Bool](length=n, fill=True)


def ndi_kept(footprint: FnArray) raises -> List[Bool]:
    """The elements of a footprint array that are not 0."""
    var kept = ndi_all_kept(footprint.dims)
    var src = FnF32Ptr(unsafe_from_address=footprint.address)
    for k in range(len(kept)):  # driver-loop: over the footprint's elements (a parameter, not data)
        kept[k] = src[unsafe_offset=k] != Float32(0)
    return kept^


@fieldwise_init
struct NdiFootprint(Copyable, Movable):
    """A window over the filtered axes: its lengths and which of its elements count, row-major."""
    var lengths: List[Int]
    var kept: List[Bool]


def ndi_given_footprint(footprint: FnArray) raises -> NdiFootprint:
    """A footprint array's window."""
    var held = fn_as_f32(footprint)
    var kept = ndi_kept(FnArray(held.address, FN_F32, footprint.dims.copy()))
    _ = len(held.held)  # read through its address above
    return NdiFootprint(footprint.dims.copy(), kept^)


def ndi_footprint(r: NdiRequest, n: Int, mut result: FnResult, missing: String) raises -> NdiFootprint:
    """The window over `n` filtered axes that `footprint` (array 1) or `size` (list 0) gives, as scipy's rank and generic
    filters read them: with both, size is ignored and a warning says so; with neither, `missing`."""
    var footprint = r.array(1)
    var sized = r.form(NDI_LIST_FIRST) != NDI_FORM_NONE
    if footprint.given():
        if sized:
            result.notice(MEMBER_NOTICE_CATEGORY_USER, String(NDI_SIZE_IGNORED))
        if footprint.rank() != n:
            raise Error("RuntimeError: footprint.ndim (" + String(footprint.rank()) + ") must match len(axes) ("
                        + String(n) + ")")
        return ndi_given_footprint(footprint)
    if not sized:
        raise Error(missing)
    var lengths = r.ints(NDI_LIST_FIRST, n)
    var kept = ndi_all_kept(lengths)
    return NdiFootprint(lengths^, kept^)


def ndi_window(lengths: List[Int], kept: List[Bool], values: Int, scale: Float32, axes: List[Int], rank: Int,
               mirrored: Bool) -> NdiWindow:
    """The footprint of `lengths` (its axis k lies on the array's axes[k]) over the whole array's axes: the kept
    elements in the footprint's row-major order, or for `mirrored` that of the footprint read back to front, each with
    `scale` times its word at `values` (float32; 0: no values)."""
    var whole = ndi_spread(lengths, axes, rank, 1)
    var steps = List[Int](length=rank, fill=1)
    var n = 1
    for a in range(rank - 1, -1, -1):  # small-loop(the array's axes)
        steps[a] = n
        n *= whole[a]
    var places = List[Int]()
    var held = List[Float32]()
    for p in range(n):  # driver-loop: over the footprint's elements (a parameter, not data)
        var s = n - 1 - p if mirrored else p
        if not kept[s]:
            continue
        var rest = p
        var place = 0
        for k in range(len(lengths) - 1, -1, -1):  # small-loop(the footprint's axes)
            place += (rest % lengths[k]) * steps[axes[k]]
            rest = rest // lengths[k]
        places.append(place)
        if values != 0:
            held.append(scale * FnF32Ptr(unsafe_from_address=values)[unsafe_offset=s])
    return NdiWindow(whole^, places^, held^)
