# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's find_objects, value_indices AND watershed_ift (lane w753a, 2026-12-23): SciPy 1.18.1's
scipy/ndimage/_measurements.py (core/schema/functions/ndimage_objects.json), and the nested answers of the measurements
(image/ndi_measure_entry.mojo): scipy's tuples and lists of tuples, in the one nesting grammar of a result
(core/result_array.mojo THE NESTING OF A DOTTED RESULT).

The request's own words (image/ndi_admit.mojo): array 0 the input (float64), 1 the markers (float64), 2 the structure;
ints 0 max_label or ignore_value, 1 whether ignore_value is given."""
from core.d64_words import dv
from core.fn_entry_kit import FN_I64, FnArray, FnF32Ptr, FnF64Ptr, FnResult
from core.host_ran import host_ran_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import ResultNesting
from image.host.ndi_objects_host import NdiObjectsHost, NdiValuesHost
from image.ndi_admit import NDI_MAX_ELEMENTS, NdiRequest, ndi_input
from image.ndi_binary import ndi_cross
from image.ndi_lent import ImageArg, image_arg64
from image.ndi_objects import NdiObjectsColumn, NdiValuesColumn
from image.ndi_objects_device import NdiObjectsDevice, NdiValuesDevice
from image.ndi_watershed import ndi_watershed


def ndi_nested_mint(mut result: FnResult, nesting: ResultNesting) raises -> Int:
    """The RESULT with its nested values' forms."""
    var forms = nesting.fields()
    for k in range(len(forms)):  # small-loop(the three nesting fields)
        result.fields.append(forms[k].copy())
    return result.mint()


def ndi_tuples[T: DType](mut result: FnResult, mut nesting: ResultNesting, which: Int, words: List[Scalar[T]],
                         width: Int, listed: Bool) raises:
    """Output `which` as scipy answers it: a tuple of `width` numbers, or for `listed` a list of one such tuple for each
    row of `words`."""
    var name = result.names[which].copy()
    var dtype = result.dtypes[which]
    var rows = len(words) // width if listed else 1
    for j in range(rows):  # driver-loop: over the labels asked for (one tuple each)
        var path = name + "." + String(j) if listed else name.copy()
        var field = result.named(path.copy(), dtype) if listed else which
        var dst = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=result.alloc(field, [width]))
        for a in range(width):  # small-loop(the array's axes)
            dst[unsafe_offset=a] = words[j * width + a]
        nesting.as_tuple(path, width)
    if listed:
        nesting.as_list(name, rows)


def _strides(dims: List[Int]) -> List[Int]:
    var strides = List[Int](length=len(dims), fill=1)
    for a in range(len(dims) - 2, -1, -1):  # small-loop(the array's axes)
        strides[a] = strides[a + 1] * dims[a + 1]
    return strides^


def ndi_find_objects_call[DEVICE: Bool](r: NdiRequest, where: String) raises -> Int:
    """The box of each label 1 .. max_label (below 1: the input's largest): a list with one int64 array a label, a row
    (start, stop) for each axis; no row for a label that is not there (scipy's None)."""
    var x = ndi_input(r, where)
    var rank = x.rank()
    var n = x.count()
    var most = r.option(0)
    if n == 0 and most < 1:
        raise Error("ValueError: zero-size array to reduction operation maximum which has no identity")
    var names: List[String] = [String("objects")]
    var dtypes: List[Int] = [FN_I64]
    var result = FnResult(names^, dtypes^)
    var nesting = ResultNesting()
    var low = List[Int32]()
    var high = List[Int32]()
    if n > 0:
        var g = List[Int32]()
        var strides = _strides(x.dims)
        for a in range(rank):  # small-loop(the array's axes)
            g.append(Int32(x.dims[a]))
        for a in range(rank):  # small-loop(the array's axes)
            g.append(Int32(strides[a]))
        var words = image_arg64(x)
        comptime if DEVICE:
            most = _boxes[NdiObjectsDevice](x, words, g, most, where, low, high)
        else:
            most = _boxes[NdiObjectsHost](x, words, g, most, where, low, high)
        words.keep()  # read through its address above
    for l in range(most):  # driver-loop: over the labels (one box each)
        var path = String("objects.") + String(l)
        var there = n > 0 and high[l * rank] >= 0
        var at = result.alloc(result.named(path^, FN_I64), [rank if there else 0, 2])
        if there:
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
            for a in range(rank):  # small-loop(the array's axes)
                dst[unsafe_offset=2 * a] = Int64(low[l * rank + a])
                dst[unsafe_offset=2 * a + 1] = Int64(high[l * rank + a]) + 1
    nesting.as_list("objects", most)
    return ndi_nested_mint(result, nesting)


def _boxes[C: NdiObjectsColumn](x: FnArray, words: ImageArg, g: List[Int32], asked: Int, where: String,
                                mut low: List[Int32], mut high: List[Int32]) raises -> Int:
    """The number of boxes, max_label or below 1 the largest label, and the boxes. `words`: the array's float64 words."""
    var column = C(words.address, x.count(), words.there)
    var m = asked if asked >= 1 else column.most()
    if m > NDI_MAX_ELEMENTS // x.rank():
        raise Error("ValueError: " + where + ": " + String(m) + " labels are too many")
    if m > 0:
        column.boxes(g, m, low, high)
    return m


def _runs(mut result: FnResult, mut nesting: ResultNesting, starts: List[Int32], values: List[UInt64], skipped: Bool,
          ignored: Int, rank: Int) raises -> List[Int]:
    """The answer's fields: under each value a tuple of one int64 array for each axis; their addresses, `rank` a run,
    0 for a run left out."""
    var at = List[Int]()
    var some = False
    for j in range(len(values)):  # driver-loop: over the distinct values
        var value = Int(dv(values[j]))
        if skipped and value == ignored:
            for _ in range(rank):  # small-loop(the array's axes)
                at.append(0)
            continue
        some = True
        # an integer key's segment (core/result_array.mojo THE KEY SEGMENTS)
        var path = String("indices.") + (String("%i") if value < 0 else String("")) + String(value)
        var count = Int(starts[j + 1]) - Int(starts[j])
        for a in range(rank):  # small-loop(the array's axes)
            at.append(result.alloc(result.named(path + "." + String(a), FN_I64), [count]))
        nesting.as_tuple(path, rank)
    if not some:
        nesting.as_empty_mapping("indices")
    return at^


def ndi_value_indices_call[DEVICE: Bool](r: NdiRequest, where: String) raises -> Int:
    """A mapping from each distinct value to the positions that hold it, one int64 array for each axis, ascending."""
    var x = ndi_input(r, where)
    var rank = x.rank()
    var n = x.count()
    if n > NDI_MAX_ELEMENTS // rank:
        raise Error("ValueError: " + where + ": the positions would be more than " + String(NDI_MAX_ELEMENTS))
    var names: List[String] = [String("indices")]
    var dtypes: List[Int] = [FN_I64]
    var result = FnResult(names^, dtypes^)
    var nesting = ResultNesting()
    if n == 0:
        nesting.as_empty_mapping("indices")
        return ndi_nested_mint(result, nesting)
    var words = image_arg64(x)
    comptime if DEVICE:
        _indices[NdiValuesDevice](r, x, words, result, nesting)
    else:
        _indices[NdiValuesHost](r, x, words, result, nesting)
    words.keep()  # read through its address above
    return ndi_nested_mint(result, nesting)


def _indices[C: NdiValuesColumn](r: NdiRequest, x: FnArray, words: ImageArg, mut result: FnResult,
                                 mut nesting: ResultNesting) raises:
    var rank = x.rank()
    var column = C(words.address, x.count(), x.dims, _strides(x.dims), words.there)
    if not column.all_whole():
        raise Error("ValueError: Parameter 'arr' must be an integer array")
    var starts = column.runs()
    var at = _runs(result, nesting, starts, column.distinct(), r.option(1) != 0, r.option(0), rank)
    for k in range(len(at)):  # driver-loop: over the answer's arrays
        if at[k] != 0:
            var j = k // rank
            column.store(k % rank, Int(starts[j]), Int(starts[j + 1]) - Int(starts[j]), at[k])
    column.finish()


def _neighbours(given: FnArray, rank: Int) raises -> List[Int]:
    """The structure's elements but its centre as offsets, one for each axis in turn, in row-major order."""
    var kept: List[Bool]
    if given.given():
        if given.rank() != rank:
            raise Error("RuntimeError: structure and input must have equal rank")
        for a in range(rank):  # small-loop(the array's axes)
            if given.dims[a] != 3:
                raise Error("RuntimeError: structure dimensions must be equal to 3")
        kept = List[Bool]()
        var src = FnF32Ptr(unsafe_from_address=given.address)
        for k in range(given.count()):  # driver-loop: over a structure's elements (a parameter, not data)
            kept.append(src[unsafe_offset=k] != Float32(0))
    else:
        kept = ndi_cross(rank, 1)
    var steps = List[Int]()
    for k in range(len(kept)):  # driver-loop: over a structure's elements (a parameter, not data)
        if not kept[k] or k == len(kept) // 2:
            continue
        var width = len(kept)
        var rest = k
        for _ in range(rank):  # small-loop(the array's axes)
            width = width // 3
            steps.append(rest // width - 1)
            rest = rest % width
    return steps^


def ndi_watershed_call[DEVICE: Bool](r: NdiRequest, where: String) raises -> Int:
    """watershed_ift: the marker each element takes, int64. Serial by nature (image/ndi_watershed.mojo): it runs on the
    host for either column and a GPU request is told so."""
    var x = ndi_input(r, where)
    var markers = r.array(1)
    if markers.dims != x.dims:
        raise Error("RuntimeError: input and markers must have equal shape")
    var steps = _neighbours(r.array(2), x.rank())
    var n = x.count()
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [FN_I64]
    var result = FnResult(names^, dtypes^)
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=result.alloc(0, x.dims))
    if n > 0:
        var words = image_arg64(x)  # (host words: the schema's host_read)
        var src = FnF64Ptr(unsafe_from_address=words.address)
        var given = FnF64Ptr(unsafe_from_address=markers.address)
        var values = List[Int32](capacity=n)
        var labels = List[Int64](capacity=n)
        var most = 0
        for t in range(n):  # PACK: the image and the markers as whole numbers
            var v = src[unsafe_offset=t]
            var m = given[unsafe_offset=t]
            if not (v >= Float64(0) and v <= Float64(65535)) or Float64(Int(v)) != v:
                raise Error("TypeError: only 8 and 16 unsigned inputs are supported")
            if not (abs(m) < Float64(9007199254740992.0)) or Float64(Int(m)) != m:
                raise Error("RuntimeError: marker should be of integer type")
            values.append(Int32(Int(v)))
            labels.append(Int64(Int(m)))
            most = max(most, Int(v))
        words.keep()  # read through its address above
        ndi_watershed(values, most, x.dims, _strides(x.dims), steps, labels)
        for t in range(n):  # PACK: the answer
            dst[unsafe_offset=t] = labels[t]
        comptime if DEVICE:
            result.notice(MEMBER_NOTICE_CATEGORY_USER, host_ran_text(
                "ndimage.watershed_ift", "the flood",
                "the marker an element takes depends on the order the queue took every element before it"))
    return result.mint()
