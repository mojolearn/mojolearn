# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ndimage's `output`, `distances` and `indices` (lane w844, 2026-12-24): an answer written into the caller's array, as SciPy
1.18's scipy.ndimage writes it (scipy/ndimage/_ni_support.py `_get_output`, _morphology.py `_distance_tranform_arg_check`).

The function runs as it does without one; its field then leaves the RESULT and its words are written into the caller's array
in that array's dtype, once per call, in parallel. A real number becomes an integer as C's cast makes it (toward zero; NaN is 0
and a value past int64 its nearest end, where C defines neither), a bool as `!= 0`, a complex number of imaginary part 0. The
one body of every column: the answer of a GPU's call is in host memory by then (the RESULT), and an array in device memory is
refused by the call before the entry (it is not a "device_write" array).

State: none."""
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64, FN_U32, FN_U8, FnArray, fn_field_dims, fn_lent
from core.host_parallel import host_parallelize
from core.member_dtypes import MEMBER_BOOL
from core.result_array import ResultArray
from core.result_store import result_at, result_release

comptime _CHUNK = 65536


@always_inline
def _cast[S: DType, D: DType, TRUTH: Bool](x: Scalar[S]) -> Scalar[D]:
    comptime if TRUTH:
        return Scalar[D](1) if x != Scalar[S](0) else Scalar[D](0)
    elif S.is_floating_point() and not D.is_floating_point():
        var w = x.cast[DType.float64]()
        if w != w:
            return Scalar[D](0)
        if w >= Float64(9223372036854775808.0):
            return Int64.MAX.cast[D]()
        if w <= Float64(-9223372036854775808.0):
            return Int64.MIN.cast[D]()
        return w.cast[DType.int64]().cast[D]()
    else:
        return x.cast[D]()


def _words[S: DType, D: DType, TRUTH: Bool](src_at: Int, dst_at: Int, count: Int, pairs: Bool):
    """`count` words cast; `pairs`: each is the real part of a complex number of the destination."""
    var tasks = (count + _CHUNK - 1) // _CHUNK
    var step = 2 if pairs else 1

    def _chunk(t: Int) {imm src_at, imm dst_at, imm count, imm step}:
        var s = fn_lent[S](src_at, count)
        var d = fn_lent[D](dst_at, count * step)
        for i in range(t * _CHUNK, min((t + 1) * _CHUNK, count)):  # native data loop (one chunk's words)
            d[i * step] = _cast[S, D, TRUTH](s[i])
            if step == 2:
                d[2 * i + 1] = Scalar[D](0)

    host_parallelize(_chunk, tasks, count)


def _from[S: DType](src_at: Int, dst: FnArray, count: Int, pairs: Bool) raises:
    var to = dst.dtype
    if to == FN_F32 or to == FN_C64:
        _words[S, DType.float32, False](src_at, dst.address, count, pairs)
    elif to == FN_F64 or to == FN_C128:
        _words[S, DType.float64, False](src_at, dst.address, count, pairs)
    elif to == FN_I32:
        _words[S, DType.int32, False](src_at, dst.address, count, False)
    elif to == FN_I64:
        _words[S, DType.int64, False](src_at, dst.address, count, False)
    elif to == FN_U32:
        _words[S, DType.uint32, False](src_at, dst.address, count, False)
    elif to == FN_U8:
        _words[S, DType.uint8, False](src_at, dst.address, count, False)
    elif to == MEMBER_BOOL:
        _words[S, DType.uint8, True](src_at, dst.address, count, False)
    else:
        raise Error("RuntimeError: data type not supported")


def ndi_cast(of: Int, src_at: Int, dst: FnArray, count: Int, pairs: Bool = False) raises:
    """`count` words of dtype `of` at `src_at` into `dst`, in its dtype, by the module note's rules."""
    if count == 0:
        return
    if of == FN_F32 or of == FN_C64:
        _from[DType.float32](src_at, dst, count, pairs)
    elif of == FN_F64 or of == FN_C128:
        _from[DType.float64](src_at, dst, count, pairs)
    elif of == FN_I32:
        _from[DType.int32](src_at, dst, count, pairs)
    elif of == FN_U32:
        _from[DType.uint32](src_at, dst, count, pairs)
    elif of == FN_I64:
        _from[DType.int64](src_at, dst, count, pairs)
    else:
        _from[DType.uint8](src_at, dst, count, pairs)  # a mask's bytes


def ndi_wide(x: FnArray) raises -> List[Float64]:
    """The elements of `x` as float64 numbers, each exactly (an int64 past 2^53 its nearest): one parallel pass."""
    var n = x.count()
    var wide = List[Float64](unsafe_uninit_length=n)
    ndi_cast(x.dtype, x.address, FnArray(Int(wide.unsafe_ptr()), FN_F64, [n]), n)
    return wide^


def ndi_land(mut fields: List[ResultArray], name: String, dst: FnArray, shape_text: String, same: String = "") raises:
    """The field `name` written into the caller's array `dst` and taken out of `fields`. Another shape is refused with
    `shape_text`; `same` not empty: another dtype than the field's is refused with it."""
    for k in range(len(fields)):  # small-loop(the fields of one result: at most two and its notices)
        if fields[k].name != name:
            continue
        var dims = fn_field_dims(fields[k])
        var agree = len(dims) == dst.rank()
        for a in range(len(dims) if agree else 0):  # small-loop(the array's axes: at most 8)
            agree = agree and dims[a] == dst.dims[a]
        if not agree:
            raise Error(shape_text)
        var of = fields[k].dtype
        if same.byte_length() > 0 and dst.dtype != of:
            raise Error(same)
        var is_pair = of == FN_C64 or of == FN_C128
        var to_pair = dst.dtype == FN_C64 or dst.dtype == FN_C128
        if is_pair and not to_pair:
            raise Error("RuntimeError: output must have complex dtype")
        var count = fields[k].count() * (2 if is_pair else 1)
        var src_at = Int(fields[k].data.unsafe_ptr())
        var pairs = to_pair and not is_pair
        ndi_cast(of, src_at, dst, count, pairs)
        _ = fields.pop(k)  # the words above were read from it
        return


def ndi_landed(handle: Int, first: String, output: FnArray, second: String, indices: FnArray, metric: Int) raises -> Int:
    """The RESULT `handle` of an ndimage call whose caller gave `output` (its field `first`) or `indices` (its field
    `second`): what is left of it, 0 when nothing is. `metric`: -1, or 0 .. 2 for distance_transform_edt, _cdt and _bf, whose
    destinations have the answer's own dtype."""
    try:
        ref fields = result_at(handle)[].arrays
        if output.given():
            if metric < 0:
                ndi_land(fields, first, output, "RuntimeError: output shape not correct")
            else:
                ndi_land(fields, first, output, "RuntimeError: distances array has wrong shape",
                         "RuntimeError: distances array must be " + ("int32" if metric == 1 else (
                         "float64" if metric == 0 else "float64 for the Euclidean metric and uint32 for the others")))
        if indices.given():
            ndi_land(fields, second, indices, "RuntimeError: indices array has wrong shape",
                     "RuntimeError: indices array must be int32")
        if len(fields) > 0:
            return handle
        result_release(handle)
        return 0
    except problem:
        result_release(handle)
        raise problem^
