# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the label admission operations (lane typed-core-L3, 2026-12-04; docs/plans/TYPED_CORE.md section 1).

Moved out of bindings/labels_admission_unpack.mojo (UNPACK) unchanged: the integer widening loop, the cast route of
`argmax_rows` (exact int64 then float64 for an integer dtype, the native float64 cast for any other non-float dtype,
none for float32 / float64) and its value-dependent refusals. Typed words only; no Python.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

#: `argmax_rows`' cast routes: the scores as they are, exact int64 widening then the float64 cast, the float64 cast.
comptime LABELS_CAST_NONE = 0
comptime LABELS_CAST_WIDEN_F64 = 1
comptime LABELS_CAST_F64 = 2


def labels_int_width(typestr: String) -> Int:
    """The item width of an integer typestr (any width NumPy hands over), 0
    for any other dtype."""
    if typestr == "<i1" or typestr == "<u1":
        return 1
    if typestr == "<i2" or typestr == "<u2":
        return 2
    if typestr == "<i4" or typestr == "<u4":
        return 4
    if typestr == "<i8" or typestr == "<u8":
        return 8
    return 0


def labels_widen_ints(src: Int, typestr: String, dst: Int, count: Int) raises:
    """`count` integers of `typestr` (int8 / uint8 / int16 / uint16 / int32 /
    uint32 / int64 / uint64) at `src` as int64 words at `dst`: the exact
    values `Array.astype("<i8")` gave, in element ranges across the host's
    cores. A uint64 value above int64's range is refused (OverflowError)."""
    var width = labels_int_width(typestr)
    if width == 0:
        raise Error("TypeError: mojolearn: " + typestr + " is not an integer dtype")
    if count <= 0:
        return
    var signed = typestr.startswith("<i")
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var flags = List[UInt8](length=tasks, fill=UInt8(0))
    var flag_ptr = rebind[MutPointer[UInt8, MutUntrackedOrigin]](flags.unsafe_ptr())

    def _range(t: Int) {imm src, imm dst, imm count, imm chunk, imm width, imm signed, imm flag_ptr}:
        var lo = t * chunk
        if lo >= count:
            return
        var hi = min(lo + chunk, count)
        var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(lo, hi):
            if width == 1:
                if signed:
                    out[i] = MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(i).cast[DType.int64]()
                else:
                    out[i] = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(i).cast[DType.int64]()
            elif width == 2:
                if signed:
                    out[i] = MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(i).cast[DType.int64]()
                else:
                    out[i] = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(i).cast[DType.int64]()
            elif width == 4:
                if signed:
                    out[i] = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(i).cast[DType.int64]()
                else:
                    out[i] = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(i).cast[DType.int64]()
            elif signed:
                out[i] = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(i)
            else:
                var v = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(i)
                if v > UInt64(9223372036854775807):
                    flag_ptr.unsafe_store(t, UInt8(1))
                out[i] = v.cast[DType.int64]()

    host_parallelize(_range, tasks)
    var fits = True
    for t in range(tasks):  # driver-loop: over the widening tasks' flags (at most one per core)
        if flags[t] != UInt8(0):
            fits = False
    _ = flags^
    if not fits:
        raise Error("OverflowError: mojolearn: a uint64 label does not fit int64")


def labels_argmax_cast_route(typestr: String) -> Int:
    """The scores' route to the row argmax: float32 / float64 as they are; any integer width widened exactly to int64
    then cast to float64; any other dtype cast to float64."""
    if typestr == "<f4" or typestr == "<f8":
        return LABELS_CAST_NONE
    if labels_int_width(typestr) > 0:
        return LABELS_CAST_WIDEN_F64
    return LABELS_CAST_F64


def labels_argmax_check_rank(nd: Int) raises:
    """`n_rows, n_cols = scores.shape`'s refusals."""
    if nd < 2:
        raise Error("not enough values to unpack (expected 2, got " + String(nd) + ")")
    if nd > 2:
        raise Error("too many values to unpack (expected 2)")


def labels_argmax_check_cols(cols: Int) raises:
    """A non-empty block needs a column."""
    if cols == 0:
        raise Error("argmax_rows: scores have no columns")
