# SPDX-License-Identifier: Apache-2.0
# PACK of the metric programs (lane metric-programs-2, 2026-11-12): arena
# words copied into a new result Array. One function for the copies that
# were `MxArena.words` (bindings/metrics_exp_common.mojo) and
# `mc_arena_f64_array` / `mc_arena_i64_array` (bindings/mcls_common.mojo).
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.arena_prog_run import MetricArenaOwner
from bindings.family_common_pack import family_array
from bindings.classical_arrays_door import classical_address, classical_wrap_array
from bindings.native_array_storage_door import native_array_unfilled, native_array_keep_prefix
from bindings.py_cpython_table import cpython_table
from bindings.py_balanced import py_setitem
from bindings.optimizer_public_words_unpack import stash_python_error


def metric_arena_array(arena: MetricArenaOwner, off: Int, words: Int, shape: PythonObject, typestr: String,
                       context: PythonObject) raises -> PythonObject:
    """PACK `Array._owned(prog.words(off, words, code), shape, typestr)`: a
    copy of `words` arena words as a new Array."""
    var result = family_array(shape, typestr, context)
    if words > 0:
        unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(result))),
                      src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=arena.base() + 4 * off), count=words)
        _ = result  # keep the Python object alive through the native copy above
    return result


def metric_f64_array(values: List[Float64], context: PythonObject) raises -> PythonObject:
    """PACK: binary64 values as a new 1-D `<f8` Array."""
    var result = family_array(Python.tuple(PythonObject(len(values))), "<f8", context)
    if len(values) > 0:
        unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(result))),
                      src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                      count=len(values))
        _ = result  # keep the Python object alive through the native copy above
    return result


# ---------------------------------------------------------------- sized outputs
# Lane typed-core-L8, wave 4d (2026-12-04): the rule for an entry output whose
# length is known only after the run (core/metrics_curve_entry.mojo "SIZED
# OUTPUTS"). The door allocates each output at its bound with
# `metric_sized_store` (no fill: the entry writes every kept item), the entry
# writes the first `count` items and returns `count`, and `metric_prefix_array`
# keeps those items without copying them again.


def metric_sized_store(bound: Int) raises -> PythonObject:
    """A binary64 array.array of `bound` items for an entry to write (its
    contents are not initialised; `bound` 0: an empty store)."""
    return native_array_unfilled("d", bound)


# The largest sized-output store cut by ob_size alone (see `metric_prefix_array`):
# 128 KiB, glibc's default mmap threshold and past macOS's small region.
comptime _SIZED_KEEP_BYTES = 131072


def metric_prefix_array(store: PythonObject, bound: Int, count: Int, empty: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    """PACK of a sized output: the first `count` of the `bound` binary64
    items an entry wrote into `store` (`metric_sized_store`), as an owning
    1-D `<f8` Array. The store is cut in place (CPython's own slice
    deletion, `store[count:] = empty` with `empty` an empty binary64
    array.array: the kept items are not copied; the array resizes its block
    by its own rule) and wrapped, as `metric_arena_array` wrapped its copy.

    ONE COPY AT EVERY SIZE (lane typed-core-L8 wave 4e): the entry's copy
    into the store is the only copy of the rows, as the old door's arena ->
    exact Array copy was. CPython's slice cut (Modules/arraymodule.c
    array_ass_subscr -> array_resize) reallocates for any cut of 16 items or
    more, and a realloc may copy the kept items: pymalloc (blocks <= 512
    bytes) copies on a shrink below 3/4, and the platform allocators move
    small-region blocks. So a store of at most _SIZED_KEEP_BYTES is cut by
    ob_size alone (`native_array_keep_prefix`: no realloc, the block kept,
    at most that many bytes held past the count); a larger store is a
    system block past the mmap threshold (glibc: mremap / chunk split,
    macOS: large-region shrink), whose realloc shrinks in place and
    returns the unused tail."""
    return metric_prefix_typed(store, bound, count, 8, "<f8", empty, context)


def metric_sized_store_f32(bound: Int) raises -> PythonObject:
    """A float32 array.array of `bound` items for an entry to write (lane typed-core-L8 wave 4f: the float32 sized
    outputs, e.g. precision_recall_curve's three arrays; contents not initialised)."""
    return native_array_unfilled("f", bound)


def metric_prefix_typed(store: PythonObject, bound: Int, count: Int, itemsize: Int, typestr: String,
                        empty: PythonObject, context: PythonObject) raises -> PythonObject:
    """`metric_prefix_array` for a store of `itemsize`-byte items wrapped as `typestr` (`empty`: an empty
    array.array of the store's typecode). The same one-copy cut (lane typed-core-L8 wave 4f)."""
    if count < 0 or count > bound:
        raise Error("RuntimeError: a sized output's count exceeds its bound")
    if count < bound and not (bound * itemsize <= _SIZED_KEEP_BYTES and native_array_keep_prefix(store, count)):
        var start = PythonObject(count)
        var stop = PythonObject(None)
        var raw = cpython_table()[].PySlice_New(start._obj_ptr, stop._obj_ptr, stop._obj_ptr)
        _ = start  # alive through the native call above
        _ = stop
        if not raw:
            var failure = stash_python_error()
            raise failure^
        var bounds = PythonObject(from_owned=raw)
        py_setitem(store, bounds, empty)
    return classical_wrap_array(store, Python.tuple(PythonObject(count)), typestr, "C", context)
