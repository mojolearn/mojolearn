# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE .h5ad READER'S TYPED ENTRY (lane hdf5, 2026-12-07; brief item 3): core/h5ad_read.mojo through the generic C
function call (core/schema/functions/h5ad.json; route row core/function_rows_h5ad.mojo), so every language reads an
AnnData file's elements with no Python library.

  0 read_h5ad
  1 write_h5ad (lane w631, 2026-12-23: formats/h5ad_write.mojo over formats/hdf5_write.mojo)

THE REQUEST of read_h5ad (descriptor; borrowed until return):
  addresses (H5AD_FN_ADDRESSES 2): 0 path's text, 1 keys' TEXTS (the keys joined by chr(31))
  ints (H5AD_FN_INTS 4): 0 path's byte length, 1 keys' byte length, 2 keys' item count, 3 keys given (the schema's
    none_flag_word: 0 for None, every element read)
  floats: none.
THE RESULT WORD: the RESULT this entry mints: `keys` and `kinds` (TEXT), then one field per element value, named by
the element's key (core/h5ad_read.mojo, THE ELEMENTS).
THE REQUEST of write_h5ad (core/schema/functions/h5ad.json write_h5ad):
  addresses (H5AD_WRITE_ADDRESSES 3): 0 filepath's text, 1 compression's text, 2 as_dense's TEXTS (joined by chr(31))
  ints (H5AD_WRITE_INTS 10): 0 filepath's byte length, 1 adata's state handle (a SingleCellData), 2 compression's byte
    length, 3 compression given, 4 compression_opts, 5 compression_opts given, 6 as_dense's byte length, 7 as_dense's
    item count, 8 as_dense given, 9 convert_strings_to_categoricals
  floats: none. THE RESULT WORD: 0 (AnnData's write_h5ad returns None).
THE CONTAINER IS READ THROUGH ITS OWN ACCESSORS (lane w630's formats/single_cell_data.mojo, plan Design 3: `keys`
(slot) and `get` (slot, key), each `get` a RESULT in read_h5ad's form for the element at that path, borrowing the
container's bytes): the RESULTs are held until the file is written and released after, every one, refused or not.

CARE: once per call: the texts read once, the file read (or written) once, each element decoded once into its field
(or written once from the container's buffers, lent in place). No state. File work only: the same entry on every
column and mode."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import fn_text, FnIntPtr, FN_TEXT
from core.fn_words import fn_given
from core.result_store import result_at, result_release
from formats.h5ad_read import h5ad_read
from formats.h5ad_write import (
    H5adElement, H5adWriteOptions, h5ad_elements_add, h5ad_write, h5ad_compression_level, h5ad_as_dense,
)
from formats.single_cell_data import single_cell_data_at  # lane w630: the container of a state handle (module note)

comptime H5AD_FN_ABI = "mojolearn.h5ad.functions.v1"
comptime H5AD_FN_OPERATION_COUNT = 2
comptime H5AD_FN_OPERATIONS = "0 read_h5ad -;1 write_h5ad -"
comptime H5AD_FN_ADDRESSES = 2
comptime H5AD_FN_INTS = 4
comptime H5AD_FN_FLOATS = 0
comptime H5AD_WRITE_ADDRESSES = 3
comptime H5AD_WRITE_INTS = 10

comptime _OP_READ_H5AD = 0
comptime _OP_WRITE_H5AD = 1
comptime _A_PATH = 0
comptime _A_KEYS = 1
comptime _Q_PATH_LEN = 0
comptime _Q_KEYS_LEN = 1
comptime _Q_KEYS_COUNT = 2
comptime _Q_KEYS_GIVEN = 3
comptime _WA_PATH = 0
comptime _WA_COMPRESSION = 1
comptime _WA_AS_DENSE = 2
comptime _WQ_PATH_LEN = 0
comptime _WQ_ADATA = 1
comptime _WQ_COMPRESSION_LEN = 2
comptime _WQ_COMPRESSION_GIVEN = 3
comptime _WQ_OPTS = 4
comptime _WQ_OPTS_GIVEN = 5
comptime _WQ_AS_DENSE_LEN = 6
comptime _WQ_AS_DENSE_COUNT = 7
comptime _WQ_AS_DENSE_GIVEN = 8
comptime _WQ_CONVERT = 9

#: the container's slots, in AnnData's order (anndata/_io/specs/methods.py read_anndata's list)
comptime _SLOTS = "X obs var obsm varm obsp varp layers uns raw"


def _keys(address: Int, length: Int, var count: Int) raises -> List[String]:
    """The keys lent as TEXTS (count items joined by chr(31)); an empty list lends no bytes and no items. ONE key given
    as a plain str (a TEXT value: its bytes and no item count, `keys="X"`) is the list of that one key (was read as no
    keys at all)."""
    var items = List[String]()
    if count == 0:
        if length == 0:
            return items^
        count = 1
    var text = fn_text(address, length)
    var bytes = text.as_bytes()
    var start = 0
    for k in range(len(bytes)):  # small-loop(the keys' bytes: a few names)
        if Int(bytes[k]) == 31:
            items.append(String(text[byte=start:k]))
            start = k + 1
    items.append(String(text[byte=start:len(bytes)]))
    if len(items) != count:
        raise Error("RuntimeError: mojolearn core: a TEXT list lent " + String(len(items)) + " items, its count says "
            + String(count))
    return items^


def _field_texts(data: List[UInt8]) -> List[String]:
    """A TEXT field's values (a RESULT's `keys` / `kinds`): once per RESULT."""
    var out = List[String]()
    var start = 0
    for k in range(len(data)):  # small-loop(a few names' bytes)
        if data[k] == 0:
            var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](
                unsafe_from_address=Int(data.unsafe_ptr()) + start), length=k - start)
            out.append(String(StringSlice(unsafe_from_utf8=span)))
            start = k + 1
    return out^


def h5ad_write_container(path: String, handle: Int, options: H5adWriteOptions) raises:
    """write_h5ad of the container `handle` (module note, THE CONTAINER): each slot's elements through `keys` /
    `get`, borrowed from the RESULTs `get` answers, written by formats/h5ad_write.mojo `h5ad_write`; every RESULT
    released after the write, refused or not."""
    var data = single_cell_data_at(handle)
    var held = List[Int]()
    try:
        var elements = List[H5adElement]()
        var slots = String(_SLOTS).split(" ")
        for s in range(len(slots)):  # small-loop(the container's ten slots)
            var slot = String(slots[s])
            var keys = data[].keys(slot)
            for k in range(len(keys)):  # driver-loop: over the slot's elements (one RESULT each)
                var r = data[].get(slot, keys[k])
                held.append(r)
                var res = result_at(r)
                var element_keys = List[String]()
                var element_kinds = List[String]()
                for f in range(len(res[].arrays)):  # small-loop(the RESULT's fields: its two name lists found)
                    if res[].arrays[f].name == "keys" and res[].arrays[f].dtype == FN_TEXT:
                        element_keys = _field_texts(res[].arrays[f].data)
                    elif res[].arrays[f].name == "kinds" and res[].arrays[f].dtype == FN_TEXT:
                        element_kinds = _field_texts(res[].arrays[f].data)
                h5ad_elements_add(elements, element_keys, element_kinds, res[].arrays)
        h5ad_write(path, elements^, options)
    finally:
        for k in range(len(held)):  # small-loop(the RESULTs held for the write)
            result_release(held[k])


def h5ad_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The .h5ad reader's and writer's typed entry (module note)."""
    try:
        if operation == _OP_WRITE_H5AD:
            if na != H5AD_WRITE_ADDRESSES or np != H5AD_WRITE_INTS or nf != H5AD_FN_FLOATS or not aa or not pp:
                raise Error("RuntimeError: h5ad function entry: the write_h5ad request layout differs")
            var wa = FnIntPtr(unsafe_from_address=aa)
            var wq = FnIntPtr(unsafe_from_address=pp)
            var filepath = fn_text(wa[_WA_PATH], wq[_WQ_PATH_LEN])
            var options = H5adWriteOptions()
            var compression = String("")
            var compression_given = fn_given(wq, _WQ_COMPRESSION_GIVEN)
            if compression_given:
                compression = fn_text(wa[_WA_COMPRESSION], wq[_WQ_COMPRESSION_LEN])
            options.level = h5ad_compression_level(compression, compression_given, wq[_WQ_OPTS],
                                                   fn_given(wq, _WQ_OPTS_GIVEN))
            if fn_given(wq, _WQ_AS_DENSE_GIVEN):
                options.as_dense = h5ad_as_dense(_keys(wa[_WA_AS_DENSE], wq[_WQ_AS_DENSE_LEN], wq[_WQ_AS_DENSE_COUNT]))
            options.convert = wq[_WQ_CONVERT] != 0
            h5ad_write_container(filepath, wq[_WQ_ADATA], options)
            if result:
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
            return 0
        if na != H5AD_FN_ADDRESSES or np != H5AD_FN_INTS or nf != H5AD_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: h5ad function entry: the request layout differs")
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        if operation != _OP_READ_H5AD:
            raise Error("RuntimeError: unknown h5ad function " + String(operation))
        var path = fn_text(a[_A_PATH], q[_Q_PATH_LEN])
        var given = fn_given(q, _Q_KEYS_GIVEN)
        var keys = List[String]()
        if given:
            keys = _keys(a[_A_KEYS], q[_Q_KEYS_LEN], q[_Q_KEYS_COUNT])
        var handle = h5ad_read(path, keys, not given)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
