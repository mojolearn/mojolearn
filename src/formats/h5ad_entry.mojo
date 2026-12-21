# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE .h5ad READER'S TYPED ENTRY (lane hdf5, 2026-12-07; brief item 3): core/h5ad_read.mojo through the generic C
function call (core/schema/functions/h5ad.json; route row core/function_rows_h5ad.mojo), so every language reads an
AnnData file's elements with no Python library.

  0 read_h5ad

THE REQUEST (descriptor; borrowed until return):
  addresses (H5AD_FN_ADDRESSES 2): 0 path's text, 1 keys' TEXTS (the keys joined by chr(31))
  ints (H5AD_FN_INTS 4): 0 path's byte length, 1 keys' byte length, 2 keys' item count, 3 keys given (the schema's
    none_flag_word: 0 for None, every element read)
  floats: none.
THE RESULT WORD: the RESULT this entry mints: `keys` and `kinds` (TEXT), then one field per element value, named by
the element's key (core/h5ad_read.mojo, THE ELEMENTS).

CARE: once per call: the texts read once, the file read once, each element decoded once into its field. No state.
File work only: the same entry on every column and mode."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import fn_text, FnIntPtr
from core.fn_words import fn_given
from formats.h5ad_read import h5ad_read

comptime H5AD_FN_ABI = "mojolearn.h5ad.functions.v1"
comptime H5AD_FN_OPERATION_COUNT = 1
comptime H5AD_FN_OPERATIONS = "0 read_h5ad -"
comptime H5AD_FN_ADDRESSES = 2
comptime H5AD_FN_INTS = 4
comptime H5AD_FN_FLOATS = 0

comptime _OP_READ_H5AD = 0
comptime _A_PATH = 0
comptime _A_KEYS = 1
comptime _Q_PATH_LEN = 0
comptime _Q_KEYS_LEN = 1
comptime _Q_KEYS_COUNT = 2
comptime _Q_KEYS_GIVEN = 3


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


def h5ad_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The .h5ad reader's typed entry (module note)."""
    try:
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
