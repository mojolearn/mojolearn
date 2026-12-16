# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTION ENTRY OF THE BYTE LANGUAGE MODEL (lane lm2b, 2026-12-07; core/schema/functions/lm_byte.json; the route
row core/function_rows_lm2b.mojo): `SmallByteLanguageModelTrainer.parameter_registry(shape=None)` (also reachable as
`LanguageModelTrainer.parameter_registry`, the same class), Python's STATIC method
(bindings/mojolearn/_byte_lm_impl.py:313), as a function of the C library: no trainer is made.

  operation 0 PARAMETER_REGISTRY   address 0 the output (U8), int 0 its capacity, int 1 the shape's state handle (0:
                                   None, the default shape); the result word the answer's byte count. The answer is
                                   Python's list of dicts as JSON text: one {"name", "shape", "offset", "size"} per
                                   tensor in packing order, the keys in the door's insertion order and json.dumps'
                                   default separators (bindings/byte_lm_trainer_native_door.mojo `_registry` :1509,
                                   `_shape_argument` :1770: a value that is not a ByteLanguageModelConfig is refused
                                   "TypeError: shape must be a ByteLanguageModelConfig")

The same registry the config's own method answers (training/byte_lm_member.mojo `_registry_blocks`, query 31): ONE
source, training/byte_lm_checkpoint_codec.mojo ByteShape (names, shapes, offsets). Typed Mojo only. MODULE STATE: none.
Cost (AGENTS.md "Care"): once per call, a walk over the tensors of the model's structure (2 + 9 * n_layers records)
and one copy into the caller's output; no lock, no allocation per tensor beyond the answer's text. Serial by nature: one
ordered text.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_state_entry import member_state_find
from core.native_json_value import json_escape_into
from training.byte_lm_checkpoint_codec import ByteShape, byte_shape_default
from training.byte_lm_member import byte_lm_config_shape

comptime BYTE_LM_FN_ABI = "mojolearn.byte_lm.functions.v1"
comptime BYTE_LM_FN_OPERATIONS = "0 parameter_registry -;"
comptime BYTE_LM_FN_OPERATION_COUNT = 1
comptime BYTE_LM_FN_ADDRESSES = 1
comptime BYTE_LM_FN_INTS = 2
comptime BYTE_LM_FN_FLOATS = 0
comptime BYTE_LM_OP_PARAMETER_REGISTRY = 0
#: the LM_BYTE family number (core/member_families.mojo MEMBER_FAMILY_LM_BYTE; a literal here, as
#: training/byte_lm_schema.mojo `_LM_FAMILY`, so this entry imports no family table)
comptime _LM_FAMILY = 71

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _put(mut dst: List[UInt8], text: String):
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(bytes of one token)
        dst.append(view[i])


def byte_lm_registry_json(shape: ByteShape) -> List[UInt8]:
    """Python's `parameter_registry(shape)` as JSON text: `[{"name": n, "shape": [d, ...], "offset": o, "size": s},
    ...]` in packing order (json.dumps of the door's list, default separators)."""
    var names = shape.names()
    var shapes = shape.shapes()
    var out = List[UInt8]()
    _put(out, "[")
    var offset = 0
    for i in range(len(names)):  # driver-loop: over the parameter tensors (model structure)
        if i:
            _put(out, ", ")
        _put(out, "{\"name\": ")
        json_escape_into(out, names[i])
        _put(out, ", \"shape\": [")
        var count = 1
        for k in range(len(shapes[i])):  # small-loop(one tensor's shape words)
            if k:
                _put(out, ", ")
            _put(out, String(shapes[i][k]))
            count *= shapes[i][k]
        _put(out, "], \"offset\": " + String(offset) + ", \"size\": " + String(count) + "}")
        offset += count
    _put(out, "]")
    return out^


def _shape_of(handle: Int) raises -> ByteShape:
    """The `shape` argument: 0 (None) the default shape, else a live ByteLanguageModelConfig state of this library."""
    if handle == 0:
        return byte_shape_default()
    var entry = member_state_find(handle)
    if entry[].family != _LM_FAMILY:
        raise Error("TypeError: shape must be a ByteLanguageModelConfig")
    return byte_lm_config_shape(entry[].state)


def byte_lm_fn_run(operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int) raises -> Int:
    if na != BYTE_LM_FN_ADDRESSES or np != BYTE_LM_FN_INTS or nf != BYTE_LM_FN_FLOATS or aa == 0 or pp == 0:
        raise Error("RuntimeError: byte LM function entry ABI: invalid request spans")
    if operation != BYTE_LM_OP_PARAMETER_REGISTRY:
        raise Error("RuntimeError: byte LM function entry: unknown operation " + String(operation))
    var a = _IntP(unsafe_from_address=aa)
    var p = _I64P(unsafe_from_address=pp)
    var capacity = Int(p[0])
    var text = byte_lm_registry_json(_shape_of(Int(p[1])))
    var n = len(text)
    if n > capacity:
        raise Error("ValueError: mojolearn core: parameter_registry has " + String(n)
                    + " bytes, more than its output bound " + String(capacity))
    if n > 0 and a[0] == 0:
        raise Error("RuntimeError: byte LM function entry ABI: no output")
    var dst = _U8P(unsafe_from_address=a[0])
    for i in range(n):  # small-loop(the answer's bytes, once per call)
        dst[i] = text[i]
    return n


def byte_lm_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                  sink: NativeDescriptorError) abi("C") -> Int:
    """The entry on every column (module note; no device work). The result word: the answer's byte count."""
    try:
        var n = byte_lm_fn_run(operation, aa, na, pp, np, nf)
        if result:
            _IntP(unsafe_from_address=result)[] = n
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
