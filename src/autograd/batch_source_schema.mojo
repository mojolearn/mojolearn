# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BatchSource's construction hook (core/schema/nn_session.json, the C16 hook of its `path`), a LEAF of the schema
table: lane wire-core2 (2026-12-07) moved `batch_source_new_hook` here from autograd/session_member.mojo, unchanged,
to break the module cycle core/member_schema_table.mojo (which imports every schema hook) -> autograd/session_member.mojo
-> core/member_schema_table.mojo (session_member reads SCHEMA_PACKAGE_VERSION). A cycle across these modules can make
the compiler hang with no message (AGENTS.md part 6). This module imports no member, no door, no resolver and no
schema table: the session's argument reader (autograd/session_op_admit.mojo), the BatchSource field names
(autograd/batch_source.mojo) and the schema's value types only. Once per BatchSource construction.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_BOOL
from autograd.session_op_admit import SessionArgs
from autograd.batch_source import batch_source_field, BS_FIELD_TARGETS

#: NEW word 0 of a BatchSource state (autograd/session_member.mojo reads it from here: one constant)
comptime SESSION_KIND_BATCH_SOURCE = 1


def batch_source_new_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """The C16 hook of BatchSource's `path` (core/schema/nn_session.json): the NEW words from the constructor's
    finals (path, batch_size, inputs, target, shuffle, seed, bucket_batches): [1 (the kind), batch_size, shuffle,
    seed low, seed high, bucket_batches, target code, input count, input codes ..., path byte count, the path's
    bytes eight per word]. Every value is admitted here in the door's words (bindings/batch_source_pyapi_door.mojo
    `_open`); `validate` False packs only (never raises: a value that would be refused packs as 0)."""
    var a = SessionArgs(Int(finals.unsafe_ptr()), len(finals))
    if not validate:
        words.clear()
        words.append(Float64(SESSION_KIND_BATCH_SOURCE))
        return
    if not a.is_text(0):
        raise Error("TypeError: expected str, bytes or os.PathLike object, not " + a.type_name(0))
    var path = a.text(0)
    if not a.is_int(1):
        raise Error("TypeError: BatchSource: batch_size must be an integer")
    var batch = a.integer(1, "batch_size")
    var inputs = List[String]()
    if a.nil(2):
        inputs.append(String("steps"))  # the default inputs=("steps", "lengths") (ops.py:4479)
        inputs.append(String("lengths"))
    elif a.kind(2) == SCHEMA_VALUE_TEXT and len(finals[2].texts) > 0:
        for k in range(len(finals[2].texts)):  # small-loop(names: the requested fields)
            inputs.append(finals[2].texts[k].copy())
    else:
        raise Error("TypeError: BatchSource: inputs must be a tuple of field names")
    var has_target = not a.nil(3)
    var target = String("")
    if has_target:
        if not a.is_text(3):
            raise Error("TypeError: BatchSource: target must be 'targets' or None")
        target = a.text(3)
    if a.kind(4) != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: BatchSource: shuffle must be True or False")
    var shuffle = a.truthy(4)
    var seed = a.seed64(5, "seed")
    if not a.is_int(6):
        raise Error("TypeError: BatchSource: bucket_batches must be an integer")
    var bucket = a.integer(6, "bucket_batches")
    words.clear()
    words.append(Float64(SESSION_KIND_BATCH_SOURCE))
    if batch < 1:
        raise Error("ValueError: BatchSource: batch_size must be >= 1")
    if bucket < 1:
        raise Error("ValueError: BatchSource: bucket_batches must be >= 1")
    if len(inputs) < 1:
        raise Error("ValueError: BatchSource: inputs names at least one field")
    words.append(Float64(batch))
    words.append(1.0 if shuffle else 0.0)
    words.append(Float64(Int(seed & 0xFFFFFFFF)))
    words.append(Float64(Int(seed >> 32)))
    words.append(Float64(bucket))
    var target_code = 0
    if has_target:
        if batch_source_field(target) != BS_FIELD_TARGETS:
            raise Error("ValueError: BatchSource: target must be 'targets' or None")
        target_code = BS_FIELD_TARGETS
    words.append(Float64(target_code))
    words.append(Float64(len(inputs)))
    for k in range(len(inputs)):  # small-loop(names: the requested fields)
        words.append(Float64(batch_source_field(inputs[k])))
    var count = path.byte_length()
    if count == 0:
        raise Error("ValueError: path must be a non-empty path")
    words.append(Float64(count))
    var start = len(words)
    words.resize(start + (count + 7) // 8, 0.0)
    var dst = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()) + 8 * start)
    var bytes = path.as_bytes()
    for j in range(count):  # small-loop(the path's bytes, once per construction)
        dst[unsafe_offset=j] = bytes[j]
