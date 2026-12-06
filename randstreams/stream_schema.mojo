# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RANDSTREAM SCHEMA'S PARAMETER HOOK (lane N-RAND, pass 3, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16):
`RandomStream.load_state_dict(state)`'s `state`, a dict {'seed', 'stream', 'counter'} as state_dict() returns it,
read as the door reads it (bindings/randstreams_door.mojo `rs_load_state` :397-417) into the method's option words
(core/schema/randstream.json: the param's option word k = 0):

  [k] [k+1] seed (low, high 32 bits)   [k+2] stream   [k+3] counter   [k+4] 1 (the state was read)

The door's order: a missing key -> "state must hold 'seed', 'stream' and 'counter'"; each entry an integer
(`_u64`: TypeError), in [0, 2**64) (ValueError); then stream below 2**32 and counter at most 2**32
(randstreams/stream_admit.mojo `rs_load_state_check`, the one body). A C dict's values are doubles: a whole value is
the door's int; a seed past 2**53 is refused in words (a double does not hold it exactly: c_pending, the lane's
RESULT). Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)`
(`validate` False: pack only, never raise). Light: it imports the schema types and the admission body only (the
generated table, which the Python images compile too, imports this file). Once per call. Serial by nature.
"""
from std.math import floor, isfinite
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT
from core.member_schema_text import schema_word_put, schema_hook_refuse

comptime RS_TWO_POW_32 = 4294967296
comptime _WHO = "RandomStream.load_state_dict"
comptime _EXACT = 9007199254740992.0  # 2**53


def rs_load_state_check(stream: UInt64, counter: UInt64, who: String) raises:
    """`rs_load_state`'s last check (bindings/randstreams_door.mojo:412-413). Here, not in
    randstreams/stream_admit.mojo, so this light file imports no kernel module; stream_admit re-exports it."""
    if stream >= UInt64(RS_TWO_POW_32) or counter > UInt64(RS_TWO_POW_32):
        raise Error("ValueError: " + who + ": stream must be below 2**32 and counter at most 2**32")


def _entry(value: SchemaValue, key: String) -> Int:
    """The index of text key `key` in a DICT value, -1 when absent (a numeric-keyed dict has none)."""
    for i in range(len(value.keys)):  # small-loop(the dict's entries: three)
        if value.keys[i] == key:
            return i
    return -1


def _whole(value: SchemaValue, at: Int, name: String, validate: Bool, mut out_word: UInt64) raises -> Bool:
    """`_u64` of one entry: an integer (a whole double), in [0, 2**64); False when refused (packing: nothing)."""
    var v = value.numbers[at]
    if not isfinite(v) or v != floor(v):
        _ = schema_hook_refuse(validate, "TypeError: " + String(_WHO) + ": " + name + " must be an integer")
        return False
    if v < 0.0:
        _ = schema_hook_refuse(validate, "ValueError: " + String(_WHO) + ": " + name + " must be in [0, 2**64)")
        return False
    if v >= _EXACT:
        _ = schema_hook_refuse(validate, "ValueError: mojolearn core C API: " + String(_WHO) + ": " + name
            + " is past 2**53, which a C dict value (a double) does not hold exactly; make the stream with "
            + "RandomStream(seed, stream) and draw to the counter instead")
        return False
    out_word = UInt64(Int(v))
    return True


def rs_state_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                  validate: Bool) raises:
    """load_state_dict's `state` (module note)."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind != SCHEMA_VALUE_DICT:
        _ = schema_hook_refuse(validate, "TypeError: " + String(_WHO) + ": state must be a dict with 'seed', "
            + "'stream' and 'counter' (as state_dict returns it)")
        return
    var n = len(value.keys)
    var s = _entry(value, "seed")
    var t = _entry(value, "stream")
    var c = _entry(value, "counter")
    if s < 0 or t < 0 or c < 0 or len(value.numbers) < n:
        _ = schema_hook_refuse(validate, "ValueError: " + String(_WHO) + ": state must hold 'seed', 'stream' and "
            + "'counter'")
        return
    var seed = UInt64(0)
    var stream = UInt64(0)
    var counter = UInt64(0)
    if not _whole(value, s, "seed", validate, seed):
        return
    if not _whole(value, t, "stream", validate, stream):
        return
    if not _whole(value, c, "counter", validate, counter):
        return
    if validate:
        rs_load_state_check(stream, counter, String(_WHO))
    elif stream >= UInt64(RS_TWO_POW_32) or counter > UInt64(RS_TWO_POW_32):
        return
    schema_word_put(words, p.index, Float64(Int(seed & UInt64(0xFFFFFFFF))))
    schema_word_put(words, p.index + 1, Float64(Int(seed >> 32)))
    schema_word_put(words, p.index + 2, Float64(Int(stream)))
    schema_word_put(words, p.index + 3, Float64(Int(counter)))
    schema_word_put(words, p.index + 4, 1.0)
