# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RANDSTREAM SCHEMA'S PARAMETER HOOK (lane N-RAND, pass 3, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16):
`RandomStream.load_state_dict(state)`'s `state`, a dict {'seed', 'stream', 'counter'} as state_dict() returns it,
read as the door reads it (bindings/randstreams_door.mojo `rs_load_state` :397-417) into the method's option words
(core/schema/randstream.json: the param's option word k = 0):

  [k] [k+1] seed (low, high 32 bits)   [k+2] stream   [k+3] counter   [k+4] 1 (the state was read)

The door's order: a missing key -> "state must hold 'seed', 'stream' and 'counter'"; each entry an integer
(`_u64`: TypeError), in [0, 2**64) (ValueError); then stream below 2**32 and counter at most 2**32
(randstreams/stream_admit.mojo `rs_load_state_check`, the one body). A C dict's values are doubles: a whole value is
the door's int, exact up to 2**53. EVERY state is served exactly (lane AUDIT-P3-N-RAND: the lane refused an entry
past 2**53, which Python takes): `state` may also be given as an INTEGERS value (MOJOLEARN_VALUE_INTEGERS, its
SchemaValue `exact` words) of the three int64 words state_dict's RESULT answers, [seed, stream, counter], the seed as
its 64 bits (two's complement in int64, as the RESULT gives it); a dict entry past 2**53 is refused in words naming
that form (a double cannot hold it, so it is never rounded).

`rs_seed_hook` (lane AUDIT-P3-N-RAND): a 64-bit seed of RandomStream / Sobol / Halton (`seed`, NEW words [k] [k+1]
its low / high 32 bits) and of a copula's rvs (`random_state`, option words [k] [k+1]): Python takes any integer in
[0, 2**64) (bindings/randstreams_door.mojo `_u64`, bindings/mcrisk_native_door.mojo `_seed`). A C INT is an int64,
so a seed in [2**63, 2**64) travels as its DECIMAL TEXT ("18446744073709551615"), parsed exactly here; an int below
2**63 as an INT (or as its text: the same seed). None is seed 0. The refusals are the parameter's own words: a
negative int its "min" text (checked by the reader before the hook), a text that is not decimal digits its str kind
text (Python refuses a str seed with those words), a text at or past 2**64 its "max" text.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Light: it imports the schema types and text helpers only (the generated table, which the
Python images compile too, imports this file). Once per construction or call. Serial by nature.
"""
from std.math import floor, isfinite
from std.memory import bitcast
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_text_format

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
            + " is past 2**53, which a C dict value (a double) does not hold exactly; give state as the three "
            + "int64 words of state_dict's RESULT, [seed, stream, counter] (MOJOLEARN_VALUE_INTEGERS), which are exact")
        return False
    out_word = UInt64(Int(v))
    return True


def rs_state_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                  validate: Bool) raises:
    """load_state_dict's `state` (module note): a dict, or the three exact int64 words of state_dict's RESULT."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_NUMBERS and len(value.exact) == 3:
        # [seed (its 64 bits), stream, counter] as MOJOLEARN_VALUE_INTEGERS (lane AUDIT-P3-N-RAND): exact for every
        # state Python serves; stream and counter in [0, 2**64) as `_u64` reads them, then the door's last check
        if value.exact[1] < 0:
            _ = schema_hook_refuse(validate, "ValueError: " + String(_WHO) + ": stream must be in [0, 2**64)")
            return
        if value.exact[2] < 0:
            _ = schema_hook_refuse(validate, "ValueError: " + String(_WHO) + ": counter must be in [0, 2**64)")
            return
        var exact_stream = UInt64(Int(value.exact[1]))
        var exact_counter = UInt64(Int(value.exact[2]))
        if validate:
            rs_load_state_check(exact_stream, exact_counter, String(_WHO))
        elif exact_stream >= UInt64(RS_TWO_POW_32) or exact_counter > UInt64(RS_TWO_POW_32):
            return
        _state_words(words, p.index, bitcast[DType.uint64](value.exact[0]), exact_stream, exact_counter)
        return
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
    _state_words(words, p.index, seed, stream, counter)


def _state_words(mut words: List[Float64], k: Int, seed: UInt64, stream: UInt64, counter: UInt64):
    """The method's option words of a read state (module note): [k] [k+1] the seed's low / high 32 bits, [k+2] stream,
    [k+3] counter (both checked below 2**32 + 1: exact in a double), [k+4] 1."""
    schema_word_put(words, k, Float64(Int(seed & UInt64(0xFFFFFFFF))))
    schema_word_put(words, k + 1, Float64(Int(seed >> 32)))
    schema_word_put(words, k + 2, Float64(Int(stream)))
    schema_word_put(words, k + 3, Float64(Int(counter)))
    schema_word_put(words, k + 4, 1.0)


def _decimal_u64(text: String, mut bits: UInt64) -> Int:
    """A seed's decimal text: 0 when it is not a nonempty run of the digits 0-9, 2 when it is at or past 2**64,
    else 1 with its exact value in `bits`."""
    var raw = text.as_bytes()
    if len(raw) == 0:
        return 0
    var acc = UInt64(0)
    var over = False
    for k in range(len(raw)):  # small-loop(the digits of one seed text, once per construction or call)
        var c = Int(raw[k])
        if c < 48 or c > 57:
            return 0
        var digit = UInt64(c - 48)
        if over or acc > (~UInt64(0) - digit) // UInt64(10):
            over = True
        else:
            acc = acc * UInt64(10) + digit
    if over:
        return 2
    bits = acc
    return 1


def rs_seed_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                 validate: Bool) raises:
    """A 64-bit seed (module note): an INT in [0, 2**63), a decimal TEXT in [0, 2**64), None (0), packed as its low
    and high 32 bits into words [k] [k+1] (k the param's pack index)."""
    ref p = e.params[at]
    ref value = finals[at]
    var bits = UInt64(0)
    if value.kind == SCHEMA_VALUE_INT:
        if value.integer < 0:
            # (validating, the reader refused it with the "min" text before the hook: core/member_schema.mojo
            # `_value_phase`, a hook's own number checks first)
            _ = schema_hook_refuse(validate, schema_text_format(p.low_text, value, e.name))
            return
        bits = UInt64(Int(value.integer))
    elif value.kind == SCHEMA_VALUE_TEXT:
        var parsed = _decimal_u64(value.text, bits)
        if parsed == 0:
            # not a decimal integer: Python's words for a str seed (the param's str kind text, which the reader
            # leaves to a hook)
            var kind_text = String("")
            if SCHEMA_VALUE_TEXT < len(p.kind_texts):
                kind_text = p.kind_texts[SCHEMA_VALUE_TEXT].copy()
            _ = schema_hook_refuse(validate, schema_text_format(kind_text, value, e.name))
            return
        if parsed == 2:
            _ = schema_hook_refuse(validate, schema_text_format(p.high_text, value, e.name))
            return
    elif value.kind != SCHEMA_VALUE_NONE:
        # every other kind is refused by the param's kind texts before the hook (validating); packing: nothing
        var other = String("")
        if value.kind >= 0 and value.kind < len(p.kind_texts):
            other = p.kind_texts[value.kind].copy()
        _ = schema_hook_refuse(validate, schema_text_format(other, value, e.name))
        return
    schema_word_put(words, p.index, Float64(Int(bits & UInt64(0xFFFFFFFF))))
    schema_word_put(words, p.index + 1, Float64(Int(bits >> 32)))
