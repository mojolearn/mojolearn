# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GENERATOR SCHEMA'S PARAMETER HOOKS (lane NN2b OPTIM-FN, 2026-12-07; docs/plans/SCHEMA_READER_SPEC.md C16): the two
dict arguments of `training.Generator` (core/schema/nn_generator.json), read as the doors read them into the method's
option words (k the param's pack index):

  gen_state_hook  load_state_dict(state): {'seed', 'counter'} as state_dict returns it (bindings/
                  generator_state_native_pack.mojo `generator_restore` / `generator_validate`: state["seed"] and
                  state["counter"] by int(), then the ranges), or the two exact int64 words [seed, counter] of
                  state_dict's RESULT (MOJOLEARN_VALUE_INTEGERS: a seed past 2**53 is exact only that way).
                  words [k] [k+1] the seed's low / high 32 bits, [k+2] counter, [k+3] 1 (the state was read)
  gen_key_hook    dropout_backward(dy, key): the key dropout returned, {'seed', 'stream', 'p', 'scale', 'offset'}
                  (bindings/generator_draw_native_door.mojo `_dropout_key`: each field present, the ints whole).
                  words [k] [k+1] seed low / high, [k+2] stream, [k+3] offset, [k+4] p, [k+5] scale, [k+6] 1

A C dict's values are doubles: an integer entry is a whole double, exact up to 2**53; an entry past it is refused in
words naming the exact form (never rounded). Python's int-versus-float type check of a key field reads here as
"whole" for the int fields (a C double carries no Python type).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Light: it imports the schema types and text helpers only. Once per call. Serial by nature.
"""
from std.math import floor, isfinite
from std.memory import bitcast
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NUMBERS
from core.member_schema_text import schema_word_put, schema_hook_refuse
from core.schedule_words import SCHEMA_NONE_NAN_BITS

comptime GEN_TWO_POW_32 = 4294967296
comptime _EXACT = 9007199254740992.0  # 2**53
comptime _SEED_TEXT = "Generator: seed must be in [0, 2^64)"
comptime _COUNTER_TEXT = "Generator: counter must be in [0, 2^32], including exhaustion"
comptime _KEY_WHO = "Generator.dropout_backward"


def gen_state_check(seed_negative: Bool, counter: Int) raises:
    """`generator_validate`'s ranges (the seed's upper end is the word's own: 64 bits)."""
    if seed_negative:
        raise Error(String(_SEED_TEXT))
    if counter < 0 or counter > GEN_TWO_POW_32:
        raise Error(String(_COUNTER_TEXT))


def _entry(value: SchemaValue, key: String) -> Int:
    """The index of text key `key` in a DICT value, -1 when absent."""
    for i in range(len(value.keys)):  # small-loop(the dict's entries: at most five)
        if value.keys[i] == key:
            return i
    return -1


def _whole(value: SchemaValue, at: Int, what: String, validate: Bool, mut word: Int) raises -> Bool:
    """An integer entry (a whole double below 2**53 in magnitude); False when refused (packing: nothing)."""
    var v = value.numbers[at]
    if not isfinite(v) or v != floor(v):
        _ = schema_hook_refuse(validate, what)
        return False
    if v >= _EXACT or v <= -_EXACT:
        _ = schema_hook_refuse(validate, "ValueError: mojolearn core C API: Generator: a dict entry past 2**53 is "
            + "not exact in a C double; give load_state_dict's state as the two int64 words [seed, counter] of "
            + "state_dict's RESULT (MOJOLEARN_VALUE_INTEGERS)")
        return False
    word = Int(v)
    return True


def gen_key_real(value: SchemaValue, at: Int, what: String, validate: Bool) raises -> Bool:
    """A float entry of a dropout key (`_dropout_key_field(key, name, False)`): a number; an entry given as a text, or
    as None (the NONE NaN), is refused in `what`. False when refused (packing: nothing). Once per field per call."""
    if at < len(value.texts) and value.texts[at].byte_length() > 0:
        _ = schema_hook_refuse(validate, what)
        return False
    if bitcast[DType.uint64](value.numbers[at]) == SCHEMA_NONE_NAN_BITS:
        _ = schema_hook_refuse(validate, what)
        return False
    return True


def _seed_words(mut words: List[Float64], k: Int, seed: UInt64):
    schema_word_put(words, k, Float64(Int(seed & UInt64(0xFFFFFFFF))))
    schema_word_put(words, k + 1, Float64(Int(seed >> 32)))


def gen_state_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """load_state_dict's `state` (module note)."""
    ref p = e.params[at]
    ref value = finals[at]
    var k = p.index
    if value.kind == SCHEMA_VALUE_NUMBERS and len(value.exact) == 2:
        var counter = Int(value.exact[1])
        if validate:
            gen_state_check(False, counter)
        elif counter < 0 or counter > GEN_TWO_POW_32:
            return
        _seed_words(words, k, bitcast[DType.uint64](value.exact[0]))
        schema_word_put(words, k + 2, Float64(counter))
        schema_word_put(words, k + 3, 1.0)
        return
    if value.kind != SCHEMA_VALUE_DICT:
        # Python subscripts the state (state["seed"]): another kind is no mapping
        _ = schema_hook_refuse(validate, "TypeError: Generator.load_state_dict: state must be a dict with 'seed' and "
            + "'counter' (as state_dict returns it)")
        return
    var s = _entry(value, "seed")
    if s < 0 or len(value.numbers) <= s:
        _ = schema_hook_refuse(validate, "KeyError: 'seed'")
        return
    var c = _entry(value, "counter")
    if c < 0 or len(value.numbers) <= c:
        _ = schema_hook_refuse(validate, "KeyError: 'counter'")
        return
    var seed = 0
    var counter = 0
    if not _whole(value, s, "TypeError: Generator.load_state_dict: seed must be an integer", validate, seed):
        return
    if not _whole(value, c, "TypeError: Generator.load_state_dict: counter must be an integer", validate, counter):
        return
    if validate:
        gen_state_check(seed < 0, counter)
    elif seed < 0 or counter < 0 or counter > GEN_TWO_POW_32:
        return
    _seed_words(words, k, UInt64(seed))
    schema_word_put(words, k + 2, Float64(counter))
    schema_word_put(words, k + 3, 1.0)


def gen_key_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                 validate: Bool) raises:
    """dropout_backward's `key` (module note), in the door's order: the dict, then seed, stream, p, scale, offset."""
    ref p = e.params[at]
    ref value = finals[at]
    var k = p.index
    if value.kind != SCHEMA_VALUE_DICT:
        _ = schema_hook_refuse(validate, "TypeError: " + String(_KEY_WHO) + ": key must be the dict dropout returned")
        return
    var names: List[String] = [String("seed"), String("stream"), String("p"), String("scale"), String("offset")]
    var at_of = List[Int](length=5, fill=-1)
    for i in range(5):  # small-loop(the key's five fields)
        var j = _entry(value, names[i])
        if j < 0 or len(value.numbers) <= j:
            _ = schema_hook_refuse(validate, "ValueError: " + String(_KEY_WHO) + ": key is missing '" + names[i]
                + "'; pass the key dropout returned")
            return
        at_of[i] = j
    var seed = 0
    var stream = 0
    var offset = 0
    if not _whole(value, at_of[0], "TypeError: " + String(_KEY_WHO) + ": key['seed'] must be an int", validate, seed):
        return
    if not _whole(value, at_of[1], "TypeError: " + String(_KEY_WHO) + ": key['stream'] must be an int", validate,
                  stream):
        return
    # lane nn-gaps2 (checks-c gap / row 116): key['p'] and key['scale'] checked as the old door checked them, in its
    # order after seed and stream, before offset (e8b04101e1^ bindings/generator_draw_native_door.mojo
    # `_dropout_key_field(key, "p", False)` :333-334: "key['p'] must be a float"); a C double carries no Python type,
    # so a text or a None entry is what is refused (module note)
    if not gen_key_real(value, at_of[2], "TypeError: " + String(_KEY_WHO) + ": key['p'] must be a float", validate):
        return
    if not gen_key_real(value, at_of[3], "TypeError: " + String(_KEY_WHO) + ": key['scale'] must be a float", validate):
        return
    if not _whole(value, at_of[4], "TypeError: " + String(_KEY_WHO) + ": key['offset'] must be an int", validate,
                  offset):
        return
    _seed_words(words, k, UInt64(seed) if seed >= 0 else UInt64(0))
    schema_word_put(words, k + 2, Float64(stream))
    schema_word_put(words, k + 3, Float64(offset))
    schema_word_put(words, k + 4, value.numbers[at_of[2]])
    schema_word_put(words, k + 5, value.numbers[at_of[3]])
    schema_word_put(words, k + 6, 1.0)
