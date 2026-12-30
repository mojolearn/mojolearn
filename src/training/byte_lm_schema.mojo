# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BYTE LANGUAGE MODEL'S CONSTRUCTION HOOKS (lane LM2, 2026-12-07; core/schema/lm_byte.json; SCHEMA_READER_SPEC
C16 param hooks and C18 finish): the door's construction admission of `LanguageModelTrainer` (and its for_inference constructors, which replaced LanguageModelInference)
and `LanguageModelConfig` in core, packing what the member's NEW words carry beyond the scalars
(training/byte_lm_member.mojo module note: the shape, parameters, data schedule and checkpoint TAILS), in the core's
word-packing convention (core/cluster_member_words.mojo: float32 words two per Float64 word and text eight bytes per
Float64 word, as BYTES: one copy, no per-value conversion in the member).

  byte_lm_trainer_tails_hook     (param `data_schedule` of LanguageModelTrainer) the door's `byte_lm_construct`
                                 after its scalar checks: the shape (a LanguageModelConfig handle or None), the
                                 parameters (a float32 vector of shape.n_total), the data schedule (a nonempty JSON
                                 object TEXT: walked, canonical, its vocabulary against the shape's); words 8 .. 11 and
                                 the tails after word 14 (lane w540-p4: `devices` last, its count in word 11; words 12
                                 .. 14 logical_shards, pool_optimizer and schedule are the reader's packs)
  byte_lm_inference_tails_hook   (param `parameters` of LanguageModelTrainer.for_inference) the old door's
                                 `byte_lm_host_inference_construct`: the shape, then the parameters; words 3 .. 4 and the
                                 two tails after word 4
  byte_lm_source_hook            (param `path` / `encoded` of the named constructors load (lane w685: was
                                 from_checkpoint), from_checkpoint_binary, from_checkpoint_bytes and
                                 for_inference_from_checkpoint, grammar C56 / C58): the path's UTF-8 text (or the checkpoint's bytes), its byte count in
                                 word 10 (trainer) / 4 (inference) and the bytes after word 14 / 4 (the trainer's
                                 `devices` after them, its count in word 11); the file is read and admitted whole by the
                                 member's NEW
  byte_lm_late_option_hook       (lane lm2b; params `resident` of the trainer's restores, `threaded` / `threads` of
                                 for_inference_from_checkpoint) packs them unrefused: the member refuses them
                                 after the file is read, the door's order
  byte_lm_config_finish          (finish of LanguageModelConfig) the config's __post_init__ rule over its ten words
  (lane lm2b, leftovers3: `parameters` a DICT of the tensors' names in the two tails hooks is the C form of Python's
  dict of named tensors: word 9 / 4 = -1, the tensors follow by load_parameters; None is refused, but for a trainer given
  `random_state`: word 9 = -2, the seed in the parameters' place;
  from_checkpoint_bytes's `encoded` takes the C BYTES value)

Called by core/member_schema_table.mojo `schema_hook` / `schema_finish` (generated dispatch). `validate` False: pack
only, never raise. Python-free; once per construction (and per set_params of a parameter they read). The parameter
pack is the construction's one pass over n_total values (serial by nature here: one ordered list; the member's finite
test is the core's parallel scan).
"""
from std.memory import unsafe_memcpy
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_BYTES, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NUMBERS,
)
from core.member_schema_text import schema_param_index, schema_word_put, schema_hook_refuse
from core.member_lent import lent_len, lent_f64_ptr
from core.member_words_least import member_words_least
from core.cluster_member_words import member_words_append_f32, member_words_append_text
from training.byte_lm_checkpoint_codec import ByteShape, byte_shape_default, byte_shape_of_words, byte_schedule_admit

#: the family number of the spec a `shape` handle must name (core/member_families.mojo MEMBER_FAMILY_LM_BYTE) and the
#: config's kind
comptime _LM_FAMILY = 71
comptime _CONFIG_KIND = 2
comptime _SPEC_WORDS = 11
#: lane w540-p4 (NO_DUPLICATES P4): 11 -> 15 (training/byte_lm_member.mojo LM_TRAINER_WORDS: [11] the device count,
#: [12] logical_shards, [13] pool_optimizer, [14] schedule; the device indices after every other tail)
comptime _TRAINER_WORDS = 15
comptime _DEVICES_WORD = 11
comptime _INFERENCE_WORDS = 6
comptime _BYTE_JSON_LIMIT = 2097152


def _shape_of(e: SchemaEstimator, finals: List[SchemaValue], validate: Bool, mut ok: Bool) raises -> List[Float64]:
    """The `shape` value as its spec words (kind then ten shape words), empty for None; `ok` False when refused (a
    pack pass packs nothing for it)."""
    ok = True
    var spec = List[Float64]()
    var at = schema_param_index(e, "shape")
    if at < 0 or at >= len(finals) or finals[at].kind == SCHEMA_VALUE_NONE:
        return spec^
    var value = finals[at].copy()
    if (value.kind != SCHEMA_VALUE_ESTIMATOR or len(value.nested) == 0 or value.nested[0].family != _LM_FAMILY
            or value.nested[0].kind != _CONFIG_KIND or len(value.nested[0].words) < _SPEC_WORDS):
        ok = not schema_hook_refuse(validate, "TypeError: shape must be a LanguageModelConfig")
        return spec^
    for i in range(_SPEC_WORDS):  # small-loop(the spec's words)
        spec.append(value.nested[0].words[i])
    # the spec's own words passed its finish; checked again here as the shape the state is made from
    var words = List[Int](capacity=10)
    for i in range(10):  # small-loop(the ten shape words)
        words.append(Int(spec[1 + i]))
    try:
        _ = byte_shape_of_words(words, 0)
    except error:
        ok = not schema_hook_refuse(validate, String(error))
    return spec^


def _shape_from_spec(spec: List[Float64]) raises -> ByteShape:
    if len(spec) == 0:
        return byte_shape_default()
    var words = List[Int](capacity=10)
    for i in range(10):  # small-loop(the ten shape words)
        words.append(Int(spec[1 + i]))
    return byte_shape_of_words(words, 0)


def _parameter_f32(value: SchemaValue, total: Int, name: String, float32_only: Bool, validate: Bool,
                   mut ok: Bool) raises -> List[Float32]:
    """The parameters as `total` float32 values (the door's `training_words32_into(value, [total], name)`: a float32
    vector of that length, finite). The C value is an ARRAY (its float64 view, or LENT float64 words): a value that is
    not exactly a float32 is refused as the door refuses a buffer of another dtype when `float32_only` (the trainer),
    else rounded once (the old LanguageModelInference door's cast, `admit_nd_owned_f32`)."""
    ok = True
    var out = List[Float32]()
    if value.kind != SCHEMA_VALUE_ARRAY:
        ok = not schema_hook_refuse(validate, "TypeError: " + name + " must be a float32 buffer")
        return out^
    var count = lent_len(value)
    if value.cols > 0 or count != total:
        ok = not schema_hook_refuse(validate, "ValueError: " + name + " has an unexpected shape")
        return out^
    out.reserve(total)
    var source = lent_f64_ptr(value)  # the caller's words for a lent value, `numbers` for an owned one
    var finite = True
    var exact = True
    for i in range(total):  # cpu-route: the construction's one pass over the parameters (a pack, not a model loop)
        var x = source[unsafe_offset=i]
        var y = Float32(x)
        if x != x or x - x != x - x:
            finite = False
        elif Float64(y) != x:
            exact = False
        out.append(y)
    if float32_only and not exact:
        ok = not schema_hook_refuse(validate, "TypeError: " + name + " must be a float32 buffer")
        return out^
    if not finite:
        ok = not schema_hook_refuse(validate, "ValueError: " + name + (" must be finite float32" if float32_only
                                                                         else " must be finite"))
    return out^


def _append_bytes(mut words: List[Float64], bytes: List[UInt8]):
    """Append `bytes` packed eight per Float64 word (core/cluster_member_words.mojo `member_words_append_text`'s
    layout, for bytes that need not be UTF-8: a checkpoint's)."""
    var count = len(bytes)
    if count <= 0:
        return
    var start = len(words)
    words.resize(start + (count + 7) // 8, 0.0)
    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()) + 8 * start),
                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr())), count=count)
    _ = len(bytes)


def _devices_words(e: SchemaEstimator, finals: List[SchemaValue], validate: Bool,
                   mut ok: Bool) raises -> List[Float64]:
    """(lane w540-p4) The trainer's `devices` (a param the hooks read, as `shape`): None -> none; a nonempty list of
    whole nonnegative numbers -> those, one word each (distinctness is the training cell's check, in its words);
    anything else refused in words (never ignored). Once per pack."""
    var out = List[Float64]()
    var d = schema_param_index(e, "devices")
    if d < 0 or d >= len(finals) or finals[d].kind == SCHEMA_VALUE_NONE:
        return out^
    ref value = finals[d]
    var count = len(value.exact) if len(value.exact) > 0 else len(value.numbers)
    if value.kind != SCHEMA_VALUE_NUMBERS or count == 0:
        _ = schema_hook_refuse(validate, "TypeError: devices must be a tuple or list of device indices")
        ok = False
        return out^
    for i in range(count):  # small-loop(the trainer's device indices, once per pack)
        var number = Float64(value.exact[i]) if len(value.exact) > 0 else value.numbers[i]
        if number != number or number < 0.0 or Float64(Int(number)) != number:
            _ = schema_hook_refuse(validate, "ValueError: devices must be distinct nonnegative integer indices")
            ok = False
            return List[Float64]()
        out.append(number)
    return out^


def _seed_word(e: SchemaEstimator, finals: List[SchemaValue], validate: Bool, mut ok: Bool) raises -> Int:
    """The trainer's `random_state` (a param the hook reads, as `devices`): -1 for None, else the seed, a whole number
    from 0 to 2**32 - 1; anything else refused in words. A RandomStream arrives as the integer it drew
    (core/seed_stream.mojo). Once per pack."""
    var at = schema_param_index(e, "random_state")
    if at < 0 or at >= len(finals) or finals[at].kind == SCHEMA_VALUE_NONE:
        return -1
    ref value = finals[at]
    if value.kind != SCHEMA_VALUE_INT:
        _ = schema_hook_refuse(validate, "TypeError: random_state must be an int or None")
        ok = False
        return -1
    # (an INT value's exact `integer`, its `number` when the caller gave no integers: `byte_lm_late_option_hook`)
    var seed = Int(value.integer) if value.integer != 0 else Int(value.number)
    if seed < 0 or seed > 4294967295:
        _ = schema_hook_refuse(validate, "ValueError: random_state must be an int in [0, 2**32 - 1] or None")
        ok = False
        return -1
    return seed


def byte_lm_trainer_tails_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                               validate: Bool) raises:
    """LanguageModelTrainer's tails (module note): word 8 the shape's spec word count (0 None, else 11), word
    9 the parameter count n, word 10 the schedule's byte count; then, from word 15, the spec words, the parameters
    (float32, two a word) and the schedule's canonical bytes (eight a word). With no `parameters` and a `random_state`,
    word 9 is -2 and the parameters' place holds the seed, one word: the member draws them
    (training/byte_lm_init.mojo)."""
    var ok = True
    var spec = _shape_of(e, finals, validate, ok)
    if not ok:
        return
    var shape = _shape_from_spec(spec)
    var p = schema_param_index(e, "parameters")
    if p < 0 or p >= len(finals):
        return
    # lane lm2b, leftovers3: a DICT (the tensors' names, each with its element count) is the C form of Python's dict of
    # named tensors: the tensors follow by load_parameters (the construction's second call), so no parameter tail and
    # word 9 = -1. None with a `random_state` is the seeded start (word 9 = -2); None alone is refused, so a trainer made
    # again without the parameters it was given (a dict is not kept: clone, set_params) never starts from drawn ones
    var awaiting = finals[p].kind == SCHEMA_VALUE_DICT
    var seed = _seed_word(e, finals, validate, ok)
    if not ok:
        return
    var seeded = finals[p].kind == SCHEMA_VALUE_NONE
    if seeded and seed < 0:
        _ = schema_hook_refuse(validate, "TypeError: Byte-LM parameters must be a float32 buffer, or None with a "
            + "random_state, the seed they are drawn from")
        return
    if seed >= 0 and not seeded:
        _ = schema_hook_refuse(validate, "ValueError: Byte-LM parameters and random_state were both given: random_state "
            + "is the seed of parameters that are not given")
        return
    var parameters = List[Float32]()
    if not awaiting and not seeded:
        parameters = _parameter_f32(finals[p], shape.n_total(), "Byte-LM parameters", True, validate, ok)
    if not ok:
        return
    var value = finals[at].copy()
    if value.kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, "ValueError: Byte-LM data_schedule must be a nonempty JSON object")
        return
    var schedule = String("")
    try:
        schedule = byte_schedule_admit(value.text, shape.vocab())
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    var devices = _devices_words(e, finals, validate, ok)
    if not ok:
        return
    member_words_least(words, _TRAINER_WORDS)
    schema_word_put(words, 8, Float64(len(spec)))
    schema_word_put(words, 9, -2.0 if seeded else (-1.0 if awaiting else Float64(len(parameters))))
    schema_word_put(words, 10, Float64(schedule.byte_length()))
    schema_word_put(words, _DEVICES_WORD, Float64(len(devices)))
    words.resize(_TRAINER_WORDS, 0.0)  # the tails start at word 15, whatever an earlier pack of this hook left
    for i in range(len(spec)):  # small-loop(the spec's words)
        words.append(spec[i])
    if seeded:
        words.append(Float64(seed))
    member_words_append_f32(words, Int(parameters.unsafe_ptr()), len(parameters))
    member_words_append_text(words, schedule)
    for i in range(len(devices)):  # small-loop(lane w540-p4: the device indices, the last tail)
        words.append(devices[i])
    _ = len(parameters)


def byte_lm_inference_tails_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                 validate: Bool) raises:
    """LanguageModelTrainer.for_inference's tails (module note): word 3 the shape's spec word count, word 4 the parameter count;
    then, from word 6 (word 5 is `element`'s, packed after this hook), the spec words and the parameters (float32, two a
    word). A dict of named tensors (packed low-bit forms among them) follows by load_parameters."""
    var ok = True
    var spec = _shape_of(e, finals, validate, ok)
    if not ok:
        return
    var shape = _shape_from_spec(spec)
    var value = finals[at].copy()
    # lane lm2b, leftovers3: a DICT (the tensors' names, each with its element count) is the C form of Python's dict of
    # named (and packed low-bit) tensors: they follow by load_parameters, the construction's second call (word 4 = -1,
    # no tail); None is refused here in the door's words, as Python refuses it (it waited before)
    var awaiting = value.kind == SCHEMA_VALUE_DICT
    if value.kind != SCHEMA_VALUE_ARRAY and not awaiting:
        _ = schema_hook_refuse(validate, "TypeError: parameters must be a float array")
        return
    var parameters = List[Float32]()
    if not awaiting:
        parameters = _parameter_f32(value, shape.n_total(), "parameters", False, validate, ok)
    if not ok:
        return
    member_words_least(words, _INFERENCE_WORDS)
    schema_word_put(words, 3, Float64(len(spec)))
    schema_word_put(words, 4, -1.0 if awaiting else Float64(len(parameters)))
    words.resize(_INFERENCE_WORDS, 0.0)
    for i in range(len(spec)):  # small-loop(the spec's words)
        words.append(spec[i])
    member_words_append_f32(words, Int(parameters.unsafe_ptr()), len(parameters))
    _ = len(parameters)


def byte_lm_source_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """The named constructors' source (module note): a path's UTF-8 text (C58: the reader refused an empty text or a
    NUL inside) or, for from_checkpoint_bytes, the checkpoint's bytes (an ARRAY of byte values 0 .. 255: Python's
    `bytes`, at most 2 MiB); its byte count in word 10 (the trainer's restores, NEW kind word 0) or 4
    (LanguageModelTrainer.for_inference_from_checkpoint, NEW kind word 1; was LanguageModelInference's, whose
    schema kind was 1: the named constructor now has the trainer's schema kind, so its name decides: one compare)
    and the bytes after it, eight a word."""
    ref value = finals[at]
    var trainer = not e.name.endswith(".for_inference_from_checkpoint")
    var count_word = 10 if trainer else 4
    var first = _TRAINER_WORDS if trainer else _INFERENCE_WORDS
    var bytes = List[UInt8]()
    if value.kind == SCHEMA_VALUE_BYTES and trainer:
        # lane lm2b: Python's `bytes` as the C BYTES value (one item, NUL bytes allowed: capi MOJOLEARN_VALUE_BYTES, the
        # param's "bytes": true): its bytes taken as they are, one copy (the ARRAY form below reads one float64 a byte)
        if value.integer != 1 or len(value.texts) != 1:
            _ = schema_hook_refuse(validate, "TypeError: Byte-LM checkpoint capture must be immutable bytes")
            return
        var view = value.texts[0].as_bytes()
        var count = len(view)
        if count > _BYTE_JSON_LIMIT:
            _ = schema_hook_refuse(validate, "ValueError: Byte-LM checkpoint exceeds 2 MiB")
            return
        bytes.resize(count, UInt8(0))
        if count > 0:
            unsafe_memcpy(dest=bytes.unsafe_ptr(),
                          src=view.unsafe_ptr(),
                          count=count)

    elif value.kind == SCHEMA_VALUE_TEXT:
        var view = value.text.as_bytes()
        for i in range(len(view)):  # small-loop(bytes of one path)
            bytes.append(view[i])
    elif value.kind == SCHEMA_VALUE_ARRAY:
        var count = lent_len(value)
        if value.cols > 0 or count > _BYTE_JSON_LIMIT:
            if count > _BYTE_JSON_LIMIT:
                _ = schema_hook_refuse(validate, "ValueError: Byte-LM checkpoint exceeds 2 MiB")
            else:
                _ = schema_hook_refuse(validate, "TypeError: Byte-LM checkpoint capture must be immutable bytes")
            return
        var source = lent_f64_ptr(value)
        bytes.reserve(count)
        for i in range(count):  # cpu-route: the checkpoint's bytes, once per construction (bounded by 2 MiB)
            var b = source[unsafe_offset=i]
            if b != b or b < 0 or b > 255 or b != Float64(Int(b)):
                _ = schema_hook_refuse(validate, "TypeError: Byte-LM checkpoint capture must be immutable bytes")
                return
            bytes.append(UInt8(Int(b)))
    else:
        _ = schema_hook_refuse(validate, "TypeError: Byte-LM checkpoint capture must be immutable bytes"
            if trainer and value.kind != SCHEMA_VALUE_NONE else "TypeError: expected str, bytes or os.PathLike "
            + "object, not NoneType")
        return
    var devices = List[Float64]()
    if trainer:
        # lane w540-p4: the trainer's restores take `devices` as its constructor does (word 11, then the indices after
        # the source)
        var ok = True
        devices = _devices_words(e, finals, validate, ok)
        if not ok:
            return
    member_words_least(words, first)
    schema_word_put(words, count_word, Float64(len(bytes)))
    if trainer:
        schema_word_put(words, _DEVICES_WORD, Float64(len(devices)))
    words.resize(first, 0.0)
    _append_bytes(words, bytes)
    for i in range(len(devices)):  # small-loop(the device indices, the last tail)
        words.append(devices[i])


def byte_lm_late_option_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                             validate: Bool) raises:
    """(lane lm2b) The named constructors' options that the door checks only AFTER it has read and admitted the file
    (bindings/byte_lm_trainer_native_door.mojo `byte_lm_checkpoint`: `_construction_options` after the state's unpack;
    bindings/byte_lm_host_trainer_native_door.mojo `byte_lm_host_inference_checkpoint`: the construction's `threaded`
    and `_host_threads` after it): packed, never refused here, and refused by the member after its read
    (training/byte_lm_member.mojo `_trainer_from_data`, `byte_lm_inference_from_checkpoint`). Every kind is admitted
    by the reader (all kind texts empty). Words:
      resident  word 6: -1 None, 0 / 1 a bool, -2 anything else ("TypeError: resident must be a bool")
      threaded  word 1: 0 / 1 a bool, -2 anything else ("TypeError: threaded must be a bool")
      threads   word 2: -1 None, the int when in [1, 1024], 0 an int outside it, -2 not an int (a bool included)
    Once per construction; no loop."""
    var value = finals[at].copy()
    var name = e.params[at].name
    var word = -2.0
    if name == "resident":
        if value.kind == SCHEMA_VALUE_NONE:
            word = -1.0
        elif value.kind == SCHEMA_VALUE_BOOL:
            word = 1.0 if value.number != 0.0 else 0.0
        member_words_least(words, 7)
        schema_word_put(words, 6, word)
    elif name == "threaded":
        if value.kind == SCHEMA_VALUE_BOOL:
            word = 1.0 if value.number != 0.0 else 0.0
        member_words_least(words, 2)
        schema_word_put(words, 1, word)
    elif name == "threads":
        if value.kind == SCHEMA_VALUE_NONE:
            word = -1.0
        elif value.kind == SCHEMA_VALUE_INT:
            # an INT value's exact `integer` (its `number` when the caller gave no integers: capi value encoding)
            var count = Int(value.integer) if value.integer != 0 else Int(value.number)
            word = Float64(count) if (count >= 1 and count <= 1024) else 0.0
        member_words_least(words, 3)
        schema_word_put(words, 2, word)


def byte_lm_config_finish(kind: Int, mut words: List[Float64]) raises:
    """LanguageModelConfig's __post_init__ over its words [1 .. 10] (the dimension range, then the cross-dimension
    rule: training/byte_lm_checkpoint_codec.mojo `byte_shape_check`). The words are kept as given."""
    if kind != _CONFIG_KIND or len(words) < _SPEC_WORDS:
        return
    var shape_words = List[Int](capacity=10)
    for i in range(10):  # small-loop(the ten shape words)
        shape_words.append(Int(words[1 + i]))
    _ = byte_shape_of_words(shape_words, 0)
