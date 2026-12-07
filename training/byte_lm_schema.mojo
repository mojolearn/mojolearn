# SPDX-License-Identifier: Apache-2.0
"""THE BYTE LANGUAGE MODEL'S CONSTRUCTION HOOKS (lane LM2, 2026-12-07; core/schema/lm_byte.json; SCHEMA_READER_SPEC
C16 param hooks and C18 finish): the door's construction admission of `LanguageModelTrainer`, `LanguageModelInference`
and `ByteLanguageModelConfig` in core, packing what the member's NEW words carry beyond the scalars
(training/byte_lm_member.mojo module note: the shape, parameters, data schedule and checkpoint TAILS), in the core's
word-packing convention (core/cluster_member_words.mojo: float32 words two per Float64 word and text eight bytes per
Float64 word, as BYTES: one copy, no per-value conversion in the member).

  byte_lm_trainer_tails_hook     (param `data_schedule` of SmallByteLanguageModelTrainer) the door's `byte_lm_construct`
                                 after its scalar checks: the shape (a ByteLanguageModelConfig handle or None), the
                                 parameters (a float32 vector of shape.n_total), the data schedule (a nonempty JSON
                                 object TEXT: walked, canonical, its vocabulary against the shape's); words 8 .. 10 and
                                 the three tails after word 10
  byte_lm_inference_tails_hook   (param `parameters` of LanguageModelInference) the door's
                                 `byte_lm_host_inference_construct`: the shape, then the parameters; words 3 .. 4 and the
                                 two tails after word 4
  byte_lm_source_hook            (param `path` / `encoded` of the named constructors from_checkpoint,
                                 from_checkpoint_binary, from_checkpoint_bytes and LanguageModelInference.from_checkpoint,
                                 grammar C56 / C58): the path's UTF-8 text (or the checkpoint's bytes), its byte count in
                                 word 10 (trainer) / 4 (inference) and the bytes after word 10 / 4; the file is read and
                                 admitted whole by the member's NEW
  byte_lm_config_finish          (finish of ByteLanguageModelConfig) the config's __post_init__ rule over its ten words

Called by core/member_schema_table.mojo `schema_hook` / `schema_finish` (generated dispatch). `validate` False: pack
only, never raise. Python-free; once per construction (and per set_params of a parameter they read). The parameter
pack is the construction's one pass over n_total values (serial by nature here: one ordered list; the member's finite
test is the core's parallel scan).
"""
from std.memory import unsafe_memcpy
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR,
)
from core.member_schema_text import schema_param_index, schema_word_put, schema_hook_refuse
from core.member_lent import lent_len, lent_f64_ptr
from core.cluster_member_words import member_words_append_f32, member_words_append_text
from training.byte_lm_checkpoint_codec import ByteShape, byte_shape_default, byte_shape_of_words, byte_schedule_admit

#: the family number of the spec a `shape` handle must name (core/member_families.mojo MEMBER_FAMILY_LM_BYTE) and the
#: config's kind
comptime _LM_FAMILY = 71
comptime _CONFIG_KIND = 2
comptime _SPEC_WORDS = 11
comptime _TRAINER_WORDS = 11
comptime _INFERENCE_WORDS = 5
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
        ok = not schema_hook_refuse(validate, "TypeError: shape must be a ByteLanguageModelConfig")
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
    else rounded once (LanguageModelInference's cast, `admit_nd_owned_f32`)."""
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
        var x = source[i]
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


def _grow(mut words: List[Float64], count: Int):
    """`words` at least `count` long (the fixed words a tail follows), the words already packed kept."""
    while len(words) < count:  # small-loop(the estimator's fixed words, once per pack)
        words.append(0.0)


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


def byte_lm_trainer_tails_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                               validate: Bool) raises:
    """SmallByteLanguageModelTrainer's tails (module note): word 8 the shape's spec word count (0 None, else 11), word
    9 the parameter count n, word 10 the schedule's byte count; then, from word 11, the spec words, the parameters
    (float32, two a word) and the schedule's canonical bytes (eight a word)."""
    var ok = True
    var spec = _shape_of(e, finals, validate, ok)
    if not ok:
        return
    var shape = _shape_from_spec(spec)
    var p = schema_param_index(e, "parameters")
    if p < 0 or p >= len(finals):
        return
    var parameters = _parameter_f32(finals[p], shape.n_total(), "Byte-LM parameters", True, validate, ok)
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
    _grow(words, _TRAINER_WORDS)
    schema_word_put(words, 8, Float64(len(spec)))
    schema_word_put(words, 9, Float64(len(parameters)))
    schema_word_put(words, 10, Float64(schedule.byte_length()))
    words.resize(_TRAINER_WORDS, 0.0)  # the tails start at word 11, whatever an earlier pack of this hook left
    for i in range(len(spec)):  # small-loop(the spec's words)
        words.append(spec[i])
    member_words_append_f32(words, Int(parameters.unsafe_ptr()), len(parameters))
    member_words_append_text(words, schedule)
    _ = len(parameters)


def byte_lm_inference_tails_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                 validate: Bool) raises:
    """LanguageModelInference's tails (module note): word 3 the shape's spec word count, word 4 the parameter count;
    then, from word 5, the spec words and the parameters (float32, two a word). A dict of named tensors (and its packed
    low-bit forms) has no C value yet: refused naming the flat form (lm2-RESULT.md, not served)."""
    var ok = True
    var spec = _shape_of(e, finals, validate, ok)
    if not ok:
        return
    var shape = _shape_from_spec(spec)
    var value = finals[at].copy()
    if value.kind != SCHEMA_VALUE_ARRAY:
        _ = schema_hook_refuse(validate, "TypeError: mojolearn core C API: LanguageModelInference parameters is the "
            + "flat float32 vector of shape.n_total values (a dict of named tensors and packed low-bit tensors have no C "
            + "value yet: give the registry's tensors concatenated in parameter_registry order)")
        return
    var parameters = _parameter_f32(value, shape.n_total(), "parameters", False, validate, ok)
    if not ok:
        return
    _grow(words, _INFERENCE_WORDS)
    schema_word_put(words, 3, Float64(len(spec)))
    schema_word_put(words, 4, Float64(len(parameters)))
    words.resize(_INFERENCE_WORDS, 0.0)
    for i in range(len(spec)):  # small-loop(the spec's words)
        words.append(spec[i])
    member_words_append_f32(words, Int(parameters.unsafe_ptr()), len(parameters))
    _ = len(parameters)


def byte_lm_source_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """The named constructors' source (module note): a path's UTF-8 text (C58: the reader refused an empty text or a
    NUL inside) or, for from_checkpoint_bytes, the checkpoint's bytes (an ARRAY of byte values 0 .. 255: Python's
    `bytes`, at most 2 MiB); its byte count in word 10 (the trainer, kind 0) or 4 (LanguageModelInference, kind 1)
    and the bytes after it, eight a word."""
    var value = finals[at].copy()
    var count_word = 10 if e.kind == 0 else 4
    var first = _TRAINER_WORDS if e.kind == 0 else _INFERENCE_WORDS
    var bytes = List[UInt8]()
    if value.kind == SCHEMA_VALUE_TEXT:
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
            var b = source[i]
            if b != b or b < 0 or b > 255 or b != Float64(Int(b)):
                _ = schema_hook_refuse(validate, "TypeError: Byte-LM checkpoint capture must be immutable bytes")
                return
            bytes.append(UInt8(Int(b)))
    else:
        _ = schema_hook_refuse(validate, "TypeError: Byte-LM checkpoint capture must be immutable bytes"
            if e.kind == 0 and value.kind != SCHEMA_VALUE_NONE else "TypeError: expected str, bytes or os.PathLike "
            + "object, not NoneType")
        return
    _grow(words, first)
    schema_word_put(words, count_word, Float64(len(bytes)))
    words.resize(first, 0.0)
    _append_bytes(words, bytes)


def byte_lm_config_finish(kind: Int, mut words: List[Float64]) raises:
    """ByteLanguageModelConfig's __post_init__ over its words [1 .. 10] (the dimension range, then the cross-dimension
    rule: training/byte_lm_checkpoint_codec.mojo `byte_shape_check`). The words are kept as given."""
    if kind != _CONFIG_KIND or len(words) < _SPEC_WORDS:
        return
    var shape_words = List[Int](capacity=10)
    for i in range(10):  # small-loop(the ten shape words)
        shape_words.append(Int(words[1 + i]))
    _ = byte_shape_of_words(shape_words, 0)
