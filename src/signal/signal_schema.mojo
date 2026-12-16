# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SIGNAL SCHEMA'S PARAMETER HOOKS (lane N-SIGSPEC, pass 3, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16): the
names the signal door reads with its own helpers (bindings/signal_door.mojo), read here in the same words so the C
path of core/schema/signal.json refuses what the door refuses, as the door says it:

  pelt_model_hook      Pelt `model` (pack word 1): `_text` (a str, lower-cased), then 'l2' only
                       (bindings/signal_door.mojo:2008-2010); packs 0
  wavelet_name_hook    WaveletPacket `wavelet` (pack word 1): `_wavelet_order` (:1446-1459, signal/wavelets.mojo
                       `wavelet_order`: pywt's unknown name, a pywt name this family does not derive, else its
                       vanishing moments); packs the order (WaveletFilters' argument)
  wave_mode_hook       WaveletPacket `mode` (pack word 2): `_wave_mode` (:1462-1480: a str, lower-cased; pywt's
                       short names; the five pywt modes not built, by name; any other name pywt's words); packs the
                       SIG_EXT_* code (signal/sig_body.mojo)
  wp_path_hook         WaveletPacket.__getitem__ `path` (option word 0): a node path of 'a' / 'd' characters packs
                       [0] its level (its length) and [1] its natural index (a = 0, d = 1, the first character the
                       most significant bit: the order `_wp_paths(level, False)` lists); a path that is no node
                       (another character, or not a str: the door's dict lookup misses, `_wp_missing`) packs [0] -1,
                       [2] the byte count of Python's repr of the value and [3..] those bytes, ONE BYTE PER WORD (a
                       small whole number: the call's option words are SUMMED with the state's call words,
                       core/member_host_door.mojo `member_host_call`, which keeps such words exact, where eight
                       bytes in one float64 word could be a NaN or a negative zero the sum would change); the member
                       refuses it with the maxlevel it holds (signal/signal_member.mojo `_wp_node`), as `_wp_missing`
                       does.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per stage of a construction or a call, never per row. Serial by nature.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_text_format, schema_text_repr
from signal.wavelets import wavelet_order
from signal.sig_body import (
    SIG_EXT_ZERO, SIG_EXT_CONSTANT, SIG_EXT_SYMMETRIC, SIG_EXT_REFLECT, SIG_EXT_PERIODIC, SIG_EXT_ANTISYMMETRIC,
)

#: wp_path_hook's option words (signal/signal_member.mojo reads them by these indexes)
comptime WP_PATH_LEVEL = 0
comptime WP_PATH_INDEX = 1
comptime WP_PATH_TEXT_BYTES = 2
comptime WP_PATH_TEXT_AT = 3


def _not_text(e: SchemaEstimator, at: Int, value: SchemaValue, validate: Bool) raises:
    """A value that is not a str: the param's own kind text (the door's `_text` / `_wavelet_order` TypeError; the
    reader's kind phase refuses these kinds first, so this is its guard for a caller that skips it)."""
    ref texts = e.params[at].kind_texts
    var text = texts[value.kind].copy() if value.kind < len(texts) else texts[0].copy()
    _ = schema_hook_refuse(validate, schema_text_format(text, value, e.name))


def pelt_model_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                    validate: Bool) raises:
    """Pelt `model` (module note): 'l2' (any case) packs 0; another str is refused naming its lower-cased text."""
    ref value = finals[at]  # read in place (care-trees-stats: was a whole SchemaValue copy per hook call)
    if value.kind != SCHEMA_VALUE_TEXT:
        _not_text(e, at, value, validate)
        return
    var model = value.text.lower()
    if model != "l2":
        _ = schema_hook_refuse(validate, "ValueError: mojolearn.signal.Pelt: model='" + model
            + "' is not available; use model='l2'")
        return
    schema_word_put(words, e.params[at].index, 0.0)


def wavelet_name_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """WaveletPacket `wavelet` (module note): a derived discrete wavelet packs its order (haar / db1 1, db2 .. db8,
    sym2 2, sym3 3); pywt's other names and unknown names are refused in the door's words (the name as given: the
    door does not lower-case it)."""
    ref value = finals[at]  # read in place (care-trees-stats: was a whole SchemaValue copy per hook call)
    if value.kind != SCHEMA_VALUE_TEXT:
        _not_text(e, at, value, validate)
        return
    var order = wavelet_order(value.text)
    if order == -1:
        _ = schema_hook_refuse(validate, "ValueError: Unknown wavelet name '" + value.text
            + "', check wavelist() for the list of available builtin wavelets.")
        return
    if order == 0:
        _ = schema_hook_refuse(validate, "ValueError: mojolearn.signal.WaveletPacket: the wavelet '" + value.text
            + "' is not available (its filter is not derived here); the discrete wavelets are haar, db1 .. db8, sym2 "
            + "and sym3")
        return
    schema_word_put(words, e.params[at].index, Float64(order))


def wave_mode_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """WaveletPacket `mode` (module note): pywt's extension modes and short names, lower-cased first as the door's
    `_text` does; the five pywt modes the family does not build are refused by name; any other name in pywt's
    words."""
    ref value = finals[at]  # read in place (care-trees-stats: was a whole SchemaValue copy per hook call)
    if value.kind != SCHEMA_VALUE_TEXT:
        _not_text(e, at, value, validate)
        return
    var s = value.text.lower()
    var code = -1
    if s == "zero" or s == "zpd":
        code = SIG_EXT_ZERO
    elif s == "constant" or s == "cpd":
        code = SIG_EXT_CONSTANT
    elif s == "symmetric" or s == "sym":
        code = SIG_EXT_SYMMETRIC
    elif s == "reflect":
        code = SIG_EXT_REFLECT
    elif s == "periodic" or s == "ppd":
        code = SIG_EXT_PERIODIC
    elif s == "antisymmetric":
        code = SIG_EXT_ANTISYMMETRIC
    elif s == "smooth" or s == "sp1" or s == "antireflect" or s == "periodization" or s == "per":
        _ = schema_hook_refuse(validate, "ValueError: mojolearn.signal.WaveletPacket: mode '" + s + "' is not "
            + "available; the modes are zero, constant, symmetric, reflect, periodic and antisymmetric")
        return
    else:
        _ = schema_hook_refuse(validate, "ValueError: Unknown mode name '" + s + "'.")
        return
    schema_word_put(words, e.params[at].index, Float64(code))


def wp_path_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                 validate: Bool) raises:
    """WaveletPacket.__getitem__ `path` (module note): packs a node path's level and natural index, or -1 and the
    bytes of the value's repr for a path that names no node (the member refuses it with its maxlevel). Never
    refuses itself: the door's refusal needs the tree's maxlevel, which the state holds."""
    ref value = finals[at]  # read in place (care-trees-stats: was a whole SchemaValue copy per hook call)
    var base = e.params[at].index
    if value.kind == SCHEMA_VALUE_TEXT:
        var bytes = value.text.as_bytes()
        var index = 0
        var node = True
        for i in range(len(bytes)):  # small-loop(the characters of one node path: its level, a handful)
            var c = Int(bytes[i])
            if c == ord("a"):
                index = index * 2
            elif c == ord("d"):
                index = index * 2 + 1
            else:
                node = False
                break
        if node and len(bytes) < 63:
            schema_word_put(words, base + WP_PATH_LEVEL, Float64(len(bytes)))
            schema_word_put(words, base + WP_PATH_INDEX, Float64(index))
            return
    var shown = schema_text_repr(value)
    var shown_bytes = shown.as_bytes()
    schema_word_put(words, base + WP_PATH_LEVEL, -1.0)
    schema_word_put(words, base + WP_PATH_INDEX, 0.0)
    schema_word_put(words, base + WP_PATH_TEXT_BYTES, Float64(len(shown_bytes)))
    for i in range(len(shown_bytes)):  # small-loop(the bytes of one refused path's repr)
        schema_word_put(words, base + WP_PATH_TEXT_AT + i, Float64(Int(shown_bytes[i])))
