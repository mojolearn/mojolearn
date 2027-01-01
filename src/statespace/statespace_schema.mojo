# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STATE-SPACE SCHEMA'S PARAMETER HOOKS: the three values of UnobservedComponents that are lists, as NEW words
(core/schema/statespace.json; docs/plans/SCHEMA_READER_SPEC.md C16). Read at fit, as the class's other components are.

  `uc_freq_seasonal_hook`   freq_seasonal, a list of dicts {'period': p, 'harmonics': h} (statsmodels'; harmonics defaults
                            to p / 2 rounded down): word UC_WORD_FREQ their count, from UC_WORD_FREQ_PAIRS the pairs
  `uc_freq_noise_hook`      stochastic_freq_seasonal, a list of one bool a frequency seasonal: word UC_WORD_FREQ_NOISE its
                            length (0: None, every one stochastic), UC_WORD_FREQ_BITS the bools, the first the lowest bit
  `uc_period_bounds_hook`   cycle_period_bounds, (shortest, longest): word UC_WORD_BOUNDS 1, then the two (a longest of
                            infinity as 0)

and of the extended and the unscented filter:

  `ss_program_hook`         transition_functions and observation_functions, each the path of a saved program: its pack word the
                            path's byte count (0: None), the bytes after the words written so far, eight a word

A list of dicts arrives as a nested value (core/member_param_tree.mojo's layout, whose node kinds are written as numbers here:
that module imports the reader that calls this one). Python-free; once per fit stage, over a handful of values.
"""
from core.cluster_member_words import member_words_append_text
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse

# UnobservedComponents' NEW words the hooks write (statespace_member.mojo reads them)
comptime UC_WORD_FREQ = 9
comptime UC_WORD_FREQ_NOISE = 14
comptime UC_WORD_BOUNDS = 17
comptime UC_WORD_FREQ_BITS = 20
comptime UC_WORD_SHORTEST = 21
comptime UC_WORD_LONGEST = 22
comptime UC_WORD_FREQ_PAIRS = 23
#: a frequency seasonal has two states or more, a model sixteen at most
comptime UC_FREQ_MAX = 8

comptime _WHO = "UnobservedComponents.fit: "
# core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE, TREE_DICT
comptime _TREE = 16
comptime _LIST = 20
comptime _TUPLE = 21
comptime _DICT = 22


def _kind(value: SchemaValue, j: Int) -> Int:
    return Int(value.exact[2 * j]) & 255


def _count(value: SchemaValue, j: Int) -> Int:
    return Int(value.exact[2 * j]) >> 8


def _is_list(value: SchemaValue) -> Bool:
    """A nested value whose root is a list or a tuple."""
    return value.kind == _TREE and len(value.exact) >= 2 and (_kind(value, 0) == _LIST or _kind(value, 0) == _TUPLE)


def _number_at(value: SchemaValue, j: Int) -> Float64:
    """The number of node j (an int's exact word, else its float64)."""
    if _kind(value, j) == SCHEMA_VALUE_INT:
        return Float64(Int(value.exact[2 * j + 1]))
    return value.numbers[j]


def uc_freq_seasonal_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """freq_seasonal (module note)."""
    ref value = finals[at]
    schema_word_put(words, UC_WORD_FREQ, 0.0)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if (value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY) and len(value.numbers) == 0:
        return  # an empty list: no frequency seasonal, as None
    var shape = String("TypeError: ") + _WHO + ("freq_seasonal must be None or a list of dicts, each with a 'period' and "
        + "optionally 'harmonics'")
    if not _is_list(value):
        _ = schema_hook_refuse(validate, shape)
        return
    var count = _count(value, 0)
    if count > UC_FREQ_MAX:
        _ = schema_hook_refuse(validate, String("ValueError: ") + _WHO + "at most " + String(UC_FREQ_MAX)
            + " frequency seasonals fit the model's 16 states, got " + String(count))
        return
    var j = 1
    for s in range(count):  # small-loop(the frequency seasonals, at most eight)
        if j >= len(value.numbers) or _kind(value, j) != _DICT:
            _ = schema_hook_refuse(validate, shape)
            return
        var entries = _count(value, j)
        j += 1
        var period = 0.0
        var harmonics = 0.0
        var given = False
        for _ in range(entries):  # small-loop(one dict's entries)
            if j + 1 >= len(value.numbers) or _kind(value, j) != SCHEMA_VALUE_TEXT:
                _ = schema_hook_refuse(validate, shape)
                return
            var key = value.texts[j].copy()
            var kind = _kind(value, j + 1)
            if (key != "period" and key != "harmonics") or (kind != SCHEMA_VALUE_INT and kind != SCHEMA_VALUE_FLOAT):
                _ = schema_hook_refuse(validate, shape)
                return
            if key == "period":
                period = _number_at(value, j + 1)
            else:
                harmonics = _number_at(value, j + 1)
                given = True
            j += 2
        if not (period >= 2.0) or not (period < 1048576.0):
            _ = schema_hook_refuse(validate, "ValueError: Frequency Domain seasonal component must have a seasonal period "
                + "of at least 2.")
            return
        if not given:
            harmonics = Float64(Int(period / 2.0))
        if not (harmonics >= 1.0) or not (harmonics <= 1024.0) or Float64(Int(harmonics)) != harmonics:
            _ = schema_hook_refuse(validate, String("ValueError: ") + _WHO + "a frequency seasonal's harmonics must be a "
                + "whole number of at least 1")
            return
        schema_word_put(words, UC_WORD_FREQ_PAIRS + 2 * s, period)
        schema_word_put(words, UC_WORD_FREQ_PAIRS + 2 * s + 1, harmonics)
    schema_word_put(words, UC_WORD_FREQ, Float64(count))


def uc_freq_noise_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """stochastic_freq_seasonal (module note)."""
    ref value = finals[at]
    schema_word_put(words, UC_WORD_FREQ_NOISE, 0.0)
    schema_word_put(words, UC_WORD_FREQ_BITS, 0.0)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    var on = List[Bool]()
    var served = True
    if value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        for i in range(len(value.numbers)):  # small-loop(one bool a frequency seasonal)
            on.append(value.numbers[i] != 0.0)
    elif _is_list(value):
        for i in range(_count(value, 0)):  # small-loop(one bool a frequency seasonal)
            if i + 1 >= len(value.numbers) or _kind(value, i + 1) > SCHEMA_VALUE_BOOL:
                served = False
                break
            on.append(_number_at(value, i + 1) != 0.0)
    else:
        served = False
    if not served or len(on) > 52:
        _ = schema_hook_refuse(validate, String("TypeError: ") + _WHO + "stochastic_freq_seasonal must be None or a list of "
            + "bools, one for each entry of freq_seasonal")
        return
    var bits = 0
    for i in range(len(on)):
        if on[i]:
            bits |= 1 << i
    schema_word_put(words, UC_WORD_FREQ_NOISE, Float64(len(on)))
    schema_word_put(words, UC_WORD_FREQ_BITS, Float64(bits))


def ss_program_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                    validate: Bool) raises:
    """transition_functions or observation_functions (module note)."""
    ref p = e.params[at]
    ref value = finals[at]
    while len(words) < e.words:  # small-loop(the class's words, once per pack: a path's bytes follow them)
        words.append(0.0)
    words[p.index] = 0.0
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if value.kind != SCHEMA_VALUE_TEXT or value.text.byte_length() == 0:
        _ = schema_hook_refuse(validate, "TypeError: " + e.name + ": " + p.name + " must be None or the path of a saved "
            + "mojolearn.ops Program (a Python function is never called: capture it and save the program)")
        return
    words[p.index] = Float64(value.text.byte_length())
    member_words_append_text(words, value.text)


def uc_period_bounds_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """cycle_period_bounds (module note)."""
    ref value = finals[at]
    schema_word_put(words, UC_WORD_BOUNDS, 0.0)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if (value.kind != SCHEMA_VALUE_NUMBERS and value.kind != SCHEMA_VALUE_ARRAY) or len(value.numbers) != 2:
        _ = schema_hook_refuse(validate, String("TypeError: ") + _WHO + "cycle_period_bounds must be None or a pair of "
            + "numbers, the shortest and the longest period")
        return
    var shortest = value.numbers[0]
    var longest = value.numbers[1]
    if not (shortest > 0.0) or not (longest > shortest):
        _ = schema_hook_refuse(validate, String("ValueError: ") + _WHO + "cycle_period_bounds must be two periods above 0, "
            + "the shortest first")
        return
    schema_word_put(words, UC_WORD_BOUNDS, 1.0)
    schema_word_put(words, UC_WORD_SHORTEST, shortest)
    schema_word_put(words, UC_WORD_LONGEST, 0.0 if longest > 1.0e30 else longest)
