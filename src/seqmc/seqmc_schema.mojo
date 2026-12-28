# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEQUENTIAL-MODELS SCHEMA'S PARAMETER HOOKS (lane N-SEQSS, pass 3 wave 1; docs/plans/SCHEMA_READER_SPEC.md C16,
core/schema/seqmc.json). Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words,
validate)` (`validate` False: pack only, never raise). Python-free; once per construction (and once per fit-stage
check), never per row. Serial by nature.

  seqmc_letters_hook    CategoricalHMM / GaussianHMM `params` and `init_params`: the letters as the M-step's bits
                        (seqmc/hmm_em.mojo HMM_P_*), the door's `_letters` (bindings/seqmc_hmm_door.mojo:43): 's'
                        start, 't' transitions, then 'e' (categorical) or 'm' and 'c' (Gaussian); other letters are
                        ignored, as hmmlearn ignores them. A value that is not a str is refused by the kind texts
                        before the hook ("<Class>: params must be a string of parameter letters").
  seqmc_pf_model_hook   ParticleFilter `random_state` AND its `model` (the door reads random_state, then the model:
                        bindings/seqmc_pf_door.mojo:267-268): the seed (`seq_seed`'s rules: None 0, a non-negative
                        integer, a whole float or numeric str) into the param's word, then the model: an ESTIMATOR
                        handle of a SEQMC specification (kinds 3-7: LinearGauss, MVLinearGauss, StochVol,
                        BearingsOnly, UserStateSpace), whose NEW words are copied after the filter's words: word 6 its
                        kind, word 7 their count S, then the S words; a UserStateSpace's two program paths follow
                        (their byte counts, then the bytes, eight per word: core/cluster_member_words.mojo
                        `member_words_append_text`). Anything else is refused at fit in the door's words ("model must
                        be one of ..."); when packing, word 6 is -1.

SECOND BINARY: core/member_schema_table.mojo (generated) imports this file, so every binary that compiles the schema
reader compiles it, and it reads core/member_state_table.mojo's process-wide table (`member_state_find`: the C
library's states, a named slot shared by every copy; a binary that makes no C state finds none and the model is
refused in words). No state of its own.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT,
    SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_hook_refuse, schema_parse_float,
)
from core.member_families import MEMBER_FAMILY_SEQMC
from core.member_state_entry import member_state_find
from core.cluster_member_words import member_words_append_text
from core.seed_u64 import seed_word_of
from core.seqmc_pf_words import (
    SEQMC_KIND_USER as _KIND_USER, SEQMC_PF_MODEL_KIND_WORD as _PF_MODEL_KIND_WORD,
    SEQMC_PF_MODEL_COUNT_WORD as _PF_MODEL_COUNT_WORD, SEQMC_PF_WORDS as _PF_WORDS,
)
from seqmc.hmm_em import HMM_P_START, HMM_P_TRANS, HMM_P_EMIT, HMM_P_COVARS

#: the estimator kinds of core/schema/seqmc.json
comptime SEQMC_KIND_CATEGORICAL = 0
comptime SEQMC_KIND_GAUSSIAN = 1
comptime SEQMC_KIND_FILTER = 2
comptime SEQMC_KIND_LINEAR_GAUSS = 3
comptime SEQMC_KIND_MV_LINEAR_GAUSS = 4
comptime SEQMC_KIND_STOCH_VOL = 5
comptime SEQMC_KIND_BEARINGS = 6
comptime SEQMC_KIND_USER = _KIND_USER

#: ParticleFilter's NEW words before the model's (core/schema/seqmc.json "words": 8): the model's kind and count.
#: lane w5-verify: defined once in core/seqmc_pf_words.mojo, which the fitted digest also reads (the user model's
#: program paths are not settings)
comptime SEQMC_PF_MODEL_KIND_WORD = _PF_MODEL_KIND_WORD
comptime SEQMC_PF_MODEL_COUNT_WORD = _PF_MODEL_COUNT_WORD
comptime SEQMC_PF_WORDS = _PF_WORDS
#: the resampling word of qmc=True, after 0 'systematic' and 1 'stratified' (seqmc/pf.mojo RESAMPLE_QMC, asserted equal
#: by seqmc/seqmc_member.mojo: this file, compiled with the schema reader, does not import the filter)
comptime SEQMC_PF_QMC = 2

#: the door's refusal of a model that is not one of the specifications (bindings/seqmc_pf_door.mojo:110)
comptime SEQMC_PF_MODEL_TEXT = "TypeError: ParticleFilter: model must be one of mojolearn.seqmc.LinearGauss, MVLinearGauss, StochVol, BearingsOnly or UserStateSpace; a Python model class is never called"


def _contains(text: String, letter: String) -> Bool:
    return text.find(letter) >= 0


def seqmc_letters_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """`params` / `init_params` as the M-step's bits (module note), into the param's pack word."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind != SCHEMA_VALUE_TEXT:
        if value.kind < len(p.kind_texts) and p.kind_texts[value.kind].byte_length() > 0:
            _ = schema_hook_refuse(validate, p.kind_texts[value.kind])
        return
    var bits = 0
    if _contains(value.text, "s"):
        bits |= HMM_P_START
    if _contains(value.text, "t"):
        bits |= HMM_P_TRANS
    if e.kind == SEQMC_KIND_CATEGORICAL:
        if _contains(value.text, "e"):
            bits |= HMM_P_EMIT
    else:
        if _contains(value.text, "m"):
            bits |= HMM_P_EMIT
        if _contains(value.text, "c"):
            bits |= HMM_P_COVARS
    schema_word_put(words, p.index, Float64(bits))


def _seed(value: SchemaValue, validate: Bool) raises -> Int:
    """The door's `seq_seed` (bindings/seqmc_unpack.mojo:303): None 0; float() of the value, which must be whole and
    non-negative. -1 when refused (packing)."""
    var who = String("ParticleFilter")
    if value.kind == SCHEMA_VALUE_NONE:
        return 0
    var v = 0.0
    if value.kind == SCHEMA_VALUE_INT:
        if value.integer < 0:
            _ = schema_hook_refuse(validate, "ValueError: " + who + ": random_state must be non-negative")
            return -1
        return Int(value.integer)
    if value.kind == SCHEMA_VALUE_BOOL or value.kind == SCHEMA_VALUE_FLOAT:
        v = value.number
    elif value.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_float(value.text)
        if not parsed.ok:
            _ = schema_hook_refuse(validate, "ValueError: " + who + ": random_state must be a number")
            return -1
        v = parsed.number
    else:
        _ = schema_hook_refuse(validate, "ValueError: " + who + ": random_state must be a number")
        return -1
    if not (v == v) or v > 9.0e18 or v < -9.0e18 or Float64(Int(v)) != v:
        _ = schema_hook_refuse(validate, "ValueError: " + who + ": random_state must be an integer")
        return -1
    if v < 0.0:
        _ = schema_hook_refuse(validate, "ValueError: " + who + ": random_state must be non-negative")
        return -1
    return Int(v)


def _given_text(keys: List[String], values: List[SchemaValue], name: String) -> String:
    """The TEXT a specification was given for `name` ("" when not given or not a text)."""
    for k in range(len(keys)):  # small-loop(the named values of one specification)
        if keys[k] == name and values[k].kind == SCHEMA_VALUE_TEXT:
            return values[k].text.copy()
    return String("")


def seqmc_pf_qmc_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """ParticleFilter qmc: when true, the resampling word (its pack word, after `resampling` wrote it) is
    SEQMC_PF_QMC, the third way a step chooses its ancestors. False leaves the word as it is."""
    ref value = finals[at]
    var on = value.kind != SCHEMA_VALUE_NONE and value.number != 0.0
    if value.kind == SCHEMA_VALUE_TEXT:
        on = value.text.byte_length() > 0
    if on:
        schema_word_put(words, e.params[at].index, Float64(SEQMC_PF_QMC))


def seqmc_pf_model_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """ParticleFilter random_state, then its model (module note)."""
    ref p = e.params[at]
    var seed = _seed(finals[at], validate)
    # (parity-wiring, lane seeds W9: the seed's int64 bits, read by seqmc/seqmc_member.mojo with seed_of_word)
    schema_word_put(words, p.index, seed_word_of(seed if seed >= 0 else 0))
    schema_word_put(words, SEQMC_PF_MODEL_KIND_WORD, -1.0)
    schema_word_put(words, SEQMC_PF_MODEL_COUNT_WORD, 0.0)
    var mi = schema_param_index(e, "model")
    if mi < 0 or mi >= len(finals) or finals[mi].kind != SCHEMA_VALUE_ESTIMATOR:
        _ = schema_hook_refuse(validate, String(SEQMC_PF_MODEL_TEXT))
        return
    var handle = Int(finals[mi].integer)
    var spec_kind = -1
    var spec_words = List[Float64]()
    var transition = String("")
    var observation = String("")
    try:
        var entry = member_state_find(handle)
        if entry[].plan.family == MEMBER_FAMILY_SEQMC:
            spec_kind = entry[].record.kind
            spec_words = entry[].record.words.copy()
            if spec_kind == SEQMC_KIND_USER:
                transition = _given_text(entry[].record.keys, entry[].record.values, "transition")
                observation = _given_text(entry[].record.keys, entry[].record.values, "observation")
    except error:
        if validate:
            raise error^
        return
    if spec_kind < SEQMC_KIND_LINEAR_GAUSS or spec_kind > SEQMC_KIND_USER:
        _ = schema_hook_refuse(validate, String(SEQMC_PF_MODEL_TEXT))
        return
    # the filter's own words end at SEQMC_PF_WORDS; the model's words follow them, then a user model's two paths
    while len(words) < SEQMC_PF_WORDS:  # small-loop(the filter's words, once per pack)
        words.append(0.0)
    words[SEQMC_PF_MODEL_KIND_WORD] = Float64(spec_kind)
    words[SEQMC_PF_MODEL_COUNT_WORD] = Float64(len(spec_words))
    for k in range(len(spec_words)):  # small-loop(the specification's words, once per pack)
        words.append(spec_words[k])
    if spec_kind == SEQMC_KIND_USER:
        words.append(Float64(transition.byte_length()))
        words.append(Float64(observation.byte_length()))
        member_words_append_text(words, transition)
        member_words_append_text(words, observation)
