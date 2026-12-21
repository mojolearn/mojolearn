# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VENDOR SCHEMA'S PARAMETER HOOKS (lane P1c, pass 3 wave 2, 2026-12-07; docs/plans/SCHEMA_READER_SPEC.md
C16, core/schema/cross_vendor.json). Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut
words, validate)` (`validate` False: pack only, never raise). Python-free; once per construction, never per step.
Serial by nature.

  cross_vendor_text_hook   a TEXT parameter of a cross-vendor member (Coordinator `host`, `log_path`; Worker `address`,
                           `name`, `log_path`, `checkpoint_dir`, `hash_scheme`): its byte count into the param's word
                           (-1 for None), its UTF-8 bytes appended at the words' tail, eight per word
                           (core/cluster_member_words.mojo `member_words_append_text`), after the estimator's fixed
                           words (`e.words`): the member reads the texts back in its params' order
                           (core/cross_vendor_member.mojo `_Texts`). A value of another kind is refused by the
                           param's kind texts before the hook (the door's words, file:line in the schema).
  cross_vendor_ints_hook   an int-list parameter (Worker `shards`, `checkpoint_steps`; the trainer's `devices`): its
                           count into the param's word, its elements at the tail one word each (lane P1c2;
                           core/cross_vendor_member.mojo `_Tail`).

SECOND BINARY: core/member_schema_table.mojo (generated) imports this file, so every binary that compiles the schema
reader compiles it. No state.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT
from core.member_schema_text import schema_word_put
from core.cluster_member_words import member_words_append_text


def cross_vendor_text_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """A text parameter (module note): its count word, then its bytes at the tail."""
    ref p = e.params[at]
    while len(words) < e.words:  # small-loop(the estimator's fixed words, once per pack)
        words.append(0.0)
    if finals[at].kind == SCHEMA_VALUE_TEXT:
        var text = finals[at].text.copy()
        schema_word_put(words, p.index, Float64(text.byte_length()))
        member_words_append_text(words, text)
    else:
        # None (log_path, checkpoint_dir, name): no text
        schema_word_put(words, p.index, -1.0)


def cross_vendor_ints_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """An int-list parameter of a cross-vendor member (lane P1c2: Worker `shards` / `checkpoint_steps`; lane w540-p4:
    the retired the retired multi-device byte LM trainer class's `devices` is LanguageModelTrainer's, packed by
    training/byte_lm_schema.mojo): its element count into the param's word, its elements appended at
    the words' tail, one word each, in the params' order with the texts (the member checks each is whole: the door's
    `cv_int` / `_parallel_int`). A single INT is a one-element list's refusal (the param's kind texts)."""
    ref p = e.params[at]
    while len(words) < e.words:  # small-loop(the estimator's fixed words, once per pack)
        words.append(0.0)
    ref v = finals[at]
    var count = len(v.exact) if len(v.exact) > 0 else len(v.numbers)
    schema_word_put(words, p.index, Float64(count))
    for i in range(count):  # small-loop(a short configured list, once per pack)
        words.append(Float64(v.exact[i]) if len(v.exact) > 0 else v.numbers[i])
