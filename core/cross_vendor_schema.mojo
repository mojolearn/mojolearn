# SPDX-License-Identifier: Apache-2.0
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
