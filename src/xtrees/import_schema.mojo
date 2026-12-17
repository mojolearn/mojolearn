# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ImportedTreeModel's construction words (lane misc-a, 2026-12-07; core/schema/explain.json, the member
xtrees/import_member.mojo): the schema hook on `model_str` that reads it beside `model_file` and packs the model's
source into the NEW words, with the door's construct-time checks in their order and words
(bindings/trees_import_door.mojo `_construct` :79-92): exactly one of model_file and model_str, each a str. Words
[2] 1 for a path / 0 for the text, [3] its UTF-8 byte count, [4 ..] its bytes eight per word
(core/cluster_member_words.mojo `member_words_append_text`). The model text travels in the setup words, one copy per
construction (GradientBoosting.from_text's form: gbdt/gbdt_schema.mojo `gbdt_text_model_hook`); the file of a path is read by the glue's
load (XT_IMPORT_LOAD reads a path itself, as the door hands it). Pure: no state; once per construction."""
from core.member_schema_types import SchemaEstimator, SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_schema_text import schema_param_index, schema_word_put, schema_hook_refuse
from core.cluster_member_words import member_words_append_text

comptime _NAME = "ImportedTreeModel"
#: the words before the source's bytes (xtrees/import_member.mojo IMPORT_HEAD)
comptime _HEAD = 4


def import_source_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """`model_str` with `model_file` (module note)."""
    var file_at = schema_param_index(e, String("model_file"))
    var has_file = file_at >= 0 and file_at < len(finals) and finals[file_at].kind != SCHEMA_VALUE_NONE
    var has_text = at < len(finals) and finals[at].kind != SCHEMA_VALUE_NONE
    if has_file == has_text:
        _ = schema_hook_refuse(validate, "TypeError: " + _NAME + " takes exactly one of model_file and model_str")
        return
    if has_file and finals[file_at].kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, "TypeError: " + _NAME + " model_file must be a str path (pass os.fspath(path))")
        return
    if has_text and finals[at].kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, "TypeError: " + _NAME + " model_str must be a str (decode bytes first; UBJSON "
            + "and binary models are not read)")
        return
    var source = finals[file_at].text.copy() if has_file else finals[at].text.copy()
    schema_word_put(words, 2, 1.0 if has_file else 0.0)
    schema_word_put(words, 3, Float64(source.byte_length()))
    while len(words) < _HEAD:  # small-loop(the head words before the bytes, once)
        words.append(0.0)
    member_words_append_text(words, source)
