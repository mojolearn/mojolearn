# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCHEMA WORDS A SAVED STATE IS HELD TO (lane w1113, 2026-12-29). A state blob (core/member_meta_archive.mojo
`meta_state_bytes`) names its class and the classes of the states inside it, each with ITS OWN schema word
(core/member_schema_types.mojo `SchemaEstimator.schema_word`: the hash of what a saved state of the class means, its
parameters with their kinds and defaults and its stored attributes, written by tools/ops/gen_member_schema.py
`give_class_words` into the class's row; its documentation, methods and tests are no part of it). A load compares each with
this library's word for that class. So a state saved before another class's schema changed still loads, and one whose own
class, or a class it holds, changed is refused in words that name it. The word of the whole library
(core/package_version_read.mojo) is in no saved state: it moves with every edit of every family.

A MODEL FILE holds the words too (audit w1113a): a "mojolearn-meta-1" file of every class it holds (its CLASSES section,
core/member_meta_archive.mojo), a class's own ZIP file of its class (core/archive_member_common.mojo
`ARCHIVE_CLASS_SCHEMA`). A file holds the values its caller gave alone, so a changed default was read into it in silence.
Three formats hold none, for they have no place for one and leave no value to a default: a Sequential's checkpoint and a
byte language model's hold their whole configuration, SCVI's is another library's layout.

One body of the comparison (`saved_class_changed`), read by those loads and by a program file's load, which asks every
state it carries before it makes one (autograd/program_states.mojo, `saved_blob_changed`); and the words of a family's
classes for a capture's source (`family_class_words`, transformer/verify_lm_capture.mojo).

COST. A word is a field of the class's estimator, built once per binary (core/member_schema_cache.mojo): one scan of the
class names and one load per class of a blob, once per save or load; nothing per row, step or call of a state. No state: a
second binary compiling this file in holds none. Imports no family. Unsafe memory operations: none."""
from core.member_schema_cache import schema_estimator_ref, schema_find_cached
from core.member_schema_directory_source import schema_directory

#: where a state blob holds the C interface version it was written with, then its class's word and its class's name (the
#: 16 bytes of its tag, then the format's version, the length and the checksum, eight bytes each)
comptime _BLOB_ABI_AT = 40
comptime _BLOB_WORD_AT = 48
comptime _BLOB_CLASS_AT = 56


def saved_class_word(index: Int) raises -> Int:
    """The schema word of estimator `index` in this library."""
    return schema_estimator_ref(index)[].schema_word


def saved_class_changed(name: String, saved: Int) raises -> String:
    """"" when this library describes class `name` as the library that saved it did (`saved` its word there); else what
    differs, to stand after the state's name."""
    var index = schema_find_cached(name)
    if index < 0:
        return "holds a " + name + ", a class this library does not describe"
    var now = saved_class_word(index)
    if now == saved:
        return String("")
    return ("was saved with another schema of " + name + " (" + String(saved) + "; this library's is " + String(now) + ")")


def _word_at(bytes: List[UInt8], at: Int) -> Int:
    """The little-endian word at `at`; the caller holds `at` + 8 to the length."""
    var word = 0
    for b in range(8):  # small-loop(one word's bytes)
        word |= Int(bytes[at + b]) << (8 * b)
    return word


def _text_end(bytes: List[UInt8], at: Int) -> Int:
    """Where the item after the TEXT at `at` starts (its byte count, the bytes, padding to 8); -1 when the bytes end
    before it does."""
    if len(bytes) - at < 8:
        return -1
    var count = _word_at(bytes, at)
    if count < 0 or count > len(bytes) - at - 8:
        return -1
    var end = at + 8 + (count + 7) // 8 * 8
    return end if end <= len(bytes) else -1


def _changed_at(bytes: List[UInt8], at: Int, saved: Int) raises -> String:
    """`saved_class_changed` of the TEXT at `at`, whose end `_text_end` found; "" for bytes that are no text (a damaged
    blob, which its load refuses by its checksum)."""
    var first = at + 8
    var name = String("")
    try:
        name = String(from_utf8=Span(bytes)[first : first + _word_at(bytes, at)])
    except:
        return String("")
    return saved_class_changed(name, saved)


def saved_blob_changed(bytes: List[UInt8], abi: Int) raises -> String:
    """Why a state blob cannot be loaded by this library, whose C interface version is `abi`: the versions, or the first
    class of the blob whose schema is not this library's; "" when there is none. Read from the blob's head, nothing made.
    Bytes too short or too damaged to say it answer "": their load refuses them in its own words. Once per state of a
    program file."""
    if len(bytes) < _BLOB_CLASS_AT:
        return String("")
    var saved_abi = _word_at(bytes, _BLOB_ABI_AT)
    if saved_abi != abi:
        return ("was saved with C API version " + String(saved_abi) + " (this library's is " + String(abi) + ")")
    var end = _text_end(bytes, _BLOB_CLASS_AT)
    if end < 0:
        return String("")
    var changed = _changed_at(bytes, _BLOB_CLASS_AT, _word_at(bytes, _BLOB_WORD_AT))
    if changed.byte_length() > 0 or len(bytes) - end < 8:
        return changed^
    var held = _word_at(bytes, end)
    var at = end + 8
    for _ in range(max(held, 0)):  # small-loop(the classes inside one saved state)
        end = _text_end(bytes, at)
        if end < 0 or len(bytes) - end < 8:
            return String("")
        changed = _changed_at(bytes, at, _word_at(bytes, end))
        if changed.byte_length() > 0:
            return changed^
        at = end + 8
    return String("")


def family_class_words(family: Int) raises -> String:
    """"<class> <word>;" of every class of member `family`, in table order: what a capture says its source was. One pass
    over the directory, once per capture."""
    var d = schema_directory()
    var said = String("")
    for i in range(d.count):  # small-loop(the schema's estimators, once per capture)
        if d.family_at(i) == family:
            said += d.name_at(i) + " " + String(saved_class_word(i)) + ";"
    return said^
