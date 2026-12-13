# SPDX-License-Identifier: Apache-2.0
"""Versioned native Unicode scalar names/digits for archive literal decoding: THE TABLE AND ITS ONE FILL.

UCD records are generated from pinned official data. No CPython internals,
Python decoder, runtime module import or external data loader is involved.
The compact records share one name/code point with a version-presence mask.

This is the ONLY module that imports the generated table (core/archive_unicode_names_generated.mojo, 1.2 MB of text).
It writes the table once per process into the named slot the lookups read (core/archive_unicode_slot.mojo;
`archive_unicode_table_fill`). Nothing but core/seam_unicode.mojo (the single library's direct call) and the unit root
that answers that seam in a split build (capi/split/unit_formats.mojo) imports this module: the lookups are
core/archive_unicode_lookup.mojo (lane w55-layers, 2026-12-13; they were here, and the table came into the front and
17 family units with them). The digest pin stays in this file: tools/generated_sources.py reads it here.
"""
from core.archive_unicode_names_generated import (
    ARCHIVE_UNICODE_TABLE_SHA256, ARCHIVE_UNICODE_NAME_COUNT,
    ARCHIVE_UNICODE_NAME_OFFSETS, ARCHIVE_UNICODE_NAMES, ARCHIVE_UNICODE_DIGITS,
    ARCHIVE_UNICODE_CJK_RANGES, ARCHIVE_UNICODE_TANGUT_RANGES,
)
from core.archive_unicode_slot import ARCHIVE_UNICODE_DATA, archive_unicode_lock_word
from core.shared_slot import shared_slot_lock, shared_slot_unlock, shared_slot_published, shared_slot_publish

comptime ARCHIVE_UNICODE_TABLE_SHA256_PINNED = "008b4b54a8a01ae692b2a19f1d16995dcca1c2d112cff162eb74096805ee1179"


def archive_unicode_table_fill() raises:
    """Write this image's table into the process's slot and publish it; a no-op when it is published. Once per
    process (a second caller that arrives during the fill waits on the slot's lock word for five moves). The digest
    pin is compared here, once, before anything is written (the lookups compared it per call)."""
    if String(ARCHIVE_UNICODE_TABLE_SHA256) != String(ARCHIVE_UNICODE_TABLE_SHA256_PINNED):
        raise Error("archive Unicode: regenerate the pinned native Unicode table before compilation")
    var data = ARCHIVE_UNICODE_DATA.get_or_create_ptr()
    var word = archive_unicode_lock_word(data)
    if shared_slot_published(word, len(data[].lock)):
        return
    # built before the lock is taken (the copies allocate; nothing under the lock but five moves and the word)
    var names = String(ARCHIVE_UNICODE_NAMES)
    var offsets = String(ARCHIVE_UNICODE_NAME_OFFSETS)
    var digits = String(ARCHIVE_UNICODE_DIGITS)
    var cjk = String(ARCHIVE_UNICODE_CJK_RANGES)
    var tangut = String(ARCHIVE_UNICODE_TANGUT_RANGES)
    shared_slot_lock(word)
    if shared_slot_published(word, len(data[].lock)):
        shared_slot_unlock(word)  # another thread or image filled it meanwhile: its strings stay, these are dropped
        return
    data[].count = Int(ARCHIVE_UNICODE_NAME_COUNT)
    data[].names = names^
    data[].offsets = offsets^
    data[].digits = digits^
    data[].cjk = cjk^
    data[].tangut = tangut^
    shared_slot_publish(word, len(data[].lock))
    shared_slot_unlock(word)
