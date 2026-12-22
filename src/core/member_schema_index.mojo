# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR SCHEMA'S INDEX (lane w55-schema-tables; HAND-WRITTEN since lane w622-untangle-hubs, 2026-12-21): how
many estimators the table holds, each one's name, member family and kind, and `schema_estimator_at`, the estimator
built from its packed row (core/member_schema_rows.mojo gives the row, core/member_schema_decode.mojo reads it).

WHERE THE LIST IS. This module holds no list. The directory (one fixed-width constant of 16 digits an estimator, the
names, each family's unit) is generated into core/member_schema_directory.mojo and read through ONE body,
core/member_schema_directory_read.mojo `SchemaDirectory`, taken from core/member_schema_directory_source.mojo: the
constants this binary compiles in the single library and in every program that compiles the core in; the `index`
unit's answer in a split build (its split form). Before, this module was generated with the list inside and compiled
into 19 of the split library's 29 libraries: one estimator added, removed or renamed rebuilt all 19. Each estimator's
table index as a compile-time constant (SCHEMA_INDEX_*) is core/member_schema_index_names.mojo's, imported only where
a door names its estimator by index.

COST (Care). A SCAN of the table (a name, a (family, kind)) takes `schema_directory()` ONCE and reads the directory's
digits in its loop, as the generated functions read their constants: nothing decoded, no call per estimator that is
not inlined, no lookup in the loop. The one-estimator functions below take the directory per call: each is called once
per question (a first decode, a refusal's name), never inside a loop over the table. Pure functions: no state."""
from core.member_schema_types import SchemaEstimator
from core.member_schema_decode import schema_decode_estimator
from core.member_schema_rows import schema_packed_row
from core.member_schema_directory_source import schema_directory


def schema_estimator_count() raises -> Int:
    """How many estimators the table holds (the directory's count). Once per question; a scan takes
    `schema_directory()` itself and reads its `count`."""
    return schema_directory().count


# The three one-estimator readers keep the generated index's signatures (no `raises`): a directory that cannot be had
# (a split build whose index unit cannot be loaded: `schema_directory` refuses in words at the next raising question)
# answers as an index outside the table does.


def schema_name_at(index: Int) -> String:
    """The public class name of estimator `index` ("" outside the table). One question; a scan reads
    `schema_directory().name_at` in its loop."""
    try:
        return schema_directory().name_at(index)
    except:
        return String("")


def schema_family_at(index: Int) -> Int:
    """The member family of estimator `index` (-1 outside the table). One question; a scan reads
    `schema_directory().family_at` in its loop."""
    try:
        return schema_directory().family_at(index)
    except:
        return -1


def schema_kind_at(index: Int) -> Int:
    """The member kind of estimator `index` (SchemaEstimator.kind; -1 outside the table). One question; a scan reads
    `schema_directory().kind_at` in its loop."""
    try:
        return schema_directory().kind_at(index)
    except:
        return -1


def schema_estimator_at(index: Int) raises -> SchemaEstimator:
    """Estimator `index`, BUILT from its packed row (a few thousand cells read once): the callers keep it
    (core/member_schema_cache.mojo `schema_estimator_ref`: once per estimator per binary). An index outside the table
    is refused."""
    var d = schema_directory()
    if index < 0 or index >= d.count:
        raise Error("mojolearn core: no estimator " + String(index) + " in the schema table")
    return schema_decode_estimator(schema_packed_row(index, d.family_at(index)))
