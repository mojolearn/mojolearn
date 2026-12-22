# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE THE ESTIMATOR DIRECTORY COMES FROM, THE SINGLE LIBRARY'S FORM (lane w622-untangle-hubs, 2026-12-21).

The single library, the in-place checks and every program that compiles the core in read the directory
(core/member_schema_directory_read.mojo `SchemaDirectory`) from the constants they compile
(core/member_schema_directory.mojo, generated): comptime addresses, no lookup, no lock, as the generated index read its
constants before. In a SPLIT build capi/split/front/core/member_schema_directory_source.mojo is staged over this file
(tools/ops/capi_units.json front.overlay): the same two names, answered by the `index` unit, the one library that
compiles the list, so a family unit's key does not move when an estimator is added, removed or renamed elsewhere.

COST. `schema_directory()` is taken once before a scan and passed by value (module note of the reader). No state: a
second binary compiling this file in holds none. Imports no family."""
from core.member_schema_directory_read import SchemaDirectory
from core.member_schema_directory import schema_directory_here


@always_inline
def schema_directory() raises -> SchemaDirectory:
    """The directory of this binary's estimator table (the constants it compiles)."""
    return schema_directory_here()


@always_inline
def schema_unit_of_family(family: Int) raises -> Int:
    """The library unit that holds `family`'s schema rows (-1: none; the single library holds every family)."""
    return schema_directory().unit_of_family(family)
