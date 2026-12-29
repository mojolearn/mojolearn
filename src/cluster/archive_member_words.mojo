# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SMALL READINGS THE CLUSTERING FAMILIES' MODEL FILES SHARE (lane w1083, 2026-12-28): a parameter's saved text, a
parameter's name table, the tables a refusal names. Split unchanged out of cluster/archive_member_cluster.mojo when its
formats went to the unit of each family (cluster/archive_member_cluster.mojo, dbscan/archive_member_density.mojo,
spectral/archive_member_spectral.mojo), so that one copy serves the three. Once per save or load."""
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT
from core.archive_member_common import archive_named_value, archive_enum_table


def archive_saved_names(table: StaticString) -> List[String]:
    var names = List[String]()
    var parts = String(table).split(",")
    for i in range(len(parts)):  # small-loop(a fixed name table)
        names.append(String(parts[i]))
    return names^


def archive_no_tables() -> List[List[String]]:
    return List[List[String]]()


def archive_one_table(var table: List[String]) -> List[List[String]]:
    var tables = List[List[String]]()
    tables.append(table^)
    return tables^


def archive_given_text(record: MemberSchemaRecord, name: String) raises -> String:
    """A text parameter as given (the save's `str` / `_typed_text` step); an int code by its schema spelling."""
    var value = archive_named_value(record, name)
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_INT:
        var names = List[String]()
        var codes = List[Int]()
        archive_enum_table(record.index, name, names, codes)
        for k in range(len(names)):  # small-loop(a fixed name table)
            if codes[k] == Int(value.integer):
                return names[k].copy()
    raise Error("ValueError: mojolearn " + record.name + ".save: " + name + " holds a value whose saved text the "
        + "format does not give")


def archive_names_of(index: Int, name: String) raises -> List[String]:
    var names = List[String]()
    var codes = List[Int]()
    archive_enum_table(index, name, names, codes)
    return names^
