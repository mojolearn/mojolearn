# SPDX-License-Identifier: Apache-2.0
"""core/member_schema_rows.mojo IN A SPLIT BUILD (lane w55-schema-tables, 2026-12-13; staged over it by
tools/ops/capi_split.py, tools/ops/capi_units.json front.overlay): the same name, `schema_packed_row`, answered by the
unit that holds the estimator's family (core/seam_ids_schema.mojo SEAM_SCHEMA_ROWS; the unit's root answers with its
own core/member_schema_rows_<unit>.mojo through core/member_schema_seam.mojo `schema_rows_put`), so the front and
every unit compile the rows of no family: only core/member_schema_rows_front.mojo, the estimators whose family no
unit holds. The single library's form (the file this one is staged over, generated) imports every unit's rows module
and answers directly.

Every binary of a split build that reads the schema compiles this form (the stage is one tree): the front asks a
unit, a unit asks another unit (a META's nested estimator) or itself (through its own entry, already open: the front
opened it before any of its code ran). One ask per estimator per binary (core/member_schema_cache.mojo keeps the
decoded estimator), asked before that cache takes its lock. Imports no family module."""
from core.packed_rows import PackedText
from core.member_schema_rows_front import schema_rows_front
from core.seam_ids_schema import SEAM_SCHEMA_ROWS
from core.split_unit import split_unit_seam
# lane w622-untangle-hubs (2026-12-21): which unit holds a family is the directory's owners' byte (the index unit's
# words), no longer core/split_unit_map_families.mojo: this form (in every library that reads the schema) does not move
# when a family is added to a unit or moved between units
from core.member_schema_directory_source import schema_unit_of_family


def schema_packed_row(index: Int, family: Int) raises -> PackedText:
    """Estimator `index`'s packed schema row and its pool; `family` its member family
    (core/member_schema_index.mojo `schema_family_at`), which names the unit that holds the row: addresses [an
    Int[4] the unit fills], ints [seam, index]."""
    var unit = schema_unit_of_family(family)
    if unit < 0:
        return schema_rows_front(index)
    var words = List[Int](length=4, fill=0)
    var addresses: List[Int] = [Int(words.unsafe_ptr())]
    var ints: List[Int] = [index]
    # (the unit is named by family: tools/ops/check_split_seams.py reads `var unit = schema_unit_of_family(family)`,
    # and every unit that holds a family must answer; one directory read, once per estimator per binary)
    _ = split_unit_seam(unit, SEAM_SCHEMA_ROWS, addresses, ints^)
    var text = PackedText(words[0], words[1], words[2], words[3])
    _ = len(words)  # the unit wrote through its address above
    if text.size <= 0:
        raise Error("RuntimeError: mojolearn core: the unit of family " + String(family)
            + " answered no schema row for estimator " + String(index) + ": install the library's units built together")
    return text
