# SPDX-License-Identifier: Apache-2.0
"""core/member_schema_rows.mojo IN A SPLIT BUILD (lane w55-schema-tables, 2026-12-13; staged over it by
tools/ops/capi_split.py, tools/ops/capi_units.json front.overlay): the same name, `schema_packed_row`, answered by the
unit that holds the estimator's family (core/member_schema_seam.mojo SEAM_SCHEMA_ROWS; the unit's root answers with
its own core/member_schema_rows_<unit>.mojo), so the front and every unit compile the rows of no family: only
core/member_schema_rows_front.mojo, the estimators whose family no unit holds. The single library's form (the file
this one is staged over, generated) imports every unit's rows module and answers directly.

Every binary of a split build that reads the schema compiles this form (the stage is one tree): the front asks a
unit, a unit asks another unit (a META's nested estimator) or itself (through its own entry, already open: the front
opened it before any of its code ran). One ask per estimator per binary (core/member_schema_cache.mojo keeps the
decoded estimator). Imports no family module."""
from core.packed_rows import PackedText
from core.member_schema_rows_front import schema_rows_front
from core.member_schema_seam import schema_rows_ask
from core.split_unit_map import split_unit_of_family


def schema_packed_row(index: Int, family: Int) raises -> PackedText:
    """Estimator `index`'s packed schema row and its pool; `family` its member family
    (core/member_schema_index.mojo `schema_family_at`), which names the unit that holds the row."""
    var unit = split_unit_of_family(family)
    if unit < 0:
        return schema_rows_front(index)
    return schema_rows_ask(unit, index)
