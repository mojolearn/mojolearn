# SPDX-License-Identifier: Apache-2.0
"""THE ESTIMATOR SCHEMA ROWS ACROSS A SPLIT LIBRARY'S UNITS (lane w55-schema-tables, 2026-12-13): the unit side of
the seam by which the front, or any unit, asks the unit that OWNS an estimator's family for that estimator's packed
schema row. Compiled in a split build only (it imports core/split_unit.mojo, whose generated maps exist only in the
split stage); the single library reads the rows directly (core/member_schema_rows.mojo).

WHO HOLDS WHAT. tools/ops/gen_member_schema.py writes one rows module per unit that has families
(core/member_schema_rows_<unit>.mojo: the packed rows of the estimators whose family tools/ops/capi_units.json gives
that unit) and one for the estimators of no unit (core/member_schema_rows_front.mojo). A unit's root imports its own
rows module and answers SEAM_SCHEMA_ROWS (core/seam_ids_schema.mojo) with `schema_rows_put` below:

    if seam == SEAM_SCHEMA_ROWS:
        schema_rows_put(schema_rows_<unit>(split_int(pp, np, 1)), aa, na)
        return

The split form of core/member_schema_rows.mojo (capi/split/front/core/member_schema_rows.mojo, staged over it) asks,
with `split_unit_seam(split_unit_of_family(family), SEAM_SCHEMA_ROWS, ...)`: by family, so every unit that holds a
family answers (tools/ops/check_split_seams.py reads that call and each root's compare). A nested estimator of
another family (a META's base, the causal learners' default models) is asked of ITS unit the same way: no unit
imports another family's rows.

WHAT CROSSES. Four plain words (core/packed_rows.mojo `PackedText`): the addresses and byte counts of the row and of
its pool, both string constants of the owning unit, alive while that unit is loaded (a unit is never closed:
core/split_unit.mojo). The ASKER decodes the row with its own decoder (core/member_schema_decode.mojo) into a
SchemaEstimator of its own, kept by its own section of core/member_schema_cache.mojo: no struct crosses, and a row
written for another decoder is refused by its stamp.

COST. One ask per estimator per binary, at the estimator's first use there (the cache keeps the decoded estimator):
one acquire load and one indirect call through the unit's entry. No state: a second binary compiling this module
holds nothing of it."""
from core.packed_rows import PackedText
from core.seam_ids_schema import SEAM_SCHEMA_ROWS as _SEAM_SCHEMA_ROWS_ID
from core.split_unit import split_int

#: The seam's id under this module's name too (its one definition is core/seam_ids_schema.mojo): a unit root may
#: import it from either module.
comptime SEAM_SCHEMA_ROWS = _SEAM_SCHEMA_ROWS_ID

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def schema_rows_put(text: PackedText, aa: Int, na: Int) raises:
    """A UNIT'S ANSWER to SEAM_SCHEMA_ROWS: the four words of the row its rows module gave, into the asker's Int[4]
    (addresses[0])."""
    var words = _IntP(unsafe_from_address=split_int(aa, na, 0))
    words[unsafe_offset=0] = text.data
    words[unsafe_offset=1] = text.size
    words[unsafe_offset=2] = text.pool
    words[unsafe_offset=3] = text.pool_size
