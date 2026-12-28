# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INDEX UNIT of the split C library (lane w622-untangle-hubs, 2026-12-21; core/split_unit.mojo): no member family
and no function table of its own. It is the ONE library of a split build that compiles the LIST of estimators, the
generated core/member_schema_directory.mojo (the count, each estimator's name, family and kind, and the unit that holds
each family's rows), and answers its words (core/seam_ids_schema.mojo SEAM_SCHEMA_DIRECTORY) to the front and every
family unit (capi/split/front/core/member_schema_directory_source.mojo asks once per column per process). So an
estimator added, removed or renamed rebuilds this small unit and the front's table, not the 19 family units that read
the schema. Exports `mjunit_index_v1` only.

STATE (Care: compiled into a second binary): none. The answer is the addresses of this unit's string constants, alive
while it is loaded (a unit is never closed); the asker keeps them in its own process slot."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here
from core.split_unit_names import SPLIT_UNIT_INDEX
from core.seam_ids_schema import SEAM_SCHEMA_DIRECTORY
from core.member_schema_directory import schema_directory_here
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_DIRECTORY:
        # addresses [the asker's Int[5]]: the count, the directory's, the names' and the owners' addresses, the
        # owners' byte count (core/member_schema_directory_read.mojo SchemaDirectory's fields, in its order)
        var d = schema_directory_here()
        var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        dst[unsafe_offset=0] = d.count
        dst[unsafe_offset=1] = d.directory
        dst[unsafe_offset=2] = d.names
        dst[unsafe_offset=3] = d.owners
        dst[unsafe_offset=4] = d.families
    else:
        raise split_not_here("index", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_INDEX, aa, na)
    else:
        # no member family, function table or verify lane is this unit's (tools/ops/capi_units.json)
        raise split_not_here("index", "operation " + String(operation))


# the experiment-define refusals (tools/experiment_guards.py: every unit root asserts the shared guards; this unit has
# no family of its own)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK


@export
def mjunit_index_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # every library unit refuses an invalid experiment configuration at compile time (tools/experiment_guards.py)
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
