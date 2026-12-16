# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCVI UNIT of the split C library (lane split-build round 3, 2026-12-08: from the neural unit, split by rows file;
core/split_unit.mojo): NnScvi (late-bound: its member entry published at HELLO) and the front's SCVI seams
(core/seam_neural.mojo: settings, device word, model file save and load), with core/member_route_resolve.mojo's
statements for it. Exports `mjunit_nnscvi_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.archive_member_common import ArchiveLoad
from core.member_schema_types import SchemaValue
from core.member_families import MEMBER_FAMILY_NN_SCVI, member_family_name
from core.member_late_entry import member_late_publish
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_SEAM,
    SEAM_SCVI_SETTINGS, SEAM_SCVI_DEVICE_SET, SEAM_SCVI_FILE_BYTES, SEAM_SCVI_ARCHIVE_LOAD,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_with_kind,
    split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_NNSCVI
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_nnscvi.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_nnscvi import schema_rows_nnscvi
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_nnscvi import verify_nnscvi_answer
from core.split_unit import SEAM_SCHEMA_HOOK
from core.split_hooks_nnscvi import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from scvi.member_route_rows_nnscvi import nnscvi_route_serves, nnscvi_route, nnscvi_route_refusal
from scvi.scvi_member import scvi_member_v2, scvi_member_settings, scvi_member_device_set, scvi_member_file_bytes
from scvi.scvi_archive import scvi_archive_load


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_nnscvi.mojo)
    elif seam == SEAM_SCVI_SETTINGS:
        var keys = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var values = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        scvi_member_settings(split_int(pp, np, 1), keys[], values[])
    elif seam == SEAM_SCVI_DEVICE_SET:
        var device = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        scvi_member_device_set(split_int(pp, np, 1), device[])
    elif seam == SEAM_SCVI_FILE_BYTES:
        MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            scvi_member_file_bytes(split_int(pp, np, 1)))
    elif seam == SEAM_SCVI_ARCHIVE_LOAD:
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = scvi_archive_load(
            split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
    else:
        if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
            schema_rows_put(schema_rows_nnscvi(split_int(pp, np, 1)), aa, na)
            return
        raise split_not_here("nnscvi", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was third)
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_VERIFY:
        verify_nnscvi_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_nnscvi.mojo)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNSCVI, aa, na)
        member_late_publish(MEMBER_FAMILY_NN_SCVI, scvi_member_v2)
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        var family = split_int(pp, np, 0)
        if not nnscvi_route_serves(family):
            raise split_not_here("nnscvi", "the " + member_family_name(family) + " member family")
        if operation == SPLIT_OP_REFUSAL:
            split_put_text(split_int(aa, na, 0), nnscvi_route_refusal(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)))
        elif operation == SPLIT_OP_ROUTE:
            split_put_plan(split_int(aa, na, 0), split_with_kind(nnscvi_route(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
        else:
            raise split_not_here("nnscvi", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnscvi_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
