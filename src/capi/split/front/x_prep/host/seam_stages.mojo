# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/host/seam_stages.mojo IN A SPLIT BUILD (lane w860, 2026-12-25; staged over it by tools/ops/capi_split.py, overlay
"x_prep/host/seam_stages.mojo", for the front and every unit): the same names. A stage is one read of its op word's kept
address (core/split_host_stages.mojo) and one call of it, in place of the single form's nine compares and a call; the table is
looked up once a program. The first program that names a word of a range asks the stack unit that compiles the range
(capi/split/unit_stagebase.mojo .. unit_stagelast.mojo answer SEAM_HOST_STAGES by storing the address of every stage they hold),
once per range per process. Imports no x_prep module."""
from std.atomic import Atomic, Ordering
from core.host_stage_ranges import (
    HOST_STAGE_CUT_CELLS, HOST_STAGE_CUT_FITS, HOST_STAGE_CUT_FUNCTIONS, HOST_STAGE_CUT_FUNCTIONS_END, HOST_STAGE_CUT_LAST,
    HOST_STAGE_CUT_MAP, HOST_STAGE_CUT_ROWS, HOST_STAGE_CUT_SUMS, HOST_STAGE_KS_TAIL, HOST_STAGE_SCORE_TAILS, HOST_STAGE_WORDS,
    HostStageCall,
)
from core.seam_ids_series import SEAM_HOST_STAGES
from core.split_host_stages import host_stage_table
from core.split_unit import split_unit_seam
from core.split_unit_names import (
    SPLIT_UNIT_STAGEBASE, SPLIT_UNIT_STAGECELLS, SPLIT_UNIT_STAGEFITS, SPLIT_UNIT_STAGEFUNCTIONS, SPLIT_UNIT_STAGELAST,
    SPLIT_UNIT_STAGEMAP, SPLIT_UNIT_STAGESUMS, SPLIT_UNIT_STAGETESTS,
)

comptime _WORDS = MutPointer[Int64, MutUntrackedOrigin]


@always_inline
def seam_host_stages() raises -> _WORDS:
    return host_stage_table()


@always_inline
def seam_host_stage_admit(table: _WORDS, op: Int) raises:
    """Raises for a word that is no stage; asks for its range at the range's first use."""
    if op < 0 or op >= HOST_STAGE_WORDS or Atomic.load[ordering=Ordering.ACQUIRE](table.unsafe_offset(op)) == 0:
        _ask(table, op)


def _ask(table: _WORDS, op: Int) raises:
    """Once per range per process (and before the refusal of a word no unit holds)."""
    if op >= 0 and op < HOST_STAGE_WORDS:
        var addresses: List[Int] = [Int(table)]
        var ints: List[Int] = [HOST_STAGE_WORDS]
        if op < HOST_STAGE_CUT_MAP or op >= HOST_STAGE_SCORE_TAILS:
            _ = split_unit_seam(SPLIT_UNIT_STAGEBASE, SEAM_HOST_STAGES, addresses, ints^)
        elif op < HOST_STAGE_CUT_CELLS:
            _ = split_unit_seam(SPLIT_UNIT_STAGEMAP, SEAM_HOST_STAGES, addresses, ints^)
        elif op < HOST_STAGE_CUT_ROWS:
            _ = split_unit_seam(SPLIT_UNIT_STAGECELLS, SEAM_HOST_STAGES, addresses, ints^)
        elif op < HOST_STAGE_CUT_FITS or op == HOST_STAGE_KS_TAIL:
            _ = split_unit_seam(SPLIT_UNIT_STAGETESTS, SEAM_HOST_STAGES, addresses, ints^)
        elif op >= HOST_STAGE_CUT_FUNCTIONS and op < HOST_STAGE_CUT_FUNCTIONS_END:
            # (the special functions' words stand inside the next range)
            _ = split_unit_seam(SPLIT_UNIT_STAGEFUNCTIONS, SEAM_HOST_STAGES, addresses, ints^)
        elif op < HOST_STAGE_CUT_SUMS:
            _ = split_unit_seam(SPLIT_UNIT_STAGEFITS, SEAM_HOST_STAGES, addresses, ints^)
        elif op < HOST_STAGE_CUT_LAST:
            _ = split_unit_seam(SPLIT_UNIT_STAGESUMS, SEAM_HOST_STAGES, addresses, ints^)
        else:
            _ = split_unit_seam(SPLIT_UNIT_STAGELAST, SEAM_HOST_STAGES, addresses, ints^)
        if Atomic.load[ordering=Ordering.ACQUIRE](table.unsafe_offset(op)) != 0:
            return
    raise Error(String("x_prep: unknown op ", op))


@always_inline
def seam_host_stage_run(table: _WORDS, op: Int, total: Int, f: MutPointer[Float32, MutAnyOrigin],
                        q: MutPointer[Int32, MutAnyOrigin]) raises:
    """The stage of op, a word admitted above."""
    var code = Int(table[unsafe_offset=op])
    var stage = Pointer(to=code).unsafe_bitcast[HostStageCall]()[]
    _ = code
    stage(total, Int(f), Int(q))
