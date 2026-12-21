# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE VERIFY, SPLIT BY UNIT (sub-lane split-verify, round 3 of lane split-build, 2026-12-08): what the verify's
FRONT (core/core_verify.mojo: the lane index, the runner, the comparison with the reference, the report) and the UNIT
that runs a lane (core/verify_run.mojo: the lane's construction, fit, calls and digest, the same statements as before)
hand each other, in either build.

WHERE A LANE RUNS. tools/ops/gen_verify_table.py writes ONE TABLE PER UNIT (the lanes of that unit's families and
function tables, tools/ops/capi_units.json, as PACKED ROWS) and the INDEX (per lane its name, its table and its number
in it, its reference, its estimator family; the coverage listing). Lane w591 (2026-12-21): they are DATA files beside
the packaged models, read once per process by the front (core/verify_data.mojo); the front reads lane `which`'s row
itself (`verify_table_row`), decodes it (core/verify_lane_decode.mojo) and runs it (core/verify_run.mojo
`verify_run_lane`), in the single and the split library alike. No unit compiles a table or answers a verify ask
(SPLIT_OP_VERIFY is retired), so a verify test added rebuilds no library. A lane whose estimator makes nested
states of other families (a META, a search) makes them through the member route, which in a split build asks their own
units: any unit can run any lane; the table only decides which unit holds the lane's row.

THE REQUEST (the front's runner to its lane run, core/core_verify.mojo `_ask` to core/verify_run.mojo). addresses:
  [0] a VerifyAsk   (in)   the operation, the lane (`which` in the whole table, `at` in its unit's table), the tamper,
                           its bump, an earlier made state, the trace switch and the lane's reference (the index holds
                           the references: recording them changes a data file, never a library)
  [1] a VerifyAnswer (out) the outcome, the lane's same_as, and for the pool's ask whether it left the lane to the serial
                           pass and the unfitted state it handed over
  [2] an extra value (out) the run's own words (core/verify_run.mojo `verify_run_lane`): VERIFY_ASK_LANE a VerifyLane,
                           VERIFY_ASK_INPUT a List[UInt8]
ints and floats: none.

COST. One row read (four words) and one decode per lane per verify run. Nothing on any other path reads this module.

Imports no family (only the verify's types). `VerifyAsk`, the ask words and the request's address readers are
core/verify_ask.mojo's (moved there unchanged, so a unit's table compiles them without the verify's types); they are
imported here, and the front's modules name them from either module."""
from core.verify_types import VERIFY_OUTCOME_REFUSED, VERIFY_ANSWER_UNJUDGED
from core.verify_ask import (
    VerifyAsk, VERIFY_ASK_RUN, VERIFY_ASK_POOL, VERIFY_ASK_LANE, VERIFY_ASK_INPUT, VERIFY_ASK_ADDRESSES,
    verify_address, verify_ask_at,
)

comptime _WORDS = "mojolearn core verify: "

# THE VERIFY'S SEAMS (SPLIT_OP_SEAM, ids of sub-lane split-verify's range 350-399; core/seam_verify_evidence.mojo, its
# split form in capi/split/front/core/; answered by the evidence unit's root). The loopback peer's port word is lane
# split-seams-a's (core/seam_cross_vendor.mojo, id 20).
#: (id 350, the multi-GPU evidence test's in-process run, is retired with it: lane w507; never reuse it)
#: one role of the cross-vendor test (core/multi_gpu_evidence.mojo `multi_gpu_evidence_role`): addresses [out_path
#: String, mode String, answer Bool], ints [seam]; once per role
comptime SEAM_VERIFY_MULTI_GPU_ROLE = 351


struct VerifyOutcome(Copyable, Movable, Defaultable):
    """One lane's outcome: VERIFY_OUTCOME_*, the digest it got ("" none), the digest expected ("" none) and the
    refusal's or the note's text ("" none). `ns` (lane fixtures-fast round 2): the lane's wall time in nanoseconds,
    one clock read before and one after `_outcome_of` (the run, its digest and its comparison; a pool lane's state
    construction before it is not counted); 0 when it did not run. Never digested, never compared.
    (Moved unchanged from core/core_verify.mojo by sub-lane split-verify: the front and the unit both hold one.)"""
    var outcome: Int
    var digest: String
    var expected: String
    var text: String
    var ns: Int
    # lane verify-in-core round 3 (sub-lane P3; the old `verify --show-paths`): the lane's ACTIVITY RECORD as JSON (the
    # GPU launches, uploads, downloads and host tasks its run made: core/runtime_fn_entry.mojo
    # `runtime_activity_json`), taken only by a run with VERIFY_FLAG_ACTIVITY; "" for every other run. Never digested.
    var activity: String
    # THE ANSWER (2026-12-14): VERIFY_ANSWER_* of the same run's outputs against the lane's stated expectations
    # (core/verify_run.mojo `_answer_check`), independent of the digest outcome above; `answer_text` the first
    # expectation that does not hold, in words ("" none). A lane that states none is VERIFY_ANSWER_NONE (set by
    # core/verify_run.mojo `_outcome_of` for every outcome it answers). Never digested.
    var answer: Int
    var answer_text: String
    # audit w520-v1a (B3, THE RIDERS): the lane index of the owner whose run gave this RIDER's outcome in this verify
    # run (core/core_verify.mojo `_outcomes_of`: its call ran on the owner's one fit); -1 when the lane ran whole (every
    # other lane, and a rider run alone or in an activity-record run). The evidence document's cell names it
    # ("fit_of"). Never digested, never compared.
    var fit_of: Int

    def __init__(out self):
        self.outcome = VERIFY_OUTCOME_REFUSED
        self.digest = String("")
        self.expected = String("")
        self.text = String("RuntimeError: " + _WORDS + "the lane did not run")
        self.ns = 0
        self.activity = String("")
        self.answer = VERIFY_ANSWER_UNJUDGED
        self.answer_text = String("")
        self.fit_of = -1

    def __init__(out self, outcome: Int, var digest: String, var expected: String, var text: String):
        self.outcome = outcome
        self.digest = digest^
        self.expected = expected^
        self.text = text^
        self.ns = 0
        self.activity = String("")
        self.answer = VERIFY_ANSWER_UNJUDGED
        self.answer_text = String("")
        self.fit_of = -1


# struct VerifyAsk: core/verify_ask.mojo (lane w55-fn-verify-tables: moved there unchanged; imported above)


struct VerifyAnswer(Movable, Defaultable):
    """The unit's answer (module note, THE REQUEST): the lane's outcome, its VerifyLane.same_as (read from the lane the
    unit built: the front's same-run pass reads it from here, never builds a lane), and for VERIFY_ASK_POOL whether the
    lane was left to the serial pass (`deferred`) and the unfitted state handed over (`kept`, 0 none)."""
    var outcome: VerifyOutcome
    var same_as: String
    var deferred: Bool
    var kept: Int
    # lane w520-v1 (B3): THE RIDERS' OUTCOMES of an owner's run (core/verify_run.mojo THE RIDERS), one per rider the
    # front handed over, in its order; empty (no allocation) for every other run
    var more: List[VerifyOutcome]

    def __init__(out self):
        self.outcome = VerifyOutcome()
        self.same_as = String("")
        self.deferred = True
        self.kept = 0
        self.more = List[VerifyOutcome]()


def verify_answer_at(aa: Int, na: Int) raises -> MutPointer[VerifyAnswer, MutUntrackedOrigin]:
    """The request's VerifyAnswer (addresses[1])."""
    return MutPointer[VerifyAnswer, MutUntrackedOrigin](unsafe_from_address=verify_address(aa, na, 1))


# `verify_serve` / `verify_serve_refused` (a unit's answer with a BUILT VerifyLane, lane verify-parts) are deleted with
# the statement tables they served (lane w55-fn-verify-tables, 2026-12-13); since lane w591 the front reads each row
# from the run-time tables (core/verify_data.mojo `verify_table_row`, which refuses a row outside a table in words).
