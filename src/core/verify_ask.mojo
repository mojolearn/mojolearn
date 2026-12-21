# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FRONT'S ASK OF ONE VERIFY LANE (lane w55-fn-verify-tables, 2026-12-13; `VerifyAsk`, the ask words and the
request's address readers moved unchanged out of core/split_verify.mojo). Verify is started and judged through the
exported C functions (`mojolearn_verify_run`); these are the words the front's runner (core/core_verify.mojo) hands
its lane run (core/verify_run.mojo `verify_run_lane`).

THE REQUEST (core/split_verify.mojo THE REQUEST). addresses:
  [0] a VerifyAsk    (in)   the operation, the lane (`which` in the whole table, `at` in its unit's table) and the
                            front's own run words
  [1] a VerifyAnswer (out)  core/split_verify.mojo's
  [2] an extra value (out)  VERIFY_ASK_LANE a VerifyLane, VERIFY_ASK_INPUT a List[UInt8]
Lane w591 (2026-12-21): no unit answers an ask any more. A lane's packed row was asked of the unit compiling its table
(SPLIT_OP_VERIFY, retired); the tables are run-time data now and the front reads the row itself
(core/verify_data.mojo `verify_table_row`), so nothing of the verify is compiled into a family unit.

COST. None on any product path. No state. Imports no family and nothing of the verify's types."""

comptime _WORDS = "mojolearn core verify: "

#: run lane `at` of the unit's table to its outcome (core/verify_run.mojo `_outcome_of`), freeing `made` on every path
comptime VERIFY_ASK_RUN = 1
#: a pool task's lane (core/verify_run.mojo `_pool_outcome`): run here when its kind is GIL_FREE, else left to the serial
#: pass (`deferred`), its unfitted state handed over in `kept`
comptime VERIFY_ASK_POOL = 2
#: the lane itself, built from its row, into the VerifyLane at addresses[2] (core/verify_run.mojo `verify_run_lane`)
comptime VERIFY_ASK_LANE = 3
#: the lane's input bytes (addresses[2]: a List[UInt8]; core/verify_run.mojo `verify_input_bytes`), the front's own
comptime VERIFY_ASK_INPUT = 4
#: the request's address words
comptime VERIFY_ASK_ADDRESSES = 3


struct VerifyAsk(Movable):
    """The front's ask of one lane (module note, THE REQUEST): VERIFY_ASK_*, the lane's number in the whole table
    (`which`: the trace names it) and in its unit's table (`at`), the tamper and its units (`bump`, 1 .. 255), an
    estimator lane's unfitted state a pool task made earlier (`made`, 0 none: taken over and freed on every path), the
    trace switch (MOJOLEARN_VERIFY_TRACE, read once per run by the front) and the lane's recorded reference."""
    var op: Int
    var which: Int
    var at: Int
    var tamper: Bool
    var bump: Int
    var made: Int
    var trace: Bool
    var expected: String

    def __init__(out self, op: Int, which: Int, at: Int, tamper: Bool, bump: Int, made: Int, trace: Bool,
                 var expected: String):
        self.op = op
        self.which = which
        self.at = at
        self.tamper = tamper
        self.bump = bump
        self.made = made
        self.trace = trace
        self.expected = expected^


comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def verify_address(aa: Int, na: Int, k: Int) raises -> Int:
    """Address word `k` of a SPLIT_OP_VERIFY request (`na` words at `aa`)."""
    if k < 0 or k >= na:
        raise Error("RuntimeError: " + _WORDS + "a verify request has " + String(na) + " address words; word "
            + String(k) + " was read")
    return _IntP(unsafe_from_address=aa)[k]


def verify_ask_at(aa: Int, na: Int) raises -> MutPointer[VerifyAsk, MutUntrackedOrigin]:
    """The request's VerifyAsk (addresses[0])."""
    return MutPointer[VerifyAsk, MutUntrackedOrigin](unsafe_from_address=verify_address(aa, na, 0))


# `verify_put_packed`, `verify_no_row`, `verify_no_ask` (a unit's answer to SPLIT_OP_VERIFY and its two refusals) are
# deleted with the compiled unit tables that called them (lane w591, 2026-12-21: the tables are run-time data read by
# the front, core/verify_data.mojo `verify_table_row`, which refuses a row outside a table in the same words).
