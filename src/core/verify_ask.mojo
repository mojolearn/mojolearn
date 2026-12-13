# SPDX-License-Identifier: Apache-2.0
"""THE ASK OF A UNIT'S GENERATED TABLES (lane w55-fn-verify-tables, 2026-12-13; `VerifyAsk`, the ask words and the
request's address readers moved unchanged out of core/split_verify.mojo): what the FRONT asks of the unit that holds a
packed table row, and what the unit answers, in either build.

  a verify lane          VERIFY_ASK_LANE: row `at` of the unit's verify table (core/verify_table_<unit>.mojo)
  a function's layout    VERIFY_ASK_FUNCTION_LAYOUT: row `at` of the unit's function schema table
  a function's params    VERIFY_ASK_FUNCTION_PARAMS      (core/function_schema_<unit>.mojo)

THE REQUEST (core/split_unit.mojo SPLIT_OP_VERIFY, and the single library's direct call: the same words). addresses:
  [0] a VerifyAsk    (in)   the operation and the row's number in the unit's table (`at`); the other fields are the
                            front's own run words (core/split_verify.mojo THE REQUEST)
  [1] a VerifyAnswer (out)  core/split_verify.mojo's; a unit never writes it
  [2] a PackedText   (out)  the row: the address and byte count of the row's string constant and of its pool
                            (core/packed_rows.mojo), constants of the answering library, alive while it is loaded
The unit DECODES NOTHING: its table is constants and one answer function, and it compiles this module and
core/packed_rows.mojo only (before: the verify's types, core/split_verify.mojo and 52,000 lines of lane statements
across 21 units). The front decodes the row with its own decoder (core/verify_lane_decode.mojo,
core/function_layout_decode.mojo); both sides compile this module from the same source, so the ask has one layout (a
unit of another build is refused at HELLO, core/split_unit.mojo), and each row starts with its layout's stamp, which the
decoder checks in words.

COST. One ask per verify lane per run; one per function's layout and one per its params, per process per library (at
its plan's build, core/function_route.mojo): a direct call in the single library, one acquire load and one indirect
call through the unit's entry in the split library. No allocation on the unit's side. No state. Imports no family and
nothing of the verify's types."""
from core.packed_rows import PackedText

comptime _WORDS = "mojolearn core verify: "

#: run lane `at` of the unit's table to its outcome (core/verify_run.mojo `_outcome_of`), freeing `made` on every path
comptime VERIFY_ASK_RUN = 1
#: a pool task's lane (core/verify_run.mojo `_pool_outcome`): run here when its kind is GIL_FREE, else left to the serial
#: pass (`deferred`), its unfitted state handed over in `kept`
comptime VERIFY_ASK_POOL = 2
#: the lane itself: the unit answers its packed row (addresses[2]: a PackedText); the front decodes and runs it
comptime VERIFY_ASK_LANE = 3
#: the lane's input bytes (addresses[2]: a List[UInt8]; core/verify_run.mojo `verify_input_bytes`), the front's own
comptime VERIFY_ASK_INPUT = 4
#: a function's packed call layout, row `at` of the unit's function schema table (addresses[2]: a PackedText)
comptime VERIFY_ASK_FUNCTION_LAYOUT = 5
#: a function's packed params, row `at` of the unit's function schema table (addresses[2]: a PackedText)
comptime VERIFY_ASK_FUNCTION_PARAMS = 6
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


def verify_put_packed(aa: Int, na: Int, row: PackedText) raises:
    """A UNIT'S ANSWER: the packed row its table holds for the ask, into the PackedText at addresses[2] (four words:
    no allocation, nothing decoded). Once per ask."""
    MutPointer[PackedText, MutUntrackedOrigin](unsafe_from_address=verify_address(aa, na, 2))[] = row


def verify_no_row(table: StaticString, what: StaticString, at: Int, count: Int) -> Error:
    """The refusal of a row number outside a unit's table, in the verify's words (was each generated table's own)."""
    return Error("ValueError: " + _WORDS + String(what) + " " + String(at) + " is not one of the " + String(count)
        + " of the " + String(table) + " table (run python3 tools/ops/gen_verify_table.py and "
        + "tools/ops/gen_function_schema.py and rebuild)")


def verify_no_ask(table: StaticString, op: Int) -> Error:
    """The refusal of an ask a unit's tables do not answer (the front runs every lane: a unit answers rows only)."""
    return Error("RuntimeError: " + _WORDS + "the " + String(table) + " unit's tables answer a packed row "
        + "(VERIFY_ASK_LANE " + String(VERIFY_ASK_LANE) + ", VERIFY_ASK_FUNCTION_LAYOUT "
        + String(VERIFY_ASK_FUNCTION_LAYOUT) + ", VERIFY_ASK_FUNCTION_PARAMS " + String(VERIFY_ASK_FUNCTION_PARAMS)
        + "); asked " + String(op))
