# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY, SPLIT BY UNIT (sub-lane split-verify, round 3 of lane split-build, 2026-12-08): what the verify's
FRONT (core/core_verify.mojo: the lane index, the runner, the comparison with the reference, the report) and the UNIT
that runs a lane (core/verify_run.mojo: the lane's construction, fit, calls and digest, the same statements as before)
hand each other, in either build.

WHERE A LANE RUNS. tools/ops/gen_verify_table.py writes ONE TABLE PER UNIT (core/verify_table_<unit>.mojo: the lanes of
that unit's families and function tables, tools/ops/capi_units.json) and the FRONT'S INDEX (core/verify_table.mojo: per
lane its name, its table and its number in it, its reference, its estimator family; the coverage listing). The front
asks lane `which` of the table that holds it through core/verify_lanes.mojo `verify_lanes_answer`:
  single library  core/verify_lanes.mojo calls the table's `verify_<unit>_answer` directly (one call, no entry);
  split library   capi/split/front/core/verify_lanes.mojo (staged over it) calls the unit's entry with SPLIT_OP_VERIFY
                  (core/split_unit.mojo), and the unit's root answers with the same `verify_<unit>_answer`.
Either way the lane is built from the same generated statements and run by the same core/verify_run.mojo code, so the
verify, its coverage, its timing record and its bits are the same in both builds. Lane verify-parts (2026-12-09): a
unit answers VERIFY_ASK_LANE only (`verify_serve` below: the built lane); the FRONT runs it (core/verify_run.mojo
`verify_run_lane`, compiled into the front), so a unit's verify compiles its table, this module and the verify's types,
not the run's hubs. A lane whose estimator makes nested
states of other families (a META, a search) makes them through the member route, which in a split build asks their own
units: any unit can run any lane; the table only decides which unit compiles the lane's statements.

THE REQUEST (SPLIT_OP_VERIFY, and the single library's direct call: the same words). addresses:
  [0] a VerifyAsk   (in)   the operation, the lane (`which` in the whole table, `at` in its unit's table), the tamper,
                           its bump, an earlier made state, the trace switch and the lane's reference (the front's index
                           holds the references: recording them rebuilds the front, never a unit)
  [1] a VerifyAnswer (out) the outcome, the lane's same_as, and for the pool's ask whether it left the lane to the serial
                           pass and the unfitted state it handed over
  [2] an extra value (out) VERIFY_ASK_LANE: a VerifyLane the unit sets to the lane; VERIFY_ASK_INPUT: a List[UInt8] the
                           unit sets to the lane's input bytes; 0 for the others
ints and floats: none. Both sides compile this module from the same source, so the two structs have one layout (a unit
of another build is refused at HELLO and by the slots' layout words, core/split_unit.mojo).

COST. One ask per lane per verify run (a run, a pool task, an index question of a document): in the single library one
direct call, in the split library one acquire load and one indirect call through the unit's entry. Nothing on any
other path reads this module.

Imports no family (only the verify's types)."""
from core.verify_types import VERIFY_OUTCOME_REFUSED, VerifyLane

comptime _WORDS = "mojolearn core verify: "

#: run lane `at` of the unit's table to its outcome (core/verify_run.mojo `_outcome_of`), freeing `made` on every path
comptime VERIFY_ASK_RUN = 1
#: a pool task's lane (core/verify_run.mojo `_pool_outcome`): run here when its kind is GIL_FREE, else left to the serial
#: pass (`deferred`), its unfitted state handed over in `kept`
comptime VERIFY_ASK_POOL = 2
#: the lane itself (addresses[2]: a VerifyLane), its reference set by the front from its index
comptime VERIFY_ASK_LANE = 3
#: the lane's input bytes (addresses[2]: a List[UInt8]; core/verify_run.mojo `verify_input_bytes`)
comptime VERIFY_ASK_INPUT = 4
#: the request's address words
comptime VERIFY_ASK_ADDRESSES = 3

# THE VERIFY'S SEAMS (SPLIT_OP_SEAM, ids of sub-lane split-verify's range 350-399; core/seam_verify_evidence.mojo, its
# split form in capi/split/front/core/; answered by the evidence unit's root). The loopback peer's port word is lane
# split-seams-a's (core/seam_cross_vendor.mojo, id 20).
#: the multi-GPU evidence test's in-process run (core/multi_gpu_evidence.mojo `multi_gpu_evidence`): addresses
#: [out_path String, answer Bool], ints [seam, max_devices, processes, parts]; once per command
comptime SEAM_VERIFY_MULTI_GPU = 350
#: one role of its OS-process form (`multi_gpu_evidence_role`): addresses [out_path String, mode String, answer Bool],
#: ints [seam]; once per command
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

    def __init__(out self):
        self.outcome = VERIFY_OUTCOME_REFUSED
        self.digest = String("")
        self.expected = String("")
        self.text = String("RuntimeError: " + _WORDS + "the lane did not run")
        self.ns = 0
        self.activity = String("")

    def __init__(out self, outcome: Int, var digest: String, var expected: String, var text: String):
        self.outcome = outcome
        self.digest = digest^
        self.expected = expected^
        self.text = text^
        self.ns = 0
        self.activity = String("")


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


struct VerifyAnswer(Movable, Defaultable):
    """The unit's answer (module note, THE REQUEST): the lane's outcome, its VerifyLane.same_as (read from the lane the
    unit built: the front's same-run pass reads it from here, never builds a lane), and for VERIFY_ASK_POOL whether the
    lane was left to the serial pass (`deferred`) and the unfitted state handed over (`kept`, 0 none)."""
    var outcome: VerifyOutcome
    var same_as: String
    var deferred: Bool
    var kept: Int

    def __init__(out self):
        self.outcome = VerifyOutcome()
        self.same_as = String("")
        self.deferred = True
        self.kept = 0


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


def verify_answer_at(aa: Int, na: Int) raises -> MutPointer[VerifyAnswer, MutUntrackedOrigin]:
    """The request's VerifyAnswer (addresses[1])."""
    return MutPointer[VerifyAnswer, MutUntrackedOrigin](unsafe_from_address=verify_address(aa, na, 1))


def verify_serve(var lane: VerifyLane, aa: Int, na: Int) raises:
    """A UNIT'S ANSWER (lane verify-parts, 2026-12-09): the lane its table built for the front's VERIFY_ASK_LANE, into
    the VerifyLane at addresses[2]; the front runs it (core/verify_run.mojo `verify_run_lane`). A unit answers no other
    ask: the lane's construction, fit, archive and digest run in the front, through the same core hubs as a C call, so
    a unit's verify compiles its table and this module only (core/verify_table_<unit>.mojo imports nothing else of the
    verify). Once per lane per verify run."""
    var op = verify_ask_at(aa, na)[].op
    if op != VERIFY_ASK_LANE:
        raise Error("RuntimeError: " + _WORDS + "a unit's verify table answers VERIFY_ASK_LANE (" + String(VERIFY_ASK_LANE)
            + ") only, the front runs the lane; asked " + String(op))
    MutPointer[VerifyLane, MutUntrackedOrigin](unsafe_from_address=verify_address(aa, na, 2))[] = lane^


def verify_serve_refused(error: Error, aa: Int, na: Int) raises:
    """A unit's answer when its table could not build the lane: the refusal raised to the front, in its words (the
    front reports a RUN lane REFUSED and leaves a POOL lane to the serial pass: core/verify_run.mojo
    `verify_run_refused`)."""
    _ = verify_ask_at(aa, na)  # the request's shape, checked
    raise Error(String(error))
