# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY (lane CORE-VERIFY, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section 7, M-DIGEST and V1):
the verify of the bits of a library, INSIDE the core, served through the C interface (mojolearn_verify_*) and through
it every generated adapter's `verify()`. No Python; nothing under bindings/ imports this file, and Python's
`python -m mojolearn verify` (bindings/mojolearn/_verify*.py, its fixtures, records and ledger) is untouched: this
verify is ADDED beside it (a later lane switches Python's to it once it reproduces it).

THE FRONT AND THE UNITS (sub-lane split-verify, 2026-12-08). This module is the verify's FRONT: the lane index (names,
kinds, where each lane's statements live, its reference), the RUNNER (the pool and the serial pass below, the
repeats, the same-run equality, the selections), and the RESULT the report is read from. It imports no family. Lane
w591 (2026-12-21; AGENTS.md part 5 "Compilation and verification are untangled"): the index and every unit's table
(the lanes of that unit's families and function tables, one PACKED ROW a lane) are DATA files shipped beside the
packaged models and read once per process by core/verify_data.mojo; nothing of them is compiled into any library
(they were core/verify_table.mojo in the front and core/verify_table_<unit>.mojo in every unit, asked through
SPLIT_OP_VERIFY, so one test added rebuilt a unit and the front). The row is DECODED here (`_built`: core/verify_lane_decode.mojo, the
one body that builds a lane; lane w55-fn-verify-tables, 2026-12-13: was 52,000 lines of generated statements compiled
into the units) and the lane is RUN here, in the front, by core/verify_run.mojo (the construction, fit, calls and
digest described below), through the core hubs every C call goes through (lane verify-parts, 2026-12-09: was run
inside the unit, so every unit compiled those hubs, about 1,300 modules). The same rows decode in both builds: the
same lanes, coverage, timing record and digests.

PARTS (lane verify-parts, 2026-12-09): a run may select UNITS (`verify_select`'s `units`: the lanes of those units'
tables, answered from the index alone), so one family's fix re-verifies that unit, and a column runs its units as
separate processes across the host's cores (tools/ops/core_verify_column.sh): a crash or a stuck lane fails its unit
and the others finish.

ONE LANE per served estimator (its conformance case: capi/tests/conformance.d, the schema's tiny fixture, a few
rows) and one per public function with a conformance case whose outputs have a digest (its first succeeding case of
the same file's function records). The lanes, their inputs and their RECORDED REFERENCES are the generated tables
(tools/ops/gen_verify_table.py; references in core/verify_references.json, recorded from a run's report by
`gen_verify_table.py --record`, never from a failing column; the front's index holds them, so a record rebuilds the
front only).

A lane runs on THIS library's column, every step THROUGH THE EXPORTED C FUNCTIONS every adapter calls (lane
w110-verify-c-interface, finished by lane w110f, 2026-12-14; core/verify_c.mojo, whose addresses the C root
publishes; the list of entries and what stays internal: core/verify_run.mojo THROUGH THE C FUNCTIONS). The verify has
ONE path: no lane runs the core's own steps.
  estimator  made by name with its construct values (mojolearn_estimator_new_named) and fitted on its fixture
             (mojolearn_member_fit; the fixture handed to the fit exactly as capi/tests/capi_smoke.c `case_fit_of` /
             `case_fit_call` hand it: the conformance case is the one specification of both), its digest read through
             mojolearn_member_digest (no second hash here), the state freed (mojolearn_member_free)
  function   called with its case's named values and arrays (mojolearn_function_call), every visible output kept, the
             RESULT's digest the one mojolearn_result_digest answers (core/member_digest.mojo `result_digest_hex`),
             the RESULT freed (mojolearn_result_free)
  (lane VERIFY-COVER) a lane may also make other states first and hand them over by handle (a meta-estimator's
             nested estimators, a search's base estimator and splitter, a specification given to the estimator that
             reads it: a GP kernel to GaussianProcessRegressor, a family to GEE, a model and a sampler to MCMC, a
             state-space model to ParticleFilter), each made through mojolearn_estimator_new_with_handles; give a
             search its grid (mojolearn_estimator_grid); fit through a FIT method of another name (ParticleFilter's
             filter) or not at all (a splitter, a copula, a random stream); and digest the outputs of ONE method call
             (a splitter's split, a copula's fit_corr_param, a meta-estimator's predict_proba) instead of the fitted
             state: mojolearn_member_call_named with no output buffers and a RESULT asked, its RESULT's digest through
             mojolearn_result_digest under "<class>.<method>"
  BITS CHANGE (lane w110 / w110f; every column together, the rule reads the lane and the schema only): a generic
             case's lane hands y as its conformance case does (`_case_y`): the generic lanes of a classifier whose
             fit's schema y is not codes, of a non-classifier META whose fit says codes, and of the Y_PAIRS form; a
             lane's fit with keyword arrays whose y has no class count (routed by the core); a get_params read lane
             (the caller's read of each value); their references read DIFFERS / OWED until the release records them
and its digest is compared with the lane's ONE recorded reference: in `identical` mode the same digest is expected on
every column (CPU, Metal, sm_80, sm_89, gfx942), so a lane has one value, never one per vendor. A lane with no
reference reports OWED, never a pass. A fast library refuses the verify whole (fast promises no identical bits).

IT CAN FAIL: VERIFY_FLAG_TAMPER changes the lane's first input word by one unit in its last place (its raw word + 1;
lane design-choices: the first NORMAL float word, so a flush-to-zero device sees it; a labels-only lane one label to
another valid code, core/verify_run.mojo `_tamper_codes`)
and compares the digest with the reference (or, while the reference is OWED, with this run's untampered digest). A
digest that did not move is asked again with another word, moved further inside the input's own range (`_choose_again`,
core/verify_probe.mojo THE CHOICES: an operation that saturates, rounds, sorts or selects can drop one word's one
unit); a verify that no choice of input moves reports MATCHED where DIFFERS is expected
(capi/tests/smoke_verify.h runs it).

THE OLD VERIFY COMMANDS (lane core-verify-commands, 2026-12-07): a run of a SELECTION (`verify_outcomes_selected`,
`verify_select`: lanes by name, by a name prefix, one per family) repeated (a lane whose later run gives another
digest is UNSTABLE), a lane's same-run EQUALITY (VerifyLane.same_as: its digest must be the named lane's), its ORACLE
(2026-12-14: one expectation of the lane's ANSWER, core/verify_run.mojo THE ANSWER: the same fit's outputs against its
case's stated expectations, reported beside the digest outcome; a WRONG answer fails the lane), THE TAMPER'S CALL
(VerifyCall.tamper) and the tamper's BUMP (VerifyLane.bump, a challenge run's units: 1 .. 255). The old commands' flows
over these runs (evidence documents, compare, commitment, challenge, the profiles of the single-family commands,
conformance bundles) are core/verify_documents.mojo, core/verify_profiles.mojo and core/verify_conformance.mojo, served
by core/verify_commands_entry.mojo. A run of every lane with no flag is the run it was: the same split, the same
digests (a bump of 1 is the old one-ULP tamper).

PARALLEL PLAN. The lanes are independent units (each a few kilobytes of state). Every estimator lane whose kind
answers MEMBER_GIL_FREE runs on the host's worker pool (`host_parallelize`: the worker count is the pool's, the host's
cores; the device lock, taken inside the core's member entries, serializes their device work on a GPU column). A lane
of a kind WITHOUT MEMBER_GIL_FREE, every META lane (its construction runs its nested kinds' NEW on the calling
thread), every lane that makes other states first or gives a grid (lane VERIFY-COVER: its nested constructions run
on the calling thread, as a META's do) and every function lane (no function answers MOJOLEARN_GIL_FREE: capi/mojolearn_core.h THREADS) runs after
the split, one after another on the calling thread: those kinds' host registries are process-wide and untraced, so
the header's one process-wide lock is what the verify keeps for them. Inside a pool task a lane's own host splits run
on its thread (core/host_parallel.mojo, the nested rule); a serial lane's run parallel inside as its family does.
(Sub-lane split-verify: a pool task asks the lane's unit with VERIFY_ASK_POOL, the serial pass with VERIFY_ASK_RUN;
the split, the threads and the order are the same.)
Lane w110-verify-c-interface (the lanes call the C entries; core/process_lock.mojo R1: a pool task waits for no lock):
also left to the serial pass are a lane of a MEMBER_STATE_LOCKED kind (its entries take its state lock) and a
resident lane (it runs whole inside its scope). A pool lane's MODEL ROUND TRIP runs after the pool, on this thread,
one lane after another (`_outcomes_of`; core/verify_run.mojo `verify_run_roundtrip`): SERIAL BY NATURE, a load takes
the process lock (one load at a time per process), which this thread holds; each is a save, a load and a second save
of a few kilobytes, while the fits they follow ran on the pool.

THREADS (the C entries): the verify makes, fits and frees its own states and calls functions: an adapter holds its
process-wide lock for the call, as for any call of a kind without MOJOLEARN_GIL_FREE.

Cost: nothing on any other path (no existing call reads this file). A verify run: per lane one ask of its unit (one
direct call in the single library; one acquire load and one indirect call in the split library), one construction,
one fit on a few rows, one digest, one free (or one function call and one digest): the whole verify runs in seconds on
a CPU.
"""
from std.collections import Dict
from std.os import getenv  # lane rt2: MOJOLEARN_VERIFY_TRACE, read once per run (`_outcomes_of`)
from core.verify_types import (
    VerifyLane, VERIFY_ALL, VERIFY_FLAG_TAMPER, VERIFY_KIND_ESTIMATOR, VERIFY_KIND_FUNCTION, VERIFY_OUTCOME_REFUSED,
    VERIFY_OUTCOME_DIFFERS, VERIFY_OUTCOME_UNSTABLE, VERIFY_REPEATS_MAX,
)
# the index (lane w591: DATA read at run time, core/verify_data.mojo; was the generated core/verify_table.mojo):
# names, kinds, each lane's table and number in it, its reference, its family, its rider owner, its quick word, and
# each lane's packed row (was asked of the unit holding its table, SPLIT_OP_VERIFY)
from core.verify_data import (
    verify_table_schema_hash, verify_index_lane_count, verify_index_estimator_lanes, verify_index_names,
    verify_index_text, verify_index_number, verify_lane_table, verify_lane_at, verify_lane_expected, verify_lane_family,
    verify_lane_owner, verify_lane_shared_calls, verify_lane_quick, verify_table_row, verify_tables,
)
# lane verify-parts (2026-12-09): the lane RUN, in the front (the unit builds the lane only)
from core.verify_run import verify_run_lane, verify_run_refused
from core.verify_run import verify_run_roundtrip  # lane w110f: a pool lane's model round trip, after the pool
from core.verify_run import VerifyRiders  # lane w520-v1 (B3): an owner's riders, handed over with it
from core.verify_types import VERIFY_FLAG_ACTIVITY  # lane verify-in-core round 3: the activity record run
from core.verify_types import VERIFY_FLAGS_KNOWN  # audit verify-parts: the one set of known flags
from core.verify_types import VERIFY_FLAG_TAMPER_ANSWER  # 2026-12-14: the answer tamper (a lane's expectation moved)
from core.launch_log import activity_begin, activity_end
from core.runtime_fn_entry import runtime_activity_json
from core.split_verify import VerifyOutcome, VerifyAnswer
# lane w55-fn-verify-tables (2026-12-13): the ask and its words (core/verify_ask.mojo: a unit's table compiles them
# without the verify's types), the packed row a unit answers and the ONE decoder of a lane (generated from the verify's
# record layout: tools/ops/gen_verify_table.py)
from core.verify_ask import VerifyAsk, VERIFY_ASK_RUN, VERIFY_ASK_POOL, VERIFY_ASK_LANE, VERIFY_ASK_INPUT
# lane w872: which input word a tampered run moves (`_choose_again`)
from core.verify_probe import VERIFY_PROBE_STEP, VERIFY_PROBE_WORDS, VERIFY_PROBE_LAST, VERIFY_PROBE_NO_WORD
from core.verify_types import VERIFY_OUTCOME_MATCHED
from core.verify_lane_decode import verify_lane_decode
from core.member_schema_hash import SCHEMA_HASH  # generated; the table's word (split-verify W6)
from core.package_version_read import schema_hash, SCHEMA_HASH_UNKNOWN  # the word read at run time (`verify_ready`)
from core.member_route_rule import MEMBER_ROUTE_MODE
from core.member_dtypes import MEMBER_I64
from core.result_store import ResultArray, result_mint, RESULT_DTYPE_TEXT
from core.host_parallel import host_parallelize

comptime _WORDS = "mojolearn core verify: "


# ---- the lane list (the index's names; no lane is built to answer them)


def _lines(text: String) -> List[String]:
    """The "\\n"-separated values of an index text. Once per entry call (a few thousand bytes)."""
    var out = List[String]()
    if text.byte_length() == 0:
        return out^
    var parts = text.split("\n")
    for k in range(len(parts)):  # small-loop(the table's names, once per entry call)
        out.append(String(parts[k]))
    _ = text.byte_length()  # the slices above read it
    return out^


def verify_lane_count() raises -> Int:
    """The number of lanes this library's verify runs (estimator lanes first, then function lanes); refused in words
    when the package's verify tables cannot be read (core/verify_data.mojo)."""
    return verify_index_lane_count()


def verify_lane_kind(which: Int) raises -> Int:
    """VERIFY_KIND_ESTIMATOR or VERIFY_KIND_FUNCTION of lane `which` (0 .. count - 1), refused in words outside."""
    var count = verify_index_lane_count()
    if which < 0 or which >= count:
        raise Error("ValueError: " + _WORDS + "lane " + String(which) + " is not 0 .. " + String(count - 1))
    return VERIFY_KIND_ESTIMATOR if which < verify_index_estimator_lanes() else VERIFY_KIND_FUNCTION


def verify_lane_name(which: Int) raises -> String:
    """Lane `which`'s name: the estimator's class name or the function's path. THE ONE ACCESSOR every adapter's verify
    reads (mojolearn_verify_name): one index into the names split once per process (core/verify_data.mojo, at the
    load; lane design-choices, decision 10: never split per call)."""
    _ = verify_lane_kind(which)  # the range check, in its words
    return verify_tables()[].names[which].copy()


def verify_lane_names() raises -> List[String]:
    """Every lane's name, in lane order: the table split ONCE at the load (audit-move-b: never per lane). Index it with
    a lane number checked by `verify_lane_kind`. A copy of the process's one split, once per run."""
    return verify_index_names()


def verify_lane_find(name: String) raises -> Int:
    """The lane named `name`, refused in words when there is none."""
    var held = verify_tables()
    ref names = held[].names
    for k in range(len(names)):  # small-loop(the lanes' names, once per lookup)
        if names[k] == name:
            return k
    raise Error("ValueError: " + _WORDS + "no lane named '" + name + "' (mojolearn_verify_count and "
        + "mojolearn_verify_name list the lanes)")


def verify_ready() raises:
    """The refusals every verify run makes first: tables that cannot be read, a table generated from another schema
    than the library's, a schema word read at run time that is not the library's, and a fast library."""
    var table_schema = verify_table_schema_hash()
    if table_schema != SCHEMA_HASH:
        raise Error("RuntimeError: " + _WORDS + "the verify table is of schema "
            + String(table_schema) + " and this library of schema " + String(SCHEMA_HASH)
            + " (the package's verify tables and its libraries are of different builds: reinstall the package)")
    # the word the column forward and the runtime report read at run time
    # (core/package_version_read.mojo THE SCHEMA HASH, READ AT RUN TIME) against the one this library was compiled
    # with: a wrong word (another build's front answered) refuses every verify run, so a lookup that takes another
    # library's word is found by the verify. A program with no front to ask reads SCHEMA_HASH_UNKNOWN in every image,
    # which is no other library's word.
    var word_now = schema_hash()
    if word_now != SCHEMA_HASH and word_now != SCHEMA_HASH_UNKNOWN:
        raise Error("RuntimeError: " + _WORDS + "this library reads schema " + String(word_now)
            + " at run time and was built with schema " + String(SCHEMA_HASH)
            + ": the front beside it is of another build; rebuild them together")
    if MEMBER_ROUTE_MODE == 0:
        # digest_'s own words for a fast model (core/member_digest.mojo `_admit`)
        raise Error("ValueError: " + _WORDS + "verify exists in identical mode only: fast mode promises no identical "
            + "bits, so a fast library has no reference to verify against")


# ---- the ask of one lane (sub-lane split-verify: core/split_verify.mojo THE REQUEST)


def _built(which: Int, at: Int) raises -> VerifyLane:
    """Lane `which` BUILT from the packed row of the table that holds it, number `at` there, decoded HERE by the one
    lane decoder (core/verify_lane_decode.mojo). Lane w591 (2026-12-21): the row is read from the loaded table
    (core/verify_data.mojo `verify_table_row`: four words into the process's copy of the file); was asked of the
    unit holding the table (SPLIT_OP_VERIFY), which compiled it. Once per lane per run: one row and one decode."""
    var row = verify_table_row(verify_lane_table(which), at)
    return verify_lane_decode(row)


def _ask(which: Int, op: Int, tamper: Bool, bump: Int, made: Int, trace: Bool, mut answer: VerifyAnswer,
         extra: Int, tamper_answer: Bool = False) raises:
    """Lane `which` for `op` (VERIFY_ASK_*): built by the table that holds it (`_built`), then RUN HERE, in the front
    (core/verify_run.mojo `verify_run_lane`; lane verify-parts, 2026-12-09: was run inside the unit, which made every
    unit compile the run's hubs), the ask's words from the front's index (the lane's number in its table, its
    reference); the answer written into `answer` and, for LANE and INPUT, into the value at `extra`. A lane its table
    cannot build: `verify_run_refused` (RUN: REFUSED and the made state freed; POOL: left to the serial pass; LANE and
    INPUT: raised). Once per lane per run (or per index question of a document). `tamper_answer`
    (VERIFY_FLAG_TAMPER_ANSWER): the lane's first expectation is moved (VerifyLane.tamper_answer, set here on the lane
    the front decoded: the ask a unit reads is unchanged)."""
    var ask = VerifyAsk(op, which, verify_lane_at(which), tamper, bump, made, trace, verify_lane_expected(which))
    var lane = VerifyLane(String(""), VERIFY_KIND_ESTIMATOR, String(""), False)
    try:
        lane = _built(which, ask.at)
    except error:
        verify_run_refused(error, ask, answer)
        return
    lane.tamper_answer = tamper_answer
    var none = List[Int]()  # (lane w520-v1: a lane asked alone carries no riders)
    _run_built(lane^, ask, answer, extra, tamper_answer, none)


def _ask_riders(which: Int, op: Int, tamper: Bool, bump: Int, made: Int, trace: Bool, mut answer: VerifyAnswer,
                tamper_answer: Bool, riders: List[Int]) raises:
    """`_ask` (RUN or POOL) of owner lane `which` with its RIDERS (lane w520-v1, B3: core/verify_run.mojo THE RIDERS):
    the lanes `riders` (index numbers whose owner in the index, `verify_lane_owner`, is this lane, selected in the
    same run) are built here and
    handed over, so the owner's one fit serves every rider's call; their outcomes come back in `answer.more`, in the
    order of `riders`. With no riders, exactly `_ask`."""
    var ask = VerifyAsk(op, which, verify_lane_at(which), tamper, bump, made, trace, verify_lane_expected(which))
    var lane = VerifyLane(String(""), VERIFY_KIND_ESTIMATOR, String(""), False)
    try:
        lane = _built(which, ask.at)
    except error:
        verify_run_refused(error, ask, answer)
        return
    lane.tamper_answer = tamper_answer
    _run_built(lane^, ask, answer, 0, tamper_answer, riders)


def _run_built(var lane: VerifyLane, ask: VerifyAsk, mut answer: VerifyAnswer, extra: Int, tamper_answer: Bool,
               riders: List[Int]) raises:
    """The built lane run (core/verify_run.mojo `verify_run_lane`) with its riders built from their rows (each its own
    reference and answer tamper); a rider whose row cannot be built is REFUSED in its words, in its place among the
    riders' outcomes, and the others still ride. Once per lane per run."""
    var held = VerifyRiders()
    var unbuilt = List[String]()
    for r in range(len(riders)):  # small-loop(the owner's riders: a few)
        try:
            var rider = _built(riders[r], verify_lane_at(riders[r]))
            rider.expected = verify_lane_expected(riders[r])
            rider.tamper_answer = tamper_answer
            var shared = verify_lane_shared_calls(riders[r])  # (lane w1429: read before the lane is handed over)
            held.lanes.append(rider^)
            held.shared.append(shared)
            unbuilt.append(String(""))
        except error:
            unbuilt.append(String(error))
    verify_run_lane(lane^, ask, answer, extra, held)
    if len(held.lanes) == len(riders) or answer.deferred:
        return
    var merged = List[VerifyOutcome](capacity=len(riders))
    var j = 0
    for r in range(len(riders)):  # small-loop(the owner's riders: a few)
        if unbuilt[r].byte_length() > 0:
            merged.append(VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), verify_lane_expected(riders[r]),
                                        unbuilt[r].copy()))
        elif j < len(answer.more):
            merged.append(answer.more[j].copy())
            j += 1
        else:
            merged.append(VerifyOutcome())
    answer.more = merged^


def verify_lane(which: Int) raises -> VerifyLane:
    """Lane `which` (0 .. the index's lane count - 1) with its inputs and its reference, built fresh (its own lists)
    from its table's row (VERIFY_ASK_LANE; core/verify_data.mojo), its reference from the index. For the documents and the evidence
    tests that read a lane (was core/verify_table.mojo `verify_lane`); a verify run never builds a lane here."""
    _ = verify_lane_kind(which)  # the range check, in its words
    var lane = _built(which, verify_lane_at(which))
    lane.expected = verify_lane_expected(which)
    return lane^


def verify_lane_input(which: Int) raises -> List[UInt8]:
    """Lane `which`'s input bytes (core/verify_run.mojo `verify_input_bytes`, built by the table that holds the lane:
    VERIFY_ASK_INPUT). Once per lane of a check-fixture or a conformance bundle."""
    _ = verify_lane_kind(which)  # the range check, in its words
    var bytes = List[UInt8]()
    var answer = VerifyAnswer()
    _ask(which, VERIFY_ASK_INPUT, False, 1, 0, False, answer, Int(Pointer(to=bytes)))
    return bytes^


def _trace_lane(which: Int, what: StaticString):
    """Lane rt2 (the verify part's segmentation fault, smokes cfcc7709c5 and ab258b816e, right after "verify column":
    inside the parallel run): with MOJOLEARN_VERIFY_TRACE=1 (read ONCE per run, `_outcomes_of`) each lane's phase
    printed and FLUSHED before it runs, so a crash names its lane and its phase (pool construct, pool fit, serial). No
    trace: never called (one Bool test per lane). Never raises. (The pool's phases print in the unit that runs the
    lane: core/verify_run.mojo `_trace_lane`, the same words.)"""
    var name = String("?")
    try:
        name = verify_lane_name(which)
    except:
        pass
    print("mojolearn verify trace:", what, which, name, flush=True)


# ---- the runs


def verify_outcomes(which: Int, flags: Int) raises -> List[VerifyOutcome]:
    """THE VERIFY: lane `which` (VERIFY_ALL: every lane, in lane order), with VERIFY_FLAG_TAMPER or 0; one outcome per
    lane run. Refused whole (in words) for a table of another schema, a fast library, an unknown lane or flag."""
    verify_ready()
    # lane verify-in-core round 3 (sub-lane P3): VERIFY_FLAG_ACTIVITY beside the tamper bit (the old --show-paths)
    # audit verify-parts (2026-12-09): the admission tests the ONE set of known flags (core/verify_types.mojo
    # VERIFY_FLAGS_KNOWN); an unknown bit or a negative word is refused in words
    if flags < 0 or (flags & ~VERIFY_FLAGS_KNOWN) != 0:
        raise Error("ValueError: " + _WORDS + "flags is 0, MOJOLEARN_VERIFY_FLAG_TAMPER or "
            + "MOJOLEARN_VERIFY_FLAG_TAMPER_ANSWER (with " + String(VERIFY_FLAG_ACTIVITY)
            + " for the activity record; the known bits are " + String(VERIFY_FLAGS_KNOWN) + "), got " + String(flags))
    var recorded = (flags & VERIFY_FLAG_ACTIVITY) != 0
    var tamper = (flags & VERIFY_FLAG_TAMPER) != 0
    # THE ANSWER TAMPER (2026-12-14): no input moves, each lane's first expectation does (the lane must read WRONG)
    var tamper_answer = (flags & VERIFY_FLAG_TAMPER_ANSWER) != 0
    if tamper and tamper_answer:
        raise Error("ValueError: " + _WORDS + "MOJOLEARN_VERIFY_FLAG_TAMPER and MOJOLEARN_VERIFY_FLAG_TAMPER_ANSWER "
            + "are two runs (the first moves an input and judges no answer, the second moves an answer and no input), "
            + "got both")
    if recorded:
        var lanes = List[Int]()
        if which == VERIFY_ALL:
            lanes = verify_all_lanes()
        else:
            _ = verify_lane_kind(which)  # the range check, in its words
            lanes.append(which)
        return _outcomes_recorded(lanes, tamper, tamper_answer)
    var out = List[VerifyOutcome]()
    if which != VERIFY_ALL:
        _ = verify_lane_kind(which)  # the range check, in its words
        var answer = VerifyAnswer()
        _ask(which, VERIFY_ASK_RUN, tamper, 1, 0, False, answer, 0, tamper_answer)
        var sames: List[String] = [answer.same_as.copy()]
        var got = VerifyOutcome()
        swap(got, answer.outcome)
        out.append(got^)
        if not tamper:
            var one: List[Int] = [which]
            _same_as_pass(one, sames, out)  # lane core-verify-commands: a lane that names another is judged with it
        else:
            var moved: List[Int] = [which]
            _choose_again(moved, 1, List[String](), out)
        return out^
    var every = verify_all_lanes()
    var ran = _outcomes_of(every, tamper, 1, tamper_answer)
    if tamper:
        _choose_again(every, 1, List[String](), ran)
    return ran^


def _unseen(o: VerifyOutcome, untouched: String) -> Bool:
    """Whether a tampered outcome shows no move of its test's digest: the digest is the untouched run's (`untouched`,
    "" not known: the one it was compared with), or the moved input was refused."""
    if o.outcome == VERIFY_OUTCOME_REFUSED:
        return True
    if o.digest.byte_length() == 0:
        return False  # (not on this column)
    if untouched.byte_length() > 0:
        return o.digest == untouched
    return o.outcome == VERIFY_OUTCOME_MATCHED


def verify_answers_refusal(which: Int) -> Bool:
    """Whether lane `which`'s stated answer is a refusal (VerifyLane.expect_refusal), so its digest is the digest of
    those words and no moved input can move it. One decode of its row; False for a row that cannot be built."""
    try:
        return verify_lane(which).expect_refusal.byte_length() > 0
    except:
        return False


def _choose_again(selected: List[Int], bump: Int, untouched: List[String], mut out: List[VerifyOutcome]) raises:
    """THE TAMPER'S CHOICE OF WORD (lane w872; core/verify_probe.mojo THE CHOICES): `out`, the outcomes of the lanes
    `selected` tampered with choice 0, with each one whose digest did not move (`_unseen`; `untouched`: the untouched
    run's digests, position for position, or empty) replaced by the first later choice that moves it. An operation that
    saturates, rounds, sorts or selects can answer the same bits for the first word moved by one unit; a test that no
    choice moves keeps choice 0's outcome, so an input the answer never reads is still reported as not caught. The
    choices that move a stated value run only for a lane that hands over no array word (every choice before them
    refused for want of one). A lane whose answer is a refusal has the refusal's words for its digest, which no input
    moves: it is not asked again (its answer tamper judges it). Each choice runs the lanes still unseen together
    (`_outcomes_of`, the same parallel split); nothing runs when every digest moved. Tampered runs only."""
    var left = List[Int]()  # positions in `selected`
    for i in range(len(selected)):  # small-loop(the selected lanes, once per tampered run)
        if i < len(untouched) and untouched[i].byte_length() == 0:
            continue  # (its untouched run gave no digest: nothing to compare a moved one with)
        if not _unseen(out[i], untouched[i] if i < len(untouched) else String("")):
            continue
        if not verify_answers_refusal(selected[i]):
            left.append(i)
    var wordless = List[Bool](length=len(selected), fill=False)
    for p in range(len(left)):  # small-loop(the lanes still unseen)
        wordless[left[p]] = _no_word(out[left[p]])
    for choice in range(1, VERIFY_PROBE_LAST + 1):  # driver-loop: over the choices, each a run of the lanes left
        var asked = List[Int]()
        var lanes = List[Int]()
        for p in range(len(left)):  # small-loop(the lanes still unseen)
            if choice <= VERIFY_PROBE_WORDS or wordless[left[p]]:
                asked.append(left[p])
                lanes.append(selected[left[p]])
        if len(asked) == 0:
            return
        var again = _outcomes_of(lanes, True, bump + VERIFY_PROBE_STEP * choice)
        left = List[Int]()
        for p in range(len(asked)):  # small-loop(the lanes this choice ran)
            var i = asked[p]
            if _unseen(again[p], untouched[i] if i < len(untouched) else String("")):
                if choice <= VERIFY_PROBE_WORDS and not _no_word(again[p]):
                    wordless[i] = False  # (a word was moved: its settings are never moved for it)
                left.append(i)
                continue
            var activity = out[i].activity.copy()  # (an activity-record run keeps the record it asked for)
            out[i] = again[p].copy()
            out[i].activity = activity^
            var said = String("tamper: its digest did not move with its first input word moved by ") + String(bump)
            said += " unit(s) in its last place; it moved with choice " + String(choice) + " of core/verify_probe.mojo"
            if out[i].text.byte_length() > 0:
                said += "; " + out[i].text
            out[i].text = said^


def _no_word(o: VerifyOutcome) -> Bool:
    """Whether a tampered lane was refused because it hands over no word to move."""
    return o.outcome == VERIFY_OUTCOME_REFUSED and o.text.find(VERIFY_PROBE_NO_WORD) >= 0


def _outcomes_recorded(selected: List[Int], tamper: Bool, tamper_answer: Bool = False) raises -> List[VerifyOutcome]:
    """lane verify-in-core round 3 (sub-lane P3; the old `verify --show-paths` / `--from`, `_verify_all.paths_sample`,
    `_verify_paths.py`: what each side did per lane): the lanes `selected` run ONE AFTER ANOTHER on the calling thread,
    each between activity_begin and activity_end (core/launch_log.mojo: the record is process-wide, so two lanes at once
    would count into one record: this run is serial BY NATURE of what it measures, and only a run that asks for the
    record pays for it), its outcome keeping the record as JSON (VerifyOutcome.activity). The digests are the plain
    run's (the record only counts). Once per such run."""
    var out = List[VerifyOutcome](capacity=len(selected))
    var sames = List[String](capacity=len(selected))
    for i in range(len(selected)):  # driver-loop: over the selected lanes, serial (module note above)
        var got = VerifyOutcome()
        var same = String("")
        try:
            # merged with sub-lane split-verify: the lane's table (its unit in a split library) builds and runs the
            # lane, as in `_outcomes_of`'s serial pass; the record brackets that one ask
            activity_begin()
            var answer = VerifyAnswer()
            _ask(selected[i], VERIFY_ASK_RUN, tamper, 1, 0, False, answer, 0, tamper_answer)
            swap(same, answer.same_as)
            swap(got, answer.outcome)
            got.activity = runtime_activity_json(activity_end())
        except error:
            try:
                _ = activity_end()  # the record stops with the lane, whatever refused
            except:
                pass
            got = VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), String(""), String(error))
        out.append(got^)
        sames.append(same^)
    if not tamper:
        _same_as_pass(selected, sames, out)
    else:
        _choose_again(selected, 1, List[String](), out)
    return out^


def verify_all_lanes() raises -> List[Int]:
    """Every lane, in lane order (estimator lanes first). One small list per verify run."""
    var count = verify_index_lane_count()
    var all = List[Int](capacity=count)
    for k in range(count):  # small-loop(the lanes, once per run)
        all.append(k)
    return all^


def _outcomes_of(selected: List[Int], tamper: Bool, bump: Int,
                 tamper_answer: Bool = False) raises -> List[VerifyOutcome]:
    """The lanes `selected` (lane indexes, in the order given) run on this column (module note, PARALLEL PLAN): the
    estimator lanes among them on the host's pool first, every lane the pool left on the calling thread after; one
    outcome per selected lane, in `selected`'s order. `bump`: the tamper's units (lane core-verify-commands). Lane
    core-verify-commands: was the body of `verify_outcomes` over every lane; the same split for any selection (the
    pool spans the selected ESTIMATOR lanes only, as it spanned 0 .. the index's estimator lanes). Sub-lane split-verify:
    each lane is asked of its table (`_ask`), which builds and runs it; the split and the order are unchanged.
    THE RIDERS (lane w520-v1, B3; core/verify_run.mojo): a selected rider whose owner is selected too is not run on its
    own: the owner's run takes it (one fit, the rider's call on it) and its outcome is the one that run answered for it
    (`riders_of`, `rides`); a rider selected without its owner runs whole, as the lane it is."""
    var n = len(selected)
    var lane_count = verify_index_lane_count()  # lane w591: the index's words, read once per run
    var estimator_lanes = verify_index_estimator_lanes()
    var out = List[VerifyOutcome](length=n, fill=VerifyOutcome())
    var later = List[Int](length=n, fill=1)
    # an unfitted state a pool task made for a lane it left to the serial pass (0 none; lane AUDIT-VERIFY)
    var made = List[Int](length=n, fill=0)
    # each run lane's VerifyLane.same_as, read from the lane its run built (audit-move-b: `_same_as_pass` built every
    # lane of the run a second time, fixtures included, to read this one word; empty Strings hold no heap)
    var sames = List[String](length=n, fill=String(""))
    # lane w520-v1 (B3): per position, the riders its lane carries in this run (lane indexes) and the outcomes its run
    # answered for them; per rider position, its owner's position (-1: not a rider here) and its place among the riders
    var riders_of = List[List[Int]](length=n, fill=List[Int]())
    var mores = List[List[VerifyOutcome]](length=n, fill=List[VerifyOutcome]())
    var rides = List[Int](length=n, fill=-1)
    var parts = List[Int](length=n, fill=-1)
    var first_at = Dict[Int, Int]()
    for i in range(n):  # small-loop(the selected lanes, once per run)
        if selected[i] not in first_at:
            first_at[selected[i]] = i
    for i in range(n):  # small-loop(the selected lanes, once per run)
        var k = selected[i]
        if k < 0 or k >= lane_count:
            continue
        var owner = verify_lane_owner(k)
        if owner >= 0 and owner in first_at:
            var p = first_at[owner]
            if p != i:
                rides[i] = p
                parts[i] = len(riders_of[p])
                riders_of[p].append(k)
                later[i] = 0  # (filled from its owner's run below)
    # the positions (in `selected`) of the estimator lanes: the pool's units
    var pooled = List[Int](capacity=n)
    for i in range(n):  # small-loop(the selected lanes, once per run)
        if selected[i] >= 0 and selected[i] < estimator_lanes and rides[i] < 0:
            pooled.append(i)
    var out_at = Int(out.unsafe_ptr())
    var later_at = Int(later.unsafe_ptr())
    var made_at = Int(made.unsafe_ptr())
    var pooled_at = Int(pooled.unsafe_ptr())
    var selected_at = Int(selected.unsafe_ptr())
    var sames_at = Int(sames.unsafe_ptr())
    var riders_at = Int(riders_of.unsafe_ptr())
    var mores_at = Int(mores.unsafe_ptr())
    # lane rt2: the run's trace switch, read once per run (module note of `_trace_lane`); no product decision reads it
    var trace = String(getenv("MOJOLEARN_VERIFY_TRACE", "")) == "1"
    if trace:
        print("mojolearn verify trace: pool of", len(pooled), "estimator lanes,", n, "selected", flush=True)

    def task(u: Int) {imm out_at, imm later_at, imm made_at, imm pooled_at, imm selected_at, imm sames_at, imm tamper,
                      imm bump, imm trace, imm tamper_answer, imm riders_at, imm mores_at}:
        var i = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pooled_at)[unsafe_offset=u]
        var k = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=selected_at)[unsafe_offset=i]
        var answer = VerifyAnswer()
        try:
            _ask_riders(k, VERIFY_ASK_POOL, tamper, bump, 0, trace, answer, tamper_answer,
                        MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=riders_at)[unsafe_offset=i])
        except:
            # the lane's table could not be asked: the serial pass asks again and reports it (deferred, nothing made)
            answer = VerifyAnswer()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=made_at)[unsafe_offset=i] = answer.kept
        var same = String("")
        swap(same, answer.same_as)
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=sames_at)[unsafe_offset=i] = same^
        if not answer.deferred:
            var got = VerifyOutcome()
            swap(got, answer.outcome)
            MutPointer[VerifyOutcome, MutUntrackedOrigin](unsafe_from_address=out_at)[unsafe_offset=i] = got^
            var more = List[VerifyOutcome]()
            swap(more, answer.more)
            MutPointer[List[VerifyOutcome], MutUntrackedOrigin](unsafe_from_address=mores_at)[unsafe_offset=i] = more^
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=later_at)[unsafe_offset=i] = 0

    # the estimator lanes only: a function lane is never GIL_FREE (module note)
    host_parallelize(task, len(pooled))
    if trace:
        print("mojolearn verify trace: pool joined", flush=True)
    for i in range(n):  # driver-loop: over the lanes the pool left (kinds without GIL_FREE, METAs, functions)
        if later[i] != 0:
            if trace:
                _trace_lane(selected[i], "serial")
            var answer = VerifyAnswer()
            try:
                # the table builds the lane and runs it; a lane it cannot build is REFUSED in its words and the state
                # made for it freed there (core/verify_run.mojo `verify_serve_refused`)
                _ask_riders(selected[i], VERIFY_ASK_RUN, tamper, bump, made[i], False, answer, tamper_answer,
                            riders_of[i])
                var same = String("")
                swap(same, answer.same_as)
                sames[i] = same^
                var got = VerifyOutcome()
                swap(got, answer.outcome)
                out[i] = got^
                var more = List[VerifyOutcome]()
                swap(more, answer.more)
                mores[i] = more^
            except error:
                # the lane's table could not be asked (no table holds it, or its unit could not be loaded)
                out[i] = VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), String(""), String(error))
        elif made[i] != 0:
            # lane w110-verify-c-interface: a lane the pool RAN kept its fitted state for its MODEL ROUND TRIP, which
            # loads through mojolearn_model_load_as: a load takes the process lock, which this thread holds, so it runs
            # here, after the pool (core/verify_run.mojo `verify_run_roundtrip`: serial by nature; the state freed
            # there on every path). A round trip that fails makes the lane REFUSED in its words; its time joins the
            # lane's
            if trace:
                _trace_lane(selected[i], "round trip")
            var name = String("?")
            try:
                name = verify_lane_name(selected[i])
            except:
                pass  # (the lane ran: its name is in the index; "?" only names a refusal's words)
            var ns = out[i].ns
            var words = verify_run_roundtrip(name, made[i], ns)
            out[i].ns = ns
            if words.byte_length() > 0:
                # (in place: the lane's time and its answer, judged in its fit, stay with its row)
                out[i].outcome = VERIFY_OUTCOME_REFUSED
                out[i].digest = String("")
                out[i].text = words^
    _ = len(later)  # read through later_at by the tasks
    _ = len(made)  # read through made_at by the tasks
    _ = len(pooled)  # read through pooled_at by the tasks
    _ = len(selected)  # read through selected_at by the tasks
    _ = len(sames)  # written through sames_at by the tasks
    _ = len(riders_of)  # read through riders_at by the tasks
    _ = len(mores)  # written through mores_at by the tasks
    # lane w520-v1 (B3): each rider's outcome, the one its owner's run answered for it (in its owner's riders' order)
    for i in range(n):  # small-loop(the selected lanes, once per run)
        if rides[i] < 0:
            continue
        var p = rides[i]
        if parts[i] < len(mores[p]):
            out[i] = mores[p][parts[i]].copy()
        else:
            out[i] = VerifyOutcome(VERIFY_OUTCOME_REFUSED, String(""), verify_lane_expected(selected[i]),
                                   String("RuntimeError: ") + _WORDS + "its owner lane's run answered nothing for "
                                   + "this rider: " + out[p].text)
        out[i].fit_of = selected[p]  # audit w520-v1a: the evidence cell names the owner whose run answered
    if trace:
        print("mojolearn verify trace: serial pass done", flush=True)
    if not tamper:
        # audit-move-b: the same-run equality judges honest runs only. Under a tamper (or a challenge's bump) the
        # pass would turn a lane that failed to see its own moved input (its digest still the reference: MATCHED)
        # into DIFFERS against its tampered partner, which is the tamper test's PASS word: a missed tamper hidden.
        _same_as_pass(selected, sames, out)
    return out^


def _same_as_pass(selected: List[Int], sames: List[String], mut out: List[VerifyOutcome]) raises:
    """Lane core-verify-commands (VerifyLane.same_as): a lane that names another lane must give that lane's digest in
    the same run; a pair that ran to two digests turns the naming lane DIFFERS (its text names the other lane), what
    the references said notwithstanding. A named lane outside the selection is run here for the comparison (its own
    outcome is not reported). `sames[i]`: lane `selected[i]`'s same_as, read by its run (audit-move-b: never a second
    build of every lane). Once per run; a run with no same_as lane reads nothing more (not even the names table)."""
    var names = List[String]()
    var names_read = False
    var lane_count = verify_index_lane_count()  # lane w591: once per run
    for i in range(len(selected)):  # small-loop(the selected lanes, once per run)
        var k = selected[i]
        if k < 0 or k >= lane_count or i >= len(sames):
            continue
        ref other = sames[i]
        if other.byte_length() == 0 or out[i].digest.byte_length() == 0:
            continue
        if not names_read:
            names = verify_index_names()  # once, and only when some lane names another
            names_read = True
        var theirs = String("")
        for j in range(len(selected)):  # small-loop(the selected lanes)
            if selected[j] >= 0 and selected[j] < len(names) and names[selected[j]] == other:
                theirs = out[j].digest.copy()
        if theirs.byte_length() == 0:
            try:
                var ran = VerifyAnswer()
                _ask(verify_lane_find(other), VERIFY_ASK_RUN, False, 1, 0, False, ran, 0)
                theirs = ran.outcome.digest.copy()
            except:
                pass
        # (in place: the lane's own time and its answer stay with its row)
        if theirs.byte_length() == 0:
            out[i].outcome = VERIFY_OUTCOME_REFUSED
            out[i].text = String("RuntimeError: " + _WORDS + "lane '" + other
                + "', whose digest this lane must equal, gave none")
        elif theirs != out[i].digest:
            out[i].outcome = VERIFY_OUTCOME_DIFFERS
            out[i].text = String("its digest differs from lane '" + other + "''s in this run (" + theirs
                + "); they must be equal")


def verify_outcomes_selected(selected: List[Int], flags: Int, repeats: Int, bump: Int = 1) raises -> List[VerifyOutcome]:
    """Lane core-verify-commands: THE VERIFY OF A SELECTION (the old `identity --lanes --repeats`, `verify --lanes
    --repeats`, `--quick`, the profiles of the old single-family commands): the lanes `selected` (indexes; see
    `verify_select`), with VERIFY_FLAG_TAMPER or 0, each run `repeats` times (1 .. VERIFY_REPEATS_MAX): a lane whose
    later run gives another digest than its first reports UNSTABLE (the old "a cell that moves on this box"). The
    repeats are whole runs of the selection (the same parallel split each time). `bump`: the tamper's units (a
    challenge run's, `verify_challenge_bump`; 1 otherwise). Refused as `verify_outcomes` refuses, and for repeats
    outside 1 .. VERIFY_REPEATS_MAX or a lane index outside the table."""
    verify_ready()
    if flags != 0 and flags != VERIFY_FLAG_TAMPER and flags != VERIFY_FLAG_TAMPER_ANSWER:
        raise Error("ValueError: " + _WORDS + "flags is 0, MOJOLEARN_VERIFY_FLAG_TAMPER or "
            + "MOJOLEARN_VERIFY_FLAG_TAMPER_ANSWER, got " + String(flags))
    if repeats < 1 or repeats > VERIFY_REPEATS_MAX:
        raise Error("ValueError: " + _WORDS + "repeats is 1 .. " + String(VERIFY_REPEATS_MAX) + ", got "
            + String(repeats))
    if bump < 1 or bump > 255:
        raise Error("ValueError: " + _WORDS + "the tamper's bump is 1 .. 255, got " + String(bump))
    for i in range(len(selected)):  # small-loop(the selected lanes: the range check, in its words)
        _ = verify_lane_kind(selected[i])
    var tamper = flags == VERIFY_FLAG_TAMPER
    var tamper_answer = flags == VERIFY_FLAG_TAMPER_ANSWER
    var out = _outcomes_of(selected, tamper, bump, tamper_answer)
    if tamper:
        _choose_again(selected, bump, List[String](), out)
    for _ in range(1, repeats):  # driver-loop: over the repeats (a few whole runs)
        var again = _outcomes_of(selected, tamper, bump, tamper_answer)
        if tamper:
            _choose_again(selected, bump, List[String](), again)
        for i in range(len(out)):  # small-loop(the selected lanes)
            if (out[i].outcome != VERIFY_OUTCOME_UNSTABLE and out[i].digest.byte_length() > 0
                    and again[i].digest != out[i].digest):
                var said = String("a later run on this column gave ")
                if again[i].digest.byte_length() > 0:
                    said += again[i].digest
                else:
                    said += String("no digest (") + again[i].text + ")"
                # (in place: the first run's time and answer stay with its row)
                out[i].outcome = VERIFY_OUTCOME_UNSTABLE
                out[i].text = said^
    return out^


def verify_outcomes_tampered(selected: List[Int], bump: Int, untouched: List[String]) raises -> List[VerifyOutcome]:
    """Lane w872: `verify_outcomes_selected` with VERIFY_FLAG_TAMPER, for a caller that holds the untouched run's
    digests (`untouched`, position for position; "" a lane that gave none): each lane's moved digest is compared with
    THIS library's own, never with a recorded reference that may be stale, so a word that reached no digest is chosen
    again whatever the reference says. Refused as `verify_outcomes_selected` refuses."""
    if len(untouched) != len(selected):
        raise Error("ValueError: " + _WORDS + "a tampered run takes one untouched digest for each lane, got "
            + String(len(untouched)) + " for " + String(len(selected)))
    verify_ready()
    if bump < 1 or bump > 255:
        raise Error("ValueError: " + _WORDS + "the tamper's bump is 1 .. 255, got " + String(bump))
    for i in range(len(selected)):  # small-loop(the selected lanes: the range check, in its words)
        _ = verify_lane_kind(selected[i])
    var out = _outcomes_of(selected, True, bump)
    _choose_again(selected, bump, untouched, out)
    return out^


def verify_unit_names() raises -> List[String]:
    """The verify's units (its tables), in table order: the units of the split library that hold families or function
    tables (the index's "tables"; tools/ops/capi_units.json). Once per selection."""
    return _lines(verify_index_text("tables"))


def _unit_tables(units: List[String]) raises -> List[Bool]:
    """Per table: whether `units` names its unit; a name that is no unit of the library refused in words, naming the
    units (lane verify-parts). A library unit with no verify table (a stack unit: nnrt, nnseq, nnkern, nntrain, linalg,
    prep, nbr; no family and no function table, so no lane) selects no lane (lane w60-verify-units, 2026-12-13: box
    job cpc1-0003, the C smoke and the Lean adapter pass the job's rebuilt library units, stack units included, and
    were refused "no unit named 'linalg'"). Once per selection."""
    var known = verify_unit_names()
    var library = _lines(verify_index_text("library"))
    var wanted = List[Bool](length=len(known), fill=False)
    for i in range(len(units)):  # small-loop(the units asked for)
        var found = False
        for t in range(len(known)):  # small-loop(the verify's units, about 21)
            if known[t] == units[i]:
                wanted[t] = True
                found = True
        if not found:
            for t in range(len(library)):  # small-loop(the library's units, about 25)
                if library[t] == units[i]:
                    found = True  # a unit with no table: no lane of it
        if not found:
            var listing = String("")
            for t in range(len(library)):  # small-loop(the library's units, for the refusal's words)
                listing += (", " if t > 0 else "") + library[t]
            raise Error("ValueError: " + _WORDS + "no unit named '" + units[i] + "' (the units: " + listing + ")")
    return wanted^


def verify_select(names: List[String], prefix: String, quick: Bool, units: List[String]) raises -> List[Int]:
    """Lane core-verify-commands: the lanes of a selection, in lane order. `names` (the old `--lanes`): those lanes,
    each refused in words when the table has none of that name; else `prefix` (a profile of the old single-family
    commands: "graph.", "distributed.", "partitioned."): every lane whose name starts with it (none: refused in
    words); else every lane. `quick` (the old `--quick`: "one lane per family"): of those, the first lane of each
    estimator family (its schema family) and of each function module (the path before its first '.'), and every lane
    the index marks quick (lane w526: `verify_lane_quick`, MNIST-12 as the packaged models' one). Once per run.
    (Sub-lane split-verify: an estimator lane's family is the front's index word, written by the generator from the
    family of the schema estimator the lane makes; was read from the schema after building the lane.)
    `units` (lane verify-parts, 2026-12-09: `--units`): of those, the lanes whose table is one of these units'
    (answered from the index alone: no lane is built, no unit is asked); an unknown unit is refused in words, and lanes
    or a profile none of whose lanes is in those units are refused in words (units alone may hold no lane: none run)."""
    var all = verify_index_names()
    var estimator_lanes = verify_index_estimator_lanes()  # lane w591: once per selection
    var picked = List[Int]()
    if len(names) > 0:
        for i in range(len(names)):  # small-loop(the names asked for): each refused in words when unknown
            # against the table split above (audit-move-b: `verify_lane_find` split the whole table per name)
            var known = False
            for k in range(len(all)):  # small-loop(the lanes' names)
                if all[k] == names[i]:
                    known = True
                    break
            if not known:
                _ = verify_lane_find(names[i])  # its refusal, in its words
        for k in range(len(all)):  # small-loop(the lanes' names, once per run): the asked ones, in lane order
            for i in range(len(names)):  # small-loop(the names asked for)
                if all[k] == names[i]:
                    picked.append(k)
                    break
    elif prefix.byte_length() > 0:
        for k in range(len(all)):  # small-loop(the lanes' names, once per run)
            if all[k].startswith(prefix):
                picked.append(k)
        if len(picked) == 0:
            raise Error("ValueError: " + _WORDS + "no lane's name starts with '" + prefix + "'")
    else:
        picked = verify_all_lanes()
    if len(units) > 0:
        # lane verify-parts: the lanes of the units asked for, from the index's table word (no lane built)
        var wanted = _unit_tables(units)
        var kept = List[Int](capacity=len(picked))
        for i in range(len(picked)):  # small-loop(the selected lanes, once per run)
            var t = verify_lane_table(picked[i])
            if t >= 0 and t < len(wanted) and wanted[t]:
                kept.append(picked[i])
        if len(kept) == 0 and (len(names) > 0 or prefix.byte_length() > 0):
            raise Error("ValueError: " + _WORDS + "no lane of the selection is in the units asked for")
        # (units alone: a unit whose table holds no lane today, recipe or evidence, runs no lane: nothing to judge)
        picked = kept^
    if not quick:
        return picked^
    var seen = List[String]()
    var out = List[Int]()
    for i in range(len(picked)):  # small-loop(the selected lanes)
        var k = picked[i]
        var word = String("")
        if k < estimator_lanes:
            word = String("estimator family ") + String(verify_lane_family(k))
        else:
            var path = all[k] if k < len(all) else String("")
            var dot = path.find(".")
            word = String("function module ") + (String(path[byte=0:dot]) if dot > 0 else path)
        var known = False
        for j in range(len(seen)):  # small-loop(the families seen so far)
            if seen[j] == word:
                known = True
                break
        if not known:
            seen.append(word^)
            out.append(k)
        elif verify_lane_quick(k):
            # lane w526 (2026-12-21): a lane marked quick (the index's VERIFY_LANE_QUICK: MNIST-12, the packaged
            # models' one quick test) runs too, in its place in lane order; one index read a selected lane
            out.append(k)
    return out^


# ---- the report as a RESULT (read by mojolearn_result_get / _shape / _count / _name: no new reader)


def _text_field(var name: String, values: List[String]) -> ResultArray:
    """A TEXT field of `values` (each NUL-ended, back to back; core/result_store.mojo RESULT_DTYPE_TEXT)."""
    var data = List[UInt8]()
    for i in range(len(values)):  # small-loop(the report's rows: one value a lane)
        var raw = values[i].as_bytes()
        for b in range(len(raw)):  # small-loop(one value's bytes)
            data.append(raw[b])
        data.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 1, len(values), 0, data^)


def _int_field(var name: String, values: List[Int]) -> ResultArray:
    """An int64 vector field."""
    var data = List[UInt8](length=8 * len(values), fill=UInt8(0))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(the report's rows)
        words[unsafe_offset=i] = Int64(values[i])
    return ResultArray(name^, MEMBER_I64, 1, len(values), 0, data^)


def verify_run_report(which: Int, flags: Int) raises -> Int:
    """`verify_outcomes` kept as a RESULT handle (core/result_store.mojo), one row per lane run, its fields:
      lane      TEXT   the lane's name (an estimator's class name, a function's path)
      kind      int64  VERIFY_KIND_*
      outcome   int64  VERIFY_OUTCOME_*
      digest    TEXT   the digest the lane got ("" none)
      expected  TEXT   the recorded reference ("" OWED; under a tamper with no reference, this run's untampered one)
      text      TEXT   the refusal's or the note's words ("" none)
      ns        int64  the lane's wall time in nanoseconds (lane fixtures-fast round 2; 0: it did not run)
      answer    int64  VERIFY_ANSWER_* (2026-12-14): the same fit's outputs against the expectations the lane's case
                       states: NONE (it states none: digest only), CORRECT, WRONG (a FAIL, whatever the digest
                       outcome), UNJUDGED (not judged by this run: a tamper, a refusal before the outputs, not on
                       this column)
      answer_text TEXT the first expectation that does not hold, in words ("" none)"""
    var outcomes = verify_outcomes(which, flags)
    var ran = List[Int]()
    if which != VERIFY_ALL:
        ran.append(which)
    else:
        ran = verify_all_lanes()
    return verify_report_of(ran, outcomes)


def verify_run_report_selected(selected: List[Int], flags: Int, repeats: Int, bump: Int = 1) raises -> Int:
    """Lane core-verify-commands: `verify_outcomes_selected` kept as a RESULT handle, the fields of
    `verify_run_report` (one row per selected lane, in `selected`'s order)."""
    var outcomes = verify_outcomes_selected(selected, flags, repeats, bump)
    return verify_report_of(selected, outcomes)


def verify_report_of(ran: List[Int], outcomes: List[VerifyOutcome]) raises -> Int:
    """The RESULT of a run (`verify_run_report`'s fields): row k is lane `ran[k]`'s outcome `outcomes[k]`."""
    var lanes = List[String]()
    var kinds = List[Int]()
    var codes = List[Int]()
    var digests = List[String]()
    var expected = List[String]()
    var texts = List[String]()
    var times = List[Int]()
    var activities = List[String]()  # lane verify-in-core round 3: each lane's activity record ("" none)
    var answers = List[Int]()  # 2026-12-14: each lane's VERIFY_ANSWER_* and its words
    var answer_texts = List[String]()
    var recorded = False
    var names = verify_index_names()
    for k in range(len(outcomes)):  # small-loop(the report's rows: one a lane)
        activities.append(outcomes[k].activity.copy())
        if outcomes[k].activity.byte_length() > 0:
            recorded = True
        var lane = ran[k] if k < len(ran) else -1
        lanes.append(names[lane].copy() if lane >= 0 and lane < len(names) else String(""))
        kinds.append(verify_lane_kind(lane))
        codes.append(outcomes[k].outcome)
        digests.append(outcomes[k].digest.copy())
        expected.append(outcomes[k].expected.copy())
        texts.append(outcomes[k].text.copy())
        times.append(outcomes[k].ns)
        answers.append(outcomes[k].answer)
        answer_texts.append(outcomes[k].answer_text.copy())
    var fields = List[ResultArray]()
    fields.append(_text_field(String("lane"), lanes))
    fields.append(_int_field(String("kind"), kinds))
    fields.append(_int_field(String("outcome"), codes))
    fields.append(_text_field(String("digest"), digests))
    fields.append(_text_field(String("expected"), expected))
    fields.append(_text_field(String("text"), texts))
    # lane fixtures-fast round 2: each lane's wall time (VerifyOutcome.ns); a reader by name sees the six fields above
    # unchanged, and the report's digest is never a reference (core/verify_references.json holds lane digests only)
    fields.append(_int_field(String("ns"), times))
    # 2026-12-14: THE ANSWER beside the digest outcome (a reader by name sees every field above unchanged)
    fields.append(_int_field(String("answer"), answers))
    fields.append(_text_field(String("answer_text"), answer_texts))
    if recorded:
        # lane verify-in-core round 3 (sub-lane P3): the run's per-lane activity records (VERIFY_FLAG_ACTIVITY only; a
        # plain run's report has the seven fields above, unchanged)
        fields.append(_text_field(String("activity"), activities))
    return result_mint(-1, fields^)


def verify_coverage_report() raises -> Int:
    """THE COVERAGE LISTING as a RESULT: one row per estimator and per function of the library's manifest, so missing
    coverage is visible and counted. Fields:
      name       TEXT   the estimator's class name or the function's path
      kind       int64  VERIFY_KIND_*
      lane       int64  1: the verify has a lane for it
      fixture    int64  1: it has a conformance fixture (an estimator) or a succeeding conformance case (a function)
      digest     int64  1: a digest of its fit or its outputs is defined (a served estimator; a function with outputs)
      reference  int64  1: a reference is recorded for its lane
      why        TEXT   why it has no lane ("" when it has one)
      lanes      int64  how many verify lanes are this row's (its name, or a dotted name under it)
      unlisted   int64  one value: the verify lanes named after no row; sum(lanes) + unlisted = mojolearn_verify_count
      covered    int64  how many verify lanes EXECUTE it: its own, and every lane whose makes, calls, named
                        constructors or answered states reach it (a lane expecting a refusal never counts); 0 only for
                        a name tools/ops/verify_coverage_exempt.tsv lists with its reason
      covered_by TEXT   those lanes' names, joined by ", " ("" none)
    Read from the generated table (tools/ops/gen_verify_table.py writes each row and its reason)."""
    var names = _lines(verify_index_text("coverage_names"))
    var whys = _lines(verify_index_text("coverage_why"))
    var flags_text = verify_index_text("coverage_flags")
    var flags = flags_text.as_bytes()  # (named again below: the bytes view reads `flags_text`)
    var n = verify_index_number("coverage_count")
    var lane_count = verify_index_lane_count()
    var estimator_lanes = verify_index_estimator_lanes()
    if len(names) != n or len(whys) != n or len(flags) != 5 * n:
        raise Error("RuntimeError: " + _WORDS + "the coverage table is not " + String(n)
            + " rows (an internal error: the tables of this build disagree; please report it)")
    var kinds = List[Int]()
    var has_lane = List[Int]()
    var has_fixture = List[Int]()
    var has_digest = List[Int]()
    var has_reference = List[Int]()
    for k in range(n):  # small-loop(the manifest's estimators and functions, once per listing)
        kinds.append(Int(flags[5 * k]) - 48)
        has_lane.append(Int(flags[5 * k + 1]) - 48)
        has_fixture.append(Int(flags[5 * k + 2]) - 48)
        has_digest.append(Int(flags[5 * k + 3]) - 48)
        has_reference.append(Int(flags[5 * k + 4]) - 48)
    _ = flags_text.byte_length()  # the bytes view above reads it
    for k in range(n):  # small-loop(the listing's rows): "-" marks a row with a lane (no reason)
        if whys[k] == "-":
            whys[k] = String("")
    # (rt-classical) THE LANES OF EACH ROW, counted from the verify's own lane table, so the listing and
    # mojolearn_verify_count agree BY CONSTRUCTION: every lane is given to exactly one row of its kind (its name, else
    # its longest dotted prefix: "GridSearchCV.meta_base_nested" to GridSearchCV), or counted "unlisted" (a lane named
    # after no estimator or function: the verify-graph lanes); sum(lanes) + unlisted == the lane count. The old check
    # summed the 0 / 1 "lane" flags (806) against the lanes (856), which an estimator with two lanes always broke.
    # Once per listing: one dict of the rows, one lookup per lane and per dotted prefix
    var row_of = Dict[String, Int]()
    for k in range(n):  # small-loop(the listing's rows, once per listing)
        row_of[String(kinds[k]) + ":" + names[k]] = k
    var lanes = List[Int](length=n, fill=0)
    var unlisted = 0
    var lane_names = verify_lane_names()
    for lane in range(lane_count):  # small-loop(the verify's lanes, once per listing)
        var kind_word = String(VERIFY_KIND_ESTIMATOR if lane < estimator_lanes else VERIFY_KIND_FUNCTION) + ":"
        var name = lane_names[lane].copy()
        var found = -1
        while True:  # small-loop(the dotted prefixes of one lane name)
            found = row_of.get(kind_word + name, -1)
            if found >= 0:
                break
            var dot = name.rfind(".")
            if dot <= 0:
                break
            var shorter = String(name[byte=:dot])
            name = shorter^
        if found >= 0:
            lanes[found] += 1
        else:
            unlisted += 1
    # lane verify-cover2 (2026-12-10): THE LANES THAT EXECUTE EACH ROW, from the generated VERIFY_COVERAGE_BY (each
    # lane's source read by tools/ops/gen_verify_table.py: its own name, its makes, calls, named constructors and the
    # states they answer; a lane expecting a refusal never counts). Once per listing: one split of the table, the lane
    # names split once above
    var by = _lines(verify_index_text("coverage_by"))
    if len(by) != n:
        raise Error("RuntimeError: " + _WORDS + "the coverage table's executing lanes are not " + String(n)
            + " rows (an internal error: the tables of this build disagree; please report it)")
    var covered = List[Int](length=n, fill=0)
    var covered_by = List[String]()
    for k in range(n):  # small-loop(the listing's rows, once per listing)
        var text = String("")
        if by[k] != "-":
            var row = String(by[k])
            var parts = row.split(",")
            for p in range(len(parts)):  # small-loop(the lanes that execute one row)
                var which = atol(String(parts[p]))
                if which < 0 or which >= lane_count:
                    raise Error("RuntimeError: " + _WORDS + "the coverage row " + names[k] + " names lane "
                        + String(which) + " of " + String(lane_count) + " (an internal error: the tables of this build disagree; please report it)")
                if p > 0:
                    text += ", "
                text += lane_names[which]
            covered[k] = len(parts)
            _ = row.byte_length()  # the slices above read it
        covered_by.append(text^)
    var unlisted_field = List[Int](length=1, fill=unlisted)
    var fields = List[ResultArray]()
    fields.append(_text_field(String("name"), names))
    fields.append(_int_field(String("kind"), kinds))
    fields.append(_int_field(String("lane"), has_lane))
    fields.append(_int_field(String("lanes"), lanes))
    fields.append(_int_field(String("unlisted"), unlisted_field))
    fields.append(_int_field(String("fixture"), has_fixture))
    fields.append(_int_field(String("digest"), has_digest))
    fields.append(_int_field(String("reference"), has_reference))
    fields.append(_text_field(String("why"), whys))
    fields.append(_int_field(String("covered"), covered))  # lane verify-cover2
    fields.append(_text_field(String("covered_by"), covered_by))
    return result_mint(-1, fields^)
