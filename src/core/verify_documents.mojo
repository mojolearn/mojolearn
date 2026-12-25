# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EVIDENCE DOCUMENT OF THE CORE VERIFY AND ITS FLOWS (lane core-verify-commands, 2026-12-07; Andrew: "everything
behind the C interface"): the parts of the old package's `python -m mojolearn verify`, `identity`, `env`,
`check-fixture` and `install-reference` (bindings/mojolearn/__main__.py, _verify.py, _verify_all.py, _verify_ledger.py,
_verify_reference.py, _identity.py) that were not in core (docs/plans/NOT_IN_CORE_2026-12-07.md rows 40, 41, 50, 52),
as core bodies every adapter reaches through the generic C function call (core/verify_commands_entry.mojo, table
mojolearn.verify_commands.v1). Python-free; no call into any language.

ONE MECHANISM: every run here is the core verify (core/core_verify.mojo `verify_outcomes_selected`: the lanes of
core/verify_table.mojo, their recorded references, the tamper): this file selects lanes, writes THE EVIDENCE DOCUMENT
(format mojolearn.core-verify-evidence.v1: provenance, the contract sentence, the selection, one cell per lane with its
outcome, digest and reference, the counts, the verdict and the exit code) and runs the flows over documents:

  verify_lanes        the run (the old --lanes, --quick, --repeats, --smoke, --tamper, a profile prefix, --json-out)
  verify_tamper_test  the old --tamper-test: each lane run untouched and tampered; passes only if the first MATCHES
                      (or, with no reference, gives its digest) and the second DIFFERS, its word chosen until it does
                      (core/verify_probe.mojo)
  verify_cross_check  the old --cross-check: on a GPU column, the same lanes asked of the CPU column's library (its
                      C ABI) and compared lane by lane; on the CPU column it says so (exit 4)
  verify_compare      the old --compare A B (+ --commitment-a/b, --challenge-commitment-a/b): cell by cell, AGREE,
                      DIFFER or INCOMPARABLE (a cell in one document only), the two provenance blocks side by side,
                      whether the machines differ, each published commitment checked against its document
  verify_commitment   the old --commitment DOC: a random nonce written into DOC, the 64-digit commitment over its
                      cells, provenance, contract and verdict printed and written beside it (DOC.commitment)
  verify_challenge    the old --challenge DOC --challenge-from C_A C_B: the challenge is the two commitments hashed in
                      sorted order; DOC's lanes run again TAMPERED BY A BUMP DERIVED FROM IT (VerifyLane.bump, 1 .. 255
                      units: a fixture neither party chose), the answers appended to DOC and a second commitment printed
  verify_report       the old --report (the identity ledger): the references this library carries, the lanes they
                      back, the lanes OWED, the table's schema and the rule they were recorded by; runs nothing
  verify_env          the old `env`: this library's version, mode (and how it is established), column, vendor, schema
  verify_check_fixture the old `check-fixture`: every lane's input bytes rebuilt from the table and hashed (one
                      SHA-256 per lane and one over all); with another install's answer, compared
  verify_install_reference the old `install-reference`: a produced (CPU column) and a confirming document, refused for
                      anything dishonest (another schema, version or mode, a GPU column first, a divergent pair, a
                      failing lane), written as the record file `tools/ops/gen_verify_table.py --record` reads
  verify_show_paths   the old --show-paths [LANE] / --from DOC (lane fault-arms, 2026-12-09): each lane's activity
                      record (launches, bytes, host tasks), saved in the document's cells and read back from one
  verify_identity     the old `identity`: the selected lanes run `repeats` times (UNSTABLE when a lane moves), the
                      local column kept (`keep`), --check resolving the table and its references and running nothing

Exit codes are the old ones: 0 verified, 1 mismatch, 2 usage, 3 refused (fast library), 4 cannot run, 5 no reference.
The old Python commands are protected and stay as they are (AGENTS.md "The verify command is protected"): the wheel's
package does not load this library; their own Python-harness parts (the identity_break columns, the reference table of
cells, the cell worker processes) are the old package's and stay there.

CARE: verification tools, once per call; the lanes run as the core verify runs them. Nothing here is in a loop of the
product.
"""
from std.ffi import OwnedDLHandle
from std.os import getenv
from std.os.path import exists
from std.sys.info import CompilationTarget
from core.seed_none import os_entropy_bytes
from core.core_verify import (
    verify_select, verify_outcomes_selected, verify_lane_find, verify_lane_name, verify_lane_names, verify_lane_kind,
    verify_lane_count,
    verify_ready, verify_all_lanes,
)
# sub-lane split-verify: the lane's input bytes are built by the table that holds the lane (`lane_input_bytes`), its
# reference read from the front's index; the outcome is core/split_verify.mojo's (moved from core/core_verify.mojo)
from core.core_verify import verify_lane_input
# lane w872: a tampered run against this run's own untouched digests, its word chosen until the digest moves
from core.core_verify import verify_outcomes_tampered, verify_answers_refusal
from core.verify_probe import VERIFY_PROBE_NO_WORD
# lane fault-arms (2026-12-09): the recorded run (each lane between activity_begin and activity_end), for
# `verify_show_paths`
from core.core_verify import _outcomes_recorded
from core.split_verify import VerifyOutcome
from core.verify_types import (
    VERIFY_FLAG_TAMPER, VERIFY_KIND_FUNCTION, VERIFY_OUTCOME_MATCHED, VERIFY_OUTCOME_DIFFERS, VERIFY_OUTCOME_OWED,
    VERIFY_OUTCOME_REFUSED, VERIFY_OUTCOME_NOT_ON_COLUMN, VERIFY_OUTCOME_UNSTABLE, VERIFY_REPEATS_MAX, VerifyLane,
    VerifyFixture,
)
# the index (lane w591: run-time data, core/verify_data.mojo; was the generated core/verify_table.mojo's constants)
from core.verify_data import verify_table_schema_hash, verify_index_lane_count, verify_lane_expected
from core.verify_data import verify_data_digest, verify_data_seal_words  # audit w591a: the provenance's data words
from core.verify_profiles import outcome_word
# 2026-12-14: a lane's answer beside its digest outcome, and the answer tamper's run (`verify_tamper_test`)
from core.verify_profiles import answer_word
from core.verify_types import (
    VERIFY_ANSWER_NONE, VERIFY_ANSWER_CORRECT, VERIFY_ANSWER_WRONG, VERIFY_FLAG_TAMPER_ANSWER,
    VERIFY_ANSWER_UNJUDGED,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.member_schema_hash import SCHEMA_HASH  # generated; the table's word (split-verify W6)
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.package_version_read import cpu_library_path  # the CPU column's library: library=, the variable, or beside
from core.sha256 import Sha256, sha256_hex_text
from core.native_string import unsafe_string_from_utf8_cstr, library_last_error
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, JSON_ARRAY, JSON_STRING, JSON_TRUE, json_parse, json_member, json_kind, json_count,
    json_item, json_string, json_add_object, json_add_array, json_add_string, json_add_bool, json_add_int, json_put,
    json_push, json_write, json_escape_into,
)

comptime _WORDS = "mojolearn verify: "
comptime EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"
#: v2 (audit w591a): the provenance's "verify_data" (the sha256 of the verify index read, which lists every table's)
#: and "verify_seal" are in the commitment
comptime COMMITMENT_FORMAT = "mojolearn.core-verify-commitment.v2"
comptime CHALLENGE_FORMAT = "mojolearn.core-verify-challenge.v1"
comptime CHECK_FIXTURE_FORMAT = "mojolearn.core-verify-fixtures.v1"
#: AGENTS.md part 7: the public contract sentence, verbatim
comptime CONTRACT = "In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs."
#: the old exit codes (bindings/mojolearn/__main__.py's epilog)
comptime EXIT_VERIFIED = 0
comptime EXIT_MISMATCH = 1
comptime EXIT_USAGE = 2
comptime EXIT_REFUSED = 3
comptime EXIT_CANNOT_RUN = 4
comptime EXIT_NO_REFERENCE = 5
#: THE VERIFY TEST BUDGET (lane w644, Andrew 2026-12-23: "time verify runs and fix fixtures where verify runs take too
#: long"; AGENTS.md "Verification has light fixtures": 10 seconds a test on the slowest device, the Apple laptop). The
#: ONE copy: the report's OVER BUDGET lines below read it, and every tool reads this line of this file
#: (tools/ops/verify_fixture_cost.py `budget_ns`, the column runner's one reader; tools/ops/core_verify_column.sh,
#: tools/ops/verify_times.py and tools/ops/verdict_table.py through it). A test over it is a defect in its FIXTURE,
#: printed and counted, never a failure of the run (the fail-soft rule: only the identity verdict blocks);
#: tools/tests/test_verify_times.py fails when a committed times file of a CPU column or of the Apple laptop's Metal
#: column holds one, so the fixture is made smaller the same round (audit w644a: a test's time is its wall time only,
#: which on a box GPU column, cuda or hip, holds the wait for the device and the process lock; there the line is
#: printed and the guard reads it as a note).
comptime VERIFY_TEST_BUDGET_NS = 10000000000
#: `verify --slowest K` lists at most this many tests (the run's own lane count bounds it too)
comptime _SLOWEST_CAP = 1000
#: the old --cross-check default scope: up to 24 lanes
comptime _CROSS_DEFAULT_LANES = 24
#: the other column's answer buffer (as core/recipe_run_entry.mojo's)
comptime _OTHER_CAPACITY = 16777216
comptime _VALUE_TEXT = 3
comptime _DTYPE_U8 = 4
comptime _DEVICE_CPU = 1


# ---------------------------------------------------------------- small helpers


def _bytes_text(bytes: List[UInt8]) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _quoted(text: String) raises -> String:
    var out = List[UInt8]()
    json_escape_into(out, text)
    return _bytes_text(out)


def _text_list(text: String) -> List[UInt8]:
    var out = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one document's bytes)
        out.append(view[i])
    return out^


def _write_text(path: String, text: String) raises:
    var bytes = _text_list(text)
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def _read_text(path: String) raises -> String:
    with open(path, "r") as fh:
        return fh.read()


def _doc_text(doc: JsonDoc, root: Int) raises -> String:
    var dst = List[UInt8]()
    json_write(doc, root, dst)
    dst.append(UInt8(10))
    return _bytes_text(dst)


def _parse_document(text: String, mut doc: JsonDoc, what: String) raises -> Int:
    """An evidence document parsed; refused in words when it is not one."""
    var root = -1
    try:
        root = json_parse(doc, _text_list(text))
    except problem:
        raise Error("ValueError: " + _WORDS + what + " is not JSON: " + String(problem))
    if json_kind(doc, root) != JSON_OBJECT or json_string(doc, json_member(doc, root, String("format"))) != EVIDENCE_FORMAT:
        raise Error("ValueError: " + _WORDS + what + " is not a " + String(EVIDENCE_FORMAT) + " document")
    return root


def _answer(lines: List[String], code: Int, report_text: String) raises -> String:
    """THE ANSWER of a verify command (the form of verify_recipe's): {"lines": the printed lines, "exit": the exit code,
    "report": the document or report}. An adapter's CLI prints the lines and exits with the code."""
    var t = String('{"lines": [')
    for k in range(len(lines)):  # small-loop(the printed lines)
        if k > 0:
            t += ", "
        t += _quoted(lines[k])
    t += '], "exit": ' + String(code) + ', "report": '
    t += report_text if report_text.byte_length() > 0 else String("null")
    t += "}"
    return t^


def _csv(text: String) -> List[String]:
    """A comma-separated list of names ("" none), each stripped."""
    var out = List[String]()
    if text.byte_length() == 0:
        return out^
    var parts = text.split(",")
    for k in range(len(parts)):  # small-loop(the names given)
        var word = String(String(parts[k]).strip())
        if word.byte_length() > 0:
            out.append(word^)
    return out^


def _column_word() -> String:
    return String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")


def _is_hex64(text: String) -> Bool:
    var raw = text.as_bytes()
    if len(raw) != 64:
        return False
    for i in range(64):  # small-loop(one digest's digits)
        var c = Int(raw[i])
        if not ((c >= 48 and c <= 57) or (c >= 97 and c <= 102)):
            return False
    return True


def _hex(bytes: List[UInt8]) -> String:
    var digits = String("0123456789abcdef").as_bytes()
    var out = String("")
    for i in range(len(bytes)):  # small-loop(a nonce's bytes)
        out += chr(Int(digits[Int(bytes[i] >> 4)]))
        out += chr(Int(digits[Int(bytes[i] & 15)]))
    return out^


# ---------------------------------------------------------------- THE EVIDENCE DOCUMENT


def _provenance(mut doc: JsonDoc) raises -> Int:
    """This library's provenance block: version, the schema it serves and the table's, its mode, column and vendor
    (words and the C header's codes: capi/mojolearn_core.h MOJOLEARN_DEVICE_*, the vendor word)."""
    var node = json_add_object(doc)
    json_put(doc, node, String("version"), json_add_string(doc, package_version()))
    json_put(doc, node, String("schema_hash"), json_add_string(doc, String(SCHEMA_HASH)))
    json_put(doc, node, String("table_schema_hash"), json_add_string(doc, String(verify_table_schema_hash())))
    # audit w591a: the verify's data files this run read (the index's sha256: it lists every table's) and whether the
    # release's seal matched them, so evidence of altered tables is not the repository's evidence of the release
    json_put(doc, node, String("verify_data"), json_add_string(doc, verify_data_digest()))
    json_put(doc, node, String("verify_seal"), json_add_string(doc, verify_data_seal_words()))
    json_put(doc, node, String("numeric_mode"), json_add_string(doc, member_used_mode_name(MEMBER_ROUTE_MODE)))
    json_put(doc, node, String("mode_code"), json_add_int(doc, MEMBER_ROUTE_MODE))
    json_put(doc, node, String("column"), json_add_string(doc, _column_word()))
    json_put(doc, node, String("device_code"), json_add_int(doc, _DEVICE_CPU if MEMBER_ROUTE_COLUMN_HOST else 0))
    json_put(doc, node, String("vendor"), json_add_string(doc, member_used_vendor_name(MEMBER_ROUTE_VENDOR)))
    json_put(doc, node, String("vendor_code"), json_add_int(doc, MEMBER_ROUTE_VENDOR))
    json_put(doc, node, String("platform"), json_add_string(doc, String("mojolearn-core C library")))
    return node


struct _Counts(Copyable, Movable):
    var matched: Int
    var differs: Int
    var owed: Int
    var refused: Int
    var not_on_column: Int
    var unstable: Int
    # 2026-12-14: THE ANSWER beside the digest (VERIFY_ANSWER_*): the lanes whose stated expectations hold, do not
    # hold, that state none (digest only), and that this run did not judge
    var correct: Int
    var wrong: Int
    var no_expectation: Int
    var unjudged: Int

    def __init__(out self):
        self.matched = 0
        self.differs = 0
        self.owed = 0
        self.refused = 0
        self.not_on_column = 0
        self.unstable = 0
        self.correct = 0
        self.wrong = 0
        self.no_expectation = 0
        self.unjudged = 0

    def add(mut self, outcome: Int):
        if outcome == VERIFY_OUTCOME_MATCHED:
            self.matched += 1
        elif outcome == VERIFY_OUTCOME_DIFFERS:
            self.differs += 1
        elif outcome == VERIFY_OUTCOME_OWED:
            self.owed += 1
        elif outcome == VERIFY_OUTCOME_REFUSED:
            self.refused += 1
        elif outcome == VERIFY_OUTCOME_NOT_ON_COLUMN:
            self.not_on_column += 1
        else:
            self.unstable += 1

    def add_answer(mut self, answer: Int):
        if answer == VERIFY_ANSWER_CORRECT:
            self.correct += 1
        elif answer == VERIFY_ANSWER_WRONG:
            self.wrong += 1
        elif answer == VERIFY_ANSWER_NONE:
            self.no_expectation += 1
        else:
            self.unjudged += 1


def verdict_of(c: _Counts) -> Tuple[String, Int]:
    """The run's verdict and exit code: a lane that DIFFERS or is UNSTABLE is a mismatch (1); a lane whose ANSWER is
    WRONG (its outputs against its case's stated expectations, judged in the same fit) is a mismatch too, whatever its
    digest says (1, "WRONG ANSWER"); a REFUSED lane could not run (4); an OWED lane has no reference yet (5); else
    VERIFIED (0). NOT_ON_COLUMN lanes are no failure."""
    if c.differs + c.unstable > 0:
        return (String("MISMATCH"), EXIT_MISMATCH)
    if c.wrong > 0:
        return (String("WRONG ANSWER"), EXIT_MISMATCH)
    if c.refused > 0:
        return (String("CANNOT RUN"), EXIT_CANNOT_RUN)
    if c.owed > 0:
        return (String("NO REFERENCE"), EXIT_NO_REFERENCE)
    return (String("VERIFIED"), EXIT_VERIFIED)


struct VerifyRun(Movable):
    """A run of the core verify over a selection: the lanes (indexes), their outcomes, and the selection's words
    (`units`: the units asked for, lane verify-parts; empty: none)."""
    var lanes: List[Int]
    var outcomes: List[VerifyOutcome]
    var requested: List[String]
    var units: List[String]
    var profile: String
    var quick: Bool
    var repeats: Int
    var tamper: Bool
    var bump: Int

    def __init__(out self):
        self.lanes = List[Int]()
        self.outcomes = List[VerifyOutcome]()
        self.requested = List[String]()
        self.units = List[String]()
        self.profile = String("")
        self.quick = False
        self.repeats = 1
        self.tamper = False
        self.bump = 1


def run_selection(lanes_text: String, profile: String, quick: Bool, repeats: Int, tamper: Bool) raises -> VerifyRun:
    """The core verify over the lanes named (comma-separated; "" every lane, or `profile`'s), `quick` one lane per
    family, each `repeats` times, untouched or tampered by one unit."""
    return run_selection_units(lanes_text, String(""), profile, quick, repeats, tamper, 1)


def run_selection_units(lanes_text: String, units_text: String, profile: String, quick: Bool, repeats: Int,
                        tamper: Bool, bump: Int) raises -> VerifyRun:
    """`run_selection` of the lanes of the units named too (comma-separated; "" every unit: lane verify-parts,
    `verify --units`), from the index alone (core/core_verify.mojo `verify_select`)."""
    var r = VerifyRun()
    r.requested = _csv(lanes_text)
    r.units = _csv(units_text)
    r.profile = profile.copy()
    r.quick = quick
    r.repeats = repeats
    r.tamper = tamper
    r.bump = bump
    r.lanes = verify_select(r.requested, profile, quick, r.units)
    r.outcomes = verify_outcomes_selected(r.lanes, VERIFY_FLAG_TAMPER if tamper else 0, repeats, bump)
    return r^


def answer_counted(o: VerifyOutcome, tamper: Bool) -> Int:
    """The answer a lane's row counts as (2026-12-15): its own, except that an UNTAMPERED lane that ran to a digest
    (MATCHED, DIFFERS, OWED, UNSTABLE) with its stated expectations UNJUDGED counts as WRONG: a check that did not run
    is never a pass (the run makes such a lane WRONG already, core/verify_run.mojo `_outcome_run`; this keeps every
    reader of a row to the same rule). UNJUDGED stays UNJUDGED for a tamper run (judged by its digest alone), a lane
    not on this column and a refused lane (each is no pass by its outcome)."""
    if o.answer != VERIFY_ANSWER_UNJUDGED or tamper:
        return o.answer
    if o.outcome == VERIFY_OUTCOME_NOT_ON_COLUMN or o.outcome == VERIFY_OUTCOME_REFUSED:
        return o.answer
    return VERIFY_ANSWER_WRONG


def _counts_of(r: VerifyRun) -> _Counts:
    var c = _Counts()
    for i in range(len(r.outcomes)):  # small-loop(the run's lanes)
        c.add(r.outcomes[i].outcome)
        c.add_answer(answer_counted(r.outcomes[i], r.tamper))
    return c^


def _counts_node(mut doc: JsonDoc, c: _Counts) -> Int:
    var node = json_add_object(doc)
    json_put(doc, node, String("matched"), json_add_int(doc, c.matched))
    json_put(doc, node, String("differs"), json_add_int(doc, c.differs))
    json_put(doc, node, String("owed"), json_add_int(doc, c.owed))
    json_put(doc, node, String("refused"), json_add_int(doc, c.refused))
    json_put(doc, node, String("not_on_column"), json_add_int(doc, c.not_on_column))
    json_put(doc, node, String("unstable"), json_add_int(doc, c.unstable))
    json_put(doc, node, String("answer_correct"), json_add_int(doc, c.correct))
    json_put(doc, node, String("answer_wrong"), json_add_int(doc, c.wrong))
    json_put(doc, node, String("answer_none"), json_add_int(doc, c.no_expectation))
    json_put(doc, node, String("answer_unjudged"), json_add_int(doc, c.unjudged))
    return node


def evidence_document(r: VerifyRun) raises -> String:
    """THE EVIDENCE DOCUMENT of run `r` (module note) as JSON text."""
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(EVIDENCE_FORMAT)))
    json_put(doc, root, String("provenance"), _provenance(doc))
    json_put(doc, root, String("contract"), json_add_string(doc, String(CONTRACT)))
    var sel = json_add_object(doc)
    var asked = json_add_array(doc)
    for k in range(len(r.requested)):  # small-loop(the lanes asked for)
        json_push(doc, asked, json_add_string(doc, r.requested[k]))
    json_put(doc, sel, String("lanes"), asked)
    # lane verify-parts: the units asked for (`--units`; empty: none), so a part's document says which part it is
    var parts = json_add_array(doc)
    for k in range(len(r.units)):  # small-loop(the units asked for)
        json_push(doc, parts, json_add_string(doc, r.units[k]))
    json_put(doc, sel, String("units"), parts)
    json_put(doc, sel, String("profile"), json_add_string(doc, r.profile))
    json_put(doc, sel, String("quick"), json_add_bool(doc, r.quick))
    json_put(doc, sel, String("repeats"), json_add_int(doc, r.repeats))
    json_put(doc, sel, String("tamper"), json_add_bool(doc, r.tamper))
    json_put(doc, sel, String("bump"), json_add_int(doc, r.bump))
    json_put(doc, root, String("selection"), sel)
    var cells = json_add_array(doc)
    var lane_names = verify_lane_names()  # the table split once (audit-move-b: was once per lane)
    for i in range(len(r.lanes)):  # small-loop(the run's lanes)
        var cell = json_add_object(doc)
        json_put(doc, cell, String("lane"), json_add_string(doc, lane_names[r.lanes[i]]))
        json_put(doc, cell, String("kind"), json_add_int(doc, verify_lane_kind(r.lanes[i])))
        json_put(doc, cell, String("outcome"), json_add_string(doc, outcome_word(r.outcomes[i].outcome)))
        json_put(doc, cell, String("digest"), json_add_string(doc, r.outcomes[i].digest))
        json_put(doc, cell, String("expected"), json_add_string(doc, r.outcomes[i].expected))
        json_put(doc, cell, String("text"), json_add_string(doc, r.outcomes[i].text))
        # 2026-12-14: THE ANSWER beside the digest outcome (its word and the first expectation that does not hold);
        # not in the commitment (`commitment_of` names its fields: a commitment binds the digests), nor in a comparison
        json_put(doc, cell, String("answer"), json_add_string(doc, answer_word(r.outcomes[i].answer)))
        json_put(doc, cell, String("answer_text"), json_add_string(doc, r.outcomes[i].answer_text))
        # lane fixtures-fast round 2: the lane's wall time (VerifyOutcome.ns); never in the commitment (`commitment_of`
        # names its fields) nor in a comparison
        json_put(doc, cell, String("ns"), json_add_int(doc, r.outcomes[i].ns))
        # lane w520-v1 (B3): a RIDER's cell names its owner, the lane whose one fit its digested call ran on in THIS run
        # ("" for every other lane, and for a rider that ran whole: audit w520-v1a, VerifyOutcome.fit_of, was the
        # index's owner whatever the run did); never in the commitment (`commitment_of` names its fields) nor in a
        # comparison
        var owner_name = String("")
        var owner = r.outcomes[i].fit_of
        if owner >= 0 and owner < len(lane_names):
            owner_name = lane_names[owner].copy()
        json_put(doc, cell, String("fit_of"), json_add_string(doc, owner_name))
        # lane fault-arms (2026-12-09; property rows 37, 39, 40): the lane's ACTIVITY RECORD (launches, bytes, host
        # tasks: core/launch_log.mojo, as JSON text) when the run asked for it (`verify_show_paths`); a plain run's
        # cells have none and stay as they were. Never in the commitment (`commitment_of` names its fields)
        if r.outcomes[i].activity.byte_length() > 0:
            json_put(doc, cell, String("activity"), json_add_string(doc, r.outcomes[i].activity))
        json_push(doc, cells, cell)
    json_put(doc, root, String("cells"), cells)
    var c = _counts_of(r)
    json_put(doc, root, String("counts"), _counts_node(doc, c))
    var v = verdict_of(c)
    json_put(doc, root, String("verdict"), json_add_string(doc, v[0]))
    json_put(doc, root, String("exit"), json_add_int(doc, v[1]))
    return _doc_text(doc, root)


def _env_line() -> String:
    var vendor = String("unknown")
    try:
        vendor = member_used_vendor_name(MEMBER_ROUTE_VENDOR)
    except:
        pass
    return (String("mojolearn ") + package_version() + "  numeric_mode "
            + member_used_mode_name(MEMBER_ROUTE_MODE) + "  column " + _column_word() + "  vendor " + vendor
            + "  schema " + String(SCHEMA_HASH))


def _ms_text(ns: Int) -> String:
    """`ns` nanoseconds as milliseconds with three decimals ("12.345"), integers only (no float formatting)."""
    var us = ns // 1000
    var frac = String(us % 1000)
    while frac.byte_length() < 3:  # small-loop(at most two pad digits)
        frac = String("0") + frac
    return String(us // 1000) + "." + frac


def _s_text(ns: Int) -> String:
    """`ns` nanoseconds as seconds with three decimals ("12.345"), integers only (`_ms_text` of the microseconds)."""
    return _ms_text(ns // 1000)


def _time_lines(r: VerifyRun, slowest: Int, lane_names: List[String], mut lines: List[String]):
    """THE RUN'S TIMES (lane w644, Andrew 2026-12-23: "are we timing verify runs"): the total and the slowest test
    (the line of lane fixtures-fast round 2, kept), then one OVER BUDGET line per test whose wall time is over
    VERIFY_TEST_BUDGET_NS with its seconds, the count of them, and with `slowest` K > 0 the K slowest tests, slowest
    first. Each test's time is its own clock (`VerifyOutcome.ns`: two clock reads around the test's run in
    core/verify_run.mojo `_outcome_of`, nothing per row). Fail-soft: an over-budget test is a loud line and a count,
    never a verdict. Verification tool, once per call: the selection below is K passes over the run's lanes (K at
    most _SLOWEST_CAP), no sort, nothing of the product. `lane_names` is the caller's split of the table (once per
    call)."""
    var total = 0
    var slowest_at = -1
    var over = 0
    for i in range(len(r.outcomes)):  # small-loop(the run's lanes)
        total += r.outcomes[i].ns
        if slowest_at < 0 or r.outcomes[i].ns > r.outcomes[slowest_at].ns:
            slowest_at = i
        if r.outcomes[i].ns > VERIFY_TEST_BUDGET_NS:
            over += 1
            lines.append(String("OVER BUDGET  ") + lane_names[r.lanes[i]] + "  " + _s_text(r.outcomes[i].ns)
                + " s (budget " + _s_text(VERIFY_TEST_BUDGET_NS) + " s a test: make its fixture smaller)")
    if slowest_at < 0:
        return
    # (audit w644a) ONE time line: the old line, unchanged as its prefix, with the count over the budget after it (the
    # lane's first form added a second "time total" line that repeated the same total in seconds)
    lines.append(String("time ") + _ms_text(total) + " ms over " + String(len(r.outcomes)) + " lanes, slowest "
        + lane_names[r.lanes[slowest_at]] + " " + _ms_text(r.outcomes[slowest_at].ns) + " ms; over budget "
        + String(over) + " (budget " + _s_text(VERIFY_TEST_BUDGET_NS) + " s a test)")
    var k = min(slowest, min(_SLOWEST_CAP, len(r.outcomes)))
    if k <= 0:
        return
    lines.append(String("slowest ") + String(k) + " tests:")
    var taken = List[Bool](length=len(r.outcomes), fill=False)
    for _ in range(k):  # small-loop(at most _SLOWEST_CAP picks, verify --slowest only)
        var best = -1
        for i in range(len(r.outcomes)):  # small-loop(the run's lanes)
            if taken[i]:
                continue
            if best < 0 or r.outcomes[i].ns > r.outcomes[best].ns:
                best = i
        if best < 0:
            break
        taken[best] = True
        lines.append(String("  ") + _s_text(r.outcomes[best].ns) + " s  " + lane_names[r.lanes[best]]
            + (String("  OVER BUDGET") if r.outcomes[best].ns > VERIFY_TEST_BUDGET_NS else String("")))


def _run_lines(r: VerifyRun, smoke: Bool, slowest: Int = 0) raises -> List[String]:
    """The human report: the environment line, one line per lane that did not match, the counts, the run's times
    (`_time_lines`: the total, every test over the budget, the `slowest` K tests), the verdict."""
    var lines = List[String]()
    lines.append(_env_line())
    var lane_names = verify_lane_names()  # the table split once (audit-move-b: was once per lane)
    for i in range(len(r.lanes)):  # small-loop(the run's lanes)
        var o = r.outcomes[i].outcome
        var wrong = answer_counted(r.outcomes[i], r.tamper) == VERIFY_ANSWER_WRONG  # (an unjudged check: wrong)
        if o == VERIFY_OUTCOME_MATCHED and not wrong:
            continue
        var line = outcome_word(o) + "  " + lane_names[r.lanes[i]]
        if r.outcomes[i].digest.byte_length() > 0:
            line += "  digest " + r.outcomes[i].digest
        if r.outcomes[i].expected.byte_length() > 0:
            line += "  reference " + r.outcomes[i].expected
        if r.outcomes[i].text.byte_length() > 0:
            line += "  " + r.outcomes[i].text
        if wrong:
            # 2026-12-14: the answer, judged in the same fit (a wrong answer fails the lane whatever its digest)
            var why = String("its stated expectations were not judged in its run")
            if r.outcomes[i].answer == VERIFY_ANSWER_WRONG:
                why = r.outcomes[i].answer_text.copy()
            line += "  answer WRONG: " + why
        line += "  ms " + _ms_text(r.outcomes[i].ns)  # lane fixtures-fast round 2 (additive, last)
        lines.append(line^)
    var c = _counts_of(r)
    var counts = String("lanes ") + String(len(r.lanes)) + ": matched " + String(c.matched) + ", differs "
    counts += String(c.differs) + ", owed " + String(c.owed) + ", refused " + String(c.refused)
    counts += ", not on this column " + String(c.not_on_column) + ", unstable " + String(c.unstable)
    lines.append(counts^)
    # 2026-12-14: the answers beside the digests
    lines.append(String("answers: correct ") + String(c.correct) + ", wrong " + String(c.wrong)
        + ", no expectation (digest only) " + String(c.no_expectation) + ", not judged " + String(c.unjudged))
    # lane fixtures-fast round 2: the lanes' summed wall time and the slowest lane (each lane's own clock); lane w644:
    # with every test over the budget and, with `slowest`, the K slowest (`_time_lines`)
    _time_lines(r, slowest, lane_names, lines)
    if smoke:
        # the old --smoke: a lane this box can run but cannot judge (OWED) ran twice; SMOKE is never VERIFIED
        lines.append(String("SMOKE: ") + String(c.owed) + " lanes with no reference ran twice to the same bits, "
            + String(c.unstable) + " moved (a moved lane is a defect)")
    var v = verdict_of(c)
    lines.append(String("VERDICT: ") + v[0])
    return lines^


def _refusal_answer(error: Error) raises -> String:
    """A run refused whole: a fast library (exit 3, the old REFUSED) or anything else (exit 4, cannot run)."""
    var text = String(error)
    var lines = List[String]()
    lines.append(text)
    if text.find("fast mode promises no identical bits") >= 0:
        return _answer(lines, EXIT_REFUSED, String(""))
    if (text.find("no lane named") >= 0 or text.find("repeats is") >= 0 or text.find("no lane's name") >= 0
            or text.find("no unit named") >= 0 or text.find("in the units asked for") >= 0
            or text.find("slowest is") >= 0):
        return _answer(lines, EXIT_USAGE, String(""))
    return _answer(lines, EXIT_CANNOT_RUN, String(""))


def verify_lanes(lanes_text: String, profile: String, quick: Bool, repeats: Int, tamper: Bool, smoke: Bool,
                 out_path: String, as_json: Bool, units_text: String, slowest: Int) raises -> String:
    """THE RUN (the old `verify` with --lanes, --quick, --repeats, --smoke, --json and --json-out over the core
    verify's lanes; a profile prefix selects one family's lanes; lane verify-parts: --units the lanes of whole units):
    the evidence document, written to `out_path` when given; the lines (the document itself with `as_json`) and the
    verdict's exit code. --smoke runs every selected lane twice (repeats at least 2): a lane with no reference that
    gives the same bits both times is SMOKE, never VERIFIED. Lane w644: the lines always hold the run's total time and
    every test over VERIFY_TEST_BUDGET_NS; `slowest` K (verify --slowest K, 0 to _SLOWEST_CAP) lists the K slowest
    tests too; a negative K is refused (exit 2) before anything runs."""
    try:
        if slowest < 0 or slowest > _SLOWEST_CAP:
            raise Error("ValueError: " + _WORDS + "slowest is " + String(slowest) + ": give 0 to "
                + String(_SLOWEST_CAP) + " tests to list")
        var r = run_selection_units(lanes_text, units_text, profile, quick, max(repeats, 2) if smoke else repeats,
                                    tamper, 1)
        var text = evidence_document(r)
        if out_path.byte_length() > 0:
            _write_text(out_path, text)
        var v = verdict_of(_counts_of(r))
        var lines = List[String]()
        if as_json:
            lines.append(text)
        else:
            lines = _run_lines(r, smoke, slowest)
        return _answer(lines, v[1], text)
    except error:
        return _refusal_answer(error)


def verify_show_paths(lanes_text: String, out_path: String, from_path: String, as_json: Bool) raises -> String:
    """THE ACTIVITY RECORD PER LANE (lane fault-arms, 2026-12-09; property rows 37, 39, 40: the old `verify --show-paths
    [LANE]` / `--from DOC`, `_verify_all.paths_sample`, `bindings/mojolearn/_verify_paths.py` at 838ad63a2e): what this
    column did for each lane. With `from_path` (the old --from): a saved evidence document's records printed, one line
    per cell that holds one, nothing run (exit 0; 4, cannot judge, when it holds none). Else the lanes named ("" every
    lane) run ONE AFTER ANOTHER with the record on (core/core_verify.mojo `_outcomes_recorded`: the record is
    process-wide, so this run is serial by nature of what it measures), the evidence document written to `out_path`
    with each cell's record (`evidence_document` "activity"), and one line per lane: its outcome and its record. Exit:
    the run's verdict. With `from_path`, `as_json` prints the saved document itself as JSON (the same exit), and lanes
    or out given beside it are refused (exit 2: nothing runs, so neither could be honoured; they were ignored before
    2026-12-16). Verification tool, once per call."""
    try:
        var lines = List[String]()
        if from_path.byte_length() > 0:
            if lanes_text.byte_length() > 0 or out_path.byte_length() > 0:
                lines.append(_WORDS + "from_doc prints a saved document and runs nothing: lanes and out are not "
                    + "taken with it")
                return _answer(lines, EXIT_USAGE, String(""))
            var doc = JsonDoc()
            var root = _parse_document(_read_text(from_path), doc, String("the document"))
            var cells = json_member(doc, root, String("cells"))
            var held = 0
            for i in range(json_count(doc, cells)):  # small-loop(the document's cells)
                var c = json_item(doc, cells, i)
                var record = json_string(doc, json_member(doc, c, String("activity")))
                if record.byte_length() == 0:
                    continue
                held += 1
                lines.append(json_string(doc, json_member(doc, c, String("lane"))) + "  "
                    + json_string(doc, json_member(doc, c, String("outcome"))) + "  " + record)
            var code = EXIT_VERIFIED
            if held == 0:
                lines.append(_WORDS + from_path + " holds no activity record (write one with verify_show_paths)")
                code = EXIT_CANNOT_RUN
            if as_json:
                var text = _doc_text(doc, root)
                lines = List[String]()
                lines.append(text)
                return _answer(lines, code, text)
            return _answer(lines, code, String(""))
        var r = VerifyRun()
        r.requested = _csv(lanes_text)
        r.lanes = verify_select(r.requested, String(""), False, r.units)
        r.outcomes = _outcomes_recorded(r.lanes, False)
        var text = evidence_document(r)
        if out_path.byte_length() > 0:
            _write_text(out_path, text)
        var v = verdict_of(_counts_of(r))
        if as_json:
            lines.append(text)
        else:
            lines.append(_env_line())
            var lane_names = verify_lane_names()
            for i in range(len(r.lanes)):  # small-loop(the run's lanes)
                lines.append(lane_names[r.lanes[i]] + "  " + outcome_word(r.outcomes[i].outcome) + "  "
                    + r.outcomes[i].activity)
            lines.append(String("VERDICT: ") + v[0])
        return _answer(lines, v[1], text)
    except error:
        return _refusal_answer(error)


def verify_tamper_test(lanes_text: String, as_json: Bool) raises -> String:
    """The old --tamper-test: the lanes named (default: the first lane) run untouched, then with their first input word
    moved one unit in its last place; passes (exit 0) only if every untouched run MATCHES (or gives its digest while
    its reference is OWED) and every tampered run DIFFERS; else exit 1.
    THE ANSWER (2026-12-14): a third run moves each lane's first EXPECTATION instead of an input
    (VERIFY_FLAG_TAMPER_ANSWER); a lane that states expectations passes only if its untouched answer is CORRECT and its
    moved answer WRONG with the same digest as untouched (the answer is judged apart from the bits). A lane that states
    none (answer NONE) is judged by its digest alone, as before.
    THE WORD MOVED (lane w872; core/verify_probe.mojo): a lane whose digest does not move with that one unit (a clip, a
    rounding, a sort, a selection drops it) runs again with the next choice of word until it does; the row says which
    ("moved_by"), and a lane no choice moves is NOT CAUGHT. A lane whose untouched input is served and whose moved
    input is refused (linalg.require_identical of two arrays, one word apart) saw it: caught. Two kinds of lane have no
    input that could move their digest, and are caught by their answer alone (CORRECT untouched, WRONG moved): one whose
    stated answer is a refusal (its digest is those words') and one that hands over no word and states no value ("no
    input word")."""
    try:
        var names = _csv(lanes_text)
        if len(names) == 0:
            names.append(verify_lane_name(0))
        var joined = String("")
        for k in range(len(names)):  # small-loop(the lanes asked for)
            if k > 0:
                joined += ","
            joined += names[k]
        var plain = run_selection(joined, String(""), False, 1, False)
        var untouched = List[String](capacity=len(plain.lanes))
        for i in range(len(plain.lanes)):  # small-loop(the lanes tested)
            untouched.append(plain.outcomes[i].digest.copy())
        var moved = verify_outcomes_tampered(plain.lanes, 1, untouched)
        var answered = verify_outcomes_selected(plain.lanes, VERIFY_FLAG_TAMPER_ANSWER, 1, 1)
        var ok = True
        var lines = List[String]()
        lines.append(_env_line())
        var doc = JsonDoc()
        var root = json_add_object(doc)
        json_put(doc, root, String("format"), json_add_string(doc, String(EVIDENCE_FORMAT) + "-tamper-test"))
        json_put(doc, root, String("provenance"), _provenance(doc))
        var rows = json_add_array(doc)
        var lane_names = verify_lane_names()  # the table split once (audit-move-b: was once per lane)
        for i in range(len(plain.lanes)):  # small-loop(the lanes tested)
            var first = plain.outcomes[i].outcome
            var second = moved[i].outcome
            var untouched_ok = first == VERIFY_OUTCOME_MATCHED or (first == VERIFY_OUTCOME_OWED
                                                                     and plain.outcomes[i].digest.byte_length() > 0)
            # (lane w872: DIFFERS from a stale reference with the untouched run's own digest is no move)
            var caught = second == VERIFY_OUTCOME_DIFFERS and moved[i].digest != plain.outcomes[i].digest
            # THE ANSWER: a lane that states expectations is right untouched and wrong with its expectation moved
            # (its digest the untouched one: the answer tamper moves no input)
            var plain_answer = plain.outcomes[i].answer
            var moved_answer = answered[i].answer
            var answer_ok = plain_answer == VERIFY_ANSWER_NONE or (
                plain_answer == VERIFY_ANSWER_CORRECT and moved_answer == VERIFY_ANSWER_WRONG
                and answered[i].digest == plain.outcomes[i].digest)
            # lane w872: a lane without an input that could move its digest, judged by its answer alone
            var no_input = String("")
            var wordless = moved[i].text.find(VERIFY_PROBE_NO_WORD) >= 0
            var refused_input = second == VERIFY_OUTCOME_REFUSED and not wordless
            if refused_input:
                caught = True  # (the untouched input was served, `untouched_ok`, and every moved one is refused: a
                #                check of two arrays' bits, an input the operation proves wrong)
            if not caught and plain_answer == VERIFY_ANSWER_CORRECT:
                if verify_answers_refusal(plain.lanes[i]):
                    no_input = String("its answer is a refusal")
                elif second == VERIFY_OUTCOME_REFUSED and wordless:
                    no_input = String("no input word")
            if no_input.byte_length() > 0:
                caught = True  # (its answer must still read CORRECT untouched and WRONG moved: `answer_ok`)
            if not (untouched_ok and caught and answer_ok):
                ok = False
            var name = lane_names[plain.lanes[i]].copy()
            var line = name + ": untouched " + outcome_word(first) + ", tampered " + outcome_word(second)
            if plain_answer != VERIFY_ANSWER_NONE:
                line += ", answer " + answer_word(plain_answer) + ", answer moved " + answer_word(moved_answer)
            if no_input.byte_length() > 0:
                line += ", " + no_input
            elif caught and moved[i].text.byte_length() > 0:
                line += " (" + moved[i].text + ")"
            line += String(" -> caught") if untouched_ok and caught and answer_ok else String(" -> NOT CAUGHT")
            lines.append(line^)
            var row = json_add_object(doc)
            json_put(doc, row, String("lane"), json_add_string(doc, name))
            json_put(doc, row, String("untouched"), json_add_string(doc, outcome_word(first)))
            json_put(doc, row, String("tampered"), json_add_string(doc, outcome_word(second)))
            json_put(doc, row, String("digest"), json_add_string(doc, plain.outcomes[i].digest))
            json_put(doc, row, String("tampered_digest"), json_add_string(doc, moved[i].digest))
            json_put(doc, row, String("moved_by"), json_add_string(doc, moved[i].text))
            json_put(doc, row, String("answer"), json_add_string(doc, answer_word(plain_answer)))
            json_put(doc, row, String("answer_moved"), json_add_string(doc, answer_word(moved_answer)))
            json_put(doc, row, String("answer_moved_digest"), json_add_string(doc, answered[i].digest))
            json_put(doc, row, String("caught"), json_add_bool(doc, untouched_ok and caught and answer_ok))
            json_push(doc, rows, row)
        json_put(doc, root, String("lanes"), rows)
        json_put(doc, root, String("passed"), json_add_bool(doc, ok))
        var text = _doc_text(doc, root)
        lines.append(String("TAMPER TEST: ") + (String("PASSED (the verify sees a moved word of its input, and a "
                                                        + "moved expectation of its answer)") if ok
                                                 else String("FAILED")))
        if as_json:
            lines = List[String]()
            lines.append(text)
        return _answer(lines, EXIT_VERIFIED if ok else EXIT_MISMATCH, text)
    except error:
        return _refusal_answer(error)


# ---------------------------------------------------------------- the cross-check (the CPU column's library)


# _library_path: the CPU column's library is found by core/package_version_read.mojo `cpu_library_path` (one body for
# the cross-check, the check and the recipe run; it also looks beside the loaded library when no variable is set).


def _c_text(text: String) -> List[UInt8]:
    var out = _text_list(text)
    out.append(UInt8(0))
    return out^


# _other_error: deleted by lane dedup-core (2026-12-10); the one body is core/native_string.mojo `library_last_error`.


def _cpu_column_document(path: String, lanes_text: String) raises -> String:
    """The CPU column library's evidence document of the same lanes: its own verify_lanes through its C ABI
    (mojolearn_function_find / _call, as core/recipe_run_entry.mojo asks it a recipe), its answer's report."""
    var library = OwnedDLHandle(path, flags=2)
    var symbols: List[String] = ["mojolearn_function_find", "mojolearn_function_call", "mojolearn_core_column",
                                 "mojolearn_core_last_error"]
    for symbol in symbols:  # small-loop(four symbols, once per cross-check)
        if not library.check_symbol(symbol):
            raise Error("RuntimeError: " + _WORDS + path + " is not a Mojolearn core library (no " + String(symbol)
                + ")")
    var words = List[Int](length=3, fill=0)
    _ = library.get_function[Int]("mojolearn_core_column")(Int(words.unsafe_ptr()), 0, Int(words.unsafe_ptr()) + 16)
    var cpu = words[0] == _DEVICE_CPU
    var mode = words[2]
    _ = words
    if not cpu:
        raise Error("RuntimeError: " + _WORDS + path + " is not the CPU column's library; name the CPU column's "
            + "libmojolearn_core")
    if mode != 1:
        raise Error("ValueError: " + _WORDS + path + " is a fast library, which makes no promise about bits")
    var name = _c_text(String("verification.lanes"))
    var fid = List[Int](length=1, fill=0)
    if library.get_function[Int]("mojolearn_function_find")(Int(name.unsafe_ptr()), Int(fid.unsafe_ptr())) != 0:
        raise Error("RuntimeError: " + _WORDS + path + " has no verification.lanes: " + library_last_error(library))
    var k_lanes = _c_text(String("lanes"))
    var t_lanes = _c_text(lanes_text)
    var keys: List[Int] = [Int(k_lanes.unsafe_ptr())]
    var kinds: List[Int64] = [Int64(_VALUE_TEXT)]
    var numbers: List[Float64] = [0.0]
    var integers: List[Int64] = [Int64(0)]
    var texts: List[Int] = [Int(t_lanes.unsafe_ptr())]
    var out = List[UInt8](length=_OTHER_CAPACITY, fill=0)
    var dsts: List[Int] = [Int(out.unsafe_ptr())]
    var dranks: List[Int64] = [Int64(1)]
    var dshape: List[Int64] = [Int64(_OTHER_CAPACITY - 1)]
    var dshapes: List[Int] = [Int(dshape.unsafe_ptr())]
    var ddtypes: List[Int64] = [Int64(_DTYPE_U8)]
    var length = List[Int64](length=1, fill=Int64(0))
    var rc = library.get_function[Int]("mojolearn_function_call")(
        fid[0], 1, Int(keys.unsafe_ptr()), Int(kinds.unsafe_ptr()), Int(numbers.unsafe_ptr()),
        Int(integers.unsafe_ptr()), Int(texts.unsafe_ptr()), 0, 0, 0, 0, 0, 0, 0, 0, 1, Int(dsts.unsafe_ptr()),
        Int(dranks.unsafe_ptr()), Int(dshapes.unsafe_ptr()), Int(ddtypes.unsafe_ptr()), 0, 0,
        Int(length.unsafe_ptr()))
    _ = keys
    _ = kinds
    _ = numbers
    _ = integers
    _ = texts
    _ = k_lanes
    _ = t_lanes
    _ = dsts
    _ = dranks
    _ = dshape
    _ = dshapes
    _ = ddtypes
    _ = name
    if rc != 0:
        raise Error("RuntimeError: " + _WORDS + "the CPU column's library refused: " + library_last_error(library))
    var n = Int(length[0])
    _ = length
    var raw = List[UInt8](length=max(n, 0), fill=0)
    for i in range(n):  # one pass over the answer's bytes
        raw[i] = out[i]
    _ = out
    _ = library^
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    var report = json_member(doc, root, String("report"))
    if report < 0 or json_kind(doc, report) != JSON_OBJECT:
        raise Error("RuntimeError: " + _WORDS + "the CPU column's library answered no document")
    var dst = List[UInt8]()
    json_write(doc, report, dst)
    return _bytes_text(dst)


def verify_cross_check(scope: String, lanes_text: String, library: String, as_json: Bool) raises -> String:
    """The old --cross-check [quick|default|all]: COMPARE THIS GPU AGAINST THIS MACHINE'S CPU. The lanes (`scope`:
    quick one per family, default up to 24, all every lane; or `lanes_text`) run on this GPU column and on the CPU
    column's library (`library`, else MOJOLEARN_LIB_DIR's libmojolearn_core, else the one beside this library:
    core/package_version_read.mojo `cpu_library_path`) through its C ABI; each lane's two digests compared: MATCH or
    MISMATCH (a lane with no digest on a side is MISSING). Exit 0 every lane matched, 1 a mismatch, 4 a missing or
    failed check; on the CPU column it says so (exit 4: nothing to compare against)."""
    var lines = List[String]()
    if MEMBER_ROUTE_COLUMN_HOST:
        lines.append(String("--cross-check compares a GPU column with the CPU column: this library is the CPU column, "
            + "so there is no GPU side here (load a GPU column's library)"))
        return _answer(lines, EXIT_CANNOT_RUN, String(""))
    if scope.byte_length() > 0 and scope != "quick" and scope != "default" and scope != "all":
        lines.append(String("--cross-check scope is quick, default or all, got '") + scope + "'")
        return _answer(lines, EXIT_USAGE, String(""))
    try:
        var asked = lanes_text.copy()
        var lane_names = verify_lane_names()  # the table split once (audit-move-b: was once per lane, twice over)
        if asked.byte_length() == 0 and scope != "all" and scope != "quick":
            # the default scope: the first lanes of the table, up to _CROSS_DEFAULT_LANES (chosen before anything runs)
            for k in range(min(verify_index_lane_count(), _CROSS_DEFAULT_LANES)):  # small-loop(the default scope's lanes)
                if k > 0:
                    asked += ","
                asked += lane_names[k]
        # the selection first (nothing run), then the CPU column's answer, then this column's run: a missing or wrong
        # CPU library is said before any lane runs here
        var chosen = verify_select(_csv(asked), String(""), scope == "quick", List[String]())
        var names = String("")
        for i in range(len(chosen)):  # small-loop(the lanes compared)
            if i > 0:
                names += ","
            names += lane_names[chosen[i]]
        var path = cpu_library_path(library)
        if path.byte_length() == 0:
            lines.append(String("the CPU column's library was not found (library=, MOJOLEARN_LIB_DIR, or "
                + "libmojolearn_core beside this library), so the GPU side cannot be compared"))
            return _answer(lines, EXIT_CANNOT_RUN, String(""))
        var cpu_text = _cpu_column_document(path, names)
        var r = run_selection(names, String(""), False, 1, False)
        var cd = JsonDoc()
        var cr = _parse_document(cpu_text, cd, String("the CPU column's document"))
        var cells = json_member(cd, cr, String("cells"))
        var doc = JsonDoc()
        var root = json_add_object(doc)
        json_put(doc, root, String("format"), json_add_string(doc, String(EVIDENCE_FORMAT) + "-cross-check"))
        json_put(doc, root, String("provenance"), _provenance(doc))
        var rows = json_add_array(doc)
        var mismatch = 0
        var missing = 0
        # the CPU side's digests by lane name, read once (audit-move-b: every lane scanned every CPU cell: N x N
        # member lookups); a name given twice keeps its last cell, as the scan did
        var cpu_digests = Dict[String, String]()
        for j in range(json_count(cd, cells)):  # small-loop(the CPU side's cells, once)
            var c = json_item(cd, cells, j)
            cpu_digests[json_string(cd, json_member(cd, c, String("lane")))] = json_string(
                cd, json_member(cd, c, String("digest")))
        for i in range(len(r.lanes)):  # small-loop(the lanes compared)
            var name = lane_names[r.lanes[i]].copy()
            var cpu_digest = cpu_digests.get(name, String(""))
            var gpu_digest = r.outcomes[i].digest.copy()
            var word = String("MATCH")
            if cpu_digest.byte_length() == 0 or gpu_digest.byte_length() == 0:
                word = String("MISSING")
                missing += 1
            elif cpu_digest != gpu_digest:
                word = String("MISMATCH")
                mismatch += 1
            if word != "MATCH":
                lines.append(word + "  " + name + "  gpu " + gpu_digest + "  cpu " + cpu_digest)
            var row = json_add_object(doc)
            json_put(doc, row, String("lane"), json_add_string(doc, name))
            json_put(doc, row, String("gpu"), json_add_string(doc, gpu_digest))
            json_put(doc, row, String("cpu"), json_add_string(doc, cpu_digest))
            json_put(doc, row, String("verdict"), json_add_string(doc, word))
            json_push(doc, rows, row)
        json_put(doc, root, String("lanes"), rows)
        var code = EXIT_MISMATCH if mismatch > 0 else (EXIT_CANNOT_RUN if missing > 0 else EXIT_VERIFIED)
        json_put(doc, root, String("exit"), json_add_int(doc, code))
        var text = _doc_text(doc, root)
        lines.append(String("CROSS-CHECK: ") + String(len(r.lanes)) + " lanes, " + String(mismatch) + " mismatched, "
            + String(missing) + " missing")
        if as_json:
            lines = List[String]()
            lines.append(text)
        return _answer(lines, code, text)
    except error:
        return _refusal_answer(error)


# ---------------------------------------------------------------- compare, commitment, challenge


def _cells_of(doc: JsonDoc, root: Int) -> List[Tuple[String, String, String]]:
    """A document's cells: (lane, outcome, digest), in its order."""
    var out = List[Tuple[String, String, String]]()
    var cells = json_member(doc, root, String("cells"))
    for i in range(json_count(doc, cells)):  # small-loop(the document's cells)
        var c = json_item(doc, cells, i)
        out.append((json_string(doc, json_member(doc, c, String("lane"))),
                    json_string(doc, json_member(doc, c, String("outcome"))),
                    json_string(doc, json_member(doc, c, String("digest")))))
    return out^


def _prov_word(doc: JsonDoc, root: Int, name: String) -> String:
    return json_string(doc, json_member(doc, json_member(doc, root, String("provenance")), name))


def commitment_of(doc: JsonDoc, root: Int) raises -> String:
    """THE COMMITMENT of a document: SHA-256 of its canonical text (the format word, its nonce, its provenance, its
    contract, every cell's lane, kind, outcome, digest and reference in its order, its verdict)."""
    var t = String(COMMITMENT_FORMAT) + "\n"
    t += "nonce " + json_string(doc, json_member(doc, root, String("nonce"))) + "\n"
    t += "format " + json_string(doc, json_member(doc, root, String("format"))) + "\n"
    var prov: List[String] = [String("version"), String("schema_hash"), String("table_schema_hash"),
                              String("numeric_mode"), String("column"), String("vendor"), String("platform"),
                              String("verify_data"), String("verify_seal")]
    t += "provenance"
    for k in range(len(prov)):  # small-loop(the provenance words)
        t += " " + prov[k] + "=" + _prov_word(doc, root, prov[k])
    t += "\n"
    t += "contract " + json_string(doc, json_member(doc, root, String("contract"))) + "\n"
    var cells = json_member(doc, root, String("cells"))
    for i in range(json_count(doc, cells)):  # small-loop(the document's cells)
        var c = json_item(doc, cells, i)
        var kind = json_member(doc, c, String("kind"))
        t += "cell " + json_string(doc, json_member(doc, c, String("lane"))) + " "
        t += (doc.text[kind] if kind >= 0 else String("-")) + " "
        t += json_string(doc, json_member(doc, c, String("outcome"))) + " "
        t += json_string(doc, json_member(doc, c, String("digest"))) + " "
        t += json_string(doc, json_member(doc, c, String("expected"))) + "\n"
    t += "verdict " + json_string(doc, json_member(doc, root, String("verdict"))) + "\n"
    return sha256_hex_text(t)


def _published(value: String) raises -> String:
    """A published commitment: the 64-digit line itself, or the path of a file holding it."""
    if _is_hex64(value):
        return value.copy()
    if exists(value):
        var text = String(_read_text(value).strip())
        if _is_hex64(text):
            return text^
    raise Error("ValueError: " + _WORDS + "'" + value + "' is neither a 64-digit commitment nor a file holding one")


def _random_hex(n: Int) raises -> String:
    """`n` random bytes from the operating system, as hex (a nonce). Lane seeds: read through core/seed_none.mojo
    `os_entropy_bytes`, the core's one entropy reader (was its own /dev/urandom read); a failed read gives no bytes."""
    var bytes = os_entropy_bytes(n, "RuntimeError: " + _WORDS + "the operating system gave 0 random bytes of "
                                 + String(n))
    return _hex(bytes)


def verify_commitment(doc_path: String) raises -> String:
    """The old --commitment DOC: a random nonce written into DOC (a nonce already there is replaced: a fresh
    commitment), the commitment over DOC printed and written to DOC.commitment. Publish that line before the two
    parties exchange documents."""
    var doc = JsonDoc()
    var root = _parse_document(_read_text(doc_path), doc, doc_path)
    json_put(doc, root, String("nonce"), json_add_string(doc, _random_hex(16)))
    var c = commitment_of(doc, root)
    _write_text(doc_path, _doc_text(doc, root))
    _write_text(doc_path + ".commitment", c + "\n")
    var lines = List[String]()
    lines.append(c)
    return _answer(lines, EXIT_VERIFIED, String(""))


def _before(a: String, b: String) -> Bool:
    """Byte order of two texts (Python's sorted order of ASCII)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    for i in range(min(len(x), len(y))):  # small-loop(one text's bytes)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def _lower_word(word: String) -> String:
    """An outcome word in lower case (the smoke's record words: matched, owed, not_on_column, ...)."""
    var out = String("")
    for b in word.as_bytes():  # small-loop(one word's bytes)
        var c = Int(b)
        out += chr(c + 32 if c >= 65 and c <= 90 else c)
    return out^


def challenge_of(c_a: String, c_b: String) -> String:
    """THE CHALLENGE: the two published commitments hashed together in sorted order (neither party controls it)."""
    var a_first = not _before(c_b, c_a)
    var first = c_a.copy() if a_first else c_b.copy()
    var second = c_b.copy() if a_first else c_a.copy()
    return sha256_hex_text(String(CHALLENGE_FORMAT) + "\n" + first + "\n" + second + "\n")


def verify_challenge_bump(challenge: String) raises -> Int:
    """The tamper's units a challenge sets (VerifyLane.bump): 1 + (its first eight hex digits mod 255), 1 .. 255."""
    var raw = challenge.as_bytes()
    if len(raw) < 8:
        raise Error("ValueError: " + _WORDS + "a challenge is 64 hex digits")
    var v = 0
    for i in range(8):  # small-loop(eight hex digits)
        var c = Int(raw[i])
        var d = c - 48 if c <= 57 else c - 87
        v = v * 16 + d
    return 1 + v % 255


def _response_commitment(nonce: String, challenge: String, bump: Int, lanes: List[String],
                         digests: List[String]) -> String:
    var t = String(CHALLENGE_FORMAT) + "-response\nnonce " + nonce + "\nchallenge " + challenge + "\nbump "
    t += String(bump) + "\n"
    for k in range(len(lanes)):  # small-loop(the answered lanes)
        t += "lane " + lanes[k] + " " + digests[k] + "\n"
    return sha256_hex_text(t)


def verify_challenge(doc_path: String, c_a: String, c_b: String) raises -> String:
    """The old --challenge DOC --challenge-from C_A C_B: DOC's lanes run again tampered by the challenge's bump (a
    fixture neither party chose and nobody could know before both commitments were published), the answers appended to
    DOC ("challenge": its two commitments, the challenge, the bump, each lane's digest) and the SECOND commitment (over
    the response and DOC's nonce) printed and written to DOC.challenge.commitment."""
    var a = _published(c_a)
    var b = _published(c_b)
    var doc = JsonDoc()
    var root = _parse_document(_read_text(doc_path), doc, doc_path)
    var cells = _cells_of(doc, root)
    if len(cells) == 0:
        raise Error("ValueError: " + _WORDS + doc_path + " holds no lanes to answer the challenge with")
    var challenge = challenge_of(a, b)
    var bump = verify_challenge_bump(challenge)
    var names = String("")
    for k in range(len(cells)):  # small-loop(the document's lanes)
        if k > 0:
            names += ","
        names += cells[k][0]
    # lane w872: each lane's word is chosen against DOC's own digests, so an answer repeats a published digest only where
    # no input moves it, and two parties whose documents agree move the same word
    var published = Dict[String, String]()
    for k in range(len(cells)):  # small-loop(the document's lanes)
        published[cells[k][0].copy()] = cells[k][2].copy()
    var r = VerifyRun()
    r.requested = _csv(names)
    r.tamper = True
    r.bump = bump
    r.lanes = verify_select(r.requested, String(""), False, r.units)
    var before = List[String](capacity=len(r.lanes))
    for i in range(len(r.lanes)):  # small-loop(the answered lanes)
        before.append(published.get(verify_lane_name(r.lanes[i]), String("")))
    r.outcomes = verify_outcomes_tampered(r.lanes, bump, before)
    var lanes = List[String]()
    var digests = List[String]()
    var node = json_add_object(doc)
    var from_node = json_add_array(doc)
    json_push(doc, from_node, json_add_string(doc, a))
    json_push(doc, from_node, json_add_string(doc, b))
    json_put(doc, node, String("from"), from_node)
    json_put(doc, node, String("challenge"), json_add_string(doc, challenge))
    json_put(doc, node, String("bump"), json_add_int(doc, bump))
    var answers = json_add_array(doc)
    var lane_names = verify_lane_names()  # the table split once (audit-move-b: was once per lane)
    for i in range(len(r.lanes)):  # small-loop(the answered lanes)
        var name = lane_names[r.lanes[i]].copy()
        lanes.append(name.copy())
        digests.append(r.outcomes[i].digest.copy())
        var row = json_add_object(doc)
        json_put(doc, row, String("lane"), json_add_string(doc, name))
        json_put(doc, row, String("digest"), json_add_string(doc, r.outcomes[i].digest))
        json_push(doc, answers, row)
    json_put(doc, node, String("responses"), answers)
    json_put(doc, root, String("challenge"), node)
    var second = _response_commitment(json_string(doc, json_member(doc, root, String("nonce"))), challenge, bump, lanes,
                                      digests)
    json_put(doc, node, String("commitment"), json_add_string(doc, second))
    _write_text(doc_path, _doc_text(doc, root))
    _write_text(doc_path + ".challenge.commitment", second + "\n")
    var lines = List[String]()
    lines.append(second)
    return _answer(lines, EXIT_VERIFIED, String(""))


def _challenge_check(doc: JsonDoc, root: Int, published: String) raises -> String:
    """A document's challenge response against its published second line: MATCH, MISMATCH or ABSENT."""
    var node = json_member(doc, root, String("challenge"))
    if node < 0:
        return String("ABSENT")
    var lanes = List[String]()
    var digests = List[String]()
    var answers = json_member(doc, node, String("responses"))
    for i in range(json_count(doc, answers)):  # small-loop(the answered lanes)
        var row = json_item(doc, answers, i)
        lanes.append(json_string(doc, json_member(doc, row, String("lane"))))
        digests.append(json_string(doc, json_member(doc, row, String("digest"))))
    var bump_node = json_member(doc, node, String("bump"))
    var bump = Int(atol(doc.text[bump_node])) if bump_node >= 0 else 0
    var again = _response_commitment(json_string(doc, json_member(doc, root, String("nonce"))),
                                     json_string(doc, json_member(doc, node, String("challenge"))), bump, lanes, digests)
    return String("MATCH") if again == published else String("MISMATCH")


def verify_compare(a_path: String, b_path: String, commitment_a: String, commitment_b: String,
                   challenge_a: String, challenge_b: String, as_json: Bool) raises -> String:
    """The old --compare A B: DIFF TWO EVIDENCE DOCUMENTS with this library out of the loop (it runs nothing). Every
    cell: AGREE (the same digest), DIFFER, or INCOMPARABLE (in one document only, or without a digest on a side: never
    a match); the two provenance blocks side by side and whether the machines differ (another column or vendor); each
    published commitment (and challenge line) checked against its document: a comparison without them is labelled the
    weaker result. Exit 1 when a cell differs or a published line does not match its document, else 0."""
    var ad = JsonDoc()
    var ar = _parse_document(_read_text(a_path), ad, a_path)
    var bd = JsonDoc()
    var br = _parse_document(_read_text(b_path), bd, b_path)
    var a_cells = _cells_of(ad, ar)
    var b_cells = _cells_of(bd, br)
    var agree = 0
    var differ = 0
    var incomparable = 0
    var lines = List[String]()
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(EVIDENCE_FORMAT) + "-comparison"))
    var rows = json_add_array(doc)
    # the second document's cells by lane name, its first cell of a name (audit-move-b: each cell of the first
    # document scanned all of the second's: N x N string compares)
    var b_at = Dict[String, Int]()
    for j in range(len(b_cells)):  # small-loop(the second document's cells, once)
        if b_cells[j][0] not in b_at:
            b_at[b_cells[j][0]] = j
    for i in range(len(a_cells)):  # small-loop(the first document's cells)
        var found = b_at.get(a_cells[i][0], -1)
        var word = String("INCOMPARABLE")
        var other = String("")
        if found >= 0:
            other = b_cells[found][2].copy()
            if a_cells[i][2].byte_length() > 0 and other.byte_length() > 0:
                word = String("AGREE") if a_cells[i][2] == other else String("DIFFER")
        if word == "AGREE":
            agree += 1
        elif word == "DIFFER":
            differ += 1
            lines.append(String("DIFFER  ") + a_cells[i][0] + "  " + a_cells[i][2] + "  " + other)
        else:
            incomparable += 1
        var row = json_add_object(doc)
        json_put(doc, row, String("lane"), json_add_string(doc, a_cells[i][0]))
        json_put(doc, row, String("a"), json_add_string(doc, a_cells[i][2]))
        json_put(doc, row, String("b"), json_add_string(doc, other))
        json_put(doc, row, String("verdict"), json_add_string(doc, word))
        json_push(doc, rows, row)
    # the first document's lane names, once (2026-12-16: each cell of the second document scanned all of the first's,
    # the N x N compares the loop above had dropped)
    var a_names = Dict[String, Int]()
    for i in range(len(a_cells)):  # small-loop(the first document's cells, once)
        a_names[a_cells[i][0]] = i
    for j in range(len(b_cells)):  # small-loop(the second document's cells): those only it holds
        if b_cells[j][0] not in a_names:
            incomparable += 1
            var row = json_add_object(doc)
            json_put(doc, row, String("lane"), json_add_string(doc, b_cells[j][0]))
            json_put(doc, row, String("a"), json_add_string(doc, String("")))
            json_put(doc, row, String("b"), json_add_string(doc, b_cells[j][2]))
            json_put(doc, row, String("verdict"), json_add_string(doc, String("INCOMPARABLE")))
            json_push(doc, rows, row)
    json_put(doc, root, String("cells"), rows)
    var words: List[String] = [String("version"), String("schema_hash"), String("numeric_mode"), String("column"),
                               String("vendor"), String("platform")]
    var side = json_add_object(doc)
    lines.append(String("provenance            A | B"))
    for k in range(len(words)):  # small-loop(the provenance words)
        var pa = _prov_word(ad, ar, words[k])
        var pb = _prov_word(bd, br, words[k])
        var pair = json_add_array(doc)
        json_push(doc, pair, json_add_string(doc, pa))
        json_push(doc, pair, json_add_string(doc, pb))
        json_put(doc, side, words[k], pair)
        lines.append(String("  ") + words[k] + ": " + pa + " | " + pb)
    json_put(doc, root, String("provenance"), side)
    var different = (_prov_word(ad, ar, String("column")) != _prov_word(bd, br, String("column"))
                     or _prov_word(ad, ar, String("vendor")) != _prov_word(bd, br, String("vendor")))
    json_put(doc, root, String("machines_differ"), json_add_bool(doc, different))
    lines.append(String("the two documents come from ") + (String("different columns or vendors") if different
                 else String("the same column and vendor: this comparison says nothing across hardware")))
    var bad = False
    var checks = json_add_object(doc)
    var labels: List[String] = [String("commitment_a"), String("commitment_b"), String("challenge_commitment_a"),
                                String("challenge_commitment_b")]
    var given: List[String] = [commitment_a.copy(), commitment_b.copy(), challenge_a.copy(), challenge_b.copy()]
    var weaker = False
    for k in range(4):  # small-loop(the four published lines)
        if given[k].byte_length() == 0:
            weaker = True
            json_put(doc, checks, labels[k], json_add_string(doc, String("NOT GIVEN")))
            continue
        var published = _published(given[k])
        var word = String("")
        if k == 0:
            word = String("MATCH") if commitment_of(ad, ar) == published else String("MISMATCH")
        elif k == 1:
            word = String("MATCH") if commitment_of(bd, br) == published else String("MISMATCH")
        elif k == 2:
            word = _challenge_check(ad, ar, published)
        else:
            word = _challenge_check(bd, br, published)
        if word != "MATCH":
            bad = True
        json_put(doc, checks, labels[k], json_add_string(doc, word))
        lines.append(labels[k] + ": " + word)
    json_put(doc, root, String("commitments"), checks)
    if weaker:
        lines.append(String("weaker result: not every commitment and challenge line was given, so the order of the "
            + "exchange and the execution behind each document are not proven"))
    var code = EXIT_MISMATCH if differ > 0 or bad else EXIT_VERIFIED
    json_put(doc, root, String("agree"), json_add_int(doc, agree))
    json_put(doc, root, String("differ"), json_add_int(doc, differ))
    json_put(doc, root, String("incomparable"), json_add_int(doc, incomparable))
    json_put(doc, root, String("weaker"), json_add_bool(doc, weaker))
    json_put(doc, root, String("exit"), json_add_int(doc, code))
    var text = _doc_text(doc, root)
    lines.append(String("cells: ") + String(agree) + " agree, " + String(differ) + " differ, " + String(incomparable)
        + " incomparable")
    if as_json:
        lines = List[String]()
        lines.append(text)
    return _answer(lines, code, text)


# ---------------------------------------------------------------- report, env, check-fixture, install-reference


def verify_report(as_json: Bool) raises -> String:
    """The old --report (the identity ledger shipped beside the reference table): the references this library carries
    (compiled into its verify table from core/verify_references.json), the lanes they back and the lanes OWED, the
    schema the table was generated for (and whether it is this library's), and the rule they were admitted by. Runs
    nothing."""
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(EVIDENCE_FORMAT) + "-ledger"))
    json_put(doc, root, String("provenance"), _provenance(doc))
    json_put(doc, root, String("table_matches_library"), json_add_bool(doc, verify_table_schema_hash() == SCHEMA_HASH))
    json_put(doc, root, String("admission"), json_add_string(doc, String(
        "references are recorded only from an identical library of the CPU column, from a run of this schema, never "
        + "from a failing column (tools/ops/gen_verify_table.py --record; --new-version when a version changes the "
        + "bits on purpose, every column together); every GPU column is checked against them in the release's one "
        + "verification")))
    var backed = json_add_array(doc)
    var owed = json_add_array(doc)
    var n_backed = 0
    var n_owed = 0
    # sub-lane split-verify: names, kinds and references from the front's index (was: every lane built to read them)
    var names = verify_lane_names()
    for k in range(verify_index_lane_count()):  # small-loop(the table's lanes: their references, nothing run)
        var expected = verify_lane_expected(k)
        var row = json_add_object(doc)
        json_put(doc, row, String("lane"), json_add_string(doc, names[k]))
        json_put(doc, row, String("kind"), json_add_int(doc, verify_lane_kind(k)))
        if expected.byte_length() > 0:
            json_put(doc, row, String("reference"), json_add_string(doc, expected))
            json_push(doc, backed, row)
            n_backed += 1
        else:
            json_push(doc, owed, row)
            n_owed += 1
    json_put(doc, root, String("references"), backed)
    json_put(doc, root, String("owed"), owed)
    var text = _doc_text(doc, root)
    var lines = List[String]()
    if as_json:
        lines.append(text)
    else:
        lines.append(_env_line())
        var table_schema = verify_table_schema_hash()
        lines.append(String("verify table of schema ") + String(table_schema) + (String(" (this library's)")
                     if table_schema == SCHEMA_HASH else String(" (NOT this library's: regenerate it)")))
        lines.append(String("verify tables: ") + verify_data_seal_words() + ", index sha256 " + verify_data_digest())
        lines.append(String(n_backed) + " lanes backed by a recorded reference, " + String(n_owed) + " OWED")
    return _answer(lines, EXIT_VERIFIED, text)


def verify_env(as_json: Bool) raises -> String:
    """The old `env`: what this library is, without running anything: its version, its numeric mode and how that is
    established (a C library is built for one mode), its column and vendor, the schema it serves and its verify
    table's, the number of lanes. Nothing is fitted, no device is touched."""
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(EVIDENCE_FORMAT) + "-env"))
    json_put(doc, root, String("provenance"), _provenance(doc))
    json_put(doc, root, String("mode_source"), json_add_string(doc, String(
        "this library's build: a core library is built for one numeric mode")))
    json_put(doc, root, String("lanes"), json_add_int(doc, verify_index_lane_count()))
    var text = _doc_text(doc, root)
    var lines = List[String]()
    if as_json:
        lines.append(text)
    else:
        lines.append(_env_line())
        lines.append(String("numeric mode established by: this library's build (one mode per core library)"))
        lines.append(String("verify lanes: ") + String(verify_index_lane_count()) + " (table schema "
            + String(verify_table_schema_hash()) + ")")
        lines.append(String("verify tables: ") + verify_data_seal_words() + ", index sha256 " + verify_data_digest())
    return _answer(lines, EXIT_VERIFIED, text)


def lane_input_bytes(k: Int) raises -> List[UInt8]:
    """Lane k's INPUT BYTES, rebuilt from the verify table in one canonical stream (check-fixture hashes it, a
    conformance bundle ships it): a header line per part, then its little-endian bytes. An estimator lane's fixture (X,
    y and class codes as float32 / int32; a text fixture's bytes and int64 lengths), a function lane's arrays (key,
    dtype, int64 extents, bytes), every call's and make's given arrays (a ramp array as its rule word and shape: the
    core fills it), the lane's files. (Sub-lane split-verify: built by the table that holds the lane,
    core/verify_run.mojo `verify_input_bytes`, the same statements; asked through core/core_verify.mojo
    `verify_lane_input`.)"""
    return verify_lane_input(k)


def _lane_input_digest(k: Int) raises -> String:
    """Lane k's input bytes (`lane_input_bytes`) hashed."""
    var bytes = lane_input_bytes(k)
    var h = Sha256()
    h.update_list(bytes)
    return h.hexdigest()


def verify_check_fixture(expect_path: String, as_json: Bool) raises -> String:
    """The old `check-fixture`: no fit, no device call. Every lane's input bytes rebuilt from the verify table and
    hashed (one SHA-256 per lane, one over all in lane order); with `expect_path` (another install's check-fixture JSON
    answer or its report) every lane's input hash compared, so a comparison of digests across machines is known to
    hash the same input bytes. Exit 0 (all equal or nothing to compare), 1 (an input differs)."""
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(CHECK_FIXTURE_FORMAT)))
    json_put(doc, root, String("provenance"), _provenance(doc))
    var rows = json_add_object(doc)
    var all = Sha256()
    var names = List[String]()
    var hashes = List[String]()
    var lane_names = verify_lane_names()  # the table split once (audit-move-b: was once per lane)
    for k in range(verify_index_lane_count()):  # small-loop(the table's lanes: their inputs hashed, nothing run)
        var name = lane_names[k].copy()
        var d = _lane_input_digest(k)
        all.update_text(name + " " + d + "\n")
        json_put(doc, rows, name, json_add_string(doc, d))
        names.append(name^)
        hashes.append(d^)
    json_put(doc, root, String("inputs"), rows)
    var total = all.hexdigest()
    json_put(doc, root, String("all"), json_add_string(doc, total))
    var lines = List[String]()
    var code = EXIT_VERIFIED
    if expect_path.byte_length() > 0:
        var ed = JsonDoc()
        var er = json_parse(ed, _text_list(_read_text(expect_path)))
        var report = json_member(ed, er, String("report"))
        if report >= 0:
            er = report
        if json_string(ed, json_member(ed, er, String("format"))) != CHECK_FIXTURE_FORMAT:
            raise Error("ValueError: " + _WORDS + expect_path + " is not a check-fixture answer")
        var theirs = json_member(ed, er, String("inputs"))
        var differ = 0
        var missing = 0
        for k in range(len(names)):  # small-loop(the lanes)
            var other = json_string(ed, json_member(ed, theirs, names[k]))
            if other.byte_length() == 0:
                missing += 1
            elif other != hashes[k]:
                differ += 1
                lines.append(String("INPUT DIFFERS  ") + names[k] + "  " + hashes[k] + "  " + other)
        json_put(doc, root, String("compared_with"), json_add_string(doc, expect_path))
        json_put(doc, root, String("differ"), json_add_int(doc, differ))
        json_put(doc, root, String("missing"), json_add_int(doc, missing))
        if differ > 0:
            code = EXIT_MISMATCH
        lines.append(String("inputs: ") + String(len(names)) + " lanes, " + String(differ) + " differ, "
            + String(missing) + " not in the other install")
    var text = _doc_text(doc, root)
    if as_json:
        lines = List[String]()
        lines.append(text)
    else:
        lines.append(String("all inputs: ") + total)
    return _answer(lines, code, text)


def verify_install_reference(produced_path: String, confirmed_path: String, out_path: String) raises -> String:
    """The old `install-reference PRODUCED CONFIRMED`: a candidate made on the CPU column (the CPU column is recorded
    first) and a confirming document from another column, refused for anything dishonest: not evidence documents,
    another version, schema or table schema (between them or against this library), a fast library, a confirming
    document of the same column, a produced document with a lane that DIFFERS, is UNSTABLE or REFUSED, or a DIVERGENT
    pair (a lane both hold with two digests). Then the RECORD FILE is written to `out_path`: the lines
    `tools/ops/gen_verify_table.py --record` reads (capi/tests/smoke_verify.h's form), so the references are recorded by
    the one recording rule and compiled into the table; the next step is printed for the maintainer."""
    var pd = JsonDoc()
    var pr = _parse_document(_read_text(produced_path), pd, produced_path)
    var cd = JsonDoc()
    var cr = _parse_document(_read_text(confirmed_path), cd, confirmed_path)
    var same: List[String] = [String("version"), String("schema_hash"), String("table_schema_hash")]
    for k in range(len(same)):  # small-loop(the words that must agree)
        var a = _prov_word(pd, pr, same[k])
        if a != _prov_word(cd, cr, same[k]):
            raise Error("ValueError: " + _WORDS + "the two documents differ in " + same[k] + " (" + a + " | "
                + _prov_word(cd, cr, same[k]) + ")")
    if _prov_word(pd, pr, String("schema_hash")) != String(SCHEMA_HASH):
        raise Error("ValueError: " + _WORDS + "the documents are of schema " + _prov_word(pd, pr, String("schema_hash"))
            + " and this library of schema " + String(SCHEMA_HASH))
    if _prov_word(pd, pr, String("numeric_mode")) != "identical" or _prov_word(cd, cr, String("numeric_mode")) != "identical":
        raise Error("ValueError: " + _WORDS + "a reference is installed from identical libraries only")
    if _prov_word(pd, pr, String("column")) != "cpu":
        raise Error("ValueError: " + _WORDS + "the produced document is of the " + _prov_word(pd, pr, String("column"))
            + " column: references are recorded from the CPU column first and every GPU column is checked against them")
    if (_prov_word(cd, cr, String("column")) == "cpu"
            and _prov_word(cd, cr, String("vendor")) == _prov_word(pd, pr, String("vendor"))):
        raise Error("ValueError: " + _WORDS + "the confirming document is of the same column: confirm on another one")
    var produced = _cells_of(pd, pr)
    var confirmed = _cells_of(cd, cr)
    var vc = json_member(pd, json_member(pd, pr, String("provenance")), String("vendor_code"))
    var record = String("capi_smoke: verify column device 1 vendor ") + (pd.text[vc] if vc >= 0 else String("0"))
    record += " mode 1 schema " + _prov_word(pd, pr, String("schema_hash")) + "\n"
    var cells = json_member(pd, pr, String("cells"))
    # the confirming document's cells by lane name, once (audit-move-b: every produced cell scanned every confirming
    # cell); a lane named in several confirming cells keeps all of them, each checked as the scan checked it
    # (a chain: `first_at` the first cell of a name, `next_of` the next cell of the same name, -1 none)
    var first_at = Dict[String, Int]()
    var next_of = List[Int](length=len(confirmed), fill=-1)
    for back in range(len(confirmed)):  # small-loop(the confirming document's cells, once, last to first)
        var j = len(confirmed) - 1 - back
        next_of[j] = first_at.get(confirmed[j][0], -1)
        first_at[confirmed[j][0]] = j
    for i in range(len(produced)):  # small-loop(the produced document's cells)
        var outcome = produced[i][1]
        if outcome == "DIFFERS" or outcome == "UNSTABLE" or outcome == "REFUSED":
            raise Error("ValueError: " + _WORDS + "lane " + produced[i][0] + " is " + outcome + " in the produced "
                + "document: a failing column is never installed")
        var j = first_at.get(produced[i][0], -1)
        while j >= 0:  # small-loop(the confirming cells of this lane: one)
            var at = j
            j = next_of[at]
            if (confirmed[at][2].byte_length() > 0
                    and produced[i][2].byte_length() > 0 and confirmed[at][2] != produced[i][2]):
                raise Error("ValueError: " + _WORDS + "DIVERGENT pair: lane " + produced[i][0] + " is "
                    + produced[i][2] + " on the CPU column and " + confirmed[at][2] + " on the confirming one")
        var c = json_item(pd, cells, i)
        var kind = json_member(pd, c, String("kind"))
        var expected = json_string(pd, json_member(pd, c, String("expected")))
        record += "capi_smoke: verify lane " + produced[i][0] + " kind " + (pd.text[kind] if kind >= 0 else String("0"))
        record += " outcome " + _lower_word(outcome) + " digest "
        record += (produced[i][2] if produced[i][2].byte_length() > 0 else String("-")) + " expected "
        record += (expected if expected.byte_length() > 0 else String("-")) + "\n"
    if out_path.byte_length() == 0:
        raise Error("ValueError: " + _WORDS + "install-reference needs the record file's path (out)")
    _write_text(out_path, record)
    var lines = List[String]()
    lines.append(String("the pair agrees on every lane both hold; the record is ") + out_path)
    lines.append(String("next: python3 tools/ops/gen_verify_table.py --record ") + out_path
        + "   (then rebuild the library: the references are compiled into its verify table)")
    return _answer(lines, EXIT_VERIFIED, String(""))


def verify_identity(lanes_text: String, keep_path: String, repeats: Int, check_only: Bool,
                    as_json: Bool) raises -> String:
    """The old `identity`: the selected lanes (default every lane) of the core verify run `repeats` times against the
    references the library carries (a lane that moves between repeats is UNSTABLE); the local column (the evidence
    document) kept at `keep_path`; the verdict line and the old exit codes. `check_only` (the old --check): resolve the
    verify table and its references and run nothing: exit 0 ready, 5 nothing recorded (3 a fast library)."""
    var lines = List[String]()
    if check_only:
        try:
            verify_ready()
        except error:
            return _refusal_answer(error)
        var recorded = 0
        for k in range(verify_index_lane_count()):  # small-loop(the table's lanes: their references)
            if verify_lane_expected(k).byte_length() > 0:  # the front's index (sub-lane split-verify)
                recorded += 1
        lines.append(_env_line())
        lines.append(String("verify table ready: ") + String(verify_index_lane_count()) + " lanes, " + String(recorded)
            + " with a recorded reference")
        return _answer(lines, EXIT_VERIFIED if recorded > 0 else EXIT_NO_REFERENCE, String(""))
    try:
        var r = run_selection(lanes_text, String(""), False, repeats, False)
        var text = evidence_document(r)
        if keep_path.byte_length() > 0:
            _write_text(keep_path, text)
        var v = verdict_of(_counts_of(r))
        if as_json:
            var t = String('{"local_column": ') + _quoted(keep_path) + ', "verdict": ' + _quoted(v[0])
            t += ', "diff_exit": null, "comparison_exit": ' + String(v[1]) + "}"
            lines.append(t^)
        else:
            lines = _run_lines(r, False)
        return _answer(lines, v[1], text)
    except error:
        return _refusal_answer(error)
