# SPDX-License-Identifier: Apache-2.0
"""THE SINGLE-FAMILY VERIFY COMMANDS AS PROFILES OF THE ONE CORE VERIFY (lane core-verify-commands, 2026-12-07; Andrew:
"everything behind the C interface"): the old package's `python -m mojolearn verify-graph`
(bindings/mojolearn/_verify_graph.py), `verify-distributed-program` (_verify_distributed_program.py) and
`verify-partitioned-program` (_verify_partitioned_program.py) as core bodies every adapter reaches through the generic C
function call (core/verify_commands_entry.mojo, table mojolearn.verify_commands.v1).

ONE MECHANISM: each command's cases are LANES of the core verify (core/schema/verify_lanes.json, generated into
core/verify_table.mojo; the multi-call form, the same_as properties, the analytic oracles, the tamper's call), run by
`verify_outcomes_selected` (core/core_verify.mojo) over the lanes of the command's prefix ("graph.", "distributed.",
"partitioned.") and the family's own schema lanes (Session and Program; DistributedProgram; PartitionedProgram). No
second verify: this file only selects lanes and writes the old commands' report forms, their cross-install comparison
and their printed line and exit code. A case PASSES when its lane ran to its digest with its properties holding
(MATCHED, or OWED while its reference is not yet recorded: the old commands had no recorded reference, so an OWED case
passes as the old case passed); DIFFERS (against the recorded reference or its same_as lane), UNSTABLE or REFUSED fail;
NOT_ON_COLUMN cannot run (graph: cannot_run; the program commands: a case NOT_ON_COLUMN, no failure, as the verify's
own verdict). The old Python commands are protected and stay as they are (the wheel's package does not load
this library).

The report formats are the old ones with "-core" (a core report is never compared with a Python one): graph's cases
are keyed by lane name with their digest as the one output; the program commands' cases a list of {name, status,
digest}. Python's native-runtime audits (python_frames, wrapper_work) have no core counterpart: the core runs no
Python, so a case's `native_calls` is the one word "core".

CARE: a verification tool, once per call; the lanes run as the core verify runs them (the pool, then the serial pass).
"""
from core.core_verify import verify_select, verify_outcomes_selected, verify_lane_find, verify_lane_names
from core.split_verify import VerifyOutcome  # sub-lane split-verify: moved from core/core_verify.mojo
from core.verify_types import (
    VERIFY_OUTCOME_MATCHED, VERIFY_OUTCOME_OWED, VERIFY_OUTCOME_NOT_ON_COLUMN, VERIFY_OUTCOME_WORDS,
)
from core.verify_types import VERIFY_ANSWER_WORDS, VERIFY_ANSWER_WRONG  # 2026-12-14: a lane's answer
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.member_schema_hash import SCHEMA_HASH  # generated; the table's word (split-verify W6)
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, JSON_ARRAY, JSON_STRING, json_parse, json_member, json_kind, json_count, json_item,
    json_string, json_add_object, json_add_array, json_add_string, json_add_bool, json_add_int, json_put, json_push,
    json_write, json_escape_into,
)

comptime _WORDS = "mojolearn verify: "
comptime GRAPH_FORMAT = "mojolearn-graph-verification-core/1"
comptime DISTRIBUTED_FORMAT = "mojolearn-distributed-program-verify-core/1"
comptime PARTITIONED_FORMAT = "mojolearn-partitioned-program-verify-core/1"


def _bytes_text(bytes: List[UInt8]) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _quoted(text: String) raises -> String:
    var out = List[UInt8]()
    json_escape_into(out, text)
    return _bytes_text(out)


def _text_list(text: String) -> List[UInt8]:
    var out = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one report's bytes)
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


def outcome_word(outcome: Int) -> String:
    """VERIFY_OUTCOME_*'s word (core/verify_types.mojo VERIFY_OUTCOME_WORDS)."""
    var all = String(VERIFY_OUTCOME_WORDS)
    var words = all.split("\n")
    if outcome < 0 or outcome >= len(words):
        return String("UNKNOWN")
    var word = String(words[outcome])
    _ = all.byte_length()  # the slices above read it
    return word^


def answer_word(answer: Int) -> String:
    """VERIFY_ANSWER_*'s word (core/verify_types.mojo VERIFY_ANSWER_WORDS: NONE, CORRECT, WRONG, UNJUDGED)."""
    var all = String(VERIFY_ANSWER_WORDS)
    var words = all.split("\n")
    if answer < 0 or answer >= len(words):
        return String("UNKNOWN")
    var word = String(words[answer])
    _ = all.byte_length()  # the slices above read it
    return word^


def _answer(lines: List[String], code: Int, report_text: String) raises -> String:
    """THE ANSWER of a verify command: {"lines": the old printed lines, "exit": the old exit code, "report": ...}."""
    var t = String('{"lines": [')
    for k in range(len(lines)):  # small-loop(the printed lines)
        if k > 0:
            t += ", "
        t += _quoted(lines[k])
    t += '], "exit": ' + String(code) + ', "report": '
    t += report_text if report_text.byte_length() > 0 else String("null")
    t += "}"
    return t^


def profile_lanes(prefix: String, family_lanes: List[String]) raises -> List[Int]:
    """The lanes of a profile: every lane whose name starts with `prefix`, then the family's own schema lanes that this
    library's table holds (one lookup each), in lane order."""
    var picked = verify_select(List[String](), prefix, False, List[String]())
    for i in range(len(family_lanes)):  # small-loop(the family's schema lanes: one or two)
        try:
            var k = verify_lane_find(family_lanes[i])
            var known = False
            for j in range(len(picked)):  # small-loop(the profile's lanes)
                if picked[j] == k:
                    known = True
            if not known:
                picked.append(k)
        except:
            pass  # a table without that lane (its family not served): the profile runs without it
    return picked^


def _case_name(lane: String, prefix: String) -> String:
    """A profile lane's case name: its name without the prefix (a family lane keeps its own name)."""
    if lane.startswith(prefix):
        return String(lane[byte = prefix.byte_length() : lane.byte_length()])
    return lane.copy()


def _passes(o: VerifyOutcome) -> Bool:
    """A profile case passes when its digest MATCHES (or is OWED) and its answer is not WRONG (2026-12-14: the old
    oracle's failure was a refusal; it is the lane's answer now, beside its digest)."""
    return (o.outcome == VERIFY_OUTCOME_MATCHED or o.outcome == VERIFY_OUTCOME_OWED) and o.answer != VERIFY_ANSWER_WRONG


def _failure_text(o: VerifyOutcome) -> String:
    """A failing case's words: the refusal's or the note's, else (a wrong answer) the expectation that does not hold."""
    if o.answer == VERIFY_ANSWER_WRONG and o.answer_text.byte_length() > 0:
        if o.text.byte_length() > 0:
            return o.text + "; answer WRONG: " + o.answer_text
        return String("answer WRONG: ") + o.answer_text
    return o.text.copy()


def _install(mut doc: JsonDoc) raises -> Int:
    """The install block of a core report: version, mode, vendor, column, schema hash."""
    var node = json_add_object(doc)
    json_put(doc, node, String("version"), json_add_string(doc, package_version()))
    json_put(doc, node, String("numeric_mode"), json_add_string(doc, member_used_mode_name(MEMBER_ROUTE_MODE)))
    json_put(doc, node, String("vendor"), json_add_string(doc, member_used_vendor_name(MEMBER_ROUTE_VENDOR)))
    json_put(doc, node, String("column"), json_add_string(doc, String("cpu") if MEMBER_ROUTE_COLUMN_HOST
                                                           else String("gpu")))
    json_put(doc, node, String("schema_hash"), json_add_string(doc, String(SCHEMA_HASH)))
    json_put(doc, node, String("platform"), json_add_string(doc, String("mojolearn-core C library")))
    return node


# ---------------------------------------------------------------- verify-graph


def _graph_side(doc: JsonDoc, root: Int, label: String, mut errors: List[String], mut names: List[String]) raises:
    """One report's half of `compare_reports`: its format, identical mode, case coverage and every case passed; its
    case names appended to `names`."""
    var fm = json_member(doc, root, String("format")) if root >= 0 else -1
    if root < 0 or json_kind(doc, root) != JSON_OBJECT or fm < 0 or json_string(doc, fm) != GRAPH_FORMAT:
        errors.append(label + ": schema or coverage differs")
        return
    var backend = json_member(doc, root, String("backend"))
    var mode = json_member(doc, backend, String("numeric_mode")) if backend >= 0 else -1
    if mode < 0 or doc.text[mode] != "1":
        errors.append(label + ": native identical mode is unproven")
    var cases = json_member(doc, root, String("cases"))
    var expected_cases = json_member(doc, root, String("expected_cases"))
    if cases < 0 or expected_cases < 0 or json_count(doc, cases) != json_count(doc, expected_cases):
        errors.append(label + ": missing or unexpected cases")
        return
    for i in range(json_count(doc, expected_cases)):  # small-loop(the report's cases)
        var name = json_string(doc, json_item(doc, expected_cases, i))
        var row = json_member(doc, cases, name)
        var status = json_member(doc, row, String("status")) if row >= 0 else -1
        if status < 0 or json_string(doc, status) != "passed":
            errors.append(label + ": incomplete " + name)
        names.append(name^)


def _graph_compare(actual_text: String, expected_text: String) raises -> List[String]:
    """`compare_reports(actual, expected)` of the old verify-graph: both of this format, identical mode and the same
    cases, every case passed with its one output digest; then every case's output equal. The errors (none: matched)."""
    var errors = List[String]()
    var ad = JsonDoc()
    var ed = JsonDoc()
    var ar = json_parse(ad, _text_list(actual_text))
    var er = -1
    try:
        er = json_parse(ed, _text_list(expected_text))
    except problem:
        errors.append(String("reference could not be read: ") + String(problem))
        return errors^
    var names = List[String]()
    _graph_side(ad, ar, String("actual"), errors, names)
    var ignored = List[String]()
    _graph_side(ed, er, String("expected"), errors, ignored)
    if len(errors) > 0:
        return errors^
    var a_cases = json_member(ad, ar, String("cases"))
    var e_cases = json_member(ed, er, String("cases"))
    for i in range(len(names)):  # small-loop(the cases)
        var a_row = json_member(ad, a_cases, names[i])
        var e_row = json_member(ed, e_cases, names[i])
        if e_row < 0:
            errors.append(String("missing or unexpected cases: ") + names[i])
            continue
        var a_digest = json_member(ad, a_row, String("digest"))
        var e_digest = json_member(ed, e_row, String("digest"))
        if a_digest < 0 or e_digest < 0 or json_string(ad, a_digest) != json_string(ed, e_digest):
            errors.append(String("output words differ: ") + names[i])
    return errors^


def verify_graph(vendor: String, expect_path: String, out_path: String, as_json: Bool) raises -> String:
    """`python -m mojolearn verify-graph --vendor V [--expect REPORT] [--out PATH] [--json]` (cmd_verify_graph): the
    graph profile's lanes run; the report; exit 0 every case passed, 4 not, 1 when the comparison with `expect_path`
    found errors. `vendor` (the old required --vendor) must name this library's vendor (the old assertion)."""
    var here = member_used_vendor_name(MEMBER_ROUTE_VENDOR)
    if vendor.byte_length() > 0 and vendor != here:
        # the old run_checks asserted the vendor inside its try: every case cannot_run, exit 4; nothing runs
        var refused = List[String]()
        refused.append(String("GRAPH ") + here + " cannot run: --vendor " + vendor + ", and this library's vendor is "
            + here + " exit 4")
        return _answer(refused, 4, String(""))
    var family: List[String] = [String("Session"), String("Program")]
    var lanes = profile_lanes(String("graph."), family)
    var outcomes = verify_outcomes_selected(lanes, 0, 1)
    var lane_names = verify_lane_names()  # the table split once (audit-move-b: was once per lane)
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(GRAPH_FORMAT)))
    var expected_cases = json_add_array(doc)
    var cases = json_add_object(doc)
    var passed = 0
    var failed = 0
    var cannot = 0
    for i in range(len(lanes)):  # small-loop(the profile's lanes)
        var name = lane_names[lanes[i]].copy()
        json_push(doc, expected_cases, json_add_string(doc, name))
        var row = json_add_object(doc)
        var status = String("passed")
        if outcomes[i].outcome == VERIFY_OUTCOME_NOT_ON_COLUMN:
            status = String("cannot_run")
            cannot += 1
        elif _passes(outcomes[i]):
            passed += 1
        else:
            status = String("failed")
            failed += 1
        json_put(doc, row, String("status"), json_add_string(doc, status))
        json_put(doc, row, String("outcome"), json_add_string(doc, outcome_word(outcomes[i].outcome)))
        json_put(doc, row, String("answer"), json_add_string(doc, answer_word(outcomes[i].answer)))
        json_put(doc, row, String("digest"), json_add_string(doc, outcomes[i].digest))
        json_put(doc, row, String("expected"), json_add_string(doc, outcomes[i].expected))
        var said = _failure_text(outcomes[i])
        if said.byte_length() > 0:
            json_put(doc, row, String("error") if status != "passed" else String("note"), json_add_string(doc, said))
        json_put(doc, row, String("native_calls"), json_add_string(doc, String("core")))
        json_put(doc, cases, name, row)
    json_put(doc, root, String("expected_cases"), expected_cases)
    json_put(doc, root, String("cases"), cases)
    var backend = json_add_object(doc)
    json_put(doc, backend, String("vendor"), json_add_string(doc, here))
    json_put(doc, backend, String("numeric_mode"), json_add_int(doc, 1 if member_used_mode_name(MEMBER_ROUTE_MODE)
                                                                == "identical" else 0))
    json_put(doc, backend, String("library"), json_add_string(doc, package_version()))
    json_put(doc, backend, String("schema_hash"), json_add_string(doc, String(SCHEMA_HASH)))
    json_put(doc, root, String("backend"), backend)
    var rc = 0 if failed == 0 and cannot == 0 else 4
    if expect_path.byte_length() > 0:
        var errors = List[String]()
        try:
            errors = _graph_compare(_doc_text(doc, root), _read_text(expect_path))
        except problem:
            errors.append(String("reference could not be read: ") + String(problem))
        var cmp = json_add_object(doc)
        json_put(doc, cmp, String("expected"), json_add_string(doc, expect_path))
        var el = json_add_array(doc)
        for k in range(len(errors)):  # small-loop(the comparison's errors)
            json_push(doc, el, json_add_string(doc, errors[k]))
        json_put(doc, cmp, String("errors"), el)
        json_put(doc, cmp, String("matched"), json_add_bool(doc, len(errors) == 0))
        json_put(doc, root, String("comparison"), cmp)
        if len(errors) > 0 and rc == 0:
            rc = 1
    json_put(doc, root, String("exit_code"), json_add_int(doc, rc))
    var report = _doc_text(doc, root)
    if out_path.byte_length() > 0:
        _write_text(out_path, report)
    var lines = List[String]()
    if as_json:
        lines.append(report)
    else:
        lines.append(String("GRAPH ") + here + " {'passed': " + String(passed) + ", 'failed': " + String(failed)
            + ", 'cannot_run': " + String(cannot) + "} exit " + String(rc))
    return _answer(lines, rc, report)


# ---------------------------------------------------------------- verify-distributed-program / -partitioned-program


def _program_compare(report_text: String, expected_text: String, format: String) raises -> List[Tuple[String, Bool]]:
    """`compare(report, expected)` of the old program commands: each passing case's digest against the same case of
    `expected`: (name, matched). ValueError when `expected` is not comparable (wrong format, no passing case in
    common)."""
    var ad = JsonDoc()
    var ar = json_parse(ad, _text_list(report_text))
    var ed = JsonDoc()
    var er = json_parse(ed, _text_list(expected_text))
    var fm = json_member(ed, er, String("format"))
    if json_kind(ed, er) != JSON_OBJECT or fm < 0 or json_string(ed, fm) != format:
        raise Error("ValueError: reference report has the wrong format")
    var wanted_names = List[String]()
    var wanted_digests = List[String]()
    var e_cases = json_member(ed, er, String("cases"))
    for i in range(json_count(ed, e_cases) if e_cases >= 0 else 0):  # small-loop(the reference's cases)
        var c = json_item(ed, e_cases, i)
        var st = json_member(ed, c, String("status"))
        if st >= 0 and json_string(ed, st) == "PASS":
            wanted_names.append(json_string(ed, json_member(ed, c, String("name"))))
            var d = json_member(ed, c, String("digest"))
            wanted_digests.append(json_string(ed, d) if d >= 0 else String(""))
    var rows = List[Tuple[String, Bool]]()
    var a_cases = json_member(ad, ar, String("cases"))
    for i in range(json_count(ad, a_cases) if a_cases >= 0 else 0):  # small-loop(this run's cases)
        var c = json_item(ad, a_cases, i)
        var st = json_member(ad, c, String("status"))
        if st < 0 or json_string(ad, st) != "PASS":
            continue
        var name = json_string(ad, json_member(ad, c, String("name")))
        for j in range(len(wanted_names)):  # small-loop(the reference's passing cases)
            if wanted_names[j] == name:
                var d = json_member(ad, c, String("digest"))
                rows.append((name.copy(), d >= 0 and json_string(ad, d) == wanted_digests[j]))
    if len(rows) == 0:
        raise Error("ValueError: reference contains no comparable passing cases")
    return rows^


def verify_program_profile(which: String, expect_path: String, out_path: String) raises -> String:
    """`python -m mojolearn verify-distributed-program --output PATH [--compare REF]` (which "distributed") and
    `verify-partitioned-program` (which "partitioned"): the profile's lanes run on device 0; the report (status PASS
    when every case passed and, with a reference, every comparable case MATCHED; else FAIL with its failure) written to
    `out_path`; the printed line {status, cases, evidence, failure}; exit 1 on FAIL."""
    if which != "distributed" and which != "partitioned":
        raise Error("ValueError: " + _WORDS + "the program profile is 'distributed' or 'partitioned', got '" + which
            + "'")
    if out_path.byte_length() == 0:
        raise Error("ValueError: " + _WORDS + "verify-" + which + "-program: --output is required")
    var format = String(DISTRIBUTED_FORMAT) if which == "distributed" else String(PARTITIONED_FORMAT)
    var prefix = which + "."
    var family: List[String] = [String("DistributedProgram") if which == "distributed"
                                else String("PartitionedProgram")]
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, format))
    json_put(doc, root, String("install"), _install(doc))
    json_put(doc, root, String("device"), json_add_int(doc, 0))
    var cases = json_add_array(doc)
    var failure = String("")
    var names = List[String]()
    var statuses = List[String]()
    try:
        var lanes = profile_lanes(prefix, family)
        var outcomes = verify_outcomes_selected(lanes, 0, 1)
        var lane_names = verify_lane_names()  # the table split once (audit-move-b: was once per lane)
        for i in range(len(lanes)):  # small-loop(the profile's lanes)
            var name = _case_name(lane_names[lanes[i]], prefix)
            var ok = _passes(outcomes[i])
            # A lane that cannot run on this library's column (NOT_ON_COLUMN: a gpu_only lane on the CPU column, such
            # as distributed.optimizer_resident) is no failure, as in the verify's own verdict
            # (core/verify_documents.mojo `verdict_of`); its case says NOT_ON_COLUMN with the verify's words, never PASS.
            # Before (2026-12-08 to 2026-12-16) it was FAIL, so verify-distributed-program failed on every CPU install.
            var absent = outcomes[i].outcome == VERIFY_OUTCOME_NOT_ON_COLUMN
            var status = String("PASS") if ok else (String("NOT_ON_COLUMN") if absent else String("FAIL"))
            var node = json_add_object(doc)
            json_put(doc, node, String("name"), json_add_string(doc, name))
            json_put(doc, node, String("status"), json_add_string(doc, status))
            json_put(doc, node, String("digest"), json_add_string(doc, outcomes[i].digest))
            json_put(doc, node, String("outcome"), json_add_string(doc, outcome_word(outcomes[i].outcome)))
            json_put(doc, node, String("answer"), json_add_string(doc, answer_word(outcomes[i].answer)))
            json_put(doc, node, String("expected"), json_add_string(doc, outcomes[i].expected))
            var said = _failure_text(outcomes[i])
            if said.byte_length() > 0:
                json_put(doc, node, String("error") if status == "FAIL" else String("note"), json_add_string(doc, said))
            json_push(doc, cases, node)
            names.append(name.copy())
            statuses.append(status.copy())
            if status == "FAIL" and failure.byte_length() == 0:
                failure = name + ": " + outcome_word(outcomes[i].outcome) + " " + said
        json_put(doc, root, String("cases"), cases)
        if failure.byte_length() == 0 and expect_path.byte_length() > 0:
            var rows = _program_compare(_doc_text(doc, root), _read_text(expect_path), format)
            var cross = json_add_array(doc)
            for k in range(len(rows)):  # small-loop(the compared cases)
                var r = json_add_object(doc)
                json_put(doc, r, String("name"), json_add_string(doc, rows[k][0]))
                json_put(doc, r, String("status"), json_add_string(doc, String("MATCH") if rows[k][1]
                                                                    else String("DIFFER")))
                json_push(doc, cross, r)
                if not rows[k][1] and failure.byte_length() == 0:
                    failure = String("cross-install identity mismatch: ") + rows[k][0]
            json_put(doc, root, String("cross_install"), cross)
    except problem:
        failure = String(problem)
        if json_member(doc, root, String("cases")) < 0:
            json_put(doc, root, String("cases"), cases)
    json_put(doc, root, String("status"), json_add_string(doc, String("PASS") if failure.byte_length() == 0
                                                           else String("FAIL")))
    if failure.byte_length() > 0:
        var f = json_add_object(doc)
        json_put(doc, f, String("message"), json_add_string(doc, failure))
        json_put(doc, root, String("failure"), f)
    var report = _doc_text(doc, root)
    _write_text(out_path, report)
    var line = String('{"status": ') + _quoted(String("PASS") if failure.byte_length() == 0 else String("FAIL"))
    line += ', "cases": ['
    for k in range(len(names)):  # small-loop(the cases)
        if k > 0:
            line += ", "
        line += '{"name": ' + _quoted(names[k]) + ', "status": ' + _quoted(statuses[k]) + "}"
    line += '], "evidence": ' + _quoted(out_path) + ', "failure": '
    line += _quoted(failure) if failure.byte_length() > 0 else String("null")
    line += "}"
    var lines = List[String]()
    lines.append(line^)
    return _answer(lines, 0 if failure.byte_length() == 0 else 1, report)
