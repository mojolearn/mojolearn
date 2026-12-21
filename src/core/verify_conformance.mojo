# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CONFORMANCE BUNDLES OF THE CORE VERIFY (lane core-verify-commands, 2026-12-07; Andrew: "everything behind the C
interface"): the old package's `python -m mojolearn conformance export | validate | diff`
(bindings/mojolearn/_conformance.py, docs/CONFORMANCE.md) as core bodies every adapter reaches through the generic C
function call (core/verify_commands_entry.mojo, table mojolearn.verify_commands.v1). The old bundle packaged the pinned
k-means fixture's identity-trace card (its stages' bytes and FNV-1a64 checksums) for an external implementation; the
core's identity claim is its verify's lanes, so a CORE BUNDLE packages them: one MECHANISM, the core verify's lanes and
digests (no second card, no second comparator).

A BUNDLE DIRECTORY (format mojolearn.core-conformance-bundle.v1):
  bundle.json    the profile (version, schema hash, table schema hash: what an implementation must match), the
                 producing run's provenance, the digest rule, and one row per lane in lane order: seq, lane, kind, its
                 input file and that file's SHA-256, its recorded reference ("" OWED), this run's digest and outcome
  inputs/        one file per lane: its input bytes in the core's canonical stream (core/verify_documents.mojo
                 `lane_input_bytes`)
  manifest.json  every other file of the bundle with its SHA-256 and size (the audit-integrity layer)
An implementation answers with an IMPLEMENTATION REPORT (format mojolearn.core-implementation-report.v1): its profile
(the bundle's), its provenance (a non-empty `implementation` word) and `lanes` {lane: digest}.

  export    run every lane on this library's column (an identical library; `from_document`: from an evidence
            document already made, nothing run) and write the bundle into `out` (an empty or new directory; `force`
            writes into a non-empty one)
  validate  without a report: every manifest file present and SHA-256-clean, every lane's input file listed and of its
            stated hash, every lane with a digest; with a report: graded lane by lane against the bundle (the lane's
            reference, else the producing run's digest): CONFORMANT, NOT CONFORMANT AT <lane>, MISSING LANE; a profile
            mismatch or a report without provenance refuses before any digest is compared (COULD NOT JUDGE)
  diff      the first divergence in lane order between the bundle and a report (or, `self`, between the bundle's run
            digests and its references: the corruption witness); `all` lists every one. RESULT: IDENTICAL / DIVERGENT

Exit codes are the old ones: 0 PASS / IDENTICAL, 1 FAIL / DIVERGENT, 2 COULD NOT JUDGE (usage, unreadable input, a
refused report). The old Python command is protected and stays as it is.

CARE: a verification tool, once per call; files of a few kilobytes per lane. Nothing here is in a loop of the product.
"""
from std.os import mkdir, listdir
from std.os.path import exists, isdir
from core.core_verify import verify_lane_names, verify_lane_kind
# the index (lane w591: run-time data, core/verify_data.mojo; was the generated core/verify_table.mojo's constants)
from core.verify_data import verify_index_lane_count, verify_table_schema_hash, verify_lane_expected
from core.verify_documents import (
    run_selection, evidence_document, lane_input_bytes, EXIT_VERIFIED, EXIT_MISMATCH, EXIT_USAGE, EVIDENCE_FORMAT,
)
from core.verify_profiles import outcome_word
from core.member_schema_hash import SCHEMA_HASH  # generated; the table's word (split-verify W6)
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.sha256 import sha256_hex
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, JSON_ARRAY, JSON_STRING, json_parse, json_member, json_kind, json_count, json_item,
    json_string, json_add_object, json_add_array, json_add_string, json_add_int, json_put, json_push, json_write,
    json_escape_into,
)

comptime _WORDS = "mojolearn conformance: "
comptime BUNDLE_FORMAT = "mojolearn.core-conformance-bundle.v1"
comptime REPORT_FORMAT = "mojolearn.core-implementation-report.v1"
comptime MANIFEST_FORMAT = "mojolearn.core-conformance-manifest.v1"
comptime DIGEST_RULE = ("a lane's digest is the core's: an estimator lane's fitted state by core/member_digest.mojo "
                        + "member_digest_hex, a call's or a function's RESULT by result_digest_hex (SHA-256 of the "
                        + "canonical digest text), 64 lowercase hex digits")


def _bytes_text(bytes: List[UInt8]) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _quoted(text: String) raises -> String:
    var out = List[UInt8]()
    json_escape_into(out, text)
    return _bytes_text(out)


def _text_list(text: String) -> List[UInt8]:
    var out = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one file's bytes)
        out.append(view[i])
    return out^


def _write_bytes(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def _read_bytes(path: String) raises -> List[UInt8]:
    var out = List[UInt8]()
    with open(path, "r") as fh:
        var body = fh.read_bytes()
        for i in range(len(body)):  # small-loop(one bundle file's bytes)
            out.append(body[i])
    return out^


def _doc_bytes(doc: JsonDoc, root: Int) raises -> List[UInt8]:
    var dst = List[UInt8]()
    json_write(doc, root, dst)
    dst.append(UInt8(10))
    return dst^


def _answer(lines: List[String], code: Int) raises -> String:
    var t = String('{"lines": [')
    for k in range(len(lines)):  # small-loop(the printed lines)
        if k > 0:
            t += ", "
        t += _quoted(lines[k])
    t += '], "exit": ' + String(code) + ', "report": null}'
    return t^


def _safe(name: String) -> String:
    var out = String("")
    for b in name.as_bytes():  # small-loop(one lane name's bytes)
        var c = Int(b)
        if (c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122):
            out += chr(c)
        else:
            out += "_"
    return out^


def _pad4(k: Int) -> String:
    var t = String(k)
    while t.byte_length() < 4:  # small-loop(at most three zeros)
        t = "0" + t
    return t^


def _is_hex64(text: String) -> Bool:
    var raw = text.as_bytes()
    if len(raw) != 64:
        return False
    for i in range(64):  # small-loop(one digest's digits)
        var c = Int(raw[i])
        if not ((c >= 48 and c <= 57) or (c >= 97 and c <= 102)):
            return False
    return True


def _parse_file(path: String, mut doc: JsonDoc) raises -> Int:
    return json_parse(doc, _read_bytes(path))


# ---------------------------------------------------------------- export


def conformance_export(out_dir: String, from_document: String, force: Bool) raises -> String:
    """`conformance export OUT [--from-card CARD] [--force]` over the core verify's lanes (module note)."""
    var lines = List[String]()
    if out_dir.byte_length() == 0:
        lines.append(String("conformance export: the bundle directory is required"))
        return _answer(lines, EXIT_USAGE)
    if exists(out_dir) and not isdir(out_dir):
        lines.append(String("conformance export: ") + out_dir + " exists and is not a directory")
        return _answer(lines, EXIT_USAGE)
    if isdir(out_dir) and len(listdir(out_dir)) > 0 and not force:
        lines.append(String("conformance export: ") + out_dir + " is not empty (force writes into it)")
        return _answer(lines, EXIT_USAGE)
    # the run's cells: this library's run, or an evidence document already made
    var ed = JsonDoc()
    var er = -1
    if from_document.byte_length() > 0:
        er = _parse_file(from_document, ed)
        if json_string(ed, json_member(ed, er, String("format"))) != EVIDENCE_FORMAT:
            lines.append(String("conformance export: ") + from_document + " is not a " + String(EVIDENCE_FORMAT)
                + " document")
            return _answer(lines, EXIT_USAGE)
    else:
        var run = run_selection(String(""), String(""), False, 1, False)
        er = json_parse(ed, _text_list(evidence_document(run)))
    var cells = json_member(ed, er, String("cells"))
    if not isdir(out_dir):
        mkdir(out_dir, 0o755)
    if not isdir(out_dir + "/inputs"):
        mkdir(out_dir + "/inputs", 0o755)
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(BUNDLE_FORMAT)))
    var profile = json_add_object(doc)
    json_put(doc, profile, String("version"), json_add_string(doc, package_version()))
    json_put(doc, profile, String("schema_hash"), json_add_string(doc, String(SCHEMA_HASH)))
    json_put(doc, profile, String("table_schema_hash"), json_add_string(doc, String(verify_table_schema_hash())))
    json_put(doc, root, String("profile"), profile)
    var prov = json_member(ed, er, String("provenance"))
    var prov_bytes = List[UInt8]()
    if prov >= 0:
        json_write(ed, prov, prov_bytes)
    json_put(doc, root, String("provenance_text"), json_add_string(doc, _bytes_text(prov_bytes)))
    json_put(doc, root, String("digest_rule"), json_add_string(doc, String(DIGEST_RULE)))
    var rows = json_add_array(doc)
    var files = List[String]()
    # audit-move-b: the names table split once (was once per lane) and the run's cells indexed by lane name once
    # (every lane scanned every cell: N x N member lookups); a name given twice keeps its last cell, as the scan did
    var lane_names = verify_lane_names()
    var cell_of = Dict[String, Int]()
    for j in range(json_count(ed, cells)):  # small-loop(the run's cells, once)
        cell_of[json_string(ed, json_member(ed, json_item(ed, cells, j), String("lane")))] = j
    var lane_count = verify_index_lane_count()
    for k in range(lane_count):  # driver-loop: over the table's lanes (one input file each)
        var name = lane_names[k].copy()
        var rel = String("inputs/") + _pad4(k) + "-" + _safe(name) + ".bin"
        var bytes = lane_input_bytes(k)
        _write_bytes(out_dir + "/" + rel, bytes)
        files.append(rel.copy())
        var digest = String("")
        var outcome = String("")
        var j = cell_of.get(name, -1)
        if j >= 0:
            var c = json_item(ed, cells, j)
            digest = json_string(ed, json_member(ed, c, String("digest")))
            outcome = json_string(ed, json_member(ed, c, String("outcome")))
        var row = json_add_object(doc)
        json_put(doc, row, String("seq"), json_add_int(doc, k))
        json_put(doc, row, String("lane"), json_add_string(doc, name))
        json_put(doc, row, String("kind"), json_add_int(doc, verify_lane_kind(k)))
        json_put(doc, row, String("input"), json_add_string(doc, rel))
        json_put(doc, row, String("input_sha256"), json_add_string(doc, sha256_hex(bytes)))
        json_put(doc, row, String("expected"), json_add_string(doc, verify_lane_expected(k)))  # the front's index (sub-lane split-verify)
        json_put(doc, row, String("digest"), json_add_string(doc, digest))
        json_put(doc, row, String("outcome"), json_add_string(doc, outcome))
        json_push(doc, rows, row)
    json_put(doc, root, String("lanes"), rows)
    var bundle_bytes = _doc_bytes(doc, root)
    _write_bytes(out_dir + "/bundle.json", bundle_bytes)
    files.append(String("bundle.json"))
    var md = JsonDoc()
    var mr = json_add_object(md)
    json_put(md, mr, String("format"), json_add_string(md, String(MANIFEST_FORMAT)))
    var listed = json_add_array(md)
    for k in range(len(files)):  # small-loop(the bundle's files)
        var bytes = _read_bytes(out_dir + "/" + files[k])
        var f = json_add_object(md)
        json_put(md, f, String("path"), json_add_string(md, files[k]))
        json_put(md, f, String("sha256"), json_add_string(md, sha256_hex(bytes)))
        json_put(md, f, String("bytes"), json_add_int(md, len(bytes)))
        json_push(md, listed, f)
    json_put(md, mr, String("files"), listed)
    _write_bytes(out_dir + "/manifest.json", _doc_bytes(md, mr))
    lines.append(String("EXPORTED: ") + out_dir + " (" + String(lane_count) + " lanes, "
        + String(len(files)) + " files under manifest.json)")
    lines.append(String("RESULT: PASS. exit 0"))
    return _answer(lines, EXIT_VERIFIED)


# ---------------------------------------------------------------- validate


def _structure_failures(bundle: String, mut failures: List[String]) raises:
    """The bundle's own structure (module note, validate without a report)."""
    var md = JsonDoc()
    var mr = _parse_file(bundle + "/manifest.json", md)
    if json_string(md, json_member(md, mr, String("format"))) != MANIFEST_FORMAT:
        failures.append(String("WRONG FORMAT: manifest.json is not ") + String(MANIFEST_FORMAT))
        return
    var listed = json_member(md, mr, String("files"))
    var paths = List[String]()
    for i in range(json_count(md, listed)):  # small-loop(the manifest's files)
        var f = json_item(md, listed, i)
        var rel = json_string(md, json_member(md, f, String("path")))
        paths.append(rel.copy())
        if not exists(bundle + "/" + rel):
            failures.append(String("MISSING FILE: ") + rel + " (listed in manifest, absent from the bundle)")
            continue
        var got = sha256_hex(_read_bytes(bundle + "/" + rel))
        if got != json_string(md, json_member(md, f, String("sha256"))):
            failures.append(String("WRONG HASH: ") + rel + " (manifest " + json_string(md, json_member(md, f,
                String("sha256"))) + ", file " + got + ")")
    var bd = JsonDoc()
    var br = _parse_file(bundle + "/bundle.json", bd)
    if json_string(bd, json_member(bd, br, String("format"))) != BUNDLE_FORMAT:
        failures.append(String("WRONG FORMAT: bundle.json is not ") + String(BUNDLE_FORMAT))
        return
    var rows = json_member(bd, br, String("lanes"))
    for i in range(json_count(bd, rows)):  # small-loop(the bundle's lanes)
        var row = json_item(bd, rows, i)
        var lane = json_string(bd, json_member(bd, row, String("lane")))
        var rel = json_string(bd, json_member(bd, row, String("input")))
        var known = False
        for j in range(len(paths)):  # small-loop(the manifest's files)
            if paths[j] == rel:
                known = True
        if not known:
            failures.append(String("UNLISTED INPUT: ") + lane + " (" + rel + " is not in manifest.json)")
        elif exists(bundle + "/" + rel) and sha256_hex(_read_bytes(bundle + "/" + rel)) != json_string(bd, json_member(
                bd, row, String("input_sha256"))):
            failures.append(String("WRONG INPUT HASH: ") + lane)
        var expected = json_string(bd, json_member(bd, row, String("expected")))
        var digest = json_string(bd, json_member(bd, row, String("digest")))
        if not _is_hex64(expected) and not _is_hex64(digest):
            failures.append(String("MISSING LANE DIGEST: ") + lane + " (no reference and no digest)")


def conformance_validate(bundle: String, report: String) raises -> String:
    """`conformance validate BUNDLE [--report REPORT]` (module note)."""
    var lines = List[String]()
    if bundle.byte_length() == 0 or not isdir(bundle):
        lines.append(String("conformance validate: ") + bundle + " is not a bundle directory")
        lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
        return _answer(lines, EXIT_USAGE)
    var failures = List[String]()
    try:
        _structure_failures(bundle, failures)
    except problem:
        lines.append(String("conformance validate: ") + String(problem))
        lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
        return _answer(lines, EXIT_USAGE)
    if report.byte_length() == 0:
        for k in range(len(failures)):  # small-loop(the failures)
            lines.append(failures[k])
        if len(failures) > 0:
            lines.append(String("RESULT: FAIL. exit 1"))
            return _answer(lines, EXIT_MISMATCH)
        lines.append(String("RESULT: PASS. exit 0"))
        return _answer(lines, EXIT_VERIFIED)
    if len(failures) > 0:
        for k in range(len(failures)):  # small-loop(the failures)
            lines.append(failures[k])
        lines.append(String("the bundle itself is not valid: a report is not graded against it"))
        lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
        return _answer(lines, EXIT_USAGE)
    var bd = JsonDoc()
    var br = _parse_file(bundle + "/bundle.json", bd)
    var rd = JsonDoc()
    var rr = -1
    try:
        rr = _parse_file(report, rd)
    except problem:
        lines.append(String("conformance validate: the report is unreadable: ") + String(problem))
        lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
        return _answer(lines, EXIT_USAGE)
    if json_string(rd, json_member(rd, rr, String("format"))) != REPORT_FORMAT:
        lines.append(String("REFUSED: the report is not ") + String(REPORT_FORMAT))
        lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
        return _answer(lines, EXIT_USAGE)
    var words: List[String] = [String("version"), String("schema_hash"), String("table_schema_hash")]
    var bp = json_member(bd, br, String("profile"))
    var rp = json_member(rd, rr, String("profile"))
    for k in range(len(words)):  # small-loop(the profile's words)
        var a = json_string(bd, json_member(bd, bp, words[k]))
        var b = json_string(rd, json_member(rd, rp, words[k]))
        if a != b:
            lines.append(String("REFUSED: profile mismatch in ") + words[k] + " (bundle " + a + ", report " + b + ")")
            lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
            return _answer(lines, EXIT_USAGE)
    var prov = json_member(rd, rr, String("provenance"))
    if json_string(rd, json_member(rd, prov, String("implementation"))).byte_length() == 0:
        lines.append(String("REFUSED: the report carries no provenance (provenance.implementation)"))
        lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
        return _answer(lines, EXIT_USAGE)
    var rows = json_member(bd, br, String("lanes"))
    var theirs = json_member(rd, rr, String("lanes"))
    var agree = 0
    for i in range(json_count(bd, rows)):  # small-loop(the bundle's lanes)
        var row = json_item(bd, rows, i)
        var lane = json_string(bd, json_member(bd, row, String("lane")))
        var want = json_string(bd, json_member(bd, row, String("expected")))
        if not _is_hex64(want):
            want = json_string(bd, json_member(bd, row, String("digest")))
        var got = json_string(rd, json_member(rd, theirs, lane))
        if got.byte_length() == 0:
            failures.append(String("MISSING LANE: ") + lane + " -- the report does not answer it")
        elif got != want:
            failures.append(String("NOT CONFORMANT AT ") + lane + ": expected " + want + ", the report " + got)
        else:
            agree += 1
    for k in range(len(failures)):  # small-loop(the failures)
        lines.append(failures[k])
    if len(failures) > 0:
        lines.append(String("NOT CONFORMANT: ") + String(agree) + " of " + String(json_count(bd, rows))
            + " lanes agree; " + String(len(failures)) + " failure(s).")
        lines.append(String("RESULT: FAIL. exit 1"))
        return _answer(lines, EXIT_MISMATCH)
    lines.append(String("CONFORMANT: all ") + String(agree) + " lanes agree (the core's digests of the bundle's inputs)")
    lines.append(String("RESULT: PASS. exit 0"))
    return _answer(lines, EXIT_VERIFIED)


# ---------------------------------------------------------------- diff


def conformance_diff(bundle: String, report: String, self_check: Bool, all_lanes: Bool) raises -> String:
    """`conformance diff BUNDLE (--report REPORT | --self) [--all]` (module note): RESULT IDENTICAL or DIVERGENT, FIRST
    DIVERGENCE naming the lane (every one with `all_lanes`)."""
    var lines = List[String]()
    if bundle.byte_length() == 0 or not isdir(bundle) or (report.byte_length() == 0) == (not self_check):
        lines.append(String("conformance diff: a bundle directory and one of --report or --self are required"))
        lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
        return _answer(lines, EXIT_USAGE)
    var bd = JsonDoc()
    var br = -1
    var rd = JsonDoc()
    var rr = -1
    try:
        br = _parse_file(bundle + "/bundle.json", bd)
        if report.byte_length() > 0:
            rr = _parse_file(report, rd)
    except problem:
        lines.append(String("conformance diff: ") + String(problem))
        lines.append(String("RESULT: COULD NOT JUDGE. exit 2"))
        return _answer(lines, EXIT_USAGE)
    var rows = json_member(bd, br, String("lanes"))
    var theirs = json_member(rd, rr, String("lanes")) if rr >= 0 else -1
    var divergent = List[String]()
    for i in range(json_count(bd, rows)):  # small-loop(the bundle's lanes, in lane order)
        var row = json_item(bd, rows, i)
        var lane = json_string(bd, json_member(bd, row, String("lane")))
        var want = json_string(bd, json_member(bd, row, String("expected")))
        var got = String("")
        if self_check:
            got = json_string(bd, json_member(bd, row, String("digest")))
            if not _is_hex64(want):
                continue  # no reference recorded: the run's digest has nothing to diverge from
        else:
            if not _is_hex64(want):
                want = json_string(bd, json_member(bd, row, String("digest")))
            got = json_string(rd, json_member(rd, theirs, lane))
        if got != want:
            var seq = json_member(bd, row, String("seq"))
            divergent.append(lane + " (seq " + (bd.text[seq] if seq >= 0 else String("?")) + "): expected " + want
                + ", got " + (got if got.byte_length() > 0 else String("nothing")))
    if len(divergent) == 0:
        lines.append(String("RESULT: IDENTICAL"))
        return _answer(lines, EXIT_VERIFIED)
    lines.append(String("RESULT: DIVERGENT"))
    lines.append(String("FIRST DIVERGENCE: ") + divergent[0])
    if all_lanes:
        for k in range(1, len(divergent)):  # small-loop(every divergent lane)
            lines.append(String("DIVERGENCE: ") + divergent[k])
    return _answer(lines, EXIT_MISMATCH)
