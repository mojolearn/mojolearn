# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE VERIFY COMMANDS CALLED BY THEIR PUBLIC NAMES, AS A USER CALLS THEM (2026-12-16): every call below is one
mojolearn_function_call of the built library (mojo_api/functions.mojo `function_call`, the path every adapter takes),
and every answer is judged by a value this check derives itself, never by the library's own recomputation alone. Until
today these commands had refusal cases only (capi/tests/function_conformance_verify_commands.json) and in-place checks
of their bodies (checks/native_tests/verify_commands_check.mojo); no test made a call that succeeds.

  test_commitment_challenge_compare
    verification.lanes(lanes, out) writes an evidence document; verification.commitment(doc) answers 64 hex digits, writes them to
    doc.commitment and a 32-digit nonce into the document, and two copies of one document commit differently (their
    nonces); verification.challenge's challenge is SHA-256 of "mojolearn.core-verify-challenge.v1", the two commitments in
    byte order (the same for both orders), its bump 1 + (the first eight hex digits mod 255), its response commitment
    SHA-256 of the response text (nonce, challenge, bump, each lane's tampered digest), and the tampered digest is not
    the untampered one; verification.compare of the two documents: AGREE, weaker without the four published lines, every line
    MATCH and not weaker with them (a commitment given as the file holding it too); a planted cell digest is DIFFER with
    commitment_b MISMATCH, exit 1, and as_json prints the comparison; a planted challenge response is
    challenge_commitment_b MISMATCH alone; a commitment that is neither 64 digits nor a file is refused
  test_check_fixture_and_export
    verification.check_fixture(as_json) answers one input hash per lane; given its own answer as expect nothing differs, and a
    planted hash is INPUT DIFFERS for that lane (exit 1); without as_json the line is "all inputs: " and the same total.
    conformance_export(out, from_card) writes bundle.json, manifest.json and one input file per lane: the lane's file
    hashes to the hash check_fixture answered, its row carries the document's digest, a lane the document does not hold
    carries none, the manifest's hash of bundle.json is that file's; a non-empty directory is refused without force and
    written with it; a file that is not an evidence document is refused (exit 2). conformance_validate names no wrong
    hash of that bundle and names bundle.json once one digest in it is planted; conformance_diff lists the planted digest
    against its reference, and refuses a call that names nothing to compare
  test_install_reference
    a CPU document and a confirming one of another column install: the record file's lines carry the lane, its outcome
    and digest; refused: the same column, a DIVERGENT pair (one planted digest), a DIFFERS lane, a GPU document given
    as the produced one, no out
  test_show_paths
    verification.show_paths(lanes, out): one line per lane and a document whose cell holds its activity record; from_doc
    prints it (exit 0), as_json prints the document; two lanes give two lines; a plain verification.lanes document holds no
    record (exit 4); from_doc with lanes is refused (exit 2)
  test_env_report_identity (lane w863)
    verification.env, .report and .identity(check) count the same lanes and references; .identity keeps the digest
    verification.lanes gives; .cross_check on the CPU library says there is no GPU side
  test_lanes_settings (lane w1379)
    verification.lanes by repeats (2 in the document; 9 refused), tamper (another digest), slowest, smoke, as_json, profile
    with quick (fewer tests of one prefix) and units (an unknown one refused); verification.identity by repeats and
    as_json, verification.tamper_test by as_json
  test_tamper_test (lane w863)
    verification.tamper_test: each lane's moved input DIFFERS, its two digests differ, the exit is the verdict's; the
    lane that clips its first word's move names the other choice of word that reached its answer
  test_graph (lane w863)
    verification.graph: this library's vendor, passing cases, no wrong answer, the exit of its cases; another vendor is
    refused
  test_check_and_recipe (lane w863)
    check_verdict of two arrays by its rule (MATCH; the first element that differs, by index and value); recipe of an
    unfitted Ridge, which verification.recipe then fits, fits again against its own record (IDENTICAL) and against that
    record with its fitted digest changed (DIVERGENT, exit 1); check, verification.check_model, verification.model and
    models.verify_catalog_entry by their names (each has a check of its own: smoke_misc_b.h, verify_check_model_check,
    release_pretrained_check, catalog_entry_check)
  test_program_profiles
    verification.distributed_program / verification.partitioned_program(output): PASS, then compared with that report every PASS
    case MATCHes; a planted digest in the reference fails "cross-install identity mismatch" (exit 1); no output refused.
    Outside MOJOLEARN_VERIFY_STRICT=1 a case that only differs from a stale recorded reference is RECORD OWED: the
    command then answers FAIL, exit 1, twice with the same report, and the passing cases MATCH and the planted digest
    DIFFERs in the report's cross_install all the same
  test_generation
    verification.generation(out): CAPTURED_UNQUALIFIED, comparison PENDING; with expect its own capture MATCHes, a planted
    part digest DIFFERs (exit 1); device 'gpu' refused on this CPU library, 'tpu' refused by name; no out refused
  test_causal_lm
    verification.causal_lm(output, formats='float32', device='cpu'): eight cases, every one float32 (the default would hold
    three formats); an existing output refused; a capture compared with itself matches, a planted part digest is
    DIVERGENT (exit 1); a comparison with formats is refused (it runs nothing); an unknown format and device 'gpu' are
    refused

WHAT ONE CPU PROCESS CANNOT CHECK (left to the release gates): verification.challenge and verification.compare between two
machines (here two documents of one library stand for the two parties); install_reference with a real GPU column's
document (here the CPU document's column word is changed); conformance_export without from_card (it runs every verify
lane: the release's verify); verification.causal_lm's bfloat16 and int8 formats and its CPU-against-GPU comparison;
verification.generation and the program profiles on a GPU column. A fast library refuses the identity commands: the check
then asserts the refusal and stops.

Light: two verify lanes of the shared fixture (a StandardScaler and a MinMaxScaler transform), the generation and
causal-LM captures' tiny models, files in a scratch directory the check removes. Each test is a few calls in order;
the verify commands are serial by nature (one call at a time per process): nothing to split.
"""
from std.testing import TestSuite
from std.os import getenv
from std.os.path import exists
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw
from native.parity_a_public import has, linked_identical
from native.parity_a_files import scratch_dir, drop_dir, write_text, read_bytes, sha256_hex, text_bytes
from native.model_file_kit import ridge_unfitted, ridge_fitted, check_model_report, write_file, OTHER_DIGEST
from mojo_api.functions import function_id, function_call, FunctionArray

comptime LANE = "identity.standard-scaler-no-mean"
comptime LANE2 = "identity.minmax-scaler-clip"
comptime CHALLENGE_WORD = "mojolearn.core-verify-challenge.v1"


# ---- the call and its answer


def _answer(path: String, kw: Kw) raises -> String:
    """The JSON answer {lines, exit, report} of the verify command at `path`, or its refusal raised."""
    return _answer_of(path, kw, List[String](), List[FunctionArray]())


def _answer_of(path: String, kw: Kw, keys: List[String], arrays: List[FunctionArray]) raises -> String:
    """The JSON text the function at `path` answers for its named values and arrays, or its refusal raised."""
    var out = function_call(function_id(path), kw.keys, kw.values, keys, arrays)
    var k = out.index(String("value"))
    if k < 0 or not out.present[k]:
        raise Error(path + " answered no value")
    if len(out.texts[k]) > 0:
        return out.texts[k][0].copy()
    var bytes = List[UInt8](capacity=len(out.values[k]))
    for i in range(len(out.values[k])):  # small-loop(the answer's bytes)
        var b = Int(out.values[k][i])
        if b == 0:
            break
        bytes.append(UInt8(b))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _refusal(path: String, kw: Kw) -> String:
    """The refusal of one call, "" when it answers."""
    try:
        _ = _answer(path, kw)
    except error:
        return String(error)
    return String("")


def _head(text: String) -> String:
    return String(text[byte=0:min(text.byte_length(), 600)])


def _exit(answer: String) raises -> Int:
    """The answer's exit code (the number after the lines)."""
    var key = String('], "exit": ')
    var at = answer.find(key)
    require(at >= 0, "the answer has no exit: " + _head(answer))
    var bytes = answer.as_bytes()
    var i = at + key.byte_length()
    var v = 0
    while i < len(bytes) and bytes[i] >= UInt8(48) and bytes[i] <= UInt8(57):  # small-loop(a few digits)
        v = v * 10 + Int(bytes[i]) - 48
        i += 1
    return v


def _value(text: String, key: String, start: Int = 0) -> String:
    """The string value of the first `"key": "..."` at or after `start` ("" when there is none)."""
    var k = String('"') + key + '": "'
    var at = text.find(k, max(start, 0))
    if at < 0:
        return String("")
    var bytes = text.as_bytes()
    var i = at + k.byte_length()
    var j = i
    while j < len(bytes) and bytes[j] != UInt8(34):  # small-loop(one value's bytes)
        j += 1
    return String(text[byte=i:j])


def _int_after(text: String, key: String, start: Int) raises -> Int:
    """The integer of the first `"key": N` at or after `start`."""
    var k = String('"') + key + '": '
    var at = text.find(k, start)
    require(at >= 0, "no " + key + " in " + _head(text))
    var bytes = text.as_bytes()
    var i = at + k.byte_length()
    var v = 0
    while i < len(bytes) and bytes[i] >= UInt8(48) and bytes[i] <= UInt8(57):  # small-loop(a few digits)
        v = v * 10 + Int(bytes[i]) - 48
        i += 1
    return v


def _first_line(answer: String) -> String:
    """The first printed line (a plain one, no quotes inside)."""
    return _after(answer, String('{"lines": ["'))


def _after(text: String, opening: String) -> String:
    var at = text.find(opening)
    if at < 0:
        return String("")
    var bytes = text.as_bytes()
    var i = at + opening.byte_length()
    var j = i
    while j < len(bytes) and bytes[j] != UInt8(34):  # small-loop(one line's bytes)
        j += 1
    return String(text[byte=i:j])


def _first_string_in(text: String, opening: String) -> String:
    """The first string VALUE inside the object that `opening` ('"parts": {') starts."""
    var at = text.find(opening)
    if at < 0:
        return String("")
    return _after(String(text[byte=at:text.byte_length()]), String('": "'))


def _count(text: String, word: String) -> Int:
    var n = 0
    var at = text.find(word)
    while at >= 0:  # small-loop(the occurrences: a few)
        n += 1
        at = text.find(word, at + word.byte_length())
    return n


def _read(path: String) raises -> String:
    var bytes = read_bytes(path)
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _is_hex(text: String, digits: Int) -> Bool:
    var bytes = text.as_bytes()
    if len(bytes) != digits:
        return False
    for i in range(len(bytes)):  # small-loop(one digest's digits)
        var c = Int(bytes[i])
        if not ((c >= 48 and c <= 57) or (c >= 97 and c <= 102)):
            return False
    return True


def _other_hex(text: String) -> String:
    """`text` with its first digit changed (a planted digest)."""
    var first = String("1") if text.startswith("0") else String("0")
    return first + String(text[byte=1:text.byte_length()])


def _before(a: String, b: String) -> Bool:
    """Byte order (the order the challenge sorts the two commitments in)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    for i in range(min(len(x), len(y))):  # small-loop(one digest's digits)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def _hex8(text: String) -> Int:
    var bytes = text.as_bytes()
    var v = 0
    for i in range(8):  # small-loop(eight hex digits)
        var c = Int(bytes[i])
        v = v * 16 + (c - 48 if c <= 57 else c - 87)
    return v


def _kw1(key: String, value: String) -> Kw:
    var kw = Kw()
    kw.put_text(key, value)
    return kw^


def _kw2(k1: String, v1: String, k2: String, v2: String) -> Kw:
    var kw = _kw1(k1, v1)
    kw.put_text(k2, v2)
    return kw^


def _lanes_doc(lanes: String, path: String) raises -> String:
    """verification.lanes(lanes, out=path): the document written (its text); a fast library's refusal raised."""
    var run = _answer(String("verification.lanes"), _kw2(String("lanes"), lanes, String("out"), path))
    require(exists(path), "verification.lanes(out=) wrote no document: " + _head(run))
    return _read(path)


def _fast_refusal(answer: String) raises:
    """On a fast library the identity commands refuse whole (exit 3)."""
    require(_exit(answer) == 3 and has(answer, "fast mode promises no identical bits"),
            "a fast library's verification.lanes is the REFUSED answer, got " + _head(answer))


# ---- the tests


def test_commitment_challenge_compare() raises:
    var d = scratch_dir(String("verify-pub-commit"))
    try:
        var a = d + "/a.json"
        var b = d + "/b.json"
        var run = _answer(String("verification.lanes"), _kw2(String("lanes"), String(LANE), String("out"), a))
        if not linked_identical():
            _fast_refusal(run)
            return
        var ta = _read(a)
        require(has(ta, String('"lane": "') + LANE + '"'), "the document holds no cell of " + LANE)
        var digest = _value(ta, String("digest"), ta.find('"cells"'))
        require(_is_hex(digest, 64), "the lane's digest is not 64 hex digits: " + digest)
        write_text(b, ta)
        # the commitment: 64 digits, written beside the document, a nonce of 16 random bytes inside it
        var ca_answer = _answer(String("verification.commitment"), _kw1(String("doc"), a))
        var ca = _first_line(ca_answer)
        require(_is_hex(ca, 64) and _exit(ca_answer) == 0, "verification.commitment answered " + _head(ca_answer))
        require(String(_read(a + ".commitment").strip()) == ca, "doc.commitment does not hold the commitment")
        require(_is_hex(_value(_read(a), String("nonce")), 32), "the document holds no 32-digit nonce")
        var cb = _first_line(_answer(String("verification.commitment"), _kw1(String("doc"), b)))
        require(_is_hex(cb, 64) and cb != ca, "two copies of one document committed alike: their nonces are random")
        # the comparison without the published lines: AGREE, the weaker result
        var plain = _answer(String("verification.compare"), _kw2(String("a"), a, String("b"), b))
        require(_exit(plain) == 0 and has(plain, '"agree": 1') and has(plain, '"differ": 0'),
                "the two documents of one run do not agree: " + _head(plain))
        require(has(plain, '"weaker": true') and has(plain, "NOT GIVEN"),
                "a comparison without the published lines is not labelled weaker")
        # the challenge: neither party's, the same for both orders of the two commitments
        var first = ca.copy() if _before(ca, cb) else cb.copy()
        var second = cb.copy() if _before(ca, cb) else ca.copy()
        var challenge = sha256_hex(text_bytes(String(CHALLENGE_WORD) + "\n" + first + "\n" + second + "\n"))
        var bump = 1 + _hex8(challenge) % 255
        var ka = Kw()
        ka.put_text("doc", a)
        ka.put_text("challenge_from_a", ca)
        ka.put_text("challenge_from_b", cb)
        var sa_answer = _answer(String("verification.challenge"), ka)
        var sa = _first_line(sa_answer)
        require(_is_hex(sa, 64) and _exit(sa_answer) == 0, "verification.challenge answered " + _head(sa_answer))
        require(String(_read(a + ".challenge.commitment").strip()) == sa, "doc.challenge.commitment does not hold it")
        var da = _read(a)
        var node = da.find('"challenge": {')
        require(node >= 0, "the document holds no challenge after verification.challenge")
        require(_value(da, String("challenge"), node + 1) == challenge,
                "the challenge is not SHA-256 of the two commitments in byte order")
        require(_int_after(da, String("bump"), node) == bump, "the bump is not 1 + (the first 8 hex digits mod 255)")
        var tampered = _value(da, String("digest"), da.find('"responses"'))
        require(_is_hex(tampered, 64) and tampered != digest, "the challenged run did not move the lane's digest")
        var response = String(CHALLENGE_WORD) + "-response\nnonce " + _value(da, String("nonce")) + "\nchallenge "
        response += challenge + "\nbump " + String(bump) + "\nlane " + LANE + " " + tampered + "\n"
        require(sa == sha256_hex(text_bytes(response)), "the second commitment is not SHA-256 of the response")
        var kb = Kw()
        kb.put_text("doc", b)
        kb.put_text("challenge_from_a", cb)  # the other order: the same challenge
        kb.put_text("challenge_from_b", ca)
        var sb = _first_line(_answer(String("verification.challenge"), kb))
        var db = _read(b)
        require(_value(db, String("challenge"), db.find('"challenge": {') + 1) == challenge,
                "the commitments in the other order gave another challenge")
        # the full comparison: every published line MATCH, not weaker (commitment_b given as the file holding it)
        var kf = Kw()
        kf.put_text("a", a)
        kf.put_text("b", b)
        kf.put_text("commitment_a", ca)
        kf.put_text("commitment_b", b + ".commitment")
        kf.put_text("challenge_commitment_a", sa)
        kf.put_text("challenge_commitment_b", sb)
        var full = _answer(String("verification.compare"), kf)
        require(_exit(full) == 0 and has(full, '"weaker": false'), "the full comparison: " + _head(full))
        require(has(full, '"commitment_a": "MATCH"') and has(full, '"commitment_b": "MATCH"')
                and has(full, '"challenge_commitment_a": "MATCH"') and has(full, '"challenge_commitment_b": "MATCH"'),
                "a published line does not MATCH its document: " + _head(full))
        # a planted cell digest: DIFFER, its commitment MISMATCH, exit 1; as_json prints the comparison
        var c = d + "/c.json"
        write_text(c, db.replace(String('"digest": "') + digest + '"', String('"digest": "') + _other_hex(digest) + '"'))
        var kp = Kw()
        kp.put_text("a", a)
        kp.put_text("b", c)
        kp.put_text("commitment_a", ca)
        kp.put_text("commitment_b", cb)
        kp.put_text("challenge_commitment_a", sa)
        kp.put_text("challenge_commitment_b", sb)
        kp.put_bool("as_json", True)
        var planted = _answer(String("verification.compare"), kp)
        require(_exit(planted) == 1 and has(planted, '"differ": 1') and has(planted, '"commitment_b": "MISMATCH"'),
                "a planted digest was not caught: " + _head(planted))
        require(planted.startswith('{"lines": ["{'), "as_json did not print the comparison as JSON")
        # a planted challenge response: that line alone MISMATCH
        var e = d + "/e.json"
        var their = _value(db, String("digest"), db.find('"responses"'))
        write_text(e, db.replace(String('"digest": "') + their + '"', String('"digest": "') + _other_hex(their) + '"'))
        var ke = Kw()
        ke.put_text("a", a)
        ke.put_text("b", e)
        ke.put_text("commitment_a", ca)
        ke.put_text("commitment_b", cb)
        ke.put_text("challenge_commitment_a", sa)
        ke.put_text("challenge_commitment_b", sb)
        var moved = _answer(String("verification.compare"), ke)
        require(_exit(moved) == 1 and has(moved, '"commitment_b": "MATCH"')
                and has(moved, '"challenge_commitment_b": "MISMATCH"') and has(moved, '"differ": 0'),
                "a planted challenge response was not caught alone: " + _head(moved))
        var kx = _kw2(String("a"), a, String("b"), b)
        kx.put_text("commitment_a", "xyz")
        require(has(_refusal(String("verification.compare"), kx), "is neither a 64-digit commitment nor a file holding one"),
                "a commitment of three letters was not refused")
    finally:
        drop_dir(d)


def test_check_fixture_and_export() raises:
    var d = scratch_dir(String("verify-pub-fixture"))
    var bundle = d + "/bundle"
    try:
        var all = _answer(String("verification.check_fixture"), _kw_bool(String("as_json"), True))
        require(_exit(all) == 0 and all.startswith('{"lines": ["{'), "check_fixture(as_json): " + _head(all))
        require(has(all, '"format": "mojolearn.core-verify-fixtures.v1"'), "the answer is not a check-fixture report")
        var h = _value(all, String(LANE))
        require(_is_hex(h, 64), "check_fixture holds no input hash of " + LANE)
        var total = _value(all, String("all"))
        require(_is_hex(total, 64), "check_fixture holds no total")
        var plain = _answer(String("verification.check_fixture"), Kw())
        require(has(plain, String("all inputs: ") + total), "without as_json the line is not 'all inputs: <total>'")
        var e = d + "/fixture.json"
        write_text(e, all)
        var same = _answer(String("verification.check_fixture"), _kw1(String("expect"), e))
        require(_exit(same) == 0 and has(same, " 0 differ"), "check_fixture against its own answer: " + _head(same))
        var e2 = d + "/fixture2.json"
        write_text(e2, all.replace(String('"') + LANE + '": "' + h + '"', String('"') + LANE + '": "' + _other_hex(h)
                                   + '"'))
        var moved = _answer(String("verification.check_fixture"), _kw1(String("expect"), e2))
        require(_exit(moved) == 1 and has(moved, String("INPUT DIFFERS  ") + LANE),
                "a planted input hash was not caught: " + _head(moved))
        # conformance_export from a one-lane document
        var doc = d + "/doc.json"
        var run = _answer(String("verification.lanes"), _kw2(String("lanes"), String(LANE), String("out"), doc))
        if not linked_identical():
            _fast_refusal(run)
            return
        var td = _read(doc)
        var digest = _value(td, String("digest"), td.find('"cells"'))
        var kx = _kw2(String("out"), bundle, String("from_card"), doc)
        var made = _answer(String("conformance_export"), kx)
        require(_exit(made) == 0 and has(made, String("EXPORTED: ") + bundle), "conformance_export: " + _head(made))
        var bj = _read(bundle + "/bundle.json")
        var row = bj.find(String('"lane": "') + LANE + '"')
        require(row >= 0, "bundle.json holds no row of " + LANE)
        require(_value(bj, String("input_sha256"), row) == h, "the bundle's input hash is not check_fixture's")
        var rel = _value(bj, String("input"), row)
        require(sha256_hex(read_bytes(bundle + "/" + rel)) == h, "the lane's input file does not hash to its hash")
        require(_value(bj, String("digest"), row) == digest, "the bundle row does not carry the document's digest")
        var other = bj.find(String('"lane": "') + LANE2 + '"')
        require(other >= 0 and _value(bj, String("digest"), other) == "", "a lane the document lacks carries a digest")
        var manifest = _read(bundle + "/manifest.json")
        require(_value(manifest, String("sha256"), manifest.find('"path": "bundle.json"'))
                == sha256_hex(read_bytes(bundle + "/bundle.json")), "the manifest's hash of bundle.json is not its own")
        # conformance_validate and conformance_diff read that bundle: intact, then with the lane's digest planted
        # (a lane with neither a reference nor a digest fails the bundle too, so the hash lines are what is judged)
        var intact = _answer(String("conformance_validate"), _kw1(String("bundle"), bundle))
        require(has(intact, "RESULT: ") and not has(intact, "WRONG HASH") and not has(intact, "MISSING FILE")
                and not has(intact, "WRONG INPUT HASH"), "conformance_validate of a bundle just written: " + _head(intact))
        var neither = _answer(String("conformance_diff"), _kw1(String("bundle"), bundle))
        require(_exit(neither) == 2 and has(neither, "one of --report or --self are required"),
                "conformance_diff with nothing to compare: " + _head(neither))
        var other_digest = _other_hex(digest)
        write_text(bundle + "/bundle.json", bj.replace(String('"digest": "') + digest + '"',
                                                       String('"digest": "') + other_digest + '"'))
        var planted = _answer(String("conformance_validate"), _kw1(String("bundle"), bundle))
        require(_exit(planted) == 1 and has(planted, "WRONG HASH: bundle.json (manifest "),
                "a changed bundle.json was not caught: " + _head(planted))
        if _is_hex(_value(bj, String("expected"), row), 64):
            var kd = _kw1(String("bundle"), bundle)
            kd.put_bool(String("self_check"), True)
            kd.put_bool(String("all_lanes"), True)
            var diverged = _answer(String("conformance_diff"), kd)
            require(_exit(diverged) == 1 and has(diverged, "RESULT: DIVERGENT") and has(diverged, ", got " + other_digest),
                    "conformance_diff missed a planted digest: " + _head(diverged))
        write_text(bundle + "/bundle.json", bj)
        var again = _answer(String("conformance_export"), kx)
        require(_exit(again) == 2 and has(again, "is not empty"), "a non-empty bundle directory was written into")
        var forced_kw = _kw2(String("out"), bundle, String("from_card"), doc)
        forced_kw.put_bool("force", True)
        require(_exit(_answer(String("conformance_export"), forced_kw)) == 0, "force did not write the bundle")
        var not_doc = _answer(String("conformance_export"), _kw2(String("out"), d + "/other", String("from_card"),
                                                                  bundle + "/manifest.json"))
        require(_exit(not_doc) == 2 and has(not_doc, "mojolearn.core-verify-evidence.v1 document"),
                "a manifest given as the evidence document was not refused")
    finally:
        drop_dir(bundle + "/inputs")
        drop_dir(bundle)
        drop_dir(d + "/other/inputs")
        drop_dir(d + "/other")
        drop_dir(d)


def _kw_bool(key: String, value: Bool) -> Kw:
    var kw = Kw()
    kw.put_bool(key, value)
    return kw^


def test_install_reference() raises:
    var d = scratch_dir(String("verify-pub-install"))
    try:
        var produced_path = d + "/produced.json"
        var run = _answer(String("verification.lanes"), _kw2(String("lanes"), String(LANE), String("out"), produced_path))
        if not linked_identical():
            _fast_refusal(run)
            return
        var tp = _read(produced_path)
        var cells = tp.find('"cells"')
        var outcome = _value(tp, String("outcome"), cells)
        var digest = _value(tp, String("digest"), cells)
        # an outcome the install takes (a reference recorded before a change of bits is RECORD OWED, never a red: the
        # rule is checked below with a DIFFERS lane planted)
        var ok = tp.replace(String('"outcome": "') + outcome + '"', String('"outcome": "OWED"'))
        var other_column = ok.replace(String('"column": "cpu"'), String('"column": "gpu"'))
        require(has(other_column, '"column": "gpu"'), "the CPU document names no cpu column")
        var p = d + "/p.json"
        var c = d + "/c.json"
        var r = d + "/record.txt"
        write_text(p, ok)
        write_text(c, other_column)
        var k = Kw()
        k.put_text("produced", p)
        k.put_text("confirmed", c)
        k.put_text("out", r)
        var done = _answer(String("verification.install_reference"), k)
        require(_exit(done) == 0 and has(done, "the pair agrees"), "install_reference: " + _head(done))
        var record = _read(r)
        require(has(record, "capi_smoke: verify column device 1 vendor "), "the record names no column")
        require(has(record, String("capi_smoke: verify lane ") + LANE + " kind ")
                and has(record, String(" outcome owed digest ") + digest + " expected "),
                "the record does not carry the lane, its outcome and digest: " + record)
        var same = Kw()
        same.put_text("produced", p)
        same.put_text("confirmed", p)
        same.put_text("out", r)
        require(has(_refusal(String("verification.install_reference"), same), "the confirming document is of the same column"),
                "a confirming document of the same column was installed")
        var bad = d + "/bad.json"
        write_text(bad, other_column.replace(String('"digest": "') + digest + '"', String('"digest": "')
                                             + _other_hex(digest) + '"'))
        var divergent = Kw()
        divergent.put_text("produced", p)
        divergent.put_text("confirmed", bad)
        divergent.put_text("out", r)
        require(has(_refusal(String("verification.install_reference"), divergent), String("DIVERGENT pair: lane ") + LANE),
                "a pair that disagrees on the lane was installed")
        var failing = d + "/failing.json"
        write_text(failing, tp.replace(String('"outcome": "') + outcome + '"', String('"outcome": "DIFFERS"')))
        var fk = Kw()
        fk.put_text("produced", failing)
        fk.put_text("confirmed", c)
        fk.put_text("out", r)
        require(has(_refusal(String("verification.install_reference"), fk), "is DIFFERS in the produced document"),
                "a failing produced document was installed")
        var gk = Kw()
        gk.put_text("produced", c)
        gk.put_text("confirmed", p)
        gk.put_text("out", r)
        require(has(_refusal(String("verification.install_reference"), gk), "the produced document is of the gpu column"),
                "a GPU column's document was installed as the produced one")
        var nk = Kw()
        nk.put_text("produced", p)
        nk.put_text("confirmed", c)
        require(has(_refusal(String("verification.install_reference"), nk), "install_reference() missing 1 required positional argument: 'out'"),
                "install_reference without out was not refused")
    finally:
        drop_dir(d)


def test_show_paths() raises:
    var d = scratch_dir(String("verify-pub-paths"))
    try:
        var p = d + "/paths.json"
        var shown = _answer(String("verification.show_paths"), _kw2(String("lanes"), String(LANE), String("out"), p))
        if not linked_identical():
            require(_exit(shown) == 3, "a fast library's verification.show_paths is refused")
            return
        require(has(shown, String(LANE) + "  "), "verification.show_paths printed no line of its lane: " + _head(shown))
        require(has(_read(p), '"activity": "'), "the document's cell holds no activity record")
        var from_doc = _answer(String("verification.show_paths"), _kw1(String("from_doc"), p))
        require(_exit(from_doc) == 0 and has(from_doc, String(LANE) + "  "), "from_doc: " + _head(from_doc))
        var as_json = _kw1(String("from_doc"), p)
        as_json.put_bool("as_json", True)
        var printed = _answer(String("verification.show_paths"), as_json)
        require(_exit(printed) == 0 and printed.startswith('{"lines": ["{'), "from_doc with as_json printed no document")
        var two = _answer(String("verification.show_paths"), _kw1(String("lanes"), String(LANE) + "," + LANE2))
        require(has(two, String(LANE) + "  ") and has(two, String(LANE2) + "  "), "two lanes did not give two lines")
        var q = d + "/plain.json"
        _ = _lanes_doc(String(LANE), q)
        var none = _answer(String("verification.show_paths"), _kw1(String("from_doc"), q))
        require(_exit(none) == 4 and has(none, "holds no activity record"), "a plain document: " + _head(none))
        var mixed = _answer(String("verification.show_paths"), _kw2(String("from_doc"), p, String("lanes"), String(LANE)))
        require(_exit(mixed) == 2 and has(mixed, "runs nothing"), "from_doc with lanes was not refused")
    finally:
        drop_dir(d)


def _int_before(text: String, words: String) raises -> Int:
    """The integer written right before the first `words` of `text`."""
    var at = text.find(words)
    require(at > 0, "no '" + words + "' in " + _head(text))
    var bytes = text.as_bytes()
    var i = at
    while i > 0 and bytes[i - 1] >= UInt8(48) and bytes[i - 1] <= UInt8(57):  # small-loop(a few digits)
        i -= 1
    require(i < at, "no number before '" + words + "' in " + _head(text))
    var v = 0
    for k in range(i, at):  # small-loop(a few digits)
        v = v * 10 + Int(bytes[k]) - 48
    return v


def test_env_report_identity() raises:
    var d = scratch_dir(String("verify-pub-identity"))
    try:
        # three commands count the lanes and the references apart: the numbers agree
        var env = _answer(String("verification.env"), Kw())
        var lanes = _int_before(env, String(" (table schema "))
        require(_exit(env) == 0 and has(env, "verify lanes: " + String(lanes)), "verification.env: " + _head(env))
        require(has(_answer(String("verification.env"), _kw_bool(String("as_json"), True)),
                    '"format": "mojolearn.core-verify-evidence.v1-env"'), "verification.env(as_json) is no env block")
        var report = _answer(String("verification.report"), Kw())
        var backed = _int_before(report, String(" lanes backed by a recorded reference"))
        var owed = _int_before(report, String(" OWED\""))
        require(_exit(report) == 0 and backed + owed == lanes, "verification.report counts " + String(backed) + " and "
                + String(owed) + " lanes, verification.env " + String(lanes))
        var ready = _answer(String("verification.identity"), _kw_bool(String("check"), True))
        if not linked_identical():
            require(_exit(ready) == 3, "a fast library's verification.identity is refused: " + _head(ready))
            return
        require(_exit(ready) == (0 if backed > 0 else 5)
                and has(ready, String(lanes) + " lanes, " + String(backed) + " with a recorded reference"),
                "verification.identity(check): " + _head(ready))
        # a run of one lane: the column it keeps holds the digest verification.lanes gives the lane
        var kept = d + "/column.json"
        _ = _answer(String("verification.identity"), _kw2(String("lanes"), String(LANE), String("keep"), kept))
        var column = _read(kept)
        var plain = _lanes_doc(String(LANE), d + "/plain.json")
        var digest = _value(column, String("digest"), column.find('"cells"'))
        require(_is_hex(digest, 64) and digest == _value(plain, String("digest"), plain.find('"cells"')),
                "verification.identity kept another digest than verification.lanes gives: " + digest)
        var cross = _answer(String("verification.cross_check"), _kw1(String("lanes"), String(LANE)))
        require(_exit(cross) == 4 and has(cross, "there is no GPU side here"),
                "verification.cross_check on the CPU library: " + _head(cross))
    finally:
        drop_dir(d)


def test_lanes_settings() raises:
    """verification.lanes by each setting of its run, and as_json of the commands that run tests (lane w1379)."""
    var path = String("verification.lanes")
    var k = _kw1(String("lanes"), String(LANE))
    k.put_int("repeats", 2)
    k.put_bool("tamper", True)
    k.put_int("slowest", 1)
    var run = _answer(path, k)
    if not linked_identical():
        _fast_refusal(run)
        return
    # the document says what was asked; the moved input's digest is another than the untouched one's
    var plain = _answer(path, _kw1(String("lanes"), String(LANE)))
    require(_int_after(run, String("repeats"), 0) == 2 and has(run, '"tamper": true'), "repeats and tamper: " + _head(run))
    require(has(run, '"slowest 1 tests:"') and not has(plain, '"slowest 1 tests:"'), "slowest=1 listed no test: " + _head(run))
    var moved = _value(run, String("digest"), run.find('"cells"'))
    var untouched = _value(plain, String("digest"), plain.find('"cells"'))
    require(_is_hex(moved, 64) and _is_hex(untouched, 64) and moved != untouched, "tamper=True moved no input")
    var often = _kw1(String("lanes"), String(LANE))
    often.put_int("repeats", 9)
    var refused = _answer(path, often)
    require(_exit(refused) == 2 and has(refused, "repeats is"), "repeats=9: " + _head(refused))
    # a smoke runs each test twice and says so
    var s = _kw1(String("lanes"), String(LANE))
    s.put_bool("smoke", True)
    var smoke = _answer(path, s)
    require(_int_after(smoke, String("repeats"), 0) == 2 and has(smoke, '"SMOKE: '), "smoke=True: " + _head(smoke))
    # as_json: the one line is the document
    var j = _kw1(String("lanes"), String(LANE))
    j.put_bool("as_json", True)
    require(has(_answer(path, j), '{"lines": ["{') and not has(plain, '{"lines": ["{'), "verification.lanes(as_json)")
    # a profile's tests are those of its prefix; quick takes the first of each family of them
    var q = _kw1(String("profile"), String("partitioned."))
    q.put_bool("quick", True)
    var quick = _answer(path, q)
    var all = _answer(path, _kw1(String("profile"), String("partitioned.")))
    var few = _count(quick, '"lane": "partitioned.')
    var many = _count(all, '"lane": "partitioned.')
    require(few >= 1 and few < many and _count(quick, '"lane": "') == few and _count(all, '"lane": "') == many,
            "the profile holds " + String(many) + " tests and quick took " + String(few))
    var u = _answer(path, _kw2(String("lanes"), String(LANE), String("units"), String("no-such-unit")))
    require(_exit(u) == 2 and has(u, "no unit named 'no-such-unit'"), "units: " + _head(u))
    # verification.identity: repeats, and its verdict as JSON
    var i = _kw1(String("lanes"), String(LANE))
    i.put_int("repeats", 2)
    i.put_bool("as_json", True)
    var kept = _answer(String("verification.identity"), i)
    require(_int_after(kept, String("repeats"), 0) == 2 and has(kept, '\\"local_column\\": ')
            and _value(kept, String("digest"), kept.find('"cells"')) == untouched, "verification.identity(repeats, as_json): "
            + _head(kept))
    # verification.tamper_test as JSON
    var t = _kw1(String("lanes"), String(LANE))
    t.put_bool("as_json", True)
    require(has(_answer(String("verification.tamper_test"), t), '{"lines": ["{'), "verification.tamper_test(as_json)")


def test_tamper_test() raises:
    var run = _answer(String("verification.tamper_test"), _kw1(String("lanes"), String(LANE) + "," + LANE2))
    if not linked_identical():
        _fast_refusal(run)
        return
    var lanes: List[String] = [String(LANE), String(LANE2)]
    for k in range(2):  # small-loop(the two lanes)
        # (the untouched outcome is DIFFERS between a change of bits and the release's record: not judged here)
        var at = run.find(lanes[k] + ": untouched ")
        require(at >= 0, "verification.tamper_test printed no line of " + lanes[k] + ": " + _head(run))
        require(has(String(run[byte = at : min(at + 200, run.byte_length())]), "tampered DIFFERS"),
                lanes[k] + " did not see its moved input: " + _head(run))
        var row = run.find(String('"lane": "') + lanes[k] + '"')
        require(row >= 0, "the report holds no row of " + lanes[k])
        var digest = _value(run, String("digest"), row)
        var moved = _value(run, String("tampered_digest"), row)
        require(_is_hex(digest, 64) and _is_hex(moved, 64) and digest != moved, lanes[k] + "'s two digests: " + digest
                + " and " + moved)
        # (lane w872) the clipped lane's first word is its column's least value: one unit lower it is clipped to the
        # same answer, so the row must say that another word was chosen; the scaler's row that its first word was seen
        var by = _value(run, String("moved_by"), row)
        require(has(by, "it moved with choice") == (k == 1), lanes[k] + " was moved by: '" + by + "'")
    require((_exit(run) == 0) == has(run, "TAMPER TEST: PASSED") and (_exit(run) == 1) == has(run, "TAMPER TEST: FAILED"),
            "the exit is not the verdict's: " + _head(run))


def test_graph() raises:
    var other = _answer(String("verification.graph"), _kw1(String("vendor"), String("cuda")))
    require(_exit(other) == 4 and has(other, "this library's vendor is cpu"), "another vendor: " + _head(other))
    if not linked_identical():
        return
    var d = scratch_dir(String("verify-pub-graph"))
    try:
        var p = d + "/graph.json"
        var run = _answer(String("verification.graph"), _kw2(String("vendor"), String("cpu"), String("out"), p))
        var report = _read(p)
        var failed = has(report, '"status": "failed"')
        require(_value(report, String("vendor")) == "cpu" and has(report, '"status": "passed"'),
                "verification.graph wrote no passing case: " + _head(report))
        require(_exit(run) == (4 if failed else 0) and _int_after(report, String("exit_code"), 0) == _exit(run),
                "verification.graph's exit is not its cases': " + _head(run))
        # (a case whose recorded reference is stale reads DIFFERS until the release records it; a wrong answer is red)
        require(not has(report, '"answer": "WRONG"'), "a graph case answered wrong: " + _head(report))
        # (lane w1379) against its own report nothing differs, and as_json prints the report; a report with a planted
        # digest does not match
        var e = _kw1(String("expect"), p)
        e.put_bool("as_json", True)
        var same = _answer(String("verification.graph"), e)
        # (a case that differs from a stale reference is a failed one, which a comparison may name too)
        require(has(same, '{"lines": ["{') and (failed or has(same, '"matched": true')), "a graph report against itself: " + _head(same))
        var dg = _value(report, String("digest"), report.find('"status": "passed"'))
        require(_is_hex(dg, 64), "the graph report holds no digest of a passing case")
        write_text(d + "/planted.json", report.replace(String('"') + dg + '"', String('"') + _other_hex(dg) + '"'))
        var moved = _answer(String("verification.graph"), _kw1(String("expect"), d + "/planted.json"))
        require(_exit(moved) != 0 and has(moved, '"matched": false'), "a planted graph digest: " + _head(moved))
    finally:
        drop_dir(d)


def _ridge_x() raises -> FunctionArray:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    return FunctionArray.f32(x^, 4, 1)


def test_check_and_recipe() raises:
    # check_verdict: two sides given as arrays, judged by the rule "the first element whose bytes differ"
    var sides: List[String] = [String("gpu"), String("cpu")]
    var one: List[Float64] = [1.0, 2.0, 3.0]
    var two: List[Float64] = [1.0, 2.0, 4.0]
    var same = List[FunctionArray]()
    same.append(FunctionArray.f64(one.copy(), 3, 0))
    same.append(FunctionArray.f64(one.copy(), 3, 0))
    require(has(_answer_of(String("check_verdict"), Kw(), sides, same),
                '{"verdict": "MATCH", "match": true, "outputs": 1, "elements": 3, "first": null'),
            "check_verdict of two equal sides")
    var differ = List[FunctionArray]()
    differ.append(FunctionArray.f64(one^, 3, 0))
    differ.append(FunctionArray.f64(two^, 3, 0))
    require(has(_answer_of(String("check_verdict"), Kw(), sides, differ),
                '{"verdict": "MISMATCH", "match": false, "outputs": 1, "elements": 3, "first": {"why": "value", '
                + '"output": 0, "flat": 2, "index": [2], "gpu": "3.0", "cpu": "4.0"}'),
            "check_verdict of 3.0 against 4.0")
    var d = scratch_dir(String("verify-pub-recipe"))
    try:
        # recipe describes an unfitted Ridge; verification.recipe fits that description here
        var model = ridge_unfitted()
        var kr = Kw()
        kr.put_estimator(String("model"), model.handle)
        kr.put_text(String("data"), String('{"generator": "regression", "args": {"rows": 16, "features": 2, "seed": 0}}'))
        var described = _answer(String("recipe"), kr)
        _ = model.handle  # the state the call read
        require(has(described, "mojolearn.recipe.v1") and has(described, "Ridge"), "recipe: " + _head(described))
        if linked_identical():
            var ran = _answer(String("verification.recipe"),
                              _kw2(String("recipe"), described, String("record_out"), d + "/record.json"))
            require(has(ran, '"exit": 0') and exists(d + "/record.json"), "verification.recipe: " + _head(ran))
            # audit w1035a: a second fit from scratch against the first one's record is the same bits (exit 0), and against
            # that record with one digit of its fitted digest changed it is DIVERGENT in digest_ (exit 1)
            var record = _read(d + "/record.json")
            var fitted_digest = _value(record, String("value"), max(record.find('"kind": "digest"'), 0))
            require(_is_hex(fitted_digest, 64), "the recipe's record holds no fitted digest: " + _head(record))
            var again = _kw2(String("recipe"), described, String("record_out"), d + "/record2.json")
            again.put_text("against", d + "/record.json")
            ran = _answer(String("verification.recipe"), again)
            require(has(ran, '"exit": 0') and has(ran, "IDENTICAL: 2 fit(s) from scratch"),
                    "verification.recipe against its own record: " + _head(ran))
            write_text(d + "/planted.json", record.replace(String('"') + fitted_digest + '"',
                                                           String('"') + _other_hex(fitted_digest) + '"'))
            var planted = _kw2(String("recipe"), described, String("record_out"), d + "/record3.json")
            planted.put_text("against", d + "/planted.json")
            ran = _answer(String("verification.recipe"), planted)
            require(has(ran, '"exit": 1') and has(ran, "differ in output digest:"),
                    "verification.recipe did not see a planted digest: " + _head(ran))
            # (lane w1379) save writes the fitted model beside the record; result_only writes no record
            var saving = _kw2(String("recipe"), described, String("record_out"), d + "/record4.json")
            saving.put_text("save", d + "/fitted.model")
            ran = _answer(String("verification.recipe"), saving)
            require(has(ran, '"exit": 0') and exists(d + "/fitted.model") and not exists(d + "/record5.json"),
                    "verification.recipe(save): " + _head(ran))
            var alone = _kw2(String("recipe"), described, String("record_out"), d + "/record5.json")
            alone.put_bool("result_only", True)
            ran = _answer(String("verification.recipe"), alone)
            require(has(ran, fitted_digest) and not exists(d + "/record5.json"),
                    "verification.recipe(result_only) wrote a record or another digest: " + _head(ran))
        # check of a fitted Ridge: this library is the CPU column, so nothing is compared and the CPU side is shown
        var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
        var y: List[Float32] = [1.0, 3.0, 5.0, 7.0]
        var fitted = ridge_fitted(x, y)
        var kc = Kw()
        kc.put_estimator(String("estimator"), fitted.handle)
        var names: List[String] = [String("X")]
        var arrays = List[FunctionArray]()
        arrays.append(_ridge_x())
        var checked = _answer_of(String("check"), kc, names, arrays)
        require(has(checked, '"format": "mojolearn.check-both.v1"') and has(checked, '"ran": false'),
                "check on the CPU library: " + _head(checked))
        # verification.check_model and verification.model of saved files: a wrong digest, and no file
        var file = d + "/ridge.mlmodel"
        write_file(file, fitted.save())
        var report = check_model_report(file, String(OTHER_DIGEST))
        require(has(report, '"verdict": "TAMPERED"') and has(report, '"exit": 1'), "verification.check_model: " + report)
        require(has(_refusal(String("verification.model"), _kw1(String("path"), d + "/absent.program")),
                    "verify-model: no file " + d + "/absent.program"), "verification.model of no file")
        # models.verify_catalog_entry reads its inputs first (tests/native/catalog_entry_check.mojo judges its report)
        require(has(_refusal(String("models.verify_catalog_entry"), _kw1(String("name"), String("mnist-12"))),
                    "verify_catalog_entry requires inputs="), "models.verify_catalog_entry with no inputs")
    finally:
        drop_dir(d)


def _record_owed(report: String) -> String:
    """The names of the failing cases of a program profile's report when EVERY failing case only differs from its
    recorded reference: outcome DIFFERS, a digest, an answer that is not WRONG and no words
    (core/verify_profiles.mojo writes an "error" for a refusal, a wrong answer, an unstable digest and a pair of cases
    that must be equal and is not). "" when some case fails in another way."""
    var owed = String("")
    var at = report.find('"name": "', max(report.find('"cases"'), 0))
    while at >= 0:  # small-loop(the profile's cases)
        var end = report.find("}", at)
        var one = String(report[byte=at:(end if end >= 0 else report.byte_length())])
        if has(one, '"status": "FAIL"'):
            if (not has(one, '"outcome": "DIFFERS"') or has(one, '"answer": "WRONG"') or has(one, '"error": "')
                    or not _is_hex(_value(one, String("digest")), 64)):
                return String("")
            owed += " " + _value(one, String("name"))
        at = report.find('"name": "', at + 1)
    return owed


def _failing_otherwise(report: String) -> String:
    """Every failing case of a report that does more than differ from its recorded reference (`_record_owed`'s test): its
    name, outcome, answer and words. The report names its first failing case alone, which may be a stale reference."""
    var said = String("")
    var at = report.find('"name": "', max(report.find('"cases"'), 0))
    while at >= 0:  # small-loop(the profile's cases)
        var next = report.find('"name": "', at + 1)
        var one = String(report[byte=at:(next if next >= 0 else report.byte_length())])
        if has(one, '"status": "FAIL"') and (not has(one, '"outcome": "DIFFERS"') or has(one, '"answer": "WRONG"')
                                             or has(one, '"error": "') or not _is_hex(_value(one, String("digest")), 64)):
            said += " [" + _value(one, String("name")) + ": " + _value(one, String("outcome")) + ", "
            said += _value(one, String("answer")) + ", " + _value(one, String("error")) + "]"
        at = next
    return said


def test_program_profiles() raises:
    var d = scratch_dir(String("verify-pub-profiles"))
    try:
        var whichs: List[String] = ["distributed", "partitioned"]
        for w in range(2):  # small-loop(the two program profiles)
            var path = String("verification.") + whichs[w] + "_program"
            var o1 = d + "/" + whichs[w] + "1.json"
            var first = _answer(path, _kw1(String("output"), o1))
            var owed = String("")
            if _exit(first) == 1 and exists(o1) and String(getenv("MOJOLEARN_VERIFY_STRICT")) != "1":
                var stale = _read(o1)
                owed = _record_owed(stale)
                if owed.byte_length() > 0:
                    # every failing case ran to a digest that differs from its STALE recorded reference and nothing else
                    # is wrong: RECORD OWED, never a red outside the strict word (AGENTS.md "RELEASE-ONLY WORK"; the
                    # rule of src/capi/tests/smoke_verify.h). The command's own answer is then FAIL, exit 1; a second
                    # execution writes the same report (the digests are this library's, stable), and the passing cases
                    # are compared below as ever
                    var again_path = d + "/" + whichs[w] + "-again.json"
                    require(_exit(_answer(path, _kw1(String("output"), again_path))) == 1 and _read(again_path) == stale,
                            path + ": a second execution wrote another report than the first")
                    print(path, "RECORD OWED, these cases differ from their recorded reference:", owed)
            if owed.byte_length() == 0 and not (_exit(first) == 0 and has(first, '"status": "PASS"')):
                # THE REASON FIRST (CPU job cpc1-0002, 2026-12-20: the line held only the cases' statuses, cut at
                # 600 bytes): the report's own failure message (the first failing case, its outcome and its words),
                # then the head of the answer
                var why = String("the command wrote no report")
                if exists(o1):
                    var written = _read(o1)
                    why = "failing otherwise than by a stale reference:" + _failing_otherwise(written) + " | first: "
                    why += _value(written, String("message"))
                require(False, path + ": " + why + " | " + _head(first))
            var report = _read(o1)
            var passed = report.find('"status": "PASS"', report.find('"cases"'))
            require(passed >= 0, path + " holds no passing case on this library")
            var o2 = d + "/" + whichs[w] + "2.json"
            var again = _answer(path, _kw2(String("compare"), o1, String("output"), o2))
            var second = _read(o2)
            var ends = 1 if owed.byte_length() > 0 else 0
            require(_exit(again) == ends and has(second, '"cross_install"') and has(second, '"status": "MATCH"')
                    and not has(second, '"status": "DIFFER"'), path + " against its own report: " + _head(second))
            var dg = _value(report, String("digest"), passed)
            var o3 = d + "/" + whichs[w] + "3.json"
            write_text(o3, report.replace(String('"digest": "') + dg + '"', String('"digest": "') + _other_hex(dg)
                                          + '"'))
            var o4 = d + "/" + whichs[w] + "4.json"
            var moved = _answer(path, _kw2(String("compare"), o3, String("output"), o4))
            # (the mismatch is the failure named unless a stale reference was the first)
            require(_exit(moved) == 1 and has(_read(o4), '"status": "DIFFER"')
                    and (owed.byte_length() > 0 or has(moved, "cross-install identity mismatch")),
                    path + ": a planted digest was not caught: " + _head(moved))
            require(has(_refusal(path, Kw()), "--output is required"), path + " without output was not refused")
    finally:
        drop_dir(d)


def test_generation() raises:
    var d = scratch_dir(String("verify-pub-generation"))
    try:
        var o1 = d + "/g1.json"
        var first = _answer(String("verification.generation"), _kw1(String("out"), o1))
        if not linked_identical():
            require(_exit(first) == 1 and has(first, "requires identical mode"), "a fast library's verification.generation")
            return
        require(_exit(first) == 0 and has(first, '"status": "CAPTURED_UNQUALIFIED"')
                and has(first, 'comparison\\": \\"PENDING'), "verification.generation: " + _head(first))
        var kd = _kw2(String("out"), d + "/g2.json", String("expect"), o1)
        kd.put_text("device", "cpu")
        var matched = _answer(String("verification.generation"), kd)
        require(_exit(matched) == 0 and has(matched, '"comparison": "MATCH"'), "its own capture: " + _head(matched))
        var capture = _read(o1)
        var part = _first_string_in(capture, String('"parts": {'))
        require(_is_hex(part, 64), "the capture holds no part digest")
        var o3 = d + "/g3.json"
        write_text(o3, capture.replace(String('"') + part + '"', String('"') + _other_hex(part) + '"'))
        var moved = _answer(String("verification.generation"), _kw2(String("out"), d + "/g4.json", String("expect"), o3))
        require(_exit(moved) == 1 and has(moved, '"comparison": "DIFFER"'), "a planted part: " + _head(moved))
        var gpu = _answer(String("verification.generation"), _kw2(String("out"), d + "/g5.json", String("device"),
                                                            String("gpu")))
        require(_exit(gpu) == 1 and has(gpu, "this library is the cpu column"), "device='gpu': " + _head(gpu))
        var tpu = _answer(String("verification.generation"), _kw2(String("out"), d + "/g6.json", String("device"),
                                                            String("tpu")))
        require(_exit(tpu) == 1 and has(tpu, "device must be 'cpu' or 'gpu'"), "device='tpu': " + _head(tpu))
        require(has(_refusal(String("verification.generation"), Kw()), "generation() missing 1 required keyword-only argument: 'out'"),
                "no out was not refused")
    finally:
        drop_dir(d)


def test_causal_lm() raises:
    var d = scratch_dir(String("verify-pub-causal"))
    try:
        var o1 = d + "/c1.json"
        var k = _kw2(String("output"), o1, String("formats"), String("float32"))
        k.put_text("device", "cpu")
        if not linked_identical():
            require(has(_refusal(String("verification.causal_lm"), k), "requires numeric_mode=identical"),
                    "a fast library's verification.causal_lm")
            return
        var first = _answer(String("verification.causal_lm"), k)
        require(_exit(first) == 0 and has(first, '"status": "CAPTURED_UNQUALIFIED"'), "verification.causal_lm: " + _head(first))
        var capture = _read(o1)
        require(_count(capture, '"weight_format": "float32"') == 8 and not has(capture, '"weight_format": "int8"')
                and not has(capture, '"weight_format": "bfloat16"'), "formats='float32' did not give eight float32 cases")
        require(has(_refusal(String("verification.causal_lm"), k), "capture output already exists"),
                "an existing output was overwritten")
        var same = _answer(String("verification.causal_lm"), _kw2(String("compare_left"), o1, String("compare_right"), o1))
        require(_exit(same) == 0 and has(same, "NUMERICAL_MATCH_UNQUALIFIED"), "a capture against itself: " + _head(same))
        var part = _first_string_in(capture, String('"parts": {'))
        require(_is_hex(part, 64), "the capture holds no part digest")
        var o2 = d + "/c2.json"
        write_text(o2, capture.replace(String('"') + part + '"', String('"') + _other_hex(part) + '"'))
        var moved = _answer(String("verification.causal_lm"), _kw2(String("compare_left"), o1, String("compare_right"), o2))
        require(_exit(moved) == 1 and has(moved, "DIVERGENT"), "a planted part: " + _head(moved))
        var mixed = _kw2(String("compare_left"), o1, String("compare_right"), o2)
        mixed.put_text("formats", "int8")
        require(has(_refusal(String("verification.causal_lm"), mixed), "runs nothing"), "a comparison took formats")
        require(has(_refusal(String("verification.causal_lm"), _kw2(String("output"), d + "/c3.json", String("formats"),
                                                              String("float16"))),
                     "formats must be distinct supported formats"), "formats='float16' was not refused")
        require(has(_refusal(String("verification.causal_lm"), _kw2(String("output"), d + "/c4.json", String("device"),
                                                              String("gpu"))),
                     "this library is the cpu column"), "device='gpu' on the CPU library was not refused")
    finally:
        drop_dir(d)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
