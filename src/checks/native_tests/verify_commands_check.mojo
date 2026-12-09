# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native checks of lane core-verify-commands' bodies (the old verify subcommands in core): the fixtures of the loaded-
model captures (core/verify_lm_capture.mojo `_lcg`: bindings/mojolearn/_causal_lm_fixtures.py `_lcg_floats`, stated
here once more by its rule), the commitment, challenge and bump of the evidence documents (core/verify_documents.mojo)
and the oracle of a verify lane (core/core_verify.mojo `_expect_check`).

Every expectation is stated by rule, never taken from this code's output: the LCG is the old fixture's (x = x * A + C
mod 2^64 after one seeding step, u = (x >> 11) / 2^53, lo + (hi - lo) * u stored as float32); a challenge is the same
for both orders of its two commitments; a challenge whose first eight hex digits are 0 gives the bump 1, 0x100 gives 2
(1 + v mod 255); a commitment moves when one cell's digest moves and not when nothing moves; an oracle within its atol
passes and one value outside it is refused naming it.

Light fixtures (a few values); the tests run in order, each a few single calls: nothing to split.
The fault arms (tools/identity_lanes/native_faults.checks): core/sabotage/verify_lm_lcg_step.patch (the LCG's increment
dropped: test_lcg_rule fails), core/sabotage/verify_challenge_bump.patch (the bump off by one: test_challenge_bump fails)
and core/sabotage/verify_oracle_atol.patch (the oracle's comparison made inclusive: test_oracle fails); lane fault-arms:
core/sabotage/fa_evidence_activity_key.patch (the activity record written under another key: test_show_paths_record).
"""
from std.testing import TestSuite
from core.member_abi import MEMBER_F32
from core.result_store import ResultArray
from core.verify_types import VerifyLane, VERIFY_KIND_ESTIMATOR
from core.verify_run import _expect_check  # sub-lane split-verify: the lane run moved out of core/core_verify.mojo
from transformer.verify_lm_capture import _lcg
from core.verify_documents import challenge_of, verify_challenge_bump, commitment_of
# lane fault-arms: test_show_paths_record
from core.verify_documents import VerifyRun, evidence_document, _text_list
from core.split_verify import VerifyOutcome
from core.verify_types import VERIFY_OUTCOME_MATCHED
from core.native_json_value import (
    JsonDoc, json_add_object, json_add_array, json_add_string, json_add_int, json_put, json_push,
    json_parse, json_member, json_count, json_item, json_string,
)
from checks.native_tests.testsuite_cases import require


def _rule(n: Int, seed: Int, lo: Float64, hi: Float64) -> List[Float32]:
    """The old fixture's LCG, stated by its rule (bindings/mojolearn/_causal_lm_fixtures.py `_lcg_floats`)."""
    var a = UInt64(6364136223846793005)
    var c = UInt64(1442695040888963407)
    var x = UInt64(seed) * a + c
    var out = List[Float32]()
    for _ in range(n):
        x = x * a + c
        var u = (x >> 11).cast[DType.float64]() / Float64(9007199254740992.0)
        out.append((lo + (hi - lo) * u).cast[DType.float32]())
    return out^


def test_lcg_rule() raises:
    var shape: List[Int] = [3, 4]
    var got = _lcg(shape, 11, -0.5, 0.5)
    var want = _rule(12, 11, -0.5, 0.5)
    require(len(got) == 12, "_lcg gave " + String(len(got)) + " values for a (3, 4) shape")
    for i in range(12):
        require(got[i] == want[i], "_lcg value " + String(i) + " is " + String(got[i]) + ", the rule gives "
            + String(want[i]))
        require(got[i] >= Float32(-0.5) and got[i] < Float32(0.5), "_lcg value " + String(i) + " outside [lo, hi)")
    var other = _lcg(shape, 12, -0.5, 0.5)
    require(other[0] != got[0], "two seeds gave the same first value")


def test_challenge_bump() raises:
    var zero = String("0000000000000000000000000000000000000000000000000000000000000000")
    var one = String("0000010000000000000000000000000000000000000000000000000000000000")
    require(verify_challenge_bump(zero) == 1, "a challenge of zeros gives bump " + String(verify_challenge_bump(zero)))
    require(verify_challenge_bump(one) == 2, "a challenge starting 0x00000100 gives bump "
        + String(verify_challenge_bump(one)))
    var a = String("1111111111111111111111111111111111111111111111111111111111111111")
    var b = String("2222222222222222222222222222222222222222222222222222222222222222")
    require(challenge_of(a, b) == challenge_of(b, a), "the challenge depends on the order of its commitments")
    require(challenge_of(a, b) != challenge_of(a, a), "two pairs of commitments gave one challenge")
    var bump = verify_challenge_bump(challenge_of(a, b))
    require(bump >= 1 and bump <= 255, "a bump outside 1 .. 255: " + String(bump))


def _document(digest: String, mut doc: JsonDoc) -> Int:
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String("mojolearn.core-verify-evidence.v1")))
    json_put(doc, root, String("nonce"), json_add_string(doc, String("00112233")))
    var prov = json_add_object(doc)
    json_put(doc, prov, String("version"), json_add_string(doc, String("0.0.0")))
    json_put(doc, root, String("provenance"), prov)
    json_put(doc, root, String("contract"), json_add_string(doc, String("c")))
    var cells = json_add_array(doc)
    var cell = json_add_object(doc)
    json_put(doc, cell, String("lane"), json_add_string(doc, String("LinearRegression")))
    json_put(doc, cell, String("kind"), json_add_int(doc, 0))
    json_put(doc, cell, String("outcome"), json_add_string(doc, String("MATCHED")))
    json_put(doc, cell, String("digest"), json_add_string(doc, digest))
    json_put(doc, cell, String("expected"), json_add_string(doc, digest))
    json_push(doc, cells, cell)
    json_put(doc, root, String("cells"), cells)
    json_put(doc, root, String("verdict"), json_add_string(doc, String("VERIFIED")))
    return root


def test_commitment() raises:
    var d1 = String("aa00000000000000000000000000000000000000000000000000000000000000")
    var d2 = String("ab00000000000000000000000000000000000000000000000000000000000000")
    var first = JsonDoc()
    var r1 = _document(d1, first)
    var again = JsonDoc()
    var r2 = _document(d1, again)
    var moved = JsonDoc()
    var r3 = _document(d2, moved)
    var c1 = commitment_of(first, r1)
    require(c1.byte_length() == 64, "a commitment is not 64 hex digits: " + c1)
    require(commitment_of(again, r2) == c1, "the same document gave two commitments")
    require(commitment_of(moved, r3) != c1, "a moved digest left the commitment")


def test_oracle() raises:
    var lane = VerifyLane(String("graph.case"), VERIFY_KIND_ESTIMATOR, String(""), False)
    lane.expect_values = [2.0, 0.0]
    lane.expect_atol = 0.0
    var values: List[Float32] = [2.0, 0.0, 6.0]
    var data = List[UInt8](length=12, fill=UInt8(0))
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr()))
    for i in range(12):
        data[i] = src[i]
    _ = values
    var kept = List[ResultArray]()
    kept.append(ResultArray(String("output0"), MEMBER_F32, 1, 3, 0, data^))
    _expect_check(lane, kept)  # within the oracle: passes
    lane.expect_values = [2.0, 0.5]
    var got = String("<no refusal>")
    try:
        _expect_check(lane, kept)
    except problem:
        got = String(problem)
    require(got.find("'output0'[1] is 0.0, the oracle says 0.5") >= 0, "an answer off the oracle gave '" + got + "'")


def test_show_paths_record() raises:
    # lane fault-arms (2026-12-09; property rows 37, 39, 40): a recorded run's evidence document keeps each lane's
    # activity record in its cell ("activity", the record's text as given), and a lane whose run kept none has no such
    # field (a plain run's document is unchanged). Stated by rule: the text read back is the text put in. Arm
    # core/sabotage/fa_evidence_activity_key.patch (the record written under another key) fails it.
    var r = VerifyRun()
    r.lanes = List[Int](length=2, fill=0)
    var kept = VerifyOutcome(VERIFY_OUTCOME_MATCHED, String("aa"), String("aa"), String(""))
    kept.activity = String('{"launches": 3, "uploads": 1}')
    r.outcomes.append(kept^)
    r.outcomes.append(VerifyOutcome(VERIFY_OUTCOME_MATCHED, String("aa"), String("aa"), String("")))
    var doc = JsonDoc()
    var text = evidence_document(r)
    var root = json_parse(doc, _text_list(text))
    var cells = json_member(doc, root, String("cells"))
    require(json_count(doc, cells) == 2, "the document holds " + String(json_count(doc, cells)) + " cells, not 2")
    var first = json_string(doc, json_member(doc, json_item(doc, cells, 0), String("activity")))
    require(first == String('{"launches": 3, "uploads": 1}'), "the first cell's record reads '" + first + "'")
    require(json_member(doc, json_item(doc, cells, 1), String("activity")) < 0,
            "a lane with no record got an activity field")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
