# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane custom-evidence's bodies (core/model_verify_report.mojo): the one report writer of every
verify-model sidecar (`verify_report_text`, `verify_array_entry`) and the one comparison (`verify_compare_text`:
Python's `compare` of the old bindings/mojolearn/_verify_model.py (at 838ad63a2e), moved; verify_model through C and Python's verify-model
call it).

Every expectation is Python's own behaviour, stated by rule: the sidecar's bytes are the text the three earlier
writers wrote (autograd/program_save.mojo, sequence/sequential_member.mojo `_save_path`,
bindings/sequential_checkpoint_door.mojo `_sidecar`: no "execution_device" member, "seed" after "input_source"); a
report compared with itself is MATCH with no notes; an output whose digest differs is DIFFER and so is the verdict;
another model file is a note in Python's words with both SHA-256s cut to 16 hex digits; a probe graph on one side only
is a note; an expected report of another format is refused in Python's ValueError words.

Light fixtures (two short reports); the tests run in order, each a few single calls: nothing to split.
The fault arm: autograd/sabotage/custom_evidence_compare_digest.patch (an output of the expected shape is MATCH whatever
its digest: test_output_digest_differs fails).
"""
from std.testing import TestSuite
from core.model_verify_report import (
    verify_report_text, verify_array_entry, verify_compare_text, verify_payload_text,
)
from checks.native_tests.testsuite_cases import require as _require


def _report(sha: String, out_digest: String, graph: String) -> String:
    var x_shape: List[Int] = [16, 4]
    var y_shape: List[Int] = [16, 2]
    var x = verify_array_entry(String("X"), x_shape, String("float32"), 0, String("0123456789abcdef"))
    var y = verify_array_entry(String("output"), y_shape, String(""), 0, out_digest)
    return verify_report_text(String("0.9.2"), String("identical"), String("cpu"), String("mojolearn-core C library"),
                              String(""), String("model.ckpt"), String("sequential"), sha, 1234,
                              String("fedcba9876543210"), String("seeded"), 0, graph, x, y)


comptime _SHA_A = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
comptime _SHA_B = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
comptime _OUT = "1111222233334444"
comptime _OUT_OTHER = "1111222233334445"


def test_sidecar_bytes() raises:
    var got = _report(String(_SHA_A), String(_OUT), String(""))
    var want = String("{\"format\":\"mojolearn-model-verify/1\",\"install\":{\"mojolearn_version\":\"0.9.2\",")
    want += "\"numeric_mode\":\"identical\",\"vendor\":\"cpu\",\"device\":\"cpu native executor\","
    want += "\"platform\":\"mojolearn-core C library\"},\"model\":{\"file\":\"model.ckpt\",\"kind\":\"sequential\","
    want += "\"sha256\":\"" + String(_SHA_A) + "\",\"bytes\":1234,\"description_hash\":\"fedcba9876543210\"},"
    want += "\"input_source\":\"seeded\",\"seed\":0,\"inputs\":[{\"name\":\"X\",\"shape\":[16,4],\"dtype\":\"float32\","
    want += "\"digest\":\"0123456789abcdef\"}],\"outputs\":[{\"name\":\"output\",\"shape\":[16,2],"
    want += "\"digest\":\"" + String(_OUT) + "\"}]}\n"
    _require(got == want, "the sidecar's bytes as the three writers wrote them: " + got)


def test_same_report_matches() raises:
    var r = _report(String(_SHA_A), String(_OUT), String(""))
    var c = verify_compare_text(r, r, String("model.ckpt.verify.json"))
    _require(c.find("\"verdict\":\"MATCH\",\"outputs\"") >= 0, "a report against itself is MATCH: " + c)
    _require(c.find("\"notes\":[]") >= 0, "with no notes: " + c)
    _require(c.find("\"expected\":\"model.ckpt.verify.json\"") >= 0, "the expected report's source: " + c)


def test_output_digest_differs() raises:
    var r = _report(String(_SHA_A), String(_OUT_OTHER), String(""))
    var e = _report(String(_SHA_A), String(_OUT), String(""))
    var c = verify_compare_text(r, e, String(""))
    _require(c.find("\"verdict\":\"DIFFER\",\"outputs\"") >= 0, "another output digest is DIFFER: " + c)
    _require(c.find("\"expected\":\"" + String(_OUT) + "\",\"verdict\":\"DIFFER\"") >= 0, "the row: " + c)
    _require(c.find("\"notes\":[]") >= 0, "an output's difference is not a note: " + c)


def test_model_file_note() raises:
    var r = _report(String(_SHA_A), String(_OUT), String(""))
    var e = _report(String(_SHA_B), String(_OUT), String(""))
    var c = verify_compare_text(r, e, String(""))
    _require(c.find("the model file differs from the expected report's (sha256 aaaaaaaaaaaaaaaa... vs "
                    + "bbbbbbbbbbbbbbbb...)") >= 0, "Python's note for another model file: " + c)
    _require(c.find("\"verdict\":\"DIFFER\",\"outputs\"") >= 0, "a note makes the verdict DIFFER: " + c)


def test_graph_note() raises:
    var graph = String(",\"graph\":{\"kind\":\"ring\",\"nodes\":3,\"edges\":6}")
    var r = _report(String(_SHA_A), String(_OUT), graph)
    var e = _report(String(_SHA_A), String(_OUT), String(""))
    var c = verify_compare_text(r, e, String(""))
    _require(c.find("the probe graph differs from the expected report's") >= 0, "a graph on one side only: " + c)
    var same = verify_compare_text(r, r, String(""))
    _require(same.find("\"notes\":[]") >= 0, "the same graph on both sides: " + same)


def test_not_a_report() raises:
    var r = _report(String(_SHA_A), String(_OUT), String(""))
    var refused = String("")
    try:
        _ = verify_compare_text(r, String("{\"format\":\"other/1\"}"), String(""))
    except problem:
        refused = String(problem)
    _require(refused == "ValueError: the expected report is not a mojolearn-model-verify/1 report",
             "Python's refusal of another format: " + refused)


def test_payload() raises:
    var r = _report(String(_SHA_A), String(_OUT), String(""))
    var p = verify_payload_text(r, String("{\"verdict\":\"MATCH\"}"))
    _require(p.endswith("}],\"comparison\":{\"verdict\":\"MATCH\"}}"), "the comparison member last: " + p)
    _require(verify_payload_text(r, String("")) + "\n" == r, "no comparison: the report itself")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
