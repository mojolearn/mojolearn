# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native check of `verify --check MODEL`'s integrity step (recipe/check_model_entry.mojo `check_model_read`; audit
deleted-api-audit P1, 2026-12-09): it can pass and it can fail.

  - a fitted Ridge's model file, written as mojolearn_model_save writes it, given its own model_sha256
    (core/model_sha256.mojo) passes: no report, and the file's SHA-256 is that digest;
  - the same file given another digest is reported TAMPERED (exit 1), nothing run;
  - the file with one bit flipped, given the intact file's digest, is reported TAMPERED;
  - a digest given in capitals is the same digest.

The rest of the command is the check body (recipe/check_entry.mojo, two libraries), which the smoke's check-model
step and check()'s own lanes cover. Light fixture: six rows, one feature; the file lives in $TMPDIR for the test only.
One construction; nothing to split.
"""
from std.testing import TestSuite
from std.os import getenv, remove
from std.ffi import external_call
from checks.native_tests.testsuite_cases import require
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import SchemaValue
from core.member_state_ops import member_state_new_named, member_state_free, member_state_fit
from core.member_state_table import member_state_find
from core.member_meta_archive import meta_model_save_into
from core.model_sha256 import model_sha256_hex
from recipe.check_model_entry import check_model_read


def _path(name: String) -> String:
    var base = getenv("TMPDIR", "/tmp")
    return base + "/mojolearn-check-model-" + String(external_call["getpid", Int32]()) + "-" + name + ".mlmodel"


def _drop(path: String):
    try:
        remove(path)
    except:
        pass


def _write(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span(bytes))


def _upper(text: String) -> String:
    var out = String("")
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the 64 digits)
        var c = Int(view[i])
        out += chr(c - 32 if c >= 97 and c <= 122 else c)
    return out^


def test_check_model_integrity() raises:
    var family = schema_estimator_ref(schema_find(String("Ridge")))[].family
    var model = member_state_new_named(schema_find(String("Ridge")), List[String](), List[SchemaValue]())
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float32] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    var digest = String("")
    var file = List[UInt8]()
    try:
        var entry = member_state_find(model)
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = MemberMatrix(Int(x.unsafe_ptr()), 6, 1, MEMBER_F32)
        call.y = MemberMatrix(Int(y.unsafe_ptr()), 6, 1, MEMBER_F32)
        call.weights = MemberMatrix()
        call.classes = 0
        call.flags = 0
        call.fit_output = 0
        member_state_fit(entry, call, 0, 6, 1, List[String](), List[SchemaValue]())
        _ = len(x)
        _ = len(y)
        entry = member_state_find(model)
        var n = meta_model_save_into(entry[].plan, entry[].record, entry[].state, 0, 0)
        file = List[UInt8](length=n, fill=UInt8(0))
        _ = meta_model_save_into(entry[].plan, entry[].record, entry[].state, Int(file.unsafe_ptr()), n)
        digest = model_sha256_hex(entry[].plan, entry[].record, entry[].state)
    except error:
        member_state_free(family, model)
        raise error^
    member_state_free(family, model)
    var intact = _path(String("intact"))
    var damaged = _path(String("damaged"))
    try:
        _write(intact, file)
        var bytes = List[UInt8]()
        var file_sha = String("")
        var report = check_model_read(intact, digest, bytes, file_sha)
        require(report.byte_length() == 0, "an intact file given its model_sha256 passes, got " + report)
        require(file_sha == digest, "the file's SHA-256 " + file_sha + " is the model's model_sha256 " + digest)
        report = check_model_read(intact, _upper(digest), bytes, file_sha)
        require(report.byte_length() == 0, "a digest in capitals is the same digest")
        var other = String("0000000000000000000000000000000000000000000000000000000000000000")
        report = check_model_read(intact, other, bytes, file_sha)
        require("\"verdict\": \"TAMPERED\"" in report and "\"exit\": 1" in report,
                "a file given another digest is reported TAMPERED with exit 1, got " + report)
        file[len(file) // 2] = file[len(file) // 2] ^ UInt8(1)
        _write(damaged, file)
        report = check_model_read(damaged, digest, bytes, file_sha)
        require("\"verdict\": \"TAMPERED\"" in report, "a file with one flipped bit is reported TAMPERED, got " + report)
    finally:
        _drop(intact)
        _drop(damaged)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
