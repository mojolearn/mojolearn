# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/verify_check_model_check.mojo, which made, fitted
# and saved its Ridge through the core's member code in place and called recipe/check_model_entry.mojo
# `check_model_read` directly, so the program compiled the whole member route (trees_1 of job 0101: 5,125 s, 21.7 GB).
# Every step is now a C entry of the built library (native.model_file_kit): the command itself, verify_check_model
# through mojolearn_function_call, whose step 1 is `check_model_read`. Same four properties.
"""Native check of `verify --check MODEL`'s integrity step (recipe/check_model_entry.mojo `check_model_read`; audit
deleted-api-audit P1, 2026-12-09): it can pass and it can fail.

  - a fitted Ridge's model file, written as mojolearn_model_save writes it, given its own model_sha256
    (core/model_sha256.mojo) passes: no TAMPERED report (the command goes on to its step 2, refused there for the
    missing --inputs), and the file's SHA-256 is that digest (the "file_sha256" a TAMPERED report of the same file
    names);
  - the same file given another digest is reported TAMPERED (exit 1), nothing run;
  - the file with one bit flipped, given the intact file's digest, is reported TAMPERED;
  - a digest given in capitals is the same digest.

The rest of the command is the check body (recipe/check_entry.mojo, two libraries), which the smoke's check-model
step and check()'s own lanes cover. Light fixture: six rows, one feature; the files live in $TMPDIR for the test only.
One construction; nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.model_file_kit import (
    ridge_fitted, model_digest, temp_path, write_file, drop_file, check_model_report, report_file_sha,
    integrity_passes, upper_hex, OTHER_DIGEST,
)


def test_check_model_integrity() raises:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float32] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    var model = ridge_fitted(x, y)
    var digest = model_digest(model)
    var file = model.save()
    var intact = temp_path(String("intact"))
    var damaged = temp_path(String("damaged"))
    try:
        write_file(intact, file)
        require(integrity_passes(intact, digest), "an intact file given its model_sha256 passes")
        var other = check_model_report(intact, String(OTHER_DIGEST))
        var file_sha = report_file_sha(other)
        require(file_sha == digest, "the file's SHA-256 " + file_sha + " is the model's model_sha256 " + digest)
        require(integrity_passes(intact, upper_hex(digest)), "a digest in capitals is the same digest")
        require("\"verdict\": \"TAMPERED\"" in other and "\"exit\": 1" in other,
                "a file given another digest is reported TAMPERED with exit 1, got " + other)
        file[len(file) // 2] = file[len(file) // 2] ^ UInt8(1)
        write_file(damaged, file)
        var report = check_model_report(damaged, digest)
        require("\"verdict\": \"TAMPERED\"" in report, "a file with one flipped bit is reported TAMPERED, got " + report)
    finally:
        drop_file(intact)
        drop_file(damaged)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
